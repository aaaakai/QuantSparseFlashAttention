"""Run CANN AscendC KvQuantSparseFlashAttentionV2 on QSFA's packed FP8 bytes."""

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch


class UnsupportedInput(ValueError):
    """The V2 endpoint cannot express this QSFA input."""


@lru_cache(maxsize=1)
def _load():
    root_env = os.environ.get('QSFA_CANN_ROOT') or os.environ.get('ASCEND_HOME_PATH')
    if not root_env:
        raise RuntimeError('source env.sh to select the CANN toolkit')
    cann = Path(root_env).resolve()
    source = Path(__file__).with_suffix('.cpp')
    include = cann / 'include'
    lib = cann / 'lib64'
    header = include / 'aclnnop/aclnn_kv_quant_sparse_flash_attention_v2.h'
    digest = hashlib.sha256(source.read_bytes() + header.read_bytes() + os.fsencode(cann)).hexdigest()
    user_cache = Path(os.environ.get('XDG_CACHE_HOME') or (Path.home() / '.cache'))
    folder = Path(os.environ.get('QSFA_BUILD_CACHE') or (user_cache / 'qsfa' / 'ascendc'))
    folder.mkdir(parents=True, exist_ok=True)
    binary = folder / f'ascendc_bridge-{digest[:16]}.so'
    if not binary.is_file():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            output = Path(temp) / binary.name
            subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-fPIC', '-shared',
                            str(source), '-o', str(output), f'-I{include}', f'-L{lib}',
                            f'-Wl,-rpath,{lib}', '-lopapi', '-lascendcl', '-lnnopbase', '-ldl'], check=True)
            output.replace(binary)
    library = ctypes.CDLL(str(binary))
    library.qsfa_ascendc_opapi_path.argtypes = []
    library.qsfa_ascendc_opapi_path.restype = ctypes.c_char_p
    loaded = library.qsfa_ascendc_opapi_path()
    opapi = (lib / 'libopapi.so').resolve(strict=True)
    if not loaded or Path(os.fsdecode(loaded)).resolve() != opapi:
        raise RuntimeError(f'loaded opapi {loaded!r}, expected {opapi}')
    launch = library.qsfa_ascendc_v2
    launch.argtypes = ([ctypes.c_void_p] * 11 + [ctypes.c_int64] * 4 +
                       [ctypes.c_double, ctypes.c_int64, ctypes.c_bool])
    launch.restype = ctypes.c_int
    return launch, dict(op='aclnnKvQuantSparseFlashAttentionV2', opapi=str(opapi),
                        ascend_opp_path=os.environ.get('ASCEND_OPP_PATH'), bridge_build=digest)


def provenance():
    return dict(_load()[1])


def run(inputs, rows=None, details=None, *, raw_null_sink=False):
    q, kv, indices, table, cu_q, q_lengths, kv_lengths, topk, sinks, scale, mask, lq, lkv, packed, lse = inputs
    if (q.device.type != 'npu' or q.dtype != torch.bfloat16 or q.shape[1:] != (64, 576) or
            kv.dtype not in (torch.uint8, torch.float8_e4m3fn) or kv.shape[1:] != (128, 1, 656) or
            lq != 'TND' or lkv not in ('PA_BSND', 'PA_BBND') or mask not in (0, 3)):
        raise UnsupportedInput('V2 reference expects NPU BF16 TND Q and mode-2 656-byte paged FP8 KV')
    if q.shape[0] == 0 or (rows is not None and len(rows) == 0):
        raise UnsupportedInput('V2 reference has no kernel output for empty Q')
    if kv.shape[0] == 0 or table.shape[1] == 0:
        raise UnsupportedInput('V2 reference needs at least one physical KV page and page table column')
    if not kv.is_contiguous():
        raise UnsupportedInput('V2 reference bridge expects contiguous KV records')

    offsets = (cu_q.cpu().numpy().astype(np.int64) if cu_q is not None else
               np.concatenate(([0], q_lengths.cpu().numpy().cumsum(dtype=np.int64))))
    lengths = kv_lengths.cpu().numpy().astype(np.int64)
    page_table = table.cpu().numpy()
    if (offsets.shape != (len(lengths) + 1,) or len(lengths) != page_table.shape[0] or
            offsets[0] != 0 or offsets[-1] != q.shape[0] or np.any(np.diff(offsets) < 0)):
        raise ValueError('invalid Q/KV sequence boundaries')
    selected = np.arange(q.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
    if (np.any(selected < 0) or np.any(selected >= q.shape[0]) or np.any(np.diff(selected) <= 0)):
        raise ValueError('sample rows must be in range and strictly increasing')
    source_batch = np.searchsorted(offsets[1:], selected, side='right')
    batches, batch_counts = np.unique(source_batch, return_counts=True)
    capacity = table.shape[1] * 128
    safe_lengths = np.clip(lengths, 0, capacity)
    visible = lengths[source_batch].copy()
    if mask == 3:
        visible += selected - offsets[source_batch + 1] + 1
    visible = np.clip(visible, 0, capacity)
    valid_pages = (page_table >= 0) & (page_table < kv.shape[0])
    safe_table = np.where(valid_pages, page_table, 0)

    def select(tensor):
        return tensor.contiguous() if rows is None else torch.stack([tensor[int(i)] for i in selected])

    raw_ids = select(indices).reshape(-1, 2048).cpu().numpy()
    caps = np.full(len(selected), 2048, dtype=np.int32)
    if topk is not None:
        caps = np.clip(select(topk).reshape(-1).cpu().numpy(), 0, 2048)
    if packed and mask == 3 and topk is None:
        caps = np.minimum(caps, visible)

    # V2 terminates at -1. Keep the order and multiplicity of the valid QSFA
    # slots, then append -1. Never forward an invalid physical page to CANN.
    compact = np.full_like(raw_ids, -1)
    counts = np.empty(len(selected), dtype=np.int32)
    slots = np.arange(2048)
    for first in range(0, len(selected), 512):
        part = slice(first, first + 512)
        ids = raw_ids[part]
        logical_pages = np.clip(ids, 0, capacity - 1) // 128
        enabled = ((slots < caps[part, None]) & (ids >= 0) & (ids < visible[part, None]) &
                   valid_pages[source_batch[part, None], logical_pages])
        counts[part] = enabled.sum(axis=1)
        row, column = np.nonzero(enabled)
        compact[part][row, enabled.cumsum(axis=1, dtype=np.int32)[row, column] - 1] = ids[row, column]

    # Match the AscendC Torch wrapper. Raw ACLNN null is reserved for the ABI probe.
    if sinks is None and not raw_null_sink:
        sinks = torch.zeros(q.shape[1], dtype=torch.float32, device=q.device)
    q_ref = select(q)
    native_count = np.minimum(visible, 2048)
    reuse_pages = bool(np.array_equal(counts, native_count))
    if rows is None and reuse_pages and np.all(safe_lengths[batches] == lengths[batches]):
        mode = 'native_sequence'
        result = _launch(q_ref, kv, compact, safe_table[batches], batch_counts.cumsum(),
                         safe_lengths[batches], sinks, scale, mask, lse)
    elif reuse_pages:
        # Recreate each sampled row's original right-down visibility in a
        # single-Q sequence. Each row retains its original physical KV pages.
        mode = 'single_query_original_pages'
        result = _launch(q_ref, kv, compact, safe_table[source_batch], np.arange(1, len(selected) + 1),
                         visible, sinks, scale, mask, lse)
    else:
        # With fewer keys than the visible span, V2's fixed sparse tile can
        # include padding in softmax. Make cache length equal to the chosen
        # slot count by gathering the original bytes in order, duplicates too.
        mode = 'single_query_compact_pages'
        result = _launch_compact(q_ref, kv, compact, counts, safe_table[source_batch], sinks, scale, mask, lse)
    if details is not None:
        details.update(sparse_mode=mask, input_mapping=mode, compared_tokens=q_ref.shape[0],
                       nonempty_key_rows=int(np.count_nonzero(counts)),
                       repacked_sparse_rows=int(np.any(compact != raw_ids, axis=1).sum()),
                       clamped_kv_lengths=int(np.sum(safe_lengths[batches] != lengths[batches])))
    return result


def _launch_compact(q, kv, compact, counts, source_tables, sinks, scale, mask, lse):
    outputs, lses = [], []
    flat_kv = kv.view(torch.uint8).reshape(-1, 656)
    topk_slots = np.arange(2048, dtype=np.int32)
    for first in range(0, q.shape[0], 32):
        part = slice(first, first + 32)
        row_count = counts[part]
        size = len(row_count)
        page_counts = np.maximum(1, (row_count + 127) // 128)
        page_starts = np.concatenate(([0], page_counts.cumsum()))
        packed_table = np.zeros((size, int(page_counts.max())), dtype=np.int32)
        gather = np.zeros(page_starts[-1] * 128, dtype=np.int64)
        for row, (count, page_start, page_end) in enumerate(zip(row_count, page_starts, page_starts[1:])):
            logical = compact[first + row, :count]
            pages = source_tables[first + row, logical // 128].astype(np.int64)
            base = page_start * 128
            gather[base:base + count] = pages * 128 + logical % 128
            packed_table[row, :page_end - page_start] = np.arange(page_start, page_end)
        packed_kv = flat_kv.index_select(0, torch.from_numpy(gather).to(q.device)).reshape(-1, 128, 1, 656)
        index = np.where(topk_slots < row_count[:, None], topk_slots, -1)
        out, logsumexp = _launch(q[part], packed_kv, index, packed_table, np.arange(1, size + 1),
                                 row_count, sinks, scale, mask, lse)
        outputs.append(out)
        if lse:
            lses.append(logsumexp)
    return torch.cat(outputs), torch.cat(lses, dim=1) if lse else logsumexp


def _launch(q, kv, indices, table, q_end, lengths, sinks, scale, mask, lse):
    def int32_npu(values):
        return torch.from_numpy(np.ascontiguousarray(values, dtype=np.int32)).to(q.device)

    t = q.shape[0]
    out = torch.full((t, 64, 512), float('nan'), dtype=q.dtype, device=q.device)
    if lse:
        maxima = torch.full((1, t, 64), float('nan'), dtype=torch.float32, device=q.device)
        sums = torch.full_like(maxima, float('nan'))
    else:
        # The ABI takes two required shape-[0] descriptors with non-null backing pointers.
        maxima = torch.empty(1, dtype=torch.float32, device=q.device)
        sums = torch.empty_like(maxima)
    tensors = (q, kv, int32_npu(indices), int32_npu(table), int32_npu(q_end), int32_npu(lengths),
               sinks.contiguous() if sinks is not None else None, out, maxima, sums)
    pointers = [tensor.data_ptr() if tensor is not None else None for tensor in tensors]
    stream = torch.npu.current_stream(q.device).npu_stream
    rc = _load()[0](*pointers, stream, t, table.shape[0], kv.shape[0], table.shape[1],
                    512 ** -0.5 if scale is None else float(scale), mask, lse)
    if rc:
        raise RuntimeError(f'aclnnKvQuantSparseFlashAttentionV2 returned {rc}; see CANN stderr')
    return out, (maxima + sums.log()).masked_fill(sums == 0, -torch.inf) if lse else maxima[:0]
