"""Dispatch the uniform six-query decode specializations on 950DT."""
from functools import lru_cache

import catlass.tla as tla
import torch
from qsfa_addr64 import NPU_ARCH, _cube_cores, _dummy
from qsfa_submit import launch_args

_EXECUTORS = {}


@lru_cache(maxsize=96)
def _scalars(scale, tasks, batch, pages, width):
    return (tla.Float32(scale), tla.Int32(tasks), tla.Int32(batch), tla.Int32(6),
            tla.Int32(pages), tla.Int32(width))


def decode(q, kv, indices, table, lengths, scale):
    batch, width = table.shape
    pages = kv.shape[0]
    tasks = q.shape[0]
    if width == 8:
        from qsfa_short_query_attention import sparse_flash_mla_quant_mode2_kernel as kernel
        # The model guarantees packed causal indices. Eight pages contain at most 1,024 slots.
        slots = 1024
    else:
        from qsfa_s2_window_kernel import sparse_flash_mla_quant_mode2_kernel as kernel
        slots = 2048

    cores = _cube_cores(q.device)
    blocks = min(cores, tasks)
    waves = (tasks + blocks - 1) // blocks
    streaming = waves >= 2
    if streaming:
        blocks = (tasks + waves - 1) // waves
    early = waves == 1
    split_startup = early and tasks < cores
    light = streaming and waves == 2 and 4 * blocks <= 3 * cores
    mixed = streaming and waves == 2 and not light
    bypass = streaming and waves >= 3
    paired = ((split_startup or (light and 3 * blocks <= 2 * cores))
              and pages * 128 * (656 // 16) <= (1 << 31))
    desc_mask = not paired and (mixed or bypass) and pages * 128 <= 0xFF000000
    constants = (True, False, False, False, streaming, early, bypass,
                 streaming and waves <= 2, split_startup, early or light, mixed,
                 paired, desc_mask, False, slots)
    out = q.new_empty((q.shape[0], 64, 512))
    guard = torch.empty((blocks, 16), device=q.device, dtype=torch.float32)
    unused = _dummy(q.device, torch.float32)
    kv_bytes = kv if kv.dtype == torch.uint8 else kv.view(torch.uint8)
    # The kernel derives uniform query offsets from the row number and reads KV lengths on device.
    tensors = (q, kv_bytes, indices, table, lengths, lengths, lengths, unused, out, unused, guard)
    key = (id(kernel), str(q.device), constants)
    executor, args = launch_args(_EXECUTORS, key, kernel, tensors,
                                _scalars(float(scale), tasks, batch, pages, width),
                                constants, NPU_ARCH, 32)
    executor(*args, block_num=blocks)
    return out