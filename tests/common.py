"""Public QSFA adapter and deterministic workload materialization."""

import hashlib
import importlib
import os
import json
import math
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
CANDIDATE_SHA = '7be6345d17bf112d6f1a46f76a60f36facf7d72e6f5ff21c8ed3d7a989dc4c92'
BASE_SHA = 'de2b423aa76e53b3fee765cdd51b784df9decdd74d31f75bfbb546ce2927efc6'
NQ, DIM, TOPK, PAGE, RECORD = 64, 576, 2048, 128, 656
PERF_SCALE = DIM ** -0.5


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(path):
    cases = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    identities = [case['uuid'] for case in cases]
    if len(identities) != len(set(identities)):
        raise ValueError(f'duplicate workload identifiers in {path}')
    return cases


def load_candidate():
    module_name = os.environ.get('QSFA_CANDIDATE_MODULE', 'qsfa')
    base_name = os.environ.get('QSFA_BASE_MODULE', 'mixed_quant_sparse_flash_mla_prefill')
    candidate = importlib.import_module(module_name)
    base = importlib.import_module(base_name)
    actual = digest(candidate.__file__), digest(base.__file__)
    expected = os.environ.get('QSFA_EXPECT_CANDIDATE_SHA')
    if expected and actual[0] != expected:
        raise ValueError(f'candidate SHA-256 mismatch: expected {expected}, actual {actual[0]}')
    if (module_name == 'qsfa_950dt_tuned' and
            base_name == 'mixed_quant_sparse_flash_mla_prefill' and
            not expected and actual != (CANDIDATE_SHA, BASE_SHA)):
        raise ValueError(f'baseline candidate source has changed: {actual}')
    return candidate


def run_candidate(candidate, inputs):
    (q, kv, indices, table, offsets, q_lengths, kv_lengths, topk, sinks, scale,
     mask, layout_q, layout_kv, packed, lse) = inputs
    return candidate.run(q, quant_mode=2, ori_kv=kv, ori_sparse_indices=indices,
                         ori_block_table=table, cu_seqlens_q=offsets, seqused_q=q_lengths,
                         seqused_ori_kv=kv_lengths, ori_topk_length=topk, sinks=sinks,
                         softmax_scale=scale, ori_mask_mode=mask, layout_q=layout_q,
                         layout_kv=layout_kv, packed_causal_topk=packed,
                         return_softmax_lse=lse)



def prepare_model_runner(data):
    """Bind fixed model inputs before recording events or capturing the graph."""
    import qsfa_model_op  # registers the public PyTorch operator

    q, kv, ids, table, _, q_lengths, used, cap, sinks, scale, mask, lq, lkv, packed, lse = data
    if (q_lengths is not None or cap is not None or sinks is not None or mask != 3 or
            (lq, lkv) != ('TND', 'PA_BBND') or not packed or lse):
        raise ValueError('Expected uniform packed causal model inputs without LSE')
    empty_lse = q.new_empty((0,), dtype=torch.float32)

    def run():
        return torch.ops.qsfa.model_attention.default(q, kv, ids, table, used, scale), empty_lse

    return run

def normal(rng, shape, factor):
    return torch.from_numpy(rng.standard_normal(shape, dtype=np.float32) * factor)


def kv_cpu(rng, pages):
    shape = (pages, PAGE, 1)
    fp8 = normal(rng, (*shape, 512), 0.85).to(torch.float8_e4m3fn).view(torch.uint8)
    rope = normal(rng, (*shape, 64), 0.5).to(torch.bfloat16).view(torch.uint8)
    scale = torch.from_numpy(rng.uniform(0.35, 1.4, size=(*shape, 4)).astype(np.float32)).view(torch.uint8)
    return torch.cat((fp8, rope, scale), dim=-1)


def affine_indices(visible, rng):
    """Fixed-seed, distinct in-range IDs with compact -1 padding in every row."""
    visible = np.asarray(visible, dtype=np.int32)
    modulus = np.maximum(visible, 1)
    delta = rng.integers(1, modulus + 1, dtype=np.int32)
    invalid = np.gcd(delta, modulus) != 1
    while invalid.any():
        delta[invalid] = rng.integers(1, modulus[invalid] + 1, dtype=np.int32)
        invalid = np.gcd(delta, modulus) != 1
    offset = rng.integers(0, modulus, dtype=np.int32)
    result = np.empty((visible.size, TOPK), dtype=np.int32)
    # Keep the affine product exact even for long-context input families.
    slots = np.arange(TOPK, dtype=np.int64)[None, :]
    for first in range(0, visible.size, 512):
        last = first + 512
        ids = (offset[first:last, None] + delta[first:last, None] * slots) % modulus[first:last, None]
        ids[slots >= visible[first:last, None]] = -1
        result[first:last] = ids
    return result


def make_accuracy(case, device):
    spec = case['inputs']
    rng = np.random.default_rng(spec['q']['seed'])
    lengths = spec['kv_lengths']['values']
    offsets = spec['cu_q']['values'] if spec['cu_q'] else [0, *np.cumsum(spec['q_lengths']['values']).tolist()]
    mask, packed = spec['mask_mode']['value'], spec['packed_causal_topk']['value']
    table = torch.tensor(spec['table']['values'], dtype=torch.int32)
    q = normal(rng, spec['q']['shape'], 0.55).to(torch.bfloat16)
    kv = kv_cpu(rng, spec['kv']['shape'][0])
    visible = []
    for first, last, length in zip(offsets, offsets[1:], lengths):
        visible.extend(length if mask == 0 else length - last + row + 1 for row in range(first, last))
    visible = np.clip(visible, 0, table.shape[1] * PAGE).astype(np.int32)
    ids = affine_indices(visible, rng)
    for row, slot, value in spec['indices']['edits']:
        ids[row, slot] = value
    if spec['q']['pattern'] == 'zero-analytic':
        q.zero_()
        kv.zero_()
        kv[:, :, :, 640:].view(torch.float32).fill_(1.0)
        kv[0, 0, 0, :512].fill_(0x38)
        kv[0, 1, 0, :512].fill_(0x48)
    if spec['q']['pattern'] == 'large-score':
        q.mul_(25)
        kv[..., 640:].view(torch.float32).mul_(5)
        # Force one dot product above +32 per head and a stable-softmax path.
        target = kv[0, 0, 0]
        key = target[:512].view(torch.float8_e4m3fn).float().reshape(4, 128)
        key = (key * target[640:].view(torch.float32)[:, None]).reshape(-1)
        rope = target[512:640].view(torch.bfloat16).float()
        q[0] = (torch.cat((key, rope)) * 8).to(torch.bfloat16).expand(NQ, DIM)
    if spec['kv']['dtype'] == 'float8_e4m3fn':
        kv = kv.view(torch.float8_e4m3fn)
    if len(spec['indices']['shape']) == 3:
        ids = ids[:, None, :]
    values = {'q': q, 'kv': kv, 'indices': torch.from_numpy(ids), 'table': table}
    for name in ('cu_q', 'q_lengths', 'kv_lengths', 'topk_length', 'sinks'):
        item = spec[name]
        values[name] = None if item is None else torch.tensor(
            item['values'], dtype=getattr(torch, item['dtype'])).reshape(item['shape'])
    for name, val in values.items():
        if val is not None:
            item = spec[name]
            if list(val.shape) != item['shape'] or val.dtype != getattr(torch, item['dtype']):
                raise ValueError(f'{case["uuid"]}: shape/dtype mismatch for {name}')
    return tuple(values[name].to(device) if values.get(name) is not None else
                 (spec[name]['value'] if spec[name] is not None else None) for name in spec)


def model_inputs(batch, s1, s2, device, q_storage=None):
    pages = s2 // PAGE
    rng = np.random.default_rng(99001 + s1)
    if q_storage is None:
        q_storage = torch.empty((batch, s1, NQ, DIM), dtype=torch.bfloat16, device=device)
        q_tile = normal(rng, (s1, NQ, DIM), 0.55).to(torch.bfloat16).to(device)
        for seq in q_storage:
            seq.copy_(q_tile)
        del q_tile
    rng = np.random.default_rng(22003 + s1 + s2)
    block = min(pages, 64)
    kv_tile = kv_cpu(rng, block).to(device)
    kv = torch.empty((batch * pages, PAGE, 1, RECORD), dtype=torch.uint8, device=device)
    # Double initialized regions without any host copy or full expanded temporary.
    kv[:block].copy_(kv_tile)
    del kv_tile
    n_init = block
    while n_init < batch * pages:
        n_copy = min(n_init, batch * pages - n_init)
        kv[n_init:n_init + n_copy].copy_(kv[:n_copy])
        n_init += n_copy
    token_end = np.arange(1, s1 + 1, dtype=np.int32) + (s2 - s1)
    ids_one = torch.from_numpy(affine_indices(np.maximum(0, token_end), rng)).to(device)
    ids = torch.empty((batch, s1, TOPK), dtype=torch.int32, device=device)
    for seq in ids:
        seq.copy_(ids_one)
    device_table = torch.arange(batch * pages, dtype=torch.int32).reshape(batch, pages).to(device)
    cu = (torch.arange(batch + 1, dtype=torch.int32) * s1).to(device)
    kv_lengths = torch.full((batch,), s2, dtype=torch.int32, device=device)
    args = (q_storage.view(-1, NQ, DIM), kv, ids.view(-1, TOPK), device_table, cu,
            None, kv_lengths, None, None, PERF_SCALE, 3, 'TND', 'PA_BBND', True, False)
    return q_storage, args


def model_plan():
    for s1 in (1024, 4096, 8192):
        for batch in range(6, 121, 6):
            for s2 in (1024, 10240, 102400, 1048576):
                t, pages = batch * s1, math.ceil(s2 / PAGE)
                pairs = batch * sum(min(TOPK, max(0, s2 - s1 + row)) for row in range(1, s1 + 1))
                sizes = {'q': t * NQ * DIM * 2, 'kv': batch * pages * PAGE * RECORD,
                         'indices': t * TOPK * 4, 'table_lengths': (batch * pages + 2 * batch + 1) * 4,
                         'output': t * NQ * 512 * 2}
                yield {'uuid': f'b{batch:03d}_s1-{s1}_s2-{s2}', 'B': batch, 'S1': s1,
                       'S2': s2, 'T': t, 'pages_per_seq': pages, 'pairs': pairs,
                       'nominal_flops': pairs * (2 * NQ * (DIM + 512)),
                       'tensor_bytes': sum(sizes.values()), 'bytes_by_tensor': sizes}
