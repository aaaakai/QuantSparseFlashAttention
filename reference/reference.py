"""Independent Torch FP32 oracle for QSFA quant_mode=2 (no kernel imports)."""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def fp8_values(device):
    values = []
    for bits in range(256):
        exponent = (bits >> 3) & 15
        mantissa = bits & 7
        magnitude = (1 + mantissa / 8) * 2 ** (exponent - 7) if exponent else mantissa / 512
        if exponent == 15 and mantissa == 7:
            magnitude = float('nan')
        values.append(-magnitude if bits & 128 else magnitude)
    return torch.tensor(values, dtype=torch.float32, device=device)


def decode_records(kv_bytes, physical_rows):
    packed = kv_bytes.reshape(-1, 656).index_select(0, physical_rows)
    fp8 = fp8_values(kv_bytes.device)[packed[:, :512].long()]
    rope = packed[:, 512:640].contiguous().view(torch.bfloat16).float()
    scale = packed[:, 640:].contiguous().view(torch.float32)
    values = (fp8.reshape(-1, 4, 128) * scale.unsqueeze(-1)).reshape(-1, 512)
    return values, rope


def _reference(q, kv, indices, table, cu_q, q_lengths, kv_lengths, topk_length, sinks,
               softmax_scale, mask_mode, layout_q, layout_kv, packed_causal_topk,
               return_lse, rows):
    if layout_q != 'TND' or layout_kv not in ('PA_BSND', 'PA_BBND') or mask_mode not in (0, 3):
        raise ValueError('expected mode-2 TND paged KV with logical indices and mask 0 or 3')
    scale = 512 ** -0.5 if softmax_scale is None else float(softmax_scale)
    if cu_q is None:
        offsets = [0] + q_lengths.cpu().cumsum(0).tolist()
    else:
        offsets = cu_q.cpu().tolist()
    lengths = kv_lengths.cpu().tolist()
    page_table = table.cpu().tolist()
    rows = list(range(q.shape[0])) if rows is None else list(rows)
    row_index = torch.tensor(rows, dtype=torch.long, device=q.device)
    n_heads = q.shape[1]
    if sinks is None:
        sinks = torch.zeros(n_heads, device=q.device, dtype=torch.float32)
    answers = torch.zeros((len(rows), n_heads, 512), device=q.device, dtype=torch.float32)
    lse = torch.full((1, len(rows), n_heads), -float('inf'), device=q.device, dtype=torch.float32)
    if not rows:
        return answers.to(q.dtype), lse if return_lse else lse.new_empty(0)
    row_indices = indices.reshape(q.shape[0], 2048).index_select(0, row_index).cpu().tolist()
    caps = (topk_length.reshape(-1).index_select(0, row_index).cpu().tolist()
            if topk_length is not None else [2048] * len(rows))
    raw_kv = kv.view(torch.uint8)
    for target_row, (row, logical_ids, cap) in enumerate(zip(rows, row_indices, caps)):
        batch = next(i for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])) if lo <= row < hi)
        seq_start, seq_end = offsets[batch:batch + 2]
        visible = lengths[batch]
        if mask_mode == 3:
            visible += row - seq_end + 1
        visible = max(0, min(visible, len(page_table[batch]) * 128))
        count = max(0, min(2048, int(cap)))
        if packed_causal_topk and mask_mode == 3 and topk_length is None:
            count = min(count, visible)
        physical_rows = []
        for logical_id in logical_ids[:count]:
            if 0 <= logical_id < visible:
                page, offset = divmod(logical_id, 128)
                physical = page_table[batch][page]
                if 0 <= physical < raw_kv.shape[0]:
                    physical_rows.append(physical * 128 + offset)
        if not physical_rows:
            if visible > 0:
                lse[0, target_row] = sinks
            continue
        physical_rows = torch.tensor(physical_rows, dtype=torch.long, device=q.device)
        values, rope = decode_records(raw_kv, physical_rows)
        keys = torch.cat((values, rope), dim=-1)
        logits = (q[row].float() @ keys.T) * scale
        logits = torch.cat((logits, sinks[:, None]), dim=-1)
        weights = logits.softmax(dim=-1)[:, :values.shape[0]]
        answers[target_row] = weights @ values
        if return_lse:
            lse[0, target_row] = logits.logsumexp(dim=-1)
    return answers.to(q.dtype), lse if return_lse else lse.new_empty(0)


def run(q, kv, indices, table, cu_q, q_lengths, kv_lengths, topk_length, sinks,
        softmax_scale, mask_mode, layout_q, layout_kv, packed_causal_topk, return_lse):
    return _reference(q, kv, indices, table, cu_q, q_lengths, kv_lengths, topk_length,
                      sinks, softmax_scale, mask_mode, layout_q, layout_kv,
                      packed_causal_topk, return_lse, None)


def run_rows(inputs, rows):
    return _reference(*inputs, rows=rows)
