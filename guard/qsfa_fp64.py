"""FP64 row reference from the existing QSFA guard."""

import numpy as np
import torch

HEADS, DV, PAGE, TOPK = 64, 512, 128, 2048


def golden(data, rows):
    (
        q,
        kv,
        ids,
        table,
        cu,
        spans,
        lengths,
        caps,
        sinks,
        scale,
        mask,
        _,
        _,
        packed,
        lse_on,
    ) = data
    if sinks is None:
        sinks = torch.zeros(q.shape[1], dtype=torch.float64)
    ends = cu.tolist() if cu is not None else [0, *spans.cumsum(0).tolist()]
    ids = ids.reshape(len(q), TOPK)
    raw = kv.reshape(-1, 656)
    codes = torch.arange(256, dtype=torch.int64)
    exp = (codes >> 3) & 15
    frac = codes & 7
    lut = torch.where(
        exp == 0,
        frac.double() / 512,
        (1 + frac.double() / 8) * torch.exp2(exp.double() - 7),
    )
    lut = torch.where((codes & 128) != 0, -lut, lut)
    lut[(exp == 15) & (frac == 7)] = float("nan")
    ys = []
    lses = []
    for r in rows:
        b = int(np.searchsorted(ends[1:], r, side="right"))
        visible = max(
            0,
            min(
                table.shape[1] * PAGE,
                int(lengths[b]) + (r + 1 - ends[b + 1] if mask == 3 else 0),
            ),
        )
        count = (
            min(TOPK, int(caps[r]))
            if caps is not None
            else (min(TOPK, visible) if packed and mask == 3 else TOPK)
        )
        logical = ids[r, :count].long()
        logical = logical[(logical >= 0) & (logical < visible)]
        if len(logical):
            physical = table[b, logical // PAGE].long() * PAGE + logical % PAGE
            records = raw[physical]
            fp = lut[records[:, :512].long()]
            coeff = records[:, 640:].contiguous().view(torch.float32).double()
            val = (fp.reshape(-1, 4, 128) * coeff[:, :, None]).reshape(-1, DV)
            rope = records[:, 512:640].contiguous().view(torch.bfloat16).double()
            logits = (q[r].double() @ torch.cat((val, rope), dim=1).T) * scale
            logits = torch.cat((logits, sinks.double()[:, None]), dim=1)
            ys.append(torch.softmax(logits, dim=1)[:, : len(val)] @ val)
            if lse_on:
                lses.append(torch.logsumexp(logits, dim=1))
        else:
            ys.append(torch.zeros(HEADS, DV, dtype=torch.float64))
            if lse_on:
                lses.append(
                    torch.full_like(sinks, -torch.inf, dtype=torch.float64)
                    if visible == 0
                    else sinks.double().clone()
                )
    return (torch.stack(ys), torch.stack(lses)[None]) if lse_on else (torch.stack(ys),)
