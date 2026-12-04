"""Run the deployed QSFA at full model shapes and compare sampled rows to the two CPU references."""

import os
from pathlib import Path
import sys
import numpy as np
import torch
from common import model_inputs, prepare_model_runner
from precision_standard import check_precision_ratio
import qsfa
import ascendc_reference as ascendc


def capture(spec):
    b, s1, s2 = (spec[k] for k in ("B", "S1", "S2"))
    _, data = model_inputs(b, s1, s2, "npu:0")
    (
        q,
        kv,
        indices,
        table,
        cu,
        qlens,
        lengths,
        cap,
        sinks,
        scale,
        mask,
        lq,
        lkv,
        packed,
        lse,
    ) = data
    assert (
        tuple(q.shape),
        tuple(kv.shape),
        mask,
        lq,
        lkv,
        packed,
        lse,
        sinks,
        scale,
    ) == (
        (b * s1, 64, 576),
        (b * ((s2 + 127) // 128), 128, 1, 656),
        3,
        "TND",
        "PA_BBND",
        True,
        False,
        None,
        spec["softmax_scale"],
    )
    rows = spec["rows"]
    sel = torch.tensor(rows, dtype=torch.long, device=q.device)
    query = q.index_select(0, sel).cpu()
    sparse = indices.index_select(0, sel).cpu().long()
    block_table = table.cpu().long()
    records = []
    flat = kv.reshape(-1, 656)
    for row, ids in zip(rows, sparse):
        seq, pos = divmod(row, s1)
        visible = max(0, s2 - s1 + pos + 1)
        count = min(2048, visible)
        used = ids[:count]
        assert bool(((used >= 0) & (used < visible)).all()) and bool(
            (ids[count:] == -1).all()
        )
        where = block_table[seq, used // 128] * 128 + used % 128
        if len(where):
            records.append(flat.index_select(0, where.to(q.device)).cpu())
        else:
            records.append(torch.empty((0, 656), dtype=torch.uint8))
    # Observe the actual executed Python dispatch chain, independent of the sampler.
    trace = []
    roots = (
        str(Path(qsfa.__file__).parent) + os.sep,
        str(Path(os.environ["QSFA_ROOT"]) / "operator") + os.sep,
    )

    def observe(frame, event, arg):
        if (
            event == "call"
            and (frame.f_code.co_name in ("run", "_run_quant_mode2") or (
                frame.f_code.co_name == "decode" and Path(frame.f_code.co_filename).stem == "qsfa_decode_launch"
            ))
            and frame.f_code.co_filename.startswith(roots)
        ):
            trace.append(Path(frame.f_code.co_filename).stem)

    run_model = prepare_model_runner(data)
    prev = sys.getprofile()
    sys.setprofile(observe)
    try:
        output, _ = run_model()
    finally:
        sys.setprofile(prev)
    y = output.index_select(0, sel).cpu()
    torch.npu.synchronize()
    assert y.dtype == torch.bfloat16 and trace
    peer, _ = ascendc.run(data, rows=rows)
    return query, records, y, trace, peer.cpu()


def audit_l2(y, gold, peer):
    a, b, c = [t.double().numpy() for t in (y, gold, peer)]
    result = check_precision_ratio(a, b, c, "L2")

    def number(x):
        return float(x) if np.isfinite(x) else str(x)

    return dict(
        passed=bool(result["is_pass"]),
        ratios=[number(result[k + "_ratio"]) for k in ("mare", "mere", "rmse")],
        candidate_errors=[number(result[k + "_npu"]) for k in ("mare", "mere", "rmse")],
        reference_errors=[
            number(result[k + "_third"]) for k in ("mare", "mere", "rmse")
        ],
    )
