"""Measure the real model shapes; both CPU references replay their selected rows."""

import argparse
import contextlib
import gc
import io
import json
from pathlib import Path
import time
import numpy as np
import torch
from bf16_reference import pytest_bf16, stored_mode
from model_rows import capture, audit_l2
from pytest_reference import pytest_outputs
from qsfa_fp64 import golden
from result_compare_method import check_result


def row_golden(query, records, scale):
    n = len(records)
    counts = [len(rec) for rec in records]
    pages = max(1, (max(counts) + 127) // 128)
    kv = torch.zeros(n, pages, 128, 1, 656, dtype=torch.uint8)
    indices = torch.full((n, 2048), -1, dtype=torch.int32)
    for i, rec in enumerate(records):
        kv[i].reshape(-1, 656)[: len(rec)] = rec
        indices[i, : len(rec)] = torch.arange(len(rec), dtype=torch.int32)
    table = torch.arange(n * pages, dtype=torch.int32).reshape(n, pages)
    data = (
        query,
        kv.reshape(-1, 128, 1, 656),
        indices,
        table,
        torch.arange(n + 1, dtype=torch.int32),
        None,
        torch.tensor(counts, dtype=torch.int32),
        None,
        None,
        scale,
        3,
        "TND",
        "PA_BBND",
        True,
        True,
    )
    return golden(data, list(range(n)))[0]


def pytest_check(peer, candidate):
    with contextlib.redirect_stdout(io.StringIO()):
        label, pct = check_result(peer, candidate)
    return {"pass": label == "Pass", "matched_pct": float(pct)}


def metrics(a, b):
    d = (a.double() - b.double()).abs()
    if not torch.isfinite(d).all():
        raise ValueError("nonfinite attention values")
    return {
        "rmse": d.square().mean().sqrt().item(),
        "max_abs": d.max().item(),
        "elements": d.numel(),
    }


@torch.no_grad()
def measure(case, out):
    spec = case["strategy"]["case_spec"]
    q, records, y, trace, chip = capture(spec)
    ref = row_golden(q, records, spec["softmax_scale"])
    peer = pytest_outputs(q, records, 771001 + case["id"], spec["softmax_scale"])[
        "default"
    ]
    if y.dtype != torch.bfloat16 or peer.dtype != torch.float32 or ref.dtype != torch.float64:
        raise TypeError(f'unexpected candidate, pytest or golden dtype: {y.dtype}, {peer.dtype}, {ref.dtype}')
    low_reference = pytest_bf16(peer)
    oracle = ref.bfloat16()
    folder = out / str(case["id"])
    folder.mkdir(parents=True, exist_ok=True)
    dos = {
        "qsfa_vs_pytest": metrics(y, peer),
        "ascendc_vs_pytest": metrics(chip, peer),
        "qsfa_vs_ascendc": metrics(y, chip),
        "pytest_vs_fp64": metrics(peer, ref),
        "bf16_peer_vs_fp64": metrics(low_reference, ref),
        "qsfa_vs_fp64": metrics(y, ref),
        "ascendc_vs_fp64": metrics(chip, ref),
        "bf16_floor_vs_fp64": metrics(oracle, ref),
    }
    ratios = {
        k: audit_l2(t, ref, p)
        for k, t, p in [
            ("bf16_peer", y, low_reference),
            ("ascendc_vs_bf16_peer", chip, low_reference),
            ("pytest_bf16_control", y, peer.bfloat16()),
            ("pytest_fp32_diagnostic", y, peer),
            ("against_ascendc", y, chip),
            ("ascendc_vs_pytest_fp32", chip, peer),
            ("bf16_floor", oracle, peer),
        ]
    }
    checks = {
        k: pytest_check(peer, t)
        for k, t in [("qsfa", y), ("ascendc", chip), ("bf16_floor", oracle)]
    }
    result = dict(
        id=case["id"],
        B=spec["B"],
        S1=spec["S1"],
        S2=spec["S2"],
        uuid=spec["uuid"],
        rows=spec["rows"],
        counts=[len(x) for x in records],
        dispatch=trace,
        low_reference={"mode": "pytest"},
        metrics=dos,
        l2=ratios,
        pytest=checks,
    )
    np.savez(
        folder / "outputs.npz",
        qsfa=y.float().numpy(),
        golden=ref.numpy(),
        pytest_default=peer.numpy(),
        low_bf16=low_reference.float().numpy(),
        low_mode="pytest",
        ascendc=chip.float().numpy(),
    )
    (folder / "case.tmp").write_text(json.dumps(result, allow_nan=False))
    (folder / "case.tmp").replace(folder / "case.json")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", type=int, nargs="+")
    args = p.parse_args()
    for previous in args.out.glob("*/case.json"):
        if stored_mode(json.loads(previous.read_text())) != "pytest":
            p.error(f"{previous} used a different BF16 peer; select a fresh output directory")
    torch.set_num_threads(2)
    for case in json.loads(args.manifest.read_text()):
        idx = case["id"]
        if (
            args.ids
            and idx not in args.ids
            or (args.out / str(idx) / "case.json").is_file()
        ):
            continue
        start = time.monotonic()
        r = measure(case, args.out)
        print(
            idx,
            r["S1"],
            r["S2"],
            r["dispatch"][-1],
            r["l2"]["bf16_peer"]["ratios"],
            round(time.monotonic() - start, 2),
            flush=True,
        )
        gc.collect()
        torch.npu.empty_cache()


if __name__ == "__main__":
    main()
