"""Aggregate numerical judgments from the measured tensors."""

import argparse
import json
from pathlib import Path
from statistics import median

from bf16_reference import PEER_NAMES, stored_mode


def totals(cases):
    return dict(
        cases=len(cases),
        rows=sum(len(c["rows"]) for c in cases),
        l2={k: sum(c["l2"][k]["passed"] for c in cases) for k in cases[0]["l2"]},
        pytest={
            k: sum(c["pytest"][k]["pass"] for c in cases) for k in cases[0]["pytest"]
        },
    )


def main():
    p = argparse.ArgumentParser()
    for name in ["manifest", "captures", "output"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    cases = []
    for c in json.loads(a.manifest.read_text()):
        r = json.loads((a.captures / str(c["id"]) / "case.json").read_text())
        assert (
            r["id"] == c["id"]
            and r["uuid"] == c["strategy"]["case_spec"]["uuid"]
            and r["rows"] == c["strategy"]["case_spec"]["rows"]
        )
        # Captures from the first guard called its FP32 comparison "strict".
        for old, new in (("strict", "pytest_fp32_diagnostic"), ("ascendc_strict", "ascendc_vs_pytest_fp32")):
            if old in r["l2"]:
                r["l2"][new] = r["l2"].pop(old)
        cases.append(r)
    modes = {stored_mode(c) for c in cases}
    if len(modes) != 1:
        raise ValueError(f"cannot aggregate different BF16 peers: {modes}")
    mode = modes.pop()
    # Earlier pytest captures predate some optional diagnostics. Aggregate only common fields.
    for name in ("l2", "metrics"):
        fields = set.intersection(*(set(c[name]) for c in cases))
        for c in cases:
            c[name] = {k: v for k, v in c[name].items() if k in fields}
    metrics = {}
    for key in cases[0]["metrics"]:
        parts = [c["metrics"][key] for c in cases]
        n = sum(m["elements"] for m in parts)
        metrics[key] = {
            "rmse": (sum(m["elements"] * m["rmse"] ** 2 for m in parts) / n) ** 0.5,
            "max_abs": max(m["max_abs"] for m in parts),
            "elements": n,
        }
    summary = totals(cases)
    summary["primary_l2"] = {
        "field": "bf16_peer", "candidate": "QSFA BF16", "golden": "CPU mathematical FP64",
        "low_reference_mode": mode, "low_reference": PEER_NAMES[mode],
    }
    summary["metrics"] = metrics
    summary["by_S2"] = {
        s: totals([c for c in cases if c["S2"] == s])
        for s in sorted({c["S2"] for c in cases})
    }
    summary["by_branch"] = {
        s: totals([c for c in cases if c["dispatch"][-1] == s])
        for s in sorted({c["dispatch"][-1] for c in cases})
    }
    summary["ratios"] = {}
    for role in cases[0]["l2"]:
        out = {}
        for i, (name, limit) in enumerate(zip(["MARE", "MERE", "RMSE"], [2, 1.2, 1.2])):
            ratios = [float(c["l2"][role]["ratios"][i]) for c in cases]
            out[name] = dict(
                min=min(ratios),
                median=median(ratios),
                max=max(ratios),
                exceeded=sum(r > limit for r in ratios),
            )
        summary["ratios"][role] = out
    audit = {
        "total": len(cases),
        "cases": [
            {
                "key": c["id"],
                "status": "pass" if c["l2"]["bf16_peer"]["passed"] else "fail",
            }
            for c in cases
        ],
    }
    for name, obj in [
        ("cases.json", cases),
        ("summary.json", summary),
        ("l2.json", audit),
    ]:
        (a.output / name).write_text(json.dumps(obj, indent=2) + "\n")
    print(totals(cases))
    print(summary["ratios"]["bf16_peer"])
    print(summary["by_S2"])


if __name__ == "__main__":
    main()
