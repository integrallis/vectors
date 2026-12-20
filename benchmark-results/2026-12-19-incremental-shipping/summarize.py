#!/usr/bin/env python3
"""Recompute the structural byte result; no model, network, or timing inference."""
import json
from pathlib import Path


def summarize(root):
    baseline = json.loads((root / "baseline/bytes.json").read_text())
    candidate = json.loads((root / "candidate-initial/bytes.json").read_text())
    expected = {(n, op) for n in (1024, 4096) for op in ("append", "replace", "delete")}
    original = {(r["records"], r["operation"]): r for r in baseline}
    if len(baseline) != 6 or set(original) != expected or len(candidate) != 12:
        raise ValueError("incomplete or duplicate observation grid")
    result = []
    for incremental in (False, True):
        arm = [r for r in candidate if r["incremental"] is incremental]
        if len(arm) != 6 or {(r["records"], r["operation"]) for r in arm} != expected:
            raise ValueError("incomplete candidate/control grid")
        for row in arm:
            base = original[(row["records"], row["operation"])]
            if row["localGenerationBytes"] != base["localGenerationBytes"]:
                raise ValueError("local generation footprint differs")
            if not incremental:
                if any(row[k] != base[k] for k in ("remoteBytes", "puts")):
                    raise ValueError("contemporaneous legacy control differs from baseline")
                continue
            if not 0 < row["remoteBytes"] <= base["remoteBytes"] / 10:
                raise ValueError("registered 90% reduction gate failed")
            result.append({
                "records": row["records"], "operation": row["operation"],
                "baselineBytes": base["remoteBytes"], "candidateBytes": row["remoteBytes"],
                "reductionPercent": 100 * (1 - row["remoteBytes"] / base["remoteBytes"]),
                "baselinePuts": base["puts"], "candidatePuts": row["puts"],
                "localGenerationBytes": row["localGenerationBytes"],
            })
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(__file__).resolve().parent), indent=2))
