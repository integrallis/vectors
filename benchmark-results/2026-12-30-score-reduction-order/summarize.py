#!/usr/bin/env python3
"""Summarize raw JMH JSON from run.sh: per-fork means pooled across rounds, per arm.

Prints, per benchmark+params: fork count, median/min/max of per-fork means for each arm, the
candidate/baseline ratio of medians, and P(candidate fork better than baseline fork) over all fork
pairs. No number here is typed by hand; every row is derived from raw/*.json.
"""
import glob, json, os, statistics, sys

raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "raw")
# Optional: summarize.py <dir> <reference-arm> <arm>  (default baseline vs candidate)
REF = sys.argv[2] if len(sys.argv) > 2 else "baseline"
ARM = sys.argv[3] if len(sys.argv) > 3 else "candidate"
forks = {}
mode = {}
for path in sorted(glob.glob(os.path.join(raw, "*.json"))):
    arm = os.path.basename(path).split("-")[0]
    for row in json.load(open(path)):
        key = row["benchmark"].rsplit(".", 2)[-2] + "." + row["benchmark"].rsplit(".", 1)[-1]
        key += " " + ",".join(f"{k}={v}" for k, v in sorted(row.get("params", {}).items()))
        mode[key] = (row["mode"], row["primaryMetric"]["scoreUnit"])
        for fork in row["primaryMetric"]["rawData"]:
            forks.setdefault(key, {}).setdefault(arm, []).append(statistics.fmean(fork))

print(f"| benchmark | unit | forks b/c | {REF} median [min, max] | {ARM} median [min, max] | c/b | P(c better) |")
print("|---|---|---|---|---|---|---|")
for key in sorted(forks):
    b, c = forks[key].get(REF, []), forks[key].get(ARM, [])
    if not b or not c:
        continue
    m, unit = mode[key]
    higher = m == "thrpt"
    better = sum((x > y) if higher else (x < y) for x in c for y in b) / (len(b) * len(c))
    fmt = lambda v: f"{statistics.median(v):.4g} [{min(v):.4g}, {max(v):.4g}]"
    print(f"| {key} | {unit} ({m}) | {len(b)}/{len(c)} | {fmt(b)} | {fmt(c)} | "
          f"{statistics.median(c) / statistics.median(b):.3f} | {better:.2f} |")
