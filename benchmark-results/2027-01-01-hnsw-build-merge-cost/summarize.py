#!/usr/bin/env python3
"""Derives the #282 table from raw/<run>/ (PROTOCOL.md). Usage: summarize.py raw/<run>."""
import glob, os, statistics, sys

run = sys.argv[1]
fork_medians = {}   # (dataset, builder) -> arm -> [median nanos per fork]
unreachable = {}    # (dataset, builder) -> arm -> max unreachable over measured builds
for path in sorted(glob.glob(os.path.join(run, "*-fork*/observations.tsv"))):
    arm = os.path.basename(os.path.dirname(path)).split("-")[0]
    cells = {}
    with open(path) as f:
        next(f)
        for line in f:
            dataset, builder, phase, _i, nanos, unr, _h = line.rstrip("\n").split("\t")
            if phase != "measured":
                continue
            cells.setdefault((dataset, builder), []).append(int(nanos))
            key = unreachable.setdefault((dataset, builder), {})
            key[arm] = max(key.get(arm, 0), int(unr))
    for cell, values in cells.items():
        fork_medians.setdefault(cell, {}).setdefault(arm, []).append(statistics.median(values))

print("| dataset | builder | forks A/B | A median ms [min, max] | B median ms [min, max] | B/A | P(B slower) | verdict | unreachable A / B |")
print("|---|---|---|---|---|---|---|---|---|")
for cell in sorted(fork_medians):
    a, b = fork_medians[cell].get("A", []), fork_medians[cell].get("B", [])
    if not a or not b:
        continue
    ratio = statistics.median(b) / statistics.median(a)
    p = sum(x > y for x in b for y in a) / (len(a) * len(b))
    disjoint = max(a) < min(b) or max(b) < min(a)
    material = ratio > 1.10 and (p >= 0.9 or (disjoint and min(b) > max(a)))
    verdict = "MATERIAL" if material else ("faster" if (p <= 0.1 or (disjoint and max(b) < min(a))) else "ok")
    ms = lambda v: f"{statistics.median(v)/1e6:.1f} [{min(v)/1e6:.1f}, {max(v)/1e6:.1f}]"
    u = unreachable[cell]
    print(f"| {cell[0]} | {cell[1]} | {len(a)}/{len(b)} | {ms(a)} | {ms(b)} | {ratio:.3f} | {p:.2f} | {verdict} | {u.get('A')} / {u.get('B')} |")
