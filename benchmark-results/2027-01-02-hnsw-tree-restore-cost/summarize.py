#!/usr/bin/env python3
"""Derives the #294 table from raw/<run>/ (PROTOCOL.md). Usage: summarize.py raw/<run>."""
import glob, os, statistics, sys

run = sys.argv[1]
fork_medians = {}   # (dataset, phase, b) -> arm -> [median nanos per fork]
tree = {}           # arm -> set of (treeFile, treeBytes>0) seen on measured rows
for path in sorted(glob.glob(os.path.join(run, "*-fork*/observations.tsv"))):
    arm = os.path.basename(os.path.dirname(path)).split("-")[0]
    cells = {}
    with open(path) as f:
        next(f)
        for line in f:
            dataset, phase, b, kind, _i, nanos, tree_file, tree_bytes = line.rstrip("\n").split("\t")
            if kind != "measured":
                continue
            key = (dataset, phase, "all" if phase == "reopen" else b)
            cells.setdefault(key, []).append(int(nanos))
            tree.setdefault(arm, set()).add((tree_file, int(tree_bytes) > 0))
    for cell, values in cells.items():
        fork_medians.setdefault(cell, {}).setdefault(arm, []).append(statistics.median(values))

order = {"reopen": 0, "copyingAppend": 1, "inPlaceAppend": 2}
print("| dataset | phase | b | forks A/B | A median ms [min, max] | B median ms [min, max] | B/A | P(B slower) | verdict |")
print("|---|---|---|---|---|---|---|---|---|")
for cell in sorted(fork_medians, key=lambda c: (c[0], order[c[1]], 0 if c[2] == "all" else int(c[2]))):
    a, b = fork_medians[cell].get("A", []), fork_medians[cell].get("B", [])
    if not a or not b:
        continue
    ratio = statistics.median(b) / statistics.median(a)
    p = sum(x > y for x in b for y in a) / (len(a) * len(b))
    disjoint = max(a) < min(b) or max(b) < min(a)
    material = ratio > 1.10 and (p >= 0.9 or (disjoint and min(b) > max(a)))
    verdict = "MATERIAL" if material else ("faster" if (p <= 0.1 or (disjoint and max(b) < min(a))) else "ok")
    ms = lambda v: f"{statistics.median(v)/1e6:.2f} [{min(v)/1e6:.2f}, {max(v)/1e6:.2f}]"
    print(f"| {cell[0]} | {cell[1]} | {cell[2]} | {len(a)}/{len(b)} | {ms(a)} | {ms(b)} | {ratio:.3f} | {p:.2f} | {verdict} |")
print()
for arm in sorted(tree):
    print(f"arm {arm}: (graph-tree.bin present, non-empty) seen = {sorted(tree[arm])}")
