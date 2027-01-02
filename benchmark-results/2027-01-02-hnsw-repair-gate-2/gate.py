#!/usr/bin/env python3
"""The #282 correct-baseline gate (PROTOCOL.md). Usage: gate.py raw/<run> [raw/<run> ...].

Reads the frozen harness's observations.tsv files and prints, for each run and cell, the gate that
applies and its outcome. Exit status 0 iff every realistic cell passes in every run and the
candidate (B) leaves no record unreachable in any cell.
"""
import glob, os, statistics, sys

REALISTIC = {"fashion-20000", "glove-60000"}
# Frozen budgets: 1.10 x the pre-#279 (3dd5b659) A median in ms from the committed Run 1 record,
# benchmark-results/2027-01-02-hnsw-repair-fix-requal/results.md, for the realistic cells whose
# pre-#279 graph is not fully reachable. Scaled by the host factor below.
BASE_MEDIAN_MS = {
    ("fashion-20000", "sequential"): 16395.6,
    ("fashion-20000", "lockBased"): 5901.3,
    ("fashion-20000", "deterministic"): 6024.7,
    ("fashion-20000", "merge"): 139.5,
    ("glove-60000", "lockBased"): 7110.7,
}
BUDGET_RATIO = 1.10
# Host factor: this run's A median of glove-60000 sequential (untouched by the repair, reachable in
# every arm) over the same cell in that record (34713.3 ms).
HOST_CELL, HOST_REF_MS = ("glove-60000", "sequential"), 34713.3
MS_SCALE_MS, MIN_DELTA_MS = 1000.0, 10.0


def load(run):
    fork_medians, unreachable = {}, {}
    for path in sorted(glob.glob(os.path.join(run, "*-fork*/observations.tsv"))):
        arm = os.path.basename(os.path.dirname(path)).split("-")[0]
        cells = {}
        with open(path) as f:
            next(f)
            for line in f:
                dataset, builder, phase, _i, nanos, unr, _h = line.rstrip("\n").split("\t")
                if phase != "measured":
                    continue
                cells.setdefault((dataset, builder), []).append(int(nanos) / 1e6)
                u = unreachable.setdefault((dataset, builder), {})
                u[arm] = max(u.get(arm, 0), int(unr))
        for cell, values in cells.items():
            fork_medians.setdefault(cell, {}).setdefault(arm, []).append(statistics.median(values))
    return fork_medians, unreachable


def main():
    ok = True
    for run in sys.argv[1:]:
        fm, unr = load(run)
        host = statistics.median(fm[HOST_CELL]["A"]) / HOST_REF_MS
        print(f"## {run}  host factor {host:.3f}")
        print("| dataset | builder | class | gate | A ms | B ms | B/A | delta ms | P(B slower) | budget ms | result | unreachable A / B |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for cell in sorted(fm):
            a, b = fm[cell].get("A", []), fm[cell].get("B", [])
            if not a or not b:
                continue
            am, bm = statistics.median(a), statistics.median(b)
            ratio, delta = bm / am, bm - am
            p = sum(x > y for x in b for y in a) / (len(a) * len(b))
            disjoint_slower = min(b) > max(a)
            ua, ub = unr[cell].get("A"), unr[cell].get("B")
            realistic = cell[0] in REALISTIC
            budget = ""
            if ua == 0:
                gate = "ratio"
                material = ratio > 1.10 and (p >= 0.9 or disjoint_slower)
                if am < MS_SCALE_MS:
                    gate = "ratio+delta"
                    material = material and delta > MIN_DELTA_MS
                passed = not material
            elif cell in BASE_MEDIAN_MS:
                gate = "budget"
                limit = BUDGET_RATIO * BASE_MEDIAN_MS[cell] * host
                budget = f"{limit:.1f}"
                passed = bm <= limit
            else:
                gate = "none (baseline unreachable, no budget)"
                passed = None
            if ub != 0:
                passed = False
            cls = "realistic" if realistic else "diagnostic"
            result = {True: "pass", False: "FAIL", None: "n/a"}[passed]
            if realistic and passed is not True:
                ok = False
            if not realistic:
                result += " (diagnostic)"
                if ub != 0:
                    ok = False
            print(f"| {cell[0]} | {cell[1]} | {cls} | {gate} | {am:.1f} | {bm:.1f} | {ratio:.3f} | {delta:.1f} | {p:.2f} | {budget} | {result} | {ua} / {ub} |")
        print()
    print("QUALIFIES" if ok else "DOES NOT QUALIFY")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
