#!/usr/bin/env python3
"""Derives summary.json and the README table from raw/runs.jsonl (#231). Standard library only."""
import json
import statistics
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (here / "raw" / "runs.jsonl").read_text().splitlines() if l.strip()]

summary = {}
for ds in sorted({r["dataset"] for r in rows}):
    cell = {}
    for arm in ("seq", "par"):
        rs = [r for r in rows if r["dataset"] == ds and r["arm"] == arm]
        ms = [r["build_ms"] for r in rs]
        cell[arm] = {
            "runs": len(rs),
            "build_ms_median": statistics.median(ms),
            "build_ms_min": min(ms),
            "build_ms_max": max(ms),
            "distinct_graph_sha256": len({r["graph_sha256"] for r in rs}),
            "recall_at_10": sorted({r["recall_at_10"] for r in rs}),
            "load1_range": [min(r["load1"] for r in rs), max(r["load1"] for r in rs)],
        }
    seq, par = cell["seq"], cell["par"]
    overlap = seq["build_ms_min"] <= par["build_ms_max"] and par["build_ms_min"] <= seq["build_ms_max"]
    cell["ranges_overlap"] = overlap
    cell["seq_over_par_median"] = None if overlap else seq["build_ms_median"] / par["build_ms_median"]
    summary[ds] = cell

(here / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

out = sys.stdout
out.write("| dataset | arm | runs | build ms median [min, max] | distinct graph.bin | recall@10 | load1 |\n")
out.write("|---|---|---|---|---|---|---|\n")
for ds, cell in summary.items():
    for arm in ("seq", "par"):
        c = cell[arm]
        out.write(
            f"| {ds} | {arm} | {c['runs']} | {c['build_ms_median']:.0f} "
            f"[{c['build_ms_min']:.0f}, {c['build_ms_max']:.0f}] | {c['distinct_graph_sha256']} | "
            f"{', '.join(f'{x:.4f}' for x in c['recall_at_10'])} | "
            f"{c['load1_range'][0]:.1f}-{c['load1_range'][1]:.1f} |\n"
        )
out.write("\n")
for ds, cell in summary.items():
    if cell["ranges_overlap"]:
        out.write(f"- {ds}: seq and par build-time ranges overlap: null.\n")
    else:
        out.write(f"- {ds}: seq/par median build time = {cell['seq_over_par_median']:.2f}x.\n")
