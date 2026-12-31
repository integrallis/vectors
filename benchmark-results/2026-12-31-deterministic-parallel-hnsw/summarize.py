#!/usr/bin/env python3
"""Derives summary.json and the README tables from raw/runs.jsonl (#274), applying PROTOCOL.md."""
import json, statistics, sys
from pathlib import Path

here = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (here / "raw" / "runs.jsonl").read_text().splitlines() if l.strip()]
nproc = max(r["nproc"] for r in rows)
summary, out = {}, sys.stdout
for ds in sorted({r["dataset"] for r in rows}):
    timed = {a: [r for r in rows if r["dataset"] == ds and r["arm"] == a and r["threads"] == nproc] for a in ("lock", "det")}
    cell = {}
    for arm, rs in timed.items():
        ms = [r["build_ms"] for r in rs]
        efs = list(rs[0]["recall_at_10"].keys())
        cell[arm] = {
            "runs": len(rs),
            "build_ms": {"median": statistics.median(ms), "min": min(ms), "max": max(ms)},
            "distinct_graph_sha256": len({r["graph_sha256"] for r in rs}),
            "recall_at_10": {ef: {"mean": statistics.mean(r["recall_at_10"][ef] for r in rs),
                                  "min": min(r["recall_at_10"][ef] for r in rs),
                                  "max": max(r["recall_at_10"][ef] for r in rs)} for ef in efs},
            "expanded_per_query_mean": {ef: statistics.mean(r["expanded_per_query"][ef] for r in rs) for ef in efs},
            "load1": [min(r["load1"] for r in rs), max(r["load1"] for r in rs)],
        }
    lock, det = cell["lock"], cell["det"]
    overlap = det["build_ms"]["min"] <= lock["build_ms"]["max"] and lock["build_ms"]["min"] <= det["build_ms"]["max"]
    ratio = det["build_ms"]["median"] / lock["build_ms"]["median"]
    cell["det_over_lock_median"] = ratio
    cell["build_time_no_slower"] = overlap or ratio <= 1.05
    cell["recall_equal"] = all(det["recall_at_10"][ef]["mean"] >= lock["recall_at_10"][ef]["min"] - 0.002 for ef in det["recall_at_10"])
    dets = [r for r in rows if r["dataset"] == ds and r["arm"] == "det"]
    cell["det_hashes_by_threads"] = {str(t): sorted({r["graph_sha256"] for r in dets if r["threads"] == t}) for t in sorted({r["threads"] for r in dets})}
    cell["thread_count_independent"] = len({r["graph_sha256"] for r in dets}) == 1
    summary[ds] = cell
summary["_decision"] = {
    "propose_default": all(c["build_time_no_slower"] and c["recall_equal"] for k, c in summary.items() if not k.startswith("_"))
}
(here / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

out.write(f"Timed arms at T={nproc} threads.\n\n")
out.write("| dataset | arm | runs | build s median [min, max] | distinct graphs | det/lock median |\n|---|---|---|---|---|---|\n")
for ds, c in summary.items():
    if ds.startswith("_"): continue
    for arm in ("lock", "det"):
        b = c[arm]["build_ms"]
        out.write(f"| {ds} | {arm} | {c[arm]['runs']} | {b['median']/1e3:.2f} [{b['min']/1e3:.2f}, {b['max']/1e3:.2f}] | {c[arm]['distinct_graph_sha256']} | {'' if arm=='lock' else format(c['det_over_lock_median'], '.3f')} |\n")
out.write("\n| dataset | efSearch | lock recall@10 mean [min, max] | det recall@10 mean [min, max] | lock expanded | det expanded |\n|---|---|---|---|---|---|\n")
for ds, c in summary.items():
    if ds.startswith("_"): continue
    for ef in c["lock"]["recall_at_10"]:
        l, d = c["lock"]["recall_at_10"][ef], c["det"]["recall_at_10"][ef]
        out.write(f"| {ds} | {ef} | {l['mean']:.4f} [{l['min']:.4f}, {l['max']:.4f}] | {d['mean']:.4f} [{d['min']:.4f}, {d['max']:.4f}] | {c['lock']['expanded_per_query_mean'][ef]:.1f} | {c['det']['expanded_per_query_mean'][ef]:.1f} |\n")
out.write("\n")
for ds, c in summary.items():
    if ds.startswith("_"): continue
    out.write(f"- {ds}: build time no slower within noise: {c['build_time_no_slower']}; recall equal: {c['recall_equal']}; det graph hash identical at threads {list(c['det_hashes_by_threads'])}: {c['thread_count_independent']}.\n")
out.write(f"- Propose as default (both datasets pass both rules): {summary['_decision']['propose_default']}.\n")
