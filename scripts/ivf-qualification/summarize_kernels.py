#!/usr/bin/env python3
"""Complete-matrix validation and descriptive summaries for #262; no policy tuning."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

ARMS = ("off", "current", "packed-query", "gather128", "sidecar")
CASES = ("siftsmall", "fashion10k", "gist10k", "synthetic-dominant4")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def p95(values):
    return sorted(values)[math.ceil(len(values) * .95) - 1]


def validate(records, smoke=False):
    runtime = [r for r in records if r["kind"] == "runtime"]
    if len(runtime) != 1 or records[-1] != {"kind": "complete"}:
        raise ValueError("one runtime and final completion marker required")
    r = runtime[0]
    if not smoke and (r["rows"] != 10000 or r["queries"] != 100
                      or r["warmup"] != 3 or r["passes"] != 5 or r["fork"] not in range(3)):
        raise ValueError("unexpected protocol shape")
    keys = sorted({n for n in (4, 16, 32, r["dimension"] // 8) if 0 < n <= r["dimension"]})
    if r["keys"] != keys:
        raise ValueError("key counts differ from protocol")
    if r["gather_bits"] != (128 if r["simd"] else 0):
        raise ValueError("unexpected gather execution")
    rows, profiles, builds = {}, {}, {}
    for item in records:
        kind = item["kind"]
        if kind == "query":
            key = (item["keys"], item["q"], item["pass"], item["arm"])
            if key in rows:
                raise ValueError("duplicate query")
            rows[key] = item
            hits = item["hits"]
            if (item["ns"] < 0 or item["allocated"] < -1 or item["full"] < 0
                    or item["rejected"] < 0 or not 0 <= item["correct"] <= 10
                    or len(hits) != 10 or len({h[0] for h in hits}) != 10
                    or any(not 0 <= h[0] < r["rows"] for h in hits)):
                raise ValueError("invalid query counters/hits")
        elif kind == "profile":
            key = (item["keys"], item["q"], item["arm"])
            if key in profiles:
                raise ValueError("duplicate profile")
            profiles[key] = item
            occupancy = item["occupancy"]
            if (len(occupancy) != 65 or any(n < 0 for n in occupancy)
                    or occupancy[0] != 0
                    or sum(i * n for i, n in enumerate(occupancy)) != item["scored"]
                    or item["attempts"] < item["rejected"]
                    or item["coordinates"] != item["attempts"] * item["keys"]
                    or min(item["elapsed_ns"], item["bound_ns"], item["score_ns"]) < 0
                    or item["bound_ns"] + item["score_ns"] > item["elapsed_ns"]):
                raise ValueError("invalid profile accounting")
        elif kind == "build":
            key = (item["keys"], item["arm"])
            if key in builds:
                raise ValueError("duplicate build")
            builds[key] = item
            expected_bytes = 4 * r["rows"] * item["keys"] if item["arm"] == "sidecar" else 0
            if item["sidecar_payload_bytes"] != expected_bytes or item["ns"] < 0:
                raise ValueError("invalid sidecar/build cost")
        elif kind not in ("runtime", "keys", "training", "complete"):
            raise ValueError("unknown record")
    expected = {(k, q, p, a) for k in keys for q in range(r["queries"])
                for p in range(r["passes"]) for a in ARMS}
    if set(rows) != expected:
        raise ValueError("missing or extra query observations")
    if set(builds) != {(k, a) for k in keys for a in ARMS}:
        raise ValueError("missing or extra build observations")
    if set(profiles) != {(k, q, a) for k in keys for q in range(r["queries"]) for a in ARMS[1:]}:
        raise ValueError("missing or extra profile observations")
    for k in keys:
        for q in range(r["queries"]):
            first = rows[k, q, 0, "off"]
            for p in range(r["passes"]):
                baseline = rows[k, q, p, "off"]
                current = rows[k, q, p, "current"]
                if baseline["rejected"] != 0:
                    raise ValueError("off baseline pruned")
                for a in ARMS:
                    item = rows[k, q, p, a]
                    if (item["hits"] != first["hits"] or item["correct"] != first["correct"]
                            or item["full"] + item["rejected"] != baseline["full"]
                            or (a != "off" and item["rejected"] != current["rejected"])):
                        raise ValueError("exact parity or scoring-path count mismatch")
            for a in ARMS[1:]:
                diag = profiles[k, q, a]
                item = rows[k, q, 0, a]
                if diag["scored"] != item["full"] or diag["rejected"] != item["rejected"]:
                    raise ValueError("instrumentation changed scoring path")
    summary = []
    for k in keys:
        for a in ARMS:
            selected = [v for (kk, _, _, aa), v in rows.items() if kk == k and aa == a]
            diag = [v for (kk, _, aa), v in profiles.items() if kk == k and aa == a]
            ns = [v["ns"] for v in selected]
            allocations = [v["allocated"] for v in selected]
            summary.append({
                "keys": k, "arm": a, "median_ns": statistics.median(ns), "p95_ns": p95(ns),
                "throughput_queries_s": len(ns) * 1e9 / sum(ns),
                "median_thread_allocated_bytes": statistics.median(allocations) if min(allocations) >= 0 else None,
                "recall_at_10": sum(v["correct"] for v in selected) / (10 * len(selected)),
                "build_ns": builds[k, a]["ns"],
                "sidecar_payload_bytes": builds[k, a]["sidecar_payload_bytes"],
                "instrumented_total_ns": sum(v["elapsed_ns"] for v in diag),
                "instrumented_bound_ns": sum(v["bound_ns"] for v in diag),
                "instrumented_full_score_ns": sum(v["score_ns"] for v in diag),
                "bound_attempts": sum(v["attempts"] for v in diag),
                "coordinates": sum(v["coordinates"] for v in diag),
                "rejected": sum(v["rejected"] for v in diag),
                "batch_occupancy": [sum(v["occupancy"][i] for v in diag) for i in range(65)],
            })
    return r, summary


def summarize(directory):
    directory = Path(directory)
    if not (directory / "COMPLETE").is_file() or (directory / "FAILED").exists():
        raise ValueError("complete successful attempt required")
    receipt = json.loads((directory / "run.json").read_text())
    expected = {(case, backend, fork) for case in CASES for backend in ("scalar", "simd") for fork in range(3)}
    observed, output = set(), []
    for run in receipt["runs"]:
        key = (run["case"], run["backend"], run["fork"])
        if key in observed:
            raise ValueError("duplicate run")
        observed.add(key)
        path = directory / run["file"]
        if path.parent != directory or sha(path) != run["sha256"]:
            raise ValueError("unsafe path or modified evidence")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        runtime, rows = validate(records)
        if runtime["simd"] != (run["backend"] == "simd") or runtime["fork"] != run["fork"]:
            raise ValueError("runtime/backend mismatch")
        output.append({"case": run["case"], "backend": run["backend"], "fork": run["fork"],
                       "runtime": runtime, "rows": rows})
    if observed != expected:
        raise ValueError("24 independent JVM runs required")
    return {"scope": "shared-host heap diagnostics; no default or production change",
            "commit": receipt["commit"], "runs": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
