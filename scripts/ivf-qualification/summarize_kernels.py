#!/usr/bin/env python3
"""Complete-matrix validation and descriptive summaries for #262; no policy tuning."""
import argparse
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

ARMS = ("off", "current", "packed-query", "gather128", "sidecar")
COLUMN_ARMS = ("off", "current", "sidecar", "columns-scalar", "columns-simd")
EXPERIMENTS = {"kernels": ARMS, "columns": COLUMN_ARMS}
CASES = ("siftsmall", "fashion10k", "gist10k", "synthetic-dominant4")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def p95(values):
    return sorted(values)[math.ceil(len(values) * .95) - 1]


def raw_bytes(path):
    compressed = path.with_name(path.name + ".gz")
    if path.exists() and compressed.exists():
        raise ValueError("ambiguous plain/compressed evidence")
    return path.read_bytes() if path.exists() else gzip.decompress(compressed.read_bytes())


def validate(records, smoke=False, arms=ARMS):
    runtime = [r for r in records if r["kind"] == "runtime"]
    if (len(runtime) != 1 or records[0] != runtime[0]
            or records[-1] != {"kind": "complete"}
            or sum(r["kind"] == "complete" for r in records) != 1):
        raise ValueError("one runtime and final completion marker required")
    r = runtime[0]
    if arms not in (ARMS, COLUMN_ARMS) or ("arms" in r and tuple(r["arms"]) != arms):
        raise ValueError("unexpected experiment arms")
    if arms == COLUMN_ARMS and "arms" not in r:
        raise ValueError("column experiment identity required")
    if arms == COLUMN_ARMS and (r.get("column_float_bits") != (128 if r["simd"] else 0)
                                or r.get("column_double_bits") != (256 if r["simd"] else 0)):
        raise ValueError("column SIMD widths differ from protocol")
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
            if (any(type(item[f]) is not int for f in ("ns", "allocated", "full", "rejected", "correct"))
                    or item["ns"] <= 0 or item["allocated"] < -1 or item["full"] < 0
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
                    or item["attempts"] > item["scored"] + item["rejected"]
                    or item["coordinates"] != item["attempts"] * item["keys"]
                    or min(item["elapsed_ns"], item["bound_ns"], item["score_ns"]) < 0
                    or item["bound_ns"] + item["score_ns"] > item["elapsed_ns"]):
                raise ValueError("invalid profile accounting")
            if arms == COLUMN_ARMS:
                physical = item.get("physical_coordinates", -1)
                extra = 16 * 3 * item["keys"] if item["arm"] == "columns-simd" and r["simd"] else 0
                if not item["coordinates"] <= physical <= item["coordinates"] + extra:
                    raise ValueError("invalid physical-coordinate accounting")
        elif kind == "build":
            key = (item["keys"], item["arm"])
            if key in builds:
                raise ValueError("duplicate build")
            builds[key] = item
            expected_bytes = 4 * r["rows"] * item["keys"] if item["arm"] == "sidecar" else 0
            if item["arm"].startswith("columns-"):
                stored = item.get("stored_rows", -1)
                if (stored % 4 or not r["rows"] <= stored <= r["rows"] + 16 * 3
                        or item.get("map_bytes") != 8 * r["rows"]):
                    raise ValueError("invalid column padding/map accounting")
                expected_bytes = 4 * stored * item["keys"]
            if item["sidecar_payload_bytes"] != expected_bytes or item["ns"] < 0:
                raise ValueError("invalid sidecar/build cost")
        elif kind not in ("runtime", "keys", "training", "complete"):
            raise ValueError("unknown record")
    expected = {(k, q, p, a) for k in keys for q in range(r["queries"])
                for p in range(r["passes"]) for a in arms}
    if set(rows) != expected:
        raise ValueError("missing or extra query observations")
    if set(builds) != {(k, a) for k in keys for a in arms}:
        raise ValueError("missing or extra build observations")
    if set(profiles) != {(k, q, a) for k in keys for q in range(r["queries"]) for a in arms[1:]}:
        raise ValueError("missing or extra profile observations")
    for k in keys:
        for q in range(r["queries"]):
            first = rows[k, q, 0, "off"]
            for p in range(r["passes"]):
                baseline = rows[k, q, p, "off"]
                current = rows[k, q, p, "current"]
                if baseline["rejected"] != 0:
                    raise ValueError("off baseline pruned")
                for a in arms:
                    item = rows[k, q, p, a]
                    if (item["hits"] != first["hits"] or item["correct"] != first["correct"]
                            or item["full"] + item["rejected"] != baseline["full"]
                            or (a != "off" and item["rejected"] != current["rejected"])):
                        raise ValueError("exact parity or scoring-path count mismatch")
            for a in arms[1:]:
                diag = profiles[k, q, a]
                item = rows[k, q, 0, a]
                if diag["scored"] != item["full"] or diag["rejected"] != item["rejected"]:
                    raise ValueError("instrumentation changed scoring path")
    summary = []
    for k in keys:
        for a in arms:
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
            if arms == COLUMN_ARMS:
                summary[-1].update(map_bytes=builds[k, a]["map_bytes"],
                                   stored_rows=builds[k, a]["stored_rows"],
                                   physical_coordinates=sum(v["physical_coordinates"] for v in diag))
    return r, summary


def result_signature(records):
    """Independent forks must preserve the same fixed search, not just within-fork parity."""
    return {(r["keys"], r["q"], r["arm"]):
            (r["hits"], r["correct"], r["full"], r["rejected"])
            for r in records if r["kind"] == "query" and r["pass"] == 0}


def summarize(directory):
    directory = Path(directory)
    if not (directory / "COMPLETE").is_file() or (directory / "FAILED").exists():
        raise ValueError("complete successful attempt required")
    receipt = json.loads((directory / "run.json").read_text())
    experiment = receipt.get("experiment", "kernels")
    if experiment not in EXPERIMENTS:
        raise ValueError("unknown experiment")
    arms = EXPERIMENTS[experiment]
    expected = {(case, backend, fork) for case in CASES for backend in ("scalar", "simd") for fork in range(3)}
    observed, output, signatures = set(), [], {}
    for run in receipt["runs"]:
        key = (run["case"], run["backend"], run["fork"])
        if key in observed:
            raise ValueError("duplicate run")
        observed.add(key)
        relative = Path(run["file"])
        if relative.is_absolute() or len(relative.parts) != 1:
            raise ValueError("fork evidence must be a filename")
        path = directory / relative
        raw = raw_bytes(path)
        if hashlib.sha256(raw).hexdigest() != run["sha256"]:
            raise ValueError("unsafe path or modified evidence")
        if sha(path.with_suffix(".stderr")) != run["stderr_sha256"]:
            raise ValueError("modified runtime stderr")
        records = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        runtime, rows = validate(records) if arms == ARMS else validate(records, arms=arms)
        if runtime["simd"] != (run["backend"] == "simd") or runtime["fork"] != run["fork"]:
            raise ValueError("runtime/backend mismatch")
        group = (run["case"], run["backend"])
        signature = result_signature(records)
        if signatures.setdefault(group, signature) != signature:
            raise ValueError("independent forks changed results or scan accounting")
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
