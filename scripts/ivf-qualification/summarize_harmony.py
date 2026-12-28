#!/usr/bin/env python3
"""Validate complete fork records before selecting any index policy on calibration queries."""
import argparse
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def raw_bytes(path):
    compressed = path.with_name(path.name + ".gz")
    if path.exists() and compressed.exists():
        raise ValueError("ambiguous plain/compressed fork evidence")
    return path.read_bytes() if path.exists() else gzip.decompress(compressed.read_bytes())


def validate(records):
    if not records or records[-1] != {"kind": "complete"}:
        raise ValueError("incomplete fork")
    runtime = [r for r in records if r["kind"] == "runtime"]
    if len(runtime) != 1 or records[0] != runtime[0]:
        raise ValueError("missing/duplicate runtime record")
    runtime = runtime[0]
    keys, queries, passes = runtime["keys"], runtime["queries"], runtime["passes"]
    if not keys or keys != sorted(set(keys)) or min(keys) < 1 or max(keys) > runtime["dimension"]:
        raise ValueError("invalid key sweep")
    if queries < 2 or queries % 2 or passes < 1:
        raise ValueError("invalid query/pass dimensions")
    if runtime["simd"] != (runtime["vector_bits"] > 0):
        raise ValueError("runtime vector width mismatch")
    if sum(r["kind"] == "complete" for r in records) != 1:
        raise ValueError("duplicate completion record")
    builds = [r for r in records if r["kind"] == "build"]
    metadata = [r for r in records if r["kind"] == "metadata"]
    if len(builds) != 1 or sorted(r["keys"] for r in metadata) != keys:
        raise ValueError("missing/duplicate build metadata")
    if any(r["ns"] < 0 or r["bytes"] < 0 for r in builds + metadata):
        raise ValueError("negative build accounting")
    rows, diagnostics = {}, {}
    expected_hits = {}
    expected_recall = {}
    for r in records:
        kind = r["kind"]
        if kind == "query":
            identity = (r["keys"], r["q"], r["pass"])
            if identity in rows:
                raise ValueError("duplicate query observation")
            if r["off_hits"] != r["hits"]:
                raise ValueError("ranked ordinal/score parity failed")
            if len(r["hits"]) != r["k"] or len({h[0] for h in r["hits"]}) != r["k"]:
                raise ValueError("invalid ranked hits")
            if expected_hits.setdefault(r["q"], r["hits"]) != r["hits"]:
                raise ValueError("fixed query results changed across keys/passes")
            if r["off_full"] != r["on_full"] + r["rejected"] or min(
                    r["off_full"], r["on_full"], r["rejected"]) < 0:
                raise ValueError("invalid full-score/rejection accounting")
            if not 0 <= r["correct"] <= r["k"] or any(
                    not isinstance(r[field], int) or r[field] <= 0 for field in ["off_ns", "on_ns"]):
                raise ValueError("invalid recall or latency")
            if expected_recall.setdefault(r["q"], (r["correct"], r["k"])) != (r["correct"], r["k"]):
                raise ValueError("fixed query recall changed across keys/passes")
            if r["off_first"] != ((r["q"] + r["pass"]) % 2 == 0):
                raise ValueError("arm order changed")
            rows[identity] = r
        elif kind == "diagnostic":
            identity = (r["keys"], r["q"])
            if identity in diagnostics:
                raise ValueError("duplicate diagnostic")
            hist = r["batches"]
            if len(hist) != 65 or hist[0] != 0 or any(v < 0 for v in hist):
                raise ValueError("invalid batch histogram")
            if sum(i * count for i, count in enumerate(hist)) != r["scored"]:
                raise ValueError("batch score accounting failed")
            if not 0 <= r["rejected"] <= r["attempted"] <= r["scored"] + r["rejected"]:
                raise ValueError("invalid attempted-bound accounting")
            diagnostics[identity] = r
        elif kind not in {"runtime", "build", "metadata", "complete"}:
            raise ValueError("unknown record kind")
    expected = {(key, q, p) for key in keys for q in range(queries) for p in range(passes)}
    if rows.keys() != expected or diagnostics.keys() != {(key, q) for key in keys for q in range(queries)}:
        raise ValueError("missing/extra query or diagnostic")
    for (key, q, _), row in rows.items():
        diagnostic = diagnostics[key, q]
        if row["on_full"] != diagnostic["scored"] or row["rejected"] != diagnostic["rejected"]:
            raise ValueError("timed/diagnostic accounting diverged")
    return runtime, rows, diagnostics


def metrics(rows):
    off = [r["off_ns"] for r in rows]
    on = [r["on_ns"] for r in rows]
    by_query = {}
    for r in rows:
        by_query.setdefault(r["q"], []).append(r)
    helped = sum(statistics.median(r["on_ns"] for r in rs)
                 < statistics.median(r["off_ns"] for r in rs) for rs in by_query.values())
    hurt = sum(statistics.median(r["on_ns"] for r in rs)
               > statistics.median(r["off_ns"] for r in rs) for rs in by_query.values())
    return {"off_median_ns": statistics.median(off), "on_median_ns": statistics.median(on),
            "off_p95_ns": percentile(off, .95), "on_p95_ns": percentile(on, .95),
            "median_ratio": statistics.median(on) / statistics.median(off),
            "p95_ratio": percentile(on, .95) / percentile(off, .95),
            "recall": sum(r["correct"] for r in rows) / sum(r["k"] for r in rows),
            "helped_fraction": helped / len(by_query), "hurt_fraction": hurt / len(by_query)}


def summarize_forks(forks):
    validated = [validate(records) for records in forks]
    if len(validated) != 3:
        raise ValueError("three independent forks required")
    runtime = validated[0][0]
    if any(other != runtime for other, _, _ in validated):
        raise ValueError("fork runtime/config mismatch")
    baseline = {q: (row["hits"], row["correct"]) for (_, q, _), row in validated[0][1].items()}
    if any((row["hits"], row["correct"]) != baseline[q]
           for _, rows, _ in validated for (_, q, _), row in rows.items()):
        raise ValueError("ranked results or recall changed across forks")
    split = runtime["queries"] // 2
    result = {"runtime": runtime, "fixed": {}}
    for key in runtime["keys"]:
        result["fixed"][str(key)] = {}
        for name, predicate in [("calibration", lambda q: q < split), ("held_out", lambda q: q >= split)]:
            result["fixed"][str(key)][name] = [
                metrics([r for (k, q, _), r in rows.items() if k == key and predicate(q)])
                for _, rows, _ in validated]
    selected = next((key for key in runtime["keys"] if all(
        row["median_ratio"] <= .95 and row["p95_ratio"] <= .95
        for row in result["fixed"][str(key)]["calibration"])), 0)
    result["selected_keys"] = selected
    result["selection_rule"] = "smallest key count with >=5% median and p95 gains in all calibration forks"
    result["selected_held_out"] = result["fixed"][str(selected)]["held_out"] if selected else {
        "policy": "off", "median_ratio": 1.0, "p95_ratio": 1.0}
    result["selected_held_out_gains_in_every_fork"] = bool(selected) and all(
        r["median_ratio"] < 1 and r["p95_ratio"] < 1 for r in result["selected_held_out"])
    result["scope"] = "shared-host diagnostic; no production opt-in or query-adaptive policy qualified"
    return result


def summarize_directory(directory):
    receipt = json.loads((directory / "run.json").read_text())
    if not (directory / "COMPLETE").is_file() or (directory / "FAILED").exists():
        raise ValueError("runner incomplete")
    grouped = {}
    for entry in receipt["runs"]:
        relative = Path(entry["file"])
        if relative.is_absolute() or len(relative.parts) != 1:
            raise ValueError("fork evidence must be a filename")
        path = directory / relative
        raw = raw_bytes(path)
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("raw fork hash mismatch")
        if sha(path.with_suffix(".stderr")) != entry["stderr_sha256"]:
            raise ValueError("runtime stderr hash mismatch")
        records = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        group = (entry["case"], entry["backend"])
        if entry["fork"] in grouped.setdefault(group, {}):
            raise ValueError("duplicate fork identity")
        grouped[group][entry["fork"]] = records
    expected = {(name, backend) for name in receipt["cases"] for backend in ["scalar", "simd"]}
    if grouped.keys() != expected:
        raise ValueError("incomplete corpus/backend matrix")
    results = {}
    for (case, backend), forks in grouped.items():
        if set(forks) != {0, 1, 2}:
            raise ValueError("incomplete independent forks")
        result = summarize_forks([forks[i] for i in range(3)])
        if result["runtime"]["simd"] != (backend == "simd"):
            raise ValueError("requested backend not active")
        results[case + "/" + backend] = result
    return {"schema": 1, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_directory(args.directory), indent=2))
