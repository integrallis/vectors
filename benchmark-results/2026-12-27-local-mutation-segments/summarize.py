#!/usr/bin/env python3
"""Recompute the structural and ranking results from retained raw observations."""
import csv
import gzip
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent


def xml(name):
    return ET.fromstring(gzip.decompress((ROOT / "raw" / (name + ".xml.gz")).read_bytes()))


def measured(name, marker):
    rows = []
    for output in xml(name).iter("system-out"):
        for line in (output.text or "").splitlines():
            if line.startswith(marker + " "):
                rows.append(dict(word.split("=", 1) for word in line.split()[1:]))
    return rows


def ranking(path):
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(path.read_bytes()).decode()), delimiter="\t"))
    result = {}
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "state", "query", "arm", "rank"))
        assert key not in result, key
        result[key] = (row["id"], row["scoreBits"])
    return result


baseline = measured("baseline-amortized", "MUTATION_AMORTIZED")
candidate = measured("candidate-amortized", "MUTATION_AMORTIZED")
assert len(baseline) == len(candidate) == 4
amortized = []
for old, new in zip(baseline, candidate):
    assert (old["count"], old["incremental"]) == (new["count"], new["incremental"])
    steps = [r for r in measured("candidate-amortized", "MUTATION_STEP")
             if (r["count"], r["incremental"]) == (new["count"], new["incremental"])]
    assert sorted(int(r["step"]) for r in steps) == list(range(96))
    assert sum(int(r["written"]) for r in steps) == int(new["written"])
    assert int(new["written"]) < int(old["written"]) / 4
    amortized.append({"initialRecords": int(new["count"]), "incremental": new["incremental"] == "true",
                      "baselineBytes": int(old["written"]), "candidateBytes": int(new["written"]),
                      "reductionPercent": round(100 * (1 - int(new["written"]) / int(old["written"])), 3)})

earlier = ROOT.parent / "2026-12-19-incremental-shipping" / "published-scalar" / "rankings.tsv.gz"
old_ranks = ranking(earlier)
new_ranks = ranking(ROOT / "published-scalar" / "rankings.tsv.gz")
assert len(old_ranks) == len(new_ranks) == 15360
assert old_ranks == new_ranks
simd = ranking(ROOT / "published-simd" / "rankings.tsv.gz")
simd_scores = 0
for key, value in simd.items():
    if key[3] == "producer":
        continue
    producer = simd[key[:3] + ("producer",) + key[4:]]
    assert value[0] == producer[0]
    simd_scores += value[1] != producer[1]

tests = {}
for path in sorted((ROOT / "raw").glob("*.xml.gz")):
    r = ET.fromstring(gzip.decompress(path.read_bytes()))
    tests[path.name] = {k: int(r.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    if path.name.startswith("candidate-"):
        assert tests[path.name]["failures"] == tests[path.name]["errors"] == tests[path.name]["skipped"] == 0

shipping = []
for output in xml("candidate-scalar-IncrementalShippingContractTest").iter("system-out"):
    for line in (output.text or "").splitlines():
        if line.startswith("SHIPPING_BYTES "):
            shipping.append(json.loads(line.removeprefix("SHIPPING_BYTES ")))
assert len(shipping) == 12

summary = {"amortized": amortized, "scalarRankingRowsEqualToPriorBaseline": len(new_ranks),
           "simdFollowerScoreRowsDifferentFromProducer": simd_scores, "tests": tests,
           "shippingObservations": shipping,
           "claims": "Application payload bytes on a hard-link filesystem; no latency or provider-cost claim."}
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
