#!/usr/bin/env python3
"""Check every retained ranking, generation hash and observation; report SIMD drift separately."""
import csv
import gzip
import json
from pathlib import Path


def summarize(root, arm):
    folder = root / arm
    with gzip.open(folder / "rankings.tsv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    expected = {(d, s, str(q), a, str(r))
                for d in ("glove-100-angular", "fashion-mnist-784-euclidean")
                for s in ("initial", "append", "replace", "delete")
                for q in range(64) for a in ("producer", "legacy", "chunked") for r in range(10)}
    indexed = {(r["dataset"], r["state"], r["query"], r["arm"], r["rank"]): r for r in rows}
    if len(rows) != len(expected) or set(indexed) != expected:
        raise ValueError("missing or duplicated ranking rows")
    differences = []
    for d, state, query, source in {key[:4] for key in expected}:
        if len({indexed[(d, state, query, source, str(rank))]["id"] for rank in range(10)}) != 10:
            raise ValueError("duplicate IDs within a ranking")
    for key, row in indexed.items():
        d, state, query, source, rank = key
        reference = indexed[(d, state, query, "producer", rank)]
        if row["id"] != reference["id"]:
            raise ValueError("ordered document IDs differ")
        if row["scoreBits"] != reference["scoreBits"]:
            differences.append({"dataset": d, "state": state, "query": int(query),
                "arm": source, "rank": int(rank), "id": row["id"],
                "producerBits": int(reference["scoreBits"]), "followerBits": int(row["scoreBits"])})
    observations = list(csv.DictReader((folder / "observations.tsv").open(), delimiter="\t"))
    states = {(key[0], key[1]) for key in expected}
    counts = {"initial": "4096", "append": "4097", "replace": "4097", "delete": "4096"}
    if (len(observations) != 8 or {(r["dataset"], r["state"]) for r in observations} != states
            or any(r["parity"] != "true" or r["queries"] != "64"
                   or r["documents"] != counts[r["state"]] for r in observations)):
        raise ValueError("incomplete observation states")
    hashes = json.loads((folder / "generation-hashes.json").read_text())
    if (set(hashes) != {d + "/" + state for d, state in states}
            or any(v["producer"] != v["legacy"] or v["producer"] != v["chunked"] for v in hashes.values())):
        raise ValueError("generation bytes differ")
    if arm == "published-scalar" and differences:
        raise ValueError("strict scalar score-bit gate failed")
    return {"arm": arm, "rankRows": len(rows), "states": len(observations),
            "exactFilesAndOrderedIds": True, "scoreDifferences": differences,
            "exactScoreBits": not differences}


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    print(json.dumps([summarize(root, arm) for arm in ("published-simd", "published-scalar")], indent=2))
