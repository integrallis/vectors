#!/usr/bin/env python3
"""Export only cached, predeclared inputs. Never download, overwrite or skip a missing vector."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

MODEL = "org.modeljars.huggingface:ggml-org.embeddinggemma-300m-gguf.q8_0:3.0.0-q8_0.1"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def cache_read(path):
    """Memory cache v1: ASCII digest via writeUTF, then big-endian dimension/floats."""
    result = {}
    vector_bytes = {}
    with path.open("rb") as stream:
        while True:
            length = stream.read(2)
            if not length:
                return result
            if len(length) != 2:
                raise ValueError("truncated cache key length")
            size = struct.unpack(">H", length)[0]
            if size != 32:
                raise ValueError("expected 32-byte ASCII cache digest")
            key = stream.read(size).decode("ascii")
            if len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
                raise ValueError("invalid cache key")
            dimension_bytes = stream.read(4)
            if len(dimension_bytes) != 4:
                raise ValueError("truncated cache dimension")
            dimension = struct.unpack(">i", dimension_bytes)[0]
            if dimension != 768:
                raise ValueError("expected EmbeddingGemma-300M 768 dimensions")
            raw = stream.read(4 * dimension)
            if len(raw) != 4 * dimension:
                raise ValueError("truncated cache vector")
            vector = struct.unpack(">" + "f" * dimension, raw)
            if not all(map(math.isfinite, vector)):
                raise ValueError("nonfinite cached vector")
            if key in vector_bytes and vector_bytes[key] != raw:
                raise ValueError("conflicting cache vectors")
            result[key] = vector
            vector_bytes[key] = raw


def hotpot_vectors(dataset, cache):
    records = json.loads(dataset.read_text())[:100]
    if len(records) != 100:
        raise ValueError("100 fixed HotpotQA questions required")
    passages, questions = {}, []
    for record in records:
        # Match SupportingFactsEvalSet's per-question duplicate-title handling.
        documents = {}
        for title, sentences in record["context"]:
            documents[title] = title + "." + "".join(" " + s.strip() for s in sentences)
        for text in documents.values():
            passages.setdefault(text_key(text), text)
        questions.append((record["_id"], text_key(record["question"])))
    required = set(passages) | {key for _, key in questions}
    missing = required - cache.keys()
    if missing:
        raise ValueError(f"{len(missing)} fixed inputs missing from supplied cache")
    return ([cache[key] for key in passages], [cache[key] for _, key in questions],
            {"passage_digests": list(passages), "queries": questions})


class JavaRandom:
    def __init__(self, seed):
        self.seed = (seed ^ 0x5DEECE66D) & ((1 << 48) - 1)

    def next_float(self):
        self.seed = (self.seed * 0x5DEECE66D + 0xB) & ((1 << 48) - 1)
        return (self.seed >> 24) / float(1 << 24)


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def synthetic_vectors():
    rng = JavaRandom(42)
    for _ in range(256 * 960):
        rng.next_float()
    # Round the noise constant and product exactly as Java float arithmetic does.
    rows = [[f32(rng.next_float() * (100.0 if d < 4 else f32(0.05)))
             for d in range(960)] for _ in range(10100)]
    return rows[:10000], rows[10000:]


def write_fbin(path, rows):
    if not len(rows) or not len(rows[0]):
        raise ValueError("empty input")
    dimension = len(rows[0])
    with path.open("xb") as out:
        out.write(struct.pack("<ii", len(rows), dimension))
        for row in rows:
            if len(row) != dimension or not all(map(math.isfinite, row)):
                raise ValueError("invalid vector")
            out.write(struct.pack("<" + "f" * dimension, *row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gist", type=Path, required=True)
    parser.add_argument("--hotpot", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Import before creating output; the optional dependency only decodes cached HDF5.
    import h5py
    args.output.mkdir(parents=True, exist_ok=False)
    source_hashes = {str(p.resolve()): sha(p) for p in
                     [args.gist, args.hotpot, args.embeddings, Path(__file__)]}
    expected = text_key(MODEL + "|768|v1") + ".vec"
    if args.embeddings.name != expected:
        raise ValueError("embedding cache filename does not match model/dimension/version")
    train, queries, selection = hotpot_vectors(args.hotpot, cache_read(args.embeddings))
    (args.output / "hotpot-selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    cases = []

    def export(name, train, queries):
        if len(train) > 10000 or len(queries) != 100:
            raise ValueError("unexpected frozen input size")
        entry = {"name": name, "rows": len(train), "query_count": len(queries),
                 "dimension": len(train[0])}
        for part, rows in [("train", train), ("queries", queries)]:
            path = args.output / (name + "-" + part + ".fbin")
            write_fbin(path, rows)
            entry[part] = {"file": path.name, "sha256": sha(path)}
        cases.append(entry)

    export("hotpot-gemma", train, queries)
    with h5py.File(args.gist, "r") as source:
        export("gist10k", source["train"][:10000], source["test"][:100])
    export("synthetic-dominant4", *synthetic_vectors())
    if any(sha(Path(path)) != digest for path, digest in source_hashes.items()):
        raise ValueError("source changed during export")
    manifest = {"schema": 1, "protocol": "HARMONY-PROTOCOL.md v1", "model": MODEL,
                "prefixes": "none", "source_sha256": source_hashes, "cases": cases,
                "selection_sha256": sha(args.output / "hotpot-selection.json"),
                "scope": "Euclidean index diagnostic; not end-to-end RAG quality"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
