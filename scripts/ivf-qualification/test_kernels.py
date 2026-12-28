"""Evidence validation must reject partial runs, changed results and misleading counters."""
import copy
import gzip
import hashlib
import json
import struct
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from summarize_kernels import ARMS, CASES, validate, summarize
from run_kernels import export_prefix


def fixture():
    result = [{"kind": "runtime", "rows": 128, "queries": 1, "dimension": 32,
               "keys": [4, 16, 32], "simd": True, "gather_bits": 128,
               "warmup": 1, "passes": 1, "fork": 0}]
    hits = [[i, -100 - i] for i in range(10)]
    for keys in (4, 16, 32):
        for arm in ARMS:
            result.append({"kind": "build", "keys": keys, "arm": arm, "ns": 100,
                           "sidecar_payload_bytes": 128 * 4 * keys if arm == "sidecar" else 0})
            result.append({"kind": "query", "keys": keys, "q": 0, "pass": 0, "arm": arm,
                           "ns": 100, "allocated": 0, "full": 128 if arm == "off" else 100,
                           "rejected": 0 if arm == "off" else 28, "correct": 10,
                           "hits": copy.deepcopy(hits)})
            if arm != "off":
                occupancy = [0] * 65
                occupancy[50] = 2
                result.append({"kind": "profile", "keys": keys, "q": 0, "arm": arm,
                               "elapsed_ns": 300, "bound_ns": 100, "score_ns": 100,
                               "attempts": 64, "coordinates": 64 * keys, "scored": 100,
                               "rejected": 28, "occupancy": occupancy})
    return result + [{"kind": "complete"}]


class EvidenceTest(unittest.TestCase):
    def test_valid_complete_slice_and_cost_scope(self):
        runtime, summary = validate(fixture(), smoke=True)
        self.assertEqual(15, len(summary))
        sidecar = next(r for r in summary if r["arm"] == "sidecar" and r["keys"] == 4)
        self.assertEqual(2048, sidecar["sidecar_payload_bytes"])
        self.assertEqual(100, sidecar["median_ns"])
        self.assertEqual(300, sidecar["instrumented_total_ns"])

    def test_missing_duplicate_and_extra_rows(self):
        good = fixture()
        index = next(i for i, r in enumerate(good) if r["kind"] == "query")
        for records in (good[:-1], good[:index] + good[index+1:],
                        good[:index] + [good[index]] + good[index:]):
            with self.assertRaises(ValueError):
                validate(records, smoke=True)

    def test_result_or_score_changes_are_not_tolerated(self):
        for column in (0, 1):
            records = fixture()
            row = next(r for r in records if r["kind"] == "query" and r["arm"] == "gather128")
            row["hits"][0][column] += 100 if column == 0 else 1
            with self.assertRaises(ValueError):
                validate(records, smoke=True)

    def test_invalid_timings_and_excess_bound_attempts(self):
        for value in (0, -1, True, 1.5, float("nan"), float("inf")):
            records = fixture()
            next(r for r in records if r["kind"] == "query")["ns"] = value
            with self.assertRaises(ValueError):
                validate(records, smoke=True)
        records = fixture()
        row = next(r for r in records if r["kind"] == "profile")
        row["attempts"] = row["scored"] + row["rejected"] + 1
        row["coordinates"] = row["attempts"] * row["keys"]
        with self.assertRaises(ValueError):
            validate(records, smoke=True)

    def test_archive_integrity_and_cross_fork_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = {"commit": "fixture", "runs": []}
            for case in CASES:
                for backend in ("scalar", "simd"):
                    for fork in range(3):
                        records = fixture()
                        records[0].update(fork=fork, simd=backend == "simd",
                                          gather_bits=128 if backend == "simd" else 0)
                        raw = "".join(json.dumps(r) + "\n" for r in records).encode()
                        name = f"{case}-{backend}-{fork}"
                        (root / (name + ".jsonl.gz")).write_bytes(gzip.compress(raw, mtime=0))
                        stderr = b"fixture runtime\n"
                        (root / (name + ".stderr")).write_bytes(stderr)
                        receipt["runs"].append({"case": case, "backend": backend, "fork": fork,
                                                "file": name + ".jsonl",
                                                "sha256": hashlib.sha256(raw).hexdigest(),
                                                "stderr_sha256": hashlib.sha256(stderr).hexdigest()})
            (root / "run.json").write_text(json.dumps(receipt))
            (root / "COMPLETE").write_text("fixture complete\n")
            # Use the small smoke shape, retaining every real evidence/parity check.
            with patch("summarize_kernels.validate", side_effect=lambda rs: validate(rs, smoke=True)):
                self.assertEqual(24, len(summarize(root)["runs"]))
                entry = receipt["runs"][1]
                path = root / entry["file"]
                path.write_bytes(b"ambiguous")
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    summarize(root)
                path.unlink()
                stderr_path = path.with_suffix(".stderr")
                stderr_path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "stderr"):
                    summarize(root)
                stderr_path.write_bytes(b"fixture runtime\n")
                compressed = path.with_name(path.name + ".gz")
                records = [json.loads(line) for line in gzip.decompress(compressed.read_bytes()).splitlines()]
                for row in records:
                    if row["kind"] == "query":
                        row["hits"][0][1] += 1
                raw = "".join(json.dumps(r) + "\n" for r in records).encode()
                compressed.write_bytes(gzip.compress(raw, mtime=0))
                entry["sha256"] = hashlib.sha256(raw).hexdigest()
                (root / "run.json").write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, "independent forks"):
                    summarize(root)

    def test_instrumentation_and_payload_accounting(self):
        for field in ("coordinates", "scored", "rejected", "bound_ns"):
            records = fixture()
            row = next(r for r in records if r["kind"] == "profile")
            row[field] += 1000
            with self.assertRaises(ValueError):
                validate(records, smoke=True)
        records = fixture()
        next(r for r in records if r["kind"] == "build")["sidecar_payload_bytes"] = 4
        with self.assertRaises(ValueError):
            validate(records, smoke=True)

    def test_smoke_cannot_be_reported_as_full_measurement(self):
        with self.assertRaises(ValueError):
            validate(fixture())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run.json").write_text(json.dumps({"commit": "test", "runs": []}))
            with self.assertRaises(ValueError):
                summarize(root)
            (root / "COMPLETE").write_text("claimed complete")
            with self.assertRaises(ValueError):
                summarize(root)

    def test_export_prefix_preserves_order_and_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
            source = root / "in.fbin"
            source.write_bytes(struct.pack("<ii", 3, 2) + data)
            target = root / "out.fbin"
            self.assertEqual(2, export_prefix(source, target, 2))
            self.assertEqual(struct.pack("<ii", 2, 2) + data[:16], target.read_bytes())
            with self.assertRaises(FileExistsError):
                export_prefix(source, target, 2)
            fvecs = root / "in.fvecs"
            fvecs.write_bytes(struct.pack("<i2fi2f", 2, 1, 2, 2, 3, 4))
            export_prefix(fvecs, root / "fv.fbin", 2, True)
            self.assertEqual(target.read_bytes(), (root / "fv.fbin").read_bytes())

    def test_truncated_input_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "truncated.fbin"
            source.write_bytes(struct.pack("<ii", 2, 2) + b"\0" * 4)
            with self.assertRaises(ValueError):
                export_prefix(source, root / "out.fbin", 2)


if __name__ == "__main__":
    unittest.main()
