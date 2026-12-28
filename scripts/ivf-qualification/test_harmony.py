#!/usr/bin/env python3
"""Evidence and input-contract regressions; no performance assertions."""
import copy
import struct
import tempfile
import unittest
from pathlib import Path

from prepare_harmony import JavaRandom, cache_read, hotpot_vectors, text_key, write_fbin
from summarize_harmony import summarize_directory, summarize_forks, validate
from run_harmony import validate_inputs
from prepare_harmony import sha


def records(ratio=.8):
    output = [{"kind": "runtime", "keys": [1, 2], "queries": 4, "passes": 2,
               "rows": 64, "dimension": 8, "simd": False, "vector_bits": 0,
               "provider": "ScalarVectorUtilSupport"},
              {"kind": "build", "ns": 100, "bytes": 100}]
    for key in [1, 2]:
        output.append({"kind": "metadata", "keys": key, "ns": 10, "bytes": key * 4})
        for q in range(4):
            for p in range(2):
                output.append({"kind": "query", "keys": key, "q": q, "pass": p,
                               "off_ns": 1000, "on_ns": int(1000 * ratio), "off_full": 64,
                               "on_full": 60, "rejected": 4, "correct": 10, "k": 10,
                               "off_first": (q + p) % 2 == 0,
                               "off_hits": [[i, -i] for i in range(10)],
                               "hits": [[i, -i] for i in range(10)]})
            histogram = [0] * 65
            histogram[60] = 1
            output.append({"kind": "diagnostic", "keys": key, "q": q,
                           "attempted": 64, "scored": 60, "rejected": 4, "batches": histogram})
    return output + [{"kind": "complete"}]


class EvidenceTest(unittest.TestCase):
    def test_smallest_qualifying_key_and_negative_default(self):
        self.assertEqual(1, summarize_forks([records() for _ in range(3)])["selected_keys"])
        self.assertEqual(0, summarize_forks([records(1.2) for _ in range(3)])["selected_keys"])

    def test_each_fork_must_pass(self):
        self.assertEqual(0, summarize_forks([records(), records(), records(1.01)])["selected_keys"])

    def test_held_out_does_not_choose_policy(self):
        forks = [records() for _ in range(3)]
        for fork in forks:
            for row in fork:
                if row["kind"] == "query" and row["q"] >= 2:
                    row["on_ns"] = 5000
        result = summarize_forks(forks)
        self.assertEqual(1, result["selected_keys"])
        self.assertEqual(5, result["selected_held_out"][0]["p95_ratio"])

    def test_incomplete_duplicate_and_missing_records_fail(self):
        good = records()
        for bad in [good[:-1], good[:-1] + [copy.deepcopy(good[3]), good[-1]],
                    good[:3] + good[4:]]:
            with self.assertRaises(ValueError):
                validate(bad)

    def test_score_bit_parity_is_required(self):
        bad = records()
        next(r for r in bad if r["kind"] == "query")["hits"][0][1] += 1
        with self.assertRaisesRegex(ValueError, "parity"):
            validate(bad)

    def test_diagnostic_batch_and_attempt_accounting(self):
        for field, value in [("attempted", 3), ("scored", 59)]:
            bad = records()
            next(r for r in bad if r["kind"] == "diagnostic")[field] = value
            with self.assertRaises(ValueError):
                validate(bad)

    def test_backend_config_mismatch(self):
        forks = [records() for _ in range(3)]
        forks[2][0]["simd"] = True
        forks[2][0]["vector_bits"] = 256
        with self.assertRaisesRegex(ValueError, "runtime/config"):
            summarize_forks(forks)

    def test_nonfinite_latency_and_changing_recall_fail(self):
        for field, value in [("off_ns", float("nan")), ("correct", 9)]:
            bad = records()
            next(r for r in bad if r["kind"] == "query")[field] = value
            with self.assertRaises(ValueError):
                validate(bad)

    def test_directory_rejects_failed_missing_and_modified_forks(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = {"cases": ["fixture"], "runs": []}
            for backend in ["scalar", "simd"]:
                for fork in range(3):
                    raw = records()
                    raw[0]["simd"] = backend == "simd"
                    raw[0]["vector_bits"] = 256 if backend == "simd" else 0
                    raw[0]["provider"] = backend
                    path = root / f"{backend}-{fork}.jsonl"
                    path.write_text("".join(json.dumps(r) + "\n" for r in raw))
                    path.with_suffix(".stderr").write_text("provider diagnostic")
                    receipt["runs"].append({"case": "fixture", "backend": backend, "fork": fork,
                                            "file": path.name, "sha256": sha(path),
                                            "stderr_sha256": sha(path.with_suffix(".stderr"))})
            (root / "run.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                summarize_directory(root)
            (root / "COMPLETE").write_text("complete")
            self.assertEqual(2, len(summarize_directory(root)["results"]))
            import gzip
            plain = root / "scalar-0.jsonl"
            compressed = plain.with_name(plain.name + ".gz")
            compressed.write_bytes(gzip.compress(plain.read_bytes(), mtime=0))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                summarize_directory(root)
            plain.unlink()
            self.assertEqual(2, len(summarize_directory(root)["results"]))
            (root / "FAILED").write_text("failure after subprocesses")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                summarize_directory(root)
            (root / "FAILED").unlink()
            path.write_text("modified")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                summarize_directory(root)


class InputTest(unittest.TestCase):
    def test_manifest_count_is_separate_from_query_file_and_hashes_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases, files = [], set()
            for name in ["gist10k", "hotpot-gemma", "synthetic-dominant4"]:
                dimension = 768 if name == "hotpot-gemma" else 960
                count = 100 if name == "hotpot-gemma" else 10000
                entry = {"name": name, "query_count": 100, "rows": count, "dimension": dimension}
                for part, rows in [("train", count), ("queries", 100)]:
                    path = root / (name + "-" + part + ".fbin")
                    with path.open("wb") as stream:
                        stream.write(struct.pack("<ii", rows, dimension))
                        stream.truncate(8 + 4 * rows * dimension)
                    entry[part] = {"file": path.name, "sha256": sha(path)}
                    files.add(path)
                cases.append(entry)
            self.assertEqual(files, validate_inputs({"schema": 1, "cases": cases}, root))
            cases[0]["query_count"] = 99
            with self.assertRaisesRegex(ValueError, "100 frozen"):
                validate_inputs({"schema": 1, "cases": cases}, root)
            cases[0]["query_count"] = 100
            cases[0]["rows"] = 100
            with self.assertRaisesRegex(ValueError, "frozen protocol"):
                validate_inputs({"schema": 1, "cases": cases}, root)
            cases[0]["rows"] = 10000
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                validate_inputs({"schema": 1, "cases": cases}, root)

    def test_java_random_known_values(self):
        rng = JavaRandom(42)
        # Exact IEEE float values emitted by java.util.Random(42).nextFloat().
        self.assertEqual([0.7275636792182922, 0.054665207862854004, 0.6832234263420105],
                         [rng.next_float() for _ in range(3)])

    def test_cache_rejects_truncation_and_conflicting_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cache.vec"
            key = text_key("text").encode("ascii")
            record = struct.pack(">H", 32) + key + struct.pack(">i", 768) + struct.pack(">768f", *([1.] * 768))
            path.write_bytes(record)
            self.assertEqual(1, len(cache_read(path)))
            for corrupt in [record[:-1], record + b"\0", record + record[:-4] + struct.pack(">f", 2.)]:
                path.write_bytes(corrupt)
                with self.assertRaises(ValueError):
                    cache_read(path)
            zero = record[:-4] + struct.pack(">f", 0.)
            path.write_bytes(zero + zero[:-4] + struct.pack(">f", -0.))
            with self.assertRaisesRegex(ValueError, "conflicting"):
                cache_read(path)

    def test_fbin_shape_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows.fbin"
            write_fbin(path, [[1., 2.], [3., 4.]])
            self.assertEqual(struct.pack("<ii4f", 2, 2, 1, 2, 3, 4), path.read_bytes())
            with self.assertRaises(FileExistsError):
                write_fbin(path, [[9.]])

    def test_hotpot_selection_and_missing_cache_fail_closed(self):
        import json
        records = [{"_id": str(i), "question": "question " + str(i),
                    "context": [["Title", [" sentence "]]]} for i in range(100)]
        cache = {text_key("question " + str(i)): (float(i),) for i in range(100)}
        cache[text_key("Title. sentence")] = (999.,)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hotpot.json"
            path.write_text(json.dumps(records))
            train, queries, selection = hotpot_vectors(path, cache)
            self.assertEqual([(999.,)], train)
            self.assertEqual([(float(i),) for i in range(100)], queries)
            self.assertEqual("0", selection["queries"][0][0])
            del cache[text_key("question 0")]
            with self.assertRaisesRegex(ValueError, "missing"):
                hotpot_vectors(path, cache)


if __name__ == "__main__":
    unittest.main()
