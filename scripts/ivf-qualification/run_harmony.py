#!/usr/bin/env python3
"""Run the frozen HARMONY matrix on existing inputs and local build artifacts."""
import argparse
import json
import os
import platform
import resource
import struct
import subprocess
import time
from pathlib import Path

from summarize_harmony import sha, summarize_directory, validate


def validate_inputs(manifest, root):
    if manifest["schema"] != 1 or {c["name"] for c in manifest["cases"]} != {
            "gist10k", "hotpot-gemma", "synthetic-dominant4"} or len(manifest["cases"]) != 3:
        raise ValueError("frozen three-corpus manifest required")
    files = set()
    for case in manifest["cases"]:
        if case["query_count"] != 100:
            raise ValueError("100 frozen queries required")
        if case["name"] != "hotpot-gemma" and (case["rows"] != 10000 or case["dimension"] != 960):
            raise ValueError("GIST/synthetic shape must match frozen protocol")
        if case["name"] == "hotpot-gemma" and not (16 <= case["rows"] <= 1000 and case["dimension"] == 768):
            raise ValueError("invalid bounded application input shape")
        for part in ["train", "queries"]:
            relative = Path(case[part]["file"])
            if relative.is_absolute() or len(relative.parts) != 1:
                raise ValueError("input path must be a filename")
            path = root / relative
            if sha(path) != case[part]["sha256"]:
                raise ValueError("input digest mismatch")
            with path.open("rb") as stream:
                header = stream.read(8)
            expected_rows = case["rows"] if part == "train" else case["query_count"]
            if len(header) != 8 or struct.unpack("<ii", header) != (expected_rows, case["dimension"]) or path.stat().st_size != 8 + 4 * expected_rows * case["dimension"]:
                raise ValueError("input shape/header mismatch")
            files.add(path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--java", type=Path, required=True)
    parser.add_argument("--slf4j", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip():
        raise ValueError("commit source and protocol before measuring")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    source = Path(__file__).resolve().parent
    if source != repo / "scripts/ivf-qualification":
        raise ValueError("runner must belong to selected source checkout")
    manifest_file = args.inputs.resolve() / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    files = {manifest_file, args.java.resolve(), args.java.with_name("javac").resolve(),
             args.slf4j.resolve(), *source.glob("*harmony*.py"), source / "HarmonyPayoff.java",
             source / "HARMONY-PROTOCOL.md"}
    files.update(validate_inputs(manifest, manifest_file.parent))
    jars = []
    for module in ["core", "storage", "quantization", "ivf"]:
        candidates = [p for p in (repo / f"vectors-{module}/build/libs").glob("*.jar")
                      if not any(s in p.name for s in ["-sources", "-javadoc", "-tests"])]
        if len(candidates) != 1:
            raise ValueError(f"build one current {module} jar before running: {candidates}")
        jars.append(candidates[0])
    files.update(jars)
    output.mkdir(parents=True, exist_ok=False)
    classes = output / "classes"
    classes.mkdir()
    cp = os.pathsep.join(map(str, jars + [args.slf4j.resolve()]))
    receipt = {"schema": 1, "commit": commit, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "platform": platform.platform(), "cpu_count": os.cpu_count(),
               "load_average_start": os.getloadavg(), "cases": [c["name"] for c in manifest["cases"]],
               "scope": "shared-host, heap-backed, warm-page-cache diagnostic",
               "source_runtime_inputs_sha256": {str(p): sha(p) for p in sorted(files)},
               "runs": [], "commands": []}
    receipt["java_version"] = subprocess.check_output([str(args.java), "-version"], stderr=subprocess.STDOUT, text=True)

    def save():
        (output / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def run(command, label, timeout):
        receipt["commands"].append({"label": label, "command": command})
        save()
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        with (output / (label + ".jsonl")).open("x") as stdout, (output / (label + ".stderr")).open("x") as stderr:
            subprocess.run(command, stdout=stdout, stderr=stderr, check=True, timeout=timeout, cwd=repo)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        receipt["commands"][-1]["child_resource_delta"] = {
            name: getattr(after, name) - getattr(before, name)
            for name in ["ru_utime", "ru_stime", "ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw"]}
        save()

    save()
    try:
        run([str(args.java.with_name("javac")), "--add-modules=jdk.incubator.vector", "-cp", cp,
             "-d", str(classes), str(source / "HarmonyPayoff.java")], "compile", 120)
        # Each fork is a separate JVM; alternate backend order to avoid a single block per backend.
        for fork in range(3):
            for backend in (["scalar", "simd"] if fork % 2 == 0 else ["simd", "scalar"]):
                for case in manifest["cases"]:
                    label = f"{case['name']}-{backend}-{fork}"
                    command = [str(args.java), "--add-modules=jdk.incubator.vector",
                               "--enable-native-access=ALL-UNNAMED", "-Xms512m", "-Xmx2g",
                               "-XX:ActiveProcessorCount=6", f"-Dvectors.forceScalar={str(backend == 'scalar').lower()}",
                               "-cp", str(classes) + os.pathsep + cp,
                               "com.integrallis.vectors.ivf.HarmonyPayoff",
                               str(manifest_file.parent / case["train"]["file"]),
                               str(manifest_file.parent / case["queries"]["file"]), "3", "5"]
                    print(label, flush=True)
                    run(command, label, 600)
                    path = output / (label + ".jsonl")
                    records = [json.loads(line) for line in path.read_text().splitlines()]
                    runtime, _, _ = validate(records)
                    if runtime["simd"] != (backend == "simd"):
                        raise ValueError("SIMD fallback invalidates requested matrix")
                    if any(runtime[k] != case[k] for k in ["rows", "dimension"]) or runtime["queries"] != case["query_count"]:
                        raise ValueError("input dimensions do not match manifest")
                    receipt["runs"].append({"case": case["name"], "backend": backend, "fork": fork,
                                            "file": path.name, "sha256": sha(path),
                                            "stderr_sha256": sha(output / (label + ".stderr")),
                                            "load_average_end": os.getloadavg()})
                    save()
        if any(sha(Path(path)) != digest for path, digest in receipt["source_runtime_inputs_sha256"].items()):
            raise ValueError("inputs/runtime/source changed during measurement")
        receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()
        (output / "COMPLETE").write_text("All frozen runs and integrity checks passed.\n")
        summary = summarize_directory(output)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    except BaseException as error:
        (output / "FAILED").write_text(type(error).__name__ + ": " + str(error) + "\n")
        raise


if __name__ == "__main__":
    main()
