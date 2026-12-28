#!/usr/bin/env python3
"""Prepare cached inputs, smoke-test experiments, or run one immutable #262 attempt."""
import argparse
import json
import os
import platform
import resource
import shutil
import struct
import subprocess
import time
from pathlib import Path
from summarize_kernels import CASES, EXPERIMENTS, sha, summarize, validate


def export_prefix(source, destination, count, fvecs=False):
    with source.open("rb") as inp, destination.open("xb") as out:
        if fvecs:
            dim = struct.unpack("<i", inp.read(4))[0]
            if not 1 <= dim <= 4096:
                raise ValueError("invalid fvec dimension")
            out.write(struct.pack("<ii", count, dim))
            for row in range(count):
                if row and struct.unpack("<i", inp.read(4))[0] != dim:
                    raise ValueError("inconsistent fvec dimension")
                values = inp.read(4 * dim)
                if len(values) != 4 * dim:
                    raise ValueError("truncated fvecs")
                out.write(values)
        else:
            rows, dim = struct.unpack("<ii", inp.read(8))
            if rows < count or not 1 <= dim <= 4096 or source.stat().st_size != 8 + rows * dim * 4:
                raise ValueError("invalid cached fbin")
            out.write(struct.pack("<ii", count, dim))
            remaining = 4 * count * dim
            while remaining:
                block = inp.read(min(1 << 20, remaining))
                if not block:
                    raise ValueError("truncated fbin")
                out.write(block)
                remaining -= len(block)
    return dim


def prepare(workspace, output):
    output.mkdir(parents=True, exist_ok=False)
    published = workspace / "research/vectors-vps-search-20261003/published-inputs"
    sift = workspace / "research/repos/jvector/siftsmall"
    previous = workspace / "audit-artifacts/issues-2026-12-27/vectors-259/inputs-v2"
    old = json.loads((previous / "manifest.json").read_text())
    existing = {case["name"]: case for case in old["cases"]}
    sources = {
        "siftsmall": (sift / "siftsmall_base.fvecs", sift / "siftsmall_query.fvecs", True),
        "fashion10k": (published / "fashion-mnist-784-euclidean-train.fbin",
                      published / "fashion-mnist-784-euclidean-test.fbin", False),
    }
    for case in ("gist10k", "synthetic-dominant4"):
        files = []
        for part in ("train", "queries"):
            record = existing[case][part]
            path = previous / record["file"]
            if sha(path) != record["sha256"]:
                raise ValueError("modified #259 inputs")
            files.append(path)
        sources[case] = (*files, False)
    manifest = {"schema": 1, "cases": [], "sources": {}}
    for case in CASES:
        train, queries, fvecs = sources[case]
        entry = {"name": case, "rows": 10000, "queries": 100}
        for part, source, count in (("train", train, 10000), ("queries", queries, 100)):
            manifest["sources"][str(source)] = sha(source)
            target = output / (case + "-" + part + ".fbin")
            dim = export_prefix(source, target, count, fvecs)
            entry[part + "_file"] = {"file": target.name, "sha256": sha(target)}
            if "dimension" in entry and entry["dimension"] != dim:
                raise ValueError("query/training dimension mismatch")
            entry["dimension"] = dim
        manifest["cases"].append(entry)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def runtime_paths(repo, smoke):
    paths = []
    for module in ("core", "storage", "quantization", "ivf"):
        root = repo / ("vectors-" + module) / "build"
        if smoke:
            classes = root / "classes/java/main"
            if not classes.is_dir():
                raise ValueError("build core/storage/quantization/ivf classes before smoke checks")
            paths.append(classes)
            resources = root / "resources/main"
            if resources.is_dir():
                paths.append(resources)
        else:
            jars = [p for p in (root / "libs").glob("*.jar")
                    if not any(s in p.name for s in ("-sources", "-javadoc", "-tests"))]
            if len(jars) != 1:
                raise ValueError("build one current runtime jar for " + module)
            paths.extend(jars)
    logging = list((Path.home() / ".gradle/caches/modules-2/files-2.1/org.slf4j/slf4j-api/2.0.20").glob("*/*.jar"))
    if len(logging) != 1:
        raise ValueError("one cached slf4j-api 2.0.20 required")
    return paths + logging


def run(repo, java, inputs, output, smoke, experiment="kernels"):
    arms = EXPERIMENTS[experiment]
    if not smoke and subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip():
        raise ValueError("commit protocol and source before timing")
    output.mkdir(parents=True, exist_ok=False)
    classes = output / "classes"
    classes.mkdir()
    source = repo / "scripts/ivf-qualification"
    paths = runtime_paths(repo, smoke)
    cp = os.pathsep.join(map(str, paths))
    files = {java.resolve(), java.with_name("javac").resolve(), source / "HarmonyKernels.java",
             source / "KERNEL-PROTOCOL.md", source / "run_kernels.py", source / "summarize_kernels.py"}
    java_sources = [source / "HarmonyKernels.java"]
    main_class = "HarmonyKernels"
    if experiment == "columns":
        main_class = "HarmonyColumns"
        java_sources.append(source / "HarmonyColumns.java")
        files.update({source / "HarmonyColumns.java", source / "COLUMN-PROTOCOL.md"})
    files.update(p for p in paths if p.is_file())
    manifest = None
    if not smoke:
        manifest_path = inputs / "manifest.json"
        files.add(manifest_path)
        manifest = json.loads(manifest_path.read_text())
        if len(manifest["cases"]) != 4 or {c["name"] for c in manifest["cases"]} != set(CASES):
            raise ValueError("frozen four-corpus input manifest required")
        for case in manifest["cases"]:
            if case["rows"] != 10000 or case["queries"] != 100:
                raise ValueError("unexpected input shape")
            for part, count in (("train", 10000), ("queries", 100)):
                record = case[part + "_file"]
                file = inputs / record["file"]
                if file.parent != inputs or sha(file) != record["sha256"]:
                    raise ValueError("unsafe input path or hash mismatch")
                with file.open("rb") as inp:
                    if struct.unpack("<ii", inp.read(8)) != (count, case["dimension"]):
                        raise ValueError("fbin header mismatch")
                if file.stat().st_size != 8 + count * case["dimension"] * 4:
                    raise ValueError("fbin length mismatch")
                files.add(file)
    receipt = {
        "schema": 1, "experiment": experiment,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
        "load_start": os.getloadavg(), "runs": [], "commands": [],
        "sha256": {str(p): sha(p) for p in sorted(files)},
        "java_version": subprocess.check_output([str(java), "-version"], stderr=subprocess.STDOUT, text=True),
        "scope": "smoke correctness" if smoke else "shared-host heap warm-page-cache diagnostic",
        "java_tool_options": os.environ.get("JAVA_TOOL_OPTIONS", ""),
    }
    # Only the JVM option variable relevant to this experiment is recorded; never dump the environment.
    def save():
        (output / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def execute(command, label, timeout):
        receipt["commands"].append({"label": label, "command": command})
        save()
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        with (output / (label + ".jsonl")).open("x") as stdout, (output / (label + ".stderr")).open("x") as stderr:
            subprocess.run(command, cwd=repo, stdout=stdout, stderr=stderr, check=True, timeout=timeout)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        receipt["commands"][-1]["resource_delta"] = {
            name: getattr(after, name) - getattr(before, name)
            for name in ("ru_utime", "ru_stime", "ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw")}
        save()

    save()
    try:
        execute([str(java.with_name("javac")), "--add-modules=jdk.incubator.vector", "-cp", cp,
                 "-d", str(classes), *map(str, java_sources)], "compile", 120)
        prefix = [str(java), "--add-modules=jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED",
                  "-Xms512m", "-Xmx2g", "-XX:ActiveProcessorCount=6"]
        main = ["-cp", str(classes) + os.pathsep + cp, "com.integrallis.vectors.ivf." + main_class]
        if smoke:
            execute(prefix + main + ["--smoke"], "smoke", 180)
            records = [json.loads(line) for line in (output / "smoke.jsonl").read_text().splitlines()]
            if records[-1] != {"kind": "smoke_complete"}:
                raise ValueError("smoke incomplete")
            chunk, count = [], 0
            for record in records[:-1]:
                chunk.append(record)
                if record == {"kind": "complete"}:
                    validate(chunk, smoke=True, arms=arms)
                    count += 1
                    chunk = []
            if chunk or count != 4:
                raise ValueError("four smoke dimension cases required")
        else:
            for fork in range(3):
                for backend in (("scalar", "simd") if fork % 2 == 0 else ("simd", "scalar")):
                    for case in manifest["cases"]:
                        label = f"{case['name']}-{backend}-{fork}"
                        print(label, flush=True)
                        command = prefix + [f"-Dvectors.forceScalar={str(backend == 'scalar').lower()}"] + main
                        command += [str(inputs / case["train_file"]["file"]),
                                    str(inputs / case["queries_file"]["file"]), str(fork)]
                        execute(command, label, 600)
                        file = output / (label + ".jsonl")
                        runtime, _ = validate([json.loads(line) for line in file.read_text().splitlines()], arms=arms)
                        if runtime["simd"] != (backend == "simd") or runtime["dimension"] != case["dimension"]:
                            raise ValueError("backend or input mismatch")
                        receipt["runs"].append({"case": case["name"], "backend": backend, "fork": fork,
                                                "file": file.name, "sha256": sha(file),
                                                "stderr_sha256": sha(output / (label + ".stderr")),
                                                "load_end": os.getloadavg()})
                        save()
        if any(sha(Path(path)) != digest for path, digest in receipt["sha256"].items()):
            raise ValueError("source/runtime/input changed during attempt")
        receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()
        (output / "COMPLETE").write_text("All checks passed.\n")
        if not smoke:
            (output / "summary.json").write_text(json.dumps(summarize(output), indent=2) + "\n")
    except BaseException as error:
        (output / "FAILED").write_text(type(error).__name__ + ": " + str(error) + "\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "smoke", "measure"))
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="kernels")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--java", type=Path, default=Path(shutil.which("java") or "/missing-java"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        if not args.workspace:
            parser.error("prepare requires --workspace")
        prepare(args.workspace.resolve(), args.output.resolve())
    else:
        if args.mode == "measure" and not args.inputs:
            parser.error("measure requires --inputs")
        run(Path(__file__).resolve().parents[2], args.java.resolve(),
            args.inputs.resolve() if args.inputs else None, args.output.resolve(), args.mode == "smoke", args.experiment)


if __name__ == "__main__":
    main()
