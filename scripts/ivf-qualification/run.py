#!/usr/bin/env python3
"""One bounded, retained IVF qualification attempt; refuses to overwrite its output."""
import argparse, hashlib, json, os, shutil, statistics, subprocess
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--baseline", type=Path, required=True)
p.add_argument("--candidate", type=Path, required=True)
p.add_argument("--workspace", type=Path, required=True)
p.add_argument("--java", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
out = a.output.resolve(); out.mkdir(parents=True, exist_ok=False)
source = Path(__file__).with_name("IvfQualification.java").resolve()
modules = ["core", "storage", "quantization", "hnsw", "vamana", "ivf", "db"]
jars = {}
for arm, repo in [("baseline", a.baseline), ("candidate", a.candidate)]:
    jars[arm] = []
    for module in modules:
        found = [x for x in (repo / ("vectors-" + module) / "build/libs").glob("*.jar")
                 if not any(t in x.name for t in ["-sources", "-javadoc", "-tests"]) ]
        if len(found) != 1: raise ValueError((arm, module, found))
        jars[arm].append(found[0].resolve())
# Both runtimes declare this same SLF4J API dependency; retain/hash it with their jars.
logging_jars = list((Path.home() / ".gradle/caches/modules-2/files-2.1/org.slf4j/slf4j-api/2.0.20").glob("*/*.jar"))
if len(logging_jars) != 1: raise ValueError("expected one cached slf4j-api 2.0.20 jar")
for paths in jars.values(): paths.extend(logging_jars)
cp = {arm: os.pathsep.join(map(str, paths)) for arm, paths in jars.items()}
inputs = a.workspace / "research/vectors-vps-search-20261003/published-inputs"
sift = a.workspace / "research/repos/jvector/siftsmall"
cases = [("siftsmall", sift / "siftsmall_base.fvecs", sift / "siftsmall_query.fvecs"),
         ("fashion10k", inputs / "fashion-mnist-784-euclidean-train.fbin",
          inputs / "fashion-mnist-784-euclidean-test.fbin")]
def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()
files = set([source, Path(__file__).resolve(), a.java.resolve()])
files.update(x for paths in jars.values() for x in paths)
files.update(x for _, train, query in cases for x in [train, query])
provenance = {"sha256": {str(x): sha(x) for x in sorted(files)}, "git": {}}
for arm, repo in [("baseline", a.baseline), ("candidate", a.candidate)]:
    provenance["git"][arm] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip():
        raise ValueError("source must be committed before measurement: " + arm)
(out / "provenance.json").write_text(json.dumps(provenance, indent=2))
shutil.copy2(source, out / source.name); shutil.copy2(__file__, out / "run.py")
classes = out / "classes"; classes.mkdir()
subprocess.run([str(a.java.with_name("javac")), "--add-modules=jdk.incubator.vector", "-cp", cp["candidate"],
                "-d", str(classes), str(source)], check=True, timeout=60)
commands = []
def run(label, arm, mode, train, query, fixture, kind):
    cmd = ["/usr/bin/time", "-l", str(a.java), "--add-modules=jdk.incubator.vector",
           "--enable-native-access=ALL-UNNAMED", "-Xms128m", "-Xmx2g", "-cp",
           str(classes) + os.pathsep + cp[arm], "IvfQualification", mode,
           str(train), str(query), str(fixture), kind]
    commands.append({"label": label, "command": cmd})
    (out / "commands.json").write_text(json.dumps(commands, indent=2))
    print(label, flush=True)
    with (out / (label + ".jsonl")).open("w") as stdout, (out / (label + ".stderr")).open("w") as stderr:
        subprocess.run(cmd, stdout=stdout, stderr=stderr, check=True, timeout=600)
    return [json.loads(line) for line in (out / (label + ".jsonl")).read_text().splitlines() if line.startswith("{")]
summary = {"scope": "shared-host diagnostics; no cold-page-cache or speed qualification", "cases": {}}
for name, train, query in cases:
    case = summary["cases"].setdefault(name, {})
    direct = run(name + "-pruning", "candidate", "direct", train, query, out / "unused", "IVF_FLAT")
    case["pruning"] = []
    for keys, probe in sorted({(r["keys"], r["probe"]) for r in direct if r["kind"] == "pruning"}):
        rows = [r for r in direct if r["kind"] == "pruning" and r["keys"] == keys and r["probe"] == probe]
        assert len(rows) == 100
        case["pruning"].append({"keys": keys, "probe": probe, "queries": len(rows),
            "baseline_full": sum(r["baseline_full"] for r in rows), "pruned_full": sum(r["pruned_full"] for r in rows),
            "skipped": sum(r["skipped"] for r in rows), "recall_at_10": sum(r["correct"] for r in rows)/1000,
            "baseline_median_ns": statistics.median(r["baseline_ns"] for r in rows),
            "pruned_median_ns": statistics.median(r["pruned_ns"] for r in rows)})
    for kind in ["IVF_FLAT", "IVF_PQ"]:
        fixture = out / (name + "-" + kind + "-fixture")
        run(name + "-" + kind + "-prepare", "baseline", "prepare", train, query, fixture, kind)
        evidence = case.setdefault(kind, {})
        expected = None
        for rep in range(3):
            for arm in (["baseline", "candidate"] if rep % 2 == 0 else ["candidate", "baseline"]):
                rows = run(f"{name}-{kind}-{arm}-{rep}", arm, "open", train, query, fixture, kind)
                for cycle in [0, 1]:
                    hits = [r["ids"] for r in rows if r["kind"] == "hits" and r["cycle"] == cycle]
                    assert len(hits) == 100
                    if expected is None: expected = hits
                    assert hits == expected, (name, kind, arm, rep, cycle, "neighbor parity")
                evidence.setdefault(arm, []).extend(r for r in rows if r["kind"] == "open")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
assert all(sha(Path(path)) == digest for path, digest in provenance["sha256"].items())
(out / "COMPLETE").write_text("All frozen cases and exact neighbor comparisons passed.\n")
print(json.dumps(summary, indent=2))
