#!/usr/bin/env python3
"""Compile and exercise the actual harness on tiny scalar/SIMD fixtures, without downloads."""
import argparse
import json
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from prepare_harmony import write_fbin
from summarize_harmony import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", type=Path, default=Path(shutil.which("java") or "java"))
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    repo = source.parents[1]
    jars = []
    for module in ["core", "storage", "quantization", "ivf"]:
        found = [p for p in (repo / f"vectors-{module}/build/libs").glob("*.jar")
                 if not any(s in p.name for s in ["-sources", "-javadoc", "-tests"])]
        if len(found) != 1:
            raise ValueError(f"build exactly one {module} jar first")
        jars.extend(found)
    with tempfile.TemporaryDirectory(prefix="harmony-functional-") as temporary:
        root = Path(temporary)
        cp = os.pathsep.join(map(str, [root, *jars]))
        subprocess.run([str(args.java.with_name("javac")), "--add-modules=jdk.incubator.vector",
                        "-cp", cp, "-d", str(root), str(source / "HarmonyPayoff.java"),
                        str(source / "HarmonyPayoffSelfTest.java")], check=True, timeout=120)
        rng = random.Random(42)
        rows = [[rng.random() * (100 if d < 2 else .05) for d in range(16)] for _ in range(128)]
        # Include exact duplicates/ties and a zero vector in a real scan fixture.
        rows[1] = rows[0][:]
        rows[2] = [0.] * 16
        queries = [rows[0][:], rows[2][:], rows[17][:], [0.5] * 16]
        write_fbin(root / "train.fbin", rows)
        write_fbin(root / "queries.fbin", queries)
        for scalar in [True, False]:
            prefix = [str(args.java), "--add-modules=jdk.incubator.vector",
                      "--enable-native-access=ALL-UNNAMED", f"-Dvectors.forceScalar={str(scalar).lower()}",
                      "-cp", cp]
            subprocess.run(prefix + ["com.integrallis.vectors.ivf.HarmonyPayoffSelfTest"],
                           check=True, timeout=60)
            result = subprocess.check_output(prefix + ["com.integrallis.vectors.ivf.HarmonyPayoff",
                str(root / "train.fbin"), str(root / "queries.fbin"), "1", "1"], text=True, timeout=60)
            runtime, _, _ = validate([json.loads(line) for line in result.splitlines()])
            if runtime["simd"] == scalar:
                raise AssertionError("requested scorer did not run")
            print("HARMONY scan/diagnostic smoke passed:", runtime["provider"])


if __name__ == "__main__":
    main()
