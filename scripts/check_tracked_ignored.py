#!/usr/bin/env python3
"""Refuse build output, tool state and secrets in git: in the tree, and in every commit of a range.

`git add -f` once pushed 834 vectors-core/build/ files (classes, a JaCoCo agent jar, javadoc and
SpotBugs output with local absolute paths) onto a branch (#272). With rebase merges a later
`git rm --cached` would still carry them into main's history, so CI runs this before the build, on
the final tree and on every commit the change adds (`--range BASE..HEAD`).

Three rules:

1. DENIED, everywhere, evidence roots included: build/ and .gradle/ directories, .env files
   (secrets; `.gitignore` ignores them) and direnv's .envrc. `.env.example` templates are the one
   allowed form.
2. ARTIFACT, everywhere, ignored or not: *.jar, *.hprof, *.jfr, *.so, *.dylib, target/ and build/.
   ARTIFACT_ALLOWED names the legitimate ones (the Gradle wrapper jar).
3. Tracked paths that `.gitignore` excludes are refused outside the committed-evidence roots
   (benchmark-results/, scripts/*/evidence/), which deliberately force-add raw logs and JMH output
   that the global `*.log` and `out/` patterns ignore. LEGACY lists ignored paths that predate this
   check; `test_check_tracked_ignored.py` pins it, so it can only shrink.
"""
import argparse
import re
import subprocess
import sys

EVIDENCE = re.compile(r"^(benchmark-results/|scripts/[^/]+/evidence/)")
DENIED = re.compile(r"(^|/)(build|\.gradle)/|\.env$|(^|/)\.envrc$|(^|/)\.env\.(?!example$)[^/]*$")
ARTIFACT = re.compile(r"\.(jar|hprof|jfr|so|dylib)$|(^|/)(target|build)/")
ARTIFACT_ALLOWED = frozenset({"gradle/wrapper/gradle-wrapper.jar"})
LEGACY = frozenset({
    "experiments/perf-builder-visited-set/BuilderVisitedMicrobench.class",
})


def refused(path, ignored):
    """Reason the path may not be committed, or None. `ignored`: .gitignore excludes it."""
    if DENIED.search(path):
        return "denied (build/, .gradle/, .env or .envrc)"
    if ARTIFACT.search(path) and path not in ARTIFACT_ALLOWED:
        return "build or runtime artifact"
    if ignored and path not in LEGACY and not EVIDENCE.match(path):
        return "ignored by .gitignore and not committed evidence"
    return None


class MissingBase(Exception):
    """A base commit was given for the range scan but is not in this clone."""


def commit_range(base, exists):
    """BASE..HEAD to scan, or None when the event has no base (empty or all zeros).

    A base that is given but missing raises MissingBase: falling back to the tree would let a
    shallow clone or a rewritten base silently skip the history scan.
    """
    if not base or set(base) == {"0"}:
        return None
    if not exists(base):
        raise MissingBase(f"base commit {base} is not in this clone; fetch full history")
    return f"{base}..HEAD"


def commit_exists(sha):
    return subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True
    ).returncode == 0


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def tree_problems():
    tracked = [p for p in git("ls-files", "-z").split("\0") if p]
    ignored = {p for p in git("ls-files", "-ci", "--exclude-standard", "-z").split("\0") if p}
    problems = [(p, refused(p, p in ignored)) for p in tracked]
    problems = [(p, why) for p, why in problems if why]
    stale = sorted(p for p in LEGACY if p not in ignored)
    problems += [(p, "LEGACY entry no longer tracked and ignored; delete it") for p in stale]
    return problems, len(ignored)


def range_problems(commits):
    """Paths added or modified by any commit in the range; history survives a later delete."""
    seen = {}
    log = git("log", "--name-only", "--diff-filter=AMR", "--format=commit %H", commits)
    commit = None
    for line in log.splitlines():
        if line.startswith("commit "):
            commit = line.split()[1][:12]
        elif line and line not in seen:
            why = refused(line, ignored=False)
            if why:
                seen[line] = f"{why} (added in {commit})"
    return sorted(seen.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--range", help="also scan every commit in BASE..HEAD")
    parser.add_argument(
        "--base", help="scan BASE..HEAD; empty or all zeros means no base (tree only)")
    args = parser.parse_args()
    if args.base is not None:
        try:
            args.range = commit_range(args.base, commit_exists)
        except MissingBase as missing:
            print(f"error: {missing}", file=sys.stderr)
            return 1
        if args.range is None:
            print("no base commit for this event; checking the tree only")
    problems, ignored_count = tree_problems()
    if args.range:
        problems += range_problems(args.range)
    for path, why in problems:
        print(f"{why}: {path}", file=sys.stderr)
    if problems:
        return 1
    scope = f" and every commit in {args.range}" if args.range else ""
    print(f"ok: tree{scope} clean; {ignored_count} ignored paths tracked, all evidence or LEGACY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
