#!/usr/bin/env python3
"""Fail when git tracks a path that .gitignore excludes, outside the committed-evidence roots.

`git add -f` once pushed 834 vectors-core/build/ files (classes, a JaCoCo agent jar, javadoc and
SpotBugs output with local absolute paths) onto a branch (#272). With rebase merges a later
`git rm --cached` would still carry them into main's history, so this runs in CI before merge.

Evidence directories (benchmark-results/, scripts/*/evidence/) deliberately force-add raw logs and
JMH output that the global `*.log` and `out/` patterns ignore; those stay allowed, except build
products, which are never evidence. LEGACY lists ignored paths that predate this check; it may only
shrink.
"""
import re
import subprocess
import sys

EVIDENCE = re.compile(r"^(benchmark-results/|scripts/[^/]+/evidence/)")
BUILD_PRODUCT = re.compile(r"(^|/)build/|\.(class|jar|exec|hprof)$")
LEGACY = {
    "experiments/perf-builder-visited-set/BuilderVisitedMicrobench.class",
}


def main() -> int:
    tracked = subprocess.run(
        ["git", "ls-files", "-ci", "--exclude-standard", "-z"],
        check=True, capture_output=True, text=True,
    ).stdout.split("\0")
    offending = sorted(
        path for path in tracked
        if path and path not in LEGACY and (not EVIDENCE.match(path) or BUILD_PRODUCT.search(path))
    )
    stale = sorted(path for path in LEGACY if path not in tracked)
    for path in offending:
        print(f"tracked but ignored: {path}", file=sys.stderr)
    for path in stale:
        print(f"LEGACY entry no longer tracked, delete it: {path}", file=sys.stderr)
    if offending or stale:
        return 1
    print(f"ok: {sum(1 for p in tracked if p)} ignored paths tracked, all committed evidence or LEGACY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
