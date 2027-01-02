#!/usr/bin/env python3
"""No tracked text names a local account.

The repository is public, and raw logs, JMH JSON and recorded commands captured on a workstation
carried the operator's home directory in every absolute path. This scans every tracked text file,
and every gzip-compressed text file (a retained `*.log.gz`), and fails on:

  - a home directory: `/Users/<name>` or `/home/<name>` (also after `file://`)
  - its flattened form, as in temporary-directory names: `-Users-<name>-...`, `-home-<name>-...`
  - Spring Boot's startup line: `... started by <name> in <dir>`
  - the bare name of a known account, anywhere
  - the coding tool's own directories, which carry a vendor name: a worktree it made (shown as
    `<worktree>/...`, the remainder repository-relative), the folder holding those
    (`<worktrees>`), and its session scratch space (`<scratch>`)
  - in a tar archive: a member's name or text, and an owner that is a person's account

Service and placeholder accounts are not people and are allowed (ALLOWED_ACCOUNTS): GitHub's
`runner` and `runneradmin`, the bench boxes' `ubuntu` and `root`, the Jupyter image's `jovyan`,
the documentation placeholder `user`, and macOS's `Shared`.

Known accounts are derived, never written into the repository: the names the three patterns
capture, the account running the check ($USER, $LOGNAME, the home directory's name), and
home_paths_accounts.json beside this script, which holds only the SHA-256 of each lower-cased name.

`scrub FILE...` is the rewrite of existing text: it replaces only the home prefix with `~`, a
known account name with `<user>` and a tool directory with its placeholder, and changes nothing
else in the file. A tar archive is repacked with those rewrites applied to member names and text,
and a person's ownership replaced by uid/gid 0 with no owner names; member order, modes, times
and the gzip timestamp are kept. A file whose bytes are
hashed elsewhere (a manifest, a `*.sha256`) needs that hash updated and a note in its record.

Ported from integrallis/memory's memory-bench/harness/home_paths.py.

    python3 scripts/check_home_paths.py                # scan, exit 1 on any hit
    python3 scripts/check_home_paths.py scrub [--account NAME] FILE...
"""

import functools
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ACCOUNTS_FILE = HERE / "home_paths_accounts.json"

# Accounts that are not a person's.
ALLOWED_ACCOUNTS = frozenset({"Shared", "jovyan", "root", "runner", "runneradmin", "ubuntu", "user"})
USER = "<user>"

# A home directory at the start of a path: not preceded by a word character, '.', '-' or another
# path segment, so `https://host/home/x` and `foo/Users/x` are not mistaken for one. `file://` is
# the one scheme whose authority is empty, so what follows it is a local path.
HOME_PATH = re.compile(r"(?:(?<=file://)|(?<![\w.\-/]))/(Users|home)/([A-Za-z0-9._-]+)")
# The same path flattened into one name, as tools do for per-directory temporary or state folders.
# Where the name ends cannot be told from the text, so anything but an allowed account or an
# already-scrubbed `<user>` is a hit.
FLAT_HOME = re.compile(r"(?<![\w\-])-(Users|home)-(<user>|[A-Za-z0-9._]+)")
# Spring Boot's startup line: `Starting X using Java N with PID N (<jar> started by <name> in <dir>)`.
# The trailing ` in <dir>` keeps prose such as "started by the" out.
STARTED_BY = re.compile(r"\bstarted by ([A-Za-z0-9._-]+) in [/~<]")
# The coding tool's own directories, which name a vendor. The word is assembled so this file does
# not carry it. A checkout the tool made lives at `<anything>/.<tool>/worktrees/<name>`; its
# session scratch space at `/private/tmp/<tool>-<uid>/<slug>/<session-uuid>`.
TOOL = "cl" + "aude"
_PREFIX = r"(?:<[a-z-]+>|~)?(?:[^\s\"'`()\[\]<>]*/)?"
# a worktree root: the remainder after it is repository-relative
TOOL_WORKTREE = re.compile(_PREFIX + r"\." + TOOL + r"/worktrees/[A-Za-z0-9._-]+")
# the directory that holds the worktrees, when a path names it rather than a checkout inside it
TOOL_WORKTREES = re.compile(_PREFIX + r"\." + TOOL + r"/worktrees(?=/|`|\s|$)")
# the same two without the prefix, which _sub_with_prefix matches in a bounded window instead
_WORKTREE_CORE = re.compile(r"\." + TOOL + r"/worktrees/[A-Za-z0-9._-]+")
_WORKTREES_CORE = re.compile(r"\." + TOOL + r"/worktrees(?=/|`|\s|$)", re.MULTILINE)
_PREFIX_AT_END = re.compile(_PREFIX + r"$")
TOOL_SCRATCH = re.compile(
    r"(?:/private)?/tmp/" + TOOL + r"-\d+(?:/[^/\s\"'`]+/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})?")
# anything else under one of the tool's dot-directories is still a hit for the scan
TOOL_DIR = re.compile(r"(?<![\w-])\." + TOOL + r"(?=/)")
# An archive's member listing, as find() reads it: `<name>\towner <uname>:<gname>`.
ARCHIVE_OWNER = re.compile(r"\towner ([^:\n]*):([^\n]*)$")
_MEMBERS = "!<members>"

# Each pattern above contains one of these literally.
_LITERALS = ("/Users/", "/home/", "-Users-", "-home-", "started by ", "." + TOOL + "/", "/tmp/" + TOOL + "-",
             "\towner ")
# Candidate words for the bare-name scan; a hyphenated name is matched as a run of parts.
WORD = re.compile(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*")


def _is_person(name):
    return name not in ALLOWED_ACCOUNTS and name != USER


def _is_flat_person(name):
    # the flattened form cannot say where the name ends: `-home-runner-work-...` is `runner`
    return _is_person(name) and not any(name == a or name.startswith(a + "-") for a in ALLOWED_ACCOUNTS)


@functools.lru_cache(maxsize=None)
def name_hash(name):
    return hashlib.sha256(name.lower().encode("utf-8")).hexdigest()


def runtime_accounts(env=None, home=None):
    """The account running this process, if it is a person's: never committed, read at run time."""
    env = os.environ if env is None else env
    home = Path(home if home is not None else Path.home())
    names = {env.get("USER", ""), env.get("LOGNAME", ""), home.name}
    return {n for n in names if len(n) >= 3 and _is_person(n)}


def configured_hashes(path=ACCOUNTS_FILE):
    """{sha256: number of hyphen-separated parts} from home_paths_accounts.json."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {a["sha256"]: int(a["parts"]) for a in data.get("accounts", [])}


def _name_pattern(names):
    names = sorted({n for n in names if n}, key=len, reverse=True)
    if not names:
        return None
    return re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z0-9_])",
                      re.IGNORECASE)


def scrub_tool_paths(text):
    """The tool's worktree and scratch paths to `<worktree>`, `<worktrees>` and `<scratch>`."""
    if TOOL not in text:
        return text
    text = _sub_with_prefix(_WORKTREE_CORE, "<worktree>", text)
    text = _sub_with_prefix(_WORKTREES_CORE, "<worktrees>", text)
    return TOOL_SCRATCH.sub("<scratch>", text)


def _sub_with_prefix(core, placeholder, text):
    """`_PREFIX + core` replaced, found core-first: a leading `[^...]*` run backtracks quadratically
    on long unbroken lines (raw JSON), so the prefix is matched only in a bounded window before
    each occurrence of the core."""
    out, last = [], 0
    for m in core.finditer(text):
        if m.start() < last:
            continue
        lo = max(last, m.start() - 512)
        prefix = _PREFIX_AT_END.search(text, lo, m.start())
        start = prefix.start() if prefix else m.start()
        out.append(text[last:start])
        out.append(placeholder)
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def scrub(text, names=()):
    """The tool's worktree and scratch paths to their placeholders, each home-directory prefix to
    `~`, then each named account to `<user>`; nothing else."""
    text = scrub_tool_paths(text)
    text = HOME_PATH.sub(lambda m: "~" if _is_person(m.group(2)) else m.group(0), text)
    pattern = _name_pattern(names)
    return pattern.sub(USER, text) if pattern else text


def _tracked_text_files(root):
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    for rel in out.stdout.decode("utf-8", errors="surrogateescape").split("\0"):
        if not rel:
            continue
        try:
            data = (Path(root) / rel).read_bytes()
        except (FileNotFoundError, IsADirectoryError):
            continue
        if _is_archive(rel):
            yield from _archive_texts(rel, data)
            continue
        if b"\0" in data[:8192]:
            data = _gunzipped_text(rel, data)
            if data is None:
                continue  # binary
        yield rel, data.decode("utf-8", errors="replace")


def _is_archive(rel):
    return rel.endswith((".tar.gz", ".tgz", ".tar"))


def _archive_texts(rel, data):
    """A tar archive as find() reads it: one listing of member names and owners, then each text
    member. An archive that cannot be read is skipped like any other binary."""
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            members = archive.getmembers()
            yield rel + _MEMBERS, "\n".join(f"{m.name}\towner {m.uname}:{m.gname}" for m in members)
            for m in members:
                if m.isfile():
                    body = archive.extractfile(m).read()
                    if b"\0" not in body[:8192]:
                        yield f"{rel}!{m.name}", body.decode("utf-8", errors="replace")
    except (tarfile.TarError, OSError, EOFError):
        return


def _gunzipped_text(rel, data):
    """A gzip-compressed text file's text (a retained `*.log.gz`), else None. A tar archive is
    binary once decompressed and is not read."""
    if not rel.endswith(".gz"):
        return None
    try:
        text = gzip.decompress(data)
    except (OSError, EOFError):
        return None
    return None if b"\0" in text[:8192] else text


def _account_hits(text, hashes):
    """Known-account names in `text`, matched by hash over runs of hyphen-separated parts."""
    found = set()
    sizes = sorted(set(hashes.values()))
    for word in set(WORD.findall(text)):
        parts = word.split("-")
        for size in sizes:
            for i in range(len(parts) - size + 1):
                candidate = "-".join(parts[i:i + size])
                if hashes.get(name_hash(candidate)) == size:
                    found.add(candidate)
    return found


def find(root=None, accounts=None, hashes=None):
    """[(path, line number, reason, line)] for every tracked text line that names an account.

    `accounts` adds plain names to look for (default: the running account); `hashes` replaces the
    configured {sha256: parts} map (default: home_paths_accounts.json)."""
    root = Path(root or REPO)
    known = dict(configured_hashes() if hashes is None else hashes)
    for name in (runtime_accounts() if accounts is None else accounts):
        known[name_hash(name)] = name.count("-") + 1
    files = list(_tracked_text_files(root))
    # first pass: the patterns, which also teach the bare-name scan the names they capture
    hits = []
    for rel, text in files:
        if not any(literal in text for literal in _LITERALS):
            continue  # every pattern needs one of these; a substring test is far cheaper than the regexes
        for number, line in enumerate(text.splitlines(), 1):
            reasons = []
            names = [m.group(2) for m in HOME_PATH.finditer(line) if _is_person(m.group(2))]
            if names:
                reasons.append("home directory")
            if any(_is_flat_person(m.group(2)) for m in FLAT_HOME.finditer(line)):
                reasons.append("flattened home directory")
            started = [m.group(1) for m in STARTED_BY.finditer(line) if _is_person(m.group(1))]
            if started:
                reasons.append("started by")
            if TOOL_DIR.search(line) or TOOL_SCRATCH.search(line):
                reasons.append("tool directory")
            owner = ARCHIVE_OWNER.search(line) if rel.endswith(_MEMBERS) else None
            if owner and _person_owner(*owner.groups()):
                reasons.append("archive owner")
            for name in names + started:
                known[name_hash(name)] = name.count("-") + 1
            if reasons:
                hits.append((rel, number, ", ".join(reasons), line))
    # second pass: the bare names of every known account
    flagged = {(h[0], h[1]) for h in hits}
    if known:
        for rel, text in files:
            if not _account_hits(text, known):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if (rel, number) not in flagged and _account_hits(line, known):
                    hits.append((rel, number, "account name", line))
    return sorted(hits)


def _person_owner(uname, gname):
    """An archive member owned by a person's account. The group (`staff`, `docker`) is not itself a
    finding; a known account name there is still caught by the bare-name scan, and the repack
    clears it together with the owner."""
    return bool(uname) and _is_person(uname)


def scrub_archive(data, names=()):
    """A tar archive's bytes with member names, text members and pax values scrubbed and a person's
    ownership neutralised; None when nothing changes. Order, modes and times are kept, and a gzip
    archive keeps its header timestamp."""
    gz = data[:2] == b"\x1f\x8b"
    raw = gzip.decompress(data) if gz else data
    changed = False
    out = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(raw)) as src, \
            tarfile.open(fileobj=out, mode="w", format=src.format,
                         pax_headers={k: scrub(v, names) for k, v in src.pax_headers.items()}) as dst:
        changed |= any(scrub(v, names) != v for v in src.pax_headers.values())
        for m in src.getmembers():
            body = src.extractfile(m).read() if m.isfile() else None
            ti = tarfile.TarInfo(scrub(m.name, names))
            for attr in ("size", "mtime", "mode", "type", "uid", "gid", "uname", "gname", "devmajor", "devminor"):
                setattr(ti, attr, getattr(m, attr))
            ti.linkname = scrub(m.linkname, names)
            ti.pax_headers = {k: scrub(v, names) for k, v in m.pax_headers.items()
                              if k not in ("uname", "gname", "uid", "gid")}
            if _person_owner(m.uname, m.gname):
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
            if body is not None and b"\0" not in body[:8192]:
                text = body.decode("utf-8", errors="surrogateescape")
                new = scrub(text, names)
                if new != text:
                    body = new.encode("utf-8", errors="surrogateescape")
                    ti.size = len(body)
            if (ti.name, ti.linkname, ti.uid, ti.gid, ti.uname, ti.gname, ti.size, ti.pax_headers) != \
                    (m.name, m.linkname, m.uid, m.gid, m.uname, m.gname, m.size, m.pax_headers) or \
                    (body is not None and body != src.extractfile(m).read()):
                changed = True
            dst.addfile(ti, io.BytesIO(body) if body is not None else None)
    if not changed:
        return None
    packed = out.getvalue()
    return gzip.compress(packed, compresslevel=9, mtime=int.from_bytes(data[4:8], "little")) if gz else packed


def scrub_file(path, names=()):
    """Rewrite home prefixes, account names and tool directories in one file in place; True when
    it changed."""
    p = Path(path)
    data = p.read_bytes()
    if _is_archive(p.name):
        new = scrub_archive(data, names)
        if new is None:
            return False
        p.write_bytes(new)
        return True
    inner = _gunzipped_text(p.name, data) if b"\0" in data[:8192] else None
    text = (data if inner is None else inner).decode("utf-8", errors="surrogateescape")
    new = scrub(text, names)
    if new == text:
        return False
    out = new.encode("utf-8", errors="surrogateescape")
    if inner is not None:
        # keep the original header's timestamp so only the content differs
        out = gzip.compress(out, compresslevel=9, mtime=int.from_bytes(data[4:8], "little"))
    p.write_bytes(out)
    return True


def redacted(line, names=()):
    """A hit as printed: what it would be after the scrub, so the report itself names no one."""
    line = FLAT_HOME.sub(lambda m: f"-{m.group(1)}-{USER}" if _is_flat_person(m.group(2)) else m.group(0), line)
    line = STARTED_BY.sub(lambda m: f"started by {USER} in {m.group(0)[-1]}", line)
    line = HOME_PATH.sub(lambda m: f"/{m.group(1)}/{USER}" if _is_person(m.group(2)) else m.group(0), line)
    line = ARCHIVE_OWNER.sub(lambda m: f"\towner {USER}:{m.group(2)}" if m.group(1) and _is_person(m.group(1)) else m.group(0), line)
    return scrub(line, names)[:200]


def main(argv):
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv and argv[0] == "scrub":
        names = set(runtime_accounts())
        files = []
        it = iter(argv[1:])
        for arg in it:
            if arg == "--account":
                names.add(next(it))
            else:
                files.append(arg)
        changed = [f for f in files if scrub_file(f, names)]
        print(f"rewrote {len(changed)} of {len(files)} file(s)")
        return 0
    if argv:
        print(f"unknown arguments {argv!r}\n{__doc__}", file=sys.stderr)
        return 2
    hits = find()
    for path, number, reason, text in hits:
        print(f"{path}:{number}: [{reason}] {redacted(text, runtime_accounts())}")
    if hits:
        print(f"FAIL: {len(hits)} tracked line(s) in {len({h[0] for h in hits})} file(s) name a local "
              f"account (shown as they would be after the scrub). Write paths relative to the "
              f"repository or `~`; rewrite an existing file with "
              f"`python3 scripts/check_home_paths.py scrub <file>` and update any hash that covers it.")
        return 1
    print("ok: no tracked text names a local account")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
