#!/usr/bin/env python3
r"""No tracked text names a local account.

The repository is public, and raw logs, JMH JSON and recorded commands captured on a workstation
carried the operator's home directory in every absolute path. This reads every tracked file: text
(UTF-8, or UTF-16 with a byte-order mark), and the members of gzip, tar, zip and jar archives, at
any depth; any other binary is read as Latin-1 for the path patterns. It fails on:

  - a home directory: `/Users/<name>`, `/USERS/<name>`, `/home/<name>`, `C:\Users\<name>`, with
    `/` or `\` separators, JSON-escaped (`\/Users\/`), URL-encoded (`%2FUsers%2F`), after
    `file://`, or split over a line break or a backslash continuation
  - its flattened form, as in temporary-directory names: `-Users-<name>-...`, `-home-<name>-...`
  - Spring Boot's startup line: `... started by <name> in <dir>`
  - the bare name of a known account, anywhere
  - the coding tool's own directories, which carry a vendor name: a worktree it made (shown as
    `<worktree>/...`, the remainder repository-relative), the folder holding those
    (`<worktrees>`), and its session scratch space (`<scratch>`)
  - in a tar archive: a member's name or text, and an owner that is a person's account
  - in code, a home path the language does not expand: a `~/` literal opened, imported or put on
    `sys.path` by Python, Node or Gradle, a quoted `"~/..."` in a shell assignment, and a scrub
    placeholder (`<scratch>`, `<worktree>`, `<user>`) in a shell command

A binary that must keep its bytes is listed with the reason in home_paths_baseline.json; an entry
that no longer matches anything fails too, so the list can only shrink.

Service and placeholder accounts are not people and are allowed (ALLOWED_ACCOUNTS): GitHub's
`runner` and `runneradmin`, the bench boxes' `ubuntu` and `root`, the Jupyter image's `jovyan`,
the documentation placeholder `user`, and macOS's `Shared`.

Known accounts are derived, never written into the repository: the names the three patterns
capture, the account running the check ($USER, $LOGNAME, the home directory's name), and
home_paths_accounts.json beside this script, which holds only the SHA-256 of each lower-cased name
and its number of `-`/`.`-separated parts.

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
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ACCOUNTS_FILE = HERE / "home_paths_accounts.json"
BASELINE_FILE = HERE / "home_paths_baseline.json"
# The guard and its fixtures spell out the forms they reject; they are exempt from the code rule.
SELF = frozenset({"check_home_paths.py", "test_check_home_paths.py", "check-home-paths.py", "test_home_paths.py",
                  "home_paths.py"})

# Accounts that are not a person's.
ALLOWED_ACCOUNTS = frozenset({"Default", "Public", "Shared", "jovyan", "root", "runner", "runneradmin", "ubuntu",
                              "user"})
_ALLOWED_LOWER = frozenset(a.lower() for a in ALLOWED_ACCOUNTS)
USER = "<user>"

# A home directory at the start of a path: not preceded by a word character, '.', '-' or another
# path segment, so `https://host/home/x` and `foo/Users/x` are not mistaken for one. `file://` is
# the one scheme whose authority is empty, so what follows it is a local path. Separators are `/`
# or `\`, repeated for JSON escaping. The directory is matched in its usual spellings and in upper
# case; lower-case `users` only after a drive letter, because `/users/<id>` is a common web route.
_DIR = r"(Users|USERS|Home|HOME|home|(?<=[A-Za-z]:[/\\])users|(?<=[A-Za-z]:\\\\)users)"
_NAME = r"([A-Za-z0-9._-]+)"
# one separator: `/`, `\`, or its JSON-escaped forms `\/` and `\\`
_SEP = r"(?:\\{1,2}/?|/)"
HOME_PATH = re.compile(r"(?:(?<=file://)|(?<![\w.\-/\\]))" + _SEP + _DIR + _SEP + _NAME)
# URL-encoded, as in a `file:` link or a query string: `%2FUsers%2F<name>`
URL_HOME = re.compile(r"(?:%2[Ff]|%5[Cc])(Users|USERS|Home|HOME|home)(?:%2[Ff]|%5[Cc])" + _NAME)
# split over a line break right after the directory
SPLIT_HOME = re.compile(r"(?<![\w.\-/\\])" + _SEP + r"(Users|USERS|Home|HOME|home)" + _SEP + r"[ \t]*\r?\n[ \t]*" + _NAME)
# The same path flattened into one name, as tools do for per-directory temporary or state folders.
# Where the name ends cannot be told from the text, so anything but an allowed account or an
# already-scrubbed `<user>` is a hit.
FLAT_HOME = re.compile(r"(?<![\w\-])-(Users|USERS|home|HOME)-(<user>|[A-Za-z0-9._]+)")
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

# Each pattern above contains one of these, compared in lower case.
_LITERALS = ("users", "home", "started by ", "." + TOOL + "/", "/tmp/" + TOOL + "-", "\towner ")
# Candidate words for the bare-name scan; a name with `-` or `.` in it is matched as a run of parts.
WORD = re.compile(r"[A-Za-z0-9_]+(?:[-.][A-Za-z0-9_]+)*")
_PARTS = re.compile(r"[-.]")
_SPLIT_KEEP = re.compile(r"([-.])")

_LINE_LITERALS = _LITERALS + ("%2", "%5")
_FILE_LITERALS = _LINE_LITERALS + ("\\\n",)
# a word with no `-` or `.` is one part, so when every known name has two or more it cannot match.
# Anchored at a word start and possessive, so a long run with no separator is rejected in one step.
WORD_MULTI = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z0-9_]++(?:[-.][A-Za-z0-9_]++)+")


def _has(text, literals):
    """Whether `text` holds one of `literals`, ignoring case: a substring test, far cheaper than a
    case-insensitive regex over megabytes."""
    low = text.lower()
    return any(x in low for x in literals)

# Code that reads a path the language does not expand. Each rule is (extensions, pattern, expander):
# a line matching the pattern is a hit unless it also calls the expander.
_CODE_RULES = (
    ((".py",), re.compile(r"(?:\b(?:open|Path|PurePath|chdir|listdir|scandir|glob|iglob|exists|isfile|isdir|"
                          r"insert|append|read_text|read_bytes)\s*\(\s*(?:\d+\s*,\s*)?|(?:^|;)\s*[A-Za-z_][\w.]*\s*=\s*)"
                          r"[rbuRBU]?['\"]~/"), re.compile(r"expanduser|Path\.home|\bHOME\b")),
    ((".mjs", ".js", ".cjs", ".ts"), re.compile(r"(?:\bfrom\s+|\bimport\s*\(\s*|\brequire\s*\(\s*|"
                                               r"\b(?:readFileSync|readFile|existsSync|open|createReadStream)\s*\(\s*)"
                                               r"['\"`]~/"), re.compile(r"homedir|\bHOME\b")),
    ((".gradle", ".kts", ".groovy"), re.compile(r"\b(?:file|files|fileTree|layout\.\w+\.file)\s*\(\s*['\"]~/"),
     re.compile(r"user\.home")),
    ((".sh", ".bash"), re.compile(r"=['\"]~/|(?:^|[\s=])<(?:scratch|worktree|worktrees|user)>"), None),
)


def _is_person(name):
    return name.lower() not in _ALLOWED_LOWER and name != USER


def _parts(name):
    return len(_PARTS.split(name))


def _is_flat_person(name):
    # the flattened form cannot say where the name ends: `-home-runner-work-...` is `runner`
    low = name.lower()
    return _is_person(name) and not any(low == a or low.startswith(a + "-") for a in _ALLOWED_LOWER)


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
    """{sha256: number of `-`/`.`-separated parts} from home_paths_accounts.json."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {a["sha256"]: int(a["parts"]) for a in data.get("accounts", [])}


def configured_lengths(path=ACCOUNTS_FILE):
    """The name lengths recorded beside the hashes, or None when any entry has none. A length lets
    the bare-name scan skip every word of another length instead of hashing it: raw logs hold
    millions of distinct hyphenated words (UUIDs, timestamps) and hashing each one is the cost."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return set()
    lengths = [a.get("length") for a in data.get("accounts", [])]
    return None if any(n is None for n in lengths) else set(lengths)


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
    text = URL_HOME.sub(lambda m: "~" if _is_person(m.group(2)) else m.group(0), text)
    pattern = _name_pattern(names)
    return pattern.sub(USER, text) if pattern else text


def _tracked_files(root):
    out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    for rel in out.stdout.decode("utf-8", errors="surrogateescape").split("\0"):
        if not rel:
            continue
        try:
            yield rel, (Path(root) / rel).read_bytes()
        except (FileNotFoundError, IsADirectoryError):
            continue


def _is_archive(rel):
    return rel.endswith((".tar.gz", ".tgz", ".tar"))


def _contents(label, data, depth=0):
    """(label, text, binary) for a file and, at any depth, every member of the archives inside it.
    A gzip stream is read whatever its name; a tar archive yields one listing of member names and
    owners (`<label>!<members>`), a zip or jar one of member names and its comment, and each member
    as `<label>!<member>`. Text is UTF-8, or UTF-16 with a byte-order mark; anything else with a
    NUL in it is binary, read as Latin-1 so each byte is one character."""
    if depth > 4:
        yield label, data.decode("latin-1"), True
        return
    if data[:2] == b"\x1f\x8b":
        try:
            inner = gzip.decompress(data)
        except (OSError, EOFError, zlib.error):
            inner = None
        if inner is not None:
            yield from _contents(label, inner, depth + 1)
            return
    if _is_archive(label) or data[257:262] == b"ustar":
        try:
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                members = archive.getmembers()
                yield label + _MEMBERS, "\n".join(f"{m.name} {m.linkname}\towner {m.uname}:{m.gname}"
                                                  for m in members), False
                for m in members:
                    if m.isfile():
                        yield from _contents(f"{label}!{m.name}", archive.extractfile(m).read(), depth + 1)
            return
        except (tarfile.TarError, OSError, EOFError):
            pass
    if data[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = archive.namelist()
                yield label + _MEMBERS, "\n".join(names + [archive.comment.decode("latin-1")]), False
                for name in names:
                    if not name.endswith("/"):
                        yield from _contents(f"{label}!{name}", archive.read(name), depth + 1)
            return
        except (zipfile.BadZipFile, OSError, EOFError, NotImplementedError, RuntimeError):
            pass
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        yield label, data.decode("utf-16", errors="replace"), False
        return
    if b"\0" in data[:8192]:
        yield label, data.decode("latin-1"), True
        return
    yield label, data.decode("utf-8", errors="replace"), False


def _gunzipped_text(rel, data):
    """A gzip-compressed text file's text (a retained `*.log.gz`), else None. A tar archive is
    binary once decompressed and is not read."""
    if data[:2] != b"\x1f\x8b":
        return None
    try:
        text = gzip.decompress(data)
    except (OSError, EOFError, zlib.error):
        return None
    return None if b"\0" in text[:8192] else text


def _path_hits(text):
    """(start, reason, names) for every path-shaped finding in `text`, line breaks included."""
    found = []
    for m in HOME_PATH.finditer(text):
        if _is_person(m.group(2)):
            found.append((m.start(), "home directory", [m.group(2)]))
    for m in URL_HOME.finditer(text):
        if _is_person(m.group(2)):
            found.append((m.start(), "url-encoded home directory", [m.group(2)]))
    for m in FLAT_HOME.finditer(text):
        if _is_flat_person(m.group(2)):
            found.append((m.start(), "flattened home directory", []))
    for m in STARTED_BY.finditer(text):
        if _is_person(m.group(1)):
            found.append((m.start(), "started by", [m.group(1)]))
    for pattern in (TOOL_DIR, TOOL_SCRATCH):
        for m in pattern.finditer(text):
            found.append((m.start(), "tool directory", []))
    return found


def _split_hits(text):
    """Home directories split over a line break, or over a backslash-newline continuation: (start in
    `text`, reason, names)."""
    found = [(m.start(), "home directory split over lines", [m.group(2)])
             for m in SPLIT_HOME.finditer(text) if _is_person(m.group(2))]
    if "\\\n" in text:
        cuts, joined, last, length = [], [], 0, 0
        for m in re.finditer(r"\\\r?\n", text):
            joined.append(text[last:m.start()])
            length += m.start() - last
            cuts.append((length, m.end() - m.start()))
            last = m.end()
        joined.append(text[last:])
        flat = "".join(joined)
        for start, reason, names in _path_hits(flat):
            shift = sum(width for at, width in cuts if at <= start)
            found.append((start + shift, reason + " split over lines", names))
    return found


_CODE_EXTENSIONS = tuple(e for extensions, _, _ in _CODE_RULES for e in extensions)


def _code_hits(rel, line):
    name = rel.rsplit("!", 1)[-1]
    if os.path.basename(name) in SELF:
        return []
    for extensions, pattern, expander in _CODE_RULES:
        if name.endswith(extensions) and not line.lstrip().startswith(("#", "//")) and pattern.search(line):
            if expander is None or not expander.search(line):
                return ["unexpanded home in code"]
    return []


def baseline(path=BASELINE_FILE):
    """{path: reason} for files that keep a finding by decision; see home_paths_baseline.json."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {entry["path"]: entry["reason"] for entry in data.get("files", [])}


def _account_hits(text, hashes, lengths=None):
    """Known-account names in `text`, matched by hash over runs of `-`/`.`-separated parts."""
    found = set()
    sizes = tuple(sorted(set(hashes.values())))
    words = WORD if 1 in sizes else WORD_MULTI
    if lengths is not None:
        if not lengths:
            return found
        for candidate in set(_sized_rx(tuple(sorted(lengths))).findall(text)):
            if hashes.get(name_hash(candidate)) == _parts(candidate):
                found.add(candidate)
        return found
    for word in set(words.findall(text)):
        for candidate, size in _candidates(word, sizes):
            if hashes.get(name_hash(candidate)) == size:
                found.add(candidate)
    return found


@functools.lru_cache(maxsize=None)
def _sized_rx(lengths):
    """Every run of whole `-`/`.`-separated parts with one of `lengths`, overlapping runs included:
    one regex pass over the text instead of a Python loop over its words. A run starts at a word
    boundary and ends where no word character follows."""
    body = "|".join(f"[A-Za-z0-9_][A-Za-z0-9_.-]{{{n - 2}}}[A-Za-z0-9_]" if n >= 2 else "[A-Za-z0-9_]"
                    for n in lengths)
    return re.compile(r"\b(?=(" + body + r")(?![A-Za-z0-9_]))", re.ASCII)


@functools.lru_cache(maxsize=1 << 20)
def _candidates(word, sizes):
    """Every run of `size` consecutive `-`/`.`-separated parts of `word`, with its separators."""
    if "-" not in word and "." not in word:
        return ((word, 1),) if 1 in sizes else ()
    pieces = _SPLIT_KEEP.split(word)  # parts at even indices, their separators between
    parts = len(pieces) // 2 + 1
    return tuple(("".join(pieces[2 * i:2 * (i + size) - 1]), size)
                 for size in sizes for i in range(parts - size + 1))


def find(root=None, accounts=None, hashes=None, allowed=None):
    """[(path, line number, reason, line)] for every tracked line that names an account. A binary's
    "line number" is the byte offset of the finding.

    `accounts` adds plain names to look for (default: the running account); `hashes` replaces the
    configured {sha256: parts} map (default: home_paths_accounts.json); `allowed` replaces the
    baseline {path: reason} (default: home_paths_baseline.json).

    Files are read one at a time, never all held at once: decompressed archives can be gigabytes.
    A name the patterns learn is looked for in the files already read by a second pass, which
    only runs when there is such a name."""
    root = Path(root or REPO)
    known = dict(configured_hashes() if hashes is None else hashes)
    # without a length for every configured hash, nothing can be skipped
    lengths = configured_lengths() if hashes is None else (set() if not hashes else None)
    for name in (runtime_accounts() if accounts is None else accounts):
        known[name_hash(name)] = _parts(name)
        if lengths is not None:
            lengths.add(len(name))
    initial = dict(known)
    allowed = baseline() if allowed is None else allowed
    hits, flagged = [], set()
    for rel, data in _tracked_files(root):
        for label, text, binary in _contents(rel, data):
            found = _pattern_hits(label, text, binary, known, lengths)
            hits += found
            flagged.update((h[0], h[1]) for h in found)
            if not binary:
                hits += _name_hits(label, text, known, flagged, lengths)
    learned = {h: p for h, p in known.items() if h not in initial}
    if learned:
        for rel, data in _tracked_files(root):
            for label, text, binary in _contents(rel, data):
                if not binary:
                    found = _name_hits(label, text, learned, flagged, lengths)
                    hits += found
                    flagged.update((h[0], h[1]) for h in found)
    # a file kept by decision: its findings are expected, and an entry that finds nothing is stale
    kept = {path: [h for h in hits if h[0].split("!", 1)[0] == path] for path in allowed}
    hits = [h for h in hits if h[0].split("!", 1)[0] not in allowed]
    for path, reason in allowed.items():
        if not kept[path]:
            hits.append((path, 0, "baseline entry matches nothing; remove it", reason))
    return sorted(set(hits))


def _pattern_hits(rel, text, binary, known, lengths=None):
    """The path, Spring, tool, owner and code findings in one file's text; names the path and
    Spring patterns capture are added to `known`."""
    hits = []
    if binary:
        if _has(text, _FILE_LITERALS):
            for start, reason, _ in _path_hits(text):
                hits.append((rel, start, "in a binary: " + reason, text[max(0, start - 40):start + 80]))
        return hits
    code = rel.rsplit("!", 1)[-1].endswith(_CODE_EXTENSIONS)
    if not _has(text, _FILE_LITERALS) and not (code and ("~/" in text or "<" in text)):
        return hits
    if code:
        candidates = enumerate(text.splitlines(), 1)
    else:
        candidates = _literal_lines(text)
    for number, line in candidates:
        reasons = []
        if _has(line, _LINE_LITERALS):
            found = _path_hits(line)
            reasons = sorted({reason for _, reason, _ in found})
            for _, _, names in found:
                for name in names:
                    known[name_hash(name)] = _parts(name)
                    if lengths is not None:
                        lengths.add(len(name))
            owner = ARCHIVE_OWNER.search(line) if rel.endswith(_MEMBERS) else None
            if owner and _person_owner(*owner.groups()):
                reasons.append("archive owner")
        if code and ("~" in line or "<" in line):
            reasons += _code_hits(rel, line)
        if reasons:
            hits.append((rel, number, ", ".join(reasons), line))
    seen = {h[1] for h in hits}
    lines = None
    for start, reason, names in _split_hits(text):
        lines = text.splitlines() if lines is None else lines
        number = text.count("\n", 0, start) + 1
        for name in names:
            known[name_hash(name)] = _parts(name)
            if lengths is not None:
                lengths.add(len(name))
        if number not in seen:
            seen.add(number)
            hits.append((rel, number, reason, lines[number - 1] if number <= len(lines) else ""))
    return hits


def _literal_lines(text):
    """(line number, line) for each line holding one of the path literals, found with substring
    searches over the whole text rather than a loop over every line: decompressed raw output runs
    to gigabytes, and almost none of its lines can match."""
    low = text.lower()
    starts = set()
    for literal in _LINE_LITERALS:
        at = low.find(literal)
        while at != -1:
            starts.add(text.rfind("\n", 0, at) + 1)
            at = low.find(literal, at + 1)
    line_number, last = 1, 0
    for start in sorted(starts):
        line_number += text.count("\n", last, start)
        last = start
        end = text.find("\n", start)
        yield line_number, text[start:end if end != -1 else len(text)].rstrip("\r")


def _name_hits(rel, text, hashes, flagged, lengths=None):
    """Lines of `text` holding the bare name of an account in `hashes`, unless already flagged."""
    if not hashes or not _account_hits(text, hashes, lengths):
        return []
    return [(rel, number, "account name", line) for number, line in enumerate(text.splitlines(), 1)
            if (rel, number) not in flagged and _account_hits(line, hashes, lengths)]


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
    inner = _gunzipped_text(p.name, data)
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
    line = URL_HOME.sub(lambda m: f"%2F{m.group(1)}%2F{USER}" if _is_person(m.group(2)) else m.group(0), line)
    line = SPLIT_HOME.sub(lambda m: f"/{m.group(1)}/\n{USER}" if _is_person(m.group(2)) else m.group(0), line)
    line = ARCHIVE_OWNER.sub(lambda m: f"\towner {USER}:{m.group(2)}" if m.group(1) and _is_person(m.group(1)) else m.group(0), line)
    return scrub(line, names)[:200].replace("\n", " ").replace("\r", " ")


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
