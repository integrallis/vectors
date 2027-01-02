"""Fixtures for check_home_paths.py: each form of a local account it must reject, in a scratch git
repository, and the service accounts and prose it must accept.

Paths are built from parts so this file does not itself hold anything the scan rejects.
"""

import gzip
import importlib.util
import io
import pathlib
import re
import subprocess
import tarfile
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "check_home_paths", pathlib.Path(__file__).with_name("check_home_paths.py"))
hp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hp)

MAC = "/" + "Users" + "/someone"
LINUX = "/" + "home" + "/someone"
FLAT = "-" + "Users" + "-"
STARTED = "started" + " by "
NEVER = re.compile(r"(?!x)x")
DOT = "." + hp.TOOL
UUID = "7c13e3ee-69b1-4a17-9bc4-eb05afcb385c"


def tar_gz(members, owner=("someone", "staff"), mtime=1234):
    """A gzip tar archive of {name: text} owned by `owner`."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name, text in members.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.uid, info.gid = len(data), 1700000000, 501, 20
            info.uname, info.gname = owner
            archive.addfile(info, io.BytesIO(data))
    return gzip.compress(out.getvalue(), mtime=mtime)


def scratch_repo(tmp, files):
    root = pathlib.Path(tmp)
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "--force", "."], check=True)
    return root


FIXTURES = {
    "a.log": f"# JMH version: 1.37\n# VM invoker: {MAC}/.sdkman/candidates/java/25/bin/java\n",
    "b.json": f'{{"jar": "file://{MAC}/Code/x.jar"}}\n',
    "c.json": f'"p": "/private/tmp/w-1/{FLAT}other-x-Code/y"\n',
    "d.log": f"Starting S (s.jar {STARTED}third in ~/r)\n",
    "e.txt": "written by someone\nand by third\n",
    "f.txt": "hashed: Fourth-Person here\n",
    "g.log.gz": gzip.compress(f"at {LINUX}/x\n".encode()),
    "h.log": f"out: <projects>/m/{DOT}/worktrees/agent-9f/x.tsv\n",
    "i.log": f"wrote /private/tmp/{hp.TOOL}-501/s/{UUID}/u.txt\n",
    "j.tar.gz": tar_gz({"raw/a.txt": "plain\n", "raw/b.log": f"at {MAC}/x\n"}),
}
WANT = [
    ("a.log", 2, "home directory"), ("b.json", 1, "home directory"),
    ("c.json", 1, "flattened home directory"), ("d.log", 1, "started by"),
    ("e.txt", 1, "account name"), ("e.txt", 2, "account name"),
    ("f.txt", 1, "account name"), ("g.log.gz", 1, "home directory"),
    ("h.log", 1, "tool directory"), ("i.log", 1, "tool directory"),
    ("j.tar.gz!<members>", 1, "archive owner"), ("j.tar.gz!<members>", 2, "archive owner"),
    ("j.tar.gz!raw/b.log", 1, "home directory"),
]
ALLOWED = (
    "/" + "home/runner/work/vectors/vectors/x\n"
    "/" + "Users/runner/work/x and /" + "Users/runneradmin/x\n"
    "/" + "home/ubuntu/vectors and /" + "home/jovyan/work and /" + "home/user/.modeljars\n"
    "/" + "Users/Shared/x and https://host/" + "home/someone/x and a/" + "Users/b\n"
    f"/tmp/w/{FLAT}<user>-Code and /tmp/{'-home-'}runner-work\n"
    f"{STARTED}root in /x and {STARTED}the time\n"
    "someones awesome fourth-personal\n"
    f"model {hp.TOOL}-3-5-sonnet and .[c]{hp.TOOL[1:]}/ and marie-{hp.TOOL}\n"
)


class FindTest(unittest.TestCase):
    def hits(self, files, accounts=frozenset()):
        with tempfile.TemporaryDirectory() as tmp:
            root = scratch_repo(tmp, files)
            found = hp.find(root, accounts=set(accounts), hashes={hp.name_hash("fourth-person"): 2})
        return sorted((h[0], h[1], h[2]) for h in found)

    def test_every_form_is_caught(self):
        self.assertEqual(WANT, self.hits(FIXTURES))

    def test_service_accounts_and_prose_are_not_hits(self):
        self.assertEqual([], self.hits({"ok.txt": ALLOWED}))

    def test_the_running_account_is_found_as_a_bare_name(self):
        self.assertEqual([("x.txt", 1, "account name")], self.hits({"x.txt": "by Alice-B\n"}, {"alice-b"}))

    def test_binary_data_and_a_service_owned_archive_are_not_hits(self):
        self.assertEqual([], self.hits({"a.tar.gz": gzip.compress(b"\0" + MAC.encode()),
                                        "b.bin": b"\0" + MAC.encode(),
                                        "c.tar.gz": tar_gz({"x.txt": "ok\n"}, owner=("runner", "docker")),
                                        "d.tar.gz": tar_gz({"x.txt": "ok\n"}, owner=("", ""))}))

    def test_the_report_names_no_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = scratch_repo(tmp, FIXTURES)
            found = hp.find(root, accounts=set(), hashes={})
        for _, _, _, line in found:
            self.assertNotIn("someone", hp.redacted(line, {"someone", "third"}))
            self.assertNotIn("other-x", hp.redacted(line))
            self.assertNotIn(hp.TOOL, hp.redacted(line).lower())

    def test_hashes_are_read_case_insensitively(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "accounts.json"
            path.write_text('{"accounts": [{"sha256": "%s", "parts": 2}]}' % hp.name_hash("Fourth-Person"))
            self.assertEqual({hp.name_hash("fourth-person"): 2}, hp.configured_hashes(path))

    def test_the_fixtures_pass_with_each_rule_switched_off(self):
        # A fixture that still fails with its rule disabled is not testing that rule.
        for rule in ("HOME_PATH", "FLAT_HOME", "STARTED_BY", "TOOL_DIR", "TOOL_SCRATCH", "ARCHIVE_OWNER"):
            saved = getattr(hp, rule)
            try:
                setattr(hp, rule, NEVER)
                got = self.hits(FIXTURES)
            finally:
                setattr(hp, rule, saved)
            self.assertNotEqual(WANT, got, f"{rule} switched off and every fixture still fails")


class ScrubTest(unittest.TestCase):
    def test_only_the_home_prefix_changes(self):
        line = f"# VM invoker: {MAC}/.sdkman/candidates/java/25/bin/java"
        self.assertEqual("# VM invoker: ~/.sdkman/candidates/java/25/bin/java", hp.scrub(line))
        self.assertEqual("(file://~/x.jar)", hp.scrub(f"(file://{MAC}/x.jar)"))
        self.assertEqual('"-Dx=~/data", "-Dy=~"', hp.scrub(f'"-Dx={LINUX}/data", "-Dy={MAC}"'))
        for keep in ("/" + "home/runner/work/x", "https://host/" + "home/someone/x", "a/" + "Users/b"):
            self.assertEqual(keep, hp.scrub(keep))

    def test_names_become_a_placeholder_as_whole_words(self):
        names = {"some-one"}
        self.assertEqual(f"/tmp/w/{FLAT}<user>-Code/x", hp.scrub(f"/tmp/w/{FLAT}some-one-Code/x", names))
        self.assertEqual("owner: <user>.", hp.scrub("owner: Some-One.", names))
        for keep in ("some-ones", "awesome-one", "some-one_x"):
            self.assertEqual(keep, hp.scrub(keep, names))

    def test_tool_directories_become_placeholders(self):
        cases = {
            f"at ~/Code/p/models/{DOT}/worktrees/fix-197/scripts/a.py": "at <worktree>/scripts/a.py",
            f"`$repo/..` is `{DOT}/worktrees/`.": "`$repo/..` is `<worktrees>/`.",
            f"/private/tmp/{hp.TOOL}-501/{FLAT}x-Code/{UUID}/scratchpad/out.txt": "<scratch>/scratchpad/out.txt",
            f"/tmp/{hp.TOOL}-1000/run.log": "<scratch>/run.log",
        }
        for given, want in cases.items():
            self.assertEqual(want, hp.scrub(given))
        for keep in (f"{hp.TOOL}-3-5-sonnet", f"Jean-{hp.TOOL.capitalize()} Juncker"):
            self.assertEqual(keep, hp.scrub(keep))

    def test_an_archive_is_repacked_with_a_neutral_owner_and_scrubbed_text(self):
        data = tar_gz({"raw/a.txt": "plain\n", "raw/b.log": f"at {MAC}/x\n"})
        new = hp.scrub_archive(data)
        self.assertEqual(1234, int.from_bytes(new[4:8], "little"))
        with tarfile.open(fileobj=io.BytesIO(new)) as archive:
            members = archive.getmembers()
            self.assertEqual(["raw/a.txt", "raw/b.log"], [m.name for m in members])
            self.assertEqual({("", "", 0, 0)}, {(m.uname, m.gname, m.uid, m.gid) for m in members})
            self.assertEqual({1700000000}, {m.mtime for m in members})
            self.assertEqual(b"plain\n", archive.extractfile("raw/a.txt").read())
            self.assertEqual(b"at ~/x\n", archive.extractfile("raw/b.log").read())
        self.assertIsNone(hp.scrub_archive(new))
        self.assertIsNone(hp.scrub_archive(tar_gz({"x.txt": "ok\n"}, owner=("runner", "docker"))))

    def test_a_gzip_log_is_rewritten_and_stays_gzip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "x.log.gz"
            path.write_bytes(gzip.compress(f"at {MAC}/x\n".encode(), mtime=1234))
            self.assertTrue(hp.scrub_file(path))
            data = path.read_bytes()
            self.assertEqual(b"at ~/x\n", gzip.decompress(data))
            self.assertEqual(1234, int.from_bytes(data[4:8], "little"))
            self.assertFalse(hp.scrub_file(path))

    def test_the_running_account_is_a_person_only_if_not_a_service_account(self):
        self.assertEqual({"some-one"}, hp.runtime_accounts({"USER": "some-one", "LOGNAME": "root"}, home="/root"))
        self.assertEqual(set(), hp.runtime_accounts({"USER": "runner"}, home="/" + "home/runner"))


if __name__ == "__main__":
    unittest.main()
