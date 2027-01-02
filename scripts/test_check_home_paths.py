"""Fixtures for check_home_paths.py: each form of a local account it must reject, in a scratch git
repository, and the service accounts and prose it must accept.

Paths are built from parts so this file does not itself hold anything the scan rejects.
"""

import gzip
import importlib.util
import pathlib
import re
import subprocess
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
}
WANT = [
    ("a.log", 2, "home directory"), ("b.json", 1, "home directory"),
    ("c.json", 1, "flattened home directory"), ("d.log", 1, "started by"),
    ("e.txt", 1, "account name"), ("e.txt", 2, "account name"),
    ("f.txt", 1, "account name"), ("g.log.gz", 1, "home directory"),
]
ALLOWED = (
    "/" + "home/runner/work/vectors/vectors/x\n"
    "/" + "Users/runner/work/x and /" + "Users/runneradmin/x\n"
    "/" + "home/ubuntu/vectors and /" + "home/jovyan/work and /" + "home/user/.modeljars\n"
    "/" + "Users/Shared/x and https://host/" + "home/someone/x and a/" + "Users/b\n"
    f"/tmp/w/{FLAT}<user>-Code and /tmp/{'-home-'}runner-work\n"
    f"{STARTED}root in /x and {STARTED}the time\n"
    "someones awesome fourth-personal\n"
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

    def test_a_tar_archive_and_binary_data_are_not_read(self):
        self.assertEqual([], self.hits({"a.tar.gz": gzip.compress(b"\0" + MAC.encode()),
                                        "b.bin": b"\0" + MAC.encode()}))

    def test_the_report_names_no_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = scratch_repo(tmp, FIXTURES)
            found = hp.find(root, accounts=set(), hashes={})
        for _, _, _, line in found:
            self.assertNotIn("someone", hp.redacted(line, {"someone", "third"}))
            self.assertNotIn("other-x", hp.redacted(line))

    def test_hashes_are_read_case_insensitively(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "accounts.json"
            path.write_text('{"accounts": [{"sha256": "%s", "parts": 2}]}' % hp.name_hash("Fourth-Person"))
            self.assertEqual({hp.name_hash("fourth-person"): 2}, hp.configured_hashes(path))

    def test_the_fixtures_pass_with_each_rule_switched_off(self):
        # A fixture that still fails with its rule disabled is not testing that rule.
        for rule in ("HOME_PATH", "FLAT_HOME", "STARTED_BY"):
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
