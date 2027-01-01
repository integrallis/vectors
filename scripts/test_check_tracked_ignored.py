"""Fixtures for check_tracked_ignored.py (run: python3 -m unittest discover -s scripts -p 'test_check_tracked_ignored.py')."""
import unittest

import check_tracked_ignored as check

# The LEGACY list as of #272. It may only shrink: removing an entry passes, adding one fails here.
PINNED_LEGACY = frozenset({
    "experiments/perf-builder-visited-set/BuilderVisitedMicrobench.class",
})


class RefusedTest(unittest.TestCase):
    def assertRefused(self, path, ignored=False):
        self.assertIsNotNone(check.refused(path, ignored), path)

    def assertAllowed(self, path, ignored=False):
        self.assertIsNone(check.refused(path, ignored), path)

    def test_build_and_gradle_state_are_denied_even_in_evidence_roots(self):
        self.assertRefused("vectors-core/build/classes/A.class", ignored=True)
        self.assertRefused("benchmark-results/foo/build/x.txt", ignored=True)
        self.assertRefused("benchmark-results/foo/.gradle/x.bin", ignored=True)
        self.assertRefused("scripts/a/evidence/.gradle/8.0/file.lock", ignored=True)
        self.assertRefused(".gradle/config.properties")

    def test_env_files_are_denied_everywhere_but_templates_are_allowed(self):
        self.assertRefused(".env", ignored=True)
        self.assertRefused("benchmark-results/foo/.env", ignored=True)
        self.assertRefused("benchmark-results/foo/.env.local", ignored=True)
        self.assertRefused("deploy/prod.env", ignored=True)
        self.assertAllowed(".env.example")
        self.assertAllowed("demos/rag-multimodal/.env.example")

    def test_direnv_files_and_native_libraries_are_refused(self):
        self.assertRefused(".envrc")
        self.assertRefused("benchmark-results/foo/.envrc", ignored=True)
        self.assertRefused("native/libvectors.dylib")
        self.assertRefused("benchmark-results/foo/libx.dylib", ignored=True)

    def test_artifacts_are_refused_whether_or_not_gitignore_covers_them(self):
        for path in ["lib/tool.jar", "heap/java_pid1.hprof", "rec.jfr", "native/libx.so",
                     "module/target/classes/A.class", "benchmark-results/foo/agent.jar"]:
            self.assertRefused(path, ignored=False)
        self.assertAllowed("gradle/wrapper/gradle-wrapper.jar")

    def test_ignored_paths_are_allowed_only_as_evidence_or_legacy(self):
        self.assertAllowed("benchmark-results/foo/out/run.json", ignored=True)
        self.assertAllowed("scripts/x/evidence/run.log", ignored=True)
        self.assertRefused("vectors-core/notes.log", ignored=True)
        self.assertAllowed(next(iter(check.LEGACY)), ignored=True)
        self.assertAllowed("README.md", ignored=False)

    def test_a_base_that_is_given_must_exist(self):
        exists = {"abc123"}.__contains__
        self.assertEqual("abc123..HEAD", check.commit_range("abc123", exists))
        # No base for the event (manual run, new branch push): tree-only, said explicitly.
        self.assertIsNone(check.commit_range("", exists))
        self.assertIsNone(check.commit_range("0" * 40, exists))
        # A base that was given but is missing (shallow clone, rewritten history) must not pass.
        with self.assertRaises(check.MissingBase):
            check.commit_range("deadbeef", exists)

    def test_legacy_can_only_shrink(self):
        self.assertLessEqual(check.LEGACY, PINNED_LEGACY, "LEGACY gained an entry; it may only shrink")


if __name__ == "__main__":
    unittest.main()
