"""scripts/run_fuzzers.sh: every target runs to its end, and any failure or empty run is an error."""

import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
CLEAN = 'echo "Done 5 runs in 1 second(s)"'
# Leaves its input where libFuzzer would, and a smaller one when asked to minimize.
CRASH = """
for argument in "$@"; do
    case "$argument" in
        -artifact_prefix=*) printf 'long input' > "${argument#*=}crash-1" ;;
        -exact_artifact_path=*) printf 'in' > "${argument#*=}" ;;
    esac
done
echo "PROPERTY: broken"
exit 77
"""


class RunFuzzers(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.build = pathlib.Path(folder.name) / "build"
        self.output = pathlib.Path(folder.name) / "output"
        self.build.mkdir()

    def target(self, name: str, body: str) -> None:
        path = self.build / f"volengine_fuzz_{name}"
        path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    def run_script(self, seconds: str = "1") -> subprocess.CompletedProcess[str]:
        command = ["bash", str(ROOT / "scripts/run_fuzzers.sh"), str(self.build), str(self.output), seconds]
        return subprocess.run(command, capture_output=True, text=True, check=False)

    def test_clean_targets_pass(self) -> None:
        self.target("flat", CLEAN)
        self.target("maps", CLEAN)
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("flat: Done 5 runs", result.stdout)
        self.assertIn("maps: Done 5 runs", result.stdout)

    def test_a_crash_fails_and_keeps_the_minimized_input(self) -> None:
        self.target("flat", CRASH)
        self.target("maps", CLEAN)
        result = self.run_script()
        self.assertEqual(result.returncode, 1)
        self.assertIn("PROPERTY: broken", result.stdout)
        self.assertIn("maps: Done 5 runs", result.stdout)
        self.assertEqual((self.output / "flat-crash-1").read_text(encoding="utf-8"), "long input")
        self.assertEqual((self.output / "flat-crash-1.min").read_text(encoding="utf-8"), "in")

    def test_a_target_that_ran_nothing_fails(self) -> None:
        self.target("flat", "exit 0")
        self.assertEqual(self.run_script().returncode, 1)

    def test_usage_errors(self) -> None:
        self.assertEqual(self.run_script().returncode, 2)
        self.target("flat", CLEAN)
        self.assertEqual(self.run_script("soon").returncode, 2)


if __name__ == "__main__":
    unittest.main()
