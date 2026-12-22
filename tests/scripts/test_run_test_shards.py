"""scripts/run_test_shards.sh: green only when every shard passed and at least one test ran."""

import os
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).parents[2] / "scripts" / "run_test_shards.sh"


def run(body: str, shards: int = 2) -> subprocess.CompletedProcess[str]:
    """The script over a stand-in test binary with this shell body."""
    with tempfile.TemporaryDirectory() as folder:
        binary = pathlib.Path(folder) / "tests"
        binary.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        os.chmod(binary, 0o755)
        command = ["bash", str(SCRIPT), str(binary), str(shards)]
        return subprocess.run(command, capture_output=True, text=True, check=False)


class RunTestShards(unittest.TestCase):
    def test_passes_when_every_shard_passes(self) -> None:
        result = run('echo "[  PASSED  ] 3 tests."')
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_a_shard_may_be_empty(self) -> None:
        result = run('echo "[  PASSED  ] $GTEST_SHARD_INDEX tests."')
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_a_failing_shard_fails_and_shows_its_log(self) -> None:
        result = run('[ "$GTEST_SHARD_INDEX" = 1 ] && { echo boom; exit 66; }; echo "[  PASSED  ] 3 tests."')
        self.assertEqual(result.returncode, 1)
        self.assertIn("boom", result.stdout)

    def test_no_test_at_all_fails(self) -> None:
        self.assertEqual(run('echo "[  PASSED  ] 0 tests."').returncode, 1)

    def test_a_shard_that_stops_before_its_summary_fails(self) -> None:
        result = run('[ "$GTEST_SHARD_INDEX" = 1 ] && { echo stopped; exit 0; }; echo "[  PASSED  ] 3 tests."')
        self.assertEqual(result.returncode, 1)
        self.assertIn("stopped", result.stdout)

    def test_a_missing_binary_is_a_usage_error(self) -> None:
        result = subprocess.run(["bash", str(SCRIPT), "no-such-binary", "2"], capture_output=True, check=False)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
