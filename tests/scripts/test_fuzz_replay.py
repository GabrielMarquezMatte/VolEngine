"""tests/fuzz/replay.cpp: runs every input of a folder, names the one that fails, and refuses to run on nothing."""

import os
import pathlib
import subprocess
import tempfile
import unittest

REPLAY = pathlib.Path(__file__).parents[1] / "fuzz" / "replay.cpp"

# Stands in for a fuzz target: aborts on an input that starts with X.
TARGET = """
#include <cstddef>
#include <cstdint>
#include <cstdlib>
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size)
{
    if (size > 0 && data[0] == 'X')
    {
        std::abort();
    }
    return 0;
}
"""


class FuzzReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.build.cleanup)
        folder = pathlib.Path(cls.build.name)
        source = folder / "target.cpp"
        source.write_text(TARGET, encoding="utf-8")
        cls.binary = folder / "replay"
        compiler = os.environ.get("CXX", "c++")
        subprocess.run([compiler, "-std=c++20", str(REPLAY), str(source), "-o", str(cls.binary)], check=True)

    def replay(self, inputs: dict[str, bytes]) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as folder:
            for name, content in inputs.items():
                (pathlib.Path(folder) / name).write_bytes(content)
            return subprocess.run([str(self.binary), folder], capture_output=True, text=True, check=False)

    def test_replays_every_file(self) -> None:
        result = self.replay({"a": b"", "b": b"\r\n", "c": b"\x00"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("replayed 3 inputs", result.stdout)

    def test_failing_input_is_named(self) -> None:
        result = self.replay({"good": b"a", "guilty": b"X"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("guilty", result.stderr.splitlines()[-1])

    def test_empty_folder_fails(self) -> None:
        self.assertEqual(self.replay({}).returncode, 2)

    def test_missing_folder_fails(self) -> None:
        result = subprocess.run([str(self.binary), "no-such-folder"], capture_output=True, check=False)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
