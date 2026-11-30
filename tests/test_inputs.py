"""Source selection: folders, single listed files, and the project boundary."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from common import local
from main import check_input, inputs


class InputTests(unittest.TestCase):
    def test_listed_files_and_folders(self):
        with tempfile.TemporaryDirectory(dir=local(".")) as d:
            rel = Path(d).relative_to(local("."))
            (Path(d) / "a.wav").write_bytes(b"x")
            (Path(d) / "b.opus").write_bytes(b"x")
            (Path(d) / "notes.txt").write_text("x")
            cfg = {"input_dirs": [str(rel)], "input_files": [], "audio_extensions": [".wav", ".opus"]}
            self.assertEqual([p.name for p in inputs(cfg)], ["a.wav", "b.opus"])
            cfg = {"input_dirs": [], "input_files": [f"{rel}/b.opus"], "audio_extensions": [".wav", ".opus"]}
            self.assertEqual([p.name for p in inputs(cfg)], ["b.opus"])

    def test_rejected_inputs(self):
        cfg = {"audio_extensions": [".wav"]}
        for bad in (str(Path.cwd().parent / "x.wav"), "../x.wav", "outputs/x.wav", "config.yaml", "missing.wav"):
            with self.assertRaises(ValueError, msg=bad):
                check_input(bad, cfg)

    def test_empty_is_allowed_only_when_not_required(self):
        cfg = {"input_dirs": [], "input_files": []}
        self.assertEqual(inputs(cfg, required=False), [])
        with self.assertRaises(RuntimeError):
            inputs(cfg)


if __name__ == "__main__":
    unittest.main()
