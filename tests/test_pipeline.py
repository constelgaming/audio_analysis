import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from common import atomic, commit_stage, complete, database, local, spans
from inference import clean_intervals
from labels import resolve


class WorkspaceTests(unittest.TestCase):
    def test_escape(self):
        for value in (
            "../outside",
            "a/../../outside",
            "x:stream",
            str(Path.cwd().parent / "outside"),
        ):
            with self.assertRaises(ValueError):
                local(value)

    def test_link(self):
        with tempfile.TemporaryDirectory(dir=local("temp")) as d:
            folder = Path(d) / "folder"
            folder.mkdir()
            link = Path(d) / "link"
            if os.name == "nt":
                import _winapi

                _winapi.CreateJunction(str(folder), str(link))
            else:
                link.symlink_to(folder, target_is_directory=True)
            with self.assertRaises(ValueError):
                local(link / "test")
            link.rmdir() if os.name == "nt" else link.unlink()

    def test_resume(self):
        with tempfile.TemporaryDirectory(dir=local("temp")) as d:
            db = database(Path(d) / "db")
            path = Path(d) / "stage"
            try:
                with self.assertRaises(RuntimeError):
                    with atomic(path) as tmp:
                        tmp.write_bytes(b"partial")
                        raise RuntimeError
                self.assertFalse(complete(db, path))
                with atomic(path) as tmp:
                    tmp.write_bytes(b"complete")
                self.assertFalse(complete(db, path))
                commit_stage(db, path)
                self.assertTrue(complete(db, path))
                path.write_bytes(b"changed")
                self.assertFalse(complete(db, path))
                dependent = Path(d) / "embedding"
                dependent.write_bytes(b"old embedding")
                commit_stage(db, dependent)
                commit_stage(db, path, [dependent])
                self.assertFalse(complete(db, dependent))
            finally:
                db.close()

    def test_same_size_change_detected(self):
        """The per-process hash cache must still notice a finished artifact changing on disk."""
        with tempfile.TemporaryDirectory(dir=local("temp")) as d:
            db = database(Path(d) / "db")
            path = Path(d) / "stage"
            try:
                path.write_bytes(b"aaaa")
                commit_stage(db, path)
                self.assertTrue(complete(db, path))
                path.write_bytes(b"bbbb")  # in place, same size
                os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10_000))
                self.assertFalse(complete(db, path))
                path.write_bytes(b"aaaa")
                commit_stage(db, path)
                with atomic(path) as tmp:  # replaced, same size
                    tmp.write_bytes(b"cccc")
                self.assertFalse(complete(db, path))
            finally:
                db.close()

    def test_spans(self):
        self.assertEqual(
            list(spans(902, 15, 12)), [(0, 900, 0, 902), (900, 902, 888, 902)]
        )
        self.assertEqual(
            clean_intervals([(0, 10, "A"), (4, 6, "B")], 2, 9), {"A": [[2, 4], [6, 9]]}
        )

    def test_alias(self):
        self.assertEqual(
            resolve(
                "speaker-0003",
                {"speaker-0003": "speaker-0002", "speaker-0002": "speaker-0001"},
            ),
            "speaker-0001",
        )
        with self.assertRaises(ValueError):
            resolve("speaker-0001", {"speaker-0001": "speaker-0001"})


class InferenceDataTests(unittest.TestCase):
    def test_oom_retry(self):
        from unittest.mock import Mock, patch
        from inference import retry

        attempts = []

        def run(size):
            attempts.append(size)
            if size > 1:
                raise RuntimeError("CUDA out of memory")
            return "complete"

        with patch.dict(sys.modules, {"torch": Mock()}):
            self.assertEqual(retry(4, run), "complete")
        self.assertEqual(attempts, [4, 2, 1])

    def test_alignment(self):
        from export import align

        lines = [
            dict(start=10, end=18, text="one two", pieces=[[10, 13, "one"], [13, 18, "two"]]),
            dict(start=20, end=26, text="crosses seam", pieces=[]),
        ]
        turns = [(10, 13, "A"), (13, 18, "B"), (20, 26, "A")]
        rows = align(lines, turns, 900, 1800, 888)
        # "one" (midpoint 899.5) belongs to the previous chunk; timestamps are not clipped.
        self.assertEqual(
            rows,
            [
                {"start": 901, "end": 906, "speaker": "B", "text": "two", "words": []},
                {"start": 908, "end": 914, "speaker": "A", "text": "crosses seam", "words": []},
            ],
        )

    def test_word_timestamps(self):
        from export import align

        lines = [
            # whole line with its own words
            dict(start=20, end=23, text="hello there", pieces=[],
                 words=[[20, 21, "hello", 0.9], [21.5, 23, "there", 0.8]]),
            # split line: each piece keeps only its own words
            dict(start=30, end=36, text="yes no", pieces=[[30, 33, "yes", [[30.5, 31, "yes", 0.7]]],
                                                        [33, 36, "no", [[34, 34.4, "no", 0.6]]]]),
        ]
        rows = align(lines, [(20, 33, "A"), (33, 36, "B")], 900, 1800, 888)
        self.assertEqual(rows[0]["words"], [
            {"start": 908, "end": 909, "word": "hello", "probability": 0.9},
            {"start": 909.5, "end": 911, "word": "there", "probability": 0.8},
        ])
        self.assertEqual([r["speaker"] for r in rows[1:]], ["A", "B"])
        self.assertEqual(rows[1]["words"], [{"start": 918.5, "end": 919, "word": "yes", "probability": 0.7}])
        self.assertEqual(rows[2]["words"], [{"start": 922, "end": 922.4, "word": "no", "probability": 0.6}])

    def test_hallucination_filter(self):
        from export import align

        lines = [dict(start=0, end=2, text="Thank you.", pieces=[], no_speech_prob=0.9, avg_logprob=-1.5)]
        self.assertEqual(align(lines, [(0, 2, "A")], 0, 900, 0), [])

    def test_events(self):
        import numpy as np

        from export import cue_frames

        with tempfile.TemporaryDirectory(dir=local("temp")) as d:
            path = Path(d) / "frames.npz"
            np.savez(path, scores=[[0.8, 0], [0.7, 0.9], [0, 0.75]], width=15600)
            cues = cue_frames(
                [dict(span=[5, 7, 5, 7], cue=path)], ["Music", "Speech"], 0.5
            )
            self.assertEqual([c["event"] for c in cues], ["Music", "Speech"])
            self.assertAlmostEqual(cues[0]["end"], 6.455)
            self.assertAlmostEqual(cues[1]["score"], 0.9)
