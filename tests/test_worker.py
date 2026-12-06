import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from common import complete, database, local, write_json  # noqa: E402
import main  # noqa: E402


class FlakyGpu:
    """Fails the first call like a crashed CUDA worker, then works."""

    def __init__(self, failures):
        self.failures = failures
        self.calls = 0
        self.closed = 0

    def call(self, stage, jobfile):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise RuntimeError("GPU worker exited with code 3221225477")
        job = main.read_json(jobfile)
        write_json(job[stage], {"stage": stage})
        return {"infer": 1.0}

    def close(self, kill=False):
        self.closed += 1


class WorkerRetryTests(unittest.TestCase):
    def run_chunk(self, gpu):
        with tempfile.TemporaryDirectory(dir=local("temp")) as d:
            rel = str(Path(d).relative_to(Path.cwd())).replace("\\", "/")
            job = {"file_id": "audio-0001", "index": 0, "span": [0, 900, 0, 912], "device": "cuda"}
            for s in ("diar", "asr", "embedding", "cue"):
                job[s] = f"{rel}/{s}.json"
            jobfile = Path(d) / "job.json"
            write_json(jobfile, job)
            chunk = Path(d) / "chunk"
            chunk.mkdir()
            db = database(f"{rel}/state.sqlite")
            try:
                main.process(db, gpu, (job, chunk, jobfile, 0.1), False, {})
                return [complete(db, job[s]) for s in ("diar", "asr", "embedding")]
            finally:
                db.close()

    def test_crash_is_retried_once(self):
        gpu = FlakyGpu(failures=1)
        self.assertEqual(self.run_chunk(gpu), [True, True, True])
        self.assertEqual(gpu.closed, 1)

    def test_repeated_crash_fails(self):
        with self.assertRaises(RuntimeError):
            self.run_chunk(FlakyGpu(failures=2))


class ClipCandidateTests(unittest.TestCase):
    def test_long_turn_is_cut_into_clips(self):
        from inference import clip_candidates

        self.assertEqual(clip_candidates([(0, 20)]), [((0, 8),), ((8, 16),), ((16, 20),)])

    def test_short_turns_are_joined(self):
        from inference import clip_candidates

        self.assertEqual(clip_candidates([(0, 1), (2, 3), (4, 5.5), (6, 6.5)]), [((0, 1), (2, 3), (4, 5.5))])


if __name__ == "__main__":
    unittest.main()
