"""Global speaker matching on synthetic voices with known ground truth."""

import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "src"))
from common import database, local
from identity import match

CFG = dict(match_threshold=0.7, review_threshold=0.55, match_margin=0.05, weak_match_bonus=0.05, min_clips=2)


def voice(rng):
    v = rng.normal(size=192)
    return v / np.linalg.norm(v)


def clips(rng, base, count, noise=0.07):
    out = []
    for _ in range(count):
        v = base + rng.normal(scale=noise, size=192)
        out.append({"v": (v / np.linalg.norm(v)).astype("float32")})
    return out


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=local("temp"))
        self.db = database(Path(self.tmp.name) / "db")

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def corpus(self, rng, voices, files=6, chunks=5):
        nodes, truth = {}, {}
        for f in range(files):
            for c in range(chunks):
                for n, base in enumerate(voices):
                    if (f + c + n) % 3 == 2 and n:  # minor voices appear only in some chunks
                        continue
                    key = f"audio-{f + 1:04d}/{c}/SPEAKER_{n:02d}"
                    nodes[key] = {"clips": clips(rng, base, 6), "seconds": 30}
                    truth[key] = n
        return nodes, truth

    def test_recurring_voice_gets_one_id_across_files(self):
        rng = np.random.default_rng(1)
        voices = [voice(rng) for _ in range(5)]
        nodes, truth = self.corpus(rng, voices)
        mapping, _ = match(self.db, nodes, CFG)
        for n in range(5):
            ids = {mapping[k] for k, t in truth.items() if t == n}
            self.assertEqual(len(ids), 1, f"voice {n} split into {ids}")
        self.assertEqual(len(set(mapping.values())), 5)

    def test_same_chunk_speakers_never_share_an_id(self):
        rng = np.random.default_rng(2)
        base = voice(rng)
        nodes = {
            "audio-0001/0/A": {"clips": clips(rng, base, 4)},
            "audio-0001/0/B": {"clips": clips(rng, base, 4)},
            "audio-0002/0/C": {"clips": clips(rng, base, 4)},
        }
        mapping, report = match(self.db, nodes, CFG)
        self.assertNotEqual(mapping["audio-0001/0/A"], mapping["audio-0001/0/B"])
        self.assertIn(mapping["audio-0002/0/C"], {mapping["audio-0001/0/A"], mapping["audio-0001/0/B"]})
        # C is equally close to both, so it is flagged for review, and A/B are duplicate candidates.
        self.assertIn("audio-0002/0/C", {u["observation"] for u in report["uncertain"]})
        self.assertTrue(report["duplicates"])

    def test_dissimilar_voices_stay_apart(self):
        rng = np.random.default_rng(3)
        nodes = {f"audio-{i:04d}/0/A": {"clips": clips(rng, voice(rng), 4)} for i in range(1, 30)}
        mapping, _ = match(self.db, nodes, CFG)
        self.assertEqual(len(set(mapping.values())), 29)

    def test_no_evidence_means_no_id(self):
        rng = np.random.default_rng(4)
        mapping, _ = match(self.db, {"audio-0001/0/A": {"clips": []}, "audio-0001/0/B": {"clips": clips(rng, voice(rng), 3)}}, CFG)
        self.assertIsNone(mapping["audio-0001/0/A"])
        self.assertEqual(mapping["audio-0001/0/B"], 1)

    def test_weak_observation_needs_clear_match(self):
        rng = np.random.default_rng(5)
        a, b = voice(rng), voice(rng)
        nodes = {
            "audio-0001/0/A": {"clips": clips(rng, a, 4)},
            "audio-0002/0/A": {"clips": clips(rng, a, 4)},
            "audio-0003/0/A": {"clips": clips(rng, a, 1, noise=0.02)},
            "audio-0004/0/A": {"clips": clips(rng, (a + b) / np.linalg.norm(a + b), 1)},
        }
        mapping, _ = match(self.db, nodes, CFG)
        self.assertEqual(mapping["audio-0003/0/A"], mapping["audio-0001/0/A"])
        self.assertNotEqual(mapping["audio-0004/0/A"], mapping["audio-0001/0/A"])

    def test_finalized_ids_survive_threshold_changes_and_new_files(self):
        from export import finalize

        rng = np.random.default_rng(6)
        voices = [voice(rng) for _ in range(3)]
        nodes, truth = self.corpus(rng, voices, files=3, chunks=3)
        first, _ = match(self.db, nodes, CFG)
        again, _ = match(self.db, nodes, CFG)
        self.assertEqual(first, again)  # provisional IDs are stable between exports
        finalize(self.db)
        strict, _ = match(self.db, nodes, dict(CFG, match_threshold=0.999, review_threshold=0.9))
        self.assertEqual(strict, first)
        # A new file with a known voice joins it; a new voice gets a never-used number.
        nodes["audio-0009/0/X"] = {"clips": clips(rng, voices[0], 5)}
        nodes["audio-0009/0/Y"] = {"clips": clips(rng, voice(rng), 5)}
        later, _ = match(self.db, nodes, CFG)
        self.assertEqual({k: later[k] for k in first}, first)
        self.assertEqual(later["audio-0009/0/X"], first["audio-0001/0/SPEAKER_00"])
        self.assertGreater(later["audio-0009/0/Y"], max(first.values()))

    def test_finalized_clusters_are_not_merged_automatically(self):
        from export import finalize

        rng = np.random.default_rng(7)
        base = voice(rng)
        nodes = {"audio-0001/0/A": {"clips": clips(rng, base, 4)}}
        match(self.db, nodes, dict(CFG, match_threshold=0.99))
        finalize(self.db)
        nodes["audio-0002/0/A"] = {"clips": clips(rng, base, 4)}
        nodes["audio-0003/0/A"] = {"clips": clips(rng, base, 4)}
        match(self.db, nodes, dict(CFG, match_threshold=0.999))  # stays separate
        finalize(self.db)
        mapping, report = match(self.db, nodes, CFG)
        self.assertEqual(len(set(mapping.values())), 3)
        self.assertEqual(len(report["duplicates"]), 3)


if __name__ == "__main__":
    unittest.main()
