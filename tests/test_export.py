"""Exercise pass two from durable raw files, through incremental speaker banks."""

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path.cwd() / "src"))
from common import database, local, read_json, write_json
from export import join_chunk, render


class ExportTests(unittest.TestCase):
    def test_boundary(self):
        left = [
            dict(
                start=898,
                end=901,
                text="Let's go!",
                speaker_id="speaker-0001",
            )
        ]
        right = [
            dict(
                start=898.1,
                end=901.1,
                text="Let's go!",
                speaker_id="speaker-0001",
            )
        ]
        join_chunk(left, right, 900)
        self.assertEqual(len(left), 1)
        self.assertEqual(left[0]["end"], 901)

    def test_bank_and_incremental_export(self):
        with tempfile.TemporaryDirectory(dir=local("temp")) as d:
            base = str(Path(d).relative_to(local("."))) + "/"
            label_dir = Path(d) / "labels"
            label_dir.mkdir()
            (label_dir / "yamnet_label_list.txt").write_text(
                "\n".join(f"class-{i}" for i in range(521))
            )
            test_local = lambda p: label_dir if p == "models/yamnet" else local(p)
            with patch("export.local", side_effect=test_local):
                self.check_exports(d, base)

    def check_exports(self, d, base):
        files = {}
        db = database(Path(d) / "test.db")
        cfg = dict(
            match_threshold=0.8,
            review_threshold=0.6,
            match_margin=0.05,
            cue_threshold=0.4,
            bank_size=12,
        )
        vector = np.eye(192)[0].tolist()
        try:
            for number in (1, 2):
                fid = f"audio-{number:04d}"
                prefix = base + fid
                j = dict(
                    file_id=fid,
                    index=0,
                    span=(0, 8, 0, 8),
                    source=f"input_audio/{number}.wav",
                    embedding=prefix + ".zip",
                    asr=prefix + ".asr",
                    diar=prefix + ".diar",
                    cue=prefix + ".npz",
                )
                files[fid] = [j]
                write_json(
                    j["diar"], {"turns": [[0, 8, "A"]], "exclusive": [[0, 8, "A"]]}
                )
                write_json(
                    j["asr"], [{"start": 1, "end": 4, "text": "Hello", "pieces": [],
                                "words": [[1.0004, 1.8, "Hello", 0.95]]}]
                )
                scores = np.zeros((8, 521), dtype="float32")
                scores[:, 1] = 0.9
                np.savez(local(j["cue"]), width=15600, scores=scores)
                with zipfile.ZipFile(local(j["embedding"]), "w") as z:
                    clips = []
                    for k in (0, 1):
                        member = f"sample_{k}.wav"
                        z.writestr(member, b"fixture")
                        clips.append(
                            dict(start=k * 4, end=(k + 1) * 4, v=vector, member=member)
                        )
                    z.writestr("embeddings.json", json.dumps({"A": clips}))
                render(db, files, cfg, base)
                out = read_json(base + f"outputs/combined/{fid}.json")
                self.assertEqual(out["dialogue"][0]["speaker_id"], "speaker-0001")
                self.assertEqual(out["dialogue"][0]["words"],
                                 [{"start": 1.0, "end": 1.8, "word": "Hello", "probability": 0.95}])
                self.assertEqual(len(out["audio_cues"]), 1)
                names = base + "mappings/speaker_names.json"
                if number == 1:
                    write_json(names, {"speaker-0001": "Test Voice"})
                else:
                    self.assertEqual(read_json(names), {"speaker-0001": "Test Voice"})
                    meta = read_json(base + "speaker_bank/speaker-0001/metadata.json")
                    self.assertEqual(meta["speaking_seconds"], 16)
                    self.assertEqual(len(meta["samples"]), 4)
                    transcript = local(base + "outputs/combined/audio-0001.json")
                    written = transcript.stat().st_mtime_ns
                    render(db, files, cfg, base, preview_only=True)
                    groups = read_json(base + "outputs/match_preview.json")["groups"]
                    self.assertEqual(groups[0]["current_ids"], ["speaker-0001"])
                    self.assertEqual(transcript.stat().st_mtime_ns, written)
        finally:
            db.close()
