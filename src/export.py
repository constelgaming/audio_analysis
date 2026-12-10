"""Pass two and rendering. Uses only stored model outputs, so it can be repeated freely."""

import hashlib
import json
import re
import sqlite3
import tempfile
import zipfile
from collections import defaultdict, deque
from contextlib import closing
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from common import atomic, database, local, read_json, write_changed, write_json
from identity import match, unit

ID_PATTERN = re.compile(r"speaker-(\d{4,})")


def name(number):
    return f"speaker-{number:04d}"


def keep_line(item, cfg):
    """Whisper's own hallucination heuristics, applied at export time (tunable)."""
    nsp = item.get("no_speech_prob")
    logp = item.get("avg_logprob")
    ratio = item.get("compression_ratio")
    if ratio is not None and ratio > cfg.get("asr_max_compression", 2.4):
        return False
    if nsp is not None and logp is not None:
        if nsp > cfg.get("asr_no_speech", 0.6) and logp < cfg.get("asr_min_logprob", -1.0):
            return False
    return True


def best_turn(a, b, turns):
    overlap, speaker = max(
        ((min(b, y) - max(a, x), s) for x, y, s in turns), default=(0, None)
    )
    return speaker if overlap > 0 else None


def align(lines, turns, left, right, offset, cfg=None):
    """Chunk-local lines -> source-clock rows owned by this chunk's core (midpoint rule).

    Timestamps are never clipped: a line that crosses the seam keeps its true extent.
    """
    cfg = cfg or {}
    result = []
    for item in lines:
        if not keep_line(item, cfg):
            continue
        # A piece is [start, end, text, words]; transcripts made before word timing have no words.
        pieces = item.get("pieces") or [[item["start"], item["end"], item["text"], item.get("words", [])]]
        for a, b, text, *rest in pieces:
            if not text.strip():
                continue
            start, end = a + offset, b + offset
            if not left <= (start + end) / 2 < right:
                continue
            words = [
                {"start": x + offset, "end": y + offset, "word": w, "probability": p}
                for x, y, w, p in (rest[0] if rest else [])
            ]
            result.append(
                {"start": start, "end": end, "speaker": best_turn(a, b, turns), "text": text.strip(), "words": words}
            )
    return result


def similar(a, b):
    return SequenceMatcher(None, a.lower().split(), b.lower().split()).ratio()


def join_chunk(previous, current, seam, window=30.0):
    """Append rows of the next chunk, dropping seam duplicates seen by both chunks."""
    tail = [p for p in previous if p["end"] > seam - window]
    for row in current:
        if row["start"] < seam + window:
            duplicate = False
            for p in tail:
                inter = min(p["end"], row["end"]) - max(p["start"], row["start"])
                shorter = max(1e-6, min(p["end"] - p["start"], row["end"] - row["start"]))
                if inter / shorter >= 0.5 and similar(p["text"], row["text"]) >= 0.5:
                    duplicate = True
                    break
            if duplicate:
                continue
        previous.append(row)


def cue_frames(jobs, labels, threshold, gap=0.0):
    """Threshold YAMNet frames, merge consecutive detections of the same class.

    Different classes are independent, so overlapping events are preserved.
    """
    open_spans = {}
    done = []
    for job in jobs:
        left, right, offset, _ = job["span"]
        with np.load(local(job["cue"]), allow_pickle=False) as data:
            scores = data["scores"]
            width = int(data["width"]) / 16000
        for i, row in enumerate(scores):
            a = offset + i * 0.48
            b = min(a + width, right)
            if b <= left or a >= right:
                continue
            a = max(a, left)
            for j in np.flatnonzero(row >= threshold).tolist():
                score = float(row[j])
                span = open_spans.get(j)
                if span and a <= span["end"] + gap + 1e-6:
                    span["end"] = max(span["end"], b)
                    span["score"] = max(span["score"], score)
                else:
                    if span:
                        done.append(span)
                    open_spans[j] = {"start": a, "end": b, "event": labels[j], "score": score}
    done.extend(open_spans.values())
    for d in done:
        d["start"], d["end"], d["score"] = round(d["start"], 3), round(d["end"], 3), round(d["score"], 4)
    return sorted(done, key=lambda v: (v["start"], v["event"]))


def diversified(clips, limit):
    """Round-robin across source files; contiguous, clean, long clips first."""
    groups = defaultdict(list)
    for clip in sorted(
        clips,
        key=lambda x: (
            bool(x.get("concatenated")),
            -x.get("quality", 0),
            -(x["end"] - x["start"]),
            x["start"],
        ),
    ):
        groups[clip["file_id"]].append(clip)
    queues = deque(deque(v) for v in sorted(groups.values(), key=lambda g: -len(g)))
    chosen = []
    while queues and len(chosen) < limit:
        queue = queues.popleft()
        chosen.append(queue.popleft())
        if queue:
            queues.append(queue)
    return chosen


def save_array(path, array):
    with atomic(path) as tmp, tmp.open("wb") as f:
        np.save(f, array, allow_pickle=False)


def collect_nodes(files):
    nodes = {}
    for jobs in files.values():
        for job in jobs:
            left, right, off, _ = job["span"]
            with zipfile.ZipFile(local(job["embedding"])) as archive:
                clips = json.loads(archive.read("embeddings.json"))
            for excerpts in clips.values():
                for excerpt in excerpts:
                    excerpt["v"] = np.asarray(excerpt["v"], dtype="float32")
            for a, b, s in read_json(job["diar"])["turns"]:
                seconds = max(0, min(right, b + off) - max(left, a + off))
                if not seconds:
                    continue
                k = f"{job['file_id']}/{job['index']}/{s}"
                if k not in nodes:
                    nodes[k] = {
                        "seconds": 0,
                        "file_id": job["file_id"],
                        "clips": [
                            dict(c, file_id=job["file_id"], source=job["source"], archive=job["embedding"])
                            for c in clips.get(s, [])
                        ],
                    }
                nodes[k]["seconds"] += seconds
    return nodes


def mapping_ids(path):
    if not local(path).exists():
        return {}
    return read_json(path)


def autofinalize(db, base):
    """IDs the user has named or aliased must never move again."""
    names = mapping_ids(base + "mappings/speaker_names.json")
    aliases = mapping_ids(base + "mappings/speaker_aliases.json")
    ids = {k for k, v in names.items() if v} | set(aliases) | {v for v in aliases.values() if v}
    numbers = [int(m.group(1)) for i in ids if (m := ID_PATTERN.fullmatch(str(i)))]
    with db:
        db.executemany("UPDATE assignment SET final=1 WHERE speaker=?", [(n,) for n in numbers])


def finalize(db):
    with db:
        db.execute("UPDATE assignment SET final=1")
    return db.execute("SELECT count(DISTINCT speaker) FROM assignment").fetchone()[0]


def preview(db, nodes, cfg, base):
    current = dict(db.execute("SELECT node,speaker FROM assignment"))
    with tempfile.TemporaryDirectory(dir=local("temp")) as tmp:
        trial_path = Path(tmp) / "preview.db"
        with closing(sqlite3.connect(trial_path)) as trial:
            db.backup(trial)
        with closing(database(trial_path)) as trial:
            proposed, report = match(trial, nodes, cfg)
    groups = defaultdict(list)
    for k, sid in proposed.items():
        groups[sid].append(k)
    write_json(
        base + "outputs/match_preview.json",
        {
            "thresholds": {k: cfg[k] for k in ("match_threshold", "review_threshold", "match_margin")},
            "speaker_count": len([g for g in groups if g is not None]),
            "unassigned_observations": len(groups.get(None, [])),
            "groups": [
                {
                    "proposed_id": name(sid),
                    "observations": sorted(rows),
                    "current_ids": sorted({name(current[k]) for k in rows if k in current}),
                }
                for sid, rows in sorted(groups.items(), key=lambda g: -len(g[1]))
                if sid is not None
            ],
            "potential_duplicates": len(report["duplicates"]),
            "uncertain_observations": len(report["uncertain"]),
        },
    )


def write_samples(folder, clips):
    """Write each clip as sample_NNN.wav (rewritten only when its content changed); drop stale samples."""
    refs = []
    for i, c in enumerate(clips):
        path = f"{folder}/sample_{i + 1:03d}.wav"
        with zipfile.ZipFile(local(c["archive"])) as archive:
            content = archive.read(c["member"])
        sha = hashlib.sha256(content).hexdigest()
        target = local(path)
        if not target.exists() or target.stat().st_size != len(content) or target.read_bytes() != content:
            with atomic(path) as tmp:
                tmp.write_bytes(content)
        refs.append(
            {
                "file": f"sample_{i + 1:03d}.wav",
                "file_id": c["file_id"],
                "source": c["source"],
                "start": round(c["start"], 3),
                "end": round(c["end"], 3),
                "quality": round(c.get("quality", 0.0), 4),
                "concatenated": bool(c.get("concatenated")),
                "sha256": sha,
            }
        )
    for stale in local(folder).glob("sample_*.wav"):
        if stale.name not in {r["file"] for r in refs}:
            local(stale).unlink()
    return refs


def prune_banks(base, banks):
    """Remove bank folders of provisional IDs that no longer have observations."""
    root = local(base + "speaker_bank")
    if root.is_dir():
        live = {name(s) for s in banks}
        for folder in root.iterdir():
            if ID_PATTERN.fullmatch(folder.name) and folder.name not in live:
                for f in folder.iterdir():
                    if f.name.endswith((".wav", ".npy", ".json")):
                        local(f).unlink()
                folder.rmdir()


def render_bank(db, nodes, mapping, report, cfg, base):
    banks = defaultdict(list)
    for k, sid in mapping.items():
        if sid is not None and k in nodes:
            banks[sid].append(k)
    final_ids = {r[0] for r in db.execute("SELECT DISTINCT speaker FROM assignment WHERE final=1")}
    uncertain = defaultdict(list)
    for u in report["uncertain"]:
        uncertain[u["speaker_id"]].append(u)
    stats = []
    for sid, keys in sorted(banks.items()):
        label = name(sid)
        folder = base + "speaker_bank/" + label
        all_clips = [c for k in keys for c in nodes[k]["clips"]]
        clips = diversified(all_clips, cfg["bank_size"])
        refs = write_samples(folder, clips)
        save_array(folder + "/embeddings.npy", np.array([c["v"] for c in clips], dtype=np.float32).reshape(-1, 192))
        save_array(
            folder + "/centroid.npy",
            unit(np.mean([c["v"] for c in all_clips], axis=0)) if all_clips else np.empty(0, dtype=np.float32),
        )
        seconds = sum(nodes[k]["seconds"] for k in keys)
        per_file = defaultdict(float)
        for k in keys:
            per_file[nodes[k]["file_id"]] += nodes[k]["seconds"]
        stats.append((sid, seconds, len(refs)))
        write_changed(
            folder + "/metadata.json",
            {
                "speaker_id": label,
                "finalized": sid in final_ids,
                "speaking_seconds": round(seconds, 2),
                "observations": len(keys),
                "embedding_count": len(all_clips),
                "seconds_by_file": {f: round(s, 2) for f, s in sorted(per_file.items())},
                "samples": refs,
                "limited_evidence": len(refs) < 10,
                "potential_duplicates": {
                    name(o): s for o, s in sorted(report["duplicates"].get(sid, {}).items(), key=lambda x: -x[1])
                },
                "uncertain_observations": uncertain.get(sid, []),
            },
        )
    prune_banks(base, banks)
    with db:
        db.execute("DELETE FROM speaker_stats")
        db.executemany("INSERT INTO speaker_stats VALUES(?,?,?)", stats)
        db.execute("DELETE FROM candidate_pairs")
        db.executemany(
            "INSERT INTO candidate_pairs VALUES(?,?,?)",
            ((a, b, s) for a, others in report["duplicates"].items() for b, s in others.items() if a < b),
        )
    return banks


def render(db, files, cfg, base="", preview_only=False, progress=None):
    step = progress or (lambda *a, **k: None)
    step("collect", "running")
    nodes = collect_nodes(files)
    step("collect", "done", f"{len(nodes)} local speakers")
    if preview_only:
        step("match", "running")
        preview(db, nodes, cfg, base)
        step("match", "done", "preview written to outputs/match_preview.json")
        return
    step("match", "running")
    autofinalize(db, base)
    mapping, report = match(db, nodes, cfg)
    ids = {v for v in mapping.values() if v is not None}
    step("match", "done", f"{len(ids)} global speakers, {len(report['uncertain'])} uncertain")
    step("bank", "running")
    banks = render_bank(db, nodes, mapping, report, cfg, base)
    step("bank", "done", f"{len(banks)} speaker folders")
    step("labels", "running")

    names_path = base + "mappings/speaker_names.json"
    aliases_path = base + "mappings/speaker_aliases.json"
    if not local(aliases_path).exists():
        write_json(aliases_path, {})
    names = mapping_ids(names_path)
    for sid in sorted(banks):
        names.setdefault(name(sid), None)
    write_changed(names_path, names)
    step("labels", "done", "speaker_names.json updated (existing names kept)")
    step("review", "running")

    write_changed(
        base + "outputs/review/speaker_review.json",
        {
            "thresholds": {k: cfg[k] for k in ("match_threshold", "review_threshold", "match_margin")},
            "speaker_count": len(banks),
            "potential_duplicates": sorted(
                (
                    {"a": name(a), "b": name(b), "similarity": s}
                    for a, others in report["duplicates"].items()
                    for b, s in others.items()
                    if a < b
                ),
                key=lambda d: -d["similarity"],
            ),
            "uncertain_observations": [
                dict(u, speaker_id=name(u["speaker_id"]), **({"closest_other": name(u["closest_other"])} if "closest_other" in u else {}))
                for u in report["uncertain"]
            ],
            "limited_evidence_speakers": [name(s) for s in sorted(banks) if sum(len(nodes[k]["clips"]) for k in banks[s]) < 10],
            "observations_without_embedding": sorted(k for k, v in mapping.items() if v is None),
        },
    )

    step("review", "done", f"{len(report['duplicates'])} speakers with possible duplicates")
    step("export", "running", f"0/{len(files)} files")
    label_file = next(local("models/yamnet").glob("*label*.txt"))
    labels = local(label_file).read_text(encoding="utf-8-sig").splitlines()
    if len(labels) != 521:
        raise ValueError("Expected 521 YAMNet labels")
    for fid, jobs in files.items():
        dialogue = []
        for job in jobs:
            left, right, off, _ = job["span"]
            turns = read_json(job["diar"])["exclusive"]
            current = align(read_json(job["asr"]), turns, left, right, off, cfg)
            for line in current:
                local_label = line.pop("speaker")
                sid = mapping.get(f"{job['file_id']}/{job['index']}/{local_label}") if local_label else None
                line["speaker_id"] = name(sid) if sid else None
            join_chunk(dialogue, current, left)
        dialogue = [
            {
                "start": round(r["start"], 3),
                "end": round(r["end"], 3),
                "speaker_id": r["speaker_id"],
                "text": r["text"],
                "words": [dict(w, start=round(w["start"], 3), end=round(w["end"], 3)) for w in r["words"]],
            }
            for r in dialogue
        ]
        cues = cue_frames(jobs, labels, cfg["cue_threshold"], cfg.get("cue_merge_gap", 0.0))
        write_changed(base + f"outputs/audio_cues/{fid}.json", cues)
        write_changed(
            base + f"outputs/combined/{fid}.json",
            {"file_id": fid, "source": jobs[0]["source"], "dialogue": dialogue, "audio_cues": cues},
        )
        step("export", "running", f"{list(files).index(fid) + 1}/{len(files)} files")
    step("export", "done", f"{len(files)} combined JSON files")
