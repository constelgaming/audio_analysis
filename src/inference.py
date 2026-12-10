"""Inference stages.

`serve` keeps one GPU process alive for the whole run: pyannote, Whisper and ECAPA are
loaded once and reused for every chunk, but stages still run one after another on the
GPU. `serve --cpu` is a second long-lived process for YAMNet cues: it never loads the
CUDA libraries or torch. Single-stage mode (`inference.py <stage> <job.json>`) is kept
for the component benchmark.
"""

import gc
import sys
import time
from collections import defaultdict

from audio import RATE, samples
from common import atomic, local, offline, read_json, write_json


TIMES = {}
MODELS = {}


def mark(key, start):
    TIMES[key] = TIMES.get(key, 0.0) + time.perf_counter() - start


def retry(batch, job):
    import torch

    while True:
        try:
            return job(batch)
        except RuntimeError as exc:
            if batch == 1 or "out of memory" not in str(exc).lower():
                raise
        batch = max(1, batch // 2)
        # Drop the models of the other stages before retrying; they reload on demand.
        for key in [k for k in MODELS if k != current_stage()]:
            MODELS.pop(key, None)
        gc.collect()
        torch.cuda.empty_cache()
        print("CUDA allocation retry, batch", batch, flush=True)


STAGE = [None]


def current_stage():
    return STAGE[0]


def allow_tf32(enabled):
    """pyannote switches TF32 off before every call for bit-exact reproducibility.

    TF32 roughly doubles matmul/conv throughput on Ada GPUs for a negligible accuracy
    change, so when enabled the reset is replaced by a no-op.
    """
    import torch

    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled
    if enabled:
        import pyannote.audio.core.inference as core_inference
        import pyannote.audio.core.pipeline as core_pipeline

        core_inference.fix_reproducibility = lambda device: None
        core_pipeline.fix_reproducibility = lambda device: None


def diar_pipeline(cfg):
    if "diar" not in MODELS:
        import torch
        from pyannote.audio import Pipeline

        checkpoint = local("models/community/config.yaml")
        if not checkpoint.is_file():
            raise RuntimeError(
                "Community-1 is missing. Complete setup with an authorized Hugging Face read token."
            )
        t = time.perf_counter()
        allow_tf32(bool(cfg.get("allow_tf32", False)))
        pipeline = Pipeline.from_pretrained(str(checkpoint.parent))
        pipeline.to(torch.device("cuda"))
        # Sliding-window step as a fraction of the 10 s window (pyannote default 0.1).
        # 0.15 measured 1.5x faster with <2% DER against the default on mixed dialogue/music audio;
        # 0.2+ started merging distinct voices, so the config caps it at 0.15.
        segmentation = pipeline._segmentation
        segmentation.step = cfg.get("diarization_step", 0.1) * segmentation.duration
        MODELS["diar"] = pipeline
        mark("load", t)
    return MODELS["diar"]


def whisper_models():
    if "asr" not in MODELS:
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        t = time.perf_counter()
        model = WhisperModel(
            str(local("models/whisper")),
            device="cuda",
            compute_type="int8_float16",
            local_files_only=True,
        )
        MODELS["asr"] = (model, BatchedInferencePipeline(model=model))
        mark("load", t)
    return MODELS["asr"]


def ecapa(device):
    key = "embedding-" + device
    if key not in MODELS:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        t = time.perf_counter()
        source = str(local("models/ecapa"))
        MODELS[key] = EncoderClassifier.from_hparams(
            source=source,
            savedir=source,
            overrides={"pretrained_path": source},
            run_opts={"device": device},
            local_strategy=LocalStrategy.COPY,
        )
        mark("load", t)
    return MODELS[key]


def diar(job):
    import torch

    pipeline = diar_pipeline(job["cfg"])
    wave = torch.from_numpy(samples(job["wav"]))[None]

    def infer(batch):
        pipeline.segmentation_batch_size = batch
        pipeline.embedding_batch_size = batch
        result = pipeline({"waveform": wave, "sample_rate": RATE})

        def turns(annotation):
            return [
                [t.start, t.end, label]
                for t, _, label in annotation.itertracks(yield_label=True)
            ]

        return {
            "turns": turns(result.speaker_diarization),
            "exclusive": turns(result.exclusive_speaker_diarization),
        }

    t = time.perf_counter()
    result = retry(job["cfg"]["diarization_batch"], infer)
    mark("infer", t)
    write_json(job["diar"], result)


def whisper(job):
    model, batched = whisper_models()
    language = job["cfg"].get("language", "en")
    language = None if language == "auto" else language
    wave = samples(job["wav"])
    exclusive = read_json(job["diar"])["exclusive"]

    def words(segment, shift=0.0, limit=None):
        """[start, end, word, probability] on the chunk clock."""
        out = []
        for w in segment.words or []:
            a, b = shift + w.start, shift + w.end
            if limit is not None:
                b = min(b, limit)
            if w.word.strip() and a <= b:
                out.append([a, b, w.word.strip(), round(float(w.probability), 3)])
        return out

    def infer(batch):
        segments, _ = batched.transcribe(
            wave,
            language=language,
            batch_size=batch,
            vad_filter=True,
            word_timestamps=True,
            without_timestamps=False,
        )
        lines = []
        for line in segments:
            text = line.text.strip()
            if not text:
                continue
            turns = [
                (max(line.start, a), min(line.end, b), s)
                for a, b, s in exclusive
                if min(line.end, b) - max(line.start, a) >= 0.5
            ]
            cuts = [
                (prev[1] + curr[0]) / 2
                for prev, curr in zip(turns, turns[1:])
                if prev[2] != curr[2]
            ]
            pieces = []
            if cuts:
                # Re-transcribe each side of the speaker change. (A single batched pass over
                # all pieces via clip_timestamps was measured and was not faster.)
                TIMES["split_lines"] = TIMES.get("split_lines", 0) + 1
                t_split = time.perf_counter()
                boundaries = [line.start, *cuts, line.end]
                for a, b in zip(boundaries, boundaries[1:]):
                    sub, _ = model.transcribe(
                        wave[round(a * RATE) : round(b * RATE)],
                        language=language,
                        vad_filter=True,
                        word_timestamps=True,
                        condition_on_previous_text=False,
                    )
                    part = [
                        [a + t.start, min(b, a + t.end), t.text.strip(), words(t, a, b)]
                        for t in sub
                        if t.text.strip() and a + t.start < min(b, a + t.end)
                    ]
                    if not part:
                        pieces = []
                        break
                    pieces.extend(part)
                mark("split_seconds", t_split)
            lines.append(
                {
                    "start": line.start,
                    "end": line.end,
                    "text": text,
                    "words": words(line),
                    "pieces": pieces,
                    "avg_logprob": line.avg_logprob,
                    "no_speech_prob": line.no_speech_prob,
                    "compression_ratio": line.compression_ratio,
                }
            )
        return lines

    t = time.perf_counter()
    result = retry(job["cfg"]["whisper_batch"], infer)
    mark("infer", t)
    write_json(job["asr"], result)


def cue(job):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    t = time.perf_counter()
    (path,) = list(local("models/yamnet").glob("*.tflite"))
    model = Interpreter(model_path=str(local(path)), num_threads=job["cfg"].get("cue_threads", 4))
    model.allocate_tensors()
    (inp,) = model.get_input_details()
    (out,) = model.get_output_details()
    width = int(np.prod(inp["shape"]))
    mark("load", t)
    t = time.perf_counter()
    audio = samples(job["wav"])
    frames = []
    for pos in range(0, len(audio), 7680):
        window = audio[pos : pos + width]
        if len(window) < width:
            window = np.pad(window, (0, width - len(window)))
        model.set_tensor(inp["index"], window.reshape(inp["shape"]))
        model.invoke()
        frames.append(model.get_tensor(out["index"]).reshape(-1))
    with atomic(job["cue"]) as tmp, tmp.open("wb") as f:
        np.savez_compressed(f, scores=np.asarray(frames, dtype=np.float32), width=width)
    mark("infer", t)


def clean_intervals(turns, left, right):
    events = defaultdict(list)
    for a, b, s in turns:
        a, b = max(a, left), min(b, right)
        if a < b:
            events[a].append((s, 1))
            events[b].append((s, -1))
    active = defaultdict(int)
    spans = defaultdict(list)
    last = left
    for t in sorted(events):
        if len(active) == 1 and t > last:
            s = next(iter(active))
            if spans[s] and spans[s][-1][1] == last:
                spans[s][-1][1] = t
            else:
                spans[s].append([last, t])
        for s, delta in events[t]:
            active[s] += delta
            if active[s] == 0:
                del active[s]
        last = t
    return spans


def clip_candidates(spans):
    """Cut one speaker's clean turns into 3-8 s clips; each clip is a tuple of (start, end) parts."""
    candidates = []
    for a, b in spans:
        while b - a >= 3:
            end = min(b, a + 8)
            if b - end < 3 and b - a <= 10:
                end = b
            candidates.append(((a, end),))
            a = end
    if not candidates:
        # Short-line voices: join this speaker's clean turns into 3-8 s clips so
        # they still get voice evidence. Such clips are flagged as concatenated.
        group = []
        for a, b in spans:
            if b - a < 0.8:
                continue
            group.append((a, min(b, a + 8)))
            if sum(y - x for x, y in group) >= 3:
                candidates.append(tuple(group))
                group = []
        if group and not candidates and sum(y - x for x, y in group) >= 1.5:
            candidates.append(tuple(group))
    return candidates


def embed(job):
    import io
    import json
    import wave as wavfile
    import zipfile

    import numpy as np
    import torch

    device = job["device"]
    model = ecapa(device)
    t = time.perf_counter()
    wave = samples(job["wav"])
    activity = None
    if local(job["cue"]).is_file():
        labels = (
            local("models/yamnet/yamnet_label_list.txt")
            .read_text(encoding="utf-8-sig")
            .splitlines()
        )
        with np.load(local(job["cue"]), allow_pickle=False) as data:
            scores = data["scores"]
            activity = (
                scores[:, labels.index("Speech")] - scores[:, labels.index("Music")]
            )
    left, right, offset, _ = job["span"]
    clean = clean_intervals(
        read_json(job["diar"])["turns"], left - offset, right - offset
    )
    result = {}

    def encode(clips, batch):
        vectors = []
        for start in range(0, len(clips), batch):
            group = clips[start : start + batch]
            padded = torch.nn.utils.rnn.pad_sequence(group, batch_first=True)
            lengths = torch.tensor([len(clip) / padded.shape[1] for clip in group])
            encoded = model.encode_batch(padded, lengths).squeeze(1).cpu().numpy()
            vectors.extend(encoded)
        return vectors

    with (
        atomic(job["embedding"]) as tmp,
        zipfile.ZipFile(tmp, "w") as archive,
        torch.inference_mode(),
    ):
        def score(a, b):
            if activity is None:
                return 0.0
            frames = activity[int(a / 0.48) : max(int(a / 0.48) + 1, int(b / 0.48))]
            return float(frames.mean()) if len(frames) else 0.0

        for speaker, spans in clean.items():
            candidates = [
                (parts, sum(score(a, b) * (b - a) for a, b in parts) / sum(b - a for a, b in parts))
                for parts in clip_candidates(spans)
            ]
            candidates.sort(
                key=lambda p: (-p[1], -sum(b - a for a, b in p[0]), p[0][0][0])
            )
            result[speaker] = []
            selected = candidates[: job["cfg"]["samples_per_local"]]
            clips = [
                torch.from_numpy(
                    np.concatenate([wave[round(a * RATE) : round(b * RATE)] for a, b in parts])
                )
                for parts, _ in selected
            ]
            encoded = retry(
                job["cfg"]["embedding_batch"], lambda batch: encode(clips, batch)
            )
            for (parts, quality), audio, v in zip(selected, clips, encoded, strict=True):
                a, b = parts[0][0], parts[-1][1]
                norm = np.linalg.norm(v)
                if v.shape != (192,) or not np.isfinite(norm) or norm <= 1e-12:
                    raise ValueError("ECAPA produced an invalid embedding")
                v = v / norm
                key = f"sample_{len(archive.filelist):05d}.wav"
                buf = io.BytesIO()
                with wavfile.open(buf, "wb") as f:
                    f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    f.writeframes(np.clip(audio.numpy() * 32768, -32768, 32767).astype("<i2").tobytes())
                archive.writestr(key, buf.getvalue())
                result[speaker].append(
                    {
                        "start": a + offset,
                        "end": b + offset,
                        "v": v.tolist(),
                        "member": key,
                        "quality": quality,
                        "concatenated": len(parts) > 1,
                        "parts": [[x + offset, y + offset] for x, y in parts]
                        if len(parts) > 1
                        else None,
                    }
                )
        archive.writestr("embeddings.json", json.dumps(result, allow_nan=False))
    mark("infer", t)


STAGES = {"diar": lambda j: diar(j), "asr": lambda j: whisper(j), "cue": lambda j: cue(j), "embedding": lambda j: embed(j)}
MARKER = "@@RESULT "


def serve():
    """Persistent worker (GPU, or CPU cues with --cpu): one JSON request per stdin line, one marked reply line."""
    import json
    import traceback

    for request in sys.stdin:
        request = request.strip()
        if not request:
            continue
        stage, jobfile = json.loads(request)
        TIMES.clear()
        STAGE[0] = stage
        try:
            STAGES[stage](read_json(jobfile))
            reply = {"ok": True, "times": dict(TIMES)}
        except Exception as exc:  # reported to the parent, which decides what to do
            traceback.print_exc()
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            STAGE[0] = None
            torch = sys.modules.get("torch")  # never import it here: the CPU cue worker has no use for it
            if torch is not None:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        sys.stdout.write(MARKER + json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    offline()
    import os

    # Native libraries for CTranslate2 are shipped with CUDA PyTorch on Windows.
    # "cue" and "serve --cpu" (the persistent YAMNet worker) run on the CPU without them.
    if sys.argv[1] != "cue" and "--cpu" not in sys.argv:
        ffmpeg_dll = os.add_dll_directory(str(local("tools/bin")))
        dll = os.add_dll_directory(str(local(".venv/Lib/site-packages/torch/lib")))
    if sys.argv[1] == "serve":
        serve()
        sys.exit(0)
    args = read_json(sys.argv[2])
    STAGE[0] = sys.argv[1]
    STAGES[sys.argv[1]](args)
    if args.get("timing"):
        write_json(f"{args['timing']}/{sys.argv[1]}-{args['device']}.json", TIMES)
