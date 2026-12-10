import argparse
import contextlib
from collections import defaultdict
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from audio import decode, duration
from common import (
    NO_WINDOW,
    commit_stage,
    complete,
    database,
    local,
    offline,
    read_json,
    spans,
    write_json,
)


RESERVED = {
    "speaker_bank", "outputs", "models", "src", "tools", "temp", "cache", "logs",
    "checkpoints", "database", "tests", "mappings",
}
DEFAULT_EXTENSIONS = [
    ".m4a", ".m4b", ".mp4", ".mov", ".mkv", ".webm", ".wav", ".mp3", ".flac", ".ogg", ".opus", ".aac", ".wma",
]


def extensions(cfg):
    return {e.lower() if e.startswith(".") else "." + e.lower() for e in cfg.get("audio_extensions") or DEFAULT_EXTENSIONS}


def check_input(entry, cfg):
    """A source file must live inside the project, outside managed folders, with a known extension."""
    try:
        path = local(entry)
    except ValueError as exc:
        raise ValueError(
            f"{entry}: audio must be inside the project folder (copy it into input_audio/). {exc}"
        ) from None
    relative = path.relative_to(local("."))
    if relative.parts and (relative.parts[0].lower() in RESERVED or relative.parts[0].startswith(".")):
        raise ValueError(f"{relative}: audio cannot be inside a managed project folder")
    if path.suffix.lower() not in extensions(cfg):
        raise ValueError(f"{relative}: unsupported extension (add it to audio_extensions in config.yaml)")
    if not path.is_file():
        raise ValueError(f"{relative}: file not found")
    return path


def inputs(cfg, required=True):
    """Every supported file directly inside input_dirs, plus single files from input_files."""
    result = []
    allowed = extensions(cfg)
    for entry in cfg.get("input_dirs") or []:
        folder = local(entry)
        relative = folder.relative_to(local("."))
        if relative.parts and (relative.parts[0].lower() in RESERVED or relative.parts[0].startswith(".")):
            raise ValueError("Input directories must be separate from managed project data")
        if folder.is_dir():
            result.extend(
                local(p) for p in sorted(folder.iterdir()) if p.suffix.lower() in allowed and local(p).is_file()
            )
    for entry in cfg.get("input_files") or []:
        result.append(check_input(entry, cfg))
    if required and not result:
        raise RuntimeError(
            "No input audio. Add files in the GUI (Sources tab), list them under input_files in config.yaml, "
            "or put them in input_audio/."
        )
    return list(dict.fromkeys(result))


def resources():
    import psutil

    ram = psutil.virtual_memory()
    try:
        used = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            creationflags=NO_WINDOW,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        used = "?"
    return f"RAM {ram.used / 2**30:.1f} GiB, VRAM {used} MiB"


class GpuWatch:
    """Warns when the GPU is busy but held at a low clock (laptop power cap, battery mode).

    In that state every GPU stage runs 10-20x slower; nothing in this program can lift it.
    """

    def __init__(self, interval=5.0):
        import threading

        self.interval = interval
        self.halt = threading.Event()
        self.warned = False
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def sample(self):
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,clocks.sm,clocks.max.sm,power.draw,clocks_event_reasons.active",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            creationflags=NO_WINDOW,
            timeout=10,
        )
        util, clock, top, power, reasons = [v.strip() for v in out.splitlines()[0].split(",")]
        return float(util), float(clock), float(top), power, int(reasons, 16)

    def loop(self):
        slow = 0
        while not self.halt.wait(self.interval):
            try:
                util, clock, top, power, reasons = self.sample()
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                return
            slow = slow + 1 if util >= 50 and clock < 0.3 * top else 0
            if slow >= 3 and not self.warned:
                self.warned = True
                why = "power cap" if reasons & 0x4 else "thermal limit" if reasons & 0x60 else "power state"
                say(
                    f"WARNING: GPU is busy but held at {clock:.0f} of {top:.0f} MHz ({power} W, {why}). "
                    "Everything runs 10-20x slower. Plug in the charger, set the laptop/Windows power "
                    "mode to Best performance, or restart the PC, then resume."
                )
            elif slow == 0 and self.warned and util >= 50:
                self.warned = False
                say("GPU clock is back to normal.")

    def close(self):
        self.halt.set()


def register(db, source, cfg):
    path = str(source.relative_to(local(".")))
    signature = json.dumps(
        [
            source.stat().st_size,
            source.stat().st_mtime_ns,
            cfg["chunk_minutes"],
            cfg["overlap_seconds"],
        ]
    )
    row = db.execute(
        "SELECT id,signature,duration FROM sources WHERE path=?", (path,)
    ).fetchone()
    if row:
        if signature != row[1]:
            raise ValueError(
                "Source or chunk grid changed for "
                + path
                + "; restore original or start a separate project"
            )
        return row[0], row[2]
    length = duration(source)
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Invalid source duration")
    with db:
        number = db.execute(
            "INSERT INTO sources(path,signature,duration) VALUES(?,?,?)",
            (path, signature, length),
        ).lastrowid
    return number, length


def collect(db, paths, cfg, base, bench, full=False):
    files = {}
    for source in paths:
        number, length = register(db, source, cfg)
        fid = f"audio-{number:04d}"
        ranges = spans(length, cfg["chunk_minutes"], cfg["overlap_seconds"])
        if bench and not full:
            a = round(length * 0.45, 3)
            b = min(length, a + cfg["benchmark_seconds"])
            ranges = [(a, b, a, b)]
        jobs = []
        for i, span in enumerate(ranges):
            key = f"{fid}/{i:05d}"
            jobs.append(
                {
                    "index": i,
                    "file_id": fid,
                    "source": str(source.relative_to(local("."))),
                    "span": span,
                    "cfg": cfg,
                    "device": cfg["embedding_device"],
                    "diar": base + "outputs/diarization/" + key + ".json",
                    "asr": base + "outputs/transcripts/" + key + ".json",
                    "embedding": base + "checkpoints/embeddings/" + key + ".zip",
                    "cue": base + "outputs/audio_cues/" + key + ".npz",
                }
            )
        files[fid] = jobs
    return files


ST = None  # status.Status of the current run, read by the GUI


def say(message):
    print(message, flush=True)
    if ST:
        ST.log(message)


def mark(job, stage, state, **detail):
    if ST:
        ST.stage(job["file_id"], job["index"], stage, state, **detail)


def worker(stage, jobfile):
    """Run one stage in a fresh process (component benchmark); runs use the persistent workers."""
    import os

    # Library deprecation chatter would bury the progress lines; errors still print.
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    subprocess.run(
        [sys.executable, "-B", str(local("src/inference.py")), stage, str(jobfile)],
        check=True,
        env=env,
        creationflags=NO_WINDOW,
    )


class GpuWorker:
    """One long-lived inference process; by default the GPU one that keeps pyannote, Whisper and ECAPA loaded.

    Requests are handled strictly one at a time, so GPU stages never overlap. If the
    process dies (for example a driver reset), it is restarted for the next request.
    With cpu=True it is the YAMNet cue worker instead: no CUDA libraries, kept open
    for the whole run so each chunk skips Python and library start-up.
    """

    def __init__(self, cpu=False):
        self.proc = None
        self.cpu = cpu

    def start(self):
        import os

        env = dict(os.environ, PYTHONWARNINGS="ignore")
        if self.cpu:
            # numpy only pads and reshapes here (YAMNet has its own threads); one BLAS thread
            # avoids ~480 MB of per-thread buffers OpenBLAS reserves at import.
            env["OPENBLAS_NUM_THREADS"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, "-B", str(local("src/inference.py")), "serve", *(["--cpu"] if self.cpu else [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            creationflags=NO_WINDOW,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )

    def call(self, stage, jobfile):
        from inference import MARKER

        if self.proc is None or self.proc.poll() is not None:
            self.start()
        self.proc.stdin.write(json.dumps([stage, str(jobfile)]) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.startswith(MARKER):
                reply = json.loads(line[len(MARKER):])
                if not reply["ok"]:
                    raise RuntimeError(f"{stage} failed: {reply['error']}")
                return reply["times"]
            say(line)
        code = self.proc.wait()
        self.proc = None
        raise RuntimeError(f"GPU worker exited with code {code} during {stage}")

    def close(self, kill=False):
        if self.proc and self.proc.poll() is None:
            try:
                if kill:
                    self.proc.kill()
                else:
                    self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
        self.proc = None


CHUNKS = "temp/chunks"  # decoded chunk WAVs; leftovers from a killed run are removed at start


def clear_chunks():
    import shutil

    folder = local(CHUNKS)
    if folder.is_dir():
        for item in folder.iterdir():
            shutil.rmtree(local(item), ignore_errors=True)


def prepare(job, need_cue, bench, cue_worker):
    """CPU side, run ahead of the GPU: decode the chunk and score YAMNet cues."""
    local(CHUNKS).mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=local(CHUNKS)))
    job = dict(job, wav=str(local(temp / "chunk.wav")))
    if bench:
        job["timing"] = str(local(temp))
    _, _, a, b = job["span"]
    try:
        mark(job, "decode", "running")
        t = time.monotonic()
        decode(job["source"], a, b, job["wav"])
        decode_time = time.monotonic() - t
        mark(job, "decode", "done", audio_seconds=b - a)
        jobfile = temp / "job.json"
        write_json(jobfile, job)
        if need_cue:
            mark(job, "cue", "running")
            times = cue_worker.call("cue", jobfile)
            if bench:
                write_json(temp / f"cue-{job['device']}.json", times)
            mark(job, "cue", "done", worker="CPU")
    except BaseException as exc:
        mark(job, "cue" if "decode_time" in locals() else "decode", "failed", error=str(exc)[:300])
        cleanup(temp)
        raise
    return job, temp, jobfile, decode_time


def cleanup(temp):
    import shutil

    shutil.rmtree(local(temp), ignore_errors=True)


def process(db, gpu, prepared, bench, timings):
    job, temp, jobfile, decode_time = prepared
    try:
        if bench:
            timings.setdefault("decode", []).append(decode_time)
        _, _, a, b = job["span"]
        if local(job["cue"]).is_file() and not complete(db, job["cue"]):
            commit_stage(db, job["cue"], [job["embedding"]])
        for s in ("diar", "asr", "embedding"):
            if complete(db, job[s]):
                mark(job, s, "done")
                continue
            start = time.monotonic()
            mark(job, s, "running")
            try:
                try:
                    times = gpu.call(s, jobfile)
                except Exception as exc:
                    # A crashed or wedged CUDA context only recovers in a fresh process:
                    # restart the worker and try this stage once more before giving up.
                    say(f"{s} failed ({str(exc)[:200]}); restarting the GPU worker and retrying once")
                    gpu.close(kill=True)
                    times = gpu.call(s, jobfile)
            except BaseException as exc:
                mark(job, s, "failed", error=str(exc)[:300])
                raise
            mark(job, s, "done", **{k: v for k, v in times.items() if k != "infer"},
                 realtime=round((b - a) / max(times.get("infer", 0), 1e-6), 1))
            dependents = [job["asr"], job["embedding"]] if s == "diar" else []
            frozen_prefix = f"{job['file_id']}/{job['index']}" if s in ("diar", "embedding") else None
            commit_stage(db, job[s], dependents, frozen_prefix)
            if bench:
                timings.setdefault("stages", []).append(
                    {"stage": f"{s}-{job['device']}", "audio": b - a, **times}
                )
                if s == "embedding":
                    timings.setdefault(job["device"], []).append(time.monotonic() - start)
        if bench:
            for f in Path(temp).glob("cue-*.json"):
                timings.setdefault("stages", []).append({"stage": f.stem, "audio": b - a, **read_json(f)})
            device = "cpu" if job["device"] == "cuda" else "cuda"
            alternate = temp / "alternate.json"
            write_json(alternate, dict(job, device=device, embedding=str(local(temp / "alternate.zip"))))
            start = time.monotonic()
            times = gpu.call("embedding", alternate)
            timings.setdefault(device, []).append(time.monotonic() - start)
            timings.setdefault("stages", []).append({"stage": f"embedding-{device}", "audio": b - a, **times})
    finally:
        cleanup(temp)


def pipeline(db, pending, bench, timings, remaining):
    """Producer thread prepares chunk n+1 on the CPU while the GPU works on chunk n."""
    import queue
    import threading

    need_cue = {id(j): not complete(db, j["cue"]) for j in pending}
    ready = queue.Queue(maxsize=1)
    stop = threading.Event()
    cue_worker = GpuWorker(cpu=True)  # used only by the producer thread

    def produce():
        for j in pending:
            if stop.is_set():
                return
            try:
                item = ("ok", prepare(j, need_cue[id(j)], bench, cue_worker))
            except BaseException as exc:  # handed to the consumer, which re-raises
                item = ("error", exc)
            while not stop.is_set():
                try:
                    ready.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue
            else:
                if item[0] == "ok":
                    cleanup(item[1][1])
                return
            if item[0] == "error":
                return

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    gpu = GpuWorker()
    watch = GpuWatch()
    elapsed_audio = 0
    start = time.monotonic()
    from status import stop_requested

    try:
        for i, j in enumerate(pending, 1):
            if stop_requested():
                say("Stop requested: finished chunks are saved. Resume continues from here.")
                return False
            say(
                f"Chunk {i}/{len(pending)} {j['file_id']} "
                f"{j['span'][0] / 3600:.2f}-{j['span'][1] / 3600:.2f} h | {resources()}"
            )
            if ST:
                ST.totals(current=f"{j['file_id']}/{j['index']}", chunk_number=i)
            kind, item = ready.get()
            if kind == "error":
                raise item
            process(db, gpu, item, bench, timings)
            elapsed_audio += j["span"][1] - j["span"][0]
            speed = elapsed_audio / (time.monotonic() - start)
            eta = (remaining - elapsed_audio) / speed
            say(f"{speed:.2f}x realtime | ETA {eta / 3600:.2f} h | {resources()}")
            if ST:
                ST.totals(done_chunks=i, audio_done=elapsed_audio, speed=round(speed, 2), eta_seconds=round(eta))
        return True
    finally:
        stop.set()
        while True:
            try:
                kind, item = ready.get_nowait()
                if kind == "ok":
                    cleanup(item[1])
            except queue.Empty:
                break
        producer.join(timeout=60)
        cue_worker.close(kill=producer.is_alive())
        watch.close()
        gpu.close()


def validate_cfg(cfg):
    list(spans(1, cfg["chunk_minutes"], cfg["overlap_seconds"]))
    if (
        not 0 <= cfg["review_threshold"] <= cfg["match_threshold"] <= 1
        or not 0 <= cfg["cue_threshold"] <= 1
    ):
        raise ValueError("Invalid similarity or cue threshold")
    if not 10 <= cfg["bank_size"] <= 20 or cfg["embedding_device"] not in (
        "cuda",
        "cpu",
    ):
        raise ValueError("Invalid bank size or embedding device")
    for k in [
        "samples_per_local",
        "whisper_batch",
        "diarization_batch",
        "embedding_batch",
        "benchmark_seconds",
        "benchmark_files",
    ]:
        if not isinstance(cfg[k], int) or cfg[k] < 1:
            raise ValueError(k)
    if cfg["benchmark_seconds"] > 900 or cfg["benchmark_files"] > 6:
        raise ValueError("Benchmark limited to six excerpts of up to 15 minutes")
    if not 0.05 <= cfg.get("diarization_step", 0.1) <= 0.15:
        raise ValueError("diarization_step must be 0.05-0.15 (larger values merged voices in tests)")
    if not isinstance(cfg.get("language", "en"), str) or not re.fullmatch(r"auto|[a-z]{2,3}", cfg.get("language", "en")):
        raise ValueError("language must be a Whisper language code such as en, ja, de, or auto")
    if not 1 <= cfg.get("min_clips", 2) <= 10:
        raise ValueError("min_clips")


MODEL_FOLDERS = ("community", "whisper", "ecapa", "yamnet")


def check_models():
    for folder in MODEL_FOLDERS:
        if not local(f"models/{folder}/revision.json").is_file():
            raise RuntimeError(
                f"Missing verified {folder} model. Complete setup before starting a full pipeline benchmark or run."
            )


def check_settings(cfg, base):
    """Stored outputs are only valid for the model revisions and settings that produced them."""
    signature = {
        "revisions": {k: read_json(f"models/{k}/revision.json")["sha"] for k in MODEL_FOLDERS},
        "samples_per_local": cfg["samples_per_local"],
        "diarization_step": cfg.get("diarization_step", 0.1),
        "language": cfg.get("language", "en"),
        "word_timestamps": True,  # transcripts carry per-word times; older projects lack them
    }
    settings = base + "checkpoints/inference-settings.json"
    if local(settings).exists() and read_json(settings) != signature:
        raise ValueError(
            "Inference models or sample selection changed. Restore the recorded settings or use a separate project."
        )
    write_json(settings, signature)


def benchmark_paths(cfg, paths, targets, source):
    """Chosen files, the one file matching --source, or benchmark_files spread across the inputs."""
    if targets:
        return targets
    if source:
        paths = [p for p in paths if source.lower() in p.name.lower()]
        if len(paths) != 1:
            raise ValueError(f"--source must match exactly one input file, matched {len(paths)}")
        return paths
    count = min(cfg["benchmark_files"], len(paths))
    return [paths[round(i * (len(paths) - 1) / max(1, count - 1))] for i in range(count)]


def write_sources(base, files):
    """checkpoints/sources.json: the chunk grid of every registered file (read by the GUI)."""
    write_json(
        base + "checkpoints/sources.json",
        {
            fid: {
                "source": jobs[0]["source"],
                "chunks": [{"index": j["index"], "core": j["span"][:2], "decoded": j["span"][2:]} for j in jobs],
            }
            for fid, jobs in files.items()
        },
    )


def run(mode, source=None, full=False, chosen=None):
    import yaml

    from export import render

    cfg = yaml.safe_load(local("config.yaml").read_text(encoding="utf-8-sig"))
    validate_cfg(cfg)
    offline_export = mode in ("export", "preview", "finalize")
    if not offline_export:
        check_models()
    bench = mode == "benchmark"
    base = ("temp/benchmark-" + str(time.time_ns()) + "/") if bench else ""
    if ST:
        ST.set(workspace=base)
    local(base + "database").mkdir(parents=True, exist_ok=True)
    paths = inputs(cfg, required=not chosen and mode in ("run", "resume", "benchmark"))
    targets = [check_input(f, cfg) for f in chosen] if chosen else None
    if bench:
        paths = benchmark_paths(cfg, paths, targets, source)
    with contextlib.closing(database(base + "database/state.sqlite")) as db:
        if not offline_export:
            check_settings(cfg, base)
        # Everything registered earlier stays part of the project (its speakers keep their IDs);
        # this run processes the chosen files, or every input when none were chosen.
        registered = [r[0] for r in db.execute("SELECT path FROM sources ORDER BY id")]
        missing = [p for p in registered if not local(p).is_file()]
        if missing:
            raise ValueError(
                "Registered source missing, restore it in place (its speaker IDs depend on it): " + ", ".join(missing)
            )
        if bench:
            targets = paths
        elif offline_export:
            targets = []  # export/preview/finalize never register new sources
        elif targets is None:
            targets = paths
        universe = list(dict.fromkeys([local(p) for p in registered] + list(targets)))
        files = collect(db, universe, cfg, base, bench, full)
        wanted = {str(p.relative_to(local("."))) for p in targets}
        target_files = {fid: jobs for fid, jobs in files.items() if jobs[0]["source"] in wanted}
        write_sources(base, files)

        def finished(job):
            return all(complete(db, job[s]) for s in ("diar", "asr", "embedding", "cue"))

        def complete_files():
            return {fid: jobs for fid, jobs in files.items() if all(finished(j) for j in jobs)}

        shown = complete_files() if offline_export else target_files
        jobs = [j for group in shown.values() for j in group]
        total = sum(j["span"][1] - j["span"][0] for j in jobs)
        pending = [] if offline_export else [j for j in jobs if not finished(j)]
        if offline_export and not shown:
            raise ValueError("No file has finished processing yet; run or resume first")
        progress = ST.step if ST else None
        if ST:
            ST.register(shown, lambda job, stage: complete(db, job[stage]))
            ST.totals(chunks=len(jobs), pending=len(pending), done_chunks=0,
                      audio_total=total, audio_pending=sum(j["span"][1] - j["span"][0] for j in pending), audio_done=0)
            ST.set(state="running")
        if mode == "finalize":
            from export import finalize

            render(db, shown, cfg, base, progress=progress)
            say(f"Finalized speaker IDs: {finalize(db)}")
            render(db, shown, cfg, base, progress=progress)
            return
        remaining = sum(j["span"][1] - j["span"][0] for j in pending)
        timings = {}
        start = time.monotonic()
        say(
            f"{len(shown)} file(s) selected, {len(jobs)} chunks, {len(pending)} pending "
            f"({remaining / 3600:.2f} h of {total / 3600:.2f} h audio)"
        )
        if pending and not pipeline(db, pending, bench, timings, remaining):
            if ST:
                ST.set(state="stopped")
            return
        if pending:
            say("Pass 1 complete. Pass 2: global speaker matching and export...")
        t = time.monotonic()
        ready = complete_files()
        skipped = len(files) - len(ready)
        if skipped:
            say(f"Pass 2 covers {len(ready)} finished file(s); {skipped} unfinished file(s) join later.")
        render(db, ready, cfg, base, preview_only=mode == "preview", progress=progress)
        say(f"Export finished in {time.monotonic() - t:.1f} s")
        if bench:
            benchmark_report(cfg, timings, total, time.monotonic() - start, base)


def benchmark_report(cfg, timings, total, wall, base):
    """Project the corpus run from per-chunk model loading plus per-audio-second inference."""
    alternate = "cuda" if cfg["embedding_device"] == "cpu" else "cpu"
    wall -= sum(timings.get(alternate, []))
    stages = defaultdict(lambda: {"load": 0.0, "infer": 0.0, "audio": 0.0, "runs": 0})
    for row in timings.get("stages", []):
        st = stages[row["stage"]]
        st["load"] += row.get("load", 0.0)
        st["infer"] += row.get("infer", 0.0)
        st["audio"] += row["audio"]
        st["runs"] += 1
        for key, value in row.items():
            if key not in ("stage", "audio", "load", "infer") and isinstance(value, (int, float)):
                st[key] = st.get(key, 0) + value
    chunk_seconds = cfg["chunk_minutes"] * 60
    sources = [duration(p) for p in inputs(cfg)]
    corpus = sum(sources)
    chunks = sum(math.ceil(d / chunk_seconds) for d in sources)
    decoded = corpus + chunks * 2 * cfg["overlap_seconds"]
    per_stage = {}
    for name, st in stages.items():
        per_stage[name] = {
            "load_seconds_once": st["load"],
            "inference_seconds_per_audio_hour": st["infer"] / st["audio"] * 3600,
            "realtime_factor": st["audio"] / max(st["infer"], 1e-9),
            "projected_hours": (st["load"] + decoded * st["infer"] / st["audio"]) / 3600,
            **{k: v for k, v in st.items() if k not in ("load", "infer", "audio", "runs")},
        }
    device = cfg["embedding_device"]
    gpu = [f"diar-{device}", f"asr-{device}", f"embedding-{device}"]
    sequential = sum(per_stage[k]["projected_hours"] for k in gpu if k in per_stage)
    cue = per_stage.get(f"cue-{device}", {}).get("projected_hours", 0.0)
    runs = max(1, len(timings.get("decode", [])))
    inference = sum(
        row.get("infer", 0.0) + row.get("load", 0.0)
        for row in timings.get("stages", [])
        if row["stage"] in gpu
    )
    # Everything not spent inside GPU model loading/inference: start-up, imports, I/O, waits.
    overhead = max(0.0, (wall - inference) / runs)
    estimate = max(sequential, cue) + chunks * overhead / 3600
    report = {
        "sample_seconds": total,
        "pipeline_wall_seconds": wall,
        "naive_wall_hours_for_corpus": wall / total * corpus / 3600,
        "corpus_hours": corpus / 3600,
        "corpus_chunks": chunks,
        "stages": per_stage,
        "embedding_wall_seconds_by_device": {k: timings[k] for k in ("cpu", "cuda") if k in timings},
        "overhead_seconds_per_chunk": overhead,
        "estimated_corpus_wall_hours": estimate,
        "sample_workspace": base,
        "notes": "Estimate = one-time model loading + measured GPU inference rate x decoded audio "
        "(cores plus overlaps) + measured per-chunk overhead x chunk count. Decoding and YAMNet "
        "run ahead on the CPU. Speech density, music, thermals and power mode change the real figure.",
    }
    write_json("logs/benchmark.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    offline()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["run", "resume", "export", "preview", "benchmark", "finalize"]
    )
    parser.add_argument("--source", help="benchmark: substring of one input file name")
    parser.add_argument("--full", action="store_true", help="benchmark: whole file on the real chunk grid")
    parser.add_argument("--files", nargs="+", help="run/benchmark only these files (paths inside the project)")
    args = parser.parse_args()
    # OS releases the lock on interruption.
    import msvcrt

    from status import Status, clear_stop

    local("database").mkdir(exist_ok=True)
    with local("database/process.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            sys.exit("Another pipeline process is already running (database/process.lock).")
        clear_stop()
        clear_chunks()  # safe: the lock guarantees no other pipeline is using them
        ST = Status(args.mode)
        try:
            run(args.mode, args.source, args.full, args.files)
            if ST.data["state"] != "stopped":
                ST.set(state="finished")
        except KeyboardInterrupt:
            ST.set(state="stopped", error="Interrupted (Ctrl+C)")
            raise
        except BaseException as exc:
            ST.set(state="failed", error=f"{type(exc).__name__}: {exc}")
            raise
