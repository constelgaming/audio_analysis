"""Shared GUI pieces: project paths, theme colors, formatting helpers and the metrics sampler."""

import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from common import NO_WINDOW, local, read_json  # noqa: E402

PYTHON = str(local(".venv/Scripts/python.exe"))

BG, PANEL, PANEL2, LINE = "#121418", "#1a1d23", "#21252c", "#2c313a"
FG, MUTED, ACCENT = "#d8dbe2", "#878e9b", "#5aa2ff"
GREEN, AMBER, RED, BLUE = "#3fb950", "#d29922", "#f85149", "#58a6ff"
STATE_COLOR = {
    "done": GREEN, "finished": GREEN, "running": BLUE, "starting": BLUE, "partial": AMBER,
    "pending": MUTED, "failed": RED, "stopped": AMBER, "interrupted": AMBER, "idle": MUTED,
}
STAGE_TEXT = {
    "decode": "Decode chunk (FFmpeg, CPU)",
    "cue": "Audio cues (YAMNet, CPU)",
    "diar": "Speaker diarization (pyannote, GPU)",
    "asr": "Transcription (Whisper, GPU)",
    "embedding": "Voice embeddings (ECAPA)",
}
PASS2_TEXT = {
    "collect": "Collect local speakers + embeddings",
    "match": "Global speaker matching",
    "bank": "Speaker bank (samples, centroids, metadata)",
    "labels": "Update speaker_names.json",
    "review": "Review report (duplicates, uncertain)",
    "export": "Write combined transcripts + cues",
}


def environment():
    """Same isolation as local.ps1: caches, temp and tools stay inside the project."""
    env = dict(os.environ)
    for key, value in {
        "TEMP": "temp", "TMP": "temp", "TMPDIR": "temp", "PIP_CACHE_DIR": "cache/pip",
        "HF_HOME": "cache/hf", "TORCH_HOME": "cache/torch", "XDG_CACHE_HOME": "cache",
        "MPLCONFIGDIR": "cache/mpl", "NUMBA_CACHE_DIR": "cache/numba", "KERAS_HOME": "cache/keras",
        "HOME": "cache/home", "USERPROFILE": "cache/home", "APPDATA": "cache/appdata",
        "LOCALAPPDATA": "cache/local", "CUDA_CACHE_PATH": "cache/cuda", "TORCHINDUCTOR_CACHE_DIR": "cache/inductor",
    }.items():
        path = local(value)
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update(
        PIP_CONFIG_FILE="NUL", PYTHONNOUSERSITE="1", PYTHONPATH="", PYANNOTE_METRICS_ENABLED="0",
        HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_XET="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1",
        PYTHONIOENCODING="utf-8",
    )
    env["PATH"] = os.pathsep.join(
        [str(local("tools/bin")), str(local(".venv/Lib/site-packages/torch/lib")), env.get("PATH", "")]
    )
    return env


def fmt_seconds(s):
    if s is None:
        return ""
    s = float(s)
    if s < 60:
        return f"{s:.1f} s"
    if s < 3600:
        return f"{int(s // 60)}m {int(s % 60):02d}s"
    return f"{int(s // 3600)}h {int(s % 3600 // 60):02d}m"


def clock(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def rollup(states):
    """One state for a group of stage states: failed > running > done > partial > pending."""
    if "failed" in states:
        return "failed"
    if "running" in states:
        return "running"
    if all(s == "done" for s in states):
        return "done"
    return "partial" if "done" in states else "pending"


def live(state, pid):
    """A 'running' state with no live process means the run was interrupted."""
    return "interrupted" if state == "running" and not pid else state


def stage_detail(info):
    detail = []
    if info.get("load"):
        detail.append(f"model load {info['load']:.1f} s")
    if info.get("realtime"):
        detail.append(f"{info['realtime']}× realtime")
    if info.get("split_lines"):
        detail.append(f"{info['split_lines']} lines split at speaker changes")
    if info.get("worker"):
        detail.append(info["worker"])
    if info.get("error"):
        detail.append(info["error"])
    return " · ".join(detail)


def load_json(path, default):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return default


class Metrics(threading.Thread):
    """Background sampler for CPU/RAM/GPU and the production ledger."""

    INTERVAL = 3  # seconds between samples
    GPU_QUERY = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,"
                 "clocks.sm,clocks.max.sm", "--format=csv,noheader,nounits", f"--loop-ms={INTERVAL * 1000}"]

    def __init__(self):
        super().__init__(daemon=True)
        self.values = {}
        self.visible = True  # set by the Tk thread; sampling pauses while the window is minimized
        self.gpu = None
        self.smi = None
        self.closed = False

    def gpu_reader(self):
        """One long-lived nvidia-smi in loop mode instead of starting a new process for every sample."""
        while not self.closed:
            try:
                self.smi = subprocess.Popen(self.GPU_QUERY, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                            text=True, creationflags=NO_WINDOW)
            except OSError:
                return  # no NVIDIA driver: the GPU card shows n/a
            for line in self.smi.stdout:
                self.gpu = [float(x) if x.replace(".", "").isdigit() else None for x in line.strip().split(", ")]
            self.smi.wait()
            self.gpu = None
            time.sleep(10)  # nvidia-smi exited (for example a driver reset); start it again

    def close(self):
        """Stop the nvidia-smi child; call when the window closes."""
        self.closed = True
        if self.smi and self.smi.poll() is None:
            self.smi.kill()

    def run(self):
        import psutil

        threading.Thread(target=self.gpu_reader, daemon=True).start()
        psutil.cpu_percent()
        tick = 0
        while True:
            if self.visible:
                values = {"cpu": psutil.cpu_percent(), "ram": psutil.virtual_memory(), "gpu": self.gpu}
                values["corpus"] = self.corpus() if tick % 3 == 0 else self.values.get("corpus")
                self.values = values
                tick += 1
            time.sleep(self.INTERVAL)

    @staticmethod
    def corpus():
        """Completed chunks of the production project, from the stage ledger (read-only)."""
        sources = load_json("checkpoints/sources.json", None)
        db_path = local("database/state.sqlite")
        if not sources or not db_path.exists():
            return None
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2)
            done = {row[0] for row in con.execute("SELECT path FROM stages")}
            speakers = con.execute("SELECT count(DISTINCT speaker), sum(final) FROM assignment").fetchone()
            con.close()
        except sqlite3.Error:
            return None
        total = finished = 0
        audio_total = audio_done = 0.0
        per_file = {}
        for fid, entry in sources.items():
            done_here = 0
            for chunk in entry["chunks"]:
                key = f"{fid}/{chunk['index']:05d}"
                paths = [f"outputs/diarization/{key}.json", f"outputs/transcripts/{key}.json",
                         f"checkpoints/embeddings/{key}.zip", f"outputs/audio_cues/{key}.npz"]
                length = chunk["core"][1] - chunk["core"][0]
                total += 1
                audio_total += length
                if all(p in done for p in paths):
                    finished += 1
                    done_here += 1
                    audio_done += length
            per_file[entry["source"].replace("\\", "/")] = (fid, done_here, len(entry["chunks"]))
        return {"chunks": total, "done": finished, "audio_total": audio_total, "audio_done": audio_done,
                "speakers": speakers[0] or 0, "final_rows": speakers[1] or 0, "files": len(sources),
                "per_file": per_file}
