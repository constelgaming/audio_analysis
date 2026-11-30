"""Minimal dark control room for the long-form audio analysis pipeline (Tkinter, fully offline).

Launch with Launch-GUI.bat. Everything stays inside the project folder:
- monitors the live task tree written by the pipeline (logs/status.json),
- starts / stops / resumes runs, exports, previews, finalizes, benchmarks and tests,
- edits speaker names and aliases, plays bank samples, shows review lists,
  transcripts with resolved names, and config.yaml.
"""

import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from common import atomic, local, read_json  # noqa: E402
from labels import resolve  # noqa: E402
from status import STAGES, PASS2, clear_stop, read_status, request_stop  # noqa: E402

PYTHON = str(local(".venv/Scripts/python.exe"))
from common import NO_WINDOW  # noqa: E402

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


def load_json(path, default):
    try:
        return read_json(path)
    except (OSError, ValueError):
        return default


class Metrics(threading.Thread):
    """Background sampler for CPU/RAM/GPU and the production ledger."""

    def __init__(self):
        super().__init__(daemon=True)
        self.values = {}

    def run(self):
        import psutil

        psutil.cpu_percent()
        tick = 0
        while True:
            values = {"cpu": psutil.cpu_percent(), "ram": psutil.virtual_memory()}
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,"
                     "clocks.sm,clocks.max.sm",
                     "--format=csv,noheader,nounits"],
                    text=True, creationflags=NO_WINDOW, timeout=5,
                ).strip().split(", ")
                values["gpu"] = [float(x) if x.replace(".", "").isdigit() else None for x in out]
            except (OSError, subprocess.SubprocessError, ValueError):
                values["gpu"] = None
            if tick % 5 == 0:
                values["corpus"] = self.corpus()
            else:
                values["corpus"] = self.values.get("corpus")
            self.values = values
            tick += 1
            time.sleep(2)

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


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Audio Analysis — Control Room")
        self.geometry("1280x820")
        self.minsize(1000, 640)
        self.configure(bg=BG)
        self.env = environment()
        self.child = None
        self.child_log = None
        self.log_pos = 0
        self.last_status_update = None
        self.tree_cache = {}
        self.opened_running = set()
        import queue

        self.ui_queue = queue.Queue()  # background threads hand UI updates to the Tk thread
        self.metrics = Metrics()
        self.metrics.start()
        self.style()
        self.build()
        self.refresh_workspaces()
        self.after(300, self.tick)
        self.after(800, lambda: self.load_sources())

    # ------------------------------------------------------------------ styling
    def style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        base = dict(background=PANEL, foreground=FG, fieldbackground=PANEL2, bordercolor=LINE,
                    lightcolor=PANEL, darkcolor=PANEL, troughcolor=PANEL2, focuscolor=ACCENT)
        s.configure(".", font=("Segoe UI", 10), **base)
        s.configure("TFrame", background=BG)
        s.configure("Panel.TFrame", background=PANEL)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("Panel.TLabel", background=PANEL)
        s.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 9))
        s.configure("Big.TLabel", background=PANEL, foreground=FG, font=("Segoe UI Semibold", 15))
        s.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI Semibold", 13))
        s.configure("TButton", background=PANEL2, foreground=FG, borderwidth=1, padding=(8, 4))
        s.map("TButton", background=[("disabled", PANEL), ("active", LINE)], foreground=[("disabled", "#555b66")])
        s.configure("Accent.TButton", background="#1f4b80", foreground="#ffffff")
        s.map("Accent.TButton", background=[("disabled", PANEL), ("active", "#2a63a6")])
        s.configure("Danger.TButton", background="#5a1f1f", foreground="#ffdcdc")
        s.map("Danger.TButton", background=[("disabled", PANEL), ("active", "#7a2a2a")])
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(14, 6), borderwidth=0)
        s.map("TNotebook.Tab", background=[("selected", PANEL2)], foreground=[("selected", FG)])
        s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=24, borderwidth=0)
        s.map("Treeview", background=[("selected", "#263449")], foreground=[("selected", "#ffffff")])
        s.configure("Treeview.Heading", background=PANEL2, foreground=MUTED, relief="flat", font=("Segoe UI", 9))
        s.map("Treeview.Heading", background=[("active", LINE)])
        s.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL2, bordercolor=PANEL2,
                    lightcolor=ACCENT, darkcolor=ACCENT, thickness=10)
        s.configure("TEntry", fieldbackground=PANEL2, foreground=FG, insertcolor=FG)
        s.configure("TCombobox", fieldbackground=PANEL2, foreground=FG, arrowcolor=FG, background=PANEL2)
        s.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", FG)])
        self.option_add("*TCombobox*Listbox.background", PANEL2)
        self.option_add("*TCombobox*Listbox.foreground", FG)
        s.configure("TCheckbutton", background=BG, foreground=FG)
        s.map("TCheckbutton", background=[("active", BG)])
        s.configure("Vertical.TScrollbar", background=PANEL2, troughcolor=PANEL, arrowcolor=MUTED, bordercolor=PANEL)

    def text_widget(self, parent, **kw):
        t = tk.Text(parent, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", borderwidth=0,
                    highlightthickness=0, selectbackground="#263449", font=("Consolas", 10), **{"wrap": "word", **kw})
        return t

    # ------------------------------------------------------------------ layout
    def build(self):
        top = ttk.Frame(self, padding=(14, 10, 14, 4))
        top.pack(fill="x")
        ttk.Label(top, text="Audio Analysis", style="Title.TLabel").pack(side="left")
        self.state_pill = tk.Label(top, text=" IDLE ", bg=PANEL2, fg=MUTED, font=("Segoe UI Semibold", 9), padx=8)
        self.state_pill.pack(side="left", padx=12)
        self.message = ttk.Label(top, text="", foreground=MUTED)
        self.message.pack(side="left", fill="x", expand=True)

        # metric cards
        cards = ttk.Frame(self, padding=(14, 4))
        cards.pack(fill="x")
        self.cards = {}
        for key, title in (("progress", "Current run"), ("speed", "Speed / ETA"), ("corpus", "Corpus (production)"),
                           ("cpu", "CPU / RAM"), ("gpu", "GPU / VRAM")):
            f = ttk.Frame(cards, style="Panel.TFrame", padding=(12, 8))
            f.pack(side="left", fill="both", expand=True, padx=(0, 8))
            ttk.Label(f, text=title.upper(), style="Muted.TLabel").pack(anchor="w")
            big = ttk.Label(f, text="—", style="Big.TLabel")
            big.pack(anchor="w")
            small = ttk.Label(f, text="", style="Muted.TLabel")
            small.pack(anchor="w")
            bar = None
            if key in ("progress", "corpus"):
                bar = ttk.Progressbar(f, maximum=1000, style="Horizontal.TProgressbar")
                bar.pack(fill="x", pady=(6, 0))
            self.cards[key] = (big, small, bar)

        # controls
        ctl = ttk.Frame(self, padding=(14, 6))
        ctl.pack(fill="x")
        self.buttons = {}

        def button(key, text, command, style="TButton"):
            b = ttk.Button(ctl, text=text, command=command, style=style)
            b.pack(side="left", padx=(0, 6))
            self.buttons[key] = b

        button("run", "▶ Process all", self.start_run, "Accent.TButton")
        button("resume", "⟳ Resume", lambda: self.launch(["src/main.py", "resume"], "resume"))
        button("stop", "■ Stop after chunk", self.stop)
        button("kill", "✕ Force stop", self.kill, "Danger.TButton")
        ttk.Separator(ctl, orient="vertical").pack(side="left", fill="y", padx=8)
        button("export", "Re-export", lambda: self.launch(["src/main.py", "export"], "export"))
        button("preview", "Preview matching", lambda: self.launch(["src/main.py", "preview"], "preview"))
        button("finalize", "Finalize IDs", self.finalize)
        ttk.Separator(ctl, orient="vertical").pack(side="left", fill="y", padx=8)
        button("bench", "Benchmark", self.benchmark)
        self.bench_source = ttk.Combobox(ctl, width=20, state="readonly", values=["3 files x excerpt"] + self.sources())
        self.bench_source.current(0)
        self.bench_source.pack(side="left", padx=(0, 6))
        button("tests", "Run tests", lambda: self.launch(["-m", "unittest", "discover", "-s", "tests", "-v"], "tests"))

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=14, pady=(4, 12))
        self.nb = nb
        self.build_sources(nb)
        self.build_tasks(nb)
        self.build_log(nb)
        self.build_speakers(nb)
        self.build_review(nb)
        self.build_transcripts(nb)
        self.build_settings(nb)
        nb.bind("<<NotebookTabChanged>>", lambda e: self.on_tab())

    def tab_index(self, name):
        for i, tab in enumerate(self.nb.tabs()):
            if self.nb.tab(tab, "text") == name:
                return i
        return 0

    def sources(self):
        from main import extensions

        allowed = extensions(self.config())
        names = []
        for folder in ("Audios", "input_audio"):
            if local(folder).is_dir():
                names += [p.name for p in sorted(local(folder).iterdir())
                          if p.is_file() and p.suffix.lower() in allowed]
        return names

    # sources tab ------------------------------------------------------------
    def build_sources(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame")
        nb.add(f, text="Sources")
        bar = ttk.Frame(f, style="Panel.TFrame", padding=(8, 6))
        bar.pack(fill="x")
        ttk.Button(bar, text="+ Add files…", command=self.add_files, style="Accent.TButton").pack(side="left")
        ttk.Button(bar, text="+ Add folder…", command=self.add_folder).pack(side="left", padx=6)
        ttk.Label(bar, text="or path", style="Muted.TLabel").pack(side="left", padx=(8, 4))
        self.path_entry = ttk.Entry(bar, width=48)
        self.path_entry.pack(side="left")
        self.path_entry.bind("<Return>", lambda e: self.add_path())
        ttk.Button(bar, text="Add path", command=self.add_path).pack(side="left", padx=6)
        ttk.Button(bar, text="Remove from list", command=self.remove_sources).pack(side="left", padx=(12, 0))
        ttk.Button(bar, text="Refresh", command=lambda: self.load_sources(probe=True)).pack(side="left", padx=6)

        cols = ("where", "format", "length", "fid", "chunks", "eta")
        tree = ttk.Treeview(f, columns=cols, show="tree headings", selectmode="extended")
        tree.heading("#0", text="File")
        tree.column("#0", width=430)
        for c, text, w in (("where", "Listed by", 130), ("format", "Format", 70), ("length", "Length", 90),
                           ("fid", "File ID", 90), ("chunks", "Processed", 110), ("eta", "Estimate", 110)):
            tree.heading(c, text=text)
            tree.column(c, width=w, anchor="w")
        for state, color in STATE_COLOR.items():
            tree.tag_configure(state, foreground=color)
        sb = ttk.Scrollbar(f, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        bottom = ttk.Frame(f, style="Panel.TFrame", padding=(8, 6))
        bottom.pack(side="bottom", fill="x")
        sb.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        self.src_tree = tree
        self.src_info = ttk.Label(bottom, text="", style="Muted.TLabel")
        self.src_info.pack(side="left")
        self.src_buttons = [
            ttk.Button(bottom, text="▶ Process selected", command=self.process_selected, style="Accent.TButton"),
            ttk.Button(bottom, text="Benchmark selected", command=self.benchmark_selected),
        ]
        for b in reversed(self.src_buttons):
            b.pack(side="right", padx=(6, 0))
        tree.bind("<<TreeviewSelect>>", lambda e: self.update_source_info())
        self.durations = {}
        self.probing = False

    # tasks tab --------------------------------------------------------------
    def build_tasks(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame")
        nb.add(f, text="Tasks")
        bar = ttk.Frame(f, style="Panel.TFrame", padding=(8, 6))
        bar.pack(fill="x")
        ttk.Button(bar, text="Expand running", command=self.expand_running).pack(side="left")
        ttk.Button(bar, text="Collapse all", command=self.collapse_all).pack(side="left", padx=6)
        self.task_info = ttk.Label(bar, text="", style="Muted.TLabel")
        self.task_info.pack(side="left", padx=10)
        cols = ("status", "time", "detail")
        tree = ttk.Treeview(f, columns=cols, show="tree headings")
        tree.heading("#0", text="Task")
        tree.heading("status", text="Status")
        tree.heading("time", text="Time")
        tree.heading("detail", text="Detail")
        tree.column("#0", width=430)
        tree.column("status", width=110, anchor="w")
        tree.column("time", width=110, anchor="e")
        tree.column("detail", width=520)
        for state, color in STATE_COLOR.items():
            tree.tag_configure(state, foreground=color)
        sb = ttk.Scrollbar(f, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        self.tree = tree

    def build_log(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame")
        nb.add(f, text="Log")
        self.log = self.text_widget(f, state="disabled")
        sb = ttk.Scrollbar(f, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True, padx=6, pady=6)

    # speakers tab ------------------------------------------------------------
    def build_speakers(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame")
        nb.add(f, text="Speakers")
        bar = ttk.Frame(f, style="Panel.TFrame", padding=(8, 6))
        bar.pack(fill="x")
        ttk.Label(bar, text="Workspace", style="Muted.TLabel").pack(side="left")
        self.workspace = ttk.Combobox(bar, width=42, state="readonly")
        self.workspace.pack(side="left", padx=6)
        self.workspace.bind("<<ComboboxSelected>>", lambda e: self.on_tab(force=True))
        ttk.Button(bar, text="Refresh", command=lambda: (self.refresh_workspaces(), self.on_tab(force=True))).pack(side="left")
        self.speaker_info = ttk.Label(bar, text="", style="Muted.TLabel")
        self.speaker_info.pack(side="left", padx=10)

        body = ttk.Frame(f, style="Panel.TFrame")
        body.pack(fill="both", expand=True)
        cols = ("name", "alias", "minutes", "obs", "samples", "files", "final", "dups")
        tree = ttk.Treeview(body, columns=cols, show="headings", selectmode="browse")
        for c, text, w in (("name", "Character name", 150), ("alias", "Alias →", 100), ("minutes", "Speaking", 80),
                           ("obs", "Observations", 90), ("samples", "Samples", 70), ("files", "Files", 60),
                           ("final", "Final", 50), ("dups", "Possible duplicates", 230)):
            tree.heading(c, text=text)
            tree.column(c, width=w, anchor="w")
        tree["show"] = "tree headings"
        tree.heading("#0", text="Speaker")
        tree.column("#0", width=120)
        tree.tag_configure("limited", foreground=AMBER)
        sb = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.bind("<<TreeviewSelect>>", lambda e: self.show_speaker())
        self.speakers = tree

        side = ttk.Frame(body, style="Panel.TFrame", padding=12, width=380)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        sb.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        self.sp_title = ttk.Label(side, text="Select a speaker", style="Big.TLabel")
        self.sp_title.pack(anchor="w")
        self.sp_meta = ttk.Label(side, text="", style="Muted.TLabel", wraplength=350, justify="left")
        self.sp_meta.pack(anchor="w", pady=(2, 10))
        ttk.Label(side, text="Character name", style="Muted.TLabel").pack(anchor="w")
        self.sp_name = ttk.Entry(side)
        self.sp_name.pack(fill="x")
        ttk.Label(side, text="Alias of (duplicate → preferred ID, empty = none)", style="Muted.TLabel").pack(anchor="w", pady=(8, 0))
        self.sp_alias = ttk.Entry(side)
        self.sp_alias.pack(fill="x")
        ttk.Button(side, text="Save name + alias", command=self.save_speaker, style="Accent.TButton").pack(fill="x", pady=8)
        ttk.Label(side, text="Samples (double-click to play)", style="Muted.TLabel").pack(anchor="w")
        self.sp_samples = tk.Listbox(side, bg=PANEL2, fg=FG, selectbackground="#263449", relief="flat",
                                     highlightthickness=0, font=("Consolas", 9), height=12)
        self.sp_samples.pack(fill="both", expand=True)
        self.sp_samples.bind("<Double-Button-1>", lambda e: self.play_selected())
        row = ttk.Frame(side, style="Panel.TFrame")
        row.pack(fill="x", pady=6)
        ttk.Button(row, text="▶ Play", command=self.play_selected).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="■ Stop", command=self.stop_sound).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row, text="Folder", command=self.open_speaker_folder).pack(side="left", fill="x", expand=True)

    # review tab --------------------------------------------------------------
    def build_review(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame")
        nb.add(f, text="Review")
        top = ttk.Frame(f, style="Panel.TFrame", padding=(8, 6))
        top.pack(fill="x")
        self.review_info = ttk.Label(top, text="", style="Muted.TLabel")
        self.review_info.pack(side="left")
        ttk.Button(top, text="Merge: alias B → A", command=self.merge_pair, style="Accent.TButton").pack(side="right")
        ttk.Button(top, text="▶ Play B", command=lambda: self.play_pair(1)).pack(side="right", padx=6)
        ttk.Button(top, text="▶ Play A", command=lambda: self.play_pair(0)).pack(side="right")
        pane = ttk.PanedWindow(f, orient="vertical")
        pane.pack(fill="both", expand=True)
        dup = ttk.Treeview(pane, columns=("a", "b", "sim"), show="headings", height=10)
        for c, t, w in (("a", "Speaker A", 160), ("b", "Speaker B", 160), ("sim", "Similarity", 100)):
            dup.heading(c, text=t)
            dup.column(c, width=w)
        unc = ttk.Treeview(pane, columns=("obs", "sid", "detail"), show="headings")
        for c, t, w in (("obs", "Uncertain observation (file/chunk/local label)", 330), ("sid", "Assigned", 120),
                        ("detail", "Evidence", 520)):
            unc.heading(c, text=t)
            unc.column(c, width=w)
        pane.add(dup, weight=1)
        pane.add(unc, weight=1)
        self.dups, self.uncertain = dup, unc

    # transcripts tab ---------------------------------------------------------
    def build_transcripts(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame")
        nb.add(f, text="Transcripts")
        bar = ttk.Frame(f, style="Panel.TFrame", padding=(8, 6))
        bar.pack(fill="x")
        self.tx_file = ttk.Combobox(bar, width=70, state="readonly")
        self.tx_file.pack(side="left")
        self.tx_file.bind("<<ComboboxSelected>>", lambda e: self.show_transcript())
        self.tx_cues = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Show audio cues", variable=self.tx_cues, command=self.show_transcript).pack(side="left", padx=10)
        ttk.Label(bar, text="Find", style="Muted.TLabel").pack(side="left", padx=(10, 4))
        self.tx_find = ttk.Entry(bar, width=24)
        self.tx_find.pack(side="left")
        self.tx_find.bind("<Return>", lambda e: self.find_text())
        self.tx_info = ttk.Label(bar, text="", style="Muted.TLabel")
        self.tx_info.pack(side="left", padx=10)
        self.tx = self.text_widget(f)
        self.tx.tag_configure("time", foreground=MUTED)
        self.tx.tag_configure("who", foreground=ACCENT)
        self.tx.tag_configure("cue", foreground=AMBER)
        self.tx.tag_configure("hit", background="#5a4a12")
        sb = ttk.Scrollbar(f, orient="vertical", command=self.tx.yview)
        self.tx.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tx.pack(fill="both", expand=True, padx=6, pady=6)

    # settings tab ------------------------------------------------------------
    def build_settings(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame")
        nb.add(f, text="Settings")
        bar = ttk.Frame(f, style="Panel.TFrame", padding=(8, 6))
        bar.pack(fill="x")
        ttk.Button(bar, text="Save config.yaml", command=self.save_config, style="Accent.TButton").pack(side="left")
        ttk.Button(bar, text="Reload", command=self.load_config).pack(side="left", padx=6)
        ttk.Button(bar, text="Open project folder", command=lambda: os.startfile(ROOT)).pack(side="right")
        ttk.Label(bar, text="Thresholds apply with Re-export. Chunking, diarization_step and samples_per_local are "
                            "fixed once a corpus run has started.", style="Muted.TLabel").pack(side="left", padx=10)
        self.cfg = self.text_widget(f, wrap="none")
        self.cfg.pack(fill="both", expand=True, padx=6, pady=6)
        self.load_config()

    # ------------------------------------------------------------------ process control
    def running_pid(self, status):
        import psutil

        if self.child and self.child.poll() is None:
            return self.child.pid
        if status and status.get("state") in ("running", "starting"):
            pid = status.get("pid")
            try:
                proc = psutil.Process(pid) if pid else None
                # After a reboot the recorded PID can belong to an unrelated process:
                # it must be a Python process that started before the run did.
                if (proc and proc.is_running() and "python" in proc.name().lower()
                        and proc.create_time() <= status.get("started", 0) + 2):
                    return pid
            except psutil.Error:
                pass
        return None

    def launch(self, args, label):
        if self.running_pid(read_status()):
            messagebox.showwarning("Busy", "A job is already running. Stop it first.")
            return
        clear_stop()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = local(f"logs/gui/{stamp}-{label}.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(log_path, "w", encoding="utf-8")
        self.child = subprocess.Popen([PYTHON, "-B", *args], cwd=ROOT, env=self.env, stdout=handle,
                                      stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        handle.close()
        self.child_log, self.log_pos = log_path, 0
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.insert("end", f"$ {' '.join(args)}\n", ())
        self.log.configure(state="disabled")
        self.tree_cache.clear()
        self.opened_running.clear()
        self.last_status_update = None
        self.tree.delete(*self.tree.get_children())
        self.nb.select(self.tab_index("Log" if label == "tests" else "Tasks"))

    def rate(self):
        """Processing hours per audio hour, from the last benchmark (None if never benchmarked)."""
        b = load_json("logs/benchmark.json", {})
        if b.get("estimated_corpus_wall_hours") and b.get("corpus_hours"):
            return b["estimated_corpus_wall_hours"] / b["corpus_hours"]
        return None

    def estimate(self, hours):
        r = self.rate()
        return f"roughly {fmt_seconds(hours * r * 3600)} on this machine" if r else "run a benchmark for a time estimate"

    def start_run(self):
        rows = self.source_rows()
        hours = sum(r["seconds"] or 0 for r in rows if r["chunks"] != "done") / 3600
        if not rows:
            messagebox.showinfo("No audio", "Add audio in the Sources tab first.")
            return
        if messagebox.askyesno(
            "Process all sources",
            f"Process all {len(rows)} source files ({hours:.1f} h not yet processed, {self.estimate(hours)})?"
            "\n\nYou can stop safely after any chunk and resume later.",
        ):
            self.launch(["src/main.py", "run"], "run")

    def finalize(self):
        if messagebox.askyesno("Finalize speaker IDs",
                               "Freeze every current speaker ID permanently?\n\nFinalized IDs are never renumbered; "
                               "later threshold changes only affect new observations."):
            self.launch(["src/main.py", "finalize"], "finalize")

    def benchmark(self):
        choice = self.bench_source.get()
        if choice.startswith("3 files"):
            self.launch(["src/main.py", "benchmark"], "benchmark")
        else:
            needle = re.sub(r"\(.*$", "", choice).replace("Full ", "").strip()[:40]
            self.launch(["src/main.py", "benchmark", "--source", needle, "--full"], "benchmark")

    def stop(self):
        if not self.running_pid(read_status()):
            return
        request_stop()
        self.message.configure(text="Stop requested — the current chunk finishes first.")

    def kill(self):
        import psutil

        pid = self.running_pid(read_status())
        if not pid:
            return
        if not messagebox.askyesno("Force stop", "Kill the running job now? The current chunk is redone on resume; "
                                                 "finished chunks are kept."):
            return
        try:
            parent = psutil.Process(pid)
            for p in parent.children(recursive=True) + [parent]:
                p.kill()
        except psutil.Error:
            pass

    # ------------------------------------------------------------------ periodic refresh
    def drain_ui(self):
        while not self.ui_queue.empty():
            try:
                self.ui_queue.get_nowait()()
            except Exception as exc:
                self.message.configure(text=f"GUI update error: {type(exc).__name__}: {exc}"[:180])

    def tick(self):
        # Each part is isolated so one failing panel cannot freeze the rest of the display.
        errors = []
        status = read_status()
        for part in (self.drain_ui, lambda: self.update_header(status), lambda: self.update_tree(status),
                     lambda: self.update_log(status)):
            try:
                part()
            except Exception as exc:  # keep the UI alive; show the problem
                errors.append(f"{type(exc).__name__}: {exc}")
        if errors:
            self.message.configure(text=f"GUI refresh error: {errors[0]}"[:180])
        self.after(1000, self.tick)

    def update_header(self, status):
        pid = self.running_pid(status)
        state = (status or {}).get("state", "idle")
        if state in ("running", "starting") and not pid:
            state = "interrupted"
        if not status:
            state = "idle"
        for key, b in self.buttons.items():
            busy = pid is not None
            b.state(["!disabled"] if (busy == (key in ("stop", "kill"))) else ["disabled"])
        for b in self.src_buttons:
            b.state(["disabled"] if pid else ["!disabled"])
        color = STATE_COLOR.get(state, MUTED)
        mode = (status or {}).get("mode", "")
        self.state_pill.configure(text=f" {state.upper()} {('· ' + mode) if mode else ''} ", fg=color)
        msg = (status or {}).get("error") or (status or {}).get("message", "")
        if state == "interrupted":
            msg = "Last run ended unexpectedly — press Resume to continue from the last finished chunk."
        if status and status.get("workspace"):
            msg = f"[{status['workspace']}] {msg}"
        self.message.configure(text=msg[:180])

        big, small, bar = self.cards["progress"]
        t = (status or {}).get("totals", {})
        if t.get("audio_pending"):
            frac = t.get("audio_done", 0) / t["audio_pending"]
            elapsed = (status["updated"] if not pid else time.time()) - status["started"]
            big.configure(text=f"{frac * 100:.1f} %")
            small.configure(text=f"chunk {t.get('done_chunks', 0)}/{t.get('pending', 0)} · elapsed {clock(elapsed)}")
            bar["value"] = frac * 1000
        else:
            big.configure(text="—" if not status else state)
            small.configure(text="")
            bar["value"] = 0
        big, small, _ = self.cards["speed"]
        if t.get("speed"):
            big.configure(text=f"{t['speed']:.1f}× realtime")
            small.configure(text=f"ETA {fmt_seconds(t.get('eta_seconds'))}" if pid else "last run")
        else:
            big.configure(text="—")
            small.configure(text="")
        m = self.metrics.values
        big, small, bar = self.cards["corpus"]
        c = m.get("corpus")
        if c:
            big.configure(text=f"{c['done']}/{c['chunks']} chunks")
            small.configure(text=f"{c['audio_done'] / 3600:.1f}/{c['audio_total'] / 3600:.1f} h · {c['files']} files · "
                                 f"{c['speakers']} speakers")
            bar["value"] = c["done"] / max(1, c["chunks"]) * 1000
        else:
            big.configure(text="not started")
            small.configure(text="no production run yet")
        big, small, _ = self.cards["cpu"]
        if "cpu" in m:
            big.configure(text=f"{m['cpu']:.0f} %")
            small.configure(text=f"RAM {m['ram'].used / 2**30:.1f}/{m['ram'].total / 2**30:.1f} GiB ({m['ram'].percent:.0f} %)")
        big, small, _ = self.cards["gpu"]
        g = m.get("gpu")
        if g and g[0] is not None:
            sm, top = (g[5], g[6]) if len(g) >= 7 else (None, None)
            # Busy but pinned at a low clock = laptop power cap; GPU stages then crawl.
            capped = bool(sm and top and g[0] >= 50 and sm < 0.3 * top)
            big.configure(text=f"{g[0]:.0f} %" + ("  CLOCK CAPPED" if capped else ""), foreground=RED if capped else FG)
            mhz = f" · {sm:.0f}/{top:.0f} MHz" if sm and top else ""
            small.configure(text=f"VRAM {g[1]:.0f}/{g[2]:.0f} MiB · {g[3]:.0f}°C · {g[4] or 0:.0f} W{mhz}")
        elif "cpu" in m:
            big.configure(text="n/a")

    def node(self, iid, parent, text, state, seconds=None, detail=""):
        values = (state, fmt_seconds(seconds) if seconds else "", detail)
        cached = self.tree_cache.get(iid)
        if cached is None:
            self.tree.insert(parent, "end", iid=iid, text=text, values=values, tags=(state,))
        elif cached != (text, values):
            self.tree.item(iid, text=text, values=values, tags=(state,))
        self.tree_cache[iid] = (text, values)

    def update_tree(self, status):
        if not status or status.get("updated") == self.last_status_update:
            return
        self.last_status_update = status.get("updated")
        pid = self.running_pid(status)
        files = status.get("files", {})
        t = status.get("totals", {})
        run_state = status.get("state", "idle")
        if run_state in ("running", "starting") and not pid:
            run_state = "interrupted"
        started = datetime.fromtimestamp(status["started"]).strftime("%Y-%m-%d %H:%M")
        self.node("run", "", f"Run · {status.get('mode')} · started {started}", run_state,
                  status["updated"] - status["started"], status.get("workspace") or "production project")
        if "p1" not in self.tree_cache:
            self.node("p1", "run", "Pass 1", "pending")
            self.node("p2", "run", "Pass 2", "pending")
            self.tree.item("run", open=True)
            self.tree.item("p1", open=True)
        chunk_total = sum(len(f["chunks"]) for f in files.values())
        chunk_done = 0
        p1_running = False
        for fid, entry in files.items():
            if f"f:{fid}" not in self.tree_cache:
                self.node(f"f:{fid}", "p1", fid, "pending")
            done_here = 0
            file_state = "pending"
            for idx, chunk in entry["chunks"].items():
                stages = chunk["stages"]
                states = [stages.get(s, {}).get("state", "pending") for s in STAGES]
                if "failed" in states:
                    cstate = "failed"
                elif "running" in states:
                    cstate = "running"
                elif all(s == "done" for s in states):
                    cstate = "done"
                elif "done" in states:
                    cstate = "partial"
                else:
                    cstate = "pending"
                if cstate == "running" and not pid:
                    cstate = "interrupted"
                done_here += cstate == "done"
                if cstate in ("running", "failed", "interrupted"):
                    file_state = cstate
                secs = sum(stages.get(s, {}).get("seconds", 0) for s in STAGES)
                a, b = chunk["span"]
                cid = f"c:{fid}:{idx}"
                self.node(cid, f"f:{fid}", f"Chunk {int(idx) + 1} · {clock(a)} – {clock(b)}", cstate, secs or None,
                          f"{(b - a) / 60:.1f} min of audio")
                if cstate == "running" and cid not in self.opened_running:
                    self.opened_running.add(cid)
                    self.tree.item(f"f:{fid}", open=True)
                    self.tree.item(cid, open=True)
                    self.tree.see(cid)
                for s in STAGES:
                    info = stages.get(s, {})
                    st = info.get("state", "pending")
                    if st == "running" and not pid:
                        st = "interrupted"
                    secs = info.get("seconds")
                    if st == "running" and "began" in info:
                        secs = time.time() - info["began"]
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
                    self.node(f"s:{fid}:{idx}:{s}", cid, STAGE_TEXT[s], st, secs, " · ".join(detail))
            chunk_done += done_here
            if done_here == len(entry["chunks"]):
                file_state = "done"
            elif file_state == "pending" and done_here:
                file_state = "partial"
            p1_running |= file_state == "running"
            self.node(f"f:{fid}", "p1", f"{fid} · {Path(entry['source']).stem[:70]}", file_state, None,
                      f"{done_here}/{len(entry['chunks'])} chunks")
        p1_state ="done" if chunk_total and chunk_done == chunk_total else ("running" if p1_running else
                                                                              ("partial" if chunk_done else "pending"))
        if p1_state == "running" and not pid:
            p1_state = "interrupted"
        self.node("p1", "run", "Pass 1 · local analysis per chunk", p1_state, None,
                  f"{chunk_done}/{chunk_total} chunks · {t.get('audio_done', 0) / 3600:.2f} h processed this run")
        p2 = status.get("pass2", {})
        p2_states = [p2.get(n, {}).get("state", "pending") for n in PASS2]
        p2_state = ("done" if all(s == "done" for s in p2_states) else "running" if "running" in p2_states
                    else "failed" if "failed" in p2_states else "partial" if "done" in p2_states else "pending")
        if p2_state == "running" and not pid:
            p2_state = "interrupted"
        self.node("p2", "run", "Pass 2 · global speakers + export", p2_state, None,
                  "uses stored model outputs only")
        if "p2" not in self.opened_running:
            self.opened_running.add("p2")
            self.tree.item("p2", open=True)
        for n in PASS2:
            info = p2.get(n, {})
            st = info.get("state", "pending")
            secs = info.get("seconds") or (time.time() - info["began"] if st == "running" and "began" in info else None)
            self.node(f"p2:{n}", "p2", PASS2_TEXT[n], st, secs, info.get("detail", ""))
        self.task_info.configure(text=f"{chunk_done}/{chunk_total} chunks complete in this run's view")

    def expand_running(self):
        for iid, (text, values) in self.tree_cache.items():
            if isinstance(values, tuple) and values and values[0] in ("running", "failed", "interrupted"):
                parent = self.tree.parent(iid)
                while parent:
                    self.tree.item(parent, open=True)
                    parent = self.tree.parent(parent)
                self.tree.see(iid)

    def collapse_all(self):
        for iid in self.tree_cache:
            if iid.startswith(("f:", "c:")):
                self.tree.item(iid, open=False)

    def update_log(self, status):
        if self.child_log and self.child_log.exists():
            with open(self.child_log, "r", encoding="utf-8", errors="replace") as f:
                f.seek(self.log_pos)
                new = f.read()
                self.log_pos = f.tell()
            if new:
                lines = [ln for ln in new.splitlines(True) if "Warning" not in ln and not ln.startswith("  warnings.warn")]
                self.append_log("".join(lines))
            if self.child and self.child.poll() is not None and self.child.returncode is not None:
                code = self.child.returncode
                self.child = None
                self.append_log(f"\n[process exited with code {code}]\n")
                self.on_tab(force=True)
        elif status and not self.child_log:
            events = status.get("events", [])
            text = "\n".join(events[-300:])
            if getattr(self, "_events_text", None) != text:
                self._events_text = text
                self.log.configure(state="normal")
                self.log.delete("1.0", "end")
                self.log.insert("end", text)
                self.log.see("end")
                self.log.configure(state="disabled")

    def append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        if int(self.log.index("end-1c").split(".")[0]) > 5000:
            self.log.delete("1.0", "1000.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    # ------------------------------------------------------------------ sources
    def config(self):
        import yaml

        return yaml.safe_load(local("config.yaml").read_text(encoding="utf-8")) or {}

    def set_input_files(self, files):
        """Rewrite only the input_files line of config.yaml (comments are kept)."""
        import yaml

        from main import validate_cfg

        text = local("config.yaml").read_text(encoding="utf-8")
        line = "input_files: " + json.dumps(files, ensure_ascii=False)
        if re.search(r"(?m)^input_files:.*$", text):
            text = re.sub(r"(?m)^input_files:.*$", lambda m: line, text, count=1)
        else:
            text = text.rstrip("\n") + "\n" + line + "\n"
        validate_cfg(yaml.safe_load(text))
        with atomic("config.yaml") as tmp:
            tmp.write_text(text, encoding="utf-8")
        self.load_config()

    def source_rows(self):
        from main import extensions

        cfg = self.config()
        allowed = extensions(cfg)
        rows, seen = [], set()

        def add(rel, where):
            rel = rel.replace("\\", "/")
            if rel in seen:
                return
            seen.add(rel)
            rows.append({"path": rel, "where": where, "seconds": self.durations.get(rel), "chunks": None})

        for d in cfg.get("input_dirs") or []:
            try:
                folder = local(d)
            except ValueError:
                continue
            if folder.is_dir():
                for p in sorted(folder.iterdir()):
                    if p.is_file() and p.suffix.lower() in allowed:
                        add(str(p.relative_to(ROOT)), f"folder {d}/")
        for entry in cfg.get("input_files") or []:
            add(entry, "file list")
        corpus = (self.metrics.values.get("corpus") or self.metrics.corpus() or {})
        per_file = corpus.get("per_file", {})
        for rel in per_file:
            add(rel, "registered")
        for r in rows:
            fid, done, total = per_file.get(r["path"], (None, 0, 0))
            r["fid"] = fid
            r["chunks"] = "new" if fid is None else ("done" if total and done == total else f"{done}/{total} chunks")
            r["exists"] = local(r["path"]).is_file() if not r["path"].startswith("..") else False
        return rows

    def load_sources(self, probe=False):
        rows = self.source_rows()
        selected = set(self.src_tree.selection())
        self.src_tree.delete(*self.src_tree.get_children())
        rate = self.rate()
        for r in rows:
            state = ("failed" if not r["exists"] else "done" if r["chunks"] == "done"
                     else "partial" if r["fid"] and not r["chunks"].startswith("0/") else "pending")
            secs = r["seconds"]
            eta = fmt_seconds(secs * rate) if (secs and rate and r["chunks"] != "done") else ""
            self.src_tree.insert("", "end", iid=r["path"], text=r["path"], tags=(state,), values=(
                r["where"], Path(r["path"]).suffix.lstrip(".").upper(), fmt_seconds(secs) if secs else "…",
                r["fid"] or "", ("missing!" if not r["exists"] else r["chunks"]), eta))
        for iid in selected:
            if self.src_tree.exists(iid):
                self.src_tree.selection_add(iid)
        self.update_source_info()
        missing = [r["path"] for r in rows if r["exists"] and r["path"] not in self.durations]
        if missing and not self.probing:
            self.probing = True
            threading.Thread(target=self.probe, args=(missing,), daemon=True).start()

    def probe(self, paths):
        from audio import duration

        for p in paths:
            try:
                self.durations[p] = duration(p)
            except Exception:
                self.durations[p] = None
        self.probing = False
        self.ui_queue.put(self.load_sources)

    def update_source_info(self):
        rows = {r["path"]: r for r in self.source_rows()}
        sel = [rows[i] for i in self.src_tree.selection() if i in rows]
        pool = sel or list(rows.values())
        hours = sum(r["seconds"] or 0 for r in pool) / 3600
        todo = sum(r["seconds"] or 0 for r in pool if r["chunks"] != "done") / 3600
        what = f"{len(sel)} selected" if sel else f"{len(rows)} files"
        self.src_info.configure(text=f"{what} · {hours:.1f} h audio · {todo:.1f} h to process · {self.estimate(todo)}")

    def add_files(self):
        from main import extensions

        pattern = " ".join("*" + e for e in sorted(extensions(self.config())))
        paths = filedialog.askopenfilenames(title="Choose audio or video files",
                                            filetypes=[("Audio / video", pattern), ("All files", "*.*")])
        if paths:
            self.add_paths([Path(p) for p in paths])

    def add_folder(self):
        folder = filedialog.askdirectory(title="Choose a folder with audio files")
        if folder:
            self.add_paths([Path(folder)])

    def add_path(self):
        text = self.path_entry.get().strip().strip('"')
        if not text:
            return
        path = Path(text)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            messagebox.showerror("Not found", f"No such file or folder:\n{path}")
            return
        self.path_entry.delete(0, "end")
        self.add_paths([path])

    def add_paths(self, paths):
        """Files inside the project are listed in place; files elsewhere are copied into input_audio/."""
        from main import RESERVED, extensions

        allowed = extensions(self.config())
        files = []
        for p in paths:
            if p.is_dir():
                files += [q for q in sorted(p.iterdir()) if q.is_file() and q.suffix.lower() in allowed]
            elif p.suffix.lower() in allowed:
                files.append(p)
            else:
                messagebox.showwarning("Unsupported", f"{p.name}: extension not in audio_extensions (Settings).")
        if not files:
            return
        inside, outside = [], []
        for p in files:
            try:
                rel = p.resolve().relative_to(ROOT)
                if rel.parts[0].lower() in RESERVED or rel.parts[0].startswith("."):
                    messagebox.showwarning("Not allowed", f"{rel}: managed project folder; choose another file.")
                    continue
                inside.append(str(rel).replace("\\", "/"))
            except ValueError:
                outside.append(p)
        if inside:
            cfg = self.config()
            dirs = [str(d).strip("/").lower() for d in cfg.get("input_dirs") or []]
            listed = list(cfg.get("input_files") or [])
            for rel in inside:
                parent = str(Path(rel).parent).replace("\\", "/").lower()
                if parent not in dirs and rel not in listed:
                    listed.append(rel)
            try:
                self.set_input_files(listed)
            except Exception as exc:
                messagebox.showerror("Could not add", str(exc))
        if outside:
            size = sum(p.stat().st_size for p in outside) / 2**30
            if messagebox.askyesno(
                "Copy into project",
                f"{len(outside)} file(s) ({size:.2f} GB) are outside the project folder.\n\n"
                "The pipeline only works on files inside the project, so they will be COPIED into input_audio/. "
                "The originals are only read, never changed.\n\nCopy now?",
            ):
                threading.Thread(target=self.copy_in, args=(outside,), daemon=True).start()
        self.load_sources()

    def copy_in(self, paths):
        target_dir = local("input_audio")
        target_dir.mkdir(exist_ok=True)
        for n, src in enumerate(paths, 1):
            name = re.sub(r'[<>:"/\\|?*]', "_", src.name).rstrip(" .")
            dest = target_dir / name
            stem, k = dest.stem, 1
            while dest.exists():
                dest = target_dir / f"{stem} ({k}){dest.suffix}"
                k += 1
            dest = local(dest)
            total, copied = src.stat().st_size, 0
            with atomic(dest) as tmp, open(src, "rb") as fin, open(tmp, "wb") as fout:
                while chunk := fin.read(8 << 20):
                    fout.write(chunk)
                    copied += len(chunk)
                    msg = f"Copying {n}/{len(paths)} {src.name}: {copied / max(total, 1) * 100:.0f} %"
                    self.ui_queue.put(lambda m=msg: self.src_info.configure(text=m))
        self.ui_queue.put(self.load_sources)

    def remove_sources(self):
        sel = list(self.src_tree.selection())
        if not sel:
            return
        cfg = self.config()
        listed = list(cfg.get("input_files") or [])
        removable = [s for s in sel if s in listed]
        other = [s for s in sel if s not in listed]
        if removable:
            self.set_input_files([x for x in listed if x not in removable])
        if other:
            messagebox.showinfo(
                "Not removed",
                "These come from an input folder or are already registered, so they stay part of the project:\n\n"
                + "\n".join(other[:8]) + "\n\nNo audio file is ever deleted by this tool.",
            )
        self.load_sources()

    def selected_sources(self):
        rows = {r["path"]: r for r in self.source_rows()}
        sel = [rows[i] for i in self.src_tree.selection() if i in rows]
        if not sel:
            messagebox.showinfo("Select files", "Select one or more files in the list first.")
            return []
        bad = [r["path"] for r in sel if not r["exists"]]
        if bad:
            messagebox.showerror("Missing", "Missing on disk:\n" + "\n".join(bad))
            return []
        return sel

    def process_selected(self):
        sel = self.selected_sources()
        if not sel:
            return
        todo = sum(r["seconds"] or 0 for r in sel if r["chunks"] != "done") / 3600
        if messagebox.askyesno("Process selected",
                               f"Process {len(sel)} file(s) ({todo:.1f} h to do, {self.estimate(todo)})?\n\n"
                               "Speaker IDs are shared with everything processed before."):
            self.launch(["src/main.py", "run", "--files", *[r["path"] for r in sel]], "run")

    def benchmark_selected(self):
        sel = self.selected_sources()
        if len(sel) != 1:
            if sel:
                messagebox.showinfo("Benchmark", "Select exactly one file to benchmark it in full.")
            return
        self.launch(["src/main.py", "benchmark", "--files", sel[0]["path"], "--full"], "benchmark")

    # ------------------------------------------------------------------ workspace data
    def refresh_workspaces(self):
        options = ["Production project"]
        temp = local("temp")
        if temp.is_dir():
            options += [f"Benchmark · {p.name}" for p in sorted(temp.glob("benchmark-*"), reverse=True)]
        current = self.workspace.get()
        self.workspace["values"] = options
        self.workspace.set(current if current in options else options[0])

    def base(self):
        w = self.workspace.get()
        if w.startswith("Benchmark · "):
            return "temp/" + w.split(" · ", 1)[1] + "/"
        return ""

    def on_tab(self, force=False):
        tab = self.nb.tab(self.nb.select(), "text")
        if tab == "Sources":
            self.load_sources()
        elif tab == "Speakers":
            self.load_speakers()
        elif tab == "Review":
            self.load_review()
        elif tab == "Transcripts":
            self.load_transcript_list()

    def mappings(self):
        base = self.base()
        return (load_json(base + "mappings/speaker_names.json", {}),
                load_json(base + "mappings/speaker_aliases.json", {}))

    def load_speakers(self):
        base = self.base()
        names, aliases = self.mappings()
        tree = self.speakers
        selected = tree.selection()
        tree.delete(*tree.get_children())
        folder = local(base + "speaker_bank")
        self.meta = {}
        if folder.is_dir():
            for d in sorted(folder.iterdir()):
                meta = load_json(str(d.relative_to(ROOT)) + "/metadata.json", None)
                if not meta:
                    continue
                sid = meta["speaker_id"]
                self.meta[sid] = (meta, d)
                dups = ", ".join(f"{k} ({v:.2f})" for k, v in list(meta.get("potential_duplicates", {}).items())[:3])
                tree.insert("", "end", iid=sid, text=sid, values=(
                    names.get(sid) or "", aliases.get(sid) or "", fmt_seconds(meta["speaking_seconds"]),
                    meta.get("observations", ""), len(meta["samples"]), len(meta.get("seconds_by_file", {})),
                    "yes" if meta.get("finalized") else "", dups),
                    tags=("limited",) if meta.get("limited_evidence") else ())
        named = sum(1 for v in names.values() if v)
        self.speaker_info.configure(text=f"{len(self.meta)} speakers · {named} named · {len(aliases)} aliases · "
                                         f"amber = fewer than 10 samples")
        if selected and tree.exists(selected[0]):
            tree.selection_set(selected[0])

    def show_speaker(self):
        sel = self.speakers.selection()
        if not sel:
            return
        sid = sel[0]
        meta, folder = self.meta[sid]
        names, aliases = self.mappings()
        self.sp_title.configure(text=sid)
        files = ", ".join(f"{k} {v / 60:.1f} min" for k, v in meta.get("seconds_by_file", {}).items())
        self.sp_meta.configure(text=f"Speaking {fmt_seconds(meta['speaking_seconds'])} · {meta.get('observations')} "
                                    f"observations · {'finalized' if meta.get('finalized') else 'provisional'}\n{files}")
        self.sp_name.delete(0, "end")
        self.sp_name.insert(0, names.get(sid) or "")
        self.sp_alias.delete(0, "end")
        self.sp_alias.insert(0, aliases.get(sid) or "")
        self.sp_samples.delete(0, "end")
        for s in meta["samples"]:
            self.sp_samples.insert("end", f"{s['file']}  {s['file_id']}  {clock(s['start'])}  "
                                          f"{s['end'] - s['start']:.1f}s{'  (joined)' if s.get('concatenated') else ''}")

    def save_speaker(self):
        sel = self.speakers.selection()
        if not sel:
            return
        sid = sel[0]
        base = self.base()
        names, aliases = self.mappings()
        name = self.sp_name.get().strip() or None
        alias = self.sp_alias.get().strip() or None
        if alias and (not re.fullmatch(r"speaker-\d{4,}", alias) or alias == sid):
            messagebox.showerror("Alias", "Alias must be another ID like speaker-0001.")
            return
        trial = dict(aliases)
        if alias:
            trial[sid] = alias
        else:
            trial.pop(sid, None)
        try:
            for k in trial:
                resolve(k, trial)
        except ValueError as exc:
            messagebox.showerror("Alias", str(exc))
            return
        if self.running_pid(read_status()) and (read_status() or {}).get("pass2", {}).get("labels", {}).get("state") == "running":
            messagebox.showwarning("Busy", "Export is writing the name file right now. Try again in a moment.")
            return
        names[sid] = name
        self.write_mapping(base + "mappings/speaker_names.json", names)
        self.write_mapping(base + "mappings/speaker_aliases.json", trial)
        self.load_speakers()
        self.speakers.selection_set(sid)

    @staticmethod
    def write_mapping(path, data):
        local(path).parent.mkdir(parents=True, exist_ok=True)
        with atomic(path) as tmp:
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def play(self, path):
        import winsound

        path = local(path)
        if path.is_file():
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)

    def stop_sound(self):
        import winsound

        winsound.PlaySound(None, 0)

    def play_selected(self):
        sel = self.speakers.selection()
        pick = self.sp_samples.curselection()
        if not sel:
            return
        meta, folder = self.meta[sel[0]]
        idx = pick[0] if pick else 0
        if meta["samples"]:
            self.play(str(folder.relative_to(ROOT)) + "/" + meta["samples"][idx]["file"])

    def open_speaker_folder(self):
        sel = self.speakers.selection()
        if sel:
            os.startfile(self.meta[sel[0]][1])

    # review --------------------------------------------------------------------
    def load_review(self):
        base = self.base()
        report = load_json(base + "outputs/review/speaker_review.json", None)
        names, _ = self.mappings()
        self.dups.delete(*self.dups.get_children())
        self.uncertain.delete(*self.uncertain.get_children())
        if not report:
            self.review_info.configure(text="No review report yet (created by pass 2).")
            return

        def label(sid):
            return f"{sid} {('· ' + names[sid]) if names.get(sid) else ''}"

        for d in report["potential_duplicates"]:
            self.dups.insert("", "end", values=(label(d["a"]), label(d["b"]), f"{d['similarity']:.3f}"))
        for u in report["uncertain_observations"]:
            if u.get("weak_evidence"):
                detail = f"single excerpt · best {u['best_similarity']:.3f} vs second {u['second_similarity']:.3f}"
            else:
                own = u.get("own_similarity")
                detail = (f"own group {own:.3f} · " if own is not None else "alone in its group · ") + \
                         f"closest other {u['closest_other']} {u['other_similarity']:.3f}"
            self.uncertain.insert("", "end", values=(u["observation"], u["speaker_id"], detail))
        self.review_info.configure(text=f"{report['speaker_count']} speakers · {len(report['potential_duplicates'])} "
                                        f"possible duplicate pairs · {len(report['uncertain_observations'])} uncertain · "
                                        f"{len(report.get('observations_without_embedding', []))} without embedding")

    def pair(self):
        sel = self.dups.selection()
        if not sel:
            return None
        a, b, _ = self.dups.item(sel[0], "values")
        return a.split()[0], b.split()[0]

    def play_pair(self, which):
        p = self.pair()
        if not p:
            return
        sid = p[which]
        folder = self.base() + "speaker_bank/" + sid
        meta = load_json(folder + "/metadata.json", None)
        if meta and meta["samples"]:
            self.play(folder + "/" + meta["samples"][0]["file"])

    def merge_pair(self):
        p = self.pair()
        if not p:
            return
        a, b = p
        if not messagebox.askyesno("Merge", f"Mark {b} as a duplicate of {a}?\n\nThis only adds an alias "
                                            f"({b} → {a}); transcripts are not rewritten."):
            return
        names, aliases = self.mappings()
        trial = dict(aliases, **{b: a})
        try:
            for k in trial:
                resolve(k, trial)
        except ValueError as exc:
            messagebox.showerror("Alias", str(exc))
            return
        self.write_mapping(self.base() + "mappings/speaker_aliases.json", trial)
        self.review_info.configure(text=f"Alias saved: {b} → {a}")

    # transcripts -----------------------------------------------------------------
    def load_transcript_list(self):
        folder = local(self.base() + "outputs/combined")
        items = []
        if folder.is_dir():
            for p in sorted(folder.glob("audio-*.json")):
                try:
                    with open(p, encoding="utf-8") as f:
                        head = f.read(600)
                    m = re.search(r'"source":\s*"([^"]+)"', head)
                    src = Path(m.group(1).replace("\\\\", "/")).stem if m else ""
                except OSError:
                    src = ""
                items.append(f"{p.stem} · {src}")
        current = self.tx_file.get()
        self.tx_file["values"] = items
        if items and current not in items:
            self.tx_file.current(0)
            self.show_transcript()

    def show_transcript(self):
        choice = self.tx_file.get()
        if not choice:
            return
        fid = choice.split(" · ")[0]
        data = load_json(self.base() + f"outputs/combined/{fid}.json", None)
        if not data:
            return
        names, aliases = self.mappings()
        rows = [(r["start"], 0, r) for r in data["dialogue"]]
        if self.tx_cues.get():
            rows += [(c["start"], 1, c) for c in data["audio_cues"] if c["event"] not in ("Speech",)]
        rows.sort(key=lambda r: (r[0], r[1]))
        self.tx.configure(state="normal")
        self.tx.delete("1.0", "end")
        for start, kind, r in rows:
            self.tx.insert("end", f"[{clock(start)}] ", "time")
            if kind == 0:
                sid = r["speaker_id"]
                who = "unknown"
                if sid:
                    try:
                        canonical = resolve(sid, aliases)
                    except ValueError:
                        canonical = sid
                    who = names.get(canonical) or canonical
                    if canonical != sid:
                        who += f" ({sid})"
                self.tx.insert("end", f"{who}: ", "who")
                self.tx.insert("end", r["text"] + "\n")
            else:
                self.tx.insert("end", f"♪ {r['event']} until {clock(r['end'])} ({r['score']:.2f})\n", "cue")
        self.tx.configure(state="disabled")
        speakers = len({r["speaker_id"] for r in data["dialogue"]})
        self.tx_info.configure(text=f"{len(data['dialogue'])} lines · {speakers} voices · {len(data['audio_cues'])} cues")

    def find_text(self):
        needle = self.tx_find.get().strip()
        self.tx.tag_remove("hit", "1.0", "end")
        if not needle:
            return
        pos, first, count = "1.0", None, 0
        while True:
            pos = self.tx.search(needle, pos, stopindex="end", nocase=True)
            if not pos:
                break
            end = f"{pos}+{len(needle)}c"
            self.tx.tag_add("hit", pos, end)
            first = first or pos
            count += 1
            pos = end
        if first:
            self.tx.see(first)
        self.tx_info.configure(text=f"{count} matches")

    # settings --------------------------------------------------------------------
    def load_config(self):
        self.cfg.delete("1.0", "end")
        self.cfg.insert("1.0", local("config.yaml").read_text(encoding="utf-8"))

    def save_config(self):
        import yaml

        from main import validate_cfg

        text = self.cfg.get("1.0", "end-1c")
        try:
            validate_cfg(yaml.safe_load(text))
        except Exception as exc:
            messagebox.showerror("Invalid config", f"{type(exc).__name__}: {exc}")
            return
        with atomic("config.yaml") as tmp:
            tmp.write_text(text, encoding="utf-8")
        messagebox.showinfo("Saved", "config.yaml saved. Use Re-export to apply new thresholds.")


if __name__ == "__main__":
    App().mainloop()
