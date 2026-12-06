"""Minimal dark control room for the long-form audio analysis pipeline (Tkinter, fully offline).

Launch with Launch-GUI.bat. Everything stays inside the project folder:
- monitors the live task tree written by the pipeline (logs/status.json),
- starts / stops / resumes runs, exports, previews, finalizes, benchmarks and tests,
- edits speaker names and aliases, plays bank samples, shows review lists,
  transcripts with resolved names, and config.yaml.
"""

import atexit
import re
import subprocess
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

# gui_common first: it moves the working directory to the project root.
from gui_common import (
    ACCENT, BG, FG, LINE, MUTED, PANEL, PANEL2, PASS2_TEXT, PYTHON, RED, ROOT, STAGE_TEXT, STATE_COLOR,
    Metrics, clock, environment, fmt_seconds, live, load_json, rollup, stage_detail,
)
from common import NO_WINDOW, local  # noqa: I001
from status import PASS2, STAGES, clear_stop, read_status, request_stop
from gui_sources import SourcesTab
from gui_speakers import SpeakersTab
from gui_transcripts import TranscriptsTab


class App(SourcesTab, SpeakersTab, TranscriptsTab, tk.Tk):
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
        self.tick_id = self.after(300, self.tick)
        self.protocol("WM_DELETE_WINDOW", self.close)
        atexit.register(self.metrics.close)  # also stop nvidia-smi if the window is not closed normally

    def close(self):
        self.metrics.close()
        self.destroy()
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


    # sources tab ------------------------------------------------------------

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

    # review tab --------------------------------------------------------------

    # transcripts tab ---------------------------------------------------------

    # settings tab ------------------------------------------------------------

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
        with open(log_path, "w", encoding="utf-8") as handle:
            self.child = subprocess.Popen([PYTHON, "-B", *args], cwd=ROOT, env=self.env, stdout=handle,
                                          stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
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
        self.after_cancel(self.tick_id)  # switch to fast refresh now, not after the idle interval
        self.tick_id = self.after(200, self.tick)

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
        self.metrics.visible = self.state() != "iconic"
        # 1 s while a job runs or background work reports in, 3 s when idle.
        busy = (self.child is not None or (status or {}).get("state") in ("running", "starting")
                or self.probing or not self.ui_queue.empty())
        self.tick_id = self.after(1000 if busy else 3000, self.tick)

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
                cstate = live(rollup([stages.get(s, {}).get("state", "pending") for s in STAGES]), pid)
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
                    st = live(info.get("state", "pending"), pid)
                    secs = time.time() - info["began"] if st == "running" and "began" in info else info.get("seconds")
                    self.node(f"s:{fid}:{idx}:{s}", cid, STAGE_TEXT[s], st, secs, stage_detail(info))
            chunk_done += done_here
            if done_here == len(entry["chunks"]):
                file_state = "done"
            elif file_state == "pending" and done_here:
                file_state = "partial"
            p1_running |= file_state == "running"
            self.node(f"f:{fid}", "p1", f"{fid} · {Path(entry['source']).stem[:70]}", file_state, None,
                      f"{done_here}/{len(entry['chunks'])} chunks")
        p1_state = "done" if chunk_total and chunk_done == chunk_total else ("running" if p1_running else
                                                                               ("partial" if chunk_done else "pending"))
        p1_state = live(p1_state, pid)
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
        for iid, (_, values) in self.tree_cache.items():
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
                self.on_tab()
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















    # ------------------------------------------------------------------ workspace data


    def on_tab(self):
        tab = self.nb.tab(self.nb.select(), "text")
        if tab == "Sources":
            self.load_sources()
        elif tab == "Speakers":
            self.load_speakers()
        elif tab == "Review":
            self.load_review()
        elif tab == "Transcripts":
            self.load_transcript_list()










    # review --------------------------------------------------------------------




    # transcripts -----------------------------------------------------------------



    # settings --------------------------------------------------------------------



if __name__ == "__main__":
    App().mainloop()
