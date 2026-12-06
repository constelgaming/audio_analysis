"""Transcripts and Settings tabs: combined dialogue viewer, config editor."""

import os
import re
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from common import atomic, local
from gui_common import ACCENT, AMBER, MUTED, ROOT, clock, load_json
from labels import resolve


class TranscriptsTab:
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
