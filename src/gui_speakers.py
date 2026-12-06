"""Speakers and Review tabs: names, aliases, samples, duplicate review."""

import json
import os
import re
import tkinter as tk
from tkinter import messagebox, ttk

from common import atomic, local
from gui_common import AMBER, FG, PANEL2, ROOT, clock, fmt_seconds, load_json
from labels import resolve
from status import read_status


class SpeakersTab:
    def build_speakers(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame")
        nb.add(f, text="Speakers")
        bar = ttk.Frame(f, style="Panel.TFrame", padding=(8, 6))
        bar.pack(fill="x")
        ttk.Label(bar, text="Workspace", style="Muted.TLabel").pack(side="left")
        self.workspace = ttk.Combobox(bar, width=42, state="readonly")
        self.workspace.pack(side="left", padx=6)
        self.workspace.bind("<<ComboboxSelected>>", lambda e: self.on_tab())
        ttk.Button(bar, text="Refresh", command=lambda: (self.refresh_workspaces(), self.on_tab())).pack(side="left")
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
