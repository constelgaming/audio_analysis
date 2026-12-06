"""Sources tab: input files, durations, adding and processing sources."""

import json
import re
import threading
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from common import atomic, local
from gui_common import ROOT, STATE_COLOR, fmt_seconds


class SourcesTab:
    def sources(self):
        from main import extensions

        cfg = self.config()
        allowed = extensions(cfg)
        names = []
        for folder in cfg.get("input_dirs") or []:
            if local(folder).is_dir():
                names += [p.name for p in sorted(local(folder).iterdir())
                          if p.is_file() and p.suffix.lower() in allowed]
        return names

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
        self.src_rows = []
        self.probing = False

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
        if probe and not self.probing:
            self.durations.clear()  # Refresh re-reads lengths of files changed on disk
        rows = self.src_rows = self.source_rows()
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
        # Rows from the last load_sources; clicking a row should not re-read config and folders.
        rows = {r["path"]: r for r in self.src_rows}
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
