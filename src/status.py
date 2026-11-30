"""Live task status for monitoring (read by the GUI).

The pipeline writes `logs/status.json` atomically whenever a task changes state:
run -> pass 1 -> file -> chunk -> stage (decode, cue, diar, asr, embedding), and
pass 2 -> its steps. A stop request is a flag file the pipeline checks between chunks.
"""

import json
import os
import threading
import time
from datetime import datetime

from common import atomic, local, read_json

STATUS = "logs/status.json"
STOP_FLAG = "temp/stop.request"
STAGES = ("decode", "cue", "diar", "asr", "embedding")
PASS2 = ("collect", "match", "bank", "labels", "review", "export")


def stop_requested():
    return local(STOP_FLAG).exists()


def request_stop():
    local(STOP_FLAG).parent.mkdir(parents=True, exist_ok=True)
    local(STOP_FLAG).write_text("stop", encoding="utf-8")


def clear_stop():
    local(STOP_FLAG).unlink(missing_ok=True)


def read_status():
    try:
        return read_json(STATUS)
    except (OSError, ValueError):
        return None


class Status:
    def __init__(self, mode, workspace=""):
        self.lock = threading.Lock()
        self.last_write = 0.0
        self.data = {
            "pid": os.getpid(),
            "mode": mode,
            "workspace": workspace,
            "state": "starting",
            "started": time.time(),
            "updated": time.time(),
            "message": "",
            "error": None,
            "totals": {},
            "files": {},
            "pass2": {name: {"state": "pending"} for name in PASS2},
            "events": [],
        }
        self.flush(force=True)

    # -- general -----------------------------------------------------------------
    def log(self, message):
        message = message.rstrip()
        if not message:
            return
        with self.lock:
            stamp = datetime.now().strftime("%H:%M:%S")
            self.data["events"] = (self.data["events"] + [f"{stamp}  {message}"])[-400:]
            self.data["message"] = message
        self.flush()

    def set(self, **fields):
        with self.lock:
            self.data.update(fields)
        self.flush(force=True)

    def totals(self, **fields):
        with self.lock:
            self.data["totals"].update(fields)
        self.flush()

    # -- pass 1 ------------------------------------------------------------------
    def register(self, files, done):
        """files: {fid: jobs}; done(job, stage) -> bool from the stage ledger."""
        with self.lock:
            for fid, jobs in files.items():
                entry = {"source": jobs[0]["source"], "chunks": {}}
                for job in jobs:
                    stages = {}
                    for stage in STAGES:
                        key = "cue" if stage == "decode" else stage
                        finished = done(job, key) if stage != "decode" else all(
                            done(job, s) for s in ("diar", "asr", "embedding", "cue")
                        )
                        stages[stage] = {"state": "done" if finished else "pending"}
                    entry["chunks"][str(job["index"])] = {"span": list(job["span"][:2]), "stages": stages}
                self.data["files"][fid] = entry
        self.flush(force=True)

    def stage(self, fid, index, stage, state, **detail):
        with self.lock:
            chunk = self.data["files"].get(fid, {}).get("chunks", {}).get(str(index))
            if chunk is None:
                return
            entry = chunk["stages"].setdefault(stage, {})
            now = time.time()
            if state == "running":
                entry["began"] = now
            elif "began" in entry and state in ("done", "failed"):
                entry["seconds"] = round(now - entry.pop("began"), 2)
            entry["state"] = state
            entry.update({k: (round(v, 2) if isinstance(v, float) else v) for k, v in detail.items()})
        self.flush(force=True)

    # -- pass 2 ------------------------------------------------------------------
    def step(self, name, state, detail=None):
        with self.lock:
            entry = self.data["pass2"].setdefault(name, {})
            now = time.time()
            if state == "running":
                entry["began"] = now
            elif "began" in entry and state in ("done", "failed"):
                entry["seconds"] = round(now - entry.pop("began"), 2)
            entry["state"] = state
            if detail is not None:
                entry["detail"] = detail
        self.flush(force=True)

    # -- persistence -------------------------------------------------------------
    def flush(self, force=False):
        now = time.time()
        if not force and now - self.last_write < 0.5:
            return
        with self.lock:
            self.data["updated"] = now
            text = json.dumps(self.data, ensure_ascii=False)
            self.last_write = now
        try:
            with atomic(STATUS) as tmp:
                tmp.write_text(text, encoding="utf-8")
        except OSError:
            pass  # the GUI may be reading; the next update retries
