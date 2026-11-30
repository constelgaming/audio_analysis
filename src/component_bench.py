"""Measure installed components independently of gated models."""

import argparse
import json
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

from audio import decode, duration
from common import local, offline, read_json, write_json
from main import inputs, validate_cfg, worker


def run(components):
    cfg = yaml.safe_load(local("config.yaml").read_text(encoding="utf-8-sig"))
    validate_cfg(cfg)
    sources = inputs(cfg)
    durations = {str(p.relative_to(local("."))): duration(p) for p in sources}
    count = min(cfg["benchmark_files"], len(sources))
    stages = components.split(",")
    if any(s not in ("cue", "asr", "embedding") for s in stages):
        raise ValueError("Choose cue, asr, embedding")
    trials = []
    for index in range(count):
        path = sources[round(index * (len(sources) - 1) / max(count - 1, 1))]
        source = str(path.relative_to(local(".")))
        a = round(durations[source] * 0.45, 3)
        b = min(durations[source], a + cfg["benchmark_seconds"])
        with tempfile.TemporaryDirectory(dir=local("temp")) as temp:
            folder = Path(temp)
            job = {
                k: str(folder / k) for k in ["wav", "diar", "asr", "cue", "embedding"]
            }
            job.update(cfg=cfg, span=[a, b, a, b], device=cfg["embedding_device"])
            job_path = folder / "job.json"
            times = {}
            observed = {}
            start = time.perf_counter()
            decode(path, a, b, job["wav"])
            times["decode"] = time.perf_counter() - start
            write_json(job["diar"], {"turns": [], "exclusive": []})
            for stage in stages:
                if stage == "embedding":
                    # Fixed 4-second crops measure device throughput independently of speaker detection.
                    crops = [
                        [n, n + 4, "speed-test"]
                        for n in range(0, min(int(b - a) - 3, 50), 5)
                    ]
                    write_json(job["diar"], {"turns": crops, "exclusive": crops})
                devices = (
                    ["cpu", "cuda"]
                    if stage == "embedding"
                    else [cfg["embedding_device"]]
                )
                cpu_vectors = None
                for device in devices:
                    job["device"] = device
                    write_json(job_path, job)
                    start = time.perf_counter()
                    worker(stage, job_path)
                    times[stage + "_" + device if stage == "embedding" else stage] = (
                        time.perf_counter() - start
                    )
                    if stage == "asr":
                        observed["dialogue_segments"] = len(read_json(job["asr"]))
                    elif stage == "cue":
                        with np.load(local(job["cue"])) as result:
                            observed["yamnet_frames"], observed["yamnet_classes"] = (
                                result["scores"].shape
                            )
                    elif stage == "embedding":
                        with zipfile.ZipFile(local(job["embedding"])) as archive:
                            rows = json.loads(archive.read("embeddings.json"))
                        vectors = np.asarray(
                            [r["v"] for excerpts in rows.values() for r in excerpts]
                        )
                        observed["ecapa_vectors"] = len(vectors)
                        if device == "cpu":
                            cpu_vectors = vectors
                        elif len(vectors):
                            observed["minimum_cpu_gpu_cosine"] = float(
                                (cpu_vectors * vectors).sum(axis=1).min()
                            )
            trial = {
                "source": source,
                "start": a,
                "end": b,
                "seconds": times,
                "observations": observed,
            }
            print(trial, flush=True)
            trials.append(trial)
    total = sum(t["end"] - t["start"] for t in trials)
    hours = sum(durations.values()) / 3600
    projection = {
        k: sum(t["seconds"][k] for t in trials) / total * hours
        for k in trials[0]["seconds"]
    }
    result = {
        "source_count": len(durations),
        "source_hours": hours,
        "sample_seconds": total,
        "trials": trials,
        "projected_hours_by_component_including_startup": projection,
        "scope": "Standalone stages; times cannot be added to predict the concurrent full pipeline.",
    }
    write_json("logs/components-" + "-".join(stages) + ".json", result)
    print(result["projected_hours_by_component_including_startup"])


if __name__ == "__main__":
    offline()
    parser = argparse.ArgumentParser()
    parser.add_argument("stages")
    run(parser.parse_args().stages)
