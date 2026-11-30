"""Verify the local runtime independently of credential-gated model downloads."""

import importlib
from importlib.metadata import version
import os
import subprocess
from common import NO_WINDOW, local, offline, write_json


def check():
    offline()
    ffmpeg_dll = os.add_dll_directory(str(local("tools/bin")))
    dll = os.add_dll_directory(str(local(".venv/Lib/site-packages/torch/lib")))
    import torch
    import ctranslate2

    packages = {}
    for dist, module in (
        ("faster-whisper", "faster_whisper"),
        ("pyannote.audio", "pyannote.audio"),
        ("speechbrain", "speechbrain.inference.speaker"),
        ("ai-edge-litert", "ai_edge_litert.interpreter"),
        ("scikit-learn", "sklearn.cluster"),
        ("torch", "torch"),
        ("torchaudio", "torchaudio"),
        ("torchcodec", "torchcodec"),
        ("numpy", "numpy"),
    ):
        if module:
            importlib.import_module(module)
        packages[dist] = version(dist)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to PyTorch")
    supported = sorted(ctranslate2.get_supported_compute_types("cuda"))
    if "int8_float16" not in supported:
        raise RuntimeError("CTranslate2 INT8-FP16 unavailable")
    binaries = {}
    for key in ("ffmpeg", "ffprobe"):
        binaries[key] = subprocess.check_output(
            [local(f"tools/bin/{key}.exe"), "-version"], text=True, encoding="utf-8", creationflags=NO_WINDOW
        ).splitlines()[0]
    report = {
        "packages": packages,
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "vram_mib": round(torch.cuda.get_device_properties(0).total_memory / 2**20),
        "ctranslate2_compute_types": supported,
        "utilities": binaries,
        "verified_model_manifests": {
            s: local(f"models/{s}/revision.json").is_file()
            for s in ("yamnet", "ecapa", "whisper", "community")
        },
    }
    write_json("logs/environment.json", report)
    print(report)
    dll.close()
    ffmpeg_dll.close()


if __name__ == "__main__":
    check()
