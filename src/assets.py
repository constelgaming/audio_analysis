"""Fetch model repositories as regular local files, validating LFS hashes."""

import hashlib
import json
import os
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import PurePosixPath

from common import atomic, digest, local, read_json, write_json


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, url):
        new = super().redirect_request(req, fp, code, msg, headers, url)
        if (
            new
            and urllib.parse.urlsplit(req.full_url).netloc
            != urllib.parse.urlsplit(url).netloc
        ):
            new.remove_header("Authorization")
        return new


opener = urllib.request.build_opener(Redirect())


def fetch(url, token=None):
    headers = {"User-Agent": "local-audio-setup/1"}
    if token:
        headers["Authorization"] = "Bearer " + token
    return opener.open(urllib.request.Request(url, headers=headers), timeout=120)


def verified(path, item):
    expected = item.get("lfs", {}).get("sha256")
    if expected:
        return digest(path) == expected
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest() == item["blobId"]


def repo(folder, name, suffixes, token=None):
    manifest = local(f"models/{folder}/revision.json")
    revision = ("/revision/" + read_json(manifest)["sha"]) if manifest.exists() else ""
    with fetch(
        f"https://huggingface.co/api/models/{name}{revision}?blobs=true", token
    ) as r:
        metadata = json.load(r)
    rev = metadata["sha"]
    files = [f for f in metadata["siblings"] if f["rfilename"].endswith(suffixes)]
    if not files:
        raise RuntimeError(f"No assets for {name}")
    for item in files:
        key = item["rfilename"]
        target = local(f"models/{folder}/{key}")
        if target.exists() and verified(target, item):
            continue
        print("Fetching", folder, key, flush=True)
        with (
            fetch(
                f"https://huggingface.co/{name}/resolve/{rev}/{urllib.parse.quote(key)}",
                token,
            ) as response,
            atomic(target) as tmp,
        ):
            with tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            if not verified(tmp, item):
                raise ValueError(f"Hash mismatch: {key}")
    write_json(
        manifest,
        {
            "repository": name,
            "sha": rev,
            "files": [item["rfilename"] for item in files],
        },
    )


def ffmpeg():
    filename = "ffmpeg-7.1.1-full_build-shared.zip"
    url = "https://github.com/GyanD/codexffmpeg/releases/download/7.1.1/" + filename
    expected = "9f28727e8b472a04c1d2e520aaa425dca82721b995139b35710091130ea6e699"
    archive = local("cache/" + filename)
    if not archive.exists() or digest(archive) != expected:
        with fetch(url) as response, atomic(archive) as tmp:
            with tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            if digest(tmp) != expected:
                raise ValueError("FFmpeg checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            path = PurePosixPath(member)
            name = path.name
            if path.parent.name != "bin" or not (name.endswith(".dll") or name in {"ffmpeg.exe","ffprobe.exe"}):
                continue
            with (
                z.open(member) as source,
                atomic(f"tools/bin/{name}") as tmp,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(source, out)


def gated():
    tokenfile = local("temp/hf-token.txt")
    token = os.environ.get("HF_TOKEN") or (
        tokenfile.read_text(encoding="utf-8-sig").strip()
        if tokenfile.exists()
        else None
    )
    repo(
        "community",
        "pyannote/speaker-diarization-community-1",
        (".bin", ".safetensors", ".yaml", ".npz", ".pt", ".ckpt", ".json"),
        token,
    )


if __name__ == "__main__":
    tasks = {
        "ffmpeg": ffmpeg,
        "yamnet": lambda: repo(
            "yamnet",
            "litert-community/MediaPipe-AudioClassifier-YAMNet",
            (".tflite", ".txt"),
        ),
        "ecapa": lambda: repo(
            "ecapa", "speechbrain/spkrec-ecapa-voxceleb", (".ckpt", ".yaml", ".txt")
        ),
        "whisper": lambda: repo(
            "whisper",
            "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
            (".bin", ".json", ".txt"),
        ),
        "community": gated,
    }
    errors = []
    for key in sys.argv[1:] or tasks:
        try:
            tasks[key]()
        except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile) as exc:
            print(key, type(exc).__name__, str(exc), flush=True)
            errors.append(key)
    if errors:
        sys.exit("Incomplete downloads: " + ", ".join(errors))
