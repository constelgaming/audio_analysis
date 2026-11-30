import subprocess
import wave

from common import NO_WINDOW, local

RATE = 16000


def forced_format(path):
    """Known containers are opened with an explicit demuxer; others are probed by FFmpeg."""
    name = demuxer(path)
    return ["-f", name] if name else []


def duration(path):
    args = [
        local("tools/bin/ffprobe.exe"),
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        *forced_format(path),
        "-show_entries",
        "format=duration",
        "-of",
        "csv=p=0",
        local(path),
    ]
    return float(subprocess.check_output(args, creationflags=NO_WINDOW))


def decode(path, start, end, output):
    args = [
        local("tools/bin/ffmpeg.exe"),
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-protocol_whitelist",
        "file",
        *forced_format(path),
        "-ss",
        str(start),
        "-i",
        local(path),
        "-t",
        str(end - start),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        local(output),
    ]
    subprocess.run(args, check=True, creationflags=NO_WINDOW)


def demuxer(path):
    return {
        ".m4a": "mov",
        ".m4b": "mov",
        ".mp4": "mov",
        ".mov": "mov",
        ".wav": "wav",
        ".mp3": "mp3",
        ".flac": "flac",
        ".ogg": "ogg",
        ".opus": "ogg",
        ".mkv": "matroska",
        ".webm": "matroska",
        ".aac": "aac",
    }.get(local(path).suffix.lower())


def samples(path, start=0, end=None):
    import numpy as np

    with wave.open(str(local(path)), "rb") as f:
        first = min(f.getnframes(), round(start * RATE))
        f.setpos(first)
        count = (
            f.getnframes() - first if end is None else max(0, round(end * RATE) - first)
        )
        return np.frombuffer(f.readframes(count), dtype="<i2").astype("float32") / 32768
