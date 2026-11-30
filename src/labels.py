"""Resolve editable character names and aliases on read."""

import argparse
import json
import re

from common import read_json


def resolve(speaker, aliases):
    seen = set()
    while speaker in aliases and aliases[speaker] is not None:
        if speaker in seen:
            raise ValueError(f"Alias cycle at {speaker}")
        seen.add(speaker)
        speaker = aliases[speaker]
        if not isinstance(speaker, str) or not re.fullmatch(r"speaker-\d{4,}", speaker):
            raise ValueError("Invalid alias target")
    return speaker


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file_id")
    fid = parser.parse_args().file_id
    if not re.fullmatch(r"audio-\d{4,}", fid):
        raise ValueError("Invalid file ID")
    labels = read_json("mappings/speaker_names.json")
    aliases = read_json("mappings/speaker_aliases.json")
    for row in read_json(f"outputs/combined/{fid}.json")["dialogue"]:
        canonical = resolve(row["speaker_id"], aliases)
        if canonical is not None and canonical not in labels:
            raise ValueError(f"Unknown ID {canonical}")
        print(
            json.dumps(
                dict(row, canonical_id=canonical, character=labels.get(canonical)),
                ensure_ascii=False,
            )
        )
