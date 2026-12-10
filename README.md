# Audio Analysis

An offline Windows tool for long recordings that mix dialogue with music and sound effects: game playthroughs, films and series, audiobooks and radio dramas, podcasts, lectures. For every recording it produces:

- a **transcript**, one dialogue line per row with start/end time and per-word timestamps (Faster-Whisper large-v3-turbo),
- anonymous **global speaker IDs** that stay the same across all recordings (pyannote Community-1 + ECAPA-TDNN + clustering), with a bank of voice samples per speaker so you can listen and name them,
- timestamped **audio cues** such as music, laughter, footsteps and explosions (YAMNet, 521 classes).

Nothing is uploaded. After setup it runs without network access. Everything (environment, models, caches, outputs) stays inside the project folder, and source audio is only ever read.

## How it works

1. **Pass 1, per chunk.** Each recording is cut into 15-minute chunks, with 12 s of overlap on each side. FFmpeg decodes a chunk to 16 kHz mono. A persistent CPU worker scores audio events with YAMNet while one persistent GPU worker runs pyannote diarization, then Whisper transcription, then ECAPA voice embeddings. Every finished stage is hashed and recorded in SQLite, so a run can be stopped and resumed at any time. Each run, resume or export re-checks every stored hash once when it starts.
2. **Pass 2, across all files.** The voices from every chunk are clustered into global speaker IDs. A sample bank is built for each speaker, and uncertain matches go into a review list. Then the combined transcripts with cues are exported. Pass 2 only reuses the stored model outputs, so you can re-run it in seconds with different thresholds.
3. **Naming.** You listen to the samples in the GUI, then type character names and merge duplicate IDs. Names and aliases are applied whenever transcripts are read.

## Requirements

- Windows 10/11, 64-bit
- **Python 3.12 x64**, on PATH as `python`
- An **NVIDIA GPU** with a current driver (CUDA 12.8 wheels; tested on a 6 GB laptop GPU) and 16 GB system RAM
- Roughly 15 GB free disk space for the environment and models, plus space for outputs
- A free **Hugging Face account** with access to the gated [pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) model

## Quick start

```powershell
git clone git@github.com:constelgaming/audio_analysis.git
cd audio_analysis
```

1. On Hugging Face, accept the conditions of [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1). Then create a **read** token that can access gated public repositories.
2. Run setup with the token set for this PowerShell session only:

```powershell
$env:HF_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host 'Hugging Face read token' -AsSecureString)).Password
.\setup.ps1
Remove-Item Env:\HF_TOKEN
```

Setup creates `.venv/`. It installs CUDA PyTorch/TorchAudio 2.8.0 and the pinned packages, then downloads portable FFmpeg 7.1.1 into `tools/bin/` and the four models into `models/`. Each download is checked against its hash. It then verifies the environment and runs the tests. Setup is the only step that uses the network. Instead of the environment variable, it also reads a token from `temp/hf-token.txt`; delete that file yourself afterwards. `.\setup.ps1 -CommunityOnly` fetches only the gated model into an existing environment.

3. Put recordings into `input_audio/`. Double-click **`Launch-GUI.bat`**.

## Usage

### Getting audio in

Use the GUI's **Sources** tab (Add files, Add folder, or type a path), drop files into `input_audio/`, or list them under `input_files` in `config.yaml`. Files from outside the project folder are copied into `input_audio/` after you confirm. Supported formats: m4a, m4b, mp4, mov, mkv, webm, wav, mp3, flac, ogg, opus, aac, wma (`audio_extensions`). Set the spoken `language` in `config.yaml` (`en`, `ja`, `de`, … or `auto`).

### Control room (GUI)

`Launch-GUI.bat` opens a dark desktop window that drives and monitors everything:

- **Header cards:** run progress, speed and ETA, overall progress, CPU/RAM, GPU load/VRAM/temperature/power.
- **Sources:** every input file with length, file ID, chunks processed and a time estimate. "Remove from list" only un-lists a file; no audio is ever deleted.
- **Controls:** Process all (asks first), Resume, Stop after chunk (safe), Force stop, Re-export, Preview matching, Finalize IDs, Benchmark, Run tests.
- **Tasks:** live tree of Run → Pass 1 → file → chunk → stage (decode, cues, diarization, Whisper, ECAPA) with times, realtime factor and errors; then Pass 2.
- **Log**, **Speakers** (name voices, set aliases, play samples), **Review** (possible duplicates, uncertain observations), **Transcripts** (search, with names and optional cues), **Settings** (edit and validate `config.yaml`).

The window refreshes every second while a job runs and every 3 seconds when idle. CPU/RAM/GPU readings update every 3 seconds from one long-running `nvidia-smi`, which closes with the window, and pause while the window is minimized. **Refresh** on the Sources tab re-reads file lengths.

### Command line

```powershell
.\benchmark.ps1                                  # 5-min excerpts from 3 files, throwaway workspace under temp/
.\benchmark.ps1 -Source "episode-01" -Full       # one whole file on the real chunk grid
.\run.ps1                                        # process everything listed in Sources (no prompt)
.\run.ps1 -Files "input_audio\episode-01.mkv","input_audio\episode-02.mkv"
.\resume.ps1                                     # continue after Ctrl+C / crash, or pick up new files
.\run.ps1 -ExportOnly                            # redo pass 2 with current thresholds
.\run.ps1 -PreviewMatching                       # try thresholds without changing anything
.\run.ps1 -Finalize                              # freeze all speaker IDs
```

Leave registered source files where they are and don't change them. A file's size, modification time and chunk grid tie its cached results to its IDs. If any of them changes, the run stops so you can check.

### Speaker IDs and names

After a run, IDs are *provisional*. `-ExportOnly` re-clusters with the current thresholds and reuses the same number for the same voice. Tune `match_threshold`, `match_margin`, `review_threshold` and `cue_threshold` in `config.yaml` while you listen to the `speaker_bank/` samples. Then run `-Finalize`. An ID also becomes final once you name it or use it as an alias. Finalized IDs are never renumbered or merged automatically. Close pairs are reported as possible duplicates instead.

Names live in `mappings/speaker_names.json` and duplicates in `mappings/speaker_aliases.json` (duplicate → preferred ID). Edit them in the GUI or by hand while no run is active:

```json
{"speaker-0001": "Narrator", "speaker-0002": "Alice", "speaker-0003": null}
{"speaker-0003": "speaker-0001"}
```

Print one file's transcript with names resolved:

```powershell
. .\local.ps1
Invoke-LocalPython src/labels.py audio-0001
```

Matching rules: observations from the same chunk never share an ID. An observation with a single excerpt joins a voice only above `match_threshold + weak_match_bonus` with a clear margin. In tests, two halves of the same speaker scored 0.79–0.90 cosine and different speakers scored at most 0.38. The default `match_threshold: 0.70` sits between those ranges. Expect some duplicate IDs, which are safe and mergeable by alias, rather than false merges. Different actors voicing one character keep separate IDs.

### Performance

Measured on an RTX 4050 laptop GPU with a 40-minute file:

| | Before optimization | Now |
| --- | --- | --- |
| Pipeline wall time | 13.6x realtime | 19.5x realtime |
| Diarization | 27x realtime | 41x realtime |
| Whisper | 47x realtime | 47x realtime |
| Overhead per chunk | 7.8 s | 2.6 s |
| Time per hour of audio | ~4.4 min | ~3.0 min |

The speed-ups come from three changes. One GPU worker keeps all models loaded. A CPU thread decodes the next chunk and runs YAMNet in parallel. pyannote runs with TF32 and a window step of 0.15 instead of 0.1, which changed results by less than 2% DER; 0.2 merged voices, so larger values are refused. CUDA out-of-memory errors halve the batch size automatically. The persistent GPU worker holds about 3 GB of RAM.

Resource use outside the models:

- The YAMNet cue worker stays open for the whole run (0.16 s instead of 0.31 s of start-up per chunk) and uses about 25 MB of RAM. It runs numpy with one BLAS thread, which avoids about 480 MB of per-thread buffers; YAMNet uses its own `cue_threads`.
- Stage hashes are computed once per process and reused while a file's size, modification time and identity stay the same. Starting a resume over 100 finished chunks checks them in 0.5 s instead of 2.9 s. A file changed on disk is always re-hashed.
- Export rewrites a speaker sample only when its bytes differ, so unchanged banks cause no disk writes.

### Tests

```powershell
. .\local.ps1
Invoke-LocalPython -m unittest discover -s tests -v
Invoke-LocalPython src/verify.py      # writes logs/environment.json
```

## Project rules

- All work stays inside the project folder. `local.ps1` redirects TEMP, HOME, APPDATA and the pip, Hugging Face and Torch caches into `cache/` and `temp/`. It also rejects symlinks and junctions inside the project.
- No global installs, no admin rights, no system changes. The tool uses only the existing Python and NVIDIA driver.
- Original audio is never modified or deleted, and audio or results are never uploaded.
- Only setup goes online, to download dependencies, models and FFmpeg. Runs use Hugging Face offline mode.

## Files

| Path | Purpose |
| --- | --- |
| `setup.ps1` | Create `.venv`, install packages, download FFmpeg and models, verify, run tests |
| `local.ps1` | Shared environment: project-local caches/temp, PATH, `Invoke-LocalPython` |
| `run.ps1` / `resume.ps1` | Process, resume, export, preview matching, finalize |
| `benchmark.ps1` | Benchmark excerpts, a whole file, or single components |
| `Launch-GUI.bat` | Start the GUI without a console window |
| `config.yaml` | Inputs, language, chunking, batch sizes, thresholds |
| `requirements.txt`, `constraints-win-py312.txt` | Dependencies and tested pinned versions |
| `src/main.py` | Pipeline driver: inputs, chunking, pass 1/pass 2, benchmark, locking |
| `src/inference.py` | Persistent workers: GPU (pyannote, Whisper, ECAPA) and CPU (YAMNet cues) |
| `src/audio.py` | FFmpeg decoding and duration probing |
| `src/identity.py` | Clustering of voices into global speaker IDs |
| `src/export.py` | Alignment, cue merging, speaker bank, review list, combined output |
| `src/labels.py` | Resolve names and aliases when reading transcripts |
| `src/gui.py` | Tkinter control room |
| `src/gui_common.py` | GUI theme, formatting helpers, metrics sampler |
| `src/gui_sources.py`, `src/gui_speakers.py`, `src/gui_transcripts.py` | GUI tabs: Sources; Speakers + Review; Transcripts + Settings |
| `src/status.py` | Live status file and stop request |
| `src/assets.py` | Hash-checked downloads of models and FFmpeg |
| `src/verify.py`, `src/component_bench.py` | Environment check, per-component benchmark |
| `src/common.py` | Paths, atomic writes, cached stage hashing, SQLite helpers |
| `tests/` | Unit tests on synthetic data |

Outputs created at run time:

| Location | Contents |
| --- | --- |
| `outputs/combined/<file-id>.json` | Dialogue with speaker IDs, per-word timestamps and overlapping audio cues. Each line: `{start, end, speaker_id, text, words: [{start, end, word, probability}]}`, times in seconds of the source file |
| `outputs/transcripts/`, `outputs/diarization/` | Raw Whisper segments and speaker turns per chunk |
| `outputs/audio_cues/` | All YAMNet scores per chunk, plus merged events per file |
| `outputs/review/speaker_review.json` | Possible duplicates and uncertain observations |
| `speaker_bank/speaker-NNNN/` | Voice samples, embeddings, centroid and metadata per speaker |
| `checkpoints/` | Source registry, chunk grid, clean voice excerpts with embeddings |
| `database/state.sqlite` | Sources, completed stages, speaker IDs and frozen assignments |
| `logs/` | Live `status.json`, GUI job logs, benchmark and environment reports |

Back up `database/`, `checkpoints/` and `speaker_bank/` together.

## What is git-ignored

`.gitignore` keeps these out of the repository: `.venv/`, the contents of `input_audio/`, downloaded `models/` and `tools/bin/`, `cache/` and `temp/` (including any `hf-token.txt`), and all run state and results (`checkpoints/`, `database/`, `outputs/`, `speaker_bank/`, `logs/`, `mappings/*.json`). Each ignored folder that has to exist contains a `README.txt` saying what goes there.

## Model and tool references

[Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) · [large-v3-turbo conversion](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) · [YAMNet](https://www.tensorflow.org/hub/tutorials/yamnet) ([LiteRT build](https://huggingface.co/litert-community/MediaPipe-AudioClassifier-YAMNet)) · [pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) · [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) · [FFmpeg builds](https://github.com/GyanD/codexffmpeg). The models and FFmpeg are downloaded at setup time under their own licences and are not part of this repository.
