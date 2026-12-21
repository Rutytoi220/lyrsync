# lyrsync

**High-accuracy local synced lyrics engine (LRC / ELRC / TTML) using vocal separation and forced alignment.**

`lyrsync` is a production-grade Python CLI and optional library watcher daemon that generates line-level (`.lrc`) and word-level (`.elrc`, `.ttml`) synced lyrics sidecar files for local music libraries — built to drop straight into **Navidrome** and **Swing Music**.

## Features

- **Deterministic audio fingerprinting** — Fast sampled SHA-256 + tag hash (default) or decoded PCM hash (`--hash-mode pcm` via `ffmpeg`) so renaming files never triggers redundant reprocessing.
- **LRCLIB lookup** — Queries `https://lrclib.net/api/get` with exact artist, title, album, and duration tolerance (`2.0s`). Use `--prefer-lrclib` for the fast path or keep plain lyrics as ground truth for local forced alignment.
- **Lyrics preprocessing** — Strips section headers (`[Verse 1]`, `[Chorus]`, `[Outro]`, `(Instrumental)`), expands unambiguous multipliers (`[Chorus x2]`) with warnings when ambiguous, and normalizes Unicode/smart quotes while preserving display casing and punctuation.
- **Pluggable vocal separation** — `DemucsSeparator` (`htdemucs`, vocal stem only) with automatic CUDA/MPS/CPU device selection, plus `--no-separate` for clean acapellas or fast testing.
- **Forced alignment + VAD gating** — `CTCForcedAligner` (`ctc-forced-aligner`) primary backend with Silero VAD gating so long instrumental breaks do not stretch words across silence. Optional `FasterWhisperFallback` (`--allow-asr-fallback`) marks results `source=asr_fallback` and `needs_review=true`.
- **Confidence scoring & safety checks** — Flags words > `4.0s`, negative/non-monotonic timestamps, and low VAD coverage. Never silently overwrites existing sidecars unless `--force` is passed.
- **Incremental SQLite state store & watcher** — Tracks every track by audio hash with graceful `SIGINT`/`SIGTERM` handling and optional `watchdog` daemon mode.

## Installation

### Base (LRCLIB fast path, exporters, CLI)

```bash
pip install -e .
```

### With library watcher (`watchdog`)

```bash
pip install -e ".[watch]"
```

### With ML backends (CPU)

```bash
pip install -e ".[ml,watch]"
```

### With ML backends (CUDA)

Install the CUDA-enabled PyTorch wheel matching your driver first, then install `lyrsync[ml,watch]`:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[ml,watch]"
```

### Development

```bash
pip install -e ".[dev,watch]"
ruff check .
pytest
```

## CLI Usage

### Single track

```bash
# Forced alignment with a manual ground-truth lyrics file
lyrsync sync /music/Artist/Album/track.flac --lyrics track.txt --formats lrc,elrc,ttml

# Fast CPU dry-run without vocal separation
lyrsync sync /music/Artist/Album/track.flac --no-separate --prefer-lrclib --dry-run
```

### Scan & watch a music library

```bash
# Incremental scan using the LRCLIB fast path
lyrsync scan /music --formats lrc,elrc --prefer-lrclib --workers 2

# Watch mode daemon
lyrsync scan /music --watch --formats lrc,elrc --db ~/.local/share/lyrsync/state.db
```

### Inspect status & export review report

```bash
lyrsync status --needs-review --db ~/.local/share/lyrsync/state.db
lyrsync export-review --db ~/.local/share/lyrsync/state.db --output report.json
```

## Navidrome & Swing Music Setup

`lyrsync` writes sidecar files directly next to each audio file:

```text
/music/Artist/Album/
  track.flac
  track.lrc    # Standard line-synced LRC (Swing Music & general players)
  track.elrc   # Enhanced LRC with word-level <mm:ss.xx> tags (Navidrome)
  track.ttml   # Optional TTML XML with <p> and word-level <span> tags
```

- **Navidrome** — Mount the same `/music` directory into Navidrome. Sidecar `.lrc` / `.elrc` files matching the audio filename stem are picked up automatically during library scans.
- **Swing Music** — Point Swing Music at the same `/music` directory. It reads standard `.lrc` sidecar files placed alongside your audio tracks.

## Docker

```bash
# Build CPU image
docker build -t lyrsync:cpu .

# Build GPU image with ML extras
docker build --build-arg INSTALL_ML=true -t lyrsync:gpu .

# Run with Docker Compose
docker compose up -d
```

## Roadmap & Limitations

- Optional ML dependencies (`demucs`, `torch`, `torchaudio`, `ctc-forced-aligner`, `faster-whisper`) are imported lazily and raise clear installation instructions when absent.
- `--embed` is currently a disabled-by-default stub planned for embedded lyrics tag writing (`SYLT` / `USLT` / Vorbis comments).
- `--hash-mode pcm` requires `ffmpeg` on `PATH`.
- PyTorch 2.16 removed `torch.jit.load`, so standalone Silero VAD gating for forced alignment is currently skipped and needs an ONNX migration (`faster-whisper`'s built-in ONNX VAD still runs for ASR fallback).
- Planned: ONNX Silero VAD migration, pluggable `stable-ts` / `whisperx` aligner adapters, richer per-language romanization controls, and an optional web UI for reviewing `needs_review` tracks.

## License

[MIT](LICENSE)
