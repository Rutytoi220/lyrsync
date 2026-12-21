"""Audio metadata extraction and deterministic fingerprinting."""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from mutagen import File as MutagenFile
from mutagen import MutagenError

from lyrsync.models import HashMode, TrackMetadata

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".flac", ".mp3", ".m4a", ".mp4", ".ogg", ".opus", ".wav", ".aac", ".wv", ".ape"}
)

_FAST_CHUNK_SIZE = 256 * 1024  # 256 KiB from start, middle, and end


def is_audio_file(path: Path) -> bool:
    """Return True if the path has a supported audio extension."""
    return path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def _first_tag_value(tags: Any, keys: tuple[str, ...], default: str = "") -> str:
    if not tags:
        return default
    for key in keys:
        try:
            value = tags.get(key)
        except (KeyError, ValueError, TypeError):
            continue
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            if value:
                text = str(value[0]).strip()
                if text:
                    return text
        else:
            # Handle mutagen ID3 frames which expose .text
            frame_text = getattr(value, "text", None)
            if isinstance(frame_text, (list, tuple)) and frame_text:
                text = str(frame_text[0]).strip()
                if text:
                    return text
            text = str(value).strip()
            if text:
                return text
    return default


def _compute_fast_hash(
    file_path: Path, title: str, artist: str, album: str, duration_ms: int
) -> str:
    """Compute a fast deterministic SHA-256 over sampled file bytes + normalized tags."""
    hasher = hashlib.sha256()
    stat = file_path.stat()
    size = stat.st_size
    hasher.update(str(size).encode())
    hasher.update(b"\x00")
    hasher.update(f"{artist.lower()}|{album.lower()}|{title.lower()}|{duration_ms}".encode())
    hasher.update(b"\x00")

    with file_path.open("rb") as fh:
        head = fh.read(_FAST_CHUNK_SIZE)
        hasher.update(head)
        if size > _FAST_CHUNK_SIZE * 2:
            fh.seek(max(0, size // 2 - _FAST_CHUNK_SIZE // 2))
            hasher.update(fh.read(_FAST_CHUNK_SIZE))
        if size > _FAST_CHUNK_SIZE:
            fh.seek(max(0, size - _FAST_CHUNK_SIZE))
            hasher.update(fh.read(_FAST_CHUNK_SIZE))
    return hasher.hexdigest()


def _compute_pcm_hash(file_path: Path) -> str:
    """Compute SHA-256 over decoded mono 16kHz s16le PCM frames using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "PCM hashing requires 'ffmpeg' on PATH. Install ffmpeg or use --hash-mode fast."
        )
    proc = subprocess.Popen(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(file_path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    hasher = hashlib.sha256()
    assert proc.stdout is not None
    while chunk := proc.stdout.read(65536):
        hasher.update(chunk)
    _, stderr = proc.communicate()
    if proc.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed while decoding PCM for {file_path}: {detail}")
    return hasher.hexdigest()


def compute_audio_hash(
    file_path: Path,
    *,
    title: str = "",
    artist: str = "",
    album: str = "",
    duration_ms: int = 0,
    mode: HashMode = "fast",
) -> str:
    """Compute a deterministic fingerprint so file renames do not trigger reprocessing."""
    if mode == "pcm":
        return _compute_pcm_hash(file_path)
    if mode == "fast":
        return _compute_fast_hash(file_path, title, artist, album, duration_ms)
    raise ValueError(f"Unsupported hash mode: {mode!r}")


def _ffprobe_duration_ms(file_path: Path) -> int:
    """Return track duration in milliseconds using ffprobe when mutagen fails."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0
    try:
        out = subprocess.check_output(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file_path),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10.0,
        ).strip()
        if out:
            return int(round(float(out) * 1000))
    except Exception:
        return 0
    return 0


def _parse_artist_title_from_stem(stem: str) -> tuple[str, str]:
    """Best-effort parse of 'NN - Artist - Title' or 'Artist - Title' filenames."""
    parts = [p.strip() for p in stem.split(" - ") if p.strip()]
    if len(parts) >= 3 and parts[0].isdigit():
        return parts[1], " - ".join(parts[2:])
    if len(parts) >= 2:
        return parts[0], " - ".join(parts[1:])
    return "", stem


def extract_metadata(file_path: Path, *, hash_mode: HashMode = "fast") -> TrackMetadata:
    """Read audio tags and duration via mutagen and compute a deterministic audio hash."""
    resolved = file_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    tags = None
    info = None
    mutagen_failed = False
    try:
        audio = MutagenFile(resolved, easy=True)
        tags = getattr(audio, "tags", None) if audio is not None else None
        info = getattr(audio, "info", None) if audio is not None else None

        if tags is None:
            # Retry without easy=True for formats where easy tags are unavailable.
            raw_audio = MutagenFile(resolved)
            tags = getattr(raw_audio, "tags", None) if raw_audio is not None else None
            if info is None and raw_audio is not None:
                info = getattr(raw_audio, "info", None)
    except (MutagenError, ValueError) as exc:
        mutagen_failed = True
        logger.warning("Failed to parse tags with mutagen for %s: %s", resolved, exc)

    fallback_artist, fallback_title = _parse_artist_title_from_stem(resolved.stem)
    title = _first_tag_value(tags, ("title", "TIT2", "\xa9nam"), default=fallback_title)
    artist = _first_tag_value(
        tags, ("artist", "TPE1", "albumartist", "\xa9ART"), default=fallback_artist
    )
    album = _first_tag_value(tags, ("album", "TALB", "\xa9alb"), default="")

    length_s = float(getattr(info, "length", 0.0) or 0.0)
    duration_ms = int(round(length_s * 1000))
    if duration_ms <= 0 and mutagen_failed:
        duration_ms = _ffprobe_duration_ms(resolved)

    audio_hash = compute_audio_hash(
        resolved,
        title=title,
        artist=artist,
        album=album,
        duration_ms=duration_ms,
        mode=hash_mode,
    )
    return TrackMetadata(
        file_path=resolved,
        title=title,
        artist=artist,
        album=album,
        duration_ms=duration_ms,
        audio_hash=audio_hash,
        hash_mode=hash_mode,
    )
