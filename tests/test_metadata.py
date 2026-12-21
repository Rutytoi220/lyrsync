"""Unit tests for metadata extraction and fallback handling."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from lyrsync.metadata import extract_metadata


def test_extract_metadata_handles_mutagen_value_error(tmp_path: Path) -> None:
    audio = tmp_path / "08 - Arcade Jam - Guile's Theme.flac"
    audio.write_bytes(b"corrupt-flac-bytes")

    with (
        patch("lyrsync.metadata.MutagenFile", side_effect=ValueError("malformed tag")),
        patch("lyrsync.metadata._ffprobe_duration_ms", return_value=123456),
    ):
        meta = extract_metadata(audio)

    assert meta.artist == "Arcade Jam"
    assert meta.title == "Guile's Theme"
    assert meta.duration_ms == 123456
    assert len(meta.audio_hash) == 64
