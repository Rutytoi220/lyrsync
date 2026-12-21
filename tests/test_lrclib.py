"""Unit tests for LRCLIB client and duration mismatch handling."""

from __future__ import annotations

from pathlib import Path

import httpx

from lyrsync.lrclib import LRCLibClient, parse_lrc_text
from lyrsync.models import TrackMetadata


def _meta(duration_ms: int = 200_000) -> TrackMetadata:
    return TrackMetadata(
        file_path=Path("/music/song.flac"),
        title="Song",
        artist="Artist",
        album="Album",
        duration_ms=duration_ms,
        audio_hash="abc123",
    )


def test_lrclib_duration_match_and_mismatch() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "trackName": "Song",
                "artistName": "Artist",
                "albumName": "Album",
                "duration": 200.0,
                "syncedLyrics": "[00:01.00]Hello\n[00:05.50]World",
                "plainLyrics": "Hello\nWorld",
                "instrumental": False,
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = LRCLibClient(duration_tolerance_s=2.0, client=http_client)
        matched = client.fetch(_meta(duration_ms=201_500))
        assert matched is not None
        assert matched.duration_matched is True

        mismatched = client.fetch(_meta(duration_ms=210_000))
        assert mismatched is not None
        assert mismatched.duration_matched is False


def test_lrclib_404_returns_none() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(404))
    with httpx.Client(transport=transport) as http_client:
        client = LRCLibClient(client=http_client)
        assert client.fetch(_meta()) is None


def test_parse_lrc_text_sorts_and_normalizes_fractions() -> None:
    doc = parse_lrc_text("[00:10.5]Second\n[00:02.25]First\n", duration_s=20.0)
    assert [ln.text for ln in doc.lines] == ["First", "Second"]
    assert doc.lines[0].start_s == 2.25
    assert doc.lines[0].end_s == 10.5
    assert doc.lines[1].start_s == 10.5
    assert doc.lines[1].end_s == 20.0
