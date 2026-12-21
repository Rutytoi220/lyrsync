"""Unit tests for LRCLIB client, rate limiting, and normalized /api/search fallback."""

from __future__ import annotations

from pathlib import Path

import httpx

from lyrsync.lrclib import (
    LRCLibClient,
    is_tempo_shifted_edit,
    normalize_query_title,
    parse_lrc_text,
    primary_artist,
)
from lyrsync.models import TrackMetadata


def _meta(
    artist: str = "Artist",
    title: str = "Song",
    album: str = "Album",
    duration_ms: int = 200_000,
) -> TrackMetadata:
    return TrackMetadata(
        file_path=Path("/music/song.flac"),
        title=title,
        artist=artist,
        album=album,
        duration_ms=duration_ms,
        audio_hash="abc123",
    )


def test_normalize_query_title_and_primary_artist() -> None:
    assert normalize_query_title("FLOW STATE (ft. Odetari) (Sped Up)") == "FLOW STATE"
    assert normalize_query_title("Song Title [Official Audio]") == "Song Title"
    assert normalize_query_title("Night Drive (Slowed + Reverb)") == "Night Drive"
    assert primary_artist("Diplo/Odetari/d00mscrvll") == "Diplo"
    assert primary_artist("Tyler & Friends") == "Tyler"
    assert is_tempo_shifted_edit("FLOW STATE (Sped Up)") is True
    assert is_tempo_shifted_edit("Crush (Slowed + Reverb)") is True
    assert is_tempo_shifted_edit("Regular Track") is False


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
        client = LRCLibClient(duration_tolerance_s=2.0, min_interval_s=0.0, client=http_client)
        matched = client.fetch(_meta(duration_ms=201_500))
        assert matched is not None
        assert matched.duration_matched is True

        mismatched = client.fetch(_meta(duration_ms=210_000))
        assert mismatched is not None
        assert mismatched.duration_matched is False


def test_lrclib_404_returns_none_without_search_fallback() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(404))
    with httpx.Client(transport=transport) as http_client:
        client = LRCLibClient(min_interval_s=0.0, enable_search_fallback=False, client=http_client)
        assert client.fetch(_meta()) is None


def test_lrclib_search_fallback_tempo_edit_returns_plain_only() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/get":
            return httpx.Response(404)
        assert request.url.path == "/api/search"
        assert request.url.params["artist_name"] == "Diplo"
        assert request.url.params["track_name"] == "FLOW STATE"
        return httpx.Response(
            200,
            json=[
                {
                    "trackName": "FLOW STATE",
                    "artistName": "Diplo",
                    "albumName": "FLOW STATE",
                    "duration": 90.0,
                    "syncedLyrics": "[00:01.00]Put a spell on me\n[00:04.00]Don't let go",
                    "plainLyrics": "Put a spell on me\nDon't let go",
                    "instrumental": False,
                }
            ],
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = LRCLibClient(min_interval_s=0.0, enable_search_fallback=True, client=http_client)
        res = client.fetch(
            _meta(
                artist="Diplo/Odetari/d00mscrvll",
                title="FLOW STATE (ft. Odetari) (Sped Up)",
                duration_ms=67_000,
            )
        )
        assert res is not None
        assert res.matched_via == "search_normalized"
        assert res.tempo_shifted_edit is True
        assert res.synced_lyrics is None
        assert res.plain_lyrics == "Put a spell on me\nDon't let go"
        assert res.duration_matched is False


def test_lrclib_search_fallback_rejects_dissimilar_candidate() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/get":
            return httpx.Response(404)
        return httpx.Response(
            200,
            json=[
                {
                    "trackName": "Completely Different Song",
                    "artistName": "Someone Else",
                    "duration": 200.0,
                    "syncedLyrics": "[00:01.00]Nope",
                    "plainLyrics": "Nope",
                }
            ],
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = LRCLibClient(min_interval_s=0.0, enable_search_fallback=True, client=http_client)
        assert client.fetch(_meta(artist="Artist", title="Target Track")) is None


def test_parse_lrc_text_sorts_and_normalizes_fractions() -> None:
    doc = parse_lrc_text("[00:10.5]Second\n[00:02.25]First\n", duration_s=20.0)
    assert [ln.text for ln in doc.lines] == ["First", "Second"]
    assert doc.lines[0].start_s == 2.25
    assert doc.lines[0].end_s == 10.5
    assert doc.lines[1].start_s == 10.5
    assert doc.lines[1].end_s == 20.0
