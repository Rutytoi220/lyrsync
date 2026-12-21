"""Unit tests for SQLite state store and mocked pipeline runs."""

from __future__ import annotations

import json
import wave
from pathlib import Path

from lyrsync.align import Aligner
from lyrsync.db import StateStore
from lyrsync.lrclib import LRCLibClient, LRCLibResult
from lyrsync.models import LineTiming, LyricsDocument, VocalSegment, WordTiming
from lyrsync.pipeline import PipelineConfig, process_track
from lyrsync.separate import VocalSeparator


class _FakeLRCLib(LRCLibClient):
    def __init__(self, result: LRCLibResult | None) -> None:
        super().__init__()
        self._result = result

    def fetch(self, meta) -> LRCLibResult | None:  # type: ignore[override]
        return self._result


class _FakeSeparator(VocalSeparator):
    def separate(self, audio_path: Path, work_dir: Path) -> Path:
        stem = work_dir / "vocals.wav"
        stem.write_bytes(b"vocals")
        return stem


class _FakeAligner(Aligner):
    def align(
        self,
        audio_path: Path,
        lines: list[str],
        *,
        language: str = "en",
        vad_segments: list[VocalSegment] | None = None,
        title: str | None = None,
        artist: str | None = None,
        album: str | None = None,
        duration_s: float | None = None,
    ) -> LyricsDocument:
        return LyricsDocument(
            source="aligned",
            title=title,
            artist=artist,
            album=album,
            duration_s=duration_s,
            lines=[
                LineTiming(
                    text=lines[0],
                    start_s=1.0,
                    end_s=2.0,
                    confidence=0.95,
                    words=[
                        WordTiming(tok, 1.0 + i * 0.4, 1.3 + i * 0.4, confidence=0.95)
                        for i, tok in enumerate(lines[0].split())
                    ],
                )
            ],
        )


def test_sqlite_deduplication_and_review_export(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    report_path = tmp_path / "review.json"
    with StateStore(db_path) as store:
        store.upsert(
            audio_hash="hash-1",
            file_path="/music/a.flac",
            status="ok",
            source="aligned",
            confidence=0.91,
        )
        store.upsert(
            audio_hash="hash-2",
            file_path="/music/b.flac",
            status="needs_review",
            source="asr_fallback",
            confidence=0.45,
            error_message="ASR fallback used",
        )
        assert store.should_skip("hash-1") is True
        assert store.should_skip("hash-1", force=True) is False
        assert store.should_skip("unknown") is False

        counts = store.summary()
        assert counts == {"ok": 1, "needs_review": 1, "skipped": 0, "failed": 0, "total": 2}

        store.export_review_report(report_path)

    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["audio_hash"] == "hash-2"


def _write_silent_wav(path: Path, *, duration_s: float = 1.0, sample_rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_s * sample_rate))


def test_pipeline_mocked_alignment_and_skip(tmp_path: Path) -> None:
    audio = tmp_path / "track.wav"
    _write_silent_wav(audio, duration_s=2.5)
    lyrics_file = tmp_path / "track.txt"
    lyrics_file.write_text("[Verse 1]\nHello world\n", encoding="utf-8")
    db_path = tmp_path / "state.db"

    config = PipelineConfig(
        formats=["lrc", "elrc", "ttml"],
        lyrics_file=lyrics_file,
        no_separate=False,
    )
    with StateStore(db_path) as store:
        res1 = process_track(
            audio,
            config,
            store=store,
            separator=_FakeSeparator(),
            aligner=_FakeAligner(),
            vad_segments_override=[VocalSegment(1.0, 2.0)],
        )
        assert res1.status == "ok"
        assert res1.source == "aligned"
        assert (tmp_path / "track.lrc").is_file()
        assert (tmp_path / "track.elrc").is_file()
        assert (tmp_path / "track.ttml").is_file()

        # Second run with same hash skips automatically.
        res2 = process_track(
            audio,
            config,
            store=store,
            separator=_FakeSeparator(),
            aligner=_FakeAligner(),
        )
        assert res2.status == "skipped"


def test_pipeline_prefer_lrclib_fast_path(tmp_path: Path) -> None:
    audio = tmp_path / "fast.wav"
    _write_silent_wav(audio, duration_s=1.0)
    fake_lrc = LRCLibResult(
        track_name="Fast",
        artist_name="Artist",
        album_name="Album",
        duration_s=0.0,
        synced_lyrics="[00:01.00]Quick line",
        plain_lyrics="Quick line",
        duration_matched=True,
    )
    res = process_track(
        audio,
        PipelineConfig(formats=["lrc"], prefer_lrclib=True, no_separate=True),
        lrclib_client=_FakeLRCLib(fake_lrc),
    )
    assert res.status == "ok"
    assert res.source == "lrclib_synced"
    assert "[00:01.00]Quick line" in (tmp_path / "fast.lrc").read_text(encoding="utf-8")
