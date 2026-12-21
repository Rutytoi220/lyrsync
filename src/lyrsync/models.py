"""Shared domain models for the lyrsync pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

TrackStatus = Literal["ok", "needs_review", "skipped", "failed"]
LyricsSource = Literal["lrclib_synced", "aligned", "asr_fallback"]
ExportFormat = Literal["lrc", "elrc", "ttml"]
HashMode = Literal["fast", "pcm"]


@dataclass(slots=True)
class TrackMetadata:
    """Extracted audio metadata and deterministic fingerprint."""

    file_path: Path
    title: str
    artist: str
    album: str
    duration_ms: int
    audio_hash: str
    hash_mode: HashMode = "fast"


@dataclass(slots=True)
class WordTiming:
    """Timed word unit inside a lyric line."""

    text: str
    start_s: float
    end_s: float
    confidence: float | None = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(slots=True)
class LineTiming:
    """Timed lyric line containing optional word-level timings."""

    text: str
    start_s: float
    end_s: float
    words: list[WordTiming] = field(default_factory=list)
    confidence: float | None = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(slots=True)
class VocalSegment:
    """Detected vocal activity interval in seconds."""

    start_s: float
    end_s: float


@dataclass(slots=True)
class LyricsDocument:
    """Structured synced lyrics document ready for validation and export."""

    lines: list[LineTiming]
    source: LyricsSource
    language: str | None = None
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    duration_s: float | None = None


@dataclass(slots=True)
class ConfidenceAnomaly:
    """Single detected timing or coverage anomaly."""

    code: str
    message: str
    line_index: int | None = None
    word_index: int | None = None


@dataclass(slots=True)
class ConfidenceReport:
    """Aggregated confidence and anomaly analysis for a LyricsDocument."""

    score: float
    needs_review: bool
    anomalies: list[ConfidenceAnomaly] = field(default_factory=list)
    word_count: int = 0
    line_count: int = 0
    vad_coverage: float | None = None


@dataclass(slots=True)
class TrackRecord:
    """SQLite state record keyed by deterministic audio hash."""

    audio_hash: str
    file_path: str
    status: TrackStatus
    source: LyricsSource | None
    confidence: float | None
    updated_at: str
    error_message: str | None = None


@dataclass(slots=True)
class PipelineResult:
    """Outcome of processing a single track through the pipeline."""

    file_path: Path
    audio_hash: str
    status: TrackStatus
    source: LyricsSource | None = None
    confidence: float | None = None
    written_files: list[Path] = field(default_factory=list)
    anomalies: list[ConfidenceAnomaly] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None
