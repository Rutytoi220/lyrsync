"""Unit tests for confidence scoring, anomalies, and VAD gating."""

from __future__ import annotations

from lyrsync.align import apply_vad_gating
from lyrsync.confidence import evaluate_confidence
from lyrsync.models import LineTiming, LyricsDocument, VocalSegment, WordTiming


def test_clean_alignment_passes_confidence() -> None:
    doc = LyricsDocument(
        source="aligned",
        lines=[
            LineTiming(
                text="Hello world",
                start_s=1.0,
                end_s=2.5,
                words=[
                    WordTiming("Hello", 1.0, 1.7, confidence=0.92),
                    WordTiming("world", 1.8, 2.5, confidence=0.90),
                ],
            )
        ],
    )
    report = evaluate_confidence(doc, vad_segments=[VocalSegment(1.0, 2.5)])
    assert report.needs_review is False
    assert report.anomalies == []
    assert report.score > 0.85
    assert report.vad_coverage == 1.0


def test_flags_word_too_long_and_negative_timestamp() -> None:
    doc = LyricsDocument(
        source="aligned",
        lines=[
            LineTiming(
                text="Whoa forever",
                start_s=-0.5,
                end_s=6.0,
                words=[
                    WordTiming("Whoa", -0.5, 0.2, confidence=0.9),
                    WordTiming("forever", 0.3, 6.0, confidence=0.9),
                ],
            )
        ],
    )
    report = evaluate_confidence(doc, max_word_duration_s=4.0)
    codes = {a.code for a in report.anomalies}
    assert "negative_timestamp" in codes
    assert "word_too_long" in codes
    assert report.needs_review is True


def test_asr_fallback_always_needs_review() -> None:
    doc = LyricsDocument(
        source="asr_fallback",
        lines=[LineTiming(text="Guessed lyric", start_s=1.0, end_s=2.0, confidence=0.99)],
    )
    report = evaluate_confidence(doc)
    assert report.needs_review is True


def test_apply_vad_gating_clamps_word_across_silence() -> None:
    doc = LyricsDocument(
        source="aligned",
        lines=[
            LineTiming(
                text="Hold",
                start_s=1.0,
                end_s=12.0,
                words=[WordTiming("Hold", 1.0, 12.0, confidence=0.8)],
            )
        ],
    )
    gated = apply_vad_gating(doc, [VocalSegment(0.8, 2.0)])
    assert gated.lines[0].words[0].end_s <= 2.25
    assert gated.lines[0].end_s <= 2.25
