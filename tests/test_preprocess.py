"""Unit tests for lyrics preprocessing."""

from __future__ import annotations

from lyrsync.preprocess import normalize_text, preprocess_lyrics


def test_normalize_text_preserves_casing_and_punctuation() -> None:
    raw = "  \u201cDon\u2019t stop,\u201d she said\u2026\u00a0really!  "
    assert normalize_text(raw) == '"Don\'t stop," she said... really!'


def test_strip_section_headers_and_instrumental() -> None:
    raw = """
    [Verse 1]
    First line here
    Second line here

    (Instrumental)

    [Chorus]
    Sing it loud

    [Outro]
    Goodbye now
    """
    result = preprocess_lyrics(raw)
    assert result.lines == [
        "First line here",
        "Second line here",
        "Sing it loud",
        "Goodbye now",
    ]
    assert result.warnings == []


def test_expand_unambiguous_chorus_multiplier() -> None:
    raw = """
    [Verse 1]
    Walking down the road

    [Chorus]
    Hold on tight
    Through the night

    [Chorus x2]
    """
    result = preprocess_lyrics(raw)
    assert result.lines == [
        "Walking down the road",
        "Hold on tight",
        "Through the night",
        "Hold on tight",
        "Through the night",
        "Hold on tight",
        "Through the night",
    ]
    assert result.warnings == []


def test_ambiguous_multiplier_logs_warning() -> None:
    raw = """
    [Chorus x2]
    We begin again
    """
    result = preprocess_lyrics(raw)
    assert result.lines == ["We begin again"]
    assert len(result.warnings) == 1
    assert "no previous" in result.warnings[0].lower()
