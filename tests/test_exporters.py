"""Unit tests for LRC, ELRC, and TTML exporters."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from lyrsync.exporters import (
    export_sidecars,
    parse_formats,
    render_elrc,
    render_lrc,
    render_ttml,
    validate_monotonic,
)
from lyrsync.models import LineTiming, LyricsDocument, WordTiming


def _sample_doc() -> LyricsDocument:
    return LyricsDocument(
        title="Test Song",
        artist="Test Artist",
        album="Test Album",
        source="aligned",
        language="en",
        duration_s=12.0,
        lines=[
            LineTiming(
                text="Hello world",
                start_s=1.25,
                end_s=2.80,
                confidence=0.92,
                words=[
                    WordTiming(text="Hello", start_s=1.25, end_s=1.90, confidence=0.90),
                    WordTiming(text="world", start_s=2.00, end_s=2.80, confidence=0.94),
                ],
            ),
            LineTiming(
                text="Sing along",
                start_s=3.50,
                end_s=5.10,
                confidence=0.88,
                words=[
                    WordTiming(text="Sing", start_s=3.50, end_s=4.20, confidence=0.87),
                    WordTiming(text="along", start_s=4.30, end_s=5.10, confidence=0.89),
                ],
            ),
        ],
    )


def test_parse_formats() -> None:
    assert parse_formats("lrc, elrc, ttml, lrc") == ["lrc", "elrc", "ttml"]
    with pytest.raises(ValueError, match="Unsupported"):
        parse_formats("lrc,srt")


def test_render_lrc_and_elrc() -> None:
    doc = _sample_doc()
    lrc = render_lrc(doc)
    assert "[ti:Test Song]" in lrc
    assert "[ar:Test Artist]" in lrc
    assert "[00:01.25]Hello world" in lrc
    assert "[00:03.50]Sing along" in lrc

    elrc = render_elrc(doc)
    assert "[00:01.25]<00:01.25>Hello <00:02.00>world" in elrc
    assert "[00:03.50]<00:03.50>Sing <00:04.30>along" in elrc


def test_render_valid_ttml_xml() -> None:
    doc = _sample_doc()
    ttml = render_ttml(doc)
    root = ET.fromstring(ttml)
    ns = {"tt": "http://www.w3.org/ns/ttml"}
    paragraphs = root.findall(".//tt:p", ns)
    assert len(paragraphs) == 2
    assert paragraphs[0].attrib["begin"] == "00:00:01.250"
    assert paragraphs[0].attrib["end"] == "00:00:02.800"
    spans = paragraphs[0].findall("tt:span", ns)
    assert [s.text for s in spans] == ["Hello", "world"]


def test_validate_monotonic_detects_non_monotonic_timestamps() -> None:
    doc = _sample_doc()
    assert validate_monotonic(doc) == []

    doc.lines[1].start_s = 0.5
    issues = validate_monotonic(doc)
    assert any("not monotonic" in msg for msg in issues)


def test_export_sidecars_no_silent_overwrite(tmp_path: Path) -> None:
    audio = tmp_path / "song.flac"
    audio.write_bytes(b"fake-audio")
    lrc_path = tmp_path / "song.lrc"
    lrc_path.write_text("existing", encoding="utf-8")

    doc = _sample_doc()
    written = export_sidecars(audio, doc, ["lrc", "elrc"], force=False)
    assert written == [tmp_path / "song.elrc"]
    assert lrc_path.read_text(encoding="utf-8") == "existing"

    written_forced = export_sidecars(audio, doc, ["lrc"], force=True)
    assert written_forced == [lrc_path]
    assert "[00:01.25]Hello world" in lrc_path.read_text(encoding="utf-8")


def test_export_sidecars_skips_elrc_without_word_timings(tmp_path: Path) -> None:
    audio = tmp_path / "line_only.flac"
    audio.write_bytes(b"fake-audio")
    doc = LyricsDocument(
        title="Line Only",
        artist="Artist",
        source="lrclib_synced",
        lines=[LineTiming(text="Just a line", start_s=1.0, end_s=3.0, words=[])],
    )

    written = export_sidecars(audio, doc, ["lrc", "elrc"], force=True)
    assert written == [tmp_path / "line_only.lrc"]
    assert not (tmp_path / "line_only.elrc").exists()
