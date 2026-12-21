"""Multi-format sidecar exporters: LRC, Enhanced LRC (ELRC), and TTML."""

from __future__ import annotations

import logging
from pathlib import Path
from xml.etree import ElementTree as ET

from lyrsync.models import ExportFormat, LineTiming, LyricsDocument

logger = logging.getLogger(__name__)

VALID_FORMATS: tuple[ExportFormat, ...] = ("lrc", "elrc", "ttml")
TTML_NS = "http://www.w3.org/ns/ttml"
TTS_NS = "http://www.w3.org/ns/ttml#styling"
TTM_NS = "http://www.w3.org/ns/ttml#metadata"


def parse_formats(formats_arg: str) -> list[ExportFormat]:
    """Parse a comma-separated format string (e.g. 'lrc,elrc,ttml')."""
    result: list[ExportFormat] = []
    for raw in formats_arg.split(","):
        fmt = raw.strip().lower()
        if not fmt:
            continue
        if fmt not in VALID_FORMATS:
            raise ValueError(
                f"Unsupported export format {fmt!r}. Valid formats: {', '.join(VALID_FORMATS)}."
            )
        if fmt not in result:
            result.append(fmt)  # type: ignore[arg-type]
    if not result:
        raise ValueError("At least one export format must be specified.")
    return result


def format_lrc_timestamp(seconds: float) -> str:
    """Format seconds as [mm:ss.xx] (centiseconds)."""
    clamped = max(0.0, seconds)
    total_cs = int(round(clamped * 100))
    minutes, rem_cs = divmod(total_cs, 6000)
    secs, cs = divmod(rem_cs, 100)
    return f"[{minutes:02d}:{secs:02d}.{cs:02d}]"


def format_elrc_word_timestamp(seconds: float) -> str:
    """Format seconds as <mm:ss.xx> for Enhanced LRC word tags."""
    clamped = max(0.0, seconds)
    total_cs = int(round(clamped * 100))
    minutes, rem_cs = divmod(total_cs, 6000)
    secs, cs = divmod(rem_cs, 100)
    return f"<{minutes:02d}:{secs:02d}.{cs:02d}>"


def format_ttml_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm for TTML XML."""
    clamped = max(0.0, seconds)
    total_ms = int(round(clamped * 1000))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def validate_monotonic(doc: LyricsDocument) -> list[str]:
    """Return a list of monotonicity/bounds issues found in doc."""
    issues: list[str] = []
    prev_line_start = -1.0
    prev_word_start = -1.0

    for i, line in enumerate(doc.lines):
        if line.start_s < 0 or line.end_s < 0:
            issues.append(f"Line {i} has negative timestamp.")
        if line.end_s < line.start_s:
            issues.append(f"Line {i} end precedes start.")
        if line.start_s < prev_line_start:
            issues.append(f"Line {i} start is not monotonic.")
        prev_line_start = line.start_s

        for j, word in enumerate(line.words):
            if word.start_s < 0 or word.end_s < 0:
                issues.append(f"Line {i} word {j} has negative timestamp.")
            if word.end_s < word.start_s:
                issues.append(f"Line {i} word {j} end precedes start.")
            if word.start_s < prev_word_start:
                issues.append(f"Line {i} word {j} start is not monotonic.")
            prev_word_start = word.start_s
    return issues


def _build_metadata_headers(doc: LyricsDocument) -> list[str]:
    headers: list[str] = []
    if doc.title:
        headers.append(f"[ti:{doc.title}]")
    if doc.artist:
        headers.append(f"[ar:{doc.artist}]")
    if doc.album:
        headers.append(f"[al:{doc.album}]")
    headers.append(f"[by:lyrsync ({doc.source})]")
    return headers


def render_lrc(doc: LyricsDocument) -> str:
    """Render standard line-synced LRC suitable for Swing Music and general players."""
    out = _build_metadata_headers(doc)
    for line in doc.lines:
        out.append(f"{format_lrc_timestamp(line.start_s)}{line.text}")
    return "\n".join(out) + "\n"


def _render_elrc_line(line: LineTiming) -> str:
    line_tag = format_lrc_timestamp(line.start_s)
    if not line.words:
        return f"{line_tag}{line.text}"
    parts = [f"{format_elrc_word_timestamp(w.start_s)}{w.text}" for w in line.words]
    return f"{line_tag}{' '.join(parts)}"


def render_elrc(doc: LyricsDocument) -> str:
    """Render Enhanced LRC with word-level timestamps suitable for Navidrome."""
    out = _build_metadata_headers(doc)
    for line in doc.lines:
        out.append(_render_elrc_line(line))
    return "\n".join(out) + "\n"


def render_ttml(doc: LyricsDocument) -> str:
    """Render valid TTML XML with <p> lines and word-level <span> elements."""
    ET.register_namespace("", TTML_NS)
    ET.register_namespace("tts", TTS_NS)
    ET.register_namespace("ttm", TTM_NS)

    attrs: dict[str, str] = {}
    if doc.language:
        attrs["xml:lang"] = doc.language
    root = ET.Element(f"{{{TTML_NS}}}tt", attrs)

    head = ET.SubElement(root, f"{{{TTML_NS}}}head")
    metadata = ET.SubElement(head, f"{{{TTML_NS}}}metadata")
    if doc.title:
        title_el = ET.SubElement(metadata, f"{{{TTM_NS}}}title")
        title_el.text = doc.title
    if doc.artist:
        agent_el = ET.SubElement(metadata, f"{{{TTM_NS}}}agent", {"type": "person", "xml:id": "v1"})
        name_el = ET.SubElement(agent_el, f"{{{TTM_NS}}}name")
        name_el.text = doc.artist

    body = ET.SubElement(root, f"{{{TTML_NS}}}body")
    div_attrs: dict[str, str] = {}
    if doc.lines:
        div_attrs["begin"] = format_ttml_timestamp(doc.lines[0].start_s)
        div_attrs["end"] = format_ttml_timestamp(max(ln.end_s for ln in doc.lines))
    div = ET.SubElement(body, f"{{{TTML_NS}}}div", div_attrs)

    for line in doc.lines:
        p = ET.SubElement(
            div,
            f"{{{TTML_NS}}}p",
            {
                "begin": format_ttml_timestamp(line.start_s),
                "end": format_ttml_timestamp(max(line.start_s, line.end_s)),
            },
        )
        if line.words:
            for idx, word in enumerate(line.words):
                span = ET.SubElement(
                    p,
                    f"{{{TTML_NS}}}span",
                    {
                        "begin": format_ttml_timestamp(word.start_s),
                        "end": format_ttml_timestamp(max(word.start_s, word.end_s)),
                    },
                )
                span.text = word.text
                if idx + 1 < len(line.words):
                    span.tail = " "
        else:
            p.text = line.text

    ET.indent(root, space="  ")
    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return xml_bytes.decode("utf-8") + "\n"


def render_format(doc: LyricsDocument, fmt: ExportFormat) -> str:
    if fmt == "lrc":
        return render_lrc(doc)
    if fmt == "elrc":
        return render_elrc(doc)
    if fmt == "ttml":
        return render_ttml(doc)
    raise ValueError(f"Unsupported export format: {fmt!r}")


def sidecar_path(audio_path: Path, fmt: ExportFormat) -> Path:
    return audio_path.with_suffix(f".{fmt}")


def has_existing_sidecar(audio_path: Path, formats: list[ExportFormat]) -> list[Path]:
    return [
        sidecar_path(audio_path, fmt)
        for fmt in formats
        if sidecar_path(audio_path, fmt).exists()
    ]


def has_word_timings(doc: LyricsDocument) -> bool:
    """Return True if at least one lyric line includes word-level timings."""
    return any(line.words for line in doc.lines)


def export_sidecars(
    audio_path: Path,
    doc: LyricsDocument,
    formats: list[ExportFormat],
    *,
    force: bool = False,
    dry_run: bool = False,
    embed: bool = False,
) -> list[Path]:
    """Write requested sidecar files next to audio_path without silent overwrites."""
    if embed:
        logger.warning(
            "--embed is a stub in v0.1 and disabled by default; skipping tag embedding for %s.",
            audio_path,
        )

    written: list[Path] = []
    for fmt in formats:
        if fmt == "elrc" and not has_word_timings(doc):
            logger.debug(
                "Skipping .elrc export for %s: no word-level timings available.",
                audio_path,
            )
            continue
        target = sidecar_path(audio_path, fmt)
        if target.exists() and not force:
            logger.info("Skipping existing sidecar (use --force to overwrite): %s", target)
            continue
        content = render_format(doc, fmt)
        if dry_run:
            logger.info("[dry-run] Would write %s (%d bytes)", target, len(content.encode("utf-8")))
            written.append(target)
            continue
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return written
