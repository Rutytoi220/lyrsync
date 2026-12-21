"""Plain lyrics preprocessing before forced alignment."""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Matches standalone section headers such as:
# [Verse 1], [Chorus], [Outro], [Bridge x2], (Instrumental), (Solo)
_SECTION_HEADER_RE = re.compile(
    r"^\s*[\[(]\s*"
    r"(?P<label>(?:intro|verse|pre[- ]?chorus|chorus|post[- ]?chorus|bridge|outro|"
    r"hook|refrain|interlude|solo|guitar solo|instrumental|spoken|rap|breakdown|coda|tag|ending)"
    r"(?:\s+\d+)?)"
    r"(?:\s*[x×]\s*(?P<mult>\d+))?"
    r"\s*[\])]\s*$",
    re.IGNORECASE,
)

# Also catch generic standalone bracketed directives like [Repeat Chorus] or [x2]
_GENERIC_MULTIPLIER_RE = re.compile(
    r"^\s*[\[(]\s*(?:repeat\s+)?(?P<label>[a-z][a-z\s\-]*?\d*)\s*[x×]\s*(?P<mult>\d+)\s*[\])]\s*$",
    re.IGNORECASE,
)
_INLINE_INSTRUMENTAL_RE = re.compile(r"^\s*[\[(]\s*instrumental\s*[\])]\s*$", re.IGNORECASE)

_SMART_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
    }
)


@dataclass(slots=True)
class PreprocessResult:
    """Cleaned lyric lines preserving display casing and punctuation."""

    lines: list[str]
    warnings: list[str] = field(default_factory=list)


def normalize_text(text: str) -> str:
    """Normalize Unicode, smart quotes, and whitespace while keeping casing and punctuation."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.translate(_SMART_TRANSLATION)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    return normalized.strip()


def _canonical_section_key(label: str) -> str:
    base = re.sub(r"\s+\d+$", "", label.strip().lower())
    base = re.sub(r"[\s\-]+", " ", base)
    return base


def preprocess_lyrics(raw_lyrics: str) -> PreprocessResult:
    """Strip section headers, expand unambiguous multipliers, and normalize text."""
    lines_out: list[str] = []
    warnings: list[str] = []

    section_blocks: dict[str, list[str]] = {}
    current_key: str | None = None
    current_block: list[str] = []

    def flush_block() -> None:
        nonlocal current_key, current_block
        if current_key is not None and current_block:
            section_blocks[current_key] = list(current_block)
        current_key = None
        current_block = []

    for raw_line in raw_lyrics.splitlines():
        normalized = normalize_text(raw_line)
        if not normalized:
            flush_block()
            continue

        if _INLINE_INSTRUMENTAL_RE.match(normalized):
            flush_block()
            continue

        sec_match = _SECTION_HEADER_RE.match(normalized) or _GENERIC_MULTIPLIER_RE.match(normalized)
        if sec_match:
            label = sec_match.group("label")
            mult_str = sec_match.group("mult")
            key = _canonical_section_key(label)
            flush_block()

            if mult_str is not None:
                mult = int(mult_str)
                if mult < 1:
                    warnings.append(f"Ignoring non-positive multiplier header: {normalized!r}")
                    continue
                previous = section_blocks.get(key)
                if previous:
                    # Expand multiplier: repeat the previous matching section block `mult` times
                    for _ in range(mult):
                        lines_out.extend(previous)
                else:
                    msg = (
                        f"Cannot expand multiplier header {normalized!r}: "
                        f"no previous {key!r} block found."
                    )
                    warnings.append(msg)
                    logger.warning(msg)
                continue

            # Regular section header: start tracking lines for future unambiguous expansion
            current_key = key
            current_block = []
            continue

        # Regular lyric line
        lines_out.append(normalized)
        if current_key is not None:
            current_block.append(normalized)

    flush_block()
    return PreprocessResult(lines=lines_out, warnings=warnings)
