"""Confidence scoring and timing anomaly detection."""

from __future__ import annotations

from lyrsync.models import (
    ConfidenceAnomaly,
    ConfidenceReport,
    LyricsDocument,
    VocalSegment,
)

DEFAULT_MAX_WORD_DURATION_S = 4.0
DEFAULT_MIN_CONFIDENCE = 0.55
DEFAULT_MIN_VAD_COVERAGE = 0.50


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((s, e) for s, e in intervals if e > s)
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _intersection_duration(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> float:
    total = 0.0
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if end > start:
            total += end - start
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def evaluate_confidence(
    doc: LyricsDocument,
    *,
    vad_segments: list[VocalSegment] | None = None,
    max_word_duration_s: float = DEFAULT_MAX_WORD_DURATION_S,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_vad_coverage: float = DEFAULT_MIN_VAD_COVERAGE,
) -> ConfidenceReport:
    """Analyze per-word/line confidence and detect timing or coverage anomalies."""
    anomalies: list[ConfidenceAnomaly] = []
    word_scores: list[float] = []
    line_scores: list[float] = []
    word_count = 0

    prev_line_start = -1.0
    prev_word_end = -1.0

    for line_idx, line in enumerate(doc.lines):
        if line.start_s < 0 or line.end_s < 0:
            anomalies.append(
                ConfidenceAnomaly(
                    code="negative_timestamp",
                    message=(
                        f"Line {line_idx} has negative timestamp "
                        f"({line.start_s:.3f}s - {line.end_s:.3f}s)."
                    ),
                    line_index=line_idx,
                )
            )
        if line.end_s < line.start_s:
            anomalies.append(
                ConfidenceAnomaly(
                    code="inverted_line_range",
                    message=(
                        f"Line {line_idx} end ({line.end_s:.3f}s) "
                        f"precedes start ({line.start_s:.3f}s)."
                    ),
                    line_index=line_idx,
                )
            )
        if line.start_s < prev_line_start:
            anomalies.append(
                ConfidenceAnomaly(
                    code="non_monotonic_line",
                    message=(
                        f"Line {line_idx} start ({line.start_s:.3f}s) "
                        f"precedes previous line start ({prev_line_start:.3f}s)."
                    ),
                    line_index=line_idx,
                )
            )
        prev_line_start = max(prev_line_start, line.start_s)

        if line.confidence is not None:
            line_scores.append(max(0.0, min(1.0, line.confidence)))

        for word_idx, word in enumerate(line.words):
            word_count += 1
            if word.start_s < 0 or word.end_s < 0:
                anomalies.append(
                    ConfidenceAnomaly(
                        code="negative_timestamp",
                        message=(
                            f"Word '{word.text}' has negative timestamp "
                            f"({word.start_s:.3f}s - {word.end_s:.3f}s)."
                        ),
                        line_index=line_idx,
                        word_index=word_idx,
                    )
                )
            if word.end_s < word.start_s:
                anomalies.append(
                    ConfidenceAnomaly(
                        code="inverted_word_range",
                        message=(
                            f"Word '{word.text}' end ({word.end_s:.3f}s) "
                            f"precedes start ({word.start_s:.3f}s)."
                        ),
                        line_index=line_idx,
                        word_index=word_idx,
                    )
                )
            if word.start_s < prev_word_end - 1e-6:
                anomalies.append(
                    ConfidenceAnomaly(
                        code="non_monotonic_word",
                        message=(
                            f"Word '{word.text}' start ({word.start_s:.3f}s) overlaps/precedes "
                            f"previous word end ({prev_word_end:.3f}s)."
                        ),
                        line_index=line_idx,
                        word_index=word_idx,
                    )
                )
            prev_word_end = max(prev_word_end, word.end_s)

            if word.duration_s > max_word_duration_s:
                anomalies.append(
                    ConfidenceAnomaly(
                        code="word_too_long",
                        message=(
                            f"Word '{word.text}' lasts {word.duration_s:.2f}s "
                            f"(exceeds {max_word_duration_s:.2f}s)."
                        ),
                        line_index=line_idx,
                        word_index=word_idx,
                    )
                )

            if word.confidence is not None:
                word_scores.append(max(0.0, min(1.0, word.confidence)))

    if not doc.lines:
        anomalies.append(
            ConfidenceAnomaly(code="empty_lyrics", message="No lyric lines were produced.")
        )

    vad_coverage: float | None = None
    if vad_segments:
        merged_vad = _merge_intervals([(seg.start_s, seg.end_s) for seg in vad_segments])
        vad_total = sum(e - s for s, e in merged_vad)
        if vad_total > 0:
            lyric_intervals = _merge_intervals([(ln.start_s, ln.end_s) for ln in doc.lines])
            covered = _intersection_duration(merged_vad, lyric_intervals)
            vad_coverage = max(0.0, min(1.0, covered / vad_total))
            if vad_coverage < min_vad_coverage:
                anomalies.append(
                    ConfidenceAnomaly(
                        code="low_vad_coverage",
                        message=(
                            f"Lyric coverage over detected vocal activity is {vad_coverage:.1%} "
                            f"(below {min_vad_coverage:.1%})."
                        ),
                    )
                )

    if word_scores:
        base_score = sum(word_scores) / len(word_scores)
    elif line_scores:
        base_score = sum(line_scores) / len(line_scores)
    elif doc.lines:
        base_score = 0.75
    else:
        base_score = 0.0

    # Penalize severe anomalies moderately so low-quality alignments drop below threshold.
    penalty = min(0.6, 0.08 * len(anomalies))
    final_score = max(0.0, min(1.0, round(base_score - penalty, 4)))

    needs_review = (
        doc.source == "asr_fallback"
        or final_score < min_confidence
        or any(
            a.code
            in {
                "negative_timestamp",
                "inverted_line_range",
                "inverted_word_range",
                "non_monotonic_line",
                "non_monotonic_word",
                "word_too_long",
                "low_vad_coverage",
                "empty_lyrics",
            }
            for a in anomalies
        )
    )

    return ConfidenceReport(
        score=final_score,
        needs_review=needs_review,
        anomalies=anomalies,
        word_count=word_count,
        line_count=len(doc.lines),
        vad_coverage=vad_coverage,
    )
