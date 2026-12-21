"""End-to-end single-track processing pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from lyrsync.align import (
    Aligner,
    ASRTranscriber,
    CTCForcedAligner,
    FasterWhisperFallback,
    detect_vad_segments,
)
from lyrsync.confidence import evaluate_confidence
from lyrsync.db import StateStore
from lyrsync.exporters import export_sidecars, has_existing_sidecar
from lyrsync.lrclib import LRCLibClient, parse_lrc_text
from lyrsync.metadata import extract_metadata
from lyrsync.models import ExportFormat, HashMode, PipelineResult, VocalSegment
from lyrsync.preprocess import preprocess_lyrics
from lyrsync.separate import (
    DemucsSeparator,
    NoOpSeparator,
    VocalSeparator,
    managed_work_dir,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineConfig:
    """Configuration options controlling a lyrsync pipeline run."""

    formats: list[ExportFormat] = field(default_factory=lambda: ["lrc", "elrc"])
    prefer_lrclib: bool = False
    lrclib_tolerance_s: float = 2.0
    no_separate: bool = False
    keep_stems: bool = False
    allow_asr_fallback: bool = False
    force: bool = False
    dry_run: bool = False
    embed: bool = False
    device: str = "auto"
    language: str = "en"
    hash_mode: HashMode = "fast"
    max_word_duration_s: float = 4.0
    min_confidence: float = 0.55
    work_dir: Path | None = None
    lyrics_file: Path | None = None


def process_track(
    audio_path: Path,
    config: PipelineConfig,
    *,
    store: StateStore | None = None,
    lrclib_client: LRCLibClient | None = None,
    separator: VocalSeparator | None = None,
    aligner: Aligner | None = None,
    asr: ASRTranscriber | None = None,
    vad_segments_override: list[VocalSegment] | None = None,
) -> PipelineResult:
    """Run metadata -> LRCLIB/manual -> preprocess -> separate -> align -> score -> export."""
    resolved_audio = audio_path.expanduser().resolve()
    meta = extract_metadata(resolved_audio, hash_mode=config.hash_mode)

    if store is not None and store.should_skip(meta.audio_hash, force=config.force):
        logger.info(
            "Skipping already processed track (hash=%s): %s",
            meta.audio_hash[:10],
            resolved_audio,
        )
        return PipelineResult(
            file_path=resolved_audio,
            audio_hash=meta.audio_hash,
            status="skipped",
        )

    existing = has_existing_sidecar(resolved_audio, config.formats)
    if existing and len(existing) == len(config.formats) and not config.force:
        logger.info("All requested sidecars already exist for %s; skipping.", resolved_audio)
        if store is not None and not config.dry_run:
            store.upsert(
                audio_hash=meta.audio_hash,
                file_path=resolved_audio,
                status="skipped",
                source=None,
                confidence=None,
                error_message="Existing sidecar files present (use --force to overwrite).",
            )
        return PipelineResult(
            file_path=resolved_audio,
            audio_hash=meta.audio_hash,
            status="skipped",
            warnings=["Existing sidecar files present; pass --force to overwrite."],
        )

    warnings: list[str] = []
    duration_s = meta.duration_ms / 1000.0 if meta.duration_ms > 0 else None
    client = lrclib_client or LRCLibClient(duration_tolerance_s=config.lrclib_tolerance_s)

    try:
        plain_lyrics: str | None = None
        doc = None

        if config.lyrics_file is not None:
            plain_lyrics = config.lyrics_file.expanduser().read_text(encoding="utf-8")
        else:
            lrc_res = client.fetch(meta)
            if lrc_res is not None:
                if lrc_res.instrumental:
                    warnings.append("LRCLIB marks this track as instrumental.")
                if (
                    config.prefer_lrclib
                    and lrc_res.synced_lyrics
                    and lrc_res.duration_matched
                ):
                    doc = parse_lrc_text(
                        lrc_res.synced_lyrics,
                        duration_s=duration_s,
                        title=meta.title,
                        artist=meta.artist,
                        album=meta.album,
                    )
                elif lrc_res.plain_lyrics:
                    plain_lyrics = lrc_res.plain_lyrics
                elif lrc_res.synced_lyrics and lrc_res.duration_matched:
                    # Use synced text stripped of timestamps as ground truth for alignment.
                    parsed = parse_lrc_text(lrc_res.synced_lyrics, duration_s=duration_s)
                    plain_lyrics = "\n".join(line.text for line in parsed.lines)

        vad_segments: list[VocalSegment] = vad_segments_override or []

        if doc is None:
            if plain_lyrics is None and not config.allow_asr_fallback:
                raise RuntimeError(
                    "No ground-truth lyrics found locally or on LRCLIB. "
                    "Pass --lyrics FILE or enable --allow-asr-fallback."
                )

            active_separator = separator or (
                NoOpSeparator() if config.no_separate else DemucsSeparator(device=config.device)
            )
            with managed_work_dir(
                base_dir=config.work_dir, keep_stems=config.keep_stems
            ) as work_dir:
                vocal_audio = active_separator.separate(resolved_audio, work_dir)
                if vad_segments_override is None:
                    vad_segments = detect_vad_segments(vocal_audio, device="cpu")

                if plain_lyrics is not None:
                    prep = preprocess_lyrics(plain_lyrics)
                    warnings.extend(prep.warnings)
                    if not prep.lines:
                        raise ValueError("Preprocessed lyrics are empty.")
                    active_aligner = aligner or CTCForcedAligner(device=config.device)
                    doc = active_aligner.align(
                        vocal_audio,
                        prep.lines,
                        language=config.language,
                        vad_segments=vad_segments,
                        title=meta.title,
                        artist=meta.artist,
                        album=meta.album,
                        duration_s=duration_s,
                    )
                else:
                    active_asr = asr or FasterWhisperFallback(device=config.device)
                    doc = active_asr.transcribe(
                        vocal_audio,
                        language=config.language or None,
                        title=meta.title,
                        artist=meta.artist,
                        album=meta.album,
                        duration_s=duration_s,
                    )
                    warnings.append("Generated via ASR fallback; marked needs_review=true.")

        report = evaluate_confidence(
            doc,
            vad_segments=vad_segments or None,
            max_word_duration_s=config.max_word_duration_s,
            min_confidence=config.min_confidence,
        )
        status = "needs_review" if report.needs_review else "ok"

        written = export_sidecars(
            resolved_audio,
            doc,
            config.formats,
            force=config.force,
            dry_run=config.dry_run,
            embed=config.embed,
        )

        if store is not None and not config.dry_run:
            store.upsert(
                audio_hash=meta.audio_hash,
                file_path=resolved_audio,
                status=status,
                source=doc.source,
                confidence=report.score,
                error_message="; ".join(a.message for a in report.anomalies) or None,
            )

        return PipelineResult(
            file_path=resolved_audio,
            audio_hash=meta.audio_hash,
            status=status,
            source=doc.source,
            confidence=report.score,
            written_files=written,
            anomalies=report.anomalies,
            warnings=warnings,
        )
    except Exception as exc:
        logger.error("Failed processing %s: %s", resolved_audio, exc)
        if store is not None and not config.dry_run:
            store.upsert(
                audio_hash=meta.audio_hash,
                file_path=resolved_audio,
                status="failed",
                source=None,
                confidence=None,
                error_message=str(exc),
            )
        return PipelineResult(
            file_path=resolved_audio,
            audio_hash=meta.audio_hash,
            status="failed",
            warnings=warnings,
            error_message=str(exc),
        )
