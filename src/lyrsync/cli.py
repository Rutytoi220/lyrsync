"""Typer CLI entrypoint for lyrsync."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import typer

from lyrsync.db import DEFAULT_DB_PATH, StateStore
from lyrsync.exporters import parse_formats
from lyrsync.models import HashMode
from lyrsync.pipeline import PipelineConfig, process_track
from lyrsync.watcher import (
    install_stop_handlers,
    iter_audio_files,
    run_batch_scan,
    watch_library,
)

app = typer.Typer(
    name="lyrsync",
    help="Generate high-accuracy synced lyrics (LRC, ELRC, TTML) for local music libraries.",
    no_args_is_help=True,
)


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def sync(
    audio_file: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Path to audio track."
    ),
    lyrics: Path | None = typer.Option(
        None, "--lyrics", exists=True, dir_okay=False, help="Manual ground-truth lyrics file."
    ),
    formats: str = typer.Option(
        "lrc,elrc,ttml", "--formats", help="Comma-separated output formats (lrc,elrc,ttml)."
    ),
    no_separate: bool = typer.Option(
        False, "--no-separate", help="Skip vocal stem separation."
    ),
    keep_stems: bool = typer.Option(
        False, "--keep-stems", help="Keep temporary separated vocal stems."
    ),
    prefer_lrclib: bool = typer.Option(
        False, "--prefer-lrclib", help="Use LRCLIB synced lyrics directly when duration matches."
    ),
    allow_asr_fallback: bool = typer.Option(
        False, "--allow-asr-fallback", help="Run Whisper ASR if no lyrics are found."
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite existing sidecar files."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Log outputs without writing files."),
    embed: bool = typer.Option(
        False, "--embed", help="Stub option for embedding lyrics tags (disabled by default)."
    ),
    device: str = typer.Option(
        "auto", "--device", help="Inference device: auto, cpu, cuda, or mps."
    ),
    language: str = typer.Option("en", "--language", help="Language code for alignment."),
    hash_mode: HashMode = typer.Option(
        "fast", "--hash-mode", help="Audio fingerprint mode: fast or pcm."
    ),
    db: Path | None = typer.Option(
        None, "--db", help="Optional SQLite state database path to record this run."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Generate synced lyrics sidecar files for a single audio track."""
    _configure_logging(verbose)
    parsed_formats = parse_formats(formats)
    config = PipelineConfig(
        formats=parsed_formats,
        prefer_lrclib=prefer_lrclib,
        no_separate=no_separate,
        keep_stems=keep_stems,
        allow_asr_fallback=allow_asr_fallback,
        force=force,
        dry_run=dry_run,
        embed=embed,
        device=device,
        language=language,
        hash_mode=hash_mode,
        lyrics_file=lyrics,
    )

    if db is not None:
        with StateStore(db) as store:
            result = process_track(audio_file, config, store=store)
    else:
        result = process_track(audio_file, config)

    for warning in result.warnings:
        typer.echo(f"warning: {warning}", err=True)

    if result.status == "failed":
        typer.echo(f"FAILED: {result.file_path} — {result.error_message}", err=True)
        raise typer.Exit(code=1)

    typer.echo(
        f"{result.status.upper()}: {result.file_path} "
        f"(source={result.source or '-'}, confidence={result.confidence}, "
        f"files={[p.name for p in result.written_files]})"
    )


@app.command()
def scan(
    music_dir: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Root music library directory."
    ),
    watch: bool = typer.Option(
        False, "--watch", help="Stay running and watch for new/updated files."
    ),
    formats: str = typer.Option(
        "lrc,elrc", "--formats", help="Comma-separated output formats (lrc,elrc,ttml)."
    ),
    prefer_lrclib: bool = typer.Option(
        False, "--prefer-lrclib", help="Fast path: save LRCLIB synced lyrics directly."
    ),
    no_separate: bool = typer.Option(
        False, "--no-separate", help="Skip vocal stem separation."
    ),
    allow_asr_fallback: bool = typer.Option(
        False, "--allow-asr-fallback", help="Run Whisper ASR if no lyrics are found."
    ),
    force: bool = typer.Option(False, "--force", help="Reprocess even if already in DB."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Log outputs without writing files."),
    workers: int = typer.Option(1, "--workers", min=1, help="Number of worker threads."),
    device: str = typer.Option("auto", "--device", help="Device: auto, cpu, cuda, or mps."),
    hash_mode: HashMode = typer.Option(
        "fast", "--hash-mode", help="Audio fingerprint mode: fast or pcm."
    ),
    db: Path = typer.Option(
        DEFAULT_DB_PATH, "--db", help="Path to SQLite state database."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Scan a music directory incrementally and optionally watch for changes."""
    _configure_logging(verbose)
    parsed_formats = parse_formats(formats)
    config = PipelineConfig(
        formats=parsed_formats,
        prefer_lrclib=prefer_lrclib,
        no_separate=no_separate,
        allow_asr_fallback=allow_asr_fallback,
        force=force,
        dry_run=dry_run,
        device=device,
        hash_mode=hash_mode,
    )

    stop_event = threading.Event()
    install_stop_handlers(stop_event)

    with StateStore(db) as store:
        files = iter_audio_files(music_dir)
        typer.echo(f"Found {len(files)} audio file(s) in {music_dir}")

        def _worker(path: Path) -> None:
            res = process_track(path, config, store=store)
            typer.echo(f"[{res.status}] {res.file_path.name} (source={res.source or '-'})")

        run_batch_scan(files, _worker, workers=workers, stop_event=stop_event)

        if watch and not stop_event.is_set():
            watch_library(music_dir, _worker, stop_event=stop_event)


@app.command()
def status(
    needs_review: bool = typer.Option(
        False, "--needs-review", help="List only tracks flagged as needs_review."
    ),
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db", help="Path to SQLite state database."),
) -> None:
    """Display library processing status from the SQLite database."""
    with StateStore(db) as store:
        counts = store.summary()
        typer.echo(
            f"total={counts['total']} ok={counts['ok']} "
            f"needs_review={counts['needs_review']} skipped={counts['skipped']} "
            f"failed={counts['failed']}"
        )
        if needs_review:
            records = store.list_tracks(status="needs_review")
            for rec in records:
                conf = f"{rec.confidence:.2f}" if rec.confidence is not None else "-"
                typer.echo(f"  {rec.file_path} (source={rec.source}, confidence={conf})")


@app.command("export-review")
def export_review(
    db: Path = typer.Option(DEFAULT_DB_PATH, "--db", help="Path to SQLite state database."),
    output: Path = typer.Option(
        Path("report.json"), "--output", help="Output JSON report path."
    ),
) -> None:
    """Export needs_review and failed tracks to a JSON report."""
    with StateStore(db) as store:
        payload = store.export_review_report(output)
    typer.echo(f"Exported {len(payload)} track(s) to {output}")


if __name__ == "__main__":
    app()
