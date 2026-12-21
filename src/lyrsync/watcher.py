"""Directory scanner, signal handling, and optional watchdog library daemon."""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from lyrsync.metadata import is_audio_file

logger = logging.getLogger(__name__)


def iter_audio_files(music_dir: Path) -> list[Path]:
    """Recursively collect supported audio files sorted deterministically."""
    root = music_dir.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Music directory not found: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and is_audio_file(p))


def install_stop_handlers(stop_event: threading.Event) -> None:
    """Register SIGINT and SIGTERM handlers that trigger a graceful shutdown."""

    def _handle(signum: int, frame: Any) -> None:
        logger.info("Received signal %d; shutting down gracefully after active track(s)...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)


def run_batch_scan(
    files: list[Path],
    worker_fn: Callable[[Path], Any],
    *,
    workers: int = 1,
    stop_event: threading.Event | None = None,
) -> list[Any]:
    """Process a batch of audio files with bounded concurrency and graceful stop."""
    results: list[Any] = []
    if workers <= 1:
        for path in files:
            if stop_event is not None and stop_event.is_set():
                logger.info("Stop requested; halting remaining batch queue.")
                break
            results.append(worker_fn(path))
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for path in files:
            if stop_event is not None and stop_event.is_set():
                break
            futures[pool.submit(worker_fn, path)] = path
        for fut in as_completed(futures):
            results.append(fut.result())
            if stop_event is not None and stop_event.is_set():
                for pending in futures:
                    pending.cancel()
                break
    return results


def watch_library(
    music_dir: Path,
    on_file: Callable[[Path], Any],
    *,
    stop_event: threading.Event | None = None,
    debounce_s: float = 2.0,
) -> None:
    """Watch music_dir for newly created or modified audio files using watchdog."""
    try:
        from watchdog.events import FileSystemEvent, FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError as exc:
        raise RuntimeError(
            "Library watching requires the 'watchdog' optional dependency. "
            "Install with `pip install 'lyrsync[watch]'`."
        ) from exc

    shutdown = stop_event or threading.Event()
    install_stop_handlers(shutdown)

    pending: dict[Path, float] = {}
    lock = threading.Lock()

    class _Handler(FileSystemEventHandler):
        def _record(self, raw_path: str | bytes) -> None:
            path = Path(raw_path.decode() if isinstance(raw_path, bytes) else raw_path)
            if not is_audio_file(path):
                return
            with lock:
                pending[path.resolve()] = time.monotonic()

        def on_created(self, event: FileSystemEvent) -> None:
            if not event.is_directory:
                self._record(event.src_path)

        def on_modified(self, event: FileSystemEvent) -> None:
            if not event.is_directory:
                self._record(event.src_path)

        def on_moved(self, event: FileSystemEvent) -> None:
            if not event.is_directory and hasattr(event, "dest_path"):
                self._record(event.dest_path)

    root = music_dir.expanduser().resolve()
    observer = Observer()
    observer.schedule(_Handler(), str(root), recursive=True)
    observer.start()
    logger.info("Watching %s for new or updated audio files (Ctrl+C to stop)...", root)

    try:
        while not shutdown.is_set():
            ready: list[Path] = []
            now = time.monotonic()
            with lock:
                for path, ts in list(pending.items()):
                    if now - ts >= debounce_s:
                        ready.append(path)
                        del pending[path]
            for path in ready:
                if shutdown.is_set():
                    break
                if path.is_file():
                    try:
                        on_file(path)
                    except Exception as exc:
                        logger.error("Watcher failed processing %s: %s", path, exc)
            shutdown.wait(timeout=0.5)
    finally:
        observer.stop()
        observer.join(timeout=5.0)
        logger.info("Library watcher stopped.")
