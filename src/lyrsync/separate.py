"""Pluggable vocal stem separation backends with device auto-selection."""

from __future__ import annotations

import gc
import logging
import shutil
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)


class MissingMLDependencyError(RuntimeError):
    """Raised when an optional ML backend dependency is not installed."""


def select_device(requested: str = "auto") -> str:
    """Resolve device preference ('auto', 'cpu', 'cuda', 'mps')."""
    normalized = requested.strip().lower()
    if normalized in {"cpu", "cuda", "mps"}:
        return normalized
    if normalized != "auto":
        raise ValueError(f"Unsupported device {requested!r}. Choose auto, cpu, cuda, or mps.")

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def release_cuda_memory() -> None:
    """Run garbage collection and release cached CUDA memory when torch is available."""
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


class VocalSeparator(ABC):
    """Abstract interface for vocal stem separation backends."""

    @abstractmethod
    def separate(self, audio_path: Path, work_dir: Path) -> Path:
        """Return path to the isolated vocal stem audio file."""


class NoOpSeparator(VocalSeparator):
    """Bypass separation and pass the original audio file straight to alignment."""

    def separate(self, audio_path: Path, work_dir: Path) -> Path:
        return audio_path


class DemucsSeparator(VocalSeparator):
    """Vocal stem separation via Demucs (htdemucs, two-stems=vocals)."""

    def __init__(self, *, model: str = "htdemucs", device: str = "auto") -> None:
        self.model = model
        self.device = select_device(device)

    def _ensure_installed(self) -> str:
        demucs_bin = shutil.which("demucs")
        if demucs_bin is None:
            try:
                import demucs  # noqa: F401  # type: ignore[import-not-found]
            except ImportError as exc:
                raise MissingMLDependencyError(
                    "Demucs is not installed. Install ML extras with "
                    "`pip install 'lyrsync[ml]'` (or pass --no-separate to skip separation)."
                ) from exc
            return ""
        return demucs_bin

    def separate(self, audio_path: Path, work_dir: Path) -> Path:
        demucs_bin = self._ensure_installed()
        out_dir = work_dir / "demucs_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            demucs_bin if demucs_bin else sys.executable,
        ]
        if not demucs_bin:
            cmd.extend(["-m", "demucs"])
        cmd.extend(
            [
                "--two-stems=vocals",
                "-n",
                self.model,
                "-d",
                self.device,
                "-o",
                str(out_dir),
                str(audio_path),
            ]
        )

        logger.info("Running Demucs (%s on %s) for %s", self.model, self.device, audio_path.name)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Demucs failed (exit {proc.returncode}) for {audio_path}: "
                    f"{proc.stderr.strip()}"
                )
        finally:
            release_cuda_memory()

        vocal_path = out_dir / self.model / audio_path.stem / "vocals.wav"
        if not vocal_path.is_file():
            # Search defensively in case Demucs sanitized the stem folder name.
            candidates = list(out_dir.rglob("vocals.wav"))
            if not candidates:
                raise RuntimeError(
                    f"Demucs completed but no vocals.wav was produced under {out_dir}"
                )
            vocal_path = candidates[0]
        return vocal_path


@contextmanager
def managed_work_dir(
    *,
    base_dir: Path | None = None,
    keep_stems: bool = False,
) -> Iterator[Path]:
    """Provide a temporary directory for separated stems and clean it up unless keep_stems."""
    if base_dir is not None:
        base_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="lyrsync-", dir=str(base_dir) if base_dir else None))
    try:
        yield work_dir
    finally:
        if keep_stems:
            logger.info("Keeping separated stems in %s", work_dir)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)
