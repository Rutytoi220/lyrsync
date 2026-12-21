"""SQLite state store keyed by deterministic audio hash."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lyrsync.models import LyricsSource, TrackRecord, TrackStatus

DEFAULT_DB_PATH = Path("~/.local/share/lyrsync/state.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    audio_hash TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('ok', 'needs_review', 'skipped', 'failed')),
    source TEXT CHECK(source IN ('lrclib_synced', 'aligned', 'asr_fallback') OR source IS NULL),
    confidence REAL,
    updated_at TEXT NOT NULL,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_tracks_status ON tracks(status);
CREATE INDEX IF NOT EXISTS idx_tracks_file_path ON tracks(file_path);
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _row_to_record(row: sqlite3.Row) -> TrackRecord:
    return TrackRecord(
        audio_hash=row["audio_hash"],
        file_path=row["file_path"],
        status=row["status"],
        source=row["source"],
        confidence=row["confidence"],
        updated_at=row["updated_at"],
        error_message=row["error_message"],
    )


class StateStore:
    """Thread-safe-enough SQLite wrapper for incremental lyrsync processing."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def get(self, audio_hash: str) -> TrackRecord | None:
        row = self._conn.execute(
            "SELECT * FROM tracks WHERE audio_hash = ?", (audio_hash,)
        ).fetchone()
        return _row_to_record(row) if row else None

    def upsert(
        self,
        *,
        audio_hash: str,
        file_path: Path | str,
        status: TrackStatus,
        source: LyricsSource | None = None,
        confidence: float | None = None,
        error_message: str | None = None,
        updated_at: str | None = None,
    ) -> TrackRecord:
        ts = updated_at or _utc_now_iso()
        path_str = str(file_path)
        self._conn.execute(
            """
            INSERT INTO tracks (
                audio_hash, file_path, status, source, confidence, updated_at, error_message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(audio_hash) DO UPDATE SET
                file_path = excluded.file_path,
                status = excluded.status,
                source = excluded.source,
                confidence = excluded.confidence,
                updated_at = excluded.updated_at,
                error_message = excluded.error_message
            """,
            (audio_hash, path_str, status, source, confidence, ts, error_message),
        )
        self._conn.commit()
        return TrackRecord(
            audio_hash=audio_hash,
            file_path=path_str,
            status=status,
            source=source,
            confidence=confidence,
            updated_at=ts,
            error_message=error_message,
        )

    def should_skip(self, audio_hash: str, *, force: bool = False) -> bool:
        """Return True when the track hash is already processed and should be skipped."""
        if force:
            return False
        record = self.get(audio_hash)
        if record is None:
            return False
        return record.status in {"ok", "needs_review", "skipped"}

    def list_tracks(self, *, status: TrackStatus | None = None) -> list[TrackRecord]:
        if status is not None:
            rows = self._conn.execute(
                "SELECT * FROM tracks WHERE status = ? ORDER BY updated_at DESC", (status,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM tracks ORDER BY updated_at DESC"
            ).fetchall()
        return [_row_to_record(r) for r in rows]

    def summary(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM tracks GROUP BY status"
        ).fetchall()
        counts = {"ok": 0, "needs_review": 0, "skipped": 0, "failed": 0}
        for row in rows:
            counts[row["status"]] = int(row["cnt"])
        counts["total"] = sum(counts.values())
        return counts

    def export_review_report(self, output_path: Path | str) -> list[dict[str, Any]]:
        """Write a JSON report of all tracks with status='needs_review' or 'failed'."""
        rows = self._conn.execute(
            "SELECT * FROM tracks WHERE status IN ('needs_review', 'failed') "
            "ORDER BY updated_at DESC"
        ).fetchall()
        payload = [
            {
                "audio_hash": row["audio_hash"],
                "file_path": row["file_path"],
                "status": row["status"],
                "source": row["source"],
                "confidence": row["confidence"],
                "updated_at": row["updated_at"],
                "error_message": row["error_message"],
            }
            for row in rows
        ]
        out = Path(output_path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
