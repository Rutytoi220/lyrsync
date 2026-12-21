"""LRCLIB client for exact-match lyrics lookup and LRC parsing."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import httpx

from lyrsync.models import LineTiming, LyricsDocument, TrackMetadata

logger = logging.getLogger(__name__)

LRCLIB_API_URL = "https://lrclib.net/api/get"
_LRC_TAG_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]")


@dataclass(slots=True)
class LRCLibResult:
    """Response payload normalized from LRCLIB."""

    track_name: str
    artist_name: str
    album_name: str
    duration_s: float
    synced_lyrics: str | None
    plain_lyrics: str | None
    instrumental: bool = False
    duration_matched: bool = True


def parse_lrc_text(
    lrc_text: str,
    *,
    duration_s: float | None = None,
    title: str | None = None,
    artist: str | None = None,
    album: str | None = None,
) -> LyricsDocument:
    """Parse standard line-synced LRC text into a sorted LyricsDocument."""
    raw_entries: list[tuple[float, str]] = []
    for raw_line in lrc_text.splitlines():
        tags = list(_LRC_TAG_RE.finditer(raw_line))
        if not tags:
            continue
        text = _LRC_TAG_RE.sub("", raw_line).strip()
        if not text:
            continue
        for match in tags:
            minutes = int(match.group(1))
            seconds = int(match.group(2))
            frac = match.group(3) or "0"
            # Normalize .5 -> .500, .25 -> .250, .123 -> .123
            millis = int(frac.ljust(3, "0")[:3])
            ts = minutes * 60.0 + seconds + millis / 1000.0
            raw_entries.append((ts, text))

    raw_entries.sort(key=lambda item: item[0])
    lines: list[LineTiming] = []
    for idx, (start_s, text) in enumerate(raw_entries):
        if idx + 1 < len(raw_entries):
            end_s = max(start_s, raw_entries[idx + 1][0])
        elif duration_s is not None and duration_s > start_s:
            end_s = duration_s
        else:
            end_s = start_s + 3.0
        lines.append(LineTiming(text=text, start_s=start_s, end_s=end_s, words=[], confidence=1.0))

    return LyricsDocument(
        lines=lines,
        source="lrclib_synced",
        title=title,
        artist=artist,
        album=album,
        duration_s=duration_s,
    )


class LRCLibClient:
    """HTTP client for https://lrclib.net/api/get."""

    def __init__(
        self,
        *,
        base_url: str = LRCLIB_API_URL,
        timeout_s: float = 10.0,
        duration_tolerance_s: float = 2.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.duration_tolerance_s = duration_tolerance_s
        self._client = client

    def fetch(self, meta: TrackMetadata) -> LRCLibResult | None:
        """Query LRCLIB for exact track metadata and validate duration tolerance."""
        if not meta.artist or not meta.title:
            logger.debug("Skipping LRCLIB lookup: missing artist or title for %s", meta.file_path)
            return None

        duration_s = round(meta.duration_ms / 1000.0)
        params = {
            "artist_name": meta.artist,
            "track_name": meta.title,
            "album_name": meta.album,
            "duration": str(int(duration_s)),
        }
        headers = {"User-Agent": "lyrsync/0.1.0 (https://github.com/lyrsync/lyrsync)"}

        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout_s, headers=headers)
        try:
            response = client.get(self.base_url, params=params, headers=headers)
        except httpx.HTTPError as exc:
            logger.warning("LRCLIB request failed for '%s - %s': %s", meta.artist, meta.title, exc)
            return None
        finally:
            if owns_client:
                client.close()

        if response.status_code == 404:
            logger.info("LRCLIB miss for '%s - %s'", meta.artist, meta.title)
            return None
        if response.status_code >= 400:
            logger.warning(
                "LRCLIB returned HTTP %d for '%s - %s'",
                response.status_code,
                meta.artist,
                meta.title,
            )
            return None

        data = response.json()
        remote_duration = float(data.get("duration") or 0.0)
        local_duration = meta.duration_ms / 1000.0
        duration_diff = abs(remote_duration - local_duration)
        duration_matched = duration_diff <= self.duration_tolerance_s

        if not duration_matched:
            logger.warning(
                "LRCLIB duration mismatch for '%s - %s': local=%.2fs remote=%.2fs (tol=%.2fs)",
                meta.artist,
                meta.title,
                local_duration,
                remote_duration,
                self.duration_tolerance_s,
            )

        return LRCLibResult(
            track_name=str(data.get("trackName") or meta.title),
            artist_name=str(data.get("artistName") or meta.artist),
            album_name=str(data.get("albumName") or meta.album),
            duration_s=remote_duration,
            synced_lyrics=data.get("syncedLyrics") or None,
            plain_lyrics=data.get("plainLyrics") or None,
            instrumental=bool(data.get("instrumental", False)),
            duration_matched=duration_matched,
        )
