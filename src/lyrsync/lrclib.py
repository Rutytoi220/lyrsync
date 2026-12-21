"""LRCLIB client with polite rate limiting, exact lookup, and normalized /api/search fallback."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher

import httpx

from lyrsync.models import LineTiming, LyricsDocument, TrackMetadata

logger = logging.getLogger(__name__)

LRCLIB_API_URL = "https://lrclib.net/api/get"
LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
_LRC_TAG_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]")

_TEMPO_EDIT_RE = re.compile(
    r"\b(?:sped\s*up|speed\s*up|slowed(?:\s*\+\s*reverb|\s+and\s+reverb)?|"
    r"nightcore|daycore|reverb|chopped\s+and\s+screwed|pitch(?:ed)?\s*(?:up|down))\b",
    re.IGNORECASE,
)

# Parenthetical/bracketed tags commonly present in filenames/tags that break exact matching.
_NOISE_TAG_RE = re.compile(
    r"\s*[\[(]\s*(?:ft\.?|feat\.?|featuring|with|prod\.?\s+by|"
    r"sped\s*up|speed\s*up|slowed(?:\s*\+\s*reverb|\s+and\s+reverb)?|"
    r"nightcore|daycore|reverb|remix|edit|radio\s+edit|extended(?:\s+version)?|"
    r"explicit(?:\s+version)?|clean(?:\s+version)?|deluxe|remaster(?:ed)?(?:\s+\d{4})?|"
    r"official\s+(?:audio|video|lyric\s+video|music\s+video)|"
    r"lyric(?:s)?\s+video|audio|video|visualizer|hd|hq|live.*?)[^)\]]*[\])]",
    re.IGNORECASE,
)

_TRAILING_FEAT_RE = re.compile(r"\s+(?:ft\.?|feat\.?|featuring)\s+.+$", re.IGNORECASE)
_MULTI_ARTIST_SPLIT_RE = re.compile(r"\s*(?:/|;|,|&|\bx\b|\bfeat\.?\b|\bft\.?\b)\s*", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^\w\s']+")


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
    matched_via: str = "get"
    tempo_shifted_edit: bool = False


def is_tempo_shifted_edit(title: str) -> bool:
    """Return True if the title indicates a sped-up / slowed / nightcore edit."""
    return bool(_TEMPO_EDIT_RE.search(title))


def normalize_query_title(title: str) -> str:
    """Strip common featuring/edition/video/tempo parentheticals for LRCLIB search."""
    cleaned = title.strip()
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _NOISE_TAG_RE.sub("", cleaned).strip()
    cleaned = _TRAILING_FEAT_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or title.strip()


def primary_artist(artist: str) -> str:
    """Extract the leading artist name from multi-artist tags like 'A/B/C' or 'A & B'."""
    parts = [p.strip() for p in _MULTI_ARTIST_SPLIT_RE.split(artist) if p.strip()]
    return parts[0] if parts else artist.strip()


def _similarity_text(value: str) -> str:
    lowered = _NON_ALNUM_RE.sub(" ", value.lower())
    return re.sub(r"\s+", " ", lowered).strip()


def text_similarity(a: str, b: str) -> float:
    """Normalized similarity ratio in [0.0, 1.0]."""
    sa = _similarity_text(a)
    sb = _similarity_text(b)
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    return SequenceMatcher(None, sa, sb).ratio()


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
    """HTTP client for LRCLIB with polite rate limiting and normalized /api/search fallback."""

    def __init__(
        self,
        *,
        base_url: str = LRCLIB_API_URL,
        search_url: str = LRCLIB_SEARCH_URL,
        timeout_s: float = 15.0,
        duration_tolerance_s: float = 2.0,
        min_interval_s: float = 0.85,
        max_retries: int = 5,
        max_backoff_s: float = 60.0,
        min_artist_similarity: float = 0.72,
        min_title_similarity: float = 0.78,
        enable_search_fallback: bool = False,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url
        self.search_url = search_url
        self.timeout_s = timeout_s
        self.duration_tolerance_s = duration_tolerance_s
        self.min_interval_s = max(0.0, min_interval_s)
        self.max_retries = max(1, max_retries)
        self.max_backoff_s = max(1.0, max_backoff_s)
        self.min_artist_similarity = min_artist_similarity
        self.min_title_similarity = min_title_similarity
        self.enable_search_fallback = enable_search_fallback
        self._client = client
        self._last_request_ts = 0.0
        self.rate_limit_retries = 0

    def _wait_rate_limit(self) -> None:
        if self.min_interval_s <= 0:
            return
        now = time.monotonic()
        wait = self.min_interval_s - (now - self._last_request_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_request_ts = time.monotonic()

    def _get_with_backoff(
        self, client: httpx.Client, url: str, params: dict[str, str], headers: dict[str, str]
    ) -> httpx.Response | None:
        backoff = 5.0
        for attempt in range(self.max_retries):
            self._wait_rate_limit()
            try:
                response = client.get(url, params=params, headers=headers)
            except httpx.HTTPError as exc:
                logger.warning(
                    "LRCLIB HTTP error (%s), attempt %d/%d",
                    exc,
                    attempt + 1,
                    self.max_retries,
                )
                if attempt + 1 >= self.max_retries:
                    return None
                time.sleep(backoff)
                backoff = min(self.max_backoff_s, backoff * 2)
                continue

            if response.status_code == 429:
                self.rate_limit_retries += 1
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                delay = min(self.max_backoff_s, max(2.0, delay))
                logger.warning(
                    "LRCLIB HTTP 429; sleeping %.1fs (attempt %d/%d)",
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)
                backoff = min(self.max_backoff_s, backoff * 2)
                continue

            return response
        return None

    def _to_result(
        self,
        data: dict,
        meta: TrackMetadata,
        *,
        matched_via: str,
        tempo_edit: bool = False,
    ) -> LRCLibResult:
        remote_duration = float(data.get("duration") or 0.0)
        local_duration = meta.duration_ms / 1000.0
        duration_diff = abs(remote_duration - local_duration)
        duration_matched = duration_diff <= self.duration_tolerance_s

        synced = data.get("syncedLyrics") or None
        plain = data.get("plainLyrics") or None

        # Never blindly reuse normal-speed synced timestamps for sped-up / slowed edits.
        if tempo_edit and synced:
            logger.info(
                "Tempo-shifted edit detected for '%s - %s'; discarding synced timestamps "
                "and keeping plain lyrics for local forced alignment.",
                meta.artist,
                meta.title,
            )
            if not plain:
                parsed = parse_lrc_text(synced)
                plain = "\n".join(line.text for line in parsed.lines) or None
            synced = None
            duration_matched = False

        if not duration_matched and not tempo_edit:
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
            synced_lyrics=synced,
            plain_lyrics=plain,
            instrumental=bool(data.get("instrumental", False)),
            duration_matched=duration_matched,
            matched_via=matched_via,
            tempo_shifted_edit=tempo_edit,
        )

    def _select_best_search_candidate(
        self,
        candidates: list[dict],
        *,
        norm_artist: str,
        norm_title: str,
        local_duration_s: float,
        tempo_edit: bool,
    ) -> dict | None:
        best: dict | None = None
        best_score = -1.0

        for item in candidates:
            cand_artist = str(item.get("artistName") or "")
            cand_title = str(item.get("trackName") or "")
            norm_cand_artist = primary_artist(cand_artist)
            norm_cand_title = normalize_query_title(cand_title)

            artist_sim = max(
                text_similarity(norm_artist, cand_artist),
                text_similarity(norm_artist, norm_cand_artist),
            )
            title_sim = max(
                text_similarity(norm_title, cand_title),
                text_similarity(norm_title, norm_cand_title),
            )
            if artist_sim < self.min_artist_similarity or title_sim < self.min_title_similarity:
                continue

            has_synced = bool(item.get("syncedLyrics"))
            has_plain = bool(item.get("plainLyrics"))
            is_inst = bool(item.get("instrumental"))
            if not (has_synced or has_plain or is_inst):
                continue

            remote_dur = float(item.get("duration") or 0.0)
            dur_diff = abs(remote_dur - local_duration_s)
            dur_ok = dur_diff <= self.duration_tolerance_s

            score = 0.45 * artist_sim + 0.55 * title_sim
            if not tempo_edit and dur_ok:
                score += 0.15
                if has_synced:
                    score += 0.08
            elif has_plain:
                score += 0.05

            if score > best_score:
                best_score = score
                best = item

        return best

    def search_normalized(
        self, meta: TrackMetadata, *, client: httpx.Client | None = None
    ) -> LRCLibResult | None:
        """Query /api/search using normalized artist/title and strict similarity scoring."""
        if not meta.artist or not meta.title:
            return None

        norm_artist = primary_artist(meta.artist)
        norm_title = normalize_query_title(meta.title)
        tempo_edit = is_tempo_shifted_edit(meta.title)
        local_duration_s = meta.duration_ms / 1000.0
        headers = {"User-Agent": "lyrsync/0.1.0 (https://github.com/Rutytoi220/lyrsync)"}

        owns_client = client is None and self._client is None
        active_client = (
            client or self._client or httpx.Client(timeout=self.timeout_s, headers=headers)
        )
        try:
            params = {"artist_name": norm_artist, "track_name": norm_title}
            response = self._get_with_backoff(active_client, self.search_url, params, headers)
            if response is None or response.status_code >= 400:
                return None
            payload = response.json()
            if not isinstance(payload, list) or not payload:
                return None

            best = self._select_best_search_candidate(
                payload,
                norm_artist=norm_artist,
                norm_title=norm_title,
                local_duration_s=local_duration_s,
                tempo_edit=tempo_edit,
            )
            if best is None:
                logger.info(
                    "LRCLIB search found no high-confidence match for '%s - %s' "
                    "(normalized: '%s - %s')",
                    meta.artist,
                    meta.title,
                    norm_artist,
                    norm_title,
                )
                return None
            return self._to_result(
                best,
                meta,
                matched_via="search_normalized",
                tempo_edit=tempo_edit,
            )
        finally:
            if owns_client:
                active_client.close()

    def fetch(self, meta: TrackMetadata) -> LRCLibResult | None:
        """Query LRCLIB /api/get; optionally fall back to normalized /api/search on 404."""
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
        headers = {"User-Agent": "lyrsync/0.1.0 (https://github.com/Rutytoi220/lyrsync)"}

        owns_client = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout_s, headers=headers)
        try:
            response = self._get_with_backoff(client, self.base_url, params, headers)
            if response is None:
                return None
            if response.status_code == 404:
                logger.info("LRCLIB miss for '%s - %s'", meta.artist, meta.title)
                if self.enable_search_fallback:
                    return self.search_normalized(meta, client=client)
                return None
            if response.status_code >= 400:
                logger.warning(
                    "LRCLIB returned HTTP %d for '%s - %s'",
                    response.status_code,
                    meta.artist,
                    meta.title,
                )
                return None
            return self._to_result(
                response.json(),
                meta,
                matched_via="get",
                tempo_edit=is_tempo_shifted_edit(meta.title),
            )
        finally:
            if owns_client:
                client.close()
