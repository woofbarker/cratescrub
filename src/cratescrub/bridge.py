"""Stateless Stage 2 Spotify track-link bridge & resolver protocol (OI-03 / DS-02).

Maps ranked ``CatalogMatchResult`` / ``CatalogCandidate`` records to canonical
``https://open.spotify.com/track/<id>`` URLs ready for ``⌘V`` paste into Spotify Desktop:

0. Direct passthrough when the input row or candidate already carries a canonical
   Spotify track URL/URI (``0ms``).
1. Local SQLite read-through cache by ``ISRC``, ``source_url``, and normalized
   ``(artist, title)`` (``0ms`` hit).
2. ListenBrainz Labs open-data batch metadata lookup
   (``POST https://labs.api.listenbrainz.org/spotify-id-from-metadata/json``).
3. MusicBrainz open-data URL relations by ISRC (plus ListenBrainz ``spotify-id-from-mbid``)
   and qualifier-safe sibling-recording ``url-rels`` search (~1 req/sec polite pacing).
4. Odesli (``api.song.link``) fallback with polite pacing, ``429`` ``Retry-After``
   backoff, and automatic short-circuiting on ``401 PUBLIC_API_ACCESS_DEPRECATED``
   when no ``ODESLI_API_KEY`` is configured.
5. Permanent write-through persistence of every resolved link to SQLite.

All network resolvers implement the stateless ``ResolverBackend`` protocol so an
optional ``SPOTIFY_CLIENT_ID`` + ``SPOTIFY_CLIENT_SECRET`` turbo adapter can drop
in seamlessly when configured.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import re
import time
from typing import Any, Final, Literal, Protocol, runtime_checkable
import unicodedata

import httpx
from rapidfuzz import fuzz

from cratescrub import __version__
from cratescrub.cache import (
    build_lookup_keys,
    cache_get,
    cache_put,
    canonicalize_spotify_track_url,
    default_cache_path,
    extract_spotify_track_url,
)
from cratescrub.catalog import CatalogCandidate, CatalogMatchResult, ConfidenceTier
from cratescrub.parser import ParsedTrack, extract_qualifiers

ResolutionSource = Literal[
    "passthrough",
    "cache",
    "listenbrainz",
    "musicbrainz",
    "odesli",
    "spotify_api",
]

LISTENBRAINZ_METADATA_URL: Final[str] = (
    "https://labs.api.listenbrainz.org/spotify-id-from-metadata/json"
)
LISTENBRAINZ_MBID_URL: Final[str] = (
    "https://labs.api.listenbrainz.org/spotify-id-from-mbid/json"
)
MUSICBRAINZ_API_BASE: Final[str] = "https://musicbrainz.org/ws/2"
ODESLI_LINKS_URL: Final[str] = "https://api.song.link/v1-alpha.1/links"
SPOTIFY_TOKEN_URL: Final[str] = "https://accounts.spotify.com/api/token"
SPOTIFY_SEARCH_URL: Final[str] = "https://api.spotify.com/v1/search"

DEFAULT_BRIDGE_USER_AGENT: Final[str] = (
    f"cratescrub/{__version__} (+https://github.com/woofbarker/CrateScrub)"
)
DEFAULT_BRIDGE_TIMEOUT_SECONDS: Final[float] = 12.0
DEFAULT_BRIDGE_CONCURRENCY: Final[int] = 4

# Polite uncached pacing defaults (~1 req/sec for MusicBrainz; gentle spacing for Odesli).
DEFAULT_MUSICBRAINZ_MIN_INTERVAL: Final[float] = 1.05
DEFAULT_ODESLI_MIN_INTERVAL: Final[float] = 1.5
DEFAULT_BACKOFF_BASE_SECONDS: Final[float] = 2.0
DEFAULT_MAX_RETRY_DELAY_SECONDS: Final[float] = 30.0
DEFAULT_MAX_RETRIES: Final[int] = 3

_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})

_FEAT_STRIP_RE = re.compile(
    r"(?:"
    r"[\(\[]\s*(?:feat\.?|ft\.?|featuring|with)\s+[^\)\]]+[\)\]]"
    r"|\s+\b(?:feat\.?|ft\.?|featuring)\s+.+$"
    r")",
    re.IGNORECASE,
)
_EDITION_STRIP_RE = re.compile(
    r"(?:"
    r"[\(\[]\s*(?:(?:\d{4}\s+)?remaster(?:ed)?(?:\s+\d{4})?|(?:super\s+)?deluxe(?:\s+edition|\s+version)?|"
    r"expanded\s+edition|anniversary\s+edition|\d+(?:th|st|nd|rd)\s+anniversary[^)\]]*|explicit|clean|"
    r"bonus\s+track\s+version|special\s+edition)\s*[\)\]]"
    r"|\s+[-–—]\s+(?:(?:\d{4}\s+)?remaster(?:ed)?(?:\s+\d{4})?(?:\s+version)?|deluxe\s+edition)\b.*$"
    r")",
    re.IGNORECASE,
)
_PRIMARY_ARTIST_SPLIT_RE = re.compile(
    r"\s*(?:,|&|\+|/|\band\b|\bx\b|\bvs\.?\b|\bfeat\.?\b|\bft\.?\b|\bfeaturing\b)\s*",
    re.IGNORECASE,
)
_LUCENE_TERM_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_LUCENE_PHRASE_SPECIAL_RE = re.compile(r'([\\"])')
_UNWANTED_RECORDING_NOISE_RE = re.compile(
    r"\b(?:karaoke|tribute|instrumental|sped[\s-]+up|nightcore|slowed|commentary|bootleg|re-?mix|rmx|live|demo|acoustic|vip)\b",
    re.IGNORECASE,
)


class _DefaultCacheSentinel:
    pass


_USE_DEFAULT_CACHE = _DefaultCacheSentinel()
CachePathArg = Path | None | _DefaultCacheSentinel

ClockFunc = Callable[[], float]
SleepFunc = Callable[[float], Awaitable[None]]
ProgressCallback = Callable[[int, int, "ResolvedTrack"], None]


@dataclass(frozen=True, slots=True)
class CandidateResolution:
    """Immutable Spotify URL resolution outcome for a single ``CatalogCandidate``."""

    spotify_url: str | None
    source: ResolutionSource | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResolvedTrack:
    """Immutable Stage 1 + Stage 2 resolution output for a single input track row."""

    catalog_result: CatalogMatchResult
    confidence: ConfidenceTier
    spotify_url: str | None = None
    resolved_candidate: CatalogCandidate | None = None
    resolution_source: ResolutionSource | None = None
    notes: tuple[str, ...] = ()

    @property
    def parsed(self) -> ParsedTrack:
        return self.catalog_result.parsed

    @property
    def spotify_search_uri(self) -> str:
        return self.catalog_result.spotify_search_uri


@runtime_checkable
class ResolverBackend(Protocol):
    """Stateless async resolver interface mapping a ``CatalogCandidate`` to a Spotify URL."""

    async def resolve_candidate(
        self,
        candidate: CatalogCandidate,
        *,
        client: httpx.AsyncClient,
    ) -> CandidateResolution:
        """Resolve ``candidate`` to a canonical ``https://open.spotify.com/track/<id>`` URL."""


class _AsyncHostLimiter:
    """Per-resolver polite rate-limit pacer with shared Retry-After penalty propagation."""

    def __init__(
        self,
        min_interval: float,
        *,
        clock: ClockFunc = time.monotonic,
        sleep: SleepFunc = asyncio.sleep,
    ) -> None:
        self._min_interval = max(0.0, min_interval)
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._next_allowed_at: float = 0.0

    async def wait_turn(self) -> None:
        if self._min_interval <= 0.0 and self._next_allowed_at <= 0.0:
            return
        async with self._lock:
            now = self._clock()
            if now < self._next_allowed_at:
                delay = self._next_allowed_at - now
                await self._sleep(delay)
                now = self._clock()
            self._next_allowed_at = now + self._min_interval

    async def penalize(self, delay_seconds: float) -> None:
        if delay_seconds <= 0.0:
            return
        async with self._lock:
            target = self._clock() + delay_seconds
            if target > self._next_allowed_at:
                self._next_allowed_at = target


class KeylessBridgeResolver:
    """Default zero-dev-account resolver: ListenBrainz Labs -> MusicBrainz -> Odesli."""

    def __init__(
        self,
        *,
        user_agent: str = DEFAULT_BRIDGE_USER_AGENT,
        musicbrainz_min_interval: float = DEFAULT_MUSICBRAINZ_MIN_INTERVAL,
        odesli_min_interval: float = DEFAULT_ODESLI_MIN_INTERVAL,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        max_retry_delay_seconds: float = DEFAULT_MAX_RETRY_DELAY_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_mb_recording_hydrations: int = 2,
        enable_listenbrainz: bool = True,
        enable_musicbrainz_recording_search: bool = True,
        enable_odesli: bool = True,
        odesli_api_key: str | None = None,
        clock: ClockFunc = time.monotonic,
        sleep: SleepFunc = asyncio.sleep,
    ) -> None:
        self._user_agent = user_agent
        self._backoff_base = max(0.0, backoff_base_seconds)
        self._max_retry_delay = max(0.1, max_retry_delay_seconds)
        self._max_retries = max(0, max_retries)
        self._max_mb_hydrations = max(0, max_mb_recording_hydrations)
        self._enable_listenbrainz = enable_listenbrainz
        self._enable_mb_recording_search = enable_musicbrainz_recording_search
        self._enable_odesli = enable_odesli
        self._odesli_disabled = False
        self._odesli_api_key = (
            odesli_api_key
            if odesli_api_key is not None
            else (os.environ.get("ODESLI_API_KEY", "").strip() or None)
        )
        self._sleep = sleep
        self._mb_limiter = _AsyncHostLimiter(
            musicbrainz_min_interval,
            clock=clock,
            sleep=sleep,
        )
        self._odesli_limiter = _AsyncHostLimiter(
            odesli_min_interval,
            clock=clock,
            sleep=sleep,
        )

    async def resolve_candidates_batch(
        self,
        candidates: Sequence[CatalogCandidate],
        *,
        client: httpx.AsyncClient,
    ) -> list[CandidateResolution | None]:
        """Batch pre-resolve ``candidates`` via ListenBrainz Labs in a single HTTP POST."""
        if not candidates or not self._enable_listenbrainz:
            return [None] * len(candidates)

        outcomes: list[CandidateResolution | None] = [None] * len(candidates)
        primary_payload = [
            {
                "artist_name": cand.artist,
                "release_name": cand.album or "",
                "track_name": cand.title,
            }
            for cand in candidates
        ]
        primary_urls = await self._post_listenbrainz_metadata(primary_payload, client=client)
        for idx, url in enumerate(primary_urls):
            if url is not None:
                outcomes[idx] = CandidateResolution(spotify_url=url, source="listenbrainz")

        # Retry misses that carried `(feat. ...)` or `(Deluxe/Remastered)` suffixes stripped out.
        retry_indices: list[int] = []
        retry_payload: list[dict[str, str]] = []
        for idx, cand in enumerate(candidates):
            if outcomes[idx] is not None:
                continue
            clean_artist = _strip_feat_and_edition(cand.artist) or cand.artist
            clean_title = _strip_feat_and_edition(cand.title) or cand.title
            clean_album = _strip_feat_and_edition(cand.album) if cand.album else ""
            if (clean_artist, clean_album, clean_title) != (
                cand.artist,
                cand.album or "",
                cand.title,
            ):
                retry_indices.append(idx)
                retry_payload.append(
                    {
                        "artist_name": clean_artist,
                        "release_name": clean_album,
                        "track_name": clean_title,
                    }
                )

        if retry_payload:
            retry_urls = await self._post_listenbrainz_metadata(retry_payload, client=client)
            for slot_idx, url in zip(retry_indices, retry_urls, strict=False):
                if url is not None:
                    outcomes[slot_idx] = CandidateResolution(
                        spotify_url=url,
                        source="listenbrainz",
                    )

        return outcomes

    async def resolve_candidate(
        self,
        candidate: CatalogCandidate,
        *,
        client: httpx.AsyncClient,
        skip_listenbrainz_metadata: bool = False,
    ) -> CandidateResolution:
        direct_url = canonicalize_spotify_track_url(candidate.source_url)
        if direct_url is not None:
            return CandidateResolution(spotify_url=direct_url, source="passthrough")

        notes: list[str] = []

        if self._enable_listenbrainz and not skip_listenbrainz_metadata:
            batch_res = await self.resolve_candidates_batch([candidate], client=client)
            if batch_res and batch_res[0] is not None:
                return batch_res[0]

        checked_mbids: set[str] = set()
        if candidate.isrc:
            mb_url, mb_source, seen_ids, mb_note = await self._lookup_musicbrainz_isrc(
                candidate.isrc,
                client=client,
            )
            checked_mbids.update(seen_ids)
            if mb_note:
                notes.append(mb_note)
            if mb_url is not None:
                return CandidateResolution(
                    spotify_url=mb_url,
                    source=mb_source,
                    notes=tuple(notes),
                )

        if self._enable_mb_recording_search and candidate.artist and candidate.title:
            search_url, search_note = await self._lookup_musicbrainz_recording_search(
                candidate,
                exclude_mbids=checked_mbids,
                client=client,
            )
            if search_note:
                notes.append(search_note)
            if search_url is not None:
                return CandidateResolution(
                    spotify_url=search_url,
                    source="musicbrainz",
                    notes=tuple(notes),
                )

        if self._enable_odesli and not self._odesli_disabled and candidate.source_url:
            odesli_url, odesli_note = await self._lookup_odesli(
                candidate.source_url,
                client=client,
            )
            if odesli_note:
                notes.append(odesli_note)
            if odesli_url is not None:
                return CandidateResolution(
                    spotify_url=odesli_url,
                    source="odesli",
                    notes=tuple(notes),
                )

        return CandidateResolution(spotify_url=None, source=None, notes=tuple(notes))

    async def _post_listenbrainz_metadata(
        self,
        items: Sequence[dict[str, str]],
        *,
        client: httpx.AsyncClient,
    ) -> list[str | None]:
        if not items:
            return []
        headers = {
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }
        try:
            resp = await client.post(
                LISTENBRAINZ_METADATA_URL,
                json=list(items),
                headers=headers,
            )
            if resp.status_code >= 400:
                return [None] * len(items)
            payload = resp.json()
        except Exception:  # noqa: BLE001 — degrade gracefully to MusicBrainz/Odesli
            return [None] * len(items)

        if not isinstance(payload, list):
            return [None] * len(items)

        extracted: list[str | None] = []
        for idx in range(len(items)):
            row = payload[idx] if idx < len(payload) else None
            extracted.append(extract_spotify_url_from_listenbrainz_row(row))
        return extracted

    async def _lookup_listenbrainz_mbid(
        self,
        mbid: str,
        *,
        client: httpx.AsyncClient,
    ) -> str | None:
        if not self._enable_listenbrainz or not mbid:
            return None
        headers = {
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }
        try:
            resp = await client.get(
                LISTENBRAINZ_MBID_URL,
                params={"recording_mbid": mbid},
                headers=headers,
            )
            if resp.status_code >= 400:
                return None
            payload = resp.json()
        except Exception:  # noqa: BLE001
            return None

        if isinstance(payload, list) and payload:
            return extract_spotify_url_from_listenbrainz_row(payload[0])
        if isinstance(payload, dict):
            return extract_spotify_url_from_listenbrainz_row(payload)
        return None

    async def _lookup_musicbrainz_isrc(
        self,
        isrc: str,
        *,
        client: httpx.AsyncClient,
    ) -> tuple[str | None, ResolutionSource, set[str], str | None]:
        clean_isrc = re.sub(r"[^A-Za-z0-9]", "", isrc).upper()
        seen_mbids: set[str] = set()
        if len(clean_isrc) < 10:
            return None, "musicbrainz", seen_mbids, None

        isrc_url = f"{MUSICBRAINZ_API_BASE}/isrc/{clean_isrc}"
        resp, err = await self._request_with_backoff(
            client=client,
            url=isrc_url,
            params={"inc": "url-rels", "fmt": "json"},
            limiter=self._mb_limiter,
            provider_label="MusicBrainz",
        )
        if err is not None:
            return None, "musicbrainz", seen_mbids, err
        if resp is None or resp.status_code == 404:
            return None, "musicbrainz", seen_mbids, None

        # Some MusicBrainz endpoints reject `inc=url-rels` directly on `/ws/2/isrc/<ISRC>`;
        # fall back cleanly to `/ws/2/isrc/<ISRC>?fmt=json` + `/ws/2/recording/<mbid>?inc=url-rels`.
        if resp.status_code == 400:
            resp, err = await self._request_with_backoff(
                client=client,
                url=isrc_url,
                params={"fmt": "json"},
                limiter=self._mb_limiter,
                provider_label="MusicBrainz",
            )
            if err is not None or resp is None or resp.status_code == 404:
                return None, "musicbrainz", seen_mbids, err

        if resp.status_code >= 400:
            return None, "musicbrainz", seen_mbids, f"MusicBrainz returned HTTP {resp.status_code}"

        try:
            payload = resp.json()
        except ValueError:
            return None, "musicbrainz", seen_mbids, "MusicBrainz returned invalid JSON"

        direct_url = extract_spotify_url_from_musicbrainz(payload)
        if direct_url is not None:
            return direct_url, "musicbrainz", seen_mbids, None

        recordings = payload.get("recordings", []) if isinstance(payload, dict) else []
        mbids_to_hydrate: list[str] = []
        all_mbids: list[str] = []
        for rec in recordings:
            if not isinstance(rec, dict):
                continue
            mbid = str(rec.get("id") or "").strip()
            if mbid:
                seen_mbids.add(mbid)
                if mbid not in all_mbids:
                    all_mbids.append(mbid)
            if "relations" not in rec and mbid and mbid not in mbids_to_hydrate:
                if len(mbids_to_hydrate) < self._max_mb_hydrations:
                    mbids_to_hydrate.append(mbid)

        for mbid in mbids_to_hydrate:
            rec_resp, rec_err = await self._request_with_backoff(
                client=client,
                url=f"{MUSICBRAINZ_API_BASE}/recording/{mbid}",
                params={"inc": "url-rels", "fmt": "json"},
                limiter=self._mb_limiter,
                provider_label="MusicBrainz",
            )
            if rec_err is not None:
                return None, "musicbrainz", seen_mbids, rec_err
            if rec_resp is None or rec_resp.status_code >= 400:
                continue
            try:
                rec_payload = rec_resp.json()
            except ValueError:
                continue
            hydrated_url = extract_spotify_url_from_musicbrainz(rec_payload)
            if hydrated_url is not None:
                return hydrated_url, "musicbrainz", seen_mbids, None

        # Also check ListenBrainz MBID -> Spotify mapping on the primary recording MBID.
        for mbid in all_mbids[:1]:
            lb_url = await self._lookup_listenbrainz_mbid(mbid, client=client)
            if lb_url is not None:
                return lb_url, "listenbrainz", seen_mbids, None

        return None, "musicbrainz", seen_mbids, None

    async def _lookup_musicbrainz_recording_search(
        self,
        candidate: CatalogCandidate,
        *,
        exclude_mbids: set[str],
        client: httpx.AsyncClient,
    ) -> tuple[str | None, str | None]:
        """Search sibling MusicBrainz recordings when ISRC lacked inline Spotify url-rels."""
        clean_title = _strip_feat_and_edition(candidate.title) or candidate.title
        primary_artist = _extract_primary_artist(candidate.artist)
        if not clean_title or not primary_artist:
            return None, None

        escaped_title = _escape_lucene_phrase(clean_title)
        artist_tokens = [
            _escape_lucene_term(tok)
            for tok in primary_artist.split()
            if _escape_lucene_term(tok)
        ]
        if not escaped_title or not artist_tokens:
            return None, None

        query = f'recording:"{escaped_title}" AND artist:({" ".join(artist_tokens)})'
        resp, err = await self._request_with_backoff(
            client=client,
            url=f"{MUSICBRAINZ_API_BASE}/recording",
            params={"query": query, "limit": "4", "fmt": "json"},
            limiter=self._mb_limiter,
            provider_label="MusicBrainz",
        )
        if err is not None:
            return None, err
        if resp is None or resp.status_code >= 400:
            return None, None

        try:
            payload = resp.json()
        except ValueError:
            return None, None

        recordings = payload.get("recordings", []) if isinstance(payload, dict) else []
        qualifying_mbids: list[str] = []
        for rec in recordings:
            if not isinstance(rec, dict):
                continue
            mbid = str(rec.get("id") or "").strip()
            if not mbid or mbid in exclude_mbids or mbid in qualifying_mbids:
                continue
            if not _recording_matches_candidate(candidate, rec):
                continue
            qualifying_mbids.append(mbid)
            if len(qualifying_mbids) >= self._max_mb_hydrations:
                break

        for mbid in qualifying_mbids:
            rec_resp, rec_err = await self._request_with_backoff(
                client=client,
                url=f"{MUSICBRAINZ_API_BASE}/recording/{mbid}",
                params={"inc": "url-rels", "fmt": "json"},
                limiter=self._mb_limiter,
                provider_label="MusicBrainz",
            )
            if rec_err is not None:
                return None, rec_err
            if rec_resp is None or rec_resp.status_code >= 400:
                continue
            try:
                rec_payload = rec_resp.json()
            except ValueError:
                continue
            found_url = extract_spotify_url_from_musicbrainz(rec_payload)
            if found_url is not None:
                return found_url, None

        return None, None

    async def _lookup_odesli(
        self,
        source_url: str,
        *,
        client: httpx.AsyncClient,
    ) -> tuple[str | None, str | None]:
        params: dict[str, str] = {"url": source_url}
        if self._odesli_api_key:
            params["key"] = self._odesli_api_key

        resp, err = await self._request_with_backoff(
            client=client,
            url=ODESLI_LINKS_URL,
            params=params,
            limiter=self._odesli_limiter,
            provider_label="Odesli",
        )
        if err is not None:
            return None, err
        if resp is None or resp.status_code == 404:
            return None, None
        if resp.status_code in (401, 403, 410):
            # Odesli deprecated unauthenticated public API access (`401 PUBLIC_API_ACCESS_DEPRECATED`);
            # latch disabled so remaining tracks in the batch do not repeat dead calls.
            self._odesli_disabled = True
            return None, f"Odesli disabled after HTTP {resp.status_code}"
        if resp.status_code >= 400:
            return None, f"Odesli returned HTTP {resp.status_code}"

        try:
            payload = resp.json()
        except ValueError:
            return None, "Odesli returned invalid JSON"

        return extract_spotify_url_from_odesli(payload), None

    async def _request_with_backoff(
        self,
        *,
        client: httpx.AsyncClient,
        url: str,
        params: dict[str, str],
        limiter: _AsyncHostLimiter,
        provider_label: str,
    ) -> tuple[httpx.Response | None, str | None]:
        headers = {
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }

        for attempt in range(self._max_retries + 1):
            await limiter.wait_turn()
            try:
                resp = await client.get(url, params=params, headers=headers)
            except httpx.HTTPError as exc:
                if attempt < self._max_retries:
                    delay = min(self._max_retry_delay, self._backoff_base * (2**attempt))
                    if delay > 0.0:
                        await self._sleep(delay)
                    continue
                return None, f"{provider_label} request failed: {exc}"

            if resp.status_code not in _RETRYABLE_STATUS_CODES:
                return resp, None

            if attempt >= self._max_retries:
                return None, f"{provider_label} throttled/unavailable (HTTP {resp.status_code})"

            delay = _compute_retry_delay(
                resp=resp,
                attempt=attempt,
                backoff_base=self._backoff_base,
                max_delay=self._max_retry_delay,
            )
            await limiter.penalize(delay)
            if delay > 0.0:
                await self._sleep(delay)

        return None, f"{provider_label} retries exhausted"


class SpotifyApiResolver:
    """Optional ``SPOTIFY_CLIENT_ID`` turbo adapter conforming to ``ResolverBackend`` (DS-02)."""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        *,
        fallback_backend: ResolverBackend | None = None,
        user_agent: str = DEFAULT_BRIDGE_USER_AGENT,
        clock: ClockFunc = time.monotonic,
    ) -> None:
        self._client_id = client_id.strip()
        self._client_secret = client_secret.strip()
        if not self._client_id or not self._client_secret:
            raise ValueError("SpotifyApiResolver requires non-empty client_id and client_secret.")
        self._fallback = fallback_backend
        self._user_agent = user_agent
        self._clock = clock
        self._token_lock = asyncio.Lock()
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    async def resolve_candidate(
        self,
        candidate: CatalogCandidate,
        *,
        client: httpx.AsyncClient,
    ) -> CandidateResolution:
        direct_url = canonicalize_spotify_track_url(candidate.source_url)
        if direct_url is not None:
            return CandidateResolution(spotify_url=direct_url, source="passthrough")

        notes: list[str] = []
        token, err = await self._get_access_token(client=client)
        if err is not None:
            notes.append(err)
        elif token is not None:
            spotify_url, search_err = await self._search_spotify(
                candidate,
                token=token,
                client=client,
            )
            if search_err:
                notes.append(search_err)
            if spotify_url is not None:
                return CandidateResolution(
                    spotify_url=spotify_url,
                    source="spotify_api",
                    notes=tuple(notes),
                )

        if self._fallback is not None:
            fallback_res = await self._fallback.resolve_candidate(candidate, client=client)
            return CandidateResolution(
                spotify_url=fallback_res.spotify_url,
                source=fallback_res.source,
                notes=(*notes, *fallback_res.notes),
            )

        return CandidateResolution(spotify_url=None, source=None, notes=tuple(notes))

    async def _get_access_token(
        self,
        *,
        client: httpx.AsyncClient,
    ) -> tuple[str | None, str | None]:
        now = self._clock()
        if self._access_token and now + 30.0 < self._token_expires_at:
            return self._access_token, None

        async with self._token_lock:
            now = self._clock()
            if self._access_token and now + 30.0 < self._token_expires_at:
                return self._access_token, None

            creds = f"{self._client_id}:{self._client_secret}".encode("utf-8")
            basic = base64.b64encode(creds).decode("ascii")
            try:
                resp = await client.post(
                    SPOTIFY_TOKEN_URL,
                    data={"grant_type": "client_credentials"},
                    headers={
                        "Authorization": f"Basic {basic}",
                        "User-Agent": self._user_agent,
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:  # noqa: BLE001 — degrade gracefully to keyless fallback
                return None, f"Spotify token exchange failed: {exc}"

            token = str(payload.get("access_token") or "").strip() if isinstance(payload, dict) else ""
            expires_in = (
                float(payload.get("expires_in") or 3600.0) if isinstance(payload, dict) else 3600.0
            )
            if not token:
                return None, "Spotify token response missing access_token"
            self._access_token = token
            self._token_expires_at = self._clock() + max(60.0, expires_in)
            return token, None

    async def _search_spotify(
        self,
        candidate: CatalogCandidate,
        *,
        token: str,
        client: httpx.AsyncClient,
    ) -> tuple[str | None, str | None]:
        queries: list[str] = []
        if candidate.isrc:
            clean_isrc = re.sub(r"[^A-Za-z0-9]", "", candidate.isrc).upper()
            if len(clean_isrc) >= 10:
                queries.append(f"isrc:{clean_isrc}")
        if candidate.artist and candidate.title:
            queries.append(f'track:"{candidate.title}" artist:"{candidate.artist}"')
        elif candidate.title:
            queries.append(candidate.title)

        headers = {
            "Authorization": f"Bearer {token}",
            "User-Agent": self._user_agent,
            "Accept": "application/json",
        }

        for q in queries:
            try:
                resp = await client.get(
                    SPOTIFY_SEARCH_URL,
                    params={"type": "track", "limit": "5", "q": q},
                    headers=headers,
                )
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:  # noqa: BLE001
                return None, f"Spotify search failed: {exc}"

            tracks_obj = payload.get("tracks", {}) if isinstance(payload, dict) else {}
            items = tracks_obj.get("items", []) if isinstance(tracks_obj, dict) else []
            for item in items:
                if not isinstance(item, dict):
                    continue
                ext_urls = item.get("external_urls")
                raw_url = ext_urls.get("spotify") if isinstance(ext_urls, dict) else None
                canonical = canonicalize_spotify_track_url(raw_url)
                if canonical is None and item.get("id"):
                    canonical = canonicalize_spotify_track_url(f"spotify:track:{item['id']}")
                if canonical is not None:
                    return canonical, None

        return None, None


def build_default_backend() -> ResolverBackend:
    """Build the default stateless ``ResolverBackend`` (keyless unless Spotify creds exist)."""
    keyless = KeylessBridgeResolver()
    client_id = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
    client_secret = os.environ.get("SPOTIFY_CLIENT_SECRET", "").strip()
    if client_id and client_secret:
        return SpotifyApiResolver(
            client_id=client_id,
            client_secret=client_secret,
            fallback_backend=keyless,
        )
    return keyless


def extract_spotify_url_from_listenbrainz_row(row: Any) -> str | None:
    """Extract a canonical Spotify track URL from a ListenBrainz Labs JSON result row."""
    if not isinstance(row, dict):
        return None
    track_ids = row.get("spotify_track_ids")
    if isinstance(track_ids, list):
        for raw_id in track_ids:
            if isinstance(raw_id, str) and raw_id.strip():
                canonical = canonicalize_spotify_track_url(f"spotify:track:{raw_id.strip()}")
                if canonical is not None:
                    return canonical
    single_id = row.get("spotify_track_id")
    if isinstance(single_id, str) and single_id.strip():
        return canonicalize_spotify_track_url(f"spotify:track:{single_id.strip()}")
    return None


def extract_spotify_url_from_musicbrainz(payload: Any) -> str | None:
    """Extract a canonical ``https://open.spotify.com/track/<id>`` URL from MusicBrainz JSON."""
    if not isinstance(payload, dict):
        return None

    direct = _scan_mb_relations(payload.get("relations"))
    if direct is not None:
        return direct

    recordings = payload.get("recordings")
    if isinstance(recordings, list):
        for rec in recordings:
            if isinstance(rec, dict):
                found = _scan_mb_relations(rec.get("relations"))
                if found is not None:
                    return found

    return None


def extract_spotify_url_from_odesli(payload: Any) -> str | None:
    """Extract a canonical ``https://open.spotify.com/track/<id>`` URL from Odesli JSON."""
    if not isinstance(payload, dict):
        return None

    links_by_platform = payload.get("linksByPlatform")
    if isinstance(links_by_platform, dict):
        spotify_info = links_by_platform.get("spotify")
        if isinstance(spotify_info, dict):
            for field_name in ("url", "nativeAppUriDesktop", "entityUniqueId"):
                raw_val = spotify_info.get(field_name)
                if isinstance(raw_val, str):
                    canonical = canonicalize_spotify_track_url(raw_val)
                    if canonical is not None:
                        return canonical

    entities = payload.get("entitiesByUniqueId")
    if isinstance(entities, dict):
        for entity_key, entity_val in entities.items():
            if isinstance(entity_key, str):
                canonical_key = canonicalize_spotify_track_url(entity_key)
                if canonical_key is not None:
                    return canonical_key
            if isinstance(entity_val, dict):
                provider = str(entity_val.get("apiProvider") or "").lower()
                track_id = str(entity_val.get("id") or "").strip()
                if provider == "spotify" and track_id:
                    canonical_entity = canonicalize_spotify_track_url(f"spotify:track:{track_id}")
                    if canonical_entity is not None:
                        return canonical_entity

    return None


# ---------------------------------------------------------------------------
# Stateless orchestration functions (passthrough + SQLite cache + batch dedup)
# ---------------------------------------------------------------------------


def resolve_single_candidate(
    candidate: CatalogCandidate,
    *,
    cache_path: CachePathArg = _USE_DEFAULT_CACHE,
    backend: ResolverBackend | None = None,
    timeout_seconds: float = DEFAULT_BRIDGE_TIMEOUT_SECONDS,
) -> CandidateResolution:
    """Synchronously resolve one ``CatalogCandidate`` via SQLite cache + ``ResolverBackend``."""
    return asyncio.run(
        resolve_single_candidate_async(
            candidate,
            cache_path=cache_path,
            backend=backend,
            timeout_seconds=timeout_seconds,
        )
    )


async def resolve_single_candidate_async(
    candidate: CatalogCandidate,
    *,
    cache_path: CachePathArg = _USE_DEFAULT_CACHE,
    backend: ResolverBackend | None = None,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = DEFAULT_BRIDGE_TIMEOUT_SECONDS,
) -> CandidateResolution:
    """Resolve one ``CatalogCandidate`` using read-through SQLite cache and ``backend``."""
    direct_url = canonicalize_spotify_track_url(candidate.source_url)
    if direct_url is not None:
        return CandidateResolution(spotify_url=direct_url, source="passthrough")

    effective_cache = _resolve_cache_path(cache_path)
    keys = build_lookup_keys(
        isrc=candidate.isrc,
        source_url=candidate.source_url,
        artist=candidate.artist,
        title=candidate.title,
    )
    cached_url = cache_get(effective_cache, keys)
    if cached_url is not None:
        return CandidateResolution(spotify_url=cached_url, source="cache")

    active_backend = backend if backend is not None else build_default_backend()

    if client is not None:
        outcome = await active_backend.resolve_candidate(candidate, client=client)
    else:
        timeout = httpx.Timeout(timeout_seconds)
        headers = {"User-Agent": DEFAULT_BRIDGE_USER_AGENT}
        async with httpx.AsyncClient(
            timeout=timeout,
            headers=headers,
            follow_redirects=True,
        ) as owned_client:
            outcome = await active_backend.resolve_candidate(candidate, client=owned_client)

    canonical = canonicalize_spotify_track_url(outcome.spotify_url)
    if canonical is None:
        return CandidateResolution(spotify_url=None, source=None, notes=outcome.notes)

    cache_put(effective_cache, keys, canonical, source=outcome.source or "")
    return CandidateResolution(
        spotify_url=canonical,
        source=outcome.source,
        notes=outcome.notes,
    )


def resolve_tracks(
    catalog_results: Sequence[CatalogMatchResult],
    *,
    cache_path: CachePathArg = _USE_DEFAULT_CACHE,
    backend: ResolverBackend | None = None,
    timeout_seconds: float = DEFAULT_BRIDGE_TIMEOUT_SECONDS,
    max_concurrency: int = DEFAULT_BRIDGE_CONCURRENCY,
    on_progress: ProgressCallback | None = None,
) -> list[ResolvedTrack]:
    """Synchronously resolve a batch of Stage 1 ``CatalogMatchResult`` items."""
    if not catalog_results:
        return []
    return asyncio.run(
        resolve_tracks_async(
            catalog_results,
            cache_path=cache_path,
            backend=backend,
            timeout_seconds=timeout_seconds,
            max_concurrency=max_concurrency,
            on_progress=on_progress,
        )
    )


async def resolve_tracks_async(
    catalog_results: Sequence[CatalogMatchResult],
    *,
    cache_path: CachePathArg = _USE_DEFAULT_CACHE,
    backend: ResolverBackend | None = None,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = DEFAULT_BRIDGE_TIMEOUT_SECONDS,
    max_concurrency: int = DEFAULT_BRIDGE_CONCURRENCY,
    on_progress: ProgressCallback | None = None,
) -> list[ResolvedTrack]:
    """Resolve Stage 1 ``CatalogMatchResult`` items into canonical Spotify track links."""
    if not catalog_results:
        return []

    effective_cache = _resolve_cache_path(cache_path)
    active_backend = backend if backend is not None else build_default_backend()
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    inflight: dict[str, asyncio.Task[CandidateResolution]] = {}
    inflight_lock = asyncio.Lock()
    pre_resolved: dict[str, CandidateResolution] = {}
    total = len(catalog_results)

    def _dedup_key_for(cand: CatalogCandidate) -> tuple[str, tuple[str, ...]]:
        keys = build_lookup_keys(
            isrc=cand.isrc,
            source_url=cand.source_url,
            artist=cand.artist,
            title=cand.title,
        )
        primary = keys[0] if keys else f"{cand.source}:{cand.source_track_id}"
        return primary, keys

    async def _resolve_with_client(active_client: httpx.AsyncClient) -> list[ResolvedTrack]:
        # Pre-scan uncached candidates so KeylessBridgeResolver can resolve most of the
        # batch in one fast ListenBrainz Labs POST before 1 req/sec MusicBrainz calls.
        if isinstance(active_backend, KeylessBridgeResolver):
            uncached_by_key: dict[str, tuple[CatalogCandidate, tuple[str, ...]]] = {}
            for match in catalog_results:
                if extract_spotify_track_url(match.parsed.raw_line) is not None:
                    continue
                best = match.best
                if match.confidence == "Unmatched" or best is None:
                    continue
                if canonicalize_spotify_track_url(best.source_url) is not None:
                    continue
                dedup_key, keys = _dedup_key_for(best)
                if dedup_key in uncached_by_key:
                    continue
                if cache_get(effective_cache, keys) is not None:
                    continue
                uncached_by_key[dedup_key] = (best, keys)

            if uncached_by_key:
                ordered_entries = list(uncached_by_key.items())
                batch_cands = [entry[1][0] for entry in ordered_entries]
                batch_hits = await active_backend.resolve_candidates_batch(
                    batch_cands,
                    client=active_client,
                )
                for (dedup_key, (_cand, keys)), hit in zip(
                    ordered_entries, batch_hits, strict=False
                ):
                    if hit is not None and hit.spotify_url is not None:
                        canonical = canonicalize_spotify_track_url(hit.spotify_url)
                        if canonical is not None:
                            cache_put(
                                effective_cache,
                                keys,
                                canonical,
                                source=hit.source or "",
                            )
                            pre_resolved[dedup_key] = CandidateResolution(
                                spotify_url=canonical,
                                source=hit.source,
                                notes=hit.notes,
                            )

        async def _resolve_candidate_dedup(cand: CatalogCandidate) -> CandidateResolution:
            direct_cand_url = canonicalize_spotify_track_url(cand.source_url)
            if direct_cand_url is not None:
                return CandidateResolution(spotify_url=direct_cand_url, source="passthrough")

            dedup_key, keys = _dedup_key_for(cand)
            if dedup_key in pre_resolved:
                return pre_resolved[dedup_key]

            cached = cache_get(effective_cache, keys)
            if cached is not None:
                return CandidateResolution(spotify_url=cached, source="cache")

            async with inflight_lock:
                existing_task = inflight.get(dedup_key)
                if existing_task is None:

                    async def _run_uncached() -> CandidateResolution:
                        second_check = cache_get(effective_cache, keys)
                        if second_check is not None:
                            return CandidateResolution(spotify_url=second_check, source="cache")

                        async with semaphore:
                            if isinstance(active_backend, KeylessBridgeResolver):
                                outcome = await active_backend.resolve_candidate(
                                    cand,
                                    client=active_client,
                                    skip_listenbrainz_metadata=True,
                                )
                            else:
                                outcome = await active_backend.resolve_candidate(
                                    cand,
                                    client=active_client,
                                )

                        canonical = canonicalize_spotify_track_url(outcome.spotify_url)
                        if canonical is None:
                            return CandidateResolution(
                                spotify_url=None,
                                source=None,
                                notes=outcome.notes,
                            )

                        cache_put(
                            effective_cache,
                            keys,
                            canonical,
                            source=outcome.source or "",
                        )
                        return CandidateResolution(
                            spotify_url=canonical,
                            source=outcome.source,
                            notes=outcome.notes,
                        )

                    existing_task = asyncio.create_task(_run_uncached())
                    inflight[dedup_key] = existing_task

            return await existing_task

        async def _resolve_one_row(idx: int, match: CatalogMatchResult) -> ResolvedTrack:
            raw_passthrough = extract_spotify_track_url(match.parsed.raw_line)
            if raw_passthrough is not None:
                passthrough_res = ResolvedTrack(
                    catalog_result=match,
                    confidence="High",
                    spotify_url=raw_passthrough,
                    resolved_candidate=match.best,
                    resolution_source="passthrough",
                    notes=match.notes,
                )
                if on_progress is not None:
                    on_progress(idx + 1, total, passthrough_res)
                return passthrough_res

            best = match.best
            if match.confidence == "Unmatched" or best is None:
                unmatched = ResolvedTrack(
                    catalog_result=match,
                    confidence="Unmatched",
                    spotify_url=None,
                    resolved_candidate=None,
                    resolution_source=None,
                    notes=match.notes,
                )
                if on_progress is not None:
                    on_progress(idx + 1, total, unmatched)
                return unmatched

            outcome = await _resolve_candidate_dedup(best)
            if outcome.spotify_url is not None:
                resolved = ResolvedTrack(
                    catalog_result=match,
                    confidence=match.confidence,
                    spotify_url=outcome.spotify_url,
                    resolved_candidate=best,
                    resolution_source=outcome.source,
                    notes=(*match.notes, *outcome.notes),
                )
            else:
                # Per DS-04: downgrade to Unmatched when no Spotify track URL can be found.
                resolved = ResolvedTrack(
                    catalog_result=match,
                    confidence="Unmatched",
                    spotify_url=None,
                    resolved_candidate=best,
                    resolution_source=None,
                    notes=(
                        *match.notes,
                        *outcome.notes,
                        "No Spotify track link found via configured bridge resolvers",
                    ),
                )

            if on_progress is not None:
                on_progress(idx + 1, total, resolved)
            return resolved

        return list(
            await asyncio.gather(
                *(_resolve_one_row(idx, match) for idx, match in enumerate(catalog_results))
            )
        )

    if client is not None:
        return await _resolve_with_client(client)

    timeout = httpx.Timeout(timeout_seconds)
    headers = {"User-Agent": DEFAULT_BRIDGE_USER_AGENT}
    async with httpx.AsyncClient(
        timeout=timeout,
        headers=headers,
        follow_redirects=True,
    ) as owned_client:
        return await _resolve_with_client(owned_client)


def _resolve_cache_path(cache_path: CachePathArg) -> Path | None:
    if isinstance(cache_path, _DefaultCacheSentinel):
        return default_cache_path()
    return cache_path


def _strip_feat_and_edition(text: str) -> str:
    s = _FEAT_STRIP_RE.sub("", text)
    s = _EDITION_STRIP_RE.sub("", s)
    return s.strip()


def _extract_primary_artist(artist: str) -> str:
    cleaned = _strip_feat_and_edition(artist) or artist
    parts = [p.strip() for p in _PRIMARY_ARTIST_SPLIT_RE.split(cleaned) if p.strip()]
    return parts[0] if parts else cleaned.strip()


def _escape_lucene_phrase(text: str) -> str:
    """Escape only ``\\`` and ``"`` inside a double-quoted MusicBrainz Lucene phrase."""
    return _LUCENE_PHRASE_SPECIAL_RE.sub(r"\\\1", text.strip())


def _escape_lucene_term(text: str) -> str:
    return _LUCENE_TERM_SPECIAL_RE.sub(r"\\\1", text.strip())


def _normalize_compare(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    s = s.replace("&", " and ").replace("+", " and ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _recording_matches_candidate(cand: CatalogCandidate, rec: dict[str, Any]) -> bool:
    """Verify qualifier parity & artist/title similarity before hydrating a sibling MBID."""
    try:
        mb_score = int(rec.get("score") or 0)
    except (TypeError, ValueError):
        mb_score = 0
    if mb_score < 85:
        return False

    rec_title = str(rec.get("title") or "").strip()
    rec_disambig = str(rec.get("disambiguation") or "").strip()
    if not rec_title:
        return False

    cand_quals = extract_qualifiers(cand.title)
    combined_rec_label = f"{rec_title} ({rec_disambig})" if rec_disambig else rec_title
    rec_quals = extract_qualifiers(combined_rec_label)
    if rec_quals != cand_quals:
        return False

    # Guard against unrequested remixes/bootlegs/karaoke/live notes in disambiguation text.
    if not cand_quals and _UNWANTED_RECORDING_NOISE_RE.search(combined_rec_label):
        return False

    cand_base_title = _normalize_compare(_strip_feat_and_edition(cand.title) or cand.title)
    rec_base_title = _normalize_compare(_strip_feat_and_edition(rec_title) or rec_title)
    if not cand_base_title or not rec_base_title:
        return False
    if fuzz.ratio(cand_base_title, rec_base_title) < 85.0:
        return False

    # Validate artist credit matches primary artist so covers/tributes never slip through.
    credits = rec.get("artist-credit")
    credit_names: list[str] = []
    if isinstance(credits, list):
        for entry in credits:
            if isinstance(entry, dict):
                name = str(entry.get("name") or "").strip()
                if name:
                    credit_names.append(name)
                art_obj = entry.get("artist")
                if isinstance(art_obj, dict):
                    art_name = str(art_obj.get("name") or "").strip()
                    if art_name:
                        credit_names.append(art_name)

    if credit_names:
        primary_norm = _normalize_compare(_extract_primary_artist(cand.artist))
        best_artist_sim = max(
            fuzz.ratio(primary_norm, _normalize_compare(cn)) for cn in credit_names
        )
        if best_artist_sim < 80.0:
            return False

    return True


def _scan_mb_relations(relations: Any) -> str | None:
    if not isinstance(relations, list):
        return None
    for rel in relations:
        if not isinstance(rel, dict):
            continue
        url_obj = rel.get("url")
        if isinstance(url_obj, dict):
            canonical = canonicalize_spotify_track_url(url_obj.get("resource"))
            if canonical is not None:
                return canonical
        target = rel.get("target")
        if isinstance(target, str):
            canonical_target = canonicalize_spotify_track_url(target)
            if canonical_target is not None:
                return canonical_target
    return None


def _compute_retry_delay(
    *,
    resp: httpx.Response,
    attempt: int,
    backoff_base: float,
    max_delay: float,
) -> float:
    retry_after = resp.headers.get("Retry-After", "").strip()
    if retry_after:
        try:
            parsed = float(retry_after)
            if parsed >= 0.0:
                return min(max_delay, max(0.0, parsed))
        except ValueError:
            pass
    return min(max_delay, backoff_base * (2**attempt))
