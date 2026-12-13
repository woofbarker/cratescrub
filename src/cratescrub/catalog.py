"""Stateless public-catalog candidate search and studio-original ranker (OI-02).

Implements Stage 1 of the two-stage keyless pipeline (DS-02) and the studio-original
ranking & confidence tier rules (DS-04):
- Pure, deterministic ``rank_candidates`` function over immutable value objects.
- Stateless concurrent batch lookup (``search_catalog`` / ``search_catalog_async``)
  querying Deezer Public Search API primary (hydrating top-3 winners for ISRC and
  release year) with automatic iTunes Search API fallback/augmentation.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, replace
import re
from typing import Any, Literal
import unicodedata
from urllib.parse import quote

import httpx
from rapidfuzz import fuzz

from cratescrub.cache import extract_spotify_track_url
from cratescrub.parser import ParsedTrack, extract_qualifiers

ConfidenceTier = Literal["High", "Review", "Unmatched"]
CatalogSource = Literal["deezer", "itunes", "spotify"]

DEEZER_SEARCH_URL = "https://api.deezer.com/search"
DEEZER_TRACK_URL = "https://api.deezer.com/track"
ITUNES_SEARCH_URL = "https://itunes.apple.com/search"

DEFAULT_TIMEOUT_SECONDS = 8.0
DEFAULT_MAX_CONCURRENCY = 6
TOP_K_CANDIDATES = 3

# Heavy penalties (DS-04) checked across candidate title, album, and artist.
_KARAOKE_RE = re.compile(r"\bkaraoke\b", re.IGNORECASE)
_TRIBUTE_RE = re.compile(
    r"\b(?:"
    r"tribute(?:\s+to)?"
    r"|originally\s+performed\s+by"
    r"|made\s+famous\s+by"
    r"|in\s+the\s+style\s+of"
    r"|salute\s+to"
    r"|lullaby\s+renditions?"
    r"|8[\s-]?bit\s+(?:tribute|universe|arcade)"
    r"|piano\s+tribute"
    r")\b",
    re.IGNORECASE,
)
_COMMENTARY_RE = re.compile(r"\b(?:commentary|track\s+by\s+track)\b", re.IGNORECASE)
_SPED_UP_RE = re.compile(r"\b(?:sped[\s-]+up|nightcore)\b", re.IGNORECASE)
_SLOWED_RE = re.compile(r"\bslowed(?:\s*(?:\+|and|&)\s*reverb)?\b", re.IGNORECASE)
_CLUB_MIX_RE = re.compile(r"\b(?:club|festival)\s+mix\b", re.IGNORECASE)

# Penalties by canonical qualifier tag when NOT requested by the user.
_UNREQUESTED_PENALTIES: dict[str, float] = {
    "karaoke": 45.0,
    "tribute": 45.0,
    "commentary": 45.0,
    "sped up": 38.0,
    "slowed": 38.0,
    "instrumental": 35.0,
    "live": 22.0,
    "remix": 22.0,
    "acoustic": 20.0,
    "demo": 20.0,
    "vip": 20.0,
    "dub": 18.0,
}
_MISSING_REQUESTED_PENALTY = 18.0
_ARTIST_TITLE_FLIP_PENALTY = 8.0

_FEAT_CLAUSE_RE = re.compile(
    r"(?:"
    r"[\(\[]\s*(?:feat\.?|ft\.?|featuring|with)\s+[^\)\]]+[\)\]]"
    r"|\b(?:feat\.?|ft\.?|featuring)\s+.+$"
    r")",
    re.IGNORECASE,
)
_BENIGN_TITLE_NOISE_RE = re.compile(
    r"(?:"
    r"[\(\[]\s*(?:(?:\d{4}\s+)?remaster(?:ed)?(?:\s+\d{4})?|album\s+version|original\s+(?:mix|version)|explicit|clean|single\s+version|mono|stereo)\s*[\)\]]"
    r"|\s+[-–—]\s+(?:(?:\d{4}\s+)?remaster(?:ed)?(?:\s+\d{4})?(?:\s+version)?|album\s+version|original\s+mix|single\s+version)\b.*$"
    r")",
    re.IGNORECASE,
)
_PAREN_GROUP_RE = re.compile(r"[\(\[][^\)\]]*[\)\]]")
_COLLAB_SPLIT_RE = re.compile(
    r"\s*(?:,|&|\+|/|\band\b|\bx\b|\bvs\.?\b|\bfeat\.?\b|\bft\.?\b|\bfeaturing\b|\bwith\b)\s*",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RawCatalogTrack:
    """Unranked track record normalized from a public catalog provider."""

    source: CatalogSource
    source_track_id: str
    source_url: str
    artist: str
    title: str
    album: str = ""
    release_year: int | None = None
    duration_seconds: int | None = None
    isrc: str | None = None
    preview_url: str | None = None
    artwork_url: str | None = None


@dataclass(frozen=True, slots=True)
class CatalogCandidate:
    """Immutable scored catalog candidate for a parsed track row."""

    source: CatalogSource
    source_track_id: str
    source_url: str
    artist: str
    title: str
    album: str = ""
    release_year: int | None = None
    duration_seconds: int | None = None
    isrc: str | None = None
    preview_url: str | None = None
    artwork_url: str | None = None
    score: float = 0.0
    artist_similarity: float = 0.0
    title_similarity: float = 0.0
    penalties: tuple[str, ...] = ()
    is_artist_title_flip: bool = False
    has_unrequested_qualifier: bool = False


@dataclass(frozen=True, slots=True)
class CatalogMatchResult:
    """Immutable top-3 catalog ranking output for one ``ParsedTrack``."""

    parsed: ParsedTrack
    confidence: ConfidenceTier
    candidates: tuple[CatalogCandidate, ...] = ()
    spotify_search_uri: str = ""
    notes: tuple[str, ...] = ()

    @property
    def best(self) -> CatalogCandidate | None:
        return self.candidates[0] if self.candidates else None


# ---------------------------------------------------------------------------
# Pure, stateless ranking & confidence classification (DS-04)
# ---------------------------------------------------------------------------


def build_spotify_search_uri(parsed: ParsedTrack) -> str:
    """Build a ``spotify:search:...`` URI for manual fallback in Spotify Desktop."""
    query = f"{parsed.artist} {parsed.title}".strip() if parsed.artist else parsed.title.strip()
    if not query:
        query = parsed.raw_line.strip()
    return f"spotify:search:{quote(query)}"


def rank_candidates(
    parsed: ParsedTrack,
    raw_tracks: Sequence[RawCatalogTrack],
    *,
    top_k: int = TOP_K_CANDIDATES,
    notes: Sequence[str] = (),
) -> CatalogMatchResult:
    """Purely score, filter, deduplicate, and classify catalog candidates (DS-04)."""
    spotify_uri = build_spotify_search_uri(parsed)
    if not raw_tracks:
        return CatalogMatchResult(
            parsed=parsed,
            confidence="Unmatched",
            candidates=(),
            spotify_search_uri=spotify_uri,
            notes=tuple(notes),
        )

    scored = [_score_single_candidate(parsed, raw) for raw in raw_tracks]

    # Sort descending by score; prefer candidates with ISRC / preview URL / Deezer on ties.
    scored.sort(
        key=lambda c: (
            round(c.score, 3),
            1 if c.isrc else 0,
            1 if c.preview_url else 0,
            1 if c.source == "deezer" else 0,
        ),
        reverse=True,
    )

    deduped: list[CatalogCandidate] = []
    seen_keys: set[tuple[str, str, str | None]] = set()
    for cand in scored:
        key = (
            _normalize_text(cand.artist),
            _normalize_text(cand.title),
            cand.isrc.upper() if cand.isrc else None,
        )
        # Also collapse exact same normalized artist+title across duplicate compilation uploads
        artist_title_key = (key[0], key[1], None)
        if key in seen_keys or artist_title_key in seen_keys:
            continue
        seen_keys.add(key)
        seen_keys.add(artist_title_key)
        deduped.append(cand)
        if len(deduped) >= top_k:
            break

    confidence = _classify_confidence(parsed, deduped[0] if deduped else None)
    return CatalogMatchResult(
        parsed=parsed,
        confidence=confidence,
        candidates=tuple(deduped),
        spotify_search_uri=spotify_uri,
        notes=tuple(notes),
    )


def _score_single_candidate(parsed: ParsedTrack, raw: RawCatalogTrack) -> CatalogCandidate:
    requested = parsed.requested_qualifiers
    cand_artist_sim, cand_title_sim, is_flip = _compute_artist_and_title_similarity(
        parsed=parsed,
        raw=raw,
        has_requested_qualifiers=bool(requested),
    )

    if parsed.artist:
        base_score = 0.45 * cand_artist_sim + 0.55 * cand_title_sim
    else:
        # Unsplit line (`artist == ""`): rely on combined/title similarity.
        base_score = cand_title_sim

    penalties: list[str] = []
    total_penalty = 0.0
    has_unrequested = False

    if is_flip:
        penalties.append("artist_title_flip")
        total_penalty += _ARTIST_TITLE_FLIP_PENALTY

    detected_cand_qualifiers = _detect_candidate_qualifiers(raw)

    for tag, weight in _UNREQUESTED_PENALTIES.items():
        if tag in detected_cand_qualifiers and tag not in requested:
            penalties.append(f"unrequested:{tag}")
            total_penalty += weight
            has_unrequested = True

    for req_tag in sorted(requested):
        if req_tag not in detected_cand_qualifiers and not _candidate_mentions_qualifier(raw, req_tag):
            penalties.append(f"missing:{req_tag}")
            total_penalty += _MISSING_REQUESTED_PENALTY

    final_score = max(0.0, min(100.0, base_score - total_penalty))

    return CatalogCandidate(
        source=raw.source,
        source_track_id=raw.source_track_id,
        source_url=raw.source_url,
        artist=raw.artist,
        title=raw.title,
        album=raw.album,
        release_year=raw.release_year,
        duration_seconds=raw.duration_seconds,
        isrc=raw.isrc,
        preview_url=raw.preview_url,
        artwork_url=raw.artwork_url,
        score=round(final_score, 2),
        artist_similarity=round(cand_artist_sim, 2),
        title_similarity=round(cand_title_sim, 2),
        penalties=tuple(penalties),
        is_artist_title_flip=is_flip,
        has_unrequested_qualifier=has_unrequested,
    )


def _compute_artist_and_title_similarity(
    *,
    parsed: ParsedTrack,
    raw: RawCatalogTrack,
    has_requested_qualifiers: bool,
) -> tuple[float, float, bool]:
    if not parsed.artist:
        query_norm = _normalize_title(parsed.title)
        cand_full = _normalize_text(f"{raw.artist} {_strip_benign_title_noise(raw.title)}")
        cand_title = _normalize_title(raw.title)
        sim = max(_string_similarity(query_norm, cand_full), _string_similarity(query_norm, cand_title))
        return 0.0, sim, False

    direct_artist_sim = _artist_similarity(parsed.artist, raw.artist)
    direct_title_sim = _title_similarity(
        parsed.title,
        raw.title,
        blend_base_title=has_requested_qualifiers,
    )
    direct_weighted = 0.45 * direct_artist_sim + 0.55 * direct_title_sim

    flip_artist_sim = _artist_similarity(parsed.title, raw.artist)
    flip_title_sim = _title_similarity(
        parsed.artist,
        raw.title,
        blend_base_title=has_requested_qualifiers,
    )
    flip_weighted = 0.45 * flip_artist_sim + 0.55 * flip_title_sim

    if (
        flip_weighted > direct_weighted + 12.0
        and flip_artist_sim >= 78.0
        and flip_title_sim >= 78.0
    ):
        return flip_artist_sim, flip_title_sim, True

    return direct_artist_sim, direct_title_sim, False


def _classify_confidence(parsed: ParsedTrack, best: CatalogCandidate | None) -> ConfidenceTier:
    if best is None:
        return "Unmatched"

    if best.score < 55.0 or best.title_similarity < 60.0:
        return "Unmatched"

    has_missing_req = any(p.startswith("missing:") for p in best.penalties)

    if (
        bool(parsed.artist)
        and not parsed.warnings
        and best.score >= 85.0
        and best.artist_similarity >= 82.0
        and best.title_similarity >= 82.0
        and not best.is_artist_title_flip
        and not best.has_unrequested_qualifier
        and not has_missing_req
    ):
        return "High"

    return "Review"


def _detect_candidate_qualifiers(raw: RawCatalogTrack) -> set[str]:
    found = set(extract_qualifiers(raw.title))

    combined_meta = f"{raw.artist} | {raw.title} | {raw.album}"
    title_and_album = f"{raw.title} | {raw.album}"

    if _KARAOKE_RE.search(combined_meta):
        found.add("karaoke")
    if _TRIBUTE_RE.search(combined_meta):
        found.add("tribute")
    if _COMMENTARY_RE.search(title_and_album):
        found.add("commentary")
    if _SPED_UP_RE.search(title_and_album):
        found.add("sped up")
    if _SLOWED_RE.search(title_and_album):
        found.add("slowed")
    if _CLUB_MIX_RE.search(raw.title):
        found.add("remix")

    return found


def _candidate_mentions_qualifier(raw: RawCatalogTrack, tag: str) -> bool:
    haystack = _normalize_text(f"{raw.title} {raw.album}")
    tag_norm = _normalize_text(tag)
    return bool(tag_norm and tag_norm in haystack)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize_text(text: str) -> str:
    s = _strip_accents(text).lower()
    s = s.replace("&", " and ").replace("+", " and ")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _strip_leading_the(norm_artist: str) -> str:
    if norm_artist.startswith("the ") and len(norm_artist) > 4:
        return norm_artist[4:].strip()
    return norm_artist


def _artist_similarity(query_artist: str, cand_artist: str) -> float:
    q_clean = _FEAT_CLAUSE_RE.sub("", query_artist).strip()
    c_clean = _FEAT_CLAUSE_RE.sub("", cand_artist).strip()

    q_norm = _normalize_text(q_clean)
    c_norm = _normalize_text(c_clean)
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 100.0

    best = _string_similarity(q_norm, c_norm)

    # Leading "The" tolerance ("Smashing Pumpkins" vs "The Smashing Pumpkins")
    q_no_the = _strip_leading_the(q_norm)
    c_no_the = _strip_leading_the(c_norm)
    if q_no_the == c_no_the:
        best = max(best, 99.0)
    else:
        best = max(best, 0.99 * _string_similarity(q_no_the, c_no_the))

    # Multi-artist collaboration tolerance: Deezer often populates only primary artist
    # (`"Skrillex"` for `"Skrillex, Fred again.. & Flowdan"`).
    q_parts = [_normalize_text(p) for p in _COLLAB_SPLIT_RE.split(q_clean) if _normalize_text(p)]
    c_parts = [_normalize_text(p) for p in _COLLAB_SPLIT_RE.split(c_clean) if _normalize_text(p)]
    if len(q_parts) > 1 or len(c_parts) > 1:
        q_primary = _strip_leading_the(q_parts[0]) if q_parts else q_no_the
        c_primary = _strip_leading_the(c_parts[0]) if c_parts else c_no_the
        if q_primary and c_primary:
            # Cap slightly below 100 so an exact multi-artist or exact solo credit wins ties,
            # while still well above the 82.0 `High` threshold.
            collab_sim = min(96.0, 0.96 * _string_similarity(q_primary, c_primary))
            best = max(best, collab_sim)

    return best


def _strip_benign_title_noise(title: str) -> str:
    s = _FEAT_CLAUSE_RE.sub("", title)
    s = _BENIGN_TITLE_NOISE_RE.sub("", s)
    return s.strip()


def _normalize_title(title: str, *, strip_parens: bool = False) -> str:
    s = _strip_benign_title_noise(title)
    if strip_parens:
        without_parens = _PAREN_GROUP_RE.sub("", s).strip()
        if without_parens:
            s = without_parens
    return _normalize_text(s)


def _title_similarity(
    query_title: str,
    cand_title: str,
    *,
    blend_base_title: bool = False,
) -> float:
    q_norm = _normalize_title(query_title)
    c_norm = _normalize_title(cand_title)
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 100.0
    full_sim = _string_similarity(q_norm, c_norm)
    if not blend_base_title:
        return full_sim

    q_base = _normalize_title(query_title, strip_parens=True)
    c_base = _normalize_title(cand_title, strip_parens=True)
    base_sim = _string_similarity(q_base, c_base)
    return max(full_sim, 0.55 * full_sim + 0.45 * base_sim)


def _string_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 100.0
    return 0.65 * fuzz.token_sort_ratio(a, b) + 0.35 * fuzz.ratio(a, b)


# ---------------------------------------------------------------------------
# Stateless Public-Catalog HTTP Lookup (Deezer primary + iTunes fallback)
# ---------------------------------------------------------------------------


def search_catalog(
    tracks: Sequence[ParsedTrack],
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> list[CatalogMatchResult]:
    """Synchronously search public catalogs for a batch of ``ParsedTrack`` items."""
    if not tracks:
        return []
    return asyncio.run(
        search_catalog_async(
            tracks,
            timeout_seconds=timeout_seconds,
            max_concurrency=max_concurrency,
        )
    )


async def search_catalog_async(
    tracks: Sequence[ParsedTrack],
    *,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> list[CatalogMatchResult]:
    """Concurrently search Deezer (with ISRC hydration) and iTunes fallback for ``tracks``."""
    if not tracks:
        return []

    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    if client is not None:
        return await asyncio.gather(
            *(_resolve_one_track(t, client=client, semaphore=semaphore) for t in tracks)
        )

    timeout = httpx.Timeout(timeout_seconds)
    headers = {"User-Agent": "cratescrub/0.1 (+https://github.com/woofbarker/CrateScrub)"}
    async with httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=True) as owned_client:
        return await asyncio.gather(
            *(_resolve_one_track(t, client=owned_client, semaphore=semaphore) for t in tracks)
        )


async def _resolve_one_track(
    parsed: ParsedTrack,
    *,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
) -> CatalogMatchResult:
    direct_spotify_url = extract_spotify_track_url(parsed.raw_line)
    if direct_spotify_url is not None:
        track_id = direct_spotify_url.rsplit("/", 1)[-1]
        clean_title = (
            parsed.title
            if (parsed.title and extract_spotify_track_url(parsed.title) is None)
            else f"Spotify Track ({track_id})"
        )
        passthrough_cand = CatalogCandidate(
            source="spotify",
            source_track_id=track_id,
            source_url=direct_spotify_url,
            artist=parsed.artist or "Spotify",
            title=clean_title,
            score=100.0,
            artist_similarity=100.0,
            title_similarity=100.0,
        )
        return CatalogMatchResult(
            parsed=parsed,
            confidence="High",
            candidates=(passthrough_cand,),
            spotify_search_uri=direct_spotify_url,
        )

    query = f"{parsed.artist} {parsed.title}".strip() if parsed.artist else parsed.title.strip()
    if not query:
        return rank_candidates(parsed, (), notes=("Empty search query",))

    notes: list[str] = []
    deezer_raw: list[RawCatalogTrack] = []
    deezer_failed = False

    try:
        deezer_raw = await _fetch_deezer_search(query, client=client, semaphore=semaphore)
    except Exception as exc:  # noqa: BLE001 — degrade gracefully to iTunes fallback
        deezer_failed = True
        notes.append(f"Deezer lookup failed: {exc}")

    initial_ranked = rank_candidates(parsed, deezer_raw, notes=notes)

    # Query iTunes fallback when Deezer failed, returned nothing, or missed `High` confidence.
    combined_raw = list(deezer_raw)
    if deezer_failed or initial_ranked.confidence != "High":
        try:
            itunes_raw = await _fetch_itunes_search(query, client=client, semaphore=semaphore)
            combined_raw.extend(itunes_raw)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"iTunes lookup failed: {exc}")

    prelim_result = rank_candidates(parsed, combined_raw, notes=notes)
    if not prelim_result.candidates:
        return prelim_result

    # Hydrate only the top-3 winning Deezer candidates for ISRC & release_year.
    hydrated_candidates = await asyncio.gather(
        *(
            _hydrate_deezer_candidate(cand, client=client, semaphore=semaphore)
            for cand in prelim_result.candidates
        )
    )
    return replace(prelim_result, candidates=tuple(hydrated_candidates), notes=tuple(notes))


async def _fetch_deezer_search(
    query: str,
    *,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    limit: int = 10,
) -> list[RawCatalogTrack]:
    async with semaphore:
        resp = await client.get(DEEZER_SEARCH_URL, params={"q": query, "limit": str(limit)})
        resp.raise_for_status()
        payload = resp.json()

    if isinstance(payload, dict) and "error" in payload:
        err = payload["error"]
        msg = err.get("message", "Unknown Deezer API error") if isinstance(err, dict) else str(err)
        raise RuntimeError(msg)

    items = payload.get("data", []) if isinstance(payload, dict) else []
    results: list[RawCatalogTrack] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        parsed_item = _parse_deezer_item(item)
        if parsed_item is not None:
            results.append(parsed_item)
    return results


def _parse_deezer_item(item: dict[str, Any]) -> RawCatalogTrack | None:
    track_id = item.get("id")
    title = str(item.get("title") or "").strip()
    artist_obj = item.get("artist")
    artist = str(artist_obj.get("name") or "").strip() if isinstance(artist_obj, dict) else ""
    if not track_id or not title or not artist:
        return None

    album_obj = item.get("album")
    album = str(album_obj.get("title") or "").strip() if isinstance(album_obj, dict) else ""
    artwork = (
        str(album_obj.get("cover_medium") or album_obj.get("cover") or "").strip() or None
        if isinstance(album_obj, dict)
        else None
    )

    link = str(item.get("link") or f"https://www.deezer.com/track/{track_id}").strip()
    preview = str(item.get("preview") or "").strip() or None
    duration = _safe_int(item.get("duration"))
    isrc = str(item.get("isrc") or "").strip() or None
    year = _extract_year(item.get("release_date"))

    return RawCatalogTrack(
        source="deezer",
        source_track_id=str(track_id),
        source_url=link,
        artist=artist,
        title=title,
        album=album,
        release_year=year,
        duration_seconds=duration,
        isrc=isrc,
        preview_url=preview,
        artwork_url=artwork,
    )


async def _hydrate_deezer_candidate(
    cand: CatalogCandidate,
    *,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
) -> CatalogCandidate:
    if cand.source != "deezer" or (cand.isrc and cand.release_year is not None):
        return cand

    try:
        async with semaphore:
            resp = await client.get(f"{DEEZER_TRACK_URL}/{cand.source_track_id}")
            resp.raise_for_status()
            payload = resp.json()
    except Exception:  # noqa: BLE001 — non-fatal hydration miss; candidate remains usable
        return cand

    if not isinstance(payload, dict) or "error" in payload:
        return cand

    isrc = str(payload.get("isrc") or "").strip() or cand.isrc
    year = _extract_year(payload.get("release_date")) or cand.release_year
    preview = str(payload.get("preview") or "").strip() or cand.preview_url
    return replace(cand, isrc=isrc, release_year=year, preview_url=preview)


async def _fetch_itunes_search(
    query: str,
    *,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    limit: int = 10,
) -> list[RawCatalogTrack]:
    params = {
        "term": query,
        "media": "music",
        "entity": "song",
        "limit": str(limit),
    }
    async with semaphore:
        resp = await client.get(ITUNES_SEARCH_URL, params=params)
        resp.raise_for_status()
        payload = resp.json()

    items = payload.get("results", []) if isinstance(payload, dict) else []
    results: list[RawCatalogTrack] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        parsed_item = _parse_itunes_item(item)
        if parsed_item is not None:
            results.append(parsed_item)
    return results


def _parse_itunes_item(item: dict[str, Any]) -> RawCatalogTrack | None:
    track_id = item.get("trackId")
    title = str(item.get("trackName") or "").strip()
    artist = str(item.get("artistName") or "").strip()
    source_url = str(item.get("trackViewUrl") or "").strip()
    if not track_id or not title or not artist or not source_url:
        return None

    album = str(item.get("collectionName") or "").strip()
    preview = str(item.get("previewUrl") or "").strip() or None
    artwork = str(item.get("artworkUrl100") or "").strip() or None
    millis = _safe_int(item.get("trackTimeMillis"))
    duration = round(millis / 1000) if millis is not None else None
    year = _extract_year(item.get("releaseDate"))

    return RawCatalogTrack(
        source="itunes",
        source_track_id=str(track_id),
        source_url=source_url,
        artist=artist,
        title=title,
        album=album,
        release_year=year,
        duration_seconds=duration,
        isrc=None,
        preview_url=preview,
        artwork_url=artwork,
    )


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _extract_year(date_val: Any) -> int | None:
    if not date_val:
        return None
    m = re.match(r"^((?:19|20)\d{2})", str(date_val).strip())
    return int(m.group(1)) if m else None
