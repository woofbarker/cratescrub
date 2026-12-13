"""Stateless read-through SQLite disk cache for Spotify track links (OI-03 / DS-02).

Stores canonical ``https://open.spotify.com/track/<id>`` mappings keyed by:
1. ``isrc:<ISRC>`` (exact recording ISRC)
2. ``url:<source_url>`` (canonicalized Deezer / Apple Music track URL)
3. ``at:<norm_artist>|<norm_title>`` (normalized artist and track title)

Contains zero global singletons or in-memory session state; callers pass an
explicit ``cache_path`` (or ``default_cache_path()``) to pure read/write helpers.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
import time
import unicodedata
from urllib.parse import urlsplit, urlunsplit

CACHE_ENV_VAR = "CRATESCRUB_CACHE_PATH"
_SQLITE_TIMEOUT_SECONDS = 5.0

_SPOTIFY_WEB_URL_RE = re.compile(
    r"^https?://open\.spotify\.com/(?:intl-[A-Za-z0-9-]+/)?track/([A-Za-z0-9]{15,30})(?:[/?#]|$)",
    re.IGNORECASE,
)
_SPOTIFY_URI_RE = re.compile(r"^spotify:track:([A-Za-z0-9]{15,30})$", re.IGNORECASE)
_ODESLI_ENTITY_RE = re.compile(r"^SPOTIFY_SONG::([A-Za-z0-9]{15,30})$", re.IGNORECASE)

_INLINE_SPOTIFY_WEB_URL_RE = re.compile(
    r"https?://open\.spotify\.com/(?:intl-[A-Za-z0-9-]+/)?track/([A-Za-z0-9]{15,30})(?=[/?#\s)\]>'\",]|$)",
    re.IGNORECASE,
)
_INLINE_SPOTIFY_URI_RE = re.compile(
    r"\bspotify:track:([A-Za-z0-9]{15,30})\b",
    re.IGNORECASE,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS spotify_link_cache (
    lookup_key TEXT PRIMARY KEY,
    spotify_url TEXT NOT NULL,
    resolver_source TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);
"""


def default_cache_path() -> Path:
    """Return the default persistent SQLite cache path (``~/.cache/cratescrub/cache.db``)."""
    env_override = os.environ.get(CACHE_ENV_VAR, "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return Path.home() / ".cache" / "cratescrub" / "cache.db"


def canonicalize_spotify_track_url(raw: str | None) -> str | None:
    """Normalize a Spotify track URL, URI, or Odesli entity ID for Spotify Desktop paste.

    Strips query parameters (such as ``?si=...``), trailing slashes, and locale path
    prefixes so output is strictly ``https://open.spotify.com/track/<id>``.
    """
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None

    for pattern in (_SPOTIFY_WEB_URL_RE, _SPOTIFY_URI_RE, _ODESLI_ENTITY_RE):
        match = pattern.match(cleaned)
        if match:
            track_id = match.group(1)
            return f"https://open.spotify.com/track/{track_id}"

    return None


def extract_spotify_track_url(text: str | None) -> str | None:
    """Extract a canonical ``https://open.spotify.com/track/<id>`` URL from anywhere in ``text``."""
    if not text:
        return None
    direct = canonicalize_spotify_track_url(text)
    if direct is not None:
        return direct
    for pattern in (_INLINE_SPOTIFY_WEB_URL_RE, _INLINE_SPOTIFY_URI_RE):
        match = pattern.search(text)
        if match:
            return f"https://open.spotify.com/track/{match.group(1)}"
    return None


def normalize_isrc_key(isrc: str | None) -> str | None:
    """Build a normalized ``isrc:<ISRC>`` lookup key, or ``None`` if invalid."""
    if not isrc:
        return None
    alnum = re.sub(r"[^A-Za-z0-9]", "", isrc).upper()
    if len(alnum) < 10:
        return None
    return f"isrc:{alnum}"


def normalize_source_url_key(source_url: str | None) -> str | None:
    """Build a normalized ``url:<source_url>`` key preserving query IDs like Apple Music ``?i=``."""
    if not source_url:
        return None
    raw = source_url.strip()
    if not raw:
        return None
    parts = urlsplit(raw)
    if not parts.scheme or not parts.netloc:
        return None
    clean_path = parts.path.rstrip("/") or "/"
    normalized = urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), clean_path, parts.query, "")
    )
    return f"url:{normalized}"


def normalize_artist_title_key(artist: str, title: str) -> str | None:
    """Build a normalized ``at:<artist>|<title>`` lookup key, or ``None`` if either side is empty."""
    norm_artist = _normalize_key_token(artist)
    norm_title = _normalize_key_token(title)
    if not norm_artist or not norm_title:
        return None
    return f"at:{norm_artist}|{norm_title}"


def build_lookup_keys(
    *,
    isrc: str | None = None,
    source_url: str | None = None,
    artist: str = "",
    title: str = "",
) -> tuple[str, ...]:
    """Return ordered lookup keys from most specific (ISRC) to normalized ``(artist, title)``."""
    ordered: list[str] = []
    for key in (
        normalize_isrc_key(isrc),
        normalize_source_url_key(source_url),
        normalize_artist_title_key(artist, title),
    ):
        if key and key not in ordered:
            ordered.append(key)
    return tuple(ordered)


def cache_get(cache_path: Path | None, keys: Sequence[str]) -> str | None:
    """Read a cached canonical Spotify track URL for the first matching key in ``keys``."""
    if cache_path is None or not keys or not cache_path.is_file():
        return None

    placeholders = ",".join("?" for _ in keys)
    query = (
        f"SELECT lookup_key, spotify_url FROM spotify_link_cache "  # noqa: S608
        f"WHERE lookup_key IN ({placeholders})"
    )

    try:
        with closing(sqlite3.connect(cache_path, timeout=_SQLITE_TIMEOUT_SECONDS)) as conn:
            rows = conn.execute(query, tuple(keys)).fetchall()
    except sqlite3.Error:
        return None

    if not rows:
        return None

    by_key = {str(k): str(v) for k, v in rows}
    for key in keys:
        hit = canonicalize_spotify_track_url(by_key.get(key))
        if hit is not None:
            return hit
    return None


def cache_put(
    cache_path: Path | None,
    keys: Sequence[str],
    spotify_url: str,
    *,
    source: str = "",
) -> None:
    """Persist a canonical Spotify track URL across all provided lookup ``keys``."""
    if cache_path is None or not keys:
        return

    canonical = canonicalize_spotify_track_url(spotify_url)
    if canonical is None:
        raise ValueError(f"Refusing to cache non-canonical Spotify track URL: {spotify_url!r}")

    unique_keys = tuple(dict.fromkeys(k for k in keys if k))
    if not unique_keys:
        return

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    records = [(key, canonical, source, now) for key in unique_keys]

    with closing(sqlite3.connect(cache_path, timeout=_SQLITE_TIMEOUT_SECONDS)) as conn, conn:
        conn.execute(_SCHEMA_SQL)
        conn.executemany(
            """
            INSERT OR REPLACE INTO spotify_link_cache
                (lookup_key, spotify_url, resolver_source, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            records,
        )


def _normalize_key_token(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    stripped = stripped.replace("&", " and ").replace("+", " and ")
    stripped = re.sub(r"[^\w\s]", " ", stripped)
    return re.sub(r"\s+", " ", stripped).strip()
