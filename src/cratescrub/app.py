"""Stateless-backed Streamlit local Web UI for CrateScrub (OI-05 / OI-06).

Provides a thin, disposable interactive view shell over the shared stateless core
(``parser``, ``catalog``, ``bridge``, ``cache``, ``cli``):

- Clean tracklist paste input (+ macOS clipboard ``pbpaste`` convenience button)
  with a pinned ``Generate Playlist`` bottom action bar.
- Progressive two-stage resolution: fast catalog lookup followed by Spotify
  track-link matching with a live progress bar (DS-02).
- Unified numbered playlist list where matched rows show a clean green ``✓`` and
  unmatched / review rows highlight inline with ``Needs link`` / ``Review``
  controls (``Search in Spotify``, auto-saving Spotify link paste input,
  candidate swap + 30s audio preview, and ``Fix title or artist`` popover).
- Pinned bottom export bar with Spotify-green ``Copy N links`` button for
  one-shot ``⌘V`` paste into Spotify Desktop (DS-01).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import html
from pathlib import Path

import streamlit as st

from cratescrub.bridge import (
    CandidateResolution,
    ResolutionSource,
    ResolvedTrack,
    resolve_single_candidate,
    resolve_tracks,
)
from cratescrub.cache import (
    build_lookup_keys,
    cache_put,
    default_cache_path,
    extract_spotify_track_url,
)
from cratescrub.catalog import (
    CatalogCandidate,
    CatalogMatchResult,
    ConfidenceTier,
    search_catalog,
)
from cratescrub.cli import read_clipboard_text, write_clipboard_text
from cratescrub.parser import ParsedTrack, extract_qualifiers, parse_tracklist

_HIGH_CONFIDENCE_MIN_SCORE = 82.0

_PRIMARY_MAGENTA = "#E619B5"
_PRIMARY_MAGENTA_HOVER = "#C9149E"
_SPOTIFY_GREEN = "#1DB954"
_SPOTIFY_GREEN_HOVER = "#18A349"
_AMBER_ACCENT = "#D99B26"

_BADGE_STYLES: dict[ConfidenceTier, tuple[str, str, str]] = {
    "High": ("#17a34a", "rgba(29, 185, 84, 0.14)", "rgba(29, 185, 84, 0.40)"),
    "Review": ("#d97706", "rgba(245, 158, 11, 0.15)", "rgba(245, 158, 11, 0.42)"),
    "Unmatched": ("#e11d48", "rgba(225, 29, 72, 0.13)", "rgba(225, 29, 72, 0.38)"),
}

_SOURCE_LABELS: dict[ResolutionSource, str] = {
    "passthrough": "Direct Spotify link",
    "cache": "Saved match",
    "listenbrainz": "ListenBrainz",
    "musicbrainz": "MusicBrainz",
    "odesli": "Odesli",
    "spotify_api": "Spotify",
}

_APP_DESCRIPTION = (
    "Easily turn your tracklists into Playlists you can paste directly into Spotify. "
    "No more adding songs one by one to build playlists you've been shared. "
    "Drop your list, generate your playlist, and enjoy."
)

_INPUT_PLACEHOLDER = "Paste tracks here — one per line, in any format…"


@dataclass(frozen=True, slots=True)
class TrackRowState:
    """Immutable UI view-model wrapping a resolved track and light user overrides."""

    resolved: ResolvedTrack
    selected_index: int = 0
    included: bool = False
    candidate_resolutions: tuple[tuple[int, CandidateResolution], ...] = ()

    @property
    def candidates(self) -> tuple[CatalogCandidate, ...]:
        return self.resolved.catalog_result.candidates

    @property
    def active_candidate(self) -> CatalogCandidate | None:
        cands = self.candidates
        if 0 <= self.selected_index < len(cands):
            return cands[self.selected_index]
        return self.resolved.resolved_candidate

    @property
    def is_passthrough(self) -> bool:
        cand = self.active_candidate
        return (
            self.resolved.resolution_source == "passthrough"
            or (cand is not None and cand.source == "spotify")
        )

    @property
    def can_swap_candidates(self) -> bool:
        return not self.is_passthrough and len(self.candidates) > 1

    @property
    def exportable(self) -> bool:
        return bool(self.resolved.spotify_url)

    def cached_resolution_for(self, index: int) -> CandidateResolution | None:
        for idx, res in self.candidate_resolutions:
            if idx == index:
                return res
        return None


@dataclass(frozen=True, slots=True)
class ExportSummary:
    """Pure export payload and tier breakdown derived from current row states."""

    urls: tuple[str, ...]
    payload: str
    total: int
    high_count: int
    review_count: int
    unmatched_count: int
    selected_count: int


def build_initial_rows(resolved: Sequence[ResolvedTrack]) -> list[TrackRowState]:
    """Convert Stage 2 ``ResolvedTrack`` items into initial UI row view-models."""
    rows: list[TrackRowState] = []
    for item in resolved:
        initial_cache: tuple[tuple[int, CandidateResolution], ...] = ()
        if item.catalog_result.candidates:
            initial_cache = (
                (
                    0,
                    CandidateResolution(
                        spotify_url=item.spotify_url,
                        source=item.resolution_source,
                        notes=item.notes,
                    ),
                ),
            )
        default_included = bool(
            item.spotify_url and item.confidence in {"High", "Review"}
        )
        rows.append(
            TrackRowState(
                resolved=item,
                selected_index=0,
                included=default_included,
                candidate_resolutions=initial_cache,
            )
        )
    return rows


def apply_confidence_filter(
    rows: Sequence[TrackRowState],
    *,
    high_only: bool,
) -> list[TrackRowState]:
    """Toggle row inclusion to either ``High`` only or ``High`` + ``Review``."""
    updated: list[TrackRowState] = []
    for row in rows:
        has_url = bool(row.resolved.spotify_url)
        tier = row.resolved.confidence
        should_include = has_url and (
            tier == "High" or (not high_only and tier == "Review")
        )
        updated.append(replace(row, included=should_include))
    return updated


def set_all_exportable(
    rows: Sequence[TrackRowState],
    *,
    included: bool,
) -> list[TrackRowState]:
    """Select or deselect all rows that have a resolved Spotify URL."""
    return [
        replace(row, included=(included and row.exportable))
        for row in rows
    ]


def classify_swapped_confidence(
    candidate: CatalogCandidate,
    spotify_url: str | None,
) -> ConfidenceTier:
    """Compute confidence tier after a user manually swaps to another candidate."""
    if not spotify_url:
        return "Unmatched"
    if (
        candidate.score >= _HIGH_CONFIDENCE_MIN_SCORE
        and not candidate.has_unrequested_qualifier
        and not candidate.is_artist_title_flip
    ):
        return "High"
    return "Review"


def swap_row_candidate(
    row: TrackRowState,
    new_index: int,
    *,
    cache_path: Path | None = None,
    use_default_cache: bool = True,
    resolver_fn: Callable[..., CandidateResolution] = resolve_single_candidate,
) -> TrackRowState:
    """Switch a row to candidate ``new_index``, resolving its Spotify URL on demand."""
    cands = row.candidates
    if new_index < 0 or new_index >= len(cands):
        raise IndexError(
            f"Candidate index {new_index} out of range for {len(cands)} candidate(s)."
        )
    if new_index == row.selected_index:
        return row

    chosen = cands[new_index]
    resolution = row.cached_resolution_for(new_index)
    updated_cache = row.candidate_resolutions

    if resolution is None:
        if use_default_cache and cache_path is None:
            resolution = resolver_fn(chosen)
        else:
            resolution = resolver_fn(chosen, cache_path=cache_path)
        updated_cache = (*updated_cache, (new_index, resolution))

    new_confidence = classify_swapped_confidence(chosen, resolution.spotify_url)
    notes = tuple(dict.fromkeys((*row.resolved.catalog_result.notes, *resolution.notes)))
    if not resolution.spotify_url:
        notes = tuple(
            dict.fromkeys(
                (*notes, "No Spotify track link found for selected candidate")
            )
        )

    new_resolved = ResolvedTrack(
        catalog_result=row.resolved.catalog_result,
        confidence=new_confidence,
        spotify_url=resolution.spotify_url,
        resolved_candidate=chosen,
        resolution_source=resolution.source,
        notes=notes,
    )
    return TrackRowState(
        resolved=new_resolved,
        selected_index=new_index,
        included=bool(resolution.spotify_url),
        candidate_resolutions=updated_cache,
    )


def re_resolve_edited_row(
    row: TrackRowState,
    new_artist: str,
    new_title: str,
    *,
    cache_path: Path | None = None,
    use_default_cache: bool = True,
    search_fn: Callable[[Sequence[ParsedTrack]], list[CatalogMatchResult]] = search_catalog,
    resolve_fn: Callable[..., list[ResolvedTrack]] = resolve_tracks,
) -> TrackRowState:
    """Re-run Stage 1 + Stage 2 for a single row after inline ``(artist, title)`` edit."""
    clean_artist = new_artist.strip()
    clean_title = new_title.strip()
    edited_parsed = ParsedTrack(
        raw_line=row.resolved.parsed.raw_line,
        artist=clean_artist,
        title=clean_title,
        requested_qualifiers=extract_qualifiers(clean_title),
        warnings=(),
    )
    stage1 = search_fn([edited_parsed])
    if use_default_cache and cache_path is None:
        stage2 = resolve_fn(stage1)
    else:
        stage2 = resolve_fn(stage1, cache_path=cache_path)

    if not stage2:
        fallback_catalog = CatalogMatchResult(
            parsed=edited_parsed,
            confidence="Unmatched",
            candidates=(),
            spotify_search_uri=row.resolved.spotify_search_uri,
            notes=("No resolution returned",),
        )
        return TrackRowState(
            resolved=ResolvedTrack(
                catalog_result=fallback_catalog,
                confidence="Unmatched",
            ),
            selected_index=0,
            included=False,
        )

    return build_initial_rows(stage2)[0]


def apply_manual_spotify_url(
    row: TrackRowState,
    raw_url: str,
    *,
    cache_path: Path | None = None,
) -> TrackRowState:
    """Attach a user-pasted Spotify track URL to a row and persist it locally."""
    canonical = extract_spotify_track_url(raw_url)
    if canonical is None:
        lower = raw_url.strip().lower()
        if "/album/" in lower or "spotify:album:" in lower:
            raise ValueError(
                "That's a Spotify album link, not a song link — open the album, "
                "right-click the song itself, and choose Share → Copy Song Link."
            )
        if "/playlist/" in lower or "spotify:playlist:" in lower:
            raise ValueError(
                "That's a Spotify playlist link, not a song link — right-click "
                "the individual song and choose Share → Copy Song Link."
            )
        if "/artist/" in lower or "spotify:artist:" in lower:
            raise ValueError(
                "That's a Spotify artist link, not a song link — right-click "
                "the individual song and choose Share → Copy Song Link."
            )
        raise ValueError(
            "Enter a valid Spotify track URL (https://open.spotify.com/track/...) "
            "or spotify:track:... URI."
        )

    cand = row.active_candidate
    parsed = row.resolved.parsed

    keys: list[str] = []
    if cand is not None:
        keys.extend(
            build_lookup_keys(
                isrc=cand.isrc,
                source_url=cand.source_url,
                artist=cand.artist,
                title=cand.title,
            )
        )
    if parsed.artist and parsed.title:
        for key in build_lookup_keys(artist=parsed.artist, title=parsed.title):
            if key not in keys:
                keys.append(key)

    if cache_path is not None and keys:
        cache_put(cache_path, keys, canonical, source="manual")

    manual_res = CandidateResolution(
        spotify_url=canonical,
        source="passthrough",
        notes=("Linked manually",),
    )
    updated_cache = tuple(
        (idx, res)
        for idx, res in row.candidate_resolutions
        if idx != row.selected_index
    )
    if row.candidates:
        updated_cache = (*updated_cache, (row.selected_index, manual_res))

    new_resolved = ResolvedTrack(
        catalog_result=row.resolved.catalog_result,
        confidence="High",
        spotify_url=canonical,
        resolved_candidate=cand,
        resolution_source="passthrough",
        notes=("Linked manually",),
    )
    return TrackRowState(
        resolved=new_resolved,
        selected_index=row.selected_index,
        included=True,
        candidate_resolutions=updated_cache,
    )


def assemble_export_payload(rows: Sequence[TrackRowState]) -> ExportSummary:
    """Assemble newline-separated Spotify track URLs and summary counts."""
    urls: list[str] = []
    counts: dict[ConfidenceTier, int] = {"High": 0, "Review": 0, "Unmatched": 0}

    for row in rows:
        counts[row.resolved.confidence] += 1
        if row.included and row.resolved.spotify_url:
            urls.append(row.resolved.spotify_url)

    return ExportSummary(
        urls=tuple(urls),
        payload="\n".join(urls),
        total=len(rows),
        high_count=counts["High"],
        review_count=counts["Review"],
        unmatched_count=counts["Unmatched"],
        selected_count=len(urls),
    )


def format_duration(seconds: int | None) -> str:
    """Format track duration in seconds as ``m:ss``."""
    if seconds is None or seconds < 0:
        return ""
    mins, secs = divmod(int(seconds), 60)
    return f"{mins}:{secs:02d}"


def format_source_label(source: ResolutionSource | None) -> str:
    """Return a user-friendly label for a Stage 2 resolution source."""
    if source is None:
        return "Unresolved"
    return _SOURCE_LABELS.get(source, source)


def _format_penalty_label(penalty: str) -> str:
    """Convert internal penalty codes into plain-English hints."""
    if penalty.startswith("unrequested:"):
        qualifier = penalty.split(":", 1)[1].replace("_", " ").strip()
        return f"{qualifier} version"
    if penalty == "artist_title_flip":
        return "swapped artist/title"
    return penalty.replace("_", " ")


def format_unmatched_reason(row: TrackRowState) -> str:
    """Explain in plain English why an unmatched row has no Spotify link."""
    resolved = row.resolved
    if resolved.spotify_url:
        return ""

    cand = row.active_candidate
    if cand is not None and resolved.catalog_result.confidence != "Unmatched":
        return "Found the song, but couldn't find a direct Spotify link automatically."

    return (
        "Couldn't find a confident match — try editing the artist or title, "
        "or search directly in Spotify."
    )


def format_candidate_label(candidate: CatalogCandidate, index: int) -> str:
    """Format a clean top-3 dropdown option for a ``CatalogCandidate``."""
    parts = [f"#{index + 1}", f"{candidate.artist} — {candidate.title}"]
    if candidate.album:
        album_part = (
            f"{candidate.album} ({candidate.release_year})"
            if candidate.release_year
            else candidate.album
        )
        parts.append(album_part)
    elif candidate.release_year:
        parts.append(f"({candidate.release_year})")

    dur = format_duration(candidate.duration_seconds)
    if dur:
        parts.append(dur)

    if candidate.penalties:
        readable = ", ".join(_format_penalty_label(p) for p in candidate.penalties)
        parts.append(f"⚠ {readable}")
    return " · ".join(parts)


def render_badge_html(confidence: ConfidenceTier) -> str:
    """Render an adaptive translucent HTML pill badge for a confidence tier."""
    fg, bg, border = _BADGE_STYLES[confidence]
    safe_label = html.escape(confidence)
    return (
        f'<span style="display:inline-block;padding:0.16rem 0.6rem;'
        f"border-radius:999px;font-size:0.76rem;font-weight:600;letter-spacing:0.01em;"
        f'color:{fg};background:{bg};border:1px solid {border};">'
        f"{safe_label}</span>"
    )


def render_spotify_search_link_html(
    uri: str,
    label: str = "Search in Spotify",
) -> str:
    """Render an HTML-escaped ``spotify:search:...`` deep-link launcher button."""
    safe_uri = html.escape(uri, quote=True)
    safe_label = html.escape(label)
    return (
        f'<a class="cs-spotify-search-btn" href="{safe_uri}" '
        f'style="display:inline-flex;align-items:center;justify-content:center;'
        f"width:100%;height:2.45rem;padding:0 0.85rem;border-radius:0.5rem;"
        f"font-size:0.86rem;font-weight:600;text-decoration:none;color:inherit;"
        f'background:rgba(128, 128, 128, 0.08);border:1px solid rgba(128, 128, 128, 0.35);">'
        f"{safe_label}</a>"
    )


def _row_display_fields(row: TrackRowState) -> tuple[str, str, str]:
    """Return ``(title, artist, album)`` display strings for a playlist row."""
    resolved = row.resolved
    parsed = resolved.parsed
    cand = row.active_candidate
    title = (
        (cand.title if cand is not None and cand.title else "")
        or parsed.title
        or parsed.raw_line.strip()
    )
    artist = (
        (cand.artist if cand is not None and cand.artist else "")
        or parsed.artist
        or ""
    )
    album = cand.album if cand is not None and cand.album else ""
    return title, artist, album


def render_playlist_table_html(rows: Sequence[TrackRowState]) -> str:
    """Render a numbered mock-playlist HTML summary table."""
    summary = assemble_export_payload(rows)
    header_meta = f"{summary.selected_count} of {summary.total} matched"

    body_rows: list[str] = []
    for idx, row in enumerate(rows, start=1):
        title, artist, album = _row_display_fields(row)
        safe_title = html.escape(title)
        safe_artist = html.escape(artist or "—")
        safe_album = html.escape(album or "—")

        if row.resolved.spotify_url:
            safe_url = html.escape(row.resolved.spotify_url, quote=True)
            title_cell = (
                f'<a class="cs-pl-link" href="{safe_url}" target="_blank" '
                f'rel="noopener noreferrer">{safe_title}</a>'
            )
        else:
            title_cell = f'<span class="cs-pl-dim">{safe_title}</span>'

        if row.resolved.confidence == "High" and row.included:
            matched_cell = '<span class="cs-check-high">✓</span>'
        elif row.resolved.confidence == "Review":
            matched_cell = '<span class="cs-check-review">Review</span>'
        else:
            matched_cell = '<span class="cs-check-unmatched">Needs link</span>'

        body_rows.append(
            f"<tr>"
            f'<td class="cs-pl-num">{idx}</td>'
            f'<td class="cs-pl-title">{title_cell}</td>'
            f'<td class="cs-pl-artist">{safe_artist}</td>'
            f'<td class="cs-pl-album">{safe_album}</td>'
            f'<td class="cs-pl-matched">{matched_cell}</td>'
            f"</tr>"
        )

    rows_html = "".join(body_rows)
    return (
        '<div class="cs-playlist-wrap">'
        f'  <div class="cs-playlist-bar"><span>Generated Playlist</span><span>{html.escape(header_meta)}</span></div>'
        '  <table class="cs-playlist-table">'
        "    <thead><tr><th>#</th><th>Title</th><th>Artist</th><th>Album</th><th>Matched</th></tr></thead>"
        f"    <tbody>{rows_html}</tbody>"
        "  </table>"
        "</div>"
    )


def _inject_custom_css() -> None:
    """Apply centered unified playlist aesthetic and pinned footer bar."""
    st.markdown(
        f"""
        <style>
        .block-container {{
            max-width: 920px;
            padding-top: 2.1rem;
            padding-bottom: 7.5rem;
        }}
        .cs-description {{
            font-size: 1.0rem;
            line-height: 1.55;
            opacity: 0.84;
            margin-top: -0.35rem;
            margin-bottom: 1.25rem;
        }}
        .cs-header-sub {{
            font-size: 0.96rem;
            opacity: 0.72;
            margin-top: -0.55rem;
            margin-bottom: 1.1rem;
        }}

        /* Onboarding 3-step strip */
        .cs-steps {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.2rem 0 1.25rem 0;
        }}
        @media (max-width: 680px) {{
            .cs-steps {{
                grid-template-columns: 1fr;
            }}
        }}
        .cs-step-card {{
            border-radius: 0.65rem;
            padding: 0.75rem 0.9rem;
            background: rgba(128, 128, 128, 0.07);
            border: 1px solid rgba(128, 128, 128, 0.18);
            font-size: 0.86rem;
            line-height: 1.4;
        }}
        .cs-step-head {{
            display: flex;
            align-items: center;
            gap: 0.45rem;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }}
        .cs-step-num {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.3rem;
            height: 1.3rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            color: {_PRIMARY_MAGENTA};
            background: rgba(230, 25, 181, 0.14);
            border: 1px solid rgba(230, 25, 181, 0.35);
            flex-shrink: 0;
        }}
        .cs-step-num-green {{
            color: #17a34a;
            background: rgba(29, 185, 84, 0.14);
            border: 1px solid rgba(29, 185, 84, 0.38);
        }}
        .cs-step-body {{
            opacity: 0.82;
        }}

        /* Unified playlist list rows */
        .cs-row-matched {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.78rem 0.75rem;
            border-top: 1px solid rgba(128, 128, 128, 0.16);
        }}
        .cs-row-matched:hover {{
            background: rgba(128, 128, 128, 0.05);
        }}
        .cs-row-left {{
            display: flex;
            align-items: center;
            gap: 1.15rem;
            min-width: 0;
        }}
        .cs-row-num {{
            width: 1.65rem;
            text-align: right;
            font-size: 0.88rem;
            opacity: 0.52;
            font-variant-numeric: tabular-nums;
            flex-shrink: 0;
        }}
        .cs-row-meta {{
            min-width: 0;
        }}
        .cs-row-title {{
            font-weight: 650;
            font-size: 0.96rem;
            line-height: 1.3;
        }}
        .cs-row-title a {{
            color: inherit !important;
            text-decoration: none !important;
        }}
        .cs-row-title a:hover {{
            color: {_SPOTIFY_GREEN} !important;
            text-decoration: underline !important;
        }}
        .cs-row-sub {{
            font-size: 0.83rem;
            opacity: 0.66;
            margin-top: 0.1rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .cs-check-only {{
            color: {_SPOTIFY_GREEN};
            font-weight: 800;
            font-size: 1.0rem;
            flex-shrink: 0;
            padding-right: 0.35rem;
        }}

        /* Highlighted interactive rows (Unmatched / Review) */
        div[class*="st-key-cs_row_attn_"] {{
            background: rgba(217, 155, 38, 0.10);
            border-top: 1px solid rgba(217, 155, 38, 0.26);
            border-bottom: 1px solid rgba(217, 155, 38, 0.18);
            border-radius: 0.45rem;
            padding: 0.7rem 0.75rem 0.65rem 0.75rem;
            margin: 0.15rem 0;
        }}

        /* Amber "Needs link" / "Review" pill button */
        div[class*="st-key-cs_pill_"] button {{
            border-radius: 999px !important;
            border: 1px solid rgba(217, 155, 38, 0.75) !important;
            background: rgba(217, 155, 38, 0.08) !important;
            color: {_AMBER_ACCENT} !important;
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            padding: 0.2rem 0.75rem !important;
            min-height: 2rem !important;
        }}
        div[class*="st-key-cs_pill_"] button:hover {{
            background: rgba(217, 155, 38, 0.20) !important;
            border-color: {_AMBER_ACCENT} !important;
        }}

        /* Magenta text-style action buttons ("Edit tracklist", "Fix title or artist") */
        div[class*="st-key-cs_magenta_link_"] button {{
            background: transparent !important;
            border: none !important;
            color: {_PRIMARY_MAGENTA} !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            padding: 0.25rem 0.4rem !important;
            box-shadow: none !important;
        }}
        div[class*="st-key-cs_magenta_link_"] button:hover {{
            color: {_PRIMARY_MAGENTA_HOVER} !important;
            text-decoration: underline !important;
            background: rgba(230, 25, 181, 0.08) !important;
        }}

        .cs-spotify-search-btn:hover {{
            border-color: {_SPOTIFY_GREEN} !important;
            color: {_SPOTIFY_GREEN} !important;
            background: rgba(29, 185, 84, 0.10) !important;
        }}

        /* Primary magenta buttons */
        button[kind="primary"],
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {{
            background-color: {_PRIMARY_MAGENTA} !important;
            border-color: {_PRIMARY_MAGENTA} !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            border-radius: 0.55rem !important;
        }}
        button[kind="primary"]:hover:not(:disabled),
        button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover:not(:disabled) {{
            background-color: {_PRIMARY_MAGENTA_HOVER} !important;
            border-color: {_PRIMARY_MAGENTA_HOVER} !important;
        }}

        /* Pinned bottom footer bar */
        .st-key-cs_pinned_footer {{
            position: fixed;
            bottom: 0;
            left: 0;
            right: 0;
            z-index: 999;
            background: var(--secondary-background-color, #16181d);
            border-top: 1px solid rgba(128, 128, 128, 0.22);
            padding: 0.9rem 1.25rem;
            box-shadow: 0 -8px 24px rgba(0, 0, 0, 0.18);
        }}
        .st-key-cs_pinned_footer > div {{
            max-width: 920px;
            margin: 0 auto;
        }}
        .cs-footer-title {{
            font-weight: 700;
            font-size: 0.96rem;
            line-height: 1.3;
        }}
        .cs-footer-sub {{
            font-size: 0.82rem;
            opacity: 0.68;
            margin-top: 0.12rem;
        }}

        /* Spotify-green CTA inside pinned footer */
        .st-key-spotify_copy_cta button {{
            background-color: {_SPOTIFY_GREEN} !important;
            border-color: {_SPOTIFY_GREEN} !important;
            color: #0b140e !important;
            font-weight: 700 !important;
            font-size: 0.96rem !important;
            padding: 0.6rem 1.25rem !important;
            border-radius: 0.55rem !important;
        }}
        .st-key-spotify_copy_cta button:hover:not(:disabled) {{
            background-color: {_SPOTIFY_GREEN_HOVER} !important;
            border-color: {_SPOTIFY_GREEN_HOVER} !important;
            color: #ffffff !important;
        }}

        .stTextArea textarea:focus,
        .stTextInput input:focus {{
            border-color: {_PRIMARY_MAGENTA} !important;
            box-shadow: 0 0 0 1px {_PRIMARY_MAGENTA} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_onboarding_steps_html() -> str:
    return (
        '<div class="cs-steps">'
        '  <div class="cs-step-card">'
        '    <div class="cs-step-head"><span class="cs-step-num">1</span>Drop your list</div>'
        '    <div class="cs-step-body">Paste any tracklist, notes, or links below and click <strong>Generate Playlist</strong>.</div>'
        "  </div>"
        '  <div class="cs-step-card">'
        '    <div class="cs-step-head"><span class="cs-step-num">2</span>Add any missing links</div>'
        '    <div class="cs-step-body">Fix highlighted tracks right in the list — search in Spotify, paste the song link, and press Enter.</div>'
        "  </div>"
        '  <div class="cs-step-card">'
        '    <div class="cs-step-head"><span class="cs-step-num cs-step-num-green">3</span>Paste into Spotify</div>'
        '    <div class="cs-step-body">Click the green copy button, open a playlist in <strong>Spotify Desktop</strong>, and press <strong>⌘V</strong>.</div>'
        "  </div>"
        "</div>"
    )


def _effective_cache_path(use_cache: bool = True) -> Path | None:
    return default_cache_path() if use_cache else None


def _first_attention_index(rows: Sequence[TrackRowState]) -> int | None:
    for idx, row in enumerate(rows):
        if row.resolved.confidence == "Unmatched":
            return idx
    for idx, row in enumerate(rows):
        if row.resolved.confidence == "Review":
            return idx
    return None


def _init_session_state() -> None:
    st.session_state.setdefault("tracklist_input", "")
    st.session_state.setdefault("rows", [])
    st.session_state.setdefault("batch_id", 0)
    st.session_state.setdefault("ui_rev", 0)
    st.session_state.setdefault("editing_tracklist", True)
    st.session_state.setdefault("expanded_row_idx", None)
    st.session_state.setdefault("clipboard_notice", None)
    st.session_state.setdefault("manual_link_error", None)


def _paste_from_clipboard_callback() -> None:
    try:
        text = read_clipboard_text()
    except RuntimeError as exc:
        st.session_state["clipboard_notice"] = ("error", str(exc))
        return
    st.session_state["tracklist_input"] = text
    if text.strip():
        st.session_state["clipboard_notice"] = (
            "info",
            "Loaded tracklist from clipboard.",
        )
    else:
        st.session_state["clipboard_notice"] = (
            "warning",
            "Your clipboard is currently empty.",
        )


def _clear_all_callback() -> None:
    st.session_state["tracklist_input"] = ""
    st.session_state["rows"] = []
    st.session_state["batch_id"] += 1
    st.session_state["ui_rev"] += 1
    st.session_state["editing_tracklist"] = True
    st.session_state["expanded_row_idx"] = None
    st.session_state["clipboard_notice"] = None
    st.session_state["manual_link_error"] = None


def _auto_save_manual_link_callback(idx: int, input_key: str) -> None:
    raw_link = str(st.session_state.get(input_key, "")).strip()
    if not raw_link:
        return
    rows: list[TrackRowState] = st.session_state["rows"]
    if not (0 <= idx < len(rows)):
        return
    try:
        linked_row = apply_manual_spotify_url(
            rows[idx],
            raw_link,
            cache_path=_effective_cache_path(True),
        )
    except ValueError as exc:
        st.session_state["manual_link_error"] = (idx, str(exc))
        return

    rows[idx] = linked_row
    st.session_state["rows"] = rows
    st.session_state["manual_link_error"] = None
    st.session_state["expanded_row_idx"] = _first_attention_index(rows)
    st.session_state["ui_rev"] += 1


def _run_progressive_resolution(raw_text: str) -> None:
    tracks = parse_tracklist(raw_text)
    if not tracks:
        st.warning("No tracks found in the pasted text. Try one song per line.")
        return

    progress_slot = st.empty()
    preview_slot = st.empty()

    with st.spinner(f"Searching for {len(tracks)} track(s)…"):
        catalog_results = search_catalog(tracks)

    preview_slot.info(
        f"Found {len(catalog_results)} track(s) — matching Spotify links…"
    )

    progress_bar = progress_slot.progress(0.0, text="Matching Spotify links…")

    def _on_progress(done: int, total: int, item: ResolvedTrack) -> None:
        frac = min(1.0, done / max(1, total))
        label = item.parsed.title or item.parsed.raw_line.strip()
        progress_bar.progress(
            frac,
            text=f"Matching Spotify links ({done}/{total}) — {label[:44]}",
        )

    cache_path = _effective_cache_path(True)
    resolved = resolve_tracks(
        catalog_results,
        cache_path=cache_path,
        on_progress=_on_progress,
    )

    progress_slot.empty()
    preview_slot.empty()

    initial_rows = build_initial_rows(resolved)
    st.session_state["rows"] = initial_rows
    st.session_state["batch_id"] += 1
    st.session_state["ui_rev"] += 1
    st.session_state["editing_tracklist"] = False
    st.session_state["expanded_row_idx"] = _first_attention_index(initial_rows)
    st.session_state["manual_link_error"] = None
    st.rerun()


def _render_edit_form(
    idx: int,
    row: TrackRowState,
    *,
    batch_id: int,
    ui_rev: int,
    cache_path: Path | None,
) -> None:
    parsed = row.resolved.parsed
    raw_preview = parsed.raw_line.strip()
    if raw_preview:
        st.caption(f"Original line: `{raw_preview}`")
    with st.form(key=f"edit_form_{batch_id}_{idx}_{ui_rev}"):
        edited_artist = st.text_input(
            "Artist",
            value=parsed.artist,
            key=f"edit_artist_{batch_id}_{idx}_{ui_rev}",
        )
        edited_title = st.text_input(
            "Title",
            value=parsed.title,
            key=f"edit_title_{batch_id}_{idx}_{ui_rev}",
        )
        submitted = st.form_submit_button(
            "Re-match",
            type="primary",
            use_container_width=True,
        )
    if submitted:
        with st.spinner("Searching for updated track…"):
            refreshed = re_resolve_edited_row(
                row,
                edited_artist,
                edited_title,
                cache_path=cache_path,
                use_default_cache=False,
            )
        st.session_state["rows"][idx] = refreshed
        st.session_state["expanded_row_idx"] = _first_attention_index(
            st.session_state["rows"]
        )
        st.session_state["ui_rev"] += 1
        st.rerun()


def _render_candidate_swap(
    idx: int,
    row: TrackRowState,
    *,
    batch_id: int,
    ui_rev: int,
    cache_path: Path | None,
) -> None:
    option_indices = list(range(len(row.candidates)))
    chosen_idx = st.selectbox(
        "Alternate matches",
        options=option_indices,
        index=row.selected_index,
        format_func=lambda i: format_candidate_label(row.candidates[i], i),
        key=f"swap_{batch_id}_{idx}_{ui_rev}",
        label_visibility="collapsed",
    )
    if chosen_idx != row.selected_index:
        with st.spinner("Matching selected track…"):
            swapped = swap_row_candidate(
                row,
                chosen_idx,
                cache_path=cache_path,
                use_default_cache=False,
            )
        st.session_state["rows"][idx] = swapped
        st.session_state["ui_rev"] += 1
        st.rerun()


def _render_matched_row_html(idx: int, row: TrackRowState) -> str:
    title, artist, album = _row_display_fields(row)
    safe_title = html.escape(title)
    sub_parts = [p for p in (artist, album) if p]
    safe_sub = html.escape(" · ".join(sub_parts))

    if row.resolved.spotify_url:
        safe_url = html.escape(row.resolved.spotify_url, quote=True)
        title_html = (
            f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">'
            f"{safe_title}</a>"
        )
    else:
        title_html = safe_title

    return (
        '<div class="cs-row-matched">'
        '  <div class="cs-row-left">'
        f'    <div class="cs-row-num">{idx + 1}</div>'
        '    <div class="cs-row-meta">'
        f'      <div class="cs-row-title">{title_html}</div>'
        f'      <div class="cs-row-sub">{safe_sub}</div>'
        "    </div>"
        "  </div>"
        '  <div class="cs-check-only" title="Matched">✓</div>'
        "</div>"
    )


def _render_attention_row(
    idx: int,
    row: TrackRowState,
    *,
    batch_id: int,
    ui_rev: int,
    expanded: bool,
) -> None:
    """Render an inline-highlighted Unmatched or Review row inside the playlist."""
    resolved = row.resolved
    cand = row.active_candidate
    cache_path = _effective_cache_path(True)
    title, artist, album = _row_display_fields(row)
    sub_parts = [p for p in (artist, album) if p]
    safe_sub = html.escape(" · ".join(sub_parts))
    pill_label = "Needs link" if resolved.confidence == "Unmatched" else "Review"

    with st.container(key=f"cs_row_attn_{batch_id}_{idx}_{ui_rev}"):
        col_num, col_info, col_pill = st.columns([0.55, 5.25, 1.35], vertical_alignment="center")
        with col_num:
            st.markdown(
                f'<div class="cs-row-num" style="width:100%;">{idx + 1}</div>',
                unsafe_allow_html=True,
            )
        with col_info:
            st.markdown(
                f'<div class="cs-row-meta">'
                f'  <div class="cs-row-title">{html.escape(title)}</div>'
                f'  <div class="cs-row-sub">{safe_sub}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with col_pill:
            with st.container(key=f"cs_pill_{batch_id}_{idx}_{ui_rev}"):
                if st.button(
                    pill_label,
                    key=f"toggle_attn_{batch_id}_{idx}_{ui_rev}",
                    use_container_width=True,
                ):
                    st.session_state["expanded_row_idx"] = None if expanded else idx
                    st.rerun()

        if not expanded:
            return

        if resolved.confidence == "Review":
            if row.can_swap_candidates:
                _render_candidate_swap(
                    idx,
                    row,
                    batch_id=batch_id,
                    ui_rev=ui_rev,
                    cache_path=cache_path,
                )
            if cand is not None and cand.preview_url and not row.is_passthrough:
                st.audio(cand.preview_url)
            c_pad, c_fix = st.columns([4.8, 1.8])
            with c_fix:
                with st.container(key=f"cs_magenta_link_rev_{batch_id}_{idx}_{ui_rev}"):
                    with st.popover("Fix title or artist", use_container_width=True):
                        _render_edit_form(
                            idx,
                            row,
                            batch_id=batch_id,
                            ui_rev=ui_rev,
                            cache_path=cache_path,
                        )
            return

        # Unmatched inline recovery bar: Search in Spotify | auto-saving link paste | Fix title or artist
        c_pad, c_search, c_input, c_fix = st.columns(
            [0.55, 1.65, 3.55, 1.45],
            vertical_alignment="center",
        )
        with c_search:
            st.markdown(
                render_spotify_search_link_html(
                    resolved.spotify_search_uri,
                    label="Search in Spotify",
                ),
                unsafe_allow_html=True,
            )
        with c_input:
            input_key = f"manual_url_{batch_id}_{idx}_{ui_rev}"
            st.text_input(
                "Paste Spotify song link",
                key=input_key,
                placeholder="Paste Spotify song link and press Enter",
                label_visibility="collapsed",
                on_change=_auto_save_manual_link_callback,
                args=(idx, input_key),
            )
        with c_fix:
            with st.container(key=f"cs_magenta_link_fix_{batch_id}_{idx}_{ui_rev}"):
                with st.popover("Fix title or artist", use_container_width=True):
                    _render_edit_form(
                        idx,
                        row,
                        batch_id=batch_id,
                        ui_rev=ui_rev,
                        cache_path=cache_path,
                    )

        err = st.session_state.get("manual_link_error")
        if err is not None and err[0] == idx:
            st.warning(err[1])


def _render_playlist_view(rows: list[TrackRowState]) -> None:
    summary = assemble_export_payload(rows)
    matched_count = summary.selected_count
    missing_count = summary.total - matched_count

    h_left, h_right = st.columns([5.4, 1.6], vertical_alignment="center")
    with h_left:
        st.title("CrateScrub")
        if missing_count == 0:
            sub_text = f"All {summary.total} tracks matched and ready for Spotify."
        elif missing_count == 1:
            sub_text = f"{matched_count} of {summary.total} matched. Add a link for the other 1."
        else:
            sub_text = (
                f"{matched_count} of {summary.total} matched. "
                f"Add links for the other {missing_count}."
            )
        st.markdown(
            f'<div class="cs-header-sub">{html.escape(sub_text)}</div>',
            unsafe_allow_html=True,
        )
    with h_right:
        with st.container(key="cs_magenta_link_edit_tracklist"):
            if st.button("Edit tracklist", use_container_width=True):
                st.session_state["editing_tracklist"] = True
                st.rerun()

    batch_id = int(st.session_state["batch_id"])
    ui_rev = int(st.session_state["ui_rev"])
    expanded_idx = st.session_state.get("expanded_row_idx")
    if expanded_idx is not None and (
        not (0 <= expanded_idx < len(rows))
        or rows[expanded_idx].resolved.confidence == "High"
    ):
        expanded_idx = _first_attention_index(rows)
        st.session_state["expanded_row_idx"] = expanded_idx

    for idx, row in enumerate(rows):
        if row.resolved.confidence == "High":
            st.markdown(_render_matched_row_html(idx, row), unsafe_allow_html=True)
        else:
            _render_attention_row(
                idx,
                row,
                batch_id=batch_id,
                ui_rev=ui_rev,
                expanded=(expanded_idx == idx),
            )

    if summary.payload:
        st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
        with st.expander(
            f"View or copy links manually ({summary.selected_count})",
            expanded=False,
        ):
            st.code(summary.payload, language=None)

    # Pinned bottom bar with Spotify-green Copy CTA
    with st.container(key="cs_pinned_footer"):
        f_left, f_right = st.columns([4.8, 1.8], vertical_alignment="center")
        with f_left:
            if missing_count == 0:
                status_line = f"All {matched_count} tracks ready"
            elif missing_count == 1:
                status_line = "1 track will be left out"
            else:
                status_line = f"{missing_count} tracks will be left out"
            st.markdown(
                f'<div class="cs-footer-title">{html.escape(status_line)}</div>'
                f'<div class="cs-footer-sub">Then paste into a playlist in Spotify Desktop (⌘V or Ctrl+V)</div>',
                unsafe_allow_html=True,
            )
        with f_right:
            with st.container(key="spotify_copy_cta"):
                link_word = "link" if summary.selected_count == 1 else "links"
                copy_label = (
                    f"Copy {summary.selected_count} {link_word}"
                    if summary.selected_count > 0
                    else "No links yet"
                )
                if st.button(
                    copy_label,
                    type="primary",
                    disabled=summary.selected_count == 0,
                    use_container_width=True,
                ):
                    try:
                        write_clipboard_text(summary.payload)
                    except RuntimeError as exc:
                        st.error(f"Clipboard copy failed: {exc}")
                    else:
                        st.toast(
                            f"Copied {summary.selected_count} Spotify {link_word} — press ⌘V in Spotify Desktop!",
                            icon="✅",
                        )


def _render_input_view(has_existing_rows: bool) -> None:
    h_left, h_right = st.columns([5.4, 1.6], vertical_alignment="center")
    with h_left:
        st.title("CrateScrub")
    with h_right:
        if has_existing_rows:
            with st.container(key="cs_magenta_link_back_to_playlist"):
                if st.button("Back to playlist", use_container_width=True):
                    st.session_state["editing_tracklist"] = False
                    st.rerun()

    st.markdown(
        f'<p class="cs-description">{html.escape(_APP_DESCRIPTION)}</p>',
        unsafe_allow_html=True,
    )
    st.markdown(_render_onboarding_steps_html(), unsafe_allow_html=True)

    notice: tuple[str, str] | None = st.session_state.get("clipboard_notice")
    if notice is not None:
        level, msg = notice
        getattr(st, level)(msg)
        st.session_state["clipboard_notice"] = None

    st.text_area(
        "Your tracklist",
        key="tracklist_input",
        height=210,
        placeholder=_INPUT_PLACEHOLDER,
        label_visibility="collapsed",
    )

    run_clicked = st.button(
        "Generate Playlist",
        type="primary",
        use_container_width=True,
    )

    if run_clicked:
        _run_progressive_resolution(st.session_state["tracklist_input"])


def main() -> None:
    """Render the CrateScrub Streamlit application."""
    st.set_page_config(
        page_title="CrateScrub",
        page_icon="🎧",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()
    _inject_custom_css()

    rows: list[TrackRowState] = st.session_state["rows"]
    editing_tracklist = bool(st.session_state["editing_tracklist"]) or not rows

    if editing_tracklist:
        _render_input_view(has_existing_rows=bool(rows))
    else:
        _render_playlist_view(rows)


if __name__ == "__main__":
    main()
