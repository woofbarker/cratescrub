"""Stateless-backed Streamlit local Web UI for CrateScrub (OI-05).

Provides a thin, disposable interactive view shell over the shared stateless core
(``parser``, ``catalog``, ``bridge``, ``cache``, ``cli``):

- Messy tracklist paste input (+ macOS clipboard ``pbpaste`` convenience button).
- Progressive two-stage resolution: fast Stage 1 catalog preview followed by
  Stage 2 Spotify track-link resolution with a live progress bar (DS-02).
- ``High`` / ``Review`` / ``Unmatched`` confidence badges (DS-04), top-3 candidate
  swap dropdown with on-demand SQLite/bridge resolution, 30-second audio preview
  player, inline ``(artist, title)`` row editing & single-row re-resolution
  (DS-03), and ``spotify:search:...`` deep-link buttons for unmatched rows.
- One-click clipboard export (``pbcopy``) of newline-separated
  ``https://open.spotify.com/track/<id>`` URLs ready for ``⌘V`` into Spotify
  Desktop (DS-01).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import html
from pathlib import Path
from typing import Any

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

_BADGE_STYLES: dict[ConfidenceTier, tuple[str, str, str]] = {
    "High": ("#0f5132", "#d1e7dd", "#a3cfbb"),
    "Review": ("#664d03", "#fff3cd", "#ffe69c"),
    "Unmatched": ("#842029", "#f8d7da", "#f1aeb5"),
}

_SOURCE_LABELS: dict[ResolutionSource, str] = {
    "passthrough": "Direct Spotify URL",
    "cache": "SQLite cache",
    "listenbrainz": "ListenBrainz",
    "musicbrainz": "MusicBrainz",
    "odesli": "Odesli",
    "spotify_api": "Spotify API",
}

_PLACEHOLDER_TRACKLIST = """1. Burial - Archangel (2007) [3:58] — nocturnal 2-step classic
2. **Daft Punk** - Around the World [7:09]
3. "Idioteque" by Radiohead
4. Four Tet - Two Thousand and Seventeen (Live)
https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT"""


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
    """Attach a user-pasted Spotify track URL to a row and persist it to SQLite."""
    canonical = extract_spotify_track_url(raw_url)
    if canonical is None:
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


def format_unmatched_reason(row: TrackRowState) -> str:
    """Explain clearly why an unmatched row has no Spotify URL."""
    resolved = row.resolved
    if resolved.spotify_url:
        return ""

    cand = row.active_candidate
    if cand is not None and resolved.catalog_result.confidence != "Unmatched":
        return (
            f"Catalog matched ({cand.score:.0f}/100), but no Spotify link is indexed "
            "in open-data bridges (ListenBrainz / MusicBrainz) yet."
        )

    useful_notes = [
        note
        for note in resolved.notes
        if not note.startswith("Odesli disabled")
        and not note.startswith("No Spotify track link found")
    ]
    if useful_notes:
        return "; ".join(useful_notes)

    return (
        "No confident catalog match found — use Edit to adjust artist/title "
        "or search directly in Spotify Desktop."
    )


def format_candidate_label(candidate: CatalogCandidate, index: int) -> str:
    """Format a concise top-3 dropdown option for a ``CatalogCandidate``."""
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

    score_meta = f"{candidate.score:.0f} [{candidate.source}]"
    if candidate.penalties:
        score_meta = f"{score_meta} ⚠ {', '.join(candidate.penalties)}"
    parts.append(score_meta)
    return " · ".join(parts)


def render_badge_html(confidence: ConfidenceTier) -> str:
    """Render an HTML pill badge for ``High`` / ``Review`` / ``Unmatched``."""
    fg, bg, border = _BADGE_STYLES[confidence]
    safe_label = html.escape(confidence)
    return (
        f'<span style="display:inline-block;padding:0.15rem 0.55rem;'
        f"border-radius:999px;font-size:0.78rem;font-weight:600;"
        f'color:{fg};background:{bg};border:1px solid {border};">'
        f"{safe_label}</span>"
    )


def render_spotify_search_link_html(
    uri: str,
    label: str = "Open in Spotify Desktop Search",
) -> str:
    """Render an HTML-escaped ``spotify:search:...`` deep-link launcher button."""
    safe_uri = html.escape(uri, quote=True)
    safe_label = html.escape(label)
    return (
        f'<a href="{safe_uri}" style="display:inline-block;padding:0.35rem 0.75rem;'
        f"border-radius:0.45rem;font-size:0.84rem;font-weight:600;"
        f"text-decoration:none;color:#ffffff;background:#1DB954;"
        f'border:1px solid #169c46;">{safe_label}</a>'
    )


def _effective_cache_path(use_cache: bool) -> Path | None:
    return default_cache_path() if use_cache else None


def _init_session_state() -> None:
    st.session_state.setdefault("tracklist_input", "")
    st.session_state.setdefault("rows", [])
    st.session_state.setdefault("batch_id", 0)
    st.session_state.setdefault("ui_rev", 0)
    st.session_state.setdefault("tier_filter", "All")
    st.session_state.setdefault("use_cache", True)
    st.session_state.setdefault("clipboard_notice", None)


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
            "Loaded tracklist from macOS clipboard.",
        )
    else:
        st.session_state["clipboard_notice"] = (
            "warning",
            "Clipboard is currently empty.",
        )


def _clear_all_callback() -> None:
    st.session_state["tracklist_input"] = ""
    st.session_state["rows"] = []
    st.session_state["batch_id"] += 1
    st.session_state["ui_rev"] += 1
    st.session_state["clipboard_notice"] = None


def _run_progressive_resolution(raw_text: str, *, use_cache: bool) -> None:
    tracks = parse_tracklist(raw_text)
    if not tracks:
        st.warning("No tracks could be parsed from the pasted text.")
        return

    status_slot = st.empty()
    progress_slot = st.empty()
    preview_slot = st.empty()

    with st.spinner(
        f"Stage 1: Searching public catalogs for {len(tracks)} track(s)..."
    ):
        catalog_results = search_catalog(tracks)

    s1_counts = {"High": 0, "Review": 0, "Unmatched": 0}
    for res in catalog_results:
        s1_counts[res.confidence] += 1

    preview_slot.info(
        f"Stage 1 complete ({len(catalog_results)} track(s)): "
        f"{s1_counts['High']} High · {s1_counts['Review']} Review · "
        f"{s1_counts['Unmatched']} Unmatched. Resolving Spotify links..."
    )

    progress_bar = progress_slot.progress(0.0, text="Stage 2: Resolving Spotify links...")

    def _on_progress(done: int, total: int, item: ResolvedTrack) -> None:
        frac = min(1.0, done / max(1, total))
        label = item.parsed.title or item.parsed.raw_line.strip()
        progress_bar.progress(
            frac,
            text=f"Stage 2: Resolved {done}/{total} — {label[:48]}",
        )

    cache_path = _effective_cache_path(use_cache)
    resolved = resolve_tracks(
        catalog_results,
        cache_path=cache_path,
        on_progress=_on_progress,
    )

    progress_slot.empty()
    preview_slot.empty()
    status_slot.empty()

    st.session_state["rows"] = build_initial_rows(resolved)
    st.session_state["batch_id"] += 1
    st.session_state["ui_rev"] += 1


def _render_sidebar() -> bool:
    with st.sidebar:
        st.header("Settings")
        use_cache = st.checkbox(
            "Use local SQLite cache",
            key="use_cache",
            help="Reads/writes resolved Spotify links in ~/.cache/cratescrub/cache.db for 0ms repeat lookups.",
        )
        st.caption(f"Cache path: `{default_cache_path()}`")
        st.divider()
        st.subheader("Spotify Desktop Paste")
        st.markdown(
            "1. Paste any messy tracklist and click **Scrub & Resolve**.\n"
            "2. Check `Review` / `Unmatched` rows, swap candidates, or edit noisy parses inline.\n"
            "3. Click **Copy Spotify Links for ⌘V**, open any playlist in **Spotify Desktop**, "
            "and press **`⌘V`** (`Ctrl+V`)."
        )
    return bool(use_cache)


def _render_export_panel(rows: list[TrackRowState]) -> None:
    summary = assemble_export_payload(rows)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total", summary.total)
    m2.metric("High", summary.high_count)
    m3.metric("Review", summary.review_count)
    m4.metric("Unmatched", summary.unmatched_count)
    m5.metric("Selected for ⌘V", summary.selected_count)

    c_copy, c_hi_rev, c_hi, c_none = st.columns([2.2, 1.3, 1.0, 1.0])
    with c_copy:
        if st.button(
            f"Copy {summary.selected_count} Spotify Link(s) for ⌘V",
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
                    f"Copied {summary.selected_count} Spotify link(s) — press ⌘V in Spotify Desktop!",
                    icon="✅",
                )
                st.success(
                    f"Copied {summary.selected_count} Spotify track link(s) to clipboard. "
                    "Focus a playlist in Spotify Desktop and press **⌘V**."
                )

    with c_hi_rev:
        if st.button("High + Review", use_container_width=True):
            st.session_state["rows"] = apply_confidence_filter(rows, high_only=False)
            st.session_state["ui_rev"] += 1
            st.rerun()

    with c_hi:
        if st.button("High Only", use_container_width=True):
            st.session_state["rows"] = apply_confidence_filter(rows, high_only=True)
            st.session_state["ui_rev"] += 1
            st.rerun()

    with c_none:
        if st.button("Clear Picks", use_container_width=True):
            st.session_state["rows"] = set_all_exportable(rows, included=False)
            st.session_state["ui_rev"] += 1
            st.rerun()

    if summary.payload:
        with st.expander(
            f"Preview / manual copy ({summary.selected_count} URL(s))",
            expanded=False,
        ):
            st.code(summary.payload, language=None)


def _render_track_row(
    idx: int,
    row: TrackRowState,
    *,
    batch_id: int,
    ui_rev: int,
    use_cache: bool,
) -> None:
    resolved = row.resolved
    parsed = resolved.parsed
    cand = row.active_candidate
    cache_path = _effective_cache_path(use_cache)

    with st.container(border=True):
        col_pick, col_main, col_actions = st.columns([0.9, 5.2, 1.3])

        with col_pick:
            checked = st.checkbox(
                f"#{idx + 1}",
                value=row.included,
                disabled=not row.exportable,
                key=f"inc_{batch_id}_{idx}_{ui_rev}",
            )
            if checked != row.included:
                st.session_state["rows"][idx] = replace(row, included=checked)
                st.rerun()
            st.markdown(
                render_badge_html(resolved.confidence),
                unsafe_allow_html=True,
            )

        with col_main:
            if cand is not None:
                st.markdown(f"**{cand.artist} — {cand.title}**")
                meta_bits: list[str] = []
                if cand.album:
                    album_str = (
                        f"{cand.album} ({cand.release_year})"
                        if cand.release_year
                        else cand.album
                    )
                    meta_bits.append(album_str)
                elif cand.release_year:
                    meta_bits.append(str(cand.release_year))

                dur = format_duration(cand.duration_seconds)
                if dur:
                    meta_bits.append(dur)

                if not row.is_passthrough:
                    meta_bits.append(f"Score {cand.score:.1f}")
                meta_bits.append(format_source_label(resolved.resolution_source))
                if cand.isrc:
                    meta_bits.append(f"ISRC {cand.isrc}")
                if cand.penalties:
                    meta_bits.append(f"Flags: {', '.join(cand.penalties)}")
                st.caption(" · ".join(meta_bits))
            else:
                fallback_title = (
                    f"{parsed.artist} — {parsed.title}"
                    if parsed.artist
                    else (parsed.title or parsed.raw_line.strip())
                )
                st.markdown(f"**{fallback_title}**")
                st.caption("No catalog match found.")

            raw_preview = parsed.raw_line.strip()
            if raw_preview:
                st.caption(f"Input: `{raw_preview}`")

            if row.can_swap_candidates:
                option_indices = list(range(len(row.candidates)))
                chosen_idx = st.selectbox(
                    "Candidate",
                    options=option_indices,
                    index=row.selected_index,
                    format_func=lambda i: format_candidate_label(row.candidates[i], i),
                    key=f"swap_{batch_id}_{idx}_{ui_rev}",
                    label_visibility="collapsed",
                )
                if chosen_idx != row.selected_index:
                    with st.spinner("Resolving selected candidate..."):
                        swapped = swap_row_candidate(
                            row,
                            chosen_idx,
                            cache_path=cache_path,
                            use_default_cache=False,
                        )
                    st.session_state["rows"][idx] = swapped
                    st.session_state["ui_rev"] += 1
                    st.rerun()

            if cand is not None and cand.preview_url and not row.is_passthrough:
                st.audio(cand.preview_url)

            if resolved.spotify_url:
                st.caption(f"Spotify: [{resolved.spotify_url}]({resolved.spotify_url})")
            else:
                reason = format_unmatched_reason(row)
                if reason:
                    st.caption(f"Why unmatched: {reason}")
                st.markdown(
                    render_spotify_search_link_html(resolved.spotify_search_uri),
                    unsafe_allow_html=True,
                )
                st.caption(f"Search URI: `{resolved.spotify_search_uri}`")

                m_url_col, m_apply_col, m_clip_col = st.columns([3.4, 0.9, 1.3])
                with m_url_col:
                    manual_input = st.text_input(
                        "Paste Spotify track link",
                        key=f"manual_url_{batch_id}_{idx}_{ui_rev}",
                        placeholder="Paste Spotify track link (auto-caches for future runs)",
                        label_visibility="collapsed",
                    )
                with m_apply_col:
                    apply_manual = st.button(
                        "Link",
                        key=f"manual_apply_{batch_id}_{idx}_{ui_rev}",
                        use_container_width=True,
                    )
                with m_clip_col:
                    paste_manual = st.button(
                        "Paste Link",
                        key=f"manual_paste_{batch_id}_{idx}_{ui_rev}",
                        help="Read a copied Spotify track link from your macOS clipboard and attach it to this row.",
                        use_container_width=True,
                    )

                if apply_manual or paste_manual:
                    raw_link = manual_input
                    if paste_manual:
                        try:
                            raw_link = read_clipboard_text()
                        except RuntimeError as exc:
                            st.error(f"Clipboard read failed: {exc}")
                            raw_link = ""
                    if raw_link.strip():
                        try:
                            linked_row = apply_manual_spotify_url(
                                row,
                                raw_link,
                                cache_path=cache_path,
                            )
                        except ValueError as exc:
                            st.warning(str(exc))
                        else:
                            st.session_state["rows"][idx] = linked_row
                            st.session_state["ui_rev"] += 1
                            st.rerun()
                    elif apply_manual:
                        st.warning("Paste a Spotify track URL or URI first.")

        with col_actions:
            with st.popover("Edit", use_container_width=True):
                st.caption("Fix noisy parse & re-resolve")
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
                        "Re-resolve",
                        type="primary",
                        use_container_width=True,
                    )
                if submitted:
                    with st.spinner("Re-resolving track..."):
                        refreshed = re_resolve_edited_row(
                            row,
                            edited_artist,
                            edited_title,
                            cache_path=cache_path,
                            use_default_cache=False,
                        )
                    st.session_state["rows"][idx] = refreshed
                    st.session_state["ui_rev"] += 1
                    st.rerun()


def main() -> None:
    """Render the CrateScrub Streamlit application."""
    st.set_page_config(
        page_title="CrateScrub",
        page_icon="🎧",
        layout="wide",
    )
    _init_session_state()

    use_cache = _render_sidebar()

    st.title("CrateScrub")
    st.caption(
        "Zero-dev-account paste-to-playlist Spotify track link resolver — "
        "scrub messy tracklists and paste (⌘V) straight into Spotify Desktop."
    )

    notice: tuple[str, str] | None = st.session_state.get("clipboard_notice")
    if notice is not None:
        level, msg = notice
        getattr(st, level)(msg)
        st.session_state["clipboard_notice"] = None

    st.text_area(
        "Paste tracklist (numbered lists, markdown, tables, Reddit/LLM blurbs, or Spotify URLs)",
        key="tracklist_input",
        height=180,
        placeholder=_PLACEHOLDER_TRACKLIST,
    )

    btn_run, btn_paste, btn_clear, _ = st.columns([1.8, 1.6, 1.0, 3.6])
    with btn_run:
        run_clicked = st.button(
            "Scrub & Resolve",
            type="primary",
            use_container_width=True,
        )
    with btn_paste:
        st.button(
            "Paste from Clipboard",
            on_click=_paste_from_clipboard_callback,
            use_container_width=True,
        )
    with btn_clear:
        st.button(
            "Clear",
            on_click=_clear_all_callback,
            use_container_width=True,
        )

    if run_clicked:
        _run_progressive_resolution(
            st.session_state["tracklist_input"],
            use_cache=use_cache,
        )

    rows: list[TrackRowState] = st.session_state["rows"]
    if not rows:
        return

    st.divider()
    _render_export_panel(rows)

    st.divider()
    tier_filter = st.radio(
        "Filter rows",
        options=["All", "High", "Review", "Unmatched"],
        horizontal=True,
        key="tier_filter",
        label_visibility="collapsed",
    )

    batch_id = int(st.session_state["batch_id"])
    ui_rev = int(st.session_state["ui_rev"])
    shown = 0
    for idx, row in enumerate(rows):
        if tier_filter != "All" and row.resolved.confidence != tier_filter:
            continue
        shown += 1
        _render_track_row(
            idx,
            row,
            batch_id=batch_id,
            ui_rev=ui_rev,
            use_cache=use_cache,
        )

    if shown == 0:
        st.info(f"No rows match the `{tier_filter}` filter.")


if __name__ == "__main__":
    main()
