"""Unit tests for CrateScrub Streamlit UI view-model & formatting helpers (OI-05)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cratescrub.app import (
    TrackRowState,
    apply_confidence_filter,
    apply_manual_spotify_url,
    assemble_export_payload,
    build_initial_rows,
    classify_swapped_confidence,
    format_candidate_label,
    format_duration,
    format_source_label,
    format_unmatched_reason,
    re_resolve_edited_row,
    render_badge_html,
    render_playlist_table_html,
    render_spotify_search_link_html,
    set_all_exportable,
    swap_row_candidate,
)
from cratescrub.bridge import CandidateResolution, ResolvedTrack
from cratescrub.cache import build_lookup_keys, cache_get
from cratescrub.catalog import CatalogCandidate, CatalogMatchResult, build_spotify_search_uri
from cratescrub.parser import ParsedTrack


def _make_candidate(
    *,
    artist: str = "Burial",
    title: str = "Archangel",
    source: str = "deezer",
    source_track_id: str = "101",
    score: float = 96.0,
    album: str = "Untrue",
    release_year: int | None = 2007,
    duration_seconds: int | None = 238,
    isrc: str | None = "GBCEL0700123",
    preview_url: str | None = "https://cdn.example/preview.mp3",
    penalties: tuple[str, ...] = (),
    is_artist_title_flip: bool = False,
    has_unrequested_qualifier: bool = False,
) -> CatalogCandidate:
    return CatalogCandidate(
        source=source,  # type: ignore[arg-type]
        source_track_id=source_track_id,
        source_url=f"https://example.com/{source}/{source_track_id}",
        artist=artist,
        title=title,
        album=album,
        release_year=release_year,
        duration_seconds=duration_seconds,
        isrc=isrc,
        preview_url=preview_url,
        score=score,
        artist_similarity=score,
        title_similarity=score,
        penalties=penalties,
        is_artist_title_flip=is_artist_title_flip,
        has_unrequested_qualifier=has_unrequested_qualifier,
    )


def _make_resolved(
    *,
    raw_line: str = "1. Burial - Archangel",
    artist: str = "Burial",
    title: str = "Archangel",
    confidence: str = "High",
    candidates: tuple[CatalogCandidate, ...] | None = None,
    spotify_url: str | None = "https://open.spotify.com/track/1111111111111111111111",
    resolution_source: str | None = "listenbrainz",
    notes: tuple[str, ...] = (),
) -> ResolvedTrack:
    parsed = ParsedTrack(raw_line=raw_line, artist=artist, title=title)
    cands = (
        candidates
        if candidates is not None
        else (_make_candidate(artist=artist, title=title),)
    )
    catalog_res = CatalogMatchResult(
        parsed=parsed,
        confidence=confidence,  # type: ignore[arg-type]
        candidates=cands,
        spotify_search_uri=build_spotify_search_uri(parsed),
    )
    return ResolvedTrack(
        catalog_result=catalog_res,
        confidence=confidence,  # type: ignore[arg-type]
        spotify_url=spotify_url,
        resolved_candidate=cands[0] if cands else None,
        resolution_source=resolution_source,  # type: ignore[arg-type]
        notes=notes,
    )


def test_build_initial_rows_sets_defaults_and_passthrough_flags() -> None:
    high_item = _make_resolved(
        candidates=(
            _make_candidate(source_track_id="1"),
            _make_candidate(source_track_id="2", title="Archangel (Live)", score=72.0),
        ),
        confidence="High",
    )
    review_item = _make_resolved(
        raw_line="Daft Punk - Around the World (Live)",
        artist="Daft Punk",
        title="Around the World",
        confidence="Review",
        spotify_url="https://open.spotify.com/track/2222222222222222222222",
    )
    unmatched_item = _make_resolved(
        raw_line="Unknown - Ghost Track",
        artist="Unknown",
        title="Ghost Track",
        confidence="Unmatched",
        candidates=(),
        spotify_url=None,
        resolution_source=None,
    )
    passthrough_cand = _make_candidate(
        source="spotify",
        source_track_id="4cOdK2wGLETKBW3PvgPWqT",
        preview_url=None,
        score=100.0,
    )
    passthrough_item = _make_resolved(
        raw_line="https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT",
        confidence="High",
        candidates=(passthrough_cand,),
        spotify_url="https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT",
        resolution_source="passthrough",
    )

    rows = build_initial_rows([high_item, review_item, unmatched_item, passthrough_item])

    assert [r.included for r in rows] == [True, True, False, True]
    assert rows[0].can_swap_candidates is True
    assert rows[0].cached_resolution_for(0) is not None
    assert rows[2].exportable is False
    assert rows[3].is_passthrough is True
    assert rows[3].can_swap_candidates is False


def test_apply_confidence_filter_and_set_all_exportable() -> None:
    rows = build_initial_rows(
        [
            _make_resolved(
                confidence="High",
                spotify_url="https://open.spotify.com/track/aaaaaaaaaaaaaaaaaaaaaa",
            ),
            _make_resolved(
                confidence="Review",
                spotify_url="https://open.spotify.com/track/bbbbbbbbbbbbbbbbbbbbbb",
            ),
            _make_resolved(
                confidence="Unmatched",
                candidates=(),
                spotify_url=None,
                resolution_source=None,
            ),
        ]
    )

    high_only = apply_confidence_filter(rows, high_only=True)
    assert [r.included for r in high_only] == [True, False, False]

    high_and_review = apply_confidence_filter(high_only, high_only=False)
    assert [r.included for r in high_and_review] == [True, True, False]

    cleared = set_all_exportable(high_and_review, included=False)
    assert [r.included for r in cleared] == [False, False, False]

    reselected = set_all_exportable(cleared, included=True)
    assert [r.included for r in reselected] == [True, True, False]


def test_swap_row_candidate_resolves_on_demand_and_caches_per_index() -> None:
    c0 = _make_candidate(source_track_id="1", title="Archangel", score=97.0)
    c1 = _make_candidate(
        source_track_id="2",
        title="Archangel (Live)",
        score=76.0,
        penalties=("unrequested:live",),
        has_unrequested_qualifier=True,
    )
    c2 = _make_candidate(source_track_id="3", title="Archangel (Dub)", score=65.0)

    row = build_initial_rows(
        [
            _make_resolved(
                candidates=(c0, c1, c2),
                spotify_url="https://open.spotify.com/track/0000000000000000000000",
                resolution_source="cache",
            )
        ]
    )[0]

    calls: list[str] = []

    def fake_resolver(cand: CatalogCandidate, *, cache_path: Path | None = None) -> CandidateResolution:
        calls.append(cand.source_track_id)
        if cand.source_track_id == "2":
            return CandidateResolution(
                spotify_url="https://open.spotify.com/track/2222222222222222222222",
                source="musicbrainz",
            )
        return CandidateResolution(spotify_url=None, source=None, notes=("not found",))

    # Same index is a no-op
    assert swap_row_candidate(row, 0, resolver_fn=fake_resolver, use_default_cache=False) is row
    assert calls == []

    # Swap to index 1 -> resolves via fake_resolver and becomes Review (unrequested penalty)
    swapped_1 = swap_row_candidate(
        row,
        1,
        cache_path=None,
        use_default_cache=False,
        resolver_fn=fake_resolver,
    )
    assert calls == ["2"]
    assert swapped_1.selected_index == 1
    assert swapped_1.active_candidate == c1
    assert swapped_1.resolved.spotify_url == "https://open.spotify.com/track/2222222222222222222222"
    assert swapped_1.resolved.confidence == "Review"
    assert swapped_1.resolved.resolution_source == "musicbrainz"
    assert swapped_1.included is True

    # Swap back to index 0 -> uses cached initial resolution without calling resolver
    back_to_0 = swap_row_candidate(
        swapped_1,
        0,
        cache_path=None,
        use_default_cache=False,
        resolver_fn=fake_resolver,
    )
    assert calls == ["2"]
    assert back_to_0.selected_index == 0
    assert back_to_0.resolved.spotify_url == "https://open.spotify.com/track/0000000000000000000000"
    assert back_to_0.resolved.confidence == "High"

    # Swap to index 2 -> unresolved candidate becomes Unmatched and unchecked
    swapped_2 = swap_row_candidate(
        back_to_0,
        2,
        cache_path=None,
        use_default_cache=False,
        resolver_fn=fake_resolver,
    )
    assert calls == ["2", "3"]
    assert swapped_2.resolved.spotify_url is None
    assert swapped_2.resolved.confidence == "Unmatched"
    assert swapped_2.included is False

    with pytest.raises(IndexError):
        swap_row_candidate(row, 5, resolver_fn=fake_resolver, use_default_cache=False)


def test_classify_swapped_confidence_rules() -> None:
    strong = _make_candidate(score=92.0)
    flipped = _make_candidate(score=92.0, is_artist_title_flip=True)
    low_score = _make_candidate(score=75.0)

    assert classify_swapped_confidence(strong, "https://open.spotify.com/track/1") == "High"
    assert classify_swapped_confidence(flipped, "https://open.spotify.com/track/1") == "Review"
    assert classify_swapped_confidence(low_score, "https://open.spotify.com/track/1") == "Review"
    assert classify_swapped_confidence(strong, None) == "Unmatched"


def test_re_resolve_edited_row_preserves_raw_line_and_extracts_qualifiers() -> None:
    original = build_initial_rows(
        [
            _make_resolved(
                raw_line="4. noisy line -- maybe radiohead idioteque??",
                artist="noisy line",
                title="maybe radiohead",
                confidence="Unmatched",
                candidates=(),
                spotify_url=None,
                resolution_source=None,
            )
        ]
    )[0]

    seen_parsed: list[ParsedTrack] = []
    seen_cache_paths: list[Path | None] = []

    def fake_search(tracks):
        seen_parsed.extend(tracks)
        t = tracks[0]
        cand = _make_candidate(artist=t.artist, title=t.title, score=98.0)
        return [
            CatalogMatchResult(
                parsed=t,
                confidence="High",
                candidates=(cand,),
                spotify_search_uri=build_spotify_search_uri(t),
            )
        ]

    def fake_resolve(results, *, cache_path=None):
        seen_cache_paths.append(cache_path)
        res = results[0]
        return [
            ResolvedTrack(
                catalog_result=res,
                confidence="High",
                spotify_url="https://open.spotify.com/track/7777777777777777777777",
                resolved_candidate=res.best,
                resolution_source="listenbrainz",
            )
        ]

    custom_cache = Path("/tmp/test-cratescrub-cache.db")
    refreshed = re_resolve_edited_row(
        original,
        "  Radiohead ",
        " Idioteque (Live)  ",
        cache_path=custom_cache,
        use_default_cache=False,
        search_fn=fake_search,
        resolve_fn=fake_resolve,
    )

    assert len(seen_parsed) == 1
    assert seen_parsed[0].raw_line == "4. noisy line -- maybe radiohead idioteque??"
    assert seen_parsed[0].artist == "Radiohead"
    assert seen_parsed[0].title == "Idioteque (Live)"
    assert "live" in seen_parsed[0].requested_qualifiers
    assert seen_cache_paths == [custom_cache]
    assert refreshed.resolved.confidence == "High"
    assert refreshed.resolved.spotify_url == "https://open.spotify.com/track/7777777777777777777777"
    assert refreshed.included is True


def test_assemble_export_payload_order_and_counts() -> None:
    r1 = _make_resolved(
        confidence="High",
        spotify_url="https://open.spotify.com/track/1111111111111111111111",
    )
    r2 = _make_resolved(
        confidence="Review",
        spotify_url="https://open.spotify.com/track/2222222222222222222222",
    )
    r3 = _make_resolved(
        confidence="Unmatched",
        candidates=(),
        spotify_url=None,
        resolution_source=None,
    )
    rows = build_initial_rows([r1, r2, r3])
    # Manually exclude r2
    rows[1] = TrackRowState(
        resolved=rows[1].resolved,
        selected_index=0,
        included=False,
        candidate_resolutions=rows[1].candidate_resolutions,
    )

    summary = assemble_export_payload(rows)
    assert summary.total == 3
    assert summary.high_count == 1
    assert summary.review_count == 1
    assert summary.unmatched_count == 1
    assert summary.selected_count == 1
    assert summary.urls == ("https://open.spotify.com/track/1111111111111111111111",)
    assert summary.payload == "https://open.spotify.com/track/1111111111111111111111"


def test_formatters_and_html_escaping() -> None:
    assert format_duration(238) == "3:58"
    assert format_duration(0) == "0:00"
    assert format_duration(None) == ""
    assert format_duration(-1) == ""

    assert format_source_label("cache") == "Saved match"
    assert format_source_label("passthrough") == "Direct Spotify link"
    assert format_source_label(None) == "Unresolved"

    cand = _make_candidate(penalties=("unrequested:live",))
    label = format_candidate_label(cand, 0)
    assert label.startswith("#1 · Burial — Archangel")
    assert "Untrue (2007)" in label
    assert "3:58" in label
    assert "live version" in label
    assert "[deezer]" not in label

    badge_html = render_badge_html("Review")
    assert "Review" in badge_html
    assert "<span " in badge_html

    link_html = render_spotify_search_link_html(
        'spotify:search:A&B "Test" <script>',
        label="Open <Spotify>",
    )
    assert 'href="spotify:search:A&amp;B &quot;Test&quot; &lt;script&gt;"' in link_html
    assert "Open &lt;Spotify&gt;" in link_html
    assert "<script>" not in link_html

    playlist_rows = build_initial_rows(
        [
            _make_resolved(confidence="High", artist="Burial", title="Archangel"),
            _make_resolved(
                confidence="Review",
                artist="Daft Punk",
                title="Around the World",
                spotify_url="https://open.spotify.com/track/2222222222222222222222",
            ),
            _make_resolved(
                confidence="Unmatched",
                artist="Unknown <Band>",
                title="Ghost Track",
                candidates=(),
                spotify_url=None,
                resolution_source=None,
            ),
        ]
    )
    table_html = render_playlist_table_html(playlist_rows)
    assert "<th>Title</th>" in table_html
    assert "<th>Artist</th>" in table_html
    assert "<th>Album</th>" in table_html
    assert "Matched</th>" in table_html
    assert "cs-check-high" in table_html
    assert "✓" in table_html
    assert "cs-check-review" in table_html
    assert "Unknown &lt;Band&gt;" in table_html
    assert "2 of 3 matched" in table_html


def test_format_unmatched_reason_distinguishes_bridge_gap_from_catalog_miss() -> None:
    # Stage 1 matched (High, 100.0) but Stage 2 found no Spotify URL
    parsed = ParsedTrack(
        raw_line="guccihighwaters - highschool (feat. convolk) (remix)",
        artist="guccihighwaters",
        title="highschool (feat. convolk) (remix)",
        requested_qualifiers=frozenset({"remix"}),
    )
    cand = _make_candidate(
        artist="guccihighwaters",
        title="highschool (feat. convolk) (remix)",
        score=100.0,
    )
    stage1_hit = CatalogMatchResult(
        parsed=parsed,
        confidence="High",
        candidates=(cand,),
        spotify_search_uri=build_spotify_search_uri(parsed),
    )
    bridge_gap_row = build_initial_rows(
        [
            ResolvedTrack(
                catalog_result=stage1_hit,
                confidence="Unmatched",
                spotify_url=None,
                resolved_candidate=cand,
                resolution_source=None,
                notes=("Odesli disabled after HTTP 401",),
            )
        ]
    )[0]
    reason = format_unmatched_reason(bridge_gap_row)
    assert "Found the song" in reason
    assert "Spotify link" in reason

    # Stage 1 itself had no match
    catalog_miss_row = build_initial_rows(
        [
            _make_resolved(
                confidence="Unmatched",
                candidates=(),
                spotify_url=None,
                resolution_source=None,
            )
        ]
    )[0]
    assert "Couldn't find a confident match" in format_unmatched_reason(catalog_miss_row)

    # Resolved row returns empty string
    matched_row = build_initial_rows([_make_resolved(confidence="High")])[0]
    assert format_unmatched_reason(matched_row) == ""


def test_apply_manual_spotify_url_promotes_row_and_writes_sqlite_cache(tmp_path: Path) -> None:
    parsed = ParsedTrack(
        raw_line="guccihighwaters — highschool (feat. convolk) (remix)",
        artist="guccihighwaters",
        title="highschool (feat. convolk) (remix)",
        requested_qualifiers=frozenset({"remix"}),
    )
    cand = _make_candidate(
        artist="guccihighwaters",
        title="highschool (feat. convolk) (remix)",
        isrc="USEP42008013",
        score=100.0,
    )
    stage1_hit = CatalogMatchResult(
        parsed=parsed,
        confidence="High",
        candidates=(cand,),
        spotify_search_uri=build_spotify_search_uri(parsed),
    )
    row = build_initial_rows(
        [
            ResolvedTrack(
                catalog_result=stage1_hit,
                confidence="Unmatched",
                spotify_url=None,
                resolved_candidate=cand,
                resolution_source=None,
            )
        ]
    )[0]

    cache_db = tmp_path / "cache.db"
    linked = apply_manual_spotify_url(
        row,
        "https://open.spotify.com/track/5nNmj1cLH3r4aA4XDJ2bgY?si=abc123",
        cache_path=cache_db,
    )

    assert linked.resolved.spotify_url == "https://open.spotify.com/track/5nNmj1cLH3r4aA4XDJ2bgY"
    assert linked.resolved.confidence == "High"
    assert linked.resolved.resolution_source == "passthrough"
    assert linked.included is True

    # Verify SQLite write-through persists for both ISRC and normalized artist|title
    keys = build_lookup_keys(
        isrc="USEP42008013",
        artist="guccihighwaters",
        title="highschool (feat. convolk) (remix)",
    )
    assert cache_get(cache_db, keys) == "https://open.spotify.com/track/5nNmj1cLH3r4aA4XDJ2bgY"

    # Rejects non-Spotify URLs and non-track Spotify links with helpful messages
    with pytest.raises(ValueError, match="valid Spotify track URL"):
        apply_manual_spotify_url(row, "https://example.com/not-spotify", cache_path=cache_db)
    with pytest.raises(ValueError, match="album link"):
        apply_manual_spotify_url(
            row,
            "https://open.spotify.com/album/0qHijxp6yiHppqTGBJ5hTC?si=abc",
            cache_path=cache_db,
        )


def test_streamlit_app_renders_rows_and_filters_without_network() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "src" / "cratescrub" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run()
    assert not at.exception
    assert [t.value for t in at.title] == ["CrateScrub"]
    assert len(at.sidebar) == 0
    assert any(b.label == "Generate Playlist" for b in at.button)

    # Seed pre-resolved rows (High with swap candidates, Review, Unmatched, Passthrough)
    seeded = build_initial_rows(
        [
            _make_resolved(
                confidence="High",
                candidates=(
                    _make_candidate(source_track_id="1", title="Archangel"),
                    _make_candidate(source_track_id="2", title="Archangel (Live)", score=74.0),
                ),
                spotify_url="https://open.spotify.com/track/1111111111111111111111",
            ),
            _make_resolved(
                raw_line="Daft Punk - Around the World",
                artist="Daft Punk",
                title="Around the World",
                confidence="Review",
                candidates=(
                    _make_candidate(
                        artist="Daft Punk",
                        title="Around the World",
                        source_track_id="10",
                        score=79.0,
                    ),
                    _make_candidate(
                        artist="Daft Punk",
                        title="Around the World (Live)",
                        source_track_id="11",
                        score=72.0,
                    ),
                ),
                spotify_url="https://open.spotify.com/track/2222222222222222222222",
            ),
            _make_resolved(
                raw_line="Unknown - Ghost Track",
                artist="Unknown",
                title="Ghost Track",
                confidence="Unmatched",
                candidates=(),
                spotify_url=None,
                resolution_source=None,
            ),
        ]
    )
    at.session_state["rows"] = seeded
    at.session_state["editing_tracklist"] = False
    at.session_state["expanded_row_idx"] = 2
    at.run()
    assert not at.exception

    # Unified playlist view: no metric cards, Copy CTA in footer, Edit tracklist & Needs link controls
    assert len(at.metric) == 0
    button_labels = [b.label for b in at.button]
    assert "Copy 2 links" in button_labels
    assert "Edit tracklist" in button_labels
    assert "Needs link" in button_labels
    assert "Review" in button_labels

    # Clicking "Review" expands the Review row in-place, revealing candidate swap selectbox
    review_btn = next(b for b in at.button if b.label == "Review")
    review_btn.click().run()
    assert not at.exception
    assert len(at.selectbox) == 1

    # Clicking "Edit tracklist" returns to input view with pinned Generate Playlist button
    edit_btn = next(b for b in at.button if b.label == "Edit tracklist")
    edit_btn.click().run()
    assert not at.exception
    assert any(b.label == "Generate Playlist" for b in at.button)

