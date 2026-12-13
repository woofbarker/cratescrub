"""Unit tests for stateless public-catalog search & studio-original ranker (OI-02 / DS-04)."""

from __future__ import annotations

import asyncio
import json

import httpx

from cratescrub.catalog import (
    RawCatalogTrack,
    build_spotify_search_uri,
    rank_candidates,
    search_catalog_async,
)
from cratescrub.parser import parse_track_line


def _raw(
    *,
    artist: str = "Burial",
    title: str = "Archangel",
    album: str = "Untrue",
    source: str = "deezer",
    track_id: str = "1",
    isrc: str | None = "GBCFB0700142",
    preview_url: str | None = "https://cdn.example/preview.mp3",
    release_year: int | None = 2007,
) -> RawCatalogTrack:
    return RawCatalogTrack(
        source=source,  # type: ignore[arg-type]
        source_track_id=track_id,
        source_url=f"https://www.deezer.com/track/{track_id}",
        artist=artist,
        title=title,
        album=album,
        release_year=release_year,
        duration_seconds=238,
        isrc=isrc,
        preview_url=preview_url,
        artwork_url="https://cdn.example/cover.jpg",
    )


def test_studio_original_beats_karaoke_tribute_live_remix_and_sped_up() -> None:
    parsed = parse_track_line("1. **Burial - Archangel** (2007) — Defining UK garage classic.")
    assert parsed is not None

    candidates = [
        _raw(artist="Piano Tribute Players", title="Archangel", album="Tribute to Burial", track_id="10", isrc=None),
        _raw(artist="Burial", title="Archangel", album="2000s Karaoke Hits", track_id="11", isrc=None),
        _raw(artist="Burial", title="Archangel (Sped Up)", track_id="12", isrc=None),
        _raw(artist="Burial", title="Archangel (Live)", track_id="13", isrc=None),
        _raw(artist="Burial", title="Archangel (Four Tet Remix)", track_id="14", isrc=None),
        _raw(artist="Burial", title="Archangel", album="Untrue", track_id="99", isrc="GBCFB0700142"),
    ]

    result = rank_candidates(parsed, candidates)
    assert result.confidence == "High"
    assert result.best is not None
    assert result.best.source_track_id == "99"
    assert result.best.score == 100.0
    assert result.best.penalties == ()
    assert len(result.candidates) == 3


def test_explicit_remix_and_live_requests_promote_matching_version() -> None:
    parsed_remix = parse_track_line("Burial - Archangel (Four Tet Remix)")
    assert parsed_remix is not None

    pool = [
        _raw(artist="Burial", title="Archangel", track_id="1"),
        _raw(artist="Burial", title="Archangel (Boy 8-Bit's Simple Mix)", track_id="2"),
        _raw(artist="Burial", title="Archangel (Four Tet Remix)", track_id="3"),
    ]
    res_remix = rank_candidates(parsed_remix, pool)
    assert res_remix.confidence == "High"
    assert res_remix.best is not None
    assert res_remix.best.source_track_id == "3"
    assert res_remix.best.penalties == ()

    # If the requested remix is absent and only the plain studio cut exists, flag Review.
    res_missing = rank_candidates(parsed_remix, [pool[0]])
    assert res_missing.confidence == "Review"
    assert res_missing.best is not None
    assert "missing:remix" in res_missing.best.penalties


def test_benign_remasters_feat_diacritics_leading_the_and_collabs_score_high() -> None:
    # 1. Remaster suffix + leading "The" difference
    p1 = parse_track_line("Smashing Pumpkins - 1979")
    assert p1 is not None
    r1 = rank_candidates(
        p1,
        [_raw(artist="The Smashing Pumpkins", title="1979 - 2012 Remastered", album="Mellon Collie")],
    )
    assert r1.confidence == "High"

    # 2. Diacritics + featured artist difference
    p2 = parse_track_line("Royksopp - Monument (feat. Robyn)")
    assert p2 is not None
    r2 = rank_candidates(
        p2,
        [_raw(artist="Röyksopp & Robyn", title="Monument")],
    )
    assert r2.confidence == "High"

    # 3. Multi-artist collaboration vs Deezer single primary artist
    p3 = parse_track_line("Skrillex, Fred again.. & Flowdan - Rumble")
    assert p3 is not None
    r3 = rank_candidates(
        p3,
        [_raw(artist="Skrillex", title="Rumble", album="Quest For Fire")],
    )
    assert r3.confidence == "High"

    # 4. Album "Live Through This" & song "Live Forever" must not trigger live penalties
    p4 = parse_track_line("Hole - Violet")
    assert p4 is not None
    r4 = rank_candidates(
        p4,
        [_raw(artist="Hole", title="Violet", album="Live Through This")],
    )
    assert r4.confidence == "High"
    assert r4.best is not None and r4.best.penalties == ()

    # 5. Legitimate parenthetical song title ("Don't You (Forget About Me)")
    p5 = parse_track_line("Simple Minds - Don't You (Forget About Me)")
    assert p5 is not None
    r5 = rank_candidates(
        p5,
        [
            _raw(artist="Simple Minds", title="Don't You", track_id="wrong"),
            _raw(artist="Simple Minds", title="Don't You (Forget About Me) - 2001 Remaster", track_id="right"),
        ],
    )
    assert r5.confidence == "High"
    assert r5.best is not None and r5.best.source_track_id == "right"

    # 6. Unparenthesized `ft.` matches `(feat. ...)` while bare `"with"` in song titles is preserved
    p6 = parse_track_line("knocked loose - suffocate ft. poppy")
    assert p6 is not None
    r6 = rank_candidates(
        p6,
        [_raw(artist="Knocked Loose", title="Suffocate (feat. Poppy)")],
    )
    assert r6.confidence == "High"

    p7 = parse_track_line("The Smashing Pumpkins - Bullet with Butterfly Wings")
    assert p7 is not None
    r7 = rank_candidates(
        p7,
        [
            _raw(artist="The Smashing Pumpkins", title="Bullet", track_id="truncated"),
            _raw(artist="The Smashing Pumpkins", title="Bullet with Butterfly Wings", track_id="full"),
        ],
    )
    assert r7.confidence == "High"
    assert r7.best is not None and r7.best.source_track_id == "full"


def test_artist_title_flip_and_unsplit_lines_are_classified_as_review() -> None:
    # Flipped input: user wrote Title - Artist without quotes
    flipped = parse_track_line("Archangel - Burial")
    assert flipped is not None
    res_flip = rank_candidates(flipped, [_raw(artist="Burial", title="Archangel")])
    assert res_flip.confidence == "Review"
    assert res_flip.best is not None
    assert res_flip.best.is_artist_title_flip is True
    assert "artist_title_flip" in res_flip.best.penalties

    # Unsplit warning line (`artist == ""`)
    unsplit = parse_track_line("1. Darude Sandstorm")
    assert unsplit is not None
    res_unsplit = rank_candidates(
        unsplit,
        [_raw(artist="Darude", title="Sandstorm", album="Before the Storm")],
    )
    assert res_unsplit.confidence == "Review"
    assert res_unsplit.spotify_search_uri == "spotify:search:Darude%20Sandstorm"


def test_unmatched_when_below_threshold_or_empty() -> None:
    parsed = parse_track_line("Burial - Archangel")
    assert parsed is not None

    empty_res = rank_candidates(parsed, ())
    assert empty_res.confidence == "Unmatched"
    assert empty_res.best is None
    assert empty_res.spotify_search_uri == build_spotify_search_uri(parsed)

    garbage_res = rank_candidates(
        parsed,
        [_raw(artist="Totally Different Band", title="Unrelated Polka Jam")],
    )
    assert garbage_res.confidence == "Unmatched"


def test_deduplicates_duplicate_compilation_uploads_keeping_isrc_winner() -> None:
    parsed = parse_track_line("Burial - Archangel")
    assert parsed is not None
    dups = [
        _raw(artist="Burial", title="Archangel", album="Compilation", track_id="1", isrc=None),
        _raw(artist="Burial", title="Archangel", album="Untrue", track_id="2", isrc="GBCFB0700142"),
        _raw(artist="Burial", title="Archangel (Live)", album="Live", track_id="3", isrc=None),
    ]
    res = rank_candidates(parsed, dups)
    assert len(res.candidates) == 2
    assert res.candidates[0].source_track_id == "2"
    assert res.candidates[0].isrc == "GBCFB0700142"


def test_deezer_search_hydrates_top3_isrc_and_skips_itunes_on_high() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.host}{request.url.path}")
        if request.url.host == "api.deezer.com" and request.url.path == "/search":
            payload = {
                "data": [
                    {
                        "id": 101,
                        "title": "Archangel",
                        "link": "https://www.deezer.com/track/101",
                        "duration": 238,
                        "preview": "https://cdns-preview.dzcdn.net/101.mp3",
                        "artist": {"id": 1, "name": "Burial"},
                        "album": {"id": 10, "title": "Untrue", "cover_medium": "https://cdn/101.jpg"},
                    },
                    {
                        "id": 102,
                        "title": "Archangel (Live)",
                        "link": "https://www.deezer.com/track/102",
                        "duration": 250,
                        "preview": "",
                        "artist": {"id": 1, "name": "Burial"},
                        "album": {"id": 11, "title": "Live", "cover_medium": ""},
                    },
                ]
            }
            return httpx.Response(200, json=payload)

        if request.url.host == "api.deezer.com" and request.url.path == "/track/101":
            return httpx.Response(
                200,
                json={"id": 101, "isrc": "GBCFB0700142", "release_date": "2007-11-05"},
            )
        if request.url.host == "api.deezer.com" and request.url.path == "/track/102":
            return httpx.Response(
                200,
                json={"id": 102, "isrc": "GBCFB0799999", "release_date": "2008-05-01"},
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    async def _run() -> None:
        parsed = parse_track_line("Burial - Archangel")
        assert parsed is not None
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            results = await search_catalog_async([parsed], client=client)

        assert len(results) == 1
        match = results[0]
        assert match.confidence == "High"
        assert match.best is not None
        assert match.best.isrc == "GBCFB0700142"
        assert match.best.release_year == 2007
        assert match.best.preview_url == "https://cdns-preview.dzcdn.net/101.mp3"
        assert not any("itunes.apple.com" in c for c in calls)

    asyncio.run(_run())


def test_itunes_fallback_on_deezer_quota_error_or_low_confidence() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.deezer.com" and request.url.path == "/search":
            q = request.url.params.get("q", "")
            if "QuotaTrack" in q:
                return httpx.Response(
                    200,
                    json={"error": {"type": "QuotaException", "message": "Quota limit exceeded", "code": 4}},
                )
            # Only return a karaoke cut on Deezer for the second track
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": 500,
                            "title": "Digital Love (Karaoke Version)",
                            "link": "https://www.deezer.com/track/500",
                            "duration": 300,
                            "preview": "",
                            "artist": {"name": "Karaoke Kings"},
                            "album": {"title": "Karaoke French Touch"},
                        }
                    ]
                },
            )

        if request.url.host == "api.deezer.com" and request.url.path.startswith("/track/"):
            return httpx.Response(200, json={"id": 500, "release_date": "2015-01-01"})

        if request.url.host == "itunes.apple.com" and request.url.path == "/search":
            term = request.url.params.get("term", "")
            if "QuotaTrack" in term:
                body = {
                    "resultCount": 1,
                    "results": [
                        {
                            "trackId": 777,
                            "artistName": "Boards of Canada",
                            "trackName": "QuotaTrack",
                            "collectionName": "Music Has the Right to Children",
                            "trackViewUrl": "https://music.apple.com/us/album/quotatrack/1?i=777",
                            "previewUrl": "https://audio-ssl.itunes.apple.com/777.m4a",
                            "artworkUrl100": "https://mzstatic.com/777.jpg",
                            "releaseDate": "1998-04-20T07:00:00Z",
                            "trackTimeMillis": 149000,
                        }
                    ],
                }
            else:
                body = {
                    "resultCount": 1,
                    "results": [
                        {
                            "trackId": 888,
                            "artistName": "Daft Punk",
                            "trackName": "Digital Love",
                            "collectionName": "Discovery",
                            "trackViewUrl": "https://music.apple.com/us/album/digital-love/2?i=888",
                            "previewUrl": "https://audio-ssl.itunes.apple.com/888.m4a",
                            "artworkUrl100": "https://mzstatic.com/888.jpg",
                            "releaseDate": "2001-03-12T08:00:00Z",
                            "trackTimeMillis": 301000,
                        }
                    ],
                }
            # Simulate iTunes `text/javascript` content-type header
            return httpx.Response(
                200,
                content=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "text/javascript; charset=utf-8"},
            )

        raise AssertionError(f"Unexpected request: {request.url}")

    async def _run() -> None:
        t1 = parse_track_line("Boards of Canada - QuotaTrack")
        t2 = parse_track_line("Daft Punk - Digital Love")
        assert t1 is not None and t2 is not None

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            results = await search_catalog_async([t1, t2], client=client)

        assert results[0].confidence == "High"
        assert results[0].best is not None
        assert results[0].best.source == "itunes"
        assert results[0].best.release_year == 1998
        assert results[0].best.duration_seconds == 149
        assert any("Deezer lookup failed" in n for n in results[0].notes)

        assert results[1].confidence == "High"
        assert results[1].best is not None
        assert results[1].best.source == "itunes"
        assert results[1].best.artist == "Daft Punk"
        assert results[1].best.title == "Digital Love"

    asyncio.run(_run())
