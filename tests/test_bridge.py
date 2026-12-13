"""Offline unit tests for SQLite read-through cache & Stage 2 Spotify bridge (OI-03 / DS-02)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from cratescrub.bridge import (
    KeylessBridgeResolver,
    ResolverBackend,
    SpotifyApiResolver,
    resolve_tracks_async,
)
from cratescrub.cache import (
    build_lookup_keys,
    cache_get,
    cache_put,
    canonicalize_spotify_track_url,
    extract_spotify_track_url,
)
from cratescrub.catalog import CatalogCandidate, CatalogMatchResult, search_catalog_async
from cratescrub.parser import ParsedTrack, parse_track_line, parse_tracklist


def _make_match(
    raw_line: str = "Burial - Archangel",
    *,
    confidence: str = "High",
    source: str = "deezer",
    track_id: str = "101",
    source_url: str = "https://www.deezer.com/track/101",
    artist: str = "Burial",
    title: str = "Archangel",
    album: str = "Untrue",
    isrc: str | None = "GBCFB0700142",
) -> CatalogMatchResult:
    parsed = parse_track_line(raw_line) or ParsedTrack(raw_line=raw_line, artist=artist, title=title)
    if confidence == "Unmatched":
        return CatalogMatchResult(
            parsed=parsed,
            confidence="Unmatched",
            candidates=(),
            spotify_search_uri="spotify:search:Unmatched%20Track",
        )
    cand = CatalogCandidate(
        source=source,  # type: ignore[arg-type]
        source_track_id=track_id,
        source_url=source_url,
        artist=artist,
        title=title,
        album=album,
        release_year=2007,
        duration_seconds=238,
        isrc=isrc,
        score=98.0 if confidence == "High" else 76.0,
        artist_similarity=100.0,
        title_similarity=96.0,
    )
    return CatalogMatchResult(
        parsed=parsed,
        confidence=confidence,  # type: ignore[arg-type]
        candidates=(cand,),
        spotify_search_uri=f"spotify:search:{artist}%20{title}",
    )


def test_canonicalize_and_extract_spotify_track_urls() -> None:
    expected = "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"
    assert (
        canonicalize_spotify_track_url(
            "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC?si=9a8b7c6d&nd=1"
        )
        == expected
    )
    assert (
        canonicalize_spotify_track_url(
            "http://open.spotify.com/intl-de/track/4uLU6hMCjMI75M1A2tKUQC/"
        )
        == expected
    )
    assert canonicalize_spotify_track_url("spotify:track:4uLU6hMCjMI75M1A2tKUQC") == expected
    assert canonicalize_spotify_track_url("SPOTIFY_SONG::4uLU6hMCjMI75M1A2tKUQC") == expected

    # Inline extraction inside numbered lists or markdown links
    assert (
        extract_spotify_track_url(
            "1. [Burial - Archangel](https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC?si=123)"
        )
        == expected
    )
    assert (
        extract_spotify_track_url("Check this out: spotify:track:4uLU6hMCjMI75M1A2tKUQC !")
        == expected
    )

    # Reject albums, playlists, artists, or unrelated hosts
    assert canonicalize_spotify_track_url("https://open.spotify.com/album/4uLU6hMCjMI75M1A2tKUQC") is None
    assert extract_spotify_track_url("https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M") is None
    assert canonicalize_spotify_track_url("https://www.deezer.com/track/101") is None
    assert canonicalize_spotify_track_url("") is None
    assert canonicalize_spotify_track_url(None) is None


def test_existing_spotify_track_urls_passthrough_zero_network_calls(tmp_path: Path) -> None:
    def fail_on_network(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Expected 0 HTTP calls for Spotify URL passthrough, got {request.url}")

    pasted = "\n".join(
        [
            "https://open.spotify.com/track/10qbHF920zH5K8C8IcE5AL?si=clipboard",
            "2. [Track Two](https://open.spotify.com/intl-en/track/4o7Rszx7VVCzrCr1RPlPot)",
            "spotify:track:1gCaAf9YYoEvtdEkHOrGnQ",
        ]
    )
    tracks = parse_tracklist(pasted)
    assert len(tracks) == 3

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_on_network)) as client:
            stage1 = await search_catalog_async(tracks, client=client)
            stage2 = await resolve_tracks_async(
                stage1,
                cache_path=tmp_path / "cache.db",
                client=client,
            )

        assert [r.spotify_url for r in stage2] == [
            "https://open.spotify.com/track/10qbHF920zH5K8C8IcE5AL",
            "https://open.spotify.com/track/4o7Rszx7VVCzrCr1RPlPot",
            "https://open.spotify.com/track/1gCaAf9YYoEvtdEkHOrGnQ",
        ]
        assert all(r.confidence == "High" for r in stage2)
        assert all(r.resolution_source == "passthrough" for r in stage2)

    asyncio.run(_run())


def test_sqlite_cache_roundtrip_and_apple_music_query_preservation(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "cache.db"

    keys_a = build_lookup_keys(
        isrc="gb-cfb-07-00142",
        source_url="https://music.apple.com/us/album/untrue/268?i=111",
        artist="Röyksopp & Robyn",
        title="Monument",
    )
    assert cache_get(db_path, keys_a) is None
    assert not db_path.exists()

    cache_put(
        db_path,
        keys_a,
        "https://open.spotify.com/track/6epn3r7S14KUqlReYr77hA?si=stripme",
        source="listenbrainz",
    )
    assert db_path.is_file()

    assert (
        cache_get(db_path, build_lookup_keys(isrc="GBCFB0700142"))
        == "https://open.spotify.com/track/6epn3r7S14KUqlReYr77hA"
    )
    assert (
        cache_get(db_path, build_lookup_keys(artist="Royksopp and Robyn", title="Monument"))
        == "https://open.spotify.com/track/6epn3r7S14KUqlReYr77hA"
    )
    keys_other_album_track = build_lookup_keys(
        source_url="https://music.apple.com/us/album/untrue/268?i=222"
    )
    assert cache_get(db_path, keys_other_album_track) is None


def test_listenbrainz_batch_metadata_resolves_and_caches_with_stripped_edition_retry(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cache.db"
    lb_batches: list[list[dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if (
            request.url.host == "labs.api.listenbrainz.org"
            and request.url.path == "/spotify-id-from-metadata/json"
        ):
            body = json.loads(request.content.decode("utf-8"))
            lb_batches.append(body)
            out = []
            for row in body:
                if row["artist_name"] == "Bad Omens" and row["track_name"] == "Dethrone":
                    # Simulate primary Deluxe album miss, succeeding once `(Deluxe)` is stripped
                    if "Deluxe" in row["release_name"]:
                        out.append({**row, "spotify_track_ids": []})
                    else:
                        out.append({**row, "spotify_track_ids": ["7snWQ5w7rOx5ZhERKIyOuF"]})
                elif row["artist_name"] == "Alpha Wolf":
                    out.append({**row, "spotify_track_ids": ["52iDGdc0yimBtPWEFLKhRZ"]})
                else:
                    out.append({**row, "spotify_track_ids": []})
            return httpx.Response(200, json=out)
        raise AssertionError(f"Unexpected call (ListenBrainz should have resolved all): {request.url}")

    resolver = KeylessBridgeResolver(musicbrainz_min_interval=0.0, odesli_min_interval=0.0)

    async def _run() -> None:
        m1 = _make_match(
            raw_line="Bad Omens - Dethrone",
            artist="Bad Omens",
            title="Dethrone",
            album="Finding God Before God Finds Me (Deluxe)",
            isrc="USYFZ1917805",
            track_id="301",
            source_url="https://www.deezer.com/track/301",
        )
        m2 = _make_match(
            raw_line="Alpha Wolf - Akudama",
            artist="Alpha Wolf",
            title="Akudama",
            album="A Quiet Place to Die",
            isrc="AUAB02000111",
            track_id="302",
            source_url="https://www.deezer.com/track/302",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            res = await resolve_tracks_async(
                [m1, m2],
                cache_path=db_path,
                backend=resolver,
                client=client,
            )
            assert res[0].spotify_url == "https://open.spotify.com/track/7snWQ5w7rOx5ZhERKIyOuF"
            assert res[0].resolution_source == "listenbrainz"
            assert res[1].spotify_url == "https://open.spotify.com/track/52iDGdc0yimBtPWEFLKhRZ"
            assert res[1].resolution_source == "listenbrainz"
            assert len(lb_batches) == 2

            # Subsequent call hits SQLite cache with 0 network requests
            cached_res = await resolve_tracks_async(
                [m1, m2],
                cache_path=db_path,
                backend=resolver,
                client=client,
            )
            assert all(r.resolution_source == "cache" for r in cached_res)
            assert len(lb_batches) == 2

    asyncio.run(_run())


def test_musicbrainz_sibling_recording_search_skips_remixes_and_finds_studio_url(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "musicbrainz.org" and request.url.path == "/ws/2/isrc/US1231900001":
            # ISRC recording has no Spotify relation attached
            return httpx.Response(
                200,
                json={
                    "isrc": "US1231900001",
                    "recordings": [{"id": "mbid-isrc-empty", "title": "Crash & Burn", "relations": []}],
                },
            )
        if request.url.host == "musicbrainz.org" and request.url.path == "/ws/2/recording":
            return httpx.Response(
                200,
                json={
                    "recordings": [
                        {
                            "id": "mbid-remix",
                            "score": 100,
                            "title": "Crash & Burn (BadKlaat remix)",
                            "artist-credit": [{"name": "PhaseOne"}],
                        },
                        {
                            "id": "mbid-studio-sibling",
                            "score": 100,
                            "title": "Crash & Burn",
                            "artist-credit": [{"name": "PhaseOne"}, {"name": "Northlane"}],
                        },
                    ]
                },
            )
        if (
            request.url.host == "musicbrainz.org"
            and request.url.path == "/ws/2/recording/mbid-studio-sibling"
        ):
            return httpx.Response(
                200,
                json={
                    "id": "mbid-studio-sibling",
                    "relations": [
                        {
                            "type": "free streaming",
                            "url": {"resource": "https://open.spotify.com/track/3XCLNrKq5yI4Alah1PVDTW"},
                        }
                    ],
                },
            )
        raise AssertionError(f"Unexpected request (remix MBID must be rejected): {request.url}")

    resolver = KeylessBridgeResolver(
        musicbrainz_min_interval=0.0,
        odesli_min_interval=0.0,
        enable_listenbrainz=False,
    )

    async def _run() -> None:
        match = _make_match(
            raw_line="PhaseOne - Crash & Burn (feat. Northlane)",
            artist="PhaseOne",
            title="Crash & Burn (feat. Northlane)",
            album="Transcendency",
            isrc="US1231900001",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resolved = await resolve_tracks_async(
                [match],
                cache_path=tmp_path / "cache.db",
                backend=resolver,
                client=client,
            )

        assert resolved[0].spotify_url == "https://open.spotify.com/track/3XCLNrKq5yI4Alah1PVDTW"
        assert resolved[0].resolution_source == "musicbrainz"

    asyncio.run(_run())


def test_musicbrainz_inline_resolution_and_subsequent_cache_hit(tmp_path: Path) -> None:
    db_path = tmp_path / "cache.db"
    calls: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(
            (
                request.url.host,
                request.url.path,
                request.headers.get("User-Agent", ""),
            )
        )
        if request.url.host == "musicbrainz.org" and request.url.path == "/ws/2/isrc/GBCFB0700142":
            return httpx.Response(
                200,
                json={
                    "isrc": "GBCFB0700142",
                    "recordings": [
                        {
                            "id": "rec-mbid-101",
                            "title": "Archangel",
                            "relations": [
                                {
                                    "type": "free streaming",
                                    "url": {
                                        "resource": "https://open.spotify.com/track/3L7BcXHCG8uT92viO6Tikl?si=mb"
                                    },
                                }
                            ],
                        }
                    ],
                },
            )
        raise AssertionError(f"Unexpected network call: {request.url}")

    resolver = KeylessBridgeResolver(
        musicbrainz_min_interval=0.0,
        odesli_min_interval=0.0,
        enable_listenbrainz=False,
    )

    async def _run() -> None:
        match = _make_match()
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            first = await resolve_tracks_async(
                [match],
                cache_path=db_path,
                backend=resolver,
                client=client,
            )
            assert len(first) == 1
            assert first[0].confidence == "High"
            assert first[0].spotify_url == "https://open.spotify.com/track/3L7BcXHCG8uT92viO6Tikl"
            assert first[0].resolution_source == "musicbrainz"
            assert len(calls) == 1
            assert calls[0][2].startswith("cratescrub/")

            itunes_match = _make_match(
                source="itunes",
                track_id="999",
                source_url="https://music.apple.com/us/album/untrue/1?i=999",
                isrc=None,
            )
            second = await resolve_tracks_async(
                [itunes_match],
                cache_path=db_path,
                backend=resolver,
                client=client,
            )
            assert second[0].spotify_url == "https://open.spotify.com/track/3L7BcXHCG8uT92viO6Tikl"
            assert second[0].resolution_source == "cache"
            assert len(calls) == 1

    asyncio.run(_run())


def test_musicbrainz_two_step_recording_hydration_when_relations_omitted(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.url.host}{request.url.path}?{request.url.query.decode()}")
        if request.url.path == "/ws/2/isrc/USUM71703861":
            if request.url.params.get("inc") == "url-rels":
                return httpx.Response(400, json={"error": "url-rels is not a valid inc"})
            return httpx.Response(
                200,
                json={"isrc": "USUM71703861", "recordings": [{"id": "mbid-rec-1", "title": "Track"}]},
            )
        if request.url.path == "/ws/2/recording/mbid-rec-1":
            return httpx.Response(
                200,
                json={
                    "id": "mbid-rec-1",
                    "relations": [
                        {
                            "type": "streaming",
                            "url": {"resource": "https://open.spotify.com/track/7GhIk7Il098yCjg4BQjzvb"},
                        }
                    ],
                },
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    resolver = KeylessBridgeResolver(
        musicbrainz_min_interval=0.0,
        odesli_min_interval=0.0,
        enable_listenbrainz=False,
        enable_musicbrainz_recording_search=False,
    )

    async def _run() -> None:
        match = _make_match(isrc="USUM71703861")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resolved = await resolve_tracks_async(
                [match],
                cache_path=tmp_path / "cache.db",
                backend=resolver,
                client=client,
            )
        assert resolved[0].spotify_url == "https://open.spotify.com/track/7GhIk7Il098yCjg4BQjzvb"
        assert resolved[0].resolution_source == "musicbrainz"
        assert len(calls) == 3

    asyncio.run(_run())


def test_odesli_fallback_429_retry_after_batch_dedup_and_401_circuit_breaker(
    tmp_path: Path,
) -> None:
    sleeps: list[float] = []
    odesli_attempts = 0
    mb_attempts = 0

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(round(seconds, 2))

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal odesli_attempts, mb_attempts
        if request.url.host == "musicbrainz.org":
            mb_attempts += 1
            return httpx.Response(
                200,
                json={
                    "isrc": "FRZ039800210",
                    "recordings": [{"id": "mbid-no-spotify", "relations": []}],
                },
            )
        if request.url.host == "api.song.link":
            odesli_attempts += 1
            if "deprecated-test" in request.url.params.get("url", ""):
                return httpx.Response(
                    401,
                    json={"statusCode": 401, "code": "PUBLIC_API_ACCESS_DEPRECATED"},
                )
            if odesli_attempts == 1:
                return httpx.Response(429, headers={"Retry-After": "3.5"}, json={"statusCode": 429})
            return httpx.Response(
                200,
                json={
                    "linksByPlatform": {
                        "spotify": {
                            "entityUniqueId": "SPOTIFY_SONG::2Foc5Q5nqNiosCNqttzHof",
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    resolver = KeylessBridgeResolver(
        musicbrainz_min_interval=0.0,
        odesli_min_interval=0.0,
        enable_listenbrainz=False,
        enable_musicbrainz_recording_search=False,
        sleep=fake_sleep,
    )

    async def _run() -> None:
        m1 = _make_match(
            raw_line="Daft Punk - Digital Love",
            artist="Daft Punk",
            title="Digital Love",
            track_id="202",
            source_url="https://www.deezer.com/track/202",
            isrc="FRZ039800210",
        )
        m2 = _make_match(
            raw_line="2. Daft Punk — Digital Love",
            artist="Daft Punk",
            title="Digital Love",
            track_id="202",
            source_url="https://www.deezer.com/track/202",
            isrc="FRZ039800210",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resolved = await resolve_tracks_async(
                [m1, m2],
                cache_path=tmp_path / "cache.db",
                backend=resolver,
                client=client,
            )

            assert len(resolved) == 2
            assert resolved[0].spotify_url == "https://open.spotify.com/track/2Foc5Q5nqNiosCNqttzHof"
            assert resolved[1].spotify_url == "https://open.spotify.com/track/2Foc5Q5nqNiosCNqttzHof"
            assert resolved[0].resolution_source == "odesli"
            assert mb_attempts == 1
            assert odesli_attempts == 2
            assert 3.5 in sleeps

            # Verify 401 circuit breaker prevents repeated Odesli calls across subsequent tracks
            m_dep_1 = _make_match(
                raw_line="Track A - One",
                artist="Track A",
                title="One",
                track_id="901",
                source_url="https://www.deezer.com/track/deprecated-test-1",
                isrc=None,
            )
            m_dep_2 = _make_match(
                raw_line="Track B - Two",
                artist="Track B",
                title="Two",
                track_id="902",
                source_url="https://www.deezer.com/track/deprecated-test-2",
                isrc=None,
            )
            dep_res = await resolve_tracks_async(
                [m_dep_1, m_dep_2],
                cache_path=None,
                backend=resolver,
                client=client,
                max_concurrency=1,
            )
            assert all(r.confidence == "Unmatched" for r in dep_res)
            assert odesli_attempts == 3  # Only 1 additional call before latching disabled

    asyncio.run(_run())


def test_polite_interval_pacing_spaces_consecutive_musicbrainz_calls() -> None:
    now = 100.0
    recorded_sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    async def fake_sleep(delay: float) -> None:
        nonlocal now
        recorded_sleeps.append(round(delay, 3))
        now += delay

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "Not Found"})

    resolver = KeylessBridgeResolver(
        musicbrainz_min_interval=1.05,
        odesli_min_interval=0.0,
        enable_listenbrainz=False,
        enable_musicbrainz_recording_search=False,
        clock=fake_clock,
        sleep=fake_sleep,
    )

    async def _run() -> None:
        m1 = _make_match(isrc="GBCFB0700001", source_url="")
        m2 = _make_match(isrc="GBCFB0700002", source_url="")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await resolve_tracks_async(
                [m1, m2],
                cache_path=None,
                backend=resolver,
                client=client,
                max_concurrency=2,
            )

        assert recorded_sleeps == [1.05]

    asyncio.run(_run())


def test_unresolvable_track_downgrades_confidence_to_unmatched(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "musicbrainz.org":
            return httpx.Response(404, json={"error": "Not Found"})
        if request.url.host == "api.song.link":
            return httpx.Response(
                200,
                json={"linksByPlatform": {"deezer": {"url": "https://www.deezer.com/track/101"}}},
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    resolver = KeylessBridgeResolver(
        musicbrainz_min_interval=0.0,
        odesli_min_interval=0.0,
        enable_listenbrainz=False,
        enable_musicbrainz_recording_search=False,
    )

    async def _run() -> None:
        high_match = _make_match(confidence="High")
        already_unmatched = _make_match(confidence="Unmatched")
        progress_events: list[tuple[int, int, str]] = []

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            results = await resolve_tracks_async(
                [high_match, already_unmatched],
                cache_path=tmp_path / "cache.db",
                backend=resolver,
                client=client,
                on_progress=lambda done, total, item: progress_events.append(
                    (done, total, item.confidence)
                ),
            )

        assert results[0].confidence == "Unmatched"
        assert results[0].spotify_url is None
        assert results[0].spotify_search_uri == "spotify:search:Burial%20Archangel"
        assert any("No Spotify track link found" in n for n in results[0].notes)

        assert results[1].confidence == "Unmatched"
        assert results[1].spotify_url is None
        assert len(progress_events) == 2

    asyncio.run(_run())


def test_spotify_api_turbo_adapter_conforms_to_protocol_and_falls_back(tmp_path: Path) -> None:
    keyless = KeylessBridgeResolver(
        musicbrainz_min_interval=0.0,
        odesli_min_interval=0.0,
        enable_listenbrainz=False,
        enable_musicbrainz_recording_search=False,
    )
    turbo = SpotifyApiResolver("client-id", "client-secret", fallback_backend=keyless)

    assert isinstance(keyless, ResolverBackend)
    assert isinstance(turbo, ResolverBackend)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "accounts.spotify.com" and request.url.path == "/api/token":
            return httpx.Response(200, json={"access_token": "tok-123", "expires_in": 3600})
        if request.url.host == "api.spotify.com" and request.url.path == "/v1/search":
            q = request.url.params.get("q", "")
            if "GBCFB0700142" in q:
                return httpx.Response(
                    200,
                    json={
                        "tracks": {
                            "items": [
                                {
                                    "id": "3L7BcXHCG8uT92viO6Tikl",
                                    "external_urls": {
                                        "spotify": "https://open.spotify.com/track/3L7BcXHCG8uT92viO6Tikl"
                                    },
                                }
                            ]
                        }
                    },
                )
            return httpx.Response(200, json={"tracks": {"items": []}})
        if request.url.host == "api.song.link":
            return httpx.Response(
                200,
                json={
                    "linksByPlatform": {
                        "spotify": {"url": "https://open.spotify.com/track/1111111111111111111111"}
                    }
                },
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    async def _run() -> None:
        m_hit = _make_match(isrc="GBCFB0700142")
        m_fallback = _make_match(
            raw_line="Aphex Twin - Xtal",
            artist="Aphex Twin",
            title="Xtal",
            isrc=None,
            track_id="555",
            source_url="https://www.deezer.com/track/555",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            results = await resolve_tracks_async(
                [m_hit, m_fallback],
                cache_path=tmp_path / "cache.db",
                backend=turbo,
                client=client,
            )

        assert results[0].spotify_url == "https://open.spotify.com/track/3L7BcXHCG8uT92viO6Tikl"
        assert results[0].resolution_source == "spotify_api"
        assert results[1].spotify_url == "https://open.spotify.com/track/1111111111111111111111"
        assert results[1].resolution_source == "odesli"

    asyncio.run(_run())
