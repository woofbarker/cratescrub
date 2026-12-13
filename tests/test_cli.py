"""Unit tests for the CrateScrub CLI workflow and preview modes (OI-04)."""

from __future__ import annotations

import io
from pathlib import Path
import subprocess

import pytest

from cratescrub import cli
from cratescrub.bridge import ResolvedTrack
from cratescrub.catalog import CatalogCandidate, CatalogMatchResult


def test_parse_only_from_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sample = tmp_path / "tracks.md"
    sample.write_text(
        "\n".join(
            [
                "Here are 3 tracks:",
                "1. **Burial - Archangel** (2007) — Classic UK garage.",
                '2. Portishead — "Roads (Live)" [5:02]',
                "3. Darude Sandstorm",
            ]
        ),
        encoding="utf-8",
    )

    rc = cli.main(["--parse-only", str(sample)])
    captured = capsys.readouterr()

    assert rc == 0
    assert "Burial" in captured.out
    assert "Archangel" in captured.out
    assert "Roads (Live)" in captured.out
    assert "live" in captured.out
    assert "Could not split artist and title" in captured.out
    assert "Parsed 3 track(s) (1 with warnings)." in captured.out
    assert captured.err == ""


def test_parse_only_from_piped_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_stdin = io.StringIO("Daft Punk - Digital Love\nRustie - Slasherr (VIP)\n")
    monkeypatch.setattr("sys.stdin", fake_stdin)

    rc = cli.main(["--parse-only"])
    captured = capsys.readouterr()

    assert rc == 0
    assert "Daft Punk" in captured.out
    assert "Digital Love" in captured.out
    assert "Slasherr (VIP)" in captured.out
    assert "vip" in captured.out
    assert "Parsed 2 track(s) (0 with warnings)." in captured.out


def test_parse_only_dash_reads_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_stdin = io.StringIO("Boards of Canada - Roygbiv\n")
    monkeypatch.setattr("sys.stdin", fake_stdin)

    rc = cli.main(["--parse-only", "-"])
    captured = capsys.readouterr()

    assert rc == 0
    assert "Boards of Canada" in captured.out
    assert "Roygbiv" in captured.out


def test_parse_only_from_clipboard(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_run(cmd: list[str], **kwargs):
        assert cmd == ["pbpaste"]
        return subprocess.CompletedProcess(
            cmd, 0, stdout='1. "Heroes" — David Bowie (1977)\n', stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    rc = cli.main(["--parse-only", "--clipboard"])
    captured = capsys.readouterr()

    assert rc == 0
    assert "David Bowie" in captured.out
    assert "Heroes" in captured.out
    assert "Parsed 1 track(s) (0 with warnings)." in captured.out


def test_parse_only_empty_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("   \n\n"))
    rc = cli.main(["--parse-only"])
    captured = capsys.readouterr()

    assert rc == 0
    assert "No tracks parsed from input." in captured.out


def test_cli_error_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    # 1. Interactive TTY with no input source in default mode
    monkeypatch.setattr("sys.stdin", FakeTTY(""))
    rc_no_input = cli.main([])
    err_no_input = capsys.readouterr().err
    assert rc_no_input == 2
    assert "No tracklist input provided" in err_no_input

    # 2. Combining --clipboard and file
    sample = tmp_path / "a.txt"
    sample.write_text("Burial - Archangel\n", encoding="utf-8")
    rc_both = cli.main(["--parse-only", "--clipboard", str(sample)])
    err_both = capsys.readouterr().err
    assert rc_both == 2
    assert "Cannot combine" in err_both

    # 3. Missing file
    rc_missing = cli.main(["--parse-only", str(tmp_path / "missing.txt")])
    err_missing = capsys.readouterr().err
    assert rc_missing == 2
    assert "Input file not found" in err_missing

    # 4. Combining --parse-only and --catalog-preview
    rc_conflict = cli.main(["--parse-only", "--catalog-preview"])
    err_conflict = capsys.readouterr().err
    assert rc_conflict == 2
    assert "Cannot combine --parse-only with --catalog-preview" in err_conflict

    # 5. Combining --cache-path and --no-cache
    rc_cache_conflict = cli.main(["--cache-path", str(tmp_path / "c.db"), "--no-cache"])
    err_cache_conflict = capsys.readouterr().err
    assert rc_cache_conflict == 2
    assert "Cannot combine --cache-path with --no-cache" in err_cache_conflict

    # 6. Combining --copy or --strict with preview flags
    rc_preview_copy = cli.main(["--parse-only", "--copy"])
    err_preview_copy = capsys.readouterr().err
    assert rc_preview_copy == 2
    assert "Cannot combine --copy or --strict" in err_preview_copy


def test_catalog_preview_renders_tiers_and_isrc(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_stdin = io.StringIO("Burial - Archangel\nUnknown Artist - Nonexistent Dubplate\n")
    monkeypatch.setattr("sys.stdin", fake_stdin)

    def fake_search_catalog(tracks):
        return [
            CatalogMatchResult(
                parsed=tracks[0],
                confidence="High",
                candidates=(
                    CatalogCandidate(
                        source="deezer",
                        source_track_id="101",
                        source_url="https://www.deezer.com/track/101",
                        artist="Burial",
                        title="Archangel",
                        album="Untrue",
                        release_year=2007,
                        duration_seconds=238,
                        isrc="GBCFB0700142",
                        preview_url="https://cdn.example/101.mp3",
                        score=100.0,
                        artist_similarity=100.0,
                        title_similarity=100.0,
                    ),
                ),
                spotify_search_uri="spotify:search:Burial%20Archangel",
            ),
            CatalogMatchResult(
                parsed=tracks[1],
                confidence="Unmatched",
                candidates=(),
                spotify_search_uri="spotify:search:Unknown%20Artist%20Nonexistent%20Dubplate",
            ),
        ]

    monkeypatch.setattr(cli, "search_catalog", fake_search_catalog)

    rc = cli.main(["--catalog-preview"])
    captured = capsys.readouterr()

    assert rc == 0
    assert "GBCFB0700142" in captured.out
    assert "deezer" in captured.out
    assert "spotify:search:Unknown%20Artist" in captured.out
    assert "Catalog results: 1 High, 0 Review, 1 Unmatched (2 total)." in captured.out


def _stub_end_to_end_pipeline(monkeypatch: pytest.MonkeyPatch, recorded_cache_paths: list[Path | None]) -> None:
    def fake_search_catalog(tracks):
        cand_high = CatalogCandidate(
            source="deezer",
            source_track_id="101",
            source_url="https://www.deezer.com/track/101",
            artist="Burial",
            title="Archangel",
            isrc="GBCFB0700142",
            score=100.0,
            artist_similarity=100.0,
            title_similarity=100.0,
        )
        cand_review = CatalogCandidate(
            source="deezer",
            source_track_id="202",
            source_url="https://www.deezer.com/track/202",
            artist="Daft Punk",
            title="Digital Love",
            isrc="FRZ039800210",
            score=92.0,
            artist_similarity=100.0,
            title_similarity=100.0,
            penalties=("artist_title_flip",),
            is_artist_title_flip=True,
        )
        return [
            CatalogMatchResult(
                parsed=tracks[0],
                confidence="High",
                candidates=(cand_high,),
                spotify_search_uri="spotify:search:Burial%20Archangel",
            ),
            CatalogMatchResult(
                parsed=tracks[1],
                confidence="Review",
                candidates=(cand_review,),
                spotify_search_uri="spotify:search:Digital%20Love%20Daft%20Punk",
            ),
            CatalogMatchResult(
                parsed=tracks[2],
                confidence="Unmatched",
                candidates=(),
                spotify_search_uri="spotify:search:Unknown%20Artist%20White%20Label%20Dub",
            ),
        ]

    def fake_resolve_tracks(catalog_results, *, cache_path=None):
        recorded_cache_paths.append(cache_path)
        return [
            ResolvedTrack(
                catalog_result=catalog_results[0],
                confidence="High",
                spotify_url="https://open.spotify.com/track/3L7BcXHCG8uT92viO6Tikl",
                resolved_candidate=catalog_results[0].best,
                resolution_source="cache",
            ),
            ResolvedTrack(
                catalog_result=catalog_results[1],
                confidence="Review",
                spotify_url="https://open.spotify.com/track/2Foc5Q5nqNiosCNqttzHof",
                resolved_candidate=catalog_results[1].best,
                resolution_source="odesli",
            ),
            ResolvedTrack(
                catalog_result=catalog_results[2],
                confidence="Unmatched",
                spotify_url=None,
                resolved_candidate=None,
                resolution_source=None,
            ),
        ]

    monkeypatch.setattr(cli, "search_catalog", fake_search_catalog)
    monkeypatch.setattr(cli, "resolve_tracks", fake_resolve_tracks)


def test_end_to_end_clipboard_to_pbcopy_and_stdout_with_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded_cache_paths: list[Path | None] = []
    _stub_end_to_end_pipeline(monkeypatch, recorded_cache_paths)

    copied_payloads: list[str] = []

    def fake_subprocess_run(cmd: list[str], **kwargs):
        if cmd == ["pbpaste"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=(
                    "1. Burial - Archangel\n"
                    "2. Digital Love - Daft Punk\n"
                    "3. Unknown Artist - White Label Dub\n"
                ),
                stderr="",
            )
        if cmd == ["pbcopy"]:
            copied_payloads.append(kwargs.get("input", ""))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    custom_db = tmp_path / "custom_cache.db"

    rc = cli.main(["--clipboard", "--copy", "--cache-path", str(custom_db)])
    captured = capsys.readouterr()

    expected_urls = (
        "https://open.spotify.com/track/3L7BcXHCG8uT92viO6Tikl\n"
        "https://open.spotify.com/track/2Foc5Q5nqNiosCNqttzHof"
    )
    assert rc == 0
    # stdout must contain strictly the clean newline-separated Spotify track URLs
    assert captured.out.strip() == expected_urls
    assert copied_payloads == [expected_urls]
    assert recorded_cache_paths == [custom_db]

    # stderr carries the High / Review / Unmatched diagnostic summary & search URI
    assert "Resolved 2/3 track(s): 1 High, 1 Review, 1 Unmatched" in captured.err
    assert "Copied 2 Spotify track link(s) to clipboard" in captured.err
    assert "Review (included — verify match):" in captured.err
    assert "artist_title_flip" in captured.err
    assert "Unmatched (excluded — open search URI in Spotify Desktop):" in captured.err
    assert "spotify:search:Unknown%20Artist%20White%20Label%20Dub" in captured.err


def test_end_to_end_strict_mode_excludes_review_urls_and_no_cache_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorded_cache_paths: list[Path | None] = []
    _stub_end_to_end_pipeline(monkeypatch, recorded_cache_paths)

    fake_stdin = io.StringIO(
        "Burial - Archangel\nDigital Love - Daft Punk\nUnknown Artist - White Label Dub\n"
    )
    monkeypatch.setattr("sys.stdin", fake_stdin)

    rc = cli.main(["--strict", "--no-cache"])
    captured = capsys.readouterr()

    assert rc == 0
    assert captured.out.strip() == "https://open.spotify.com/track/3L7BcXHCG8uT92viO6Tikl"
    assert recorded_cache_paths == [None]
    assert "exported 1 Spotify URL(s)" in captured.err
    assert "Review (excluded by --strict):" in captured.err


def test_end_to_end_empty_or_zero_resolved_leaves_clipboard_untouched(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pbcopy_called = False

    def fake_subprocess_run(cmd: list[str], **kwargs):
        nonlocal pbcopy_called
        if cmd == ["pbcopy"]:
            pbcopy_called = True
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)

    # 1. Empty input writes nothing to stdout and does not invoke pbcopy
    monkeypatch.setattr("sys.stdin", io.StringIO("   \n"))
    rc_empty = cli.main(["--copy"])
    cap_empty = capsys.readouterr()
    assert rc_empty == 0
    assert cap_empty.out == ""
    assert "No tracks parsed from input." in cap_empty.err
    assert pbcopy_called is False

    # 2. All tracks Unmatched writes nothing to stdout and leaves clipboard untouched
    monkeypatch.setattr("sys.stdin", io.StringIO("Unknown - Track\n"))
    monkeypatch.setattr(
        cli,
        "search_catalog",
        lambda tracks: [
            CatalogMatchResult(
                parsed=tracks[0],
                confidence="Unmatched",
                candidates=(),
                spotify_search_uri="spotify:search:Unknown%20Track",
            )
        ],
    )
    monkeypatch.setattr(
        cli,
        "resolve_tracks",
        lambda results, *, cache_path=None: [
            ResolvedTrack(catalog_result=results[0], confidence="Unmatched")
        ],
    )
    rc_unmatched = cli.main(["--copy", "--no-cache"])
    cap_unmatched = capsys.readouterr()
    assert rc_unmatched == 0
    assert cap_unmatched.out == ""
    assert "No Spotify track links to copy; clipboard left unchanged." in cap_unmatched.err
    assert pbcopy_called is False


