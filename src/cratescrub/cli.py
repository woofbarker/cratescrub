"""CLI entrypoint for CrateScrub (OI-04)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys

from cratescrub import __version__
from cratescrub.bridge import ResolvedTrack, resolve_tracks
from cratescrub.cache import default_cache_path
from cratescrub.catalog import CatalogMatchResult, search_catalog
from cratescrub.parser import ParsedTrack, parse_tracklist

_MAX_COL_WIDTHS: dict[str, int] = {
    "#": 4,
    "Artist": 30,
    "Title": 38,
    "Qualifiers": 22,
    "Warnings": 36,
    "Raw Line": 50,
}

_CATALOG_COL_WIDTHS: dict[str, int] = {
    "#": 4,
    "Tier": 9,
    "Score": 6,
    "Matched Artist": 26,
    "Matched Title": 34,
    "ISRC": 14,
    "Src": 6,
    "Flags / Fallback": 38,
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cratescrub",
        description=(
            "Parse messy tracklists and resolve studio-original Spotify track links "
            "ready to paste into Spotify Desktop."
        ),
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        help="Path to a tracklist text/markdown/TSV file, or '-' to read from stdin.",
    )
    parser.add_argument(
        "-c",
        "--clipboard",
        action="store_true",
        help="Read tracklist text from the macOS clipboard via pbpaste.",
    )
    parser.add_argument(
        "--copy",
        "--pbcopy",
        dest="copy",
        action="store_true",
        help="Copy resolved Spotify track URLs directly to the macOS clipboard via pbcopy (ready for ⌘V in Spotify Desktop).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Export only High-confidence matches (exclude Review matches from stdout/clipboard URL payload).",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Override the SQLite link-cache file path (defaults to ~/.cache/cratescrub/cache.db).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable SQLite link-cache reads and writes for this run.",
    )
    parser.add_argument(
        "--parse-only",
        action="store_true",
        help="Parse the input tracklist and render a diagnostic preview table without resolving links.",
    )
    parser.add_argument(
        "--catalog-preview",
        action="store_true",
        help="Run Stage 1 public-catalog search & studio-original ranking (Deezer/iTunes) and render a preview table.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def read_clipboard_text() -> str:
    """Read UTF-8 text from the macOS clipboard via ``pbpaste``."""
    try:
        completed = subprocess.run(
            ["pbpaste"],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("pbpaste was not found on this system.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"pbpaste failed with exit code {exc.returncode}.") from exc
    return completed.stdout


def write_clipboard_text(text: str) -> None:
    """Write UTF-8 text to the macOS clipboard via ``pbcopy``."""
    try:
        subprocess.run(
            ["pbcopy"],
            input=text,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("pbcopy was not found on this system.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"pbcopy failed with exit code {exc.returncode}.") from exc


def load_input_text(
    *,
    input_file: str | None,
    use_clipboard: bool,
    stdin_stream=None,
) -> str:
    """Load raw tracklist text from file, ``pbpaste``, or piped ``stdin``."""
    stream = sys.stdin if stdin_stream is None else stdin_stream

    if use_clipboard and input_file is not None:
        raise ValueError("Cannot combine an input file path with --clipboard.")

    if use_clipboard:
        return read_clipboard_text()

    if input_file == "-":
        return stream.read()

    if input_file is not None:
        path = Path(input_file)
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        return path.read_text(encoding="utf-8")

    if not stream.isatty():
        return stream.read()

    raise ValueError(
        "No tracklist input provided. Pass a FILE path, pipe via stdin, or use --clipboard (-c)."
    )


def _truncate(cell: str, max_width: int) -> str:
    clean = " ".join(cell.splitlines()).replace("\t", "    ").strip()
    if len(clean) <= max_width:
        return clean
    if max_width <= 3:
        return clean[:max_width]
    return f"{clean[: max_width - 3]}..."


def format_parse_preview(tracks: list[ParsedTrack]) -> str:
    """Render a plain-text aligned preview table for ``--parse-only`` inspection."""
    if not tracks:
        return "No tracks parsed from input."

    headers = ("#", "Artist", "Title", "Qualifiers", "Warnings", "Raw Line")
    rows: list[tuple[str, ...]] = []
    warning_count = 0

    for idx, track in enumerate(tracks, start=1):
        if track.warnings:
            warning_count += 1
        qualifiers_str = ", ".join(sorted(track.requested_qualifiers)) if track.requested_qualifiers else "-"
        warnings_str = "; ".join(track.warnings) if track.warnings else "-"
        rows.append(
            (
                str(idx),
                _truncate(track.artist or "-", _MAX_COL_WIDTHS["Artist"]),
                _truncate(track.title or "-", _MAX_COL_WIDTHS["Title"]),
                _truncate(qualifiers_str, _MAX_COL_WIDTHS["Qualifiers"]),
                _truncate(warnings_str, _MAX_COL_WIDTHS["Warnings"]),
                _truncate(track.raw_line, _MAX_COL_WIDTHS["Raw Line"]),
            )
        )

    widths = [
        max(len(headers[col_idx]), max(len(row[col_idx]) for row in rows))
        for col_idx in range(len(headers))
    ]

    header_line = " | ".join(headers[c].ljust(widths[c]) for c in range(len(headers)))
    divider_line = "-+-".join("-" * widths[c] for c in range(len(headers)))
    body_lines = [
        " | ".join(row[c].ljust(widths[c]) for c in range(len(headers)))
        for row in rows
    ]

    summary = f"\nParsed {len(tracks)} track(s) ({warning_count} with warnings)."
    return "\n".join([header_line, divider_line, *body_lines, summary])


def format_catalog_preview(results: Sequence[CatalogMatchResult]) -> str:
    """Render a plain-text aligned preview table for ``--catalog-preview`` inspection."""
    if not results:
        return "No tracks parsed from input."

    headers = ("#", "Tier", "Score", "Matched Artist", "Matched Title", "ISRC", "Src", "Flags / Fallback")
    rows: list[tuple[str, ...]] = []
    counts = {"High": 0, "Review": 0, "Unmatched": 0}

    for idx, res in enumerate(results, start=1):
        counts[res.confidence] += 1
        best = res.best
        if best is not None and res.confidence != "Unmatched":
            score_str = f"{best.score:.1f}"
            artist_str = best.artist
            title_str = best.title
            isrc_str = best.isrc or "-"
            src_str = best.source
            flags = list(best.penalties)
            if not best.preview_url:
                flags.append("no-preview")
            flags_str = ", ".join(flags) if flags else "-"
        else:
            score_str = f"{best.score:.1f}" if best is not None else "-"
            artist_str = f"[{res.parsed.artist or '?'}]"
            title_str = f"[{res.parsed.title or res.parsed.raw_line}]"
            isrc_str = "-"
            src_str = "-"
            flags_str = res.spotify_search_uri

        rows.append(
            (
                str(idx),
                res.confidence,
                score_str,
                _truncate(artist_str, _CATALOG_COL_WIDTHS["Matched Artist"]),
                _truncate(title_str, _CATALOG_COL_WIDTHS["Matched Title"]),
                _truncate(isrc_str, _CATALOG_COL_WIDTHS["ISRC"]),
                _truncate(src_str, _CATALOG_COL_WIDTHS["Src"]),
                _truncate(flags_str, _CATALOG_COL_WIDTHS["Flags / Fallback"]),
            )
        )

    widths = [
        max(len(headers[col_idx]), max(len(row[col_idx]) for row in rows))
        for col_idx in range(len(headers))
    ]
    header_line = " | ".join(headers[c].ljust(widths[c]) for c in range(len(headers)))
    divider_line = "-+-".join("-" * widths[c] for c in range(len(headers)))
    body_lines = [
        " | ".join(row[c].ljust(widths[c]) for c in range(len(headers)))
        for row in rows
    ]
    summary = (
        f"\nCatalog results: {counts['High']} High, {counts['Review']} Review, "
        f"{counts['Unmatched']} Unmatched ({len(results)} total)."
    )
    return "\n".join([header_line, divider_line, *body_lines, summary])


def collect_export_urls(
    resolved: Sequence[ResolvedTrack],
    *,
    strict: bool = False,
) -> list[str]:
    """Return canonical Spotify track URLs eligible for stdout/clipboard export."""
    urls: list[str] = []
    for item in resolved:
        if not item.spotify_url:
            continue
        if item.confidence == "High" or (not strict and item.confidence == "Review"):
            urls.append(item.spotify_url)
    return urls


def format_resolution_summary(
    resolved: Sequence[ResolvedTrack],
    *,
    strict: bool = False,
    copied_to_clipboard: bool = False,
) -> str:
    """Render a concise stderr summary of High / Review / Unmatched resolutions."""
    counts = {"High": 0, "Review": 0, "Unmatched": 0}
    sources: dict[str, int] = {}
    review_lines: list[str] = []
    unmatched_lines: list[str] = []

    for idx, item in enumerate(resolved, start=1):
        counts[item.confidence] += 1
        if item.resolution_source:
            sources[item.resolution_source] = sources.get(item.resolution_source, 0) + 1

        if item.confidence == "Review":
            cand = item.resolved_candidate
            matched_label = f"{cand.artist} - {cand.title}" if cand else item.parsed.raw_line.strip()
            flags = f" [{', '.join(cand.penalties)}]" if (cand and cand.penalties) else ""
            raw_hint = _truncate(item.parsed.raw_line.strip(), 46)
            url_hint = f" ({item.spotify_url})" if item.spotify_url else ""
            review_lines.append(f"  - [{idx}] {matched_label}{flags} <- {raw_hint}{url_hint}")
        elif item.confidence == "Unmatched":
            parsed = item.parsed
            query_label = (
                f"{parsed.artist} - {parsed.title}"
                if parsed.artist
                else (parsed.title or parsed.raw_line.strip())
            )
            unmatched_lines.append(
                f"  - [{idx}] {_truncate(query_label, 52)} -> {item.spotify_search_uri}"
            )

    export_urls = collect_export_urls(resolved, strict=strict)
    matched_count = counts["High"] + counts["Review"]
    source_parts = [
        f"{count} {name}"
        for name, count in sorted(sources.items())
    ]
    source_suffix = f"; sources: {', '.join(source_parts)}" if source_parts else ""

    lines: list[str] = [
        (
            f"Resolved {matched_count}/{len(resolved)} track(s): "
            f"{counts['High']} High, {counts['Review']} Review, {counts['Unmatched']} Unmatched "
            f"(exported {len(export_urls)} Spotify URL(s){source_suffix})."
        )
    ]

    if copied_to_clipboard:
        if export_urls:
            lines.append(
                f"Copied {len(export_urls)} Spotify track link(s) to clipboard — "
                "paste (⌘V) into a playlist in Spotify Desktop."
            )
        else:
            lines.append("No Spotify track links to copy; clipboard left unchanged.")

    if review_lines:
        heading = (
            "Review (excluded by --strict):"
            if strict
            else "Review (included — verify match):"
        )
        lines.append("")
        lines.append(heading)
        lines.extend(review_lines)

    if unmatched_lines:
        lines.append("")
        lines.append("Unmatched (excluded — open search URI in Spotify Desktop):")
        lines.extend(unmatched_lines)

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.parse_only and args.catalog_preview:
        print(
            "cratescrub: error: Cannot combine --parse-only with --catalog-preview.",
            file=sys.stderr,
        )
        return 2

    if args.cache_path is not None and args.no_cache:
        print(
            "cratescrub: error: Cannot combine --cache-path with --no-cache.",
            file=sys.stderr,
        )
        return 2

    if (args.parse_only or args.catalog_preview) and (args.copy or args.strict):
        print(
            "cratescrub: error: Cannot combine --copy or --strict with --parse-only or --catalog-preview.",
            file=sys.stderr,
        )
        return 2

    try:
        raw_text = load_input_text(
            input_file=args.input_file,
            use_clipboard=args.clipboard,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"cratescrub: error: {exc}", file=sys.stderr)
        return 2

    tracks = parse_tracklist(raw_text)
    if args.parse_only:
        print(format_parse_preview(tracks))
        return 0

    if args.catalog_preview:
        results = search_catalog(tracks)
        print(format_catalog_preview(results))
        return 0

    if not tracks:
        print("No tracks parsed from input.", file=sys.stderr)
        return 0

    effective_cache_path: Path | None
    if args.no_cache:
        effective_cache_path = None
    elif args.cache_path is not None:
        effective_cache_path = args.cache_path.expanduser()
    else:
        effective_cache_path = default_cache_path()

    catalog_results = search_catalog(tracks)
    resolved = resolve_tracks(catalog_results, cache_path=effective_cache_path)
    export_urls = collect_export_urls(resolved, strict=args.strict)

    if export_urls:
        payload = "\n".join(export_urls)
        print(payload)
    else:
        payload = ""

    if args.copy and export_urls:
        try:
            write_clipboard_text(payload)
        except RuntimeError as exc:
            print(f"cratescrub: error: {exc}", file=sys.stderr)
            return 2

    summary = format_resolution_summary(
        resolved,
        strict=args.strict,
        copied_to_clipboard=args.copy,
    )
    print(summary, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
