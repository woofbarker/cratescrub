"""Deterministic messy-text tracklist parser (DS-03).

Turns arbitrary pasted tracklists — LLM markdown lists with commentary,
Artist - Title / Artist — "Title" / "Title" — Artist / "Title" by Artist lines,
numbered Discogs/RYM lists with durations and years, and markdown/TSV tables —
into structured ``ParsedTrack`` records while preserving explicit version
qualifiers for downstream studio-original ranking (DS-04).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

# Canonical qualifier tags recognized by downstream studio-original ranking (DS-04).
KNOWN_VERSION_QUALIFIERS: frozenset[str] = frozenset(
    {
        "remix",
        "live",
        "vip",
        "acoustic",
        "demo",
        "instrumental",
        "karaoke",
        "tribute",
        "sped up",
        "slowed",
        "commentary",
        "dub",
        "edit",
        "extended",
    }
)

# Patterns that unambiguously indicate a version qualifier anywhere inside the
# parsed track core (even outside parentheses).
_UNAMBIGUOUS_QUALIFIER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("remix", re.compile(r"\b(?:re-?mix|rmx|rework|bootleg)\b", re.IGNORECASE)),
    ("karaoke", re.compile(r"\bkaraoke\b", re.IGNORECASE)),
    (
        "tribute",
        re.compile(
            r"\b(?:tribute\s+to|originally\s+performed\s+by|made\s+famous\s+by)\b",
            re.IGNORECASE,
        ),
    ),
    ("sped up", re.compile(r"\bsped[\s-]+up\b", re.IGNORECASE)),
    ("slowed", re.compile(r"\bslowed(?:\s*(?:\+|and|&)\s*reverb)?\b", re.IGNORECASE)),
    (
        "live",
        re.compile(
            r"\b(?:live\s+(?:at|from|in|on|version|session|recording)|mtv\s+unplugged)\b",
            re.IGNORECASE,
        ),
    ),
    ("acoustic", re.compile(r"\bacoustic\s+(?:version|mix|session)\b", re.IGNORECASE)),
    ("demo", re.compile(r"\bdemo\s+(?:version|tape|recording)\b", re.IGNORECASE)),
    (
        "instrumental",
        re.compile(r"\binstrumental\s+(?:version|mix|edit)\b", re.IGNORECASE),
    ),
    ("vip", re.compile(r"\bvip\s+(?:mix|edit|version|dub)\b", re.IGNORECASE)),
    ("edit", re.compile(r"\bradio\s+edit\b", re.IGNORECASE)),
    ("extended", re.compile(r"\bextended\s+(?:mix|version|edit|club\s+mix)\b", re.IGNORECASE)),
    ("dub", re.compile(r"\bdub\s+(?:mix|version)\b", re.IGNORECASE)),
)

# Patterns evaluated inside (...) / [...] qualifier groups or trailing `- <suffix>`
# title tags so words like "Live" in "Oasis - Live Forever" do not false-trigger.
_CONTEXTUAL_QUALIFIER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("remix", re.compile(r"\b(?:re-?mix|rmx|rework|bootleg)\b", re.IGNORECASE)),
    ("live", re.compile(r"\b(?:live|unplugged)\b", re.IGNORECASE)),
    ("vip", re.compile(r"\bvip\b", re.IGNORECASE)),
    ("acoustic", re.compile(r"\bacoustic\b", re.IGNORECASE)),
    ("demo", re.compile(r"\bdemo\b", re.IGNORECASE)),
    ("instrumental", re.compile(r"\binstrumental\b", re.IGNORECASE)),
    ("karaoke", re.compile(r"\bkaraoke\b", re.IGNORECASE)),
    ("tribute", re.compile(r"\btribute\b", re.IGNORECASE)),
    ("sped up", re.compile(r"\bsped[\s-]+up\b", re.IGNORECASE)),
    ("slowed", re.compile(r"\bslowed\b", re.IGNORECASE)),
    ("commentary", re.compile(r"\bcommentary\b", re.IGNORECASE)),
    ("dub", re.compile(r"\bdub\b", re.IGNORECASE)),
    ("edit", re.compile(r"\bedit\b", re.IGNORECASE)),
    ("extended", re.compile(r"\bextended\b", re.IGNORECASE)),
)

# Suffixes after a secondary ` - ` that belong to the track title rather than prose commentary.
_TITLE_SUFFIX_RE = re.compile(
    r"^(?:"
    r"(?:.*?\b(?:re-?mix|rmx|rework|bootleg|vip|dub|edit|remaster(?:ed)?|version|mix)\b.*)"
    r"|(?:live(?:\b|\s+.*)|unplugged(?:\b|\s+.*)|acoustic(?:\b|\s+.*)|demo(?:\b|\s+.*)|instrumental(?:\b|\s+.*))"
    r"|(?:karaoke(?:\b|\s+.*)|tribute(?:\b|\s+.*)|sped[\s-]+up(?:\b|\s+.*)|slowed(?:\b|\s+.*))"
    r"|(?:(?:pt|pts|part|parts|act|vol|chapter)\.?\s*[\dIVXivx\-–]+.*)"
    r"|(?:(?:19|20)\d{2}\s+remaster(?:ed)?.*|remaster(?:ed)?\s+(?:19|20)\d{2}.*)"
    r"|(?:feat\.?|ft\.?)\s+.+"
    r")$",
    re.IGNORECASE,
)

_MARKDOWN_LINK_RE = re.compile(
    r"\[([^\]]+)\]\(\s*(?:https?://|www\.|spotify:|/)[^)]*\)",
    re.IGNORECASE,
)
_ANGLE_URL_RE = re.compile(r"<https?://[^>]+>", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^\s*```")
_HR_RE = re.compile(r"^\s*(?:-\s*-\s*-[-*\s]*|\*\s*\*\s*\*[-*\s]*|_\s*_\s*_[-_\s]*)$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.*)$")
_PIPE_ALIGN_CELL_RE = re.compile(r"^:?-{2,}:?$")

# Leading list bullets / numbering: `1.`, `01)`, `(2)`, `[03]`, `-`, `*`, `•`, `>`
_LIST_MARKER_RE = re.compile(
    r"^(?:>\s*)?(?:"
    r"(?:[-*•‣◦+])\s+"
    r"|(?:\d{1,3}[.)])\s+"
    r"|(?:\(\d{1,3}\)|\[\d{1,3}\])\s+"
    r"|(?:#\d{1,3})\s+"
    r")"
)
# Leading track index followed by separator AND another separator later: `01 - Artist - Title`, `A1 - Artist - Title`
_NUMBERED_DASH_PREFIX_RE = re.compile(
    r"^(?:\d{1,2}|[A-Da-d]\d)\s+(?:[-–—])\s+(?=.+\s+[-–—]\s+.+)"
)
# Vinyl index with punctuation: `A1. Artist - Title`, `B2) Artist - Title`
_VINYL_PREFIX_RE = re.compile(r"^[A-Da-d]\d[.)]\s+")
# Leading mix/YouTube timestamp (`00:00 `, `[03:58] `, `1:04:12 - `) stripped only when
# the remainder still contains a full artist/title structure (protecting band `2:54 - Scarlet`).
_LEADING_TIMESTAMP_RE = re.compile(
    r"^(?:[\(\[]?\d{1,2}:\d{2}(?::\d{2})?[\)\]]?)(?:\s+[-–—]\s+|\s+)"
)
_UNICODE_DASH_TRANSLATION = str.maketrans({"‒": "–", "−": "-", "―": "—"})

# Zero-padded bare track index before a track with separator: `01 Aphex Twin - Xtal`
_ZERO_PADDED_INDEX_RE = re.compile(r"^0\d\s+(?=.+\s+[-–—]\s+.+)")

# Durations: `[3:45]`, `(04:12)`, `(1:02:30)`, or trailing bare `3:45`
_BRACKETED_DURATION_RE = re.compile(
    r"[\(\[]\s*\d{1,2}:\d{2}(?::\d{2})?\s*[\)\]]"
)
_TRAILING_BARE_DURATION_RE = re.compile(r"\s+\d{1,2}:\d{2}(?::\d{2})?\s*$")

# Release years in parens/brackets: `(2007)`, `[1998]`, `(released 2007)`
_BRACKETED_YEAR_RE = re.compile(
    r"[\(\[]\s*(?:released\s+|c\.\s*)?(?:19|20)\d{2}\s*[\)\]]",
    re.IGNORECASE,
)

_PAREN_OR_BRACKET_GROUP_RE = re.compile(r"[\(\[]([^\)\]]+)[\)\]]")
_SPACED_DASH_RE = re.compile(r"\s+(-{1,3}|[–—])\s+")

# YouTube / browser-tab / video-upload noise stripped from titles.
_TRAILING_PLATFORM_SUFFIX_RE = re.compile(
    r"\s+(?:-{1,3}|[–—|])\s*(?:"
    r"youtube(?:\s+music)?|spotify|soundcloud|bandcamp|apple\s+music"
    r"|official\s+(?:music\s+|lyric\s+)?video|official\s+audio|official\s+visualizer"
    r"|music\s+video|lyric\s+video|visualizer"
    r")\s*$",
    re.IGNORECASE,
)
_BRACKETED_VIDEO_NOISE_RE = re.compile(
    r"[\(\[]\s*(?:"
    r"official\s+(?:music\s+|lyric\s+|hd\s+|4k\s+)?(?:video|audio|visualizer|lyrics?)"
    r"|(?:music|lyric)\s+video"
    r"|visualizer|full\s+hd|hd|hq|4k|mv|m/v"
    r"|(?:with\s+)?lyrics?"
    r"|audio(?:\s+only)?"
    r")\s*[\)\]]",
    re.IGNORECASE,
)

# Trailing conversational parenthetical aside on a track (e.g. `(saw them live, insane)`).
_CONVERSATIONAL_PAREN_ASIDE_RE = re.compile(
    r"\s*\(([^()]+)\)\s*$"
)
_ASIDE_PHRASE_RE = re.compile(
    r"(?:"
    r"\b(?:saw|seen)\s+(?:them|him|her|this|it)\b"
    r"|\bheard\s+(?:this|it|them)\b"
    r"|\bmy\s+fav(?:ou?rite)?\b"
    r"|\btrust\s+me\b"
    r"|\bwait\s+for\s+the\b"
    r"|\breminds\s+me\s+of\b"
    r"|\bgoes\s+(?:so\s+)?hard\b"
    r"|\b(?:absolute|total|certified|pure)\s+(?:banger|heater|classic|filth)\b"
    r"|\bsuch\s+a\s+(?:banger|vibe|tune|classic)\b"
    r"|\b(?:insane|unreal|crazy|goated|underrated|filthy)\b.*,"
    r"|,\s*(?:insane|unreal|crazy|amazing|incredible|wild|sick|banger|goated|so\s+good)\b"
    r")",
    re.IGNORECASE,
)

_CONVERSATIONAL_PREFIX_RE = re.compile(
    r"^(?:"
    r"sure[!,. ]|certainly[!,. ]|of course[!,. ]|absolutely[!,. ]"
    r"|here(?:'s|\s+is|\s+are)\b"
    r"|i(?:'ve|\s+have)\s+(?:put\s+together|compiled|curated|selected|listed)\b"
    r"|let\s+me\s+know\b|hope\s+(?:this|you)\b|feel\s+free\s+to\b"
    r"|enjoy\s+(?:the|this|these|listening)\b"
    r"|would\s+you\s+like\b|want\s+me\s+to\b"
    r"|these\s+(?:tracks|songs|cuts)\b|this\s+(?:playlist|list|mix)\b"
    r"|note:\s|tip:\s|disclaimer:\s"
    r")",
    re.IGNORECASE,
)

# Prose indicators for distinguishing `Artist - Title - <prose commentary>` from subtitles.
_PROSE_START_RE = re.compile(
    r"^(?:a|an|the|this|that|one|defining|iconic|classic|essential|legendary|moody|dark|"
    r"warm|deep|heavy| lush|great|amazing|incredible|stunning|beautiful|haunting|hypnotic|"
    r"driving|soaring|infectious|timeless|seminal|landmark|standout|highlight|from|off|"
    r"released|produced|written|recorded|known|famous|widely|pure|peak|perfect|gorgeous)\b",
    re.IGNORECASE,
)

_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("“", "”"),
    ('"', "”"),
    ("“", '"'),
    ("'", "'"),
    ("‘", "’"),
    ("'", "’"),
    ("‘", "'"),
)

# Table header classification keywords.
_INDEX_HEADERS = {"#", "no", "no.", "num", "number", "idx", "index", "pos", "position"}
_ARTIST_HEADERS = {"artist", "artists", "performer", "band", "act", "creator", "musician"}
_TITLE_HEADERS = {"title", "track", "song", "track title", "song title", "track name", "song name", "name"}
_META_HEADERS = {
    "album",
    "release",
    "label",
    "year",
    "date",
    "released",
    "duration",
    "length",
    "time",
    "bpm",
    "key",
    "genre",
    "style",
    "notes",
    "note",
    "comment",
    "comments",
    "commentary",
    "description",
    "vibe",
    "why",
    "mood",
}
_ALL_KNOWN_HEADERS = _INDEX_HEADERS | _ARTIST_HEADERS | _TITLE_HEADERS | _META_HEADERS


@dataclass(frozen=True, slots=True)
class ParsedTrack:
    """Normalized representation of a single parsed track row."""

    raw_line: str
    artist: str
    title: str
    requested_qualifiers: frozenset[str] = field(default_factory=frozenset)
    warnings: tuple[str, ...] = ()


def parse_tracklist(text: str) -> list[ParsedTrack]:
    """Parse an arbitrary pasted multi-line tracklist into ``ParsedTrack`` items."""
    if not text or not text.strip():
        return []

    lines = text.splitlines()
    results: list[ParsedTrack] = []

    pipe_col_map: dict[str, int] | None = None
    tsv_col_map: dict[str, int] | None = None

    i = 0
    n = len(lines)
    while i < n:
        raw_line = lines[i]
        stripped = raw_line.strip()

        if not stripped:
            pipe_col_map = None
            tsv_col_map = None
            i += 1
            continue

        if _CODE_FENCE_RE.match(stripped) or _HR_RE.match(stripped):
            i += 1
            continue

        # 1. Markdown pipe tables
        if _looks_like_pipe_row(stripped):
            cells = _split_pipe_cells(stripped)
            if _is_pipe_alignment_row(cells):
                i += 1
                continue

            next_is_align = (
                i + 1 < n
                and _looks_like_pipe_row(lines[i + 1].strip())
                and _is_pipe_alignment_row(_split_pipe_cells(lines[i + 1].strip()))
            )
            detected_map = _detect_header_map(cells, require_multi=not next_is_align)
            if detected_map is not None and (next_is_align or pipe_col_map is None):
                pipe_col_map = detected_map
                i += 1
                continue

            parsed = _parse_tabular_cells(raw_line, cells, pipe_col_map)
            if parsed is not None:
                results.append(parsed)
            i += 1
            continue
        else:
            pipe_col_map = None

        # 2. Tab-separated (TSV / spreadsheet) rows
        if "\t" in stripped:
            cells = [c.strip() for c in stripped.split("\t")]
            if sum(1 for c in cells if c) >= 2:
                detected_map = _detect_header_map(cells, require_multi=True)
                if detected_map is not None and tsv_col_map is None:
                    tsv_col_map = detected_map
                    i += 1
                    continue

                parsed = _parse_tabular_cells(raw_line, cells, tsv_col_map)
                if parsed is not None:
                    results.append(parsed)
                i += 1
                continue
        else:
            tsv_col_map = None

        # 3. Standard / messy single-line parsing
        parsed_line = parse_track_line(raw_line)
        if parsed_line is not None:
            results.append(parsed_line)
        i += 1

    return results


def parse_track_line(raw_line: str) -> ParsedTrack | None:
    """Parse a single non-tabular line. Returns ``None`` for pure noise/framing lines."""
    stripped = raw_line.strip()
    if not stripped:
        return None

    if _CODE_FENCE_RE.match(stripped) or _HR_RE.match(stripped):
        return None

    heading_match = _HEADING_RE.match(stripped)
    if heading_match:
        heading_body = heading_match.group(1).strip()
        # Keep headings only if they clearly wrap a numbered track item like `### 1. Artist - Title`
        if not (_LIST_MARKER_RE.match(heading_body) and _has_track_structure(heading_body)):
            return None
        stripped = heading_body

    working = stripped.translate(_UNICODE_DASH_TRANSLATION)
    working = _MARKDOWN_LINK_RE.sub(r"\1", working)
    working = _ANGLE_URL_RE.sub("", working).strip()

    had_list_marker = False
    while True:
        m = _LIST_MARKER_RE.match(working)
        if m:
            had_list_marker = True
            working = working[m.end() :].strip()
            continue
        m_vinyl = _VINYL_PREFIX_RE.match(working)
        if m_vinyl:
            had_list_marker = True
            working = working[m_vinyl.end() :].strip()
            continue
        break

    for prefix_re in (_NUMBERED_DASH_PREFIX_RE, _ZERO_PADDED_INDEX_RE):
        m_num = prefix_re.match(working)
        if m_num:
            had_list_marker = True
            working = working[m_num.end() :].strip()

    m_ts = _LEADING_TIMESTAMP_RE.match(working)
    if m_ts:
        after_ts = working[m_ts.end() :].strip()
        if _has_track_structure(after_ts):
            had_list_marker = True
            working = after_ts

    if not working:
        return None

    if not had_list_marker and _is_conversational_noise(working):
        return None

    # Pre-split bold-wrapped full track cores before stripping `**` so trailing
    # `: commentary` or `— commentary` outside `**Artist - Title**` is cleanly isolated.
    working = _strip_post_bold_commentary(working)

    # Convert `**Title** by Artist ...` (bold title + unbolded `by`) into quoted form
    # before stripping `**` so trailing ` — commentary` won't swallow `by Artist`.
    working = _protect_bold_title_by_artist(working)

    # Remove inline markdown bold/italic wrappers (`**`, `__`, `*`) while preserving quotes.
    working = _strip_markdown_emphasis(working)

    # Strip trailing prose commentary after `"Title" by Artist` or multi-dash expressions.
    artist, title, warnings = _split_artist_and_title(working)

    # Clean metadata noise (durations, release years) from artist & title while keeping non-empty titles.
    artist = _clean_artist_field(artist)
    title = _clean_title_field(title)

    # Extract version qualifiers from the cleaned title (never from artist name or stripped commentary).
    qualifiers = extract_qualifiers(title)

    if not artist and not title:
        return None

    return ParsedTrack(
        raw_line=raw_line,
        artist=artist,
        title=title,
        requested_qualifiers=qualifiers,
        warnings=tuple(warnings),
    )


def extract_qualifiers(title: str) -> frozenset[str]:
    """Detect explicitly requested version qualifiers from a cleaned track title."""
    found: set[str] = set()

    for tag, pattern in _UNAMBIGUOUS_QUALIFIER_PATTERNS:
        if pattern.search(title):
            found.add(tag)

    # Check inside (...) and [...] groups, ignoring "Original Mix".
    for group_match in _PAREN_OR_BRACKET_GROUP_RE.finditer(title):
        inner = group_match.group(1).strip()
        if re.fullmatch(r"original\s+(?:mix|version)", inner, flags=re.IGNORECASE):
            continue
        for tag, pattern in _CONTEXTUAL_QUALIFIER_PATTERNS:
            if pattern.search(inner):
                found.add(tag)

    # Check trailing `- <qualifier suffix>` on titles (e.g. `About a Girl - Live`, `Slasherr - VIP`).
    dash_parts = _SPACED_DASH_RE.split(title)
    if len(dash_parts) >= 3:
        tail = dash_parts[-1].strip()
        if not re.fullmatch(r"original\s+(?:mix|version)", tail, flags=re.IGNORECASE):
            if _is_valid_title_suffix(tail):
                for tag, pattern in _CONTEXTUAL_QUALIFIER_PATTERNS:
                    if pattern.search(tail):
                        found.add(tag)

    return frozenset(found)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _has_track_structure(text: str) -> bool:
    if _SPACED_DASH_RE.search(text):
        return True
    if re.search(r"\s+\|\s+", text):
        return True
    if re.search(r'["“\'‘].+?["”\'’]\s+by\s+\S', text, re.IGNORECASE):
        return True
    return False


def _is_conversational_noise(text: str) -> bool:
    if _has_track_structure(text):
        return False
    # Unquoted `Title by Artist` check: allow short `<Title> by <Artist>` lines that aren't prose sentences.
    has_by = bool(re.search(r"\bby\s+[A-Z0-9]", text))
    if _CONVERSATIONAL_PREFIX_RE.match(text):
        return True
    if text.endswith((":", "?", "!")) and not has_by:
        return True
    if text.endswith(":"):
        return True
    words = text.split()
    if len(words) >= 9 and text.endswith(".") and not has_by:
        return True
    if len(words) >= 12 and not has_by:
        return True
    return False


def _is_valid_title_suffix(candidate: str) -> bool:
    """Return True if ``candidate`` is a track version/part suffix rather than prose commentary."""
    s = candidate.strip()
    if not s:
        return False
    # Sentences ending in `.` or `!` (other than `Pt.`/`Vol.`/`feat.`) are prose commentary.
    if s.endswith((".", "!")) and not re.search(
        r"\b(?:pt|pts|vol|feat|ft)\.$", s, re.IGNORECASE
    ):
        return False
    if _PROSE_START_RE.match(s):
        return False
    return bool(_TITLE_SUFFIX_RE.match(s))


def _strip_post_bold_commentary(text: str) -> str:
    """Handle `**Artist - Title** (2007) — Blurb` and `**Artist - Title**: Blurb`."""
    m = re.match(r"^\*\*(.+?)\*\*(.*)$", text)
    if not m:
        return text

    bold_core = m.group(1).strip()
    rest = m.group(2)

    # Only isolate bold_core as the complete track when it already holds both sides
    # (spaced dash or quoted `"Title" by Artist`), so `**Guided by Voices** - Song` is untouched.
    if not _has_track_structure(bold_core):
        return text

    # Preserve leading parenthetical/bracketed qualifiers or years right after `**`
    # (e.g. `**Artist - Title** (Four Tet Remix) (2009) — Blurb`), then cut commentary.
    kept_affixes: list[str] = []
    pos = 0
    while pos < len(rest):
        ws_match = re.match(r"\s*", rest[pos:])
        pos += ws_match.end() if ws_match else 0
        if pos >= len(rest):
            break
        grp_match = re.match(r"[\(\[][^\)\]]+[\)\]]", rest[pos:])
        if grp_match:
            kept_affixes.append(grp_match.group(0))
            pos += grp_match.end()
            continue
        break

    remainder = rest[pos:].strip()
    if not remainder:
        suffix = f" {' '.join(kept_affixes)}" if kept_affixes else ""
        return f"{bold_core}{suffix}"

    # If remainder starts with `:`, `—`, `–`, `-`, strip unless it's a hyphenated title version suffix.
    sep_match = re.match(r"^(:|[-–—])\s*(.+)$", remainder)
    if sep_match:
        sep_char = sep_match.group(1)
        candidate_tail = sep_match.group(2).strip()
        if sep_char == "-" and _is_valid_title_suffix(candidate_tail):
            kept_affixes.append(f"- {candidate_tail}")
        suffix = f" {' '.join(kept_affixes)}" if kept_affixes else ""
        return f"{bold_core}{suffix}"

    return text


def _protect_bold_title_by_artist(text: str) -> str:
    """Normalize `**Title** [(Qualifier)] by Artist ...` before stripping `**`."""
    m = re.match(
        r"^\*\*([^*]+?)\*\*((?:\s*[\(\[][^\)\]]+[\)\]])*)\s+by\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return text
    title_part = m.group(1).strip()
    affixes = m.group(2)
    rest = m.group(3)
    if _is_wrapped_in_quotes(title_part):
        return f"{title_part}{affixes} by {rest}"
    return f'"{title_part}"{affixes} by {rest}'


def _strip_markdown_emphasis(text: str) -> str:
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    out = re.sub(r"__(.+?)__", r"\1", out)
    # Strip single `*italic*` pairs when not surrounded by spaces (avoid multiplication/wildcards).
    out = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\1", out)
    return out.strip()


def _split_artist_and_title(text: str) -> tuple[str, str, list[str]]:
    warnings: list[str] = []
    cleaned = _TRAILING_PLATFORM_SUFFIX_RE.sub("", text.strip()).strip()

    # 1. Explicit quoted `"Title" [(Qualifier)] by Artist` at start of line
    quoted_by = re.match(
        r'^(["“\'‘].+?["”\'’])((?:\s*[\(\[][^\)\]]+[\)\]])*)\s+by\s+(.+)$',
        cleaned,
        flags=re.IGNORECASE,
    )
    if quoted_by and _is_wrapped_in_quotes(quoted_by.group(1).strip()):
        raw_title = _strip_wrapping_quotes(quoted_by.group(1).strip())
        inline_affixes = quoted_by.group(2).strip()
        if inline_affixes:
            raw_title = f"{raw_title} {inline_affixes}"
        raw_artist, extra_suffix = _strip_trailing_blurb_from_tail(quoted_by.group(3).strip())
        if extra_suffix:
            raw_title = f"{raw_title} ({extra_suffix})"
        return raw_artist, raw_title, warnings

    # 2. Spaced dash separators (` - `, ` – `, ` — `)
    segments = _split_outside_parens(cleaned)
    if len(segments) >= 2:
        first_chunk, first_sep, rest_segments = segments[0], segments[1], segments[2:]
        # Build list of (sep, chunk) pairs
        pairs: list[tuple[str, str]] = []
        idx = 0
        pairs.append((first_sep, rest_segments[0]))
        idx = 1
        while idx + 1 < len(rest_segments):
            pairs.append((rest_segments[idx], rest_segments[idx + 1]))
            idx += 2

        left = first_chunk.strip()
        right = pairs[0][1].strip()

        # Evaluate any 2nd+ dash segments: keep title suffixes (Remix/Live/Pts), drop prose blurbs.
        for sep, tail in pairs[1:]:
            tail_clean = tail.strip()
            if not tail_clean:
                continue
            if _is_commentary_segment(left_title=right, sep=sep, tail=tail_clean):
                break
            right = f"{right} - {tail_clean}"

        # Also check for `: <long prose blurb>` attached to right side
        right = _strip_colon_commentary(right)

        # Detect `"Title" — Artist` vs `Artist — "Title"` vs `Artist - Title`
        left_for_quote_check = _strip_trailing_metadata_tokens(left)
        right_for_quote_check = _strip_trailing_metadata_tokens(right)
        left_quoted = _is_wrapped_in_quotes(left_for_quote_check)
        right_quoted = _is_wrapped_in_quotes(right_for_quote_check)

        if left_quoted and not right_quoted:
            title = _strip_wrapping_quotes(left_for_quote_check)
            # Preserve any trailing qualifiers/parens that were after the closing quote on left
            left_rem = left[len(left_for_quote_check) :].strip()
            if left_rem:
                title = f"{title} {left_rem}"
            artist = right
            return artist, title, warnings

        artist = _strip_wrapping_quotes(left) if (left_quoted and right_quoted) else left
        title = _unwind_quoted_title_with_affixes(right)
        return artist, title, warnings

    # 3. Unquoted `Title by Artist` (no spaced dash present) — split on LAST ` by `
    by_matches = list(re.finditer(r"\s+by\s+", cleaned, flags=re.IGNORECASE))
    if by_matches:
        last_by = by_matches[-1]
        raw_title = cleaned[: last_by.start()].strip()
        raw_artist_and_rest = cleaned[last_by.end() :].strip()
        raw_artist_and_rest = _strip_colon_commentary(raw_artist_and_rest)
        if raw_title and raw_artist_and_rest:
            return raw_artist_and_rest, _unwind_quoted_title_with_affixes(raw_title), warnings

    # 4. Single spaced pipe separator (`Artist | Title`, e.g. `Deathpact | FORM`)
    if cleaned.count("|") == 1:
        pipe_left, pipe_right = (part.strip() for part in cleaned.split("|", 1))
        if pipe_left and pipe_right:
            return pipe_left, _unwind_quoted_title_with_affixes(pipe_right), warnings

    # 5. Colon separator (`Artist: Title`, e.g. `Convolk: lonewolf`) when right side isn't prose
    colon_match = re.match(r"^([^:]{2,45}):\s+(.+)$", cleaned)
    if colon_match:
        c_left = colon_match.group(1).strip()
        c_right = colon_match.group(2).strip()
        if (
            c_left
            and c_right
            and len(c_right.split()) <= 8
            and not c_right.endswith((".", "!"))
            and not _PROSE_START_RE.match(c_right)
        ):
            return c_left, _unwind_quoted_title_with_affixes(c_right), warnings

    # 6. Tight single-hyphen fallback (`Artist-Title`, e.g. `Gesaffelstein-Pursuit`)
    tight_split = _try_tight_hyphen_split(cleaned)
    if tight_split is not None:
        return tight_split[0], _unwind_quoted_title_with_affixes(tight_split[1]), warnings

    # 7. Fallback: unsplit single-field track row
    warnings.append("Could not split artist and title")
    return "", _unwind_quoted_title_with_affixes(cleaned), warnings


def _split_outside_parens(text: str) -> list[str]:
    """Split ``text`` on spaced dashes (` - `, ` – `, ` — `) only at top level (outside parens/brackets/quotes)."""
    parts: list[str] = []
    paren_depth = 0
    bracket_depth = 0
    in_double_quote = False
    last_idx = 0
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch == '"' and not in_double_quote:
            # Only enter quote mode if there is a closing `"` ahead
            if '"' in text[i + 1 :]:
                in_double_quote = True
        elif ch == '"' and in_double_quote:
            in_double_quote = False
        elif not in_double_quote:
            if ch == "(":
                paren_depth += 1
            elif ch == ")" and paren_depth > 0:
                paren_depth -= 1
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]" and bracket_depth > 0:
                bracket_depth -= 1

        if paren_depth == 0 and bracket_depth == 0 and not in_double_quote:
            m = re.match(r"\s+(-{1,3}|[–—])\s+", text[i:])
            if m:
                parts.append(text[last_idx:i])
                parts.append(m.group(1))
                i += m.end()
                last_idx = i
                continue
        i += 1

    parts.append(text[last_idx:])
    if len(parts) >= 3:
        return parts

    # Closed em-dash fallback (`Artist—"Title"` or `"Title"—Artist`) when no spaced dash exists.
    if "—" in text:
        em_parts = _split_closed_em_dash(text)
        if len(em_parts) >= 3:
            return em_parts

    return [text]


def _split_closed_em_dash(text: str) -> list[str]:
    parts: list[str] = []
    paren_depth = 0
    bracket_depth = 0
    in_double_quote = False
    last_idx = 0
    for i, ch in enumerate(text):
        if ch == '"' and not in_double_quote and '"' in text[i + 1 :]:
            in_double_quote = True
        elif ch == '"' and in_double_quote:
            in_double_quote = False
        elif not in_double_quote:
            if ch == "(":
                paren_depth += 1
            elif ch == ")" and paren_depth > 0:
                paren_depth -= 1
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]" and bracket_depth > 0:
                bracket_depth -= 1
            elif ch == "—" and paren_depth == 0 and bracket_depth == 0:
                parts.append(text[last_idx:i])
                parts.append("—")
                last_idx = i + 1
    parts.append(text[last_idx:])
    return parts


def _is_commentary_segment(left_title: str, sep: str, tail: str) -> bool:
    """Decide whether a secondary dash segment ``tail`` is prose commentary vs a song title suffix."""
    # Em-dash after an already complete Artist + Title is overwhelmingly commentary.
    if sep == "—":
        return True

    # Strip trailing year/duration from tail before checking if it is a version qualifier
    tail_core = _BRACKETED_DURATION_RE.sub("", tail)
    tail_core = _BRACKETED_YEAR_RE.sub("", tail_core).strip()
    if _is_valid_title_suffix(tail_core):
        return False

    # If the preceding title segment already ended with a year `(2007)`, duration `[3:45]`, or closing quote.
    if re.search(r'(?:[\)\]]|["”\'’])\s*$', left_title):
        return True

    words = tail_core.strip(" .").split()
    if len(words) >= 4:
        return True
    if tail.endswith((".", "!")) and not re.search(r"\b(?:pt|pts|vol|feat|ft)\.$", tail, re.IGNORECASE):
        return True
    if _PROSE_START_RE.match(tail_core):
        return True
    if "/" in tail_core and len(words) >= 2:
        return True

    return False


def _strip_trailing_blurb_from_tail(artist_tail: str) -> tuple[str, str]:
    """Strip trailing commentary or extract trailing qualifier after `"Title" by Artist ...`."""
    segments = _split_outside_parens(artist_tail)
    extra_qualifier = ""
    core = segments[0].strip()
    if len(segments) >= 3:
        sep = segments[1]
        candidate = segments[2].strip()
        cand_core = _BRACKETED_YEAR_RE.sub("", _BRACKETED_DURATION_RE.sub("", candidate)).strip()
        if sep != "—" and _is_valid_title_suffix(cand_core):
            extra_qualifier = cand_core
    core = _strip_colon_commentary(core)
    return core, extra_qualifier


def _strip_colon_commentary(text: str) -> str:
    """Strip `: <prose explanation>` when colon introduces commentary rather than a subtitle."""
    m = re.search(r":\s+(.+)$", text)
    if not m:
        return text
    after = m.group(1).strip()
    if (
        len(after.split()) >= 4
        or _PROSE_START_RE.match(after)
        or (after.endswith((".", "!")) and len(after.split()) >= 2)
    ):
        return text[: m.start()].strip()
    return text


def _strip_trailing_metadata_tokens(text: str) -> str:
    """Temporarily strip trailing `[3:45]` / `(2007)` tokens to inspect quote wrapping."""
    cur = text.strip()
    while True:
        updated = re.sub(
            r"\s*(?:[\(\[]\s*\d{1,2}:\d{2}(?::\d{2})?\s*[\)\]]|[\(\[]\s*(?:released\s+|c\.\s*)?(?:19|20)\d{2}\s*[\)\]])\s*$",
            "",
            cur,
            flags=re.IGNORECASE,
        )
        updated = _TRAILING_BARE_DURATION_RE.sub("", updated).strip()
        if updated == cur:
            break
        cur = updated
    return cur


def _is_wrapped_in_quotes(text: str) -> bool:
    if len(text) < 2:
        return False
    for open_q, close_q in _QUOTE_PAIRS:
        if text.startswith(open_q) and text.endswith(close_q):
            inner = text[len(open_q) : len(text) - len(close_q)]
            # Ensure we aren't matching two separate quoted tokens like `"A" and "B"`
            if open_q == '"' and '"' in inner:
                return False
            return True
    return False


def _strip_wrapping_quotes(text: str) -> str:
    cur = text.strip()
    if _is_wrapped_in_quotes(cur):
        return cur[1:-1].strip()
    return cur


def _unwind_quoted_title_with_affixes(raw_title: str) -> str:
    """Unwrap `"Archangel" (Four Tet Remix) (2009)` -> `Archangel (Four Tet Remix) (2009)`."""
    cur = raw_title.strip()
    if _is_wrapped_in_quotes(cur):
        return _strip_wrapping_quotes(cur)

    for open_q, close_q in _QUOTE_PAIRS:
        if cur.startswith(open_q):
            end_idx = cur.find(close_q, len(open_q))
            if end_idx != -1:
                inner = cur[len(open_q) : end_idx].strip()
                rest = cur[end_idx + len(close_q) :].strip()
                # Only unwrap when remainder is empty or parenthetical/bracketed/duration metadata
                if not rest or rest.startswith(("(", "[")) or re.match(r"^\d{1,2}:\d{2}$", rest):
                    return f"{inner} {rest}".strip()
    return cur


def _clean_artist_field(artist: str) -> str:
    if not artist:
        return ""
    cur = _strip_markdown_emphasis(artist)
    cur = _BRACKETED_DURATION_RE.sub("", cur)
    cur = _BRACKETED_YEAR_RE.sub("", cur)
    cur = _TRAILING_BARE_DURATION_RE.sub("", cur)
    cur = re.sub(r"\s+", " ", cur).strip()
    return cur


_HYPHENATED_PREFIX_TOKENS = {
    "alt",
    "jay",
    "sub",
    "pre",
    "post",
    "anti",
    "non",
    "neo",
    "pro",
    "semi",
    "mid",
    "hip",
    "trip",
    "electro",
    "synth",
    "nu",
    "lo",
    "hi",
    "sci",
}


def _try_tight_hyphen_split(text: str) -> tuple[str, str] | None:
    """Split tight `Artist-Title` (`Gesaffelstein-Pursuit`) while avoiding hyphenated names."""
    if text.count("-") != 1:
        return None
    left, right = text.split("-", 1)
    left_s = left.strip()
    right_s = right.strip()
    if not left_s or not right_s:
        return None
    # Require >= 3 alphabetic chars immediately flanking `-` (guards `Jay-Z`, `Alt-J`, `blink-182`, `X-Ray`).
    left_tail = left_s.split()[-1]
    right_head = right_s.split()[0]
    if not (re.fullmatch(r"[A-Za-z]{3,}", left_tail) and re.fullmatch(r"[A-Za-z]{3,}", right_head)):
        return None
    if left_tail.lower() in _HYPHENATED_PREFIX_TOKENS:
        return None
    return left_s, right_s


def _strip_conversational_aside(title: str) -> str:
    """Strip trailing conversational parenthetical remarks like `(saw them live, insane)`."""
    m = _CONVERSATIONAL_PAREN_ASIDE_RE.search(title)
    if not m:
        return title
    inner = m.group(1).strip()
    if _ASIDE_PHRASE_RE.search(inner):
        candidate = title[: m.start()].strip()
        if candidate:
            return candidate
    return title


def _clean_title_field(title: str) -> str:
    if not title:
        return ""
    cur = _strip_markdown_emphasis(title)
    cur = _TRAILING_PLATFORM_SUFFIX_RE.sub("", cur).strip()

    # Strip YouTube/upload video noise (`(Official Music Video)`, `[Official Lyric Video]`).
    without_vid = _BRACKETED_VIDEO_NOISE_RE.sub("", cur).strip()
    if without_vid:
        cur = without_vid

    # Strip conversational parenthetical asides (`(saw them live, insane)`) before qualifier scan.
    cur = _strip_conversational_aside(cur)

    # Strip bracketed/parenthesized durations `[3:45]`, `(4:12)` only if non-empty title remains.
    without_b_dur = _BRACKETED_DURATION_RE.sub("", cur).strip()
    if without_b_dur:
        cur = without_b_dur

    # Strip bracketed/parenthesized release years `(2007)`, `[1998]` only if non-empty title remains.
    without_year = _BRACKETED_YEAR_RE.sub("", cur).strip()
    if without_year:
        cur = without_year

    # Strip trailing bare duration (`Song Title 3:58`) only if non-empty title precedes it.
    without_bare_dur = _TRAILING_BARE_DURATION_RE.sub("", cur).strip()
    if without_bare_dur:
        cur = without_bare_dur

    # Re-unwrap quotes in case trailing `(2007)` or `[3:45]` blocked outer quote unwrapping earlier.
    cur = _unwind_quoted_title_with_affixes(cur)
    cur = re.sub(r"\s+", " ", cur).strip()
    return cur


# ---------------------------------------------------------------------------
# Markdown pipe table & TSV helpers
# ---------------------------------------------------------------------------


def _looks_like_pipe_row(stripped: str) -> bool:
    if "|" not in stripped:
        return False
    if stripped.startswith("|") or stripped.endswith("|"):
        return len(_split_pipe_cells(stripped)) >= 2
    # Interior pipes: require at least 2 pipes or clear tabular cells
    return stripped.count("|") >= 2


def _split_pipe_cells(stripped: str) -> list[str]:
    body = stripped
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [c.strip() for c in body.split("|")]


def _is_pipe_alignment_row(cells: list[str]) -> bool:
    non_empty = [c for c in cells if c]
    if not non_empty:
        return True
    return all(_PIPE_ALIGN_CELL_RE.match(c) for c in non_empty)


def _normalize_header_label(cell: str) -> str:
    cleaned = _strip_markdown_emphasis(cell).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _detect_header_map(cells: list[str], *, require_multi: bool) -> dict[str, int] | None:
    norm = [_normalize_header_label(c) for c in cells]
    known_hits = sum(1 for c in norm if c in _ALL_KNOWN_HEADERS)
    if known_hits == 0:
        return None
    if require_multi and known_hits < 2:
        return None

    col_map: dict[str, int] = {}
    for idx, label in enumerate(norm):
        if label in _ARTIST_HEADERS and "artist" not in col_map:
            col_map["artist"] = idx
        elif label in _TITLE_HEADERS and "title" not in col_map:
            col_map["title"] = idx
        elif label in _INDEX_HEADERS and "index" not in col_map:
            col_map["index"] = idx

    if "artist" in col_map or "title" in col_map:
        return col_map
    return None


def _is_index_cell(val: str) -> bool:
    return bool(re.fullmatch(r"#?\d{1,3}[.)]?", val.strip()))


def _is_year_or_duration_cell(val: str) -> bool:
    s = val.strip(" ()[]")
    if re.fullmatch(r"(?:19|20)\d{2}", s):
        return True
    if re.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?", s):
        return True
    return False


def _parse_tabular_cells(
    raw_line: str,
    cells: list[str],
    col_map: dict[str, int] | None,
) -> ParsedTrack | None:
    cleaned_cells = [
        _ANGLE_URL_RE.sub("", _MARKDOWN_LINK_RE.sub(r"\1", c)).strip()
        for c in cells
    ]
    if not any(cleaned_cells):
        return None

    if col_map is not None:
        artist_idx = col_map.get("artist")
        title_idx = col_map.get("title")
        raw_artist = cleaned_cells[artist_idx] if (artist_idx is not None and artist_idx < len(cleaned_cells)) else ""
        raw_title = cleaned_cells[title_idx] if (title_idx is not None and title_idx < len(cleaned_cells)) else ""

        if artist_idx is not None and title_idx is not None:
            artist = _strip_wrapping_quotes(_clean_artist_field(raw_artist))
            title = _clean_title_field(raw_title)
            if not artist and not title:
                return None
            warnings: tuple[str, ...] = ("Could not split artist and title",) if not artist else ()
            qualifiers = extract_qualifiers(title)
            return ParsedTrack(
                raw_line=raw_line,
                artist=artist,
                title=title,
                requested_qualifiers=qualifiers,
                warnings=warnings,
            )

        # Single combined `Track` column (e.g. `| Track | Notes |` -> `| Burial - Archangel | Classic |`)
        combined = raw_title or raw_artist
        if combined:
            sub = parse_track_line(combined)
            if sub is not None:
                return ParsedTrack(
                    raw_line=raw_line,
                    artist=sub.artist,
                    title=sub.title,
                    requested_qualifiers=sub.requested_qualifiers,
                    warnings=sub.warnings,
                )
        return None

    # Headerless table heuristic: drop leading pure index cell & trailing pure year/duration cells.
    content = [c for c in cleaned_cells if c]
    if not content:
        return None
    if len(content) >= 2 and _is_index_cell(content[0]):
        content = content[1:]

    if not content:
        return None

    # If the first content cell already looks like `Artist - Title` and remaining cells are metadata/notes
    if _has_track_structure(content[0]):
        sub = parse_track_line(content[0])
        if sub is not None:
            return ParsedTrack(
                raw_line=raw_line,
                artist=sub.artist,
                title=sub.title,
                requested_qualifiers=sub.requested_qualifiers,
                warnings=sub.warnings,
            )

    if len(content) >= 2 and not _is_year_or_duration_cell(content[1]):
        artist = _strip_wrapping_quotes(_clean_artist_field(content[0]))
        title = _clean_title_field(content[1])
        if not artist and not title:
            return None
        qualifiers = extract_qualifiers(title)
        return ParsedTrack(
            raw_line=raw_line,
            artist=artist,
            title=title,
            requested_qualifiers=qualifiers,
            warnings=(),
        )

    sub = parse_track_line(content[0])
    if sub is not None:
        return ParsedTrack(
            raw_line=raw_line,
            artist=sub.artist,
            title=sub.title,
            requested_qualifiers=sub.requested_qualifiers,
            warnings=sub.warnings,
        )
    return None
