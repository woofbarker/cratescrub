"""Unit tests for the deterministic messy-tracklist parser (OI-01 / DS-03)."""

from __future__ import annotations

import pytest

from cratescrub.parser import ParsedTrack, extract_qualifiers, parse_track_line, parse_tracklist


def test_llm_markdown_dump_with_commentary_and_noise() -> None:
    raw = """
    Sure! Here are 5 essential nocturnal electronic tracks for a rainy night:

    ## Late-Night UK Bass & Trip-Hop

    1. **Burial - Archangel** (2007) — Defining 2-step / UK garage classic with pitched vocal samples.
    2. **Massive Attack** - **Teardrop** (1998) — Iconic trip-hop anthem, incredible live.
    3. **Aphex Twin - Windowlicker**: Glitchy, maximalist IDM landmark.
    4. **Archangel** by Burial (2007) — Moody nocturnal UK bass.
    5. *Portishead* — "Roads (Live)" [5:02] - Haunting Roseland NYC atmosphere.

    ---
    Let me know if you want me to tailor this further or add deeper cuts!
    """
    tracks = parse_tracklist(raw)
    assert [(t.artist, t.title, t.requested_qualifiers) for t in tracks] == [
        ("Burial", "Archangel", frozenset()),
        ("Massive Attack", "Teardrop", frozenset()),
        ("Aphex Twin", "Windowlicker", frozenset()),
        ("Burial", "Archangel", frozenset()),
        ("Portishead", "Roads (Live)", frozenset({"live"})),
    ]
    assert all(not t.warnings for t in tracks)


@pytest.mark.parametrize(
    ("line", "expected_artist", "expected_title"),
    [
        ("Daft Punk - Digital Love", "Daft Punk", "Digital Love"),
        ("Boards of Canada – Roygbiv", "Boards of Canada", "Roygbiv"),
        ('David Bowie — "Heroes"', "David Bowie", "Heroes"),
        ('"Archangel" — Burial (2007)', "Burial", "Archangel"),
        ("“Teardrop” - Massive Attack", "Massive Attack", "Teardrop"),
        ('"Archangel" by Burial', "Burial", "Archangel"),
        ('"Stand by Me" by Ben E. King', "Ben E. King", "Stand by Me"),
        ("Stand by Me by Ben E. King", "Ben E. King", "Stand by Me"),
        ("Guided by Voices — Game of Pricks", "Guided by Voices", "Game of Pricks"),
        ("**Guided by Voices** - I Am a Scientist", "Guided by Voices", "I Am a Scientist"),
        ('Burial—"Archangel"', "Burial", "Archangel"),
    ],
)
def test_separator_and_quote_variants(
    line: str, expected_artist: str, expected_title: str
) -> None:
    parsed = parse_track_line(line)
    assert parsed is not None
    assert parsed.artist == expected_artist
    assert parsed.title == expected_title
    assert parsed.warnings == ()


@pytest.mark.parametrize(
    ("line", "expected_artist", "expected_title"),
    [
        ("Jay-Z - 99 Problems", "Jay-Z", "99 Problems"),
        ("Sleater-Kinney - Dig Me Out", "Sleater-Kinney", "Dig Me Out"),
        ("X-Ray Spex - Oh Bondage Up Yours!", "X-Ray Spex", "Oh Bondage Up Yours!"),
        ("Alt-J - Breezeblocks", "Alt-J", "Breezeblocks"),
        ("50 Cent - In Da Club", "50 Cent", "In Da Club"),
        ("311 - Amber", "311", "Amber"),
        ("U2 - One", "U2", "One"),
        ("01. 50 Cent - In Da Club", "50 Cent", "In Da Club"),
        ("01 - Daft Punk - One More Time", "Daft Punk", "One More Time"),
        ("01 Aphex Twin - Xtal", "Aphex Twin", "Xtal"),
        ("A1. Burial - Archangel", "Burial", "Archangel"),
        ("B2 - Massive Attack - Angel", "Massive Attack", "Angel"),
        ("(03) Four Tet - Two Thousand and Seventeen", "Four Tet", "Two Thousand and Seventeen"),
        ("[4] Caribou - Odessa", "Caribou", "Odessa"),
    ],
)
def test_hyphenated_and_numeric_artists_vs_indices(
    line: str, expected_artist: str, expected_title: str
) -> None:
    parsed = parse_track_line(line)
    assert parsed is not None
    assert parsed.artist == expected_artist
    assert parsed.title == expected_title


@pytest.mark.parametrize(
    ("line", "expected_artist", "expected_title"),
    [
        ("Prince - 1999", "Prince", "1999"),
        ("Prince - 1999 (1982)", "Prince", "1999"),
        ("The Smashing Pumpkins - 1979 [4:25] (1995)", "The Smashing Pumpkins", "1979"),
        ("Jay-Z - 4:44", "Jay-Z", "4:44"),
        ("Jay-Z - 4:44 [4:44]", "Jay-Z", "4:44"),
        ("The Strokes - 12:51 (2:33)", "The Strokes", "12:51"),
        ("Aphex Twin - Xtal 4:54", "Aphex Twin", "Xtal"),
        ("LCD Soundsystem - 45:33 [45:58]", "LCD Soundsystem", "45:33"),
    ],
)
def test_year_and_duration_stripping_protects_numeric_titles(
    line: str, expected_artist: str, expected_title: str
) -> None:
    parsed = parse_track_line(line)
    assert parsed is not None
    assert parsed.artist == expected_artist
    assert parsed.title == expected_title


def test_markdown_links_apostrophes_and_feat_credits() -> None:
    raw = "\n".join(
        [
            "- [Burial - Archangel](https://open.spotify.com/track/0abc123) [3:58]",
            "- [Souls of Mischief](https://example.com/a) - ['93 'Til Infinity](https://example.com/b) [4:46](1993)",
            "- Guns N' Roses - Sweet Child O' Mine (1987)",
            "- Daft Punk - Get Lucky (feat. Pharrell Williams & Nile Rodgers)",
        ]
    )
    tracks = parse_tracklist(raw)
    assert [(t.artist, t.title, t.requested_qualifiers) for t in tracks] == [
        ("Burial", "Archangel", frozenset()),
        ("Souls of Mischief", "'93 'Til Infinity", frozenset()),
        ("Guns N' Roses", "Sweet Child O' Mine", frozenset()),
        (
            "Daft Punk",
            "Get Lucky (feat. Pharrell Williams & Nile Rodgers)",
            frozenset(),
        ),
    ]


@pytest.mark.parametrize(
    ("line", "expected_title", "expected_qualifiers"),
    [
        (
            "1. **Burial - Archangel (Four Tet Remix)** (2009) — Lush rework.",
            "Archangel (Four Tet Remix)",
            frozenset({"remix"}),
        ),
        (
            '"Archangel" (Four Tet Remix) by Burial — Great remix.',
            "Archangel (Four Tet Remix)",
            frozenset({"remix"}),
        ),
        (
            "Nirvana - About a Girl - Live at MTV Unplugged",
            "About a Girl - Live at MTV Unplugged",
            frozenset({"live"}),
        ),
        (
            "Rustie - Slasherr (VIP)",
            "Slasherr (VIP)",
            frozenset({"vip"}),
        ),
        (
            "Foo Fighters - Everlong (Acoustic Version)",
            "Everlong (Acoustic Version)",
            frozenset({"acoustic"}),
        ),
        (
            "PJ Harvey - Rid of Me (4-Track Demo)",
            "Rid of Me (4-Track Demo)",
            frozenset({"demo"}),
        ),
        (
            "J Dilla - Donuts (Instrumental)",
            "Donuts (Instrumental)",
            frozenset({"instrumental"}),
        ),
        (
            "ABBA - Dancing Queen (Karaoke)",
            "Dancing Queen (Karaoke)",
            frozenset({"karaoke"}),
        ),
        (
            "PinkPantheress - Boy's a liar (Sped Up)",
            "Boy's a liar (Sped Up)",
            frozenset({"sped up"}),
        ),
        (
            "Beach House - Space Song (Slowed + Reverb)",
            "Space Song (Slowed + Reverb)",
            frozenset({"slowed"}),
        ),
        (
            "Nirvana - Polly (Live Acoustic Demo)",
            "Polly (Live Acoustic Demo)",
            frozenset({"live", "acoustic", "demo"}),
        ),
        (
            "Bicep - Glue (Original Mix)",
            "Glue (Original Mix)",
            frozenset(),
        ),
        (
            "Oasis - Live Forever (1994)",
            "Live Forever",
            frozenset(),
        ),
        (
            "Pink Floyd - Shine On You Crazy Diamond - Pts. 1-5",
            "Shine On You Crazy Diamond - Pts. 1-5",
            frozenset(),
        ),
    ],
)
def test_version_qualifier_preservation_and_false_positive_guards(
    line: str, expected_title: str, expected_qualifiers: frozenset[str]
) -> None:
    parsed = parse_track_line(line)
    assert parsed is not None
    assert parsed.title == expected_title
    assert parsed.requested_qualifiers == expected_qualifiers


def test_markdown_pipe_tables_standard_reversed_combined_and_headerless() -> None:
    md_standard = """
    Here is your table:

    | # | Artist | Track | Year | Notes |
    |---|--------|-------|------|-------|
    | 1 | **Burial** | Archangel | 2007 | Essential dubstep |
    | 2 | Portishead | Roads (Live) | 1994 | Roseland NYC |
    """
    assert [(t.artist, t.title, t.requested_qualifiers) for t in parse_tracklist(md_standard)] == [
        ("Burial", "Archangel", frozenset()),
        ("Portishead", "Roads (Live)", frozenset({"live"})),
    ]

    md_reversed = """
    | Song | Artist | Album |
    | :--- | :--- | :--- |
    | "Heroes" | David Bowie | "Heroes" |
    | Digital Love (Edit) | Daft Punk | Discovery |
    """
    assert [(t.artist, t.title, t.requested_qualifiers) for t in parse_tracklist(md_reversed)] == [
        ("David Bowie", "Heroes", frozenset()),
        ("Daft Punk", "Digital Love (Edit)", frozenset({"edit"})),
    ]

    md_combined = """
    | Track | Why it fits |
    |---|---|
    | Boards of Canada - Roygbiv | Warm analog vignette |
    """
    assert [(t.artist, t.title) for t in parse_tracklist(md_combined)] == [
        ("Boards of Canada", "Roygbiv"),
    ]

    md_headerless = """
    | 1 | Four Tet | Two Thousand and Seventeen | 4:12 |
    | 2 | Floating Points | LesAlpx (VIP) | 5:40 |
    """
    assert [(t.artist, t.title, t.requested_qualifiers) for t in parse_tracklist(md_headerless)] == [
        ("Four Tet", "Two Thousand and Seventeen", frozenset()),
        ("Floating Points", "LesAlpx (VIP)", frozenset({"vip"})),
    ]


def test_tsv_spreadsheet_blocks() -> None:
    tsv_with_header = (
        "Artist\tTitle\tAlbum\tDuration\n"
        "Radiohead\tEverything in Its Right Place\tKid A\t4:11\n"
        "Radiohead\tIdioteque (Live)\tI Might Be Wrong\t4:23\n"
    )
    assert [(t.artist, t.title, t.requested_qualifiers) for t in parse_tracklist(tsv_with_header)] == [
        ("Radiohead", "Everything in Its Right Place", frozenset()),
        ("Radiohead", "Idioteque (Live)", frozenset({"live"})),
    ]

    tsv_headerless = "1\tBicep\tGlue\t4:29\n2\tOvermono\tSo U Kno\t3:52\n"
    assert [(t.artist, t.title) for t in parse_tracklist(tsv_headerless)] == [
        ("Bicep", "Glue"),
        ("Overmono", "So U Kno"),
    ]


def test_unsplit_lines_emit_warning_and_empty_inputs_return_empty() -> None:
    assert parse_tracklist("") == []
    assert parse_tracklist("   \n\n  ") == []

    tracks = parse_tracklist("1. Darude Sandstorm\n2. Burial - Archangel")
    assert len(tracks) == 2
    assert tracks[0] == ParsedTrack(
        raw_line="1. Darude Sandstorm",
        artist="",
        title="Darude Sandstorm",
        requested_qualifiers=frozenset(),
        warnings=("Could not split artist and title",),
    )
    assert tracks[1].artist == "Burial"
    assert tracks[1].title == "Archangel"
    assert tracks[1].warnings == ()


def test_extract_qualifiers_direct() -> None:
    assert extract_qualifiers("Burial - Archangel") == frozenset()
    assert extract_qualifiers("Song (Slowed & Reverb) [VIP]") == frozenset({"slowed", "vip"})


def test_youtube_and_dj_setlist_timestamps_and_unicode_dashes() -> None:
    setlist = "\n".join(
        [
            "00:00 Burial - Archangel",
            "03:58 - Four Tet - Two Thousand and Seventeen",
            "[1:04:12] Aphex Twin − Xtal",
            "2:54 - Scarlet",
            "Bicep\u00a0―\u00a0Glue",
        ]
    )
    tracks = parse_tracklist(setlist)
    assert [(t.artist, t.title) for t in tracks] == [
        ("Burial", "Archangel"),
        ("Four Tet", "Two Thousand and Seventeen"),
        ("Aphex Twin", "Xtal"),
        ("2:54", "Scarlet"),
        ("Bicep", "Glue"),
    ]


def test_extreme_mixed_torture_playlist() -> None:
    raw = """1. Glassjaw — Ape Dos Mil
• Carpenter Brut – Turbo Killer [3:28]
“Dethrone” by Bad Omens
**Alpha Wolf** - Akudama (saw them live, insane)
SVDDEN DEATH - Behemoth (Official Music Video)
Gesaffelstein-Pursuit
Convolk: lonewolf
  8)   Killswitch Engage   -   My Curse   
Slipknot -- People = Shit
knocked loose - suffocate ft. poppy
guccihighwaters - I’m So Sick of This [Official Lyric Video]
Deathpact | FORM
Justice - Genesis (2007)
Vastive - Bite Back (3:14)
PhaseOne - Crash & Burn (feat. Northlane) - YouTube"""

    tracks = parse_tracklist(raw)
    assert [(t.artist, t.title, t.requested_qualifiers, t.warnings) for t in tracks] == [
        ("Glassjaw", "Ape Dos Mil", frozenset(), ()),
        ("Carpenter Brut", "Turbo Killer", frozenset(), ()),
        ("Bad Omens", "Dethrone", frozenset(), ()),
        ("Alpha Wolf", "Akudama", frozenset(), ()),
        ("SVDDEN DEATH", "Behemoth", frozenset(), ()),
        ("Gesaffelstein", "Pursuit", frozenset(), ()),
        ("Convolk", "lonewolf", frozenset(), ()),
        ("Killswitch Engage", "My Curse", frozenset(), ()),
        ("Slipknot", "People = Shit", frozenset(), ()),
        ("knocked loose", "suffocate ft. poppy", frozenset(), ()),
        ("guccihighwaters", "I’m So Sick of This", frozenset(), ()),
        ("Deathpact", "FORM", frozenset(), ()),
        ("Justice", "Genesis", frozenset(), ()),
        ("Vastive", "Bite Back", frozenset(), ()),
        ("PhaseOne", "Crash & Burn (feat. Northlane)", frozenset(), ()),
    ]


