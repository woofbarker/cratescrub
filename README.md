# CrateScrub

Zero-dev-account paste-to-playlist Spotify track link resolver.

**CrateScrub** turns messy pasted tracklists—from LLM chats, Reddit threads, Discogs/RateYourMusic pages, DJ tracklists, or spreadsheets—into studio-original `https://open.spotify.com/track/<id>` links ready for one-shot `⌘V` (`Ctrl+V`) paste directly into any playlist in **Spotify Desktop**.

## Why CrateScrub?

- **Zero API keys or Spotify Developer account required**: Runs locally using public music catalogs and metadata bridges, avoiding Spotify's 5-user Personal Tier OAuth cap and fragile web-player scrapers.
- **Studio-original ranking**: Penalizes unrequested karaoke covers, tribute acts, live cuts, sped-up/slowed edits, and remixes—unless your raw line explicitly asked for `(Live)`, `(Remix)`, `(VIP)`, `(Acoustic)`, etc.
- **Messy-text deterministic parser**: Strips numbering, Markdown bolding/tables, durations (`[3:45]`), release years (`(2007)`), and trailing LLM commentary (`— classic nocturnal 2-step`) without calling an LLM.
- **Persistent local SQLite cache**: Instant `0ms` repeat lookups stored in `~/.cache/cratescrub/cache.db`.

## How It Works

1. **Stage 0 — Direct Passthrough (`0ms`)**: Existing `open.spotify.com/track/<id>` URLs or `spotify:track:<id>` URIs are canonicalized immediately.
2. **Stage 1 — Public Catalog Search & Studio-Original Ranker**: Concurrent lookup across Deezer Public Search (with ISRC hydration) and iTunes Search fallback, scored with `rapidfuzz` into `High`, `Review`, and `Unmatched` tiers.
3. **Stage 2 — Spotify Track-Link Bridge**:
   - Local SQLite read-through cache (`isrc:<ISRC>`, `url:<source_url>`, `at:<artist>|<title>`)
   - ListenBrainz Labs batch metadata bridge
   - MusicBrainz ISRC & qualifier-checked recording relations
   - Optional keyed Odesli (`ODESLI_API_KEY`) or official Spotify Client Credentials (`SPOTIFY_CLIENT_ID` + `SPOTIFY_CLIENT_SECRET`) adapters

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

### Web UI (Streamlit)

Launch the local interactive UI for pasting tracklists, previewing 30-second audio clips, swapping top-3 candidates, editing noisy lines inline, and copying links straight to your clipboard for `⌘V` into Spotify Desktop:

```bash
uv run streamlit run src/cratescrub/app.py
```

### CLI Usage

Read a messy tracklist straight from the macOS clipboard (`pbpaste`), resolve Spotify track links, and copy the newline-separated URLs back to your clipboard (`pbcopy`) ready to `⌘V` into a Spotify Desktop playlist:

```bash
uv run cratescrub --clipboard --copy
```

Or resolve from a file or piped `stdin`:

```bash
uv run cratescrub tracks.txt
cat tracks.md | uv run cratescrub - --strict
```

#### Useful Flags

- `-c`, `--clipboard` — Read input tracklist from macOS clipboard (`pbpaste`)
- `--copy` / `--pbcopy` — Copy resolved Spotify track URLs directly to macOS clipboard (`pbcopy`)
- `--strict` — Export only `High`-confidence matches (exclude `Review` rows from URL output)
- `--parse-only` — Preview parsed artist, title, qualifiers, and warnings without network calls
- `--catalog-preview` — Preview Stage 1 catalog candidates, confidence tiers, and ISRCs
- `--cache-path PATH` / `--no-cache` — Override or bypass `~/.cache/cratescrub/cache.db`

### Optional Environment Variables

CrateScrub works out of the box with zero configuration. Power users can optionally set:

- `CRATESCRUB_CACHE_PATH` — Custom SQLite cache path (default: `~/.cache/cratescrub/cache.db`)
- `ODESLI_API_KEY` — Enables Odesli (`api.song.link`) fallback lookups
- `SPOTIFY_CLIENT_ID` & `SPOTIFY_CLIENT_SECRET` — Enables direct Spotify Web API Client Credentials resolution

## Development

```bash
uv run pytest
```
