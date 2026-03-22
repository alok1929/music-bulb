"""
Spotify credentials for Bulby Spotify sync.

All values are read from environment variables (typically via `.env` in the project root).

Setup
-----

1. Copy `.env.example` to `.env` and fill in values.
2. Create a Spotify app at https://developer.spotify.com/dashboard
   - Redirect URI: http://127.0.0.1:8888/callback (not "localhost")
3. Run `python get_spotify_token.py` to obtain `SPOTIFY_REFRESH_TOKEN`, then add it to `.env`.

Optional: `ANTHROPIC_API_KEY` or `CLAUDE_API_KEY` for personality-driven hue (see spotify_sync).
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

SPOTIFY_CLIENT_ID = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
SPOTIFY_CLIENT_SECRET = os.environ.get("SPOTIFY_CLIENT_SECRET", "").strip()
SPOTIFY_REFRESH_TOKEN = os.environ.get("SPOTIFY_REFRESH_TOKEN", "").strip()
