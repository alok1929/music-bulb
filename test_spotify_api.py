#!/usr/bin/env python3
"""
Quick Spotify Web API test: refresh token + read playback / search (no bulb).

Run from project root with venv active:
    python test_spotify_api.py

Requires `.env` with SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET,
SPOTIFY_REFRESH_TOKEN (same as Bulby sync).

Note: Starting playback requires extra OAuth scopes; this script only reads
currently playing (if any) and runs a sample search.
"""

import sys

import requests

from spotify_config import (
    SPOTIFY_CLIENT_ID,
    SPOTIFY_CLIENT_SECRET,
    SPOTIFY_REFRESH_TOKEN,
)
from spotify_sync import get_currently_playing, refresh_access_token

SEARCH_URL = "https://api.spotify.com/v1/search"


def main():
    if not all([SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, SPOTIFY_REFRESH_TOKEN]):
        print("Fill .env with SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, SPOTIFY_REFRESH_TOKEN.")
        sys.exit(1)

    print("Refreshing access token …")
    token = refresh_access_token(
        SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, SPOTIFY_REFRESH_TOKEN
    )
    if not token:
        print("Token refresh failed. Check credentials in .env.")
        sys.exit(1)
    print("Access token OK.\n")

    # 1) Currently playing (needs something playing in Spotify on your account)
    print("— Currently playing —")
    data = get_currently_playing(token)
    if data and data.get("_token_expired"):
        print("Token expired during request; try again.")
        sys.exit(1)
    if data and data.get("item"):
        item = data["item"]
        artists = ", ".join(a["name"] for a in item.get("artists", []))
        print(f"  Track: {item.get('name', '?')}")
        print(f"  Artist(s): {artists}")
        print(f"  Playing: {data.get('is_playing', False)}")
    else:
        print("  Nothing playing (or private session). Start a track in Spotify and re-run to see details.")

    # 2) Search — proves API works even when nothing is playing
    print("\n— Search (one track) —")
    q = "Bohemian Rhapsody"
    resp = requests.get(
        SEARCH_URL,
        headers={"Authorization": f"Bearer {token}"},
        params={"q": q, "type": "track", "limit": 1},
        timeout=10,
    )
    if resp.status_code != 200:
        print(f"Search failed: {resp.status_code} {resp.text}")
        sys.exit(1)
    tracks = resp.json().get("tracks", {}).get("items", [])
    if not tracks:
        print("No results.")
    else:
        t = tracks[0]
        artists = ", ".join(a["name"] for a in t.get("artists", []))
        print(f"  Query: {q}")
        print(f"  First hit: {t.get('name')} — {artists}")
        print(f"  URI: {t.get('uri')}")

    print("\nSpotify API test finished OK.")


if __name__ == "__main__":
    main()
