"""
One-time helper to obtain a Spotify refresh token via the Authorization Code flow.

Usage:
    python get_spotify_token.py

If SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET are set in `.env`, they are used;
otherwise you are prompted. A browser window will open — log in and authorise the app.
Your refresh token will be printed. Add it to `.env` as SPOTIFY_REFRESH_TOKEN.

Default redirect: http://127.0.0.1:8888/callback
  - Spotify allows http on loopback IPs (not on public hosts).
  - Use 127.0.0.1, not "localhost" (Spotify rejects localhost as insecure).

Optional — ngrok or another public URL:
  export SPOTIFY_REDIRECT_URI='https://YOUR_SUBDOMAIN.ngrok-free.app/callback'
  Add the same URI in the Spotify Dashboard. Run: ngrok http 8888
"""

import http.server
import os
import threading
import urllib.parse
import webbrowser
from pathlib import Path

import base64
import requests

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

_DEFAULT_REDIRECT = "http://127.0.0.1:8888/callback"
REDIRECT_URI = os.environ.get("SPOTIFY_REDIRECT_URI", _DEFAULT_REDIRECT).strip()
SCOPES = "user-read-currently-playing user-read-playback-state"

LOCAL_BIND = ("127.0.0.1", 8888)

_auth_code = None
_server_done = threading.Event()


class _CallbackHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        global _auth_code
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        if "code" in params:
            _auth_code = params["code"][0]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"<h2>Authorised! You can close this tab.</h2>")
        else:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"<h2>Error: no code received.</h2>")
        _server_done.set()

    def log_message(self, format, *args):
        pass


def main():
    print()
    print("=" * 60)
    print("Spotify Dashboard → your app → Redirect URIs — add EXACTLY:")
    print()
    print(f"  {REDIRECT_URI}")
    print()
    print("Use 127.0.0.1 (not localhost). Click Save at the bottom.")
    print("=" * 60)
    print()

    client_id = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
    client_secret = os.environ.get("SPOTIFY_CLIENT_SECRET", "").strip()
    if not client_id:
        client_id = input("Enter your Spotify Client ID: ").strip()
    if not client_secret:
        client_secret = input("Enter your Spotify Client Secret: ").strip()

    auth_url = (
        "https://accounts.spotify.com/authorize"
        f"?client_id={client_id}"
        f"&response_type=code"
        f"&redirect_uri={urllib.parse.quote(REDIRECT_URI)}"
        f"&scope={urllib.parse.quote(SCOPES)}"
    )

    server = http.server.HTTPServer(LOCAL_BIND, _CallbackHandler)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()

    print("\nOpening Spotify login in your browser...")
    webbrowser.open(auth_url)

    _server_done.wait(timeout=120)

    if not _auth_code:
        print("Error: Did not receive auth code. Try again.")
        return

    credentials = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
    resp = requests.post(
        "https://accounts.spotify.com/api/token",
        headers={
            "Authorization": f"Basic {credentials}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        data={
            "grant_type": "authorization_code",
            "code": _auth_code,
            "redirect_uri": REDIRECT_URI,
        },
    )

    if resp.status_code != 200:
        print(f"Error exchanging code: {resp.text}")
        return

    tokens = resp.json()
    refresh_token = tokens.get("refresh_token")

    print("\n" + "=" * 60)
    print("SUCCESS! Add these to your `.env` file:")
    print("=" * 60)
    print(f"SPOTIFY_CLIENT_ID={client_id}")
    print(f"SPOTIFY_CLIENT_SECRET={client_secret}")
    print(f"SPOTIFY_REFRESH_TOKEN={refresh_token}")
    print("=" * 60)


if __name__ == "__main__":
    main()
