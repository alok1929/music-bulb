"""
spotify_sync.py — Real-time Spotify audio-reactive bulb engine.

How it works:
  1. When a track starts, fetch the full audio analysis from Spotify
     (segments, beats, sections — the entire loudness/pitch/tempo curve).
  2. Poll playback position every 2s to stay clock-synced.
  3. A fast inner loop (~80ms) walks the pre-fetched analysis timeline
     and fires bulb commands exactly when the music demands it.
  4. Color is driven by THREE signals blended together:
       • Segment loudness  → brightness (fast, every ~0.1–0.3s per segment)
       • Section mood      → hue (slow, changes at song sections)
       • Track energy      → saturation intensity
  5. Beat timestamps trigger a brightness pulse on every detected beat.

Example: "The Great Gig in the Sky" —
  - Quiet intro: deep blue, dim
  - Clare Torry's first breath: brightness surges
  - The scream peaks: full warm white blast
  - It falls away: dims back, hue drifts cool
  - Every piano beat: pulses on time
"""

import math
import threading
import time
import colorsys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Spotify API
# ---------------------------------------------------------------------------

SPOTIFY_NOW_PLAYING_URL = "https://api.spotify.com/v1/me/player/currently-playing"
SPOTIFY_ANALYSIS_URL    = "https://api.spotify.com/v1/audio-analysis/{track_id}"
SPOTIFY_FEATURES_URL    = "https://api.spotify.com/v1/audio-features/{track_id}"
SPOTIFY_TOKEN_URL       = "https://accounts.spotify.com/api/token"

DEFAULT_PERSONALITY: Dict[str, Any] = {
    "base_hue": 200.0,
    "peak_hue": 200.0,
    "saturation": 0.65,
    "brightness_floor": 36,
    "brightness_ceil": 255,
    "pulse_sensitivity": 0.6,
    "arc": "flat",
    "arc_duration_s": 180,
}


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def compute_arc_hue(personality: Dict[str, Any], progress_ratio: float) -> Optional[float]:
    """
    Hue from personality arc over song progress (0..1). Returns None when arc is chaos (mic handles hue).
    """
    pr = max(0.0, min(1.0, progress_ratio))
    arc = personality.get("arc", "flat")
    b = float(personality.get("base_hue", 200.0)) % 360.0
    p = float(personality.get("peak_hue", 200.0)) % 360.0

    if arc == "chaos":
        return None
    if arc == "flat":
        return b
    if arc == "slow_rise":
        t = _smoothstep(pr)
        return b + (p - b) * t
    if arc == "slow_fall":
        t = _smoothstep(pr)
        return p + (b - p) * t
    if arc == "peak_middle":
        if pr <= 0.5:
            t = pr * 2.0
            return b + (p - b) * _smoothstep(t)
        t = (pr - 0.5) * 2.0
        return p + (b - p) * _smoothstep(t)
    return b


def refresh_access_token(client_id: str, client_secret: str, refresh_token: str) -> Optional[str]:
    import base64
    credentials = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
    try:
        resp = requests.post(
            SPOTIFY_TOKEN_URL,
            headers={
                "Authorization": f"Basic {credentials}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={"grant_type": "refresh_token", "refresh_token": refresh_token},
            timeout=5,
        )
        if resp.status_code == 200:
            return resp.json().get("access_token")
    except Exception as e:
        print(f"[SpotifySync] Token refresh error: {e}")
    return None


def get_currently_playing(access_token: str) -> Optional[dict]:
    try:
        resp = requests.get(
            SPOTIFY_NOW_PLAYING_URL,
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data and data.get("item") and data.get("is_playing"):
                return data
        elif resp.status_code == 401:
            return {"_token_expired": True}
    except Exception as e:
        print(f"[SpotifySync] Now playing error: {e}")
    return None


def get_audio_analysis(access_token: str, track_id: str) -> Optional[dict]:
    try:
        resp = requests.get(
            SPOTIFY_ANALYSIS_URL.format(track_id=track_id),
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json()
        print(
            f"[SpotifySync] audio-analysis HTTP {resp.status_code} "
            "(endpoint restricted for many apps since Nov 2024 — using playback-only mode)"
        )
    except Exception as e:
        print(f"[SpotifySync] Audio analysis error: {e}")
    return None


def get_audio_features(access_token: str, track_id: str) -> Optional[dict]:
    try:
        resp = requests.get(
            SPOTIFY_FEATURES_URL.format(track_id=track_id),
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=5,
        )
        if resp.status_code == 200:
            return resp.json()
        print(
            f"[SpotifySync] audio-features HTTP {resp.status_code} "
            "(endpoint restricted for many apps — using defaults where needed)"
        )
    except Exception as e:
        print(f"[SpotifySync] Audio features error: {e}")
    return None


# ---------------------------------------------------------------------------
# Color mapping
# ---------------------------------------------------------------------------

def mood_to_hue(valence: float, energy: float) -> float:
    """
    Maps valence (0–1) + energy (0–1) to a hue (0–360 degrees).

    Low valence + high energy  →   0° red/crimson   (tension, drama)
    Low valence + low energy   → 220° cool blue      (melancholy)
    High valence + high energy →  45° warm gold      (euphoria)
    High valence + low energy  → 300° soft magenta   (peace, warmth)
    """
    if valence < 0.35:
        return 0.0   if energy > 0.6 else 220.0
    elif valence < 0.65:
        return 30.0  if energy > 0.6 else 260.0
    else:
        return 45.0  if energy > 0.6 else 300.0


def personality_from_features(features: Dict[str, Any], track_duration_s: float) -> Dict[str, Any]:
    """
    Per-track palette + arc for Spotify+mic merge mode, derived only from Spotify audio features.
    (Solo Spotify mode never used an LLM for bulb colour — it always used analysis + mood_to_hue.)
    """
    valence = float(features.get("valence", 0.5))
    energy = float(features.get("energy", 0.5))
    dance = float(features.get("danceability", 0.5))

    hue = mood_to_hue(valence, energy)
    p: Dict[str, Any] = dict(DEFAULT_PERSONALITY)
    p["base_hue"] = hue
    p["peak_hue"] = (hue + 22.0 + 38.0 * energy) % 360.0
    p["saturation"] = max(0.35, min(0.92, 0.38 + energy * 0.48 + (1.0 - valence) * 0.1))
    p["brightness_floor"] = int(max(26, min(70, 28 + int(30 * (1.0 - energy)))))
    p["brightness_ceil"] = 255
    if p["brightness_ceil"] < p["brightness_floor"]:
        p["brightness_ceil"] = p["brightness_floor"]
    p["pulse_sensitivity"] = max(0.35, min(1.0, 0.42 + 0.38 * energy + 0.2 * dance))

    if energy > 0.72 and dance > 0.65:
        p["arc"] = "chaos"
    elif energy > 0.62:
        p["arc"] = "peak_middle"
    elif energy < 0.34:
        p["arc"] = "slow_rise"
    else:
        p["arc"] = "flat"

    p["arc_duration_s"] = max(1, int(round(track_duration_s)))
    return p


def loudness_to_brightness(loudness_db: float,
                            min_db: float = -30.0,
                            max_db: float = -7.0) -> int:
    """Map loudness dB to WiZ dimming. Typical segments sit near the top of a
    -35..0 scale, so that range never left the bulb; this window reaches the
    hardware floor (~10%) on quiet tails and full on peaks."""
    clamped = max(min_db, min(max_db, loudness_db))
    ratio = (clamped - min_db) / (max_db - min_db)
    ratio = math.pow(ratio, 1.45)
    return int(26 + ratio * 229)


def build_wiz_color(hue_deg: float, saturation: float, brightness: int) -> dict:
    """Convert HSV → WiZ r/g/b plus a separate dimmer level.

    pywizlight turns RGB magnitude into saturation and mixes the white LEDs.
    Folding brightness into RGB therefore reads as a colour change. Colour is
    sent at full scale; `brightness` is only the bulb dimmer.
    """
    h = (hue_deg % 360) / 360.0
    s = max(0.0, min(1.0, saturation))
    r_f, g_f, b_f = colorsys.hsv_to_rgb(h, s, 1.0)
    bri = max(0, min(255, int(brightness)))
    return {
        "r":          int(r_f * 255),
        "g":          int(g_f * 255),
        "b":          int(b_f * 255),
        "brightness": bri,
    }


# ---------------------------------------------------------------------------
# Timeline helpers
# ---------------------------------------------------------------------------

def find_current_segment(segments: List[dict], position_s: float) -> Optional[dict]:
    """Binary-search for the segment containing position_s."""
    lo, hi = 0, len(segments) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        start = segments[mid]["start"]
        end   = start + segments[mid]["duration"]
        if position_s < start:
            hi = mid - 1
        elif position_s > end:
            lo = mid + 1
        else:
            return segments[mid]
    if segments:
        return min(segments, key=lambda s: abs(s["start"] - position_s))
    return None


def find_current_section(sections: List[dict], position_s: float) -> Optional[dict]:
    for sec in sections:
        if sec["start"] <= position_s < sec["start"] + sec["duration"]:
            return sec
    return None


def next_beat_after(beats: List[dict], position_s: float) -> Optional[float]:
    for beat in beats:
        if beat["start"] > position_s:
            return beat["start"]
    return None


# ---------------------------------------------------------------------------
# SpotifySync — the engine
# ---------------------------------------------------------------------------

class SpotifySync:
    """
    Real-time audio-reactive WiZ bulb engine using Spotify audio analysis.

    Three loops running concurrently:
      outer_loop  (every 2s)   — re-syncs playback clock with Spotify
      inner_loop  (every 80ms) — walks the analysis timeline, drives bulb
      (token refresh handled inline)
    """

    POLL_INTERVAL_S  = 2.0    # re-sync with Spotify
    INNER_LOOP_S     = 0.08   # ~12 fps inner loop
    MIN_BULB_GAP_S   = 0.12   # max ~8 bulb commands/sec (WiZ rate limit)
    BEAT_BOOST       = 55     # brightness boost on each beat

    def __init__(
        self,
        controller,
        client_id: str,
        client_secret: str,
        refresh_token: str,
        on_track_change: Optional[Callable[[str, str], None]] = None,
        combined_mode: bool = False,
        shared_bulb: Optional[dict] = None,
        bulb_lock: Optional[threading.Lock] = None,
    ):
        self.controller      = controller
        self.client_id       = client_id
        self.client_secret   = client_secret
        self.refresh_token   = refresh_token
        self.on_track_change = on_track_change

        self._combined_mode = bool(combined_mode)
        self._shared_bulb   = shared_bulb
        self._bulb_lock     = bulb_lock

        self._access_token: Optional[str] = None
        self._running = False
        self._thread:  Optional[threading.Thread] = None

        # Spotify-feature personality (MicSync reads self._personality in combined mode)
        self._personality: Dict[str, Any] = dict(DEFAULT_PERSONALITY)
        self._track_duration_s: float = float(DEFAULT_PERSONALITY["arc_duration_s"])

        # Current track
        self._track_id:  Optional[str]  = None
        self._analysis:  Optional[dict] = None
        self._features:  Optional[dict] = None

        # Playback clock
        self._position_s:        float = 0.0
        self._position_fetched:  float = 0.0   # wall-clock time of last sync
        self._is_playing:        bool  = False

        # Beat state
        self._next_beat_s: Optional[float] = None
        self._beat_flash: float = 0.0

        # Bulb rate limiting
        self._last_bulb_send: float = 0.0

        # Smoothed color state
        self._hue: float = 45.0
        self._sat: float = 0.8
        self._bri: int   = 128

        # True when /audio-analysis returned segments (often false for new Spotify apps)
        self._have_analysis: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._outer_loop, daemon=True)
        self._thread.start()
        print("[SpotifySync] Started — real-time audio reactive")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        print("[SpotifySync] Stopped")

    def set_combined_mode(
        self,
        enabled: bool,
        shared_bulb: Optional[dict] = None,
        bulb_lock: Optional[threading.Lock] = None,
    ) -> None:
        """When True with MicSync, hue arc updates shared state only; bulb sends go through app merge."""
        self._combined_mode = bool(enabled)
        if shared_bulb is not None:
            self._shared_bulb = shared_bulb
        if bulb_lock is not None:
            self._bulb_lock = bulb_lock

    # ------------------------------------------------------------------
    # Outer loop — clock sync
    # ------------------------------------------------------------------

    def _outer_loop(self):
        self._ensure_token()

        # Start fast inner loop on separate thread
        inner = threading.Thread(target=self._inner_loop, daemon=True)
        inner.start()

        while self._running:
            self._sync_playback()
            time.sleep(self.POLL_INTERVAL_S)

    def _sync_playback(self):
        if not self._ensure_token():
            return

        data = get_currently_playing(self._access_token)
        if not data:
            self._is_playing = False
            return

        if data.get("_token_expired"):
            self._access_token = None
            self._ensure_token()
            return

        self._is_playing = data.get("is_playing", False)
        if not self._is_playing:
            return

        self._position_s       = data.get("progress_ms", 0) / 1000.0
        self._position_fetched = time.time()

        track_id = data["item"]["id"]
        if track_id != self._track_id:
            self._load_track(track_id, data["item"])

    def _load_track(self, track_id: str, item: dict):
        self._track_id = track_id
        title   = item.get("name", "?")
        artists = ", ".join(a["name"] for a in item.get("artists", []))
        print(f"[SpotifySync] New track: {title} — {artists}")

        dur_ms = item.get("duration_ms") or 0
        self._track_duration_s = max(1.0, float(dur_ms) / 1000.0)

        self._analysis = get_audio_analysis(self._access_token, track_id)
        self._features = get_audio_features(self._access_token, track_id)

        if self._analysis is None:
            self._analysis = {}
        if self._features is None:
            self._features = {"valence": 0.5, "energy": 0.5}

        self._have_analysis = bool(self._analysis.get("segments"))

        valence = self._features.get("valence", 0.5)
        energy = self._features.get("energy", 0.5)
        self._hue = mood_to_hue(valence, energy)
        self._sat = 0.5 + energy * 0.5

        if self._have_analysis:
            beats = self._analysis.get("beats", [])
            self._next_beat_s = next_beat_after(beats, self._position_s)
            segs = len(self._analysis.get("segments", []))
            print(f"[SpotifySync] Analysis loaded — {segs} segments, {len(beats)} beats")
        else:
            print(
                "[SpotifySync] Playback-only mode (no audio-analysis data) — "
                "colour driven by time + energy/valence defaults or features if available"
            )

        if self.on_track_change:
            self.on_track_change(title, artists)

        self._personality = personality_from_features(self._features, self._track_duration_s)
        print("[SpotifySync] Personality from audio features (valence / energy / danceability)")

    # ------------------------------------------------------------------
    # Inner loop — bulb driving
    # ------------------------------------------------------------------

    def _inner_loop(self):
        while self._running:
            t0 = time.time()

            if self._is_playing and self._features:
                # Estimate true playback position
                elapsed = time.time() - self._position_fetched
                position = self._position_s + elapsed
                if self._combined_mode:
                    self._update_combined_shared(position)
                elif self._have_analysis:
                    self._react(position)
                else:
                    self._react_playback_only(position)

            dt = time.time() - t0
            time.sleep(max(0, self.INNER_LOOP_S - dt))

    def _song_progress_ratio(self, position_s: float) -> float:
        dur = float(self._personality.get("arc_duration_s") or self._track_duration_s)
        if dur <= 0:
            return 0.0
        return max(0.0, min(1.0, position_s / dur))

    def _update_combined_shared(self, position_s: float) -> None:
        """Feature-driven hue arc + saturation base; merged with mic in app."""
        if not self._shared_bulb or not self._bulb_lock:
            return
        pers = self._personality
        pr = self._song_progress_ratio(position_s)
        hue_arc = compute_arc_hue(pers, pr)
        sat_base = float(pers.get("saturation", DEFAULT_PERSONALITY["saturation"]))

        with self._bulb_lock:
            if hue_arc is not None:
                self._shared_bulb["hue_arc"] = float(hue_arc) % 360.0
            else:
                # chaos: mic sets mic_hue_override on bass hits
                self._shared_bulb["hue_arc"] = float(pers.get("base_hue", 200.0)) % 360.0
            self._shared_bulb["sat_base"] = max(0.0, min(1.0, sat_base))

    def _react(self, position_s: float):
        segments = self._analysis.get("segments", [])
        sections = self._analysis.get("sections", [])
        beats    = self._analysis.get("beats", [])
        features = self._features

        valence = features.get("valence", 0.5)
        energy  = features.get("energy",  0.5)

        # ── Brightness from segment loudness ──────────────────────────
        seg = find_current_segment(segments, position_s)
        if seg:
            seg_start        = seg.get("start", position_s)
            seg_dur          = seg.get("duration", 0.3)
            loudness_start   = seg.get("loudness_start", -20.0)
            loudness_max     = seg.get("loudness_max",   loudness_start)
            loudness_max_t   = seg.get("loudness_max_time", seg_dur * 0.1)

            seg_elapsed      = max(0.0, position_s - seg_start)
            loudness_end     = seg.get("loudness_end", loudness_max - 14.0)
            # Attack up to the peak, then fall toward the segment tail so
            # each note dims instead of holding a flat level.
            if seg_elapsed <= loudness_max_t:
                attack_ratio = min(1.0, seg_elapsed / max(0.001, loudness_max_t))
                ld = loudness_start + (loudness_max - loudness_start) * attack_ratio
            else:
                release_len = max(0.001, seg_dur - loudness_max_t)
                rel = min(1.0, (seg_elapsed - loudness_max_t) / release_len)
                rel = rel ** 0.55
                ld = loudness_max + (loudness_end - loudness_max) * rel

            target_bri = loudness_to_brightness(ld)
        else:
            target_bri = self._bri

        # ── Hue from section ─────────────────────────────────────────
        sec = find_current_section(sections, position_s)
        if sec:
            sec_ld  = sec.get("loudness", -14.0)
            # sections that are loud push toward high-energy hue variant
            sec_e   = min(1.0, max(0.0, (sec_ld + 20) / 20.0))
            eff_e   = energy * 0.6 + sec_e * 0.4
            target_hue = mood_to_hue(valence, eff_e)
        else:
            target_hue = mood_to_hue(valence, energy)

        # ── Beat pulse ───────────────────────────────────────────────
        # Hold the flash across a few frames. A one-tick bump is eaten by
        # the send rate limit, so beats never showed up as a brighter hit.
        self._beat_flash *= 0.62
        if self._next_beat_s and position_s >= self._next_beat_s:
            self._beat_flash = 1.0
            self._next_beat_s = next_beat_after(beats, self._next_beat_s + 0.01)
        target_bri = int(target_bri + (255 - target_bri) * 0.9 * self._beat_flash)

        # ── Smooth transitions ───────────────────────────────────────
        # Hue — ease slowly (mood shifts are gradual)
        delta = target_hue - self._hue
        if delta >  180: delta -= 360
        if delta < -180: delta += 360
        self._hue = (self._hue + delta * 0.12) % 360

        # Saturation — tied to energy, very stable
        self._sat += (0.45 + energy * 0.55 - self._sat) * 0.08

        # Brightness — snap toward peaks, fall quickly enough to see the dip
        bri_k = 0.82 if target_bri >= self._bri else 0.58
        self._bri = int(self._bri + (target_bri - self._bri) * bri_k)

        # ── Rate limit ───────────────────────────────────────────────
        now = time.time()
        if now - self._last_bulb_send < self.MIN_BULB_GAP_S:
            return
        self._last_bulb_send = now

        # ── Send ─────────────────────────────────────────────────────
        params = build_wiz_color(self._hue, self._sat, self._bri)
        self._send(params)

    def _react_playback_only(self, position_s: float):
        """
        When /audio-analysis is unavailable (403 for many apps), drive the bulb from
        playback time + audio-features (or defaults): rotating hue and a brightness pulse.
        """
        features = self._features
        valence = features.get("valence", 0.5)
        energy = features.get("energy", 0.5)

        base = mood_to_hue(valence, energy)
        target_hue = (base + position_s * 22.0) % 360
        delta = target_hue - self._hue
        if delta > 180:
            delta -= 360
        if delta < -180:
            delta += 360
        self._hue = (self._hue + delta * 0.18) % 360

        self._sat += (0.45 + energy * 0.52 - self._sat) * 0.12

        # No per-note analysis: pulse on an estimated beat and spend most of
        # the beat dim, so the lamp dips instead of glowing at one level.
        bpm = float(features.get("tempo") or 108.0)
        bpm = max(70.0, min(180.0, bpm))
        beat_hz = bpm / 60.0
        phase = (position_s * beat_hz) % 1.0
        env = math.exp(-phase * (3.4 + 2.2 * (1.0 - energy)))
        if int(position_s * beat_hz) % 4 == 3:
            env *= 0.32
        floor = int(28 + 18 * (1.0 - energy))
        ceil = int(200 + 55 * energy)
        target_bri = int(floor + (ceil - floor) * env)
        bri_k = 0.85 if target_bri >= self._bri else 0.7
        self._bri = int(self._bri + (target_bri - self._bri) * bri_k)

        now = time.time()
        if now - self._last_bulb_send < self.MIN_BULB_GAP_S:
            return
        self._last_bulb_send = now

        params = build_wiz_color(self._hue, self._sat, self._bri)
        self._send(params)

    def _send(self, params: dict):
        try:
            from pywizlight import PilotBuilder
            self.controller._run_async(
                self.controller._bulb.turn_on(
                    PilotBuilder(
                        rgb=(params["r"], params["g"], params["b"]),
                        brightness=params["brightness"],
                    )
                )
            )
        except Exception as e:
            print(f"[SpotifySync] Bulb send error: {e}")

    # ------------------------------------------------------------------
    # Token
    # ------------------------------------------------------------------

    def _ensure_token(self) -> bool:
        if not self._access_token:
            self._access_token = refresh_access_token(
                self.client_id, self.client_secret, self.refresh_token
            )
        return bool(self._access_token)
