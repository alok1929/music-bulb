"""
Microphone-reactive WiZ bulb: maps loudness → brightness and spectral centroid → hue.

Requires: sounddevice, numpy. macOS will prompt for microphone access the first time.

When combined with SpotifySync, mic owns brightness + pulse (FFT); hue arc comes from
SpotifySync._personality (audio features) and shared bulb state (merged in app at 8 Hz).
"""

from __future__ import annotations

import queue
import random
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np

from spotify_sync import DEFAULT_PERSONALITY, build_wiz_color

if TYPE_CHECKING:
    from controller import BulbController

try:
    import sounddevice as sd
except ImportError:
    sd = None  # type: ignore


def _band_ratio(spec: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
    m = (freqs >= lo) & (freqs < hi)
    e = float(np.sum(spec[m] ** 2)) + 1e-12
    total = float(np.sum(spec ** 2)) + 1e-12
    return min(1.0, e / total)


class MicSync:
    """Background capture from the default input device; drives bulb colour in real time."""

    # ~20+ updates/s; sends are non-blocking so the capture thread is not stalled on WiZ I/O
    MIN_SEND_GAP_S = 0.045

    def __init__(
        self,
        controller: "BulbController",
        spotify_sync_ref: Optional[Any] = None,
        combined_mode: bool = False,
        shared_bulb: Optional[dict] = None,
        bulb_lock: Optional[threading.Lock] = None,
        sample_rate: int = 44100,
        blocksize: int = 512,
    ):
        self.controller = controller
        self._spotify_sync = spotify_sync_ref
        self._combined_mode = bool(combined_mode)
        self._shared_bulb = shared_bulb
        self._bulb_lock = bulb_lock

        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._q: queue.Queue = queue.Queue(maxsize=6)
        self._smooth_rms = 0.0
        self._peak_env = 0.0
        self._smooth_hue = 200.0
        self._last_send = 0.0
        self._prev_bass_norm = 0.0  # smoothed bass follower for delta / hits
        self._level_peak_trail = 0.02  # auto-gain: recent loudness ceiling (solo mode)

    def set_spotify_sync(self, spotify: Any) -> None:
        """When mic starts before Spotify, wire the engine after Spotify starts."""
        self._spotify_sync = spotify

    def set_combined_mode(
        self,
        enabled: bool,
        shared_bulb: Optional[dict] = None,
        bulb_lock: Optional[threading.Lock] = None,
    ) -> None:
        self._combined_mode = bool(enabled)
        if shared_bulb is not None:
            self._shared_bulb = shared_bulb
        if bulb_lock is not None:
            self._bulb_lock = bulb_lock

    def _active_personality(self) -> Dict[str, Any]:
        s = self._spotify_sync
        if s is not None and getattr(s, "_personality", None):
            return s._personality  # type: ignore[attr-defined]
        return dict(DEFAULT_PERSONALITY)

    def start(self) -> None:
        if sd is None:
            raise RuntimeError("sounddevice is not installed")
        if self._running:
            return
        self._running = True
        self._smooth_rms = 0.0
        self._peak_env = 0.0
        self._smooth_hue = 200.0
        self._prev_bass_norm = 0.0
        self._level_peak_trail = 0.02
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        mode = "combined" if self._combined_mode else "solo"
        print(f"[MicSync] Started — microphone reactive ({mode}; grant mic access if prompted)")

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        self._thread = None
        print("[MicSync] Stopped")

    def _audio_cb(self, indata, frames, time_info, status):
        if not self._running:
            return
        if status:
            pass
        try:
            self._q.put_nowait(indata.copy())
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(indata.copy())
            except queue.Full:
                pass

    def _loop(self):
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.blocksize,
                latency="low",
                callback=self._audio_cb,
            ):
                while self._running:
                    try:
                        data = self._q.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    self._process_block(data)
        except Exception as e:
            print(f"[MicSync] Audio error: {e}")

    def _process_block(self, data: np.ndarray) -> None:
        mono = np.asarray(data[:, 0], dtype=np.float64)
        if mono.size == 0:
            return

        if self._combined_mode and self._shared_bulb is not None and self._bulb_lock is not None:
            self._process_block_combined(mono)
            return

        rms = float(np.sqrt(np.mean(mono ** 2)))
        peak = float(np.max(np.abs(mono)))
        # Fast attack / slower release so hits register immediately
        if rms >= self._smooth_rms:
            self._smooth_rms = 0.22 * self._smooth_rms + 0.78 * rms
        else:
            self._smooth_rms = 0.58 * self._smooth_rms + 0.42 * rms
        self._peak_env = max(peak, self._peak_env * 0.72)
        level = max(self._smooth_rms, self._peak_env * 0.68)

        # Auto-gain: map current level to recent peak so quiet rooms still get visible motion
        self._level_peak_trail = max(level, self._level_peak_trail * 0.988)
        norm = float(level / max(self._level_peak_trail, 1e-5))
        norm = float(np.clip(norm, 0.0, 1.0)) ** 0.82

        w = np.hanning(len(mono))
        mono_w = mono * w
        spec = np.abs(np.fft.rfft(mono_w))
        freqs = np.fft.rfftfreq(len(mono_w), 1.0 / self.sample_rate)
        ssum = float(np.sum(spec)) + 1e-10
        centroid = float(np.sum(spec * freqs) / ssum)
        nyq = self.sample_rate / 2.0
        hue_raw = (centroid / nyq) * 360.0
        if not np.isfinite(hue_raw):
            hue_raw = self._smooth_hue
        self._smooth_hue = 0.48 * self._smooth_hue + 0.52 * hue_raw

        x = min(1.0, norm * 1.08)
        bri = int(18 + x * 237)
        bri = max(18, min(255, bri))

        sat = 0.38 + min(0.58, norm * 72.0)

        now = time.time()
        if now - self._last_send < self.MIN_SEND_GAP_S:
            return
        self._last_send = now

        params = build_wiz_color(self._smooth_hue % 360.0, sat, bri)
        self._send(params)

    def _process_block_combined(self, mono: np.ndarray) -> None:
        pers = self._active_personality()
        floor_b = int(pers.get("brightness_floor", DEFAULT_PERSONALITY["brightness_floor"]))
        ceil_b = int(pers.get("brightness_ceil", DEFAULT_PERSONALITY["brightness_ceil"]))
        pulse_sens = float(pers.get("pulse_sensitivity", DEFAULT_PERSONALITY["pulse_sensitivity"]))
        arc = str(pers.get("arc", "flat"))

        rms = float(np.sqrt(np.mean(mono ** 2)))
        peak = float(np.max(np.abs(mono)))
        if rms >= self._smooth_rms:
            self._smooth_rms = 0.22 * self._smooth_rms + 0.78 * rms
        else:
            self._smooth_rms = 0.58 * self._smooth_rms + 0.42 * rms
        self._peak_env = max(peak, self._peak_env * 0.72)
        level = max(self._smooth_rms, self._peak_env * 0.68)

        w = np.hanning(len(mono))
        mono_w = mono * w
        spec = np.abs(np.fft.rfft(mono_w))
        freqs = np.fft.rfftfreq(len(mono_w), 1.0 / self.sample_rate)

        bass = _band_ratio(spec, freqs, 20.0, 250.0)
        mid = _band_ratio(spec, freqs, 250.0, 2000.0)
        high = _band_ratio(spec, freqs, 2000.0, self.sample_rate / 2.0)

        x = min(1.0, level * 130.0)
        bass_norm = min(1.0, bass * 2.2 + x * 0.35)
        prev_follow = self._prev_bass_norm
        self._prev_bass_norm = 0.88 * self._prev_bass_norm + 0.12 * bass_norm
        delta_bass = max(0.0, bass_norm - prev_follow)

        bri_f = float(floor_b) + (float(ceil_b) - float(floor_b)) * bass_norm
        pulse = delta_bass * pulse_sens * 85.0
        bri = int(max(floor_b, min(ceil_b, round(bri_f + pulse))))

        sat_nudge = (mid - 0.33) * 0.22
        hue_nudge = (high - 0.33) * 28.0

        mic_hue_override: Optional[float] = None
        if arc == "chaos":
            hit = (
                bass_norm > 0.22
                and delta_bass > 0.035
                and bass_norm > prev_follow * 1.15
            )
            if hit:
                base = float(pers.get("base_hue", 200.0)) % 360.0
                mic_hue_override = (base + random.uniform(-30.0, 30.0)) % 360.0

        with self._bulb_lock:  # type: ignore[union-attr]
            self._shared_bulb["mic_brightness"] = bri
            self._shared_bulb["mic_sat_nudge"] = sat_nudge
            self._shared_bulb["mic_hue_nudge"] = hue_nudge
            if arc == "chaos":
                if mic_hue_override is not None:
                    self._shared_bulb["mic_hue_override"] = mic_hue_override
            else:
                self._shared_bulb["mic_hue_override"] = None

    def _send(self, params: dict) -> None:
        try:
            from pywizlight import PilotBuilder

            # Do not block the audio thread on UDP; Spotify uses a separate poll loop
            self.controller.fire_async(
                self.controller._bulb.turn_on(
                    PilotBuilder(
                        rgb=(params["r"], params["g"], params["b"]),
                        brightness=params["brightness"],
                    )
                )
            )
        except Exception as e:
            print(f"[MicSync] Bulb send error: {e}")


def is_available() -> bool:
    return sd is not None
