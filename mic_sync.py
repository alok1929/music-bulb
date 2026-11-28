"""
Microphone-reactive WiZ bulb.

Silero VAD and YAMNet listen separately for speech and music. Music sets the
hue from the spectrum. Speech runs the dimmer and washes the colour toward
white. Talking over music keeps the music hue and lets the voice dip the lamp.

Requires: sounddevice, numpy, onnxruntime. macOS will prompt for microphone
access the first time.

When combined with SpotifySync, Spotify still owns the hue arc. Speech on the
mic washes that colour and takes brightness.
"""

from __future__ import annotations

import queue
import random
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np

from scene_listen import SceneListener, light_from_scene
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
        self._last_send = 0.0
        self._prev_bass_norm = 0.0  # smoothed bass follower for delta / hits
        self._level_peak_trail = 0.02  # auto-gain: recent loudness ceiling (solo mode)
        self._scene: Optional[SceneListener] = None
        self._scene_label = ""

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
        self._prev_bass_norm = 0.0
        self._level_peak_trail = 0.02
        self._scene_label = ""
        try:
            self._scene = SceneListener()
            self._scene.reset()
        except Exception as e:
            self._scene = None
            print(f"[MicSync] Speech/music models unavailable ({e}); using loudness only")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        mode = "combined" if self._combined_mode else "solo"
        ears = "Silero + YAMNet" if self._scene is not None else "loudness only"
        print(f"[MicSync] Started — {ears} ({mode}; grant mic access if prompted)")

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

        spec, freqs = self._spectrum(mono)
        scene = self._read_scene(mono)
        if scene is None:
            x = min(1.0, norm * 1.08)
            bri = int(18 + x * 237)
            params = build_wiz_color(200.0, 0.6, max(18, min(255, bri)))
        else:
            params = light_from_scene(
                scene["speech"], scene["music"], spec, freqs, norm
            )
            self._note_label(params["label"], scene["speech"], scene["music"])

        now = time.time()
        if now - self._last_send < self.MIN_SEND_GAP_S:
            return
        self._last_send = now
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

        scene = self._read_scene(mono)
        if scene is not None and scene["label"] in ("speech", "speech+music"):
            # Voice takes the dimmer and pulls Spotify's colour toward white.
            voice = float(np.clip(norm * 1.4, 0.0, 1.0))
            bri = int(max(floor_b, min(255, round(36 + voice * 219))))
            sat_nudge = -0.55
            hue_nudge = 0.0
            self._note_label(scene["label"], scene["speech"], scene["music"])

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

    def _spectrum(self, mono: np.ndarray):
        w = np.hanning(len(mono))
        spec = np.abs(np.fft.rfft(mono * w))
        freqs = np.fft.rfftfreq(len(mono), 1.0 / self.sample_rate)
        return spec, freqs

    def _read_scene(self, mono: np.ndarray) -> Optional[dict]:
        if self._scene is None:
            return None
        try:
            return self._scene.push(mono, self.sample_rate)
        except Exception as e:
            print(f"[MicSync] Scene listen error: {e}")
            self._scene = None
            return None

    def _note_label(self, label: str, speech: float, music: float) -> None:
        if label == self._scene_label:
            return
        self._scene_label = label
        print(f"[MicSync] {label}  speech={speech:.2f} music={music:.2f}")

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
