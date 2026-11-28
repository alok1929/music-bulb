"""
Main application for Bulby menu bar app.
"""

import threading
import time
from pathlib import Path
from typing import Optional

import rumps

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from config import BRIGHTNESS_LEVELS, COLOR_TEMPS, ICONS, POLL_INTERVAL, QUICK_ACTIONS, SCENES
from controller import BulbController
from menu_builder import MenuBuilder

# ---------------------------------------------------------------------------
# Spotify sync (optional — only active when credentials are configured)
# ---------------------------------------------------------------------------
try:
    from spotify_config import SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, SPOTIFY_REFRESH_TOKEN
    from spotify_sync import SpotifySync, build_wiz_color
    _SPOTIFY_AVAILABLE = bool(SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET and SPOTIFY_REFRESH_TOKEN)
except ImportError:
    _SPOTIFY_AVAILABLE = False
    build_wiz_color = None  # type: ignore

try:
    from mic_sync import MicSync, is_available as _mic_sync_is_available
    _MIC_AVAILABLE = _mic_sync_is_available()
except ImportError:
    _MIC_AVAILABLE = False
    MicSync = None  # type: ignore


class BulbyApp(rumps.App):
    """Menu bar application for WiZ bulb control with improved UI/UX."""

    def __init__(self, bulb_ip: str):
        super().__init__("Bulby", icon=None, quit_button=None)
        self.controller = BulbController(bulb_ip)
        self.menu_builder = MenuBuilder(self, self.controller)
        self._is_on = False
        self._brightness = 0
        self._current_scene = None

        # Spotify sync state
        self._spotify_sync: "SpotifySync | None" = None
        self._spotify_active = False

        # Microphone sync state
        self._mic_sync = None
        self._mic_active = False

        # Shared bulb params when Spotify + Mic run together (merge sender @ 8 Hz)
        self._bulb_shared_lock = threading.Lock()
        self._bulb_shared = {
            "hue_arc": 200.0,
            "sat_base": 0.65,
            "mic_brightness": 128,
            "mic_sat_nudge": 0.0,
            "mic_hue_nudge": 0.0,
            "mic_hue_override": None,
        }
        self._merge_running = False
        self._merge_thread: Optional[threading.Thread] = None

        # Build menu
        self.menu_builder.build_menu()
        self._inject_audio_menu()

        # Update icon based on initial state
        self._update_status()

        # Start background status polling
        self.timer = rumps.Timer(self._poll_status, POLL_INTERVAL)
        self.timer.start()

    # ------------------------------------------------------------------
    # Spotify menu injection
    # ------------------------------------------------------------------

    def _inject_audio_menu(self):
        """Add Spotify + microphone sync items above Quit."""
        if _SPOTIFY_AVAILABLE:
            self._spotify_item = rumps.MenuItem(
                "🎵  Sync with Spotify",
                callback=self._toggle_spotify,
            )
        else:
            self._spotify_item = rumps.MenuItem(
                "🎵  Spotify Sync (configure .env)",
                callback=None,
            )
            self._spotify_item.set_callback(None)

        if _MIC_AVAILABLE:
            self._mic_item = rumps.MenuItem(
                "🎤  Music & speech (mic)",
                callback=self._toggle_mic,
            )
        else:
            self._mic_item = rumps.MenuItem(
                "🎤  Mic sync (pip install sounddevice numpy)",
                callback=None,
            )
            self._mic_item.set_callback(None)

        # Order bottom: Quit ← mic ← Spotify ← separator (insert_before stacks upward)
        self.menu.insert_before("Quit", self._mic_item)
        self.menu.insert_before("Quit", self._spotify_item)
        self.menu.insert_before("Quit", rumps.separator)

    # ------------------------------------------------------------------
    # Spotify callbacks
    # ------------------------------------------------------------------

    def _toggle_spotify(self, sender):
        """Toggle Spotify sync on/off."""
        if not _SPOTIFY_AVAILABLE:
            rumps.alert(
                "Spotify not configured",
                "Copy .env.example to .env and add SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, and SPOTIFY_REFRESH_TOKEN.",
            )
            return

        if self._spotify_active:
            self._stop_spotify()
        else:
            self._start_spotify()

    def _start_spotify(self):
        """Start Spotify sync."""
        combined = bool(self._mic_active)
        self._spotify_sync = SpotifySync(
            controller=self.controller,
            client_id=SPOTIFY_CLIENT_ID,
            client_secret=SPOTIFY_CLIENT_SECRET,
            refresh_token=SPOTIFY_REFRESH_TOKEN,
            on_track_change=self._on_track_change,
            combined_mode=combined,
            shared_bulb=self._bulb_shared if combined else None,
            bulb_lock=self._bulb_shared_lock if combined else None,
        )
        self._spotify_sync.start()
        self._spotify_active = True
        self._spotify_item.title = "🎵  Spotify Sync: ON ✓"
        if combined and self._mic_sync is not None:
            self._mic_sync.set_spotify_sync(self._spotify_sync)
            self._mic_sync.set_combined_mode(
                True, self._bulb_shared, self._bulb_shared_lock
            )
            self._start_merge_sender()
        # Pause normal status polling so it doesn't override Spotify colors
        self.timer.stop()

    def _stop_spotify(self):
        """Stop Spotify sync and resume normal polling."""
        self._stop_merge_sender()
        if self._mic_active and self._mic_sync is not None:
            self._mic_sync.set_combined_mode(False)
        if self._spotify_sync:
            self._spotify_sync.stop()
            self._spotify_sync = None
        self._spotify_active = False
        self._spotify_item.title = "🎵  Sync with Spotify"
        self._current_track_item = None
        # Resume normal polling if nothing else holds the bulb
        if not self._mic_active:
            self.timer.start()
            self._update_status()

    # ------------------------------------------------------------------
    # Microphone sync
    # ------------------------------------------------------------------

    def _toggle_mic(self, _):
        if not _MIC_AVAILABLE:
            rumps.alert(
                "Microphone sync unavailable",
                "Install dependencies in your venv:\n  pip install sounddevice numpy\n\n"
                "Then restart Bulby. Grant microphone access when macOS asks.",
            )
            return
        if self._mic_active:
            self._stop_mic()
        else:
            self._start_mic()

    def _start_mic(self):
        """Start microphone-driven colours."""
        assert MicSync is not None
        combined = bool(self._spotify_active)
        self._mic_sync = MicSync(
            self.controller,
            spotify_sync_ref=self._spotify_sync if combined else None,
            combined_mode=combined,
            shared_bulb=self._bulb_shared if combined else None,
            bulb_lock=self._bulb_shared_lock if combined else None,
        )
        if combined and self._spotify_sync is not None:
            self._spotify_sync.set_combined_mode(
                True, self._bulb_shared, self._bulb_shared_lock
            )
            self._mic_sync.set_spotify_sync(self._spotify_sync)
            self._start_merge_sender()
        self._mic_sync.start()
        self._mic_active = True
        self._mic_item.title = "🎤  Music & speech: ON ✓"
        self.timer.stop()

    def _stop_mic(self):
        """Stop microphone sync and resume polling."""
        self._stop_merge_sender()
        if self._spotify_active and self._spotify_sync is not None:
            self._spotify_sync.set_combined_mode(False)
        if self._mic_sync:
            self._mic_sync.stop()
            self._mic_sync = None
        self._mic_active = False
        self._mic_item.title = "🎤  Music & speech (mic)"
        if not self._spotify_active:
            self.timer.start()
            self._update_status()
        else:
            self.timer.stop()

    def _start_merge_sender(self) -> None:
        """Single 8 Hz sender when both Spotify and mic are active."""
        if not (self._spotify_active and self._mic_active):
            return
        if self._merge_running:
            return
        self._merge_running = True
        self._merge_thread = threading.Thread(target=self._merge_bulb_loop, daemon=True)
        self._merge_thread.start()

    def _stop_merge_sender(self) -> None:
        self._merge_running = False
        if self._merge_thread is not None:
            self._merge_thread.join(timeout=2.5)
        self._merge_thread = None

    def _merge_bulb_loop(self) -> None:
        if build_wiz_color is None:
            return
        from pywizlight import PilotBuilder

        gap_s = 0.125  # max 8 commands/sec
        while self._merge_running and self._spotify_active and self._mic_active:
            with self._bulb_shared_lock:
                override = self._bulb_shared["mic_hue_override"]
                h_arc = float(self._bulb_shared["hue_arc"])
                h_nudge = float(self._bulb_shared["mic_hue_nudge"])
                sat_b = float(self._bulb_shared["sat_base"])
                sat_n = float(self._bulb_shared["mic_sat_nudge"])
                bri = int(self._bulb_shared["mic_brightness"])

            if override is not None:
                hue = float(override) % 360.0
            else:
                hue = (h_arc + h_nudge) % 360.0
            sat = max(0.0, min(1.0, sat_b + sat_n))
            bri = max(0, min(255, bri))

            params = build_wiz_color(hue, sat, bri)
            try:
                self.controller._run_async(
                    self.controller._bulb.turn_on(
                        PilotBuilder(
                            rgb=(params["r"], params["g"], params["b"]),
                            brightness=params["brightness"],
                        )
                    )
                )
            except Exception as e:
                print(f"[Bulby] Merge bulb send error: {e}")
            time.sleep(gap_s)

    def _on_track_change(self, title: str, artist: str):
        """Called by SpotifySync when the track changes."""
        # Truncate long titles for menu display
        label = f"  ♪ {title[:28]}{'…' if len(title) > 28 else ''} — {artist[:18]}{'…' if len(artist) > 18 else ''}"
        # We store it as a subtitle under the Spotify item if possible
        # (rumps doesn't support subtitles natively, so we update the title)
        # Show a brief notification instead
        rumps.notification(
            title="Bulby · Now Playing",
            subtitle=title,
            message=f"{artist} · colour synced 🎨",
            sound=False,
        )

    # ------------------------------------------------------------------
    # Status / polling
    # ------------------------------------------------------------------

    def _update_icon(self, is_on: bool):
        """Update menu bar icon based on bulb state."""
        self.title = ICONS["on"] if is_on else ICONS["off"]

    def _update_status(self):
        """Update status display and menu states."""
        status = self.controller.get_status()

        if not status.get("connected"):
            self.menu_builder.update_status_display(status)
            self.menu_builder.set_menu_enabled(False)
            self._update_icon(False)
            return

        self.menu_builder.set_menu_enabled(True)
        self._is_on = status.get("on", False)
        self._brightness = status.get("brightness") or 0
        self._current_scene = status.get("scene")

        self.menu_builder.update_status_display(status)
        self.menu_builder.update_active_states(status)
        self._update_icon(self._is_on)

    def _poll_status(self, _):
        """Background polling callback — skipped when Spotify or mic sync is active."""
        if not self._spotify_active and not self._mic_active:
            self._run_in_thread(self._update_status)

    def _run_in_thread(self, func, *args):
        """Run function in background thread to avoid blocking UI."""
        thread = threading.Thread(target=func, args=args, daemon=True)
        thread.start()

    # ------------------------------------------------------------------
    # Bulb control callbacks (unchanged)
    # ------------------------------------------------------------------

    def _toggle(self, _):
        def do_toggle():
            self.controller.toggle()
            self._update_status()
        self._run_in_thread(do_toggle)

    def _set_night_mode(self, _):
        def do_set():
            scene_id = QUICK_ACTIONS["Night Mode"]
            self.controller.set_scene(scene_id)
            self._update_status()
        self._run_in_thread(do_set)

    def _set_red_light(self, _):
        def do_set():
            scene_id = QUICK_ACTIONS["Red Light"]
            self.controller.set_scene(scene_id)
            self._update_status()
        self._run_in_thread(do_set)

    def _set_brightness(self, sender):
        brightness = BRIGHTNESS_LEVELS.get(sender.title, 128)
        def do_set():
            self.controller.set_brightness(brightness)
            self._update_status()
        self._run_in_thread(do_set)

    def _set_colortemp(self, sender):
        temp = COLOR_TEMPS.get(sender.title, 4000)
        def do_set():
            self.controller.set_colortemp(temp)
            self._update_status()
        self._run_in_thread(do_set)

    def _set_scene(self, sender):
        scene_id = SCENES.get(sender.title, 6)
        def do_set():
            self.controller.set_scene(scene_id)
            self._update_status()
        self._run_in_thread(do_set)

    def _refresh(self, _):
        self._run_in_thread(self._update_status)

    def _quit(self, _):
        if self._spotify_active:
            self._stop_spotify()
        if self._mic_active:
            self._stop_mic()
        self.controller.shutdown()
        rumps.quit_application()