#!/usr/bin/env python3
"""
Bulby - macOS Menu Bar App for WiZ Smart Bulb Control
"""

import asyncio
import threading
from typing import Optional

import rumps
from pywizlight import wizlight, PilotBuilder

from config import BULB_IP

# Configuration
POLL_INTERVAL = 30  # seconds

# Scene IDs from pywizlight
SCENES = {
    "Cozy": 6,
    "Romance": 2,
    "Red Light": 21,
    "Daylight": 9,
    "Night Light": 14,
    "Focus": 12,
}

# Brightness levels (percentage to 0-255 mapping)
BRIGHTNESS_LEVELS = {
    "25%": 64,
    "50%": 128,
    "75%": 191,
    "100%": 255,
}

# Color temperatures
COLOR_TEMPS = {
    "Warm (2700K)": 2700,
    "Neutral (4000K)": 4000,
    "Cool (6500K)": 6500,
}


class BulbController:
    """Handles async communication with WiZ bulb using a persistent event loop."""

    def __init__(self, ip: str):
        self.ip = ip
        self._last_state: Optional[bool] = None
        self._bulb: Optional[wizlight] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._start_event_loop()

    def _start_event_loop(self):
        """Start a persistent event loop in a background thread."""
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        # Initialize the bulb instance in the event loop
        self._run_async(self._init_bulb())

    def _run_loop(self):
        """Run the event loop forever in the background thread."""
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run_async(self, coro):
        """Run a coroutine in the persistent event loop and wait for result."""
        if self._loop is None:
            raise RuntimeError("Event loop not initialized")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=10)

    async def _init_bulb(self):
        """Initialize the wizlight instance."""
        self._bulb = wizlight(self.ip)

    async def _get_status_async(self) -> dict:
        """Get current bulb status (async)."""
        if self._bulb is None:
            return {"connected": False}
        state = await self._bulb.updateState()
        if state is None:
            return {"connected": False}
        return {
            "connected": True,
            "on": state.get_state(),
            "brightness": state.get_brightness(),
            "colortemp": state.get_colortemp(),
        }

    async def _toggle_async(self) -> bool:
        """Toggle bulb on/off (async). Returns new state."""
        if self._bulb is None:
            return False
        state = await self._bulb.updateState()
        if state and state.get_state():
            await self._bulb.turn_off()
            return False
        else:
            await self._bulb.turn_on()
            return True

    async def _set_brightness_async(self, brightness: int) -> bool:
        """Set brightness (async)."""
        if self._bulb is None:
            return False
        await self._bulb.turn_on(PilotBuilder(brightness=brightness))
        return True

    async def _set_colortemp_async(self, temp: int) -> bool:
        """Set color temperature (async)."""
        if self._bulb is None:
            return False
        await self._bulb.turn_on(PilotBuilder(colortemp=temp))
        return True

    async def _set_scene_async(self, scene_id: int) -> bool:
        """Set scene (async)."""
        if self._bulb is None:
            return False
        await self._bulb.turn_on(PilotBuilder(scene=scene_id))
        return True

    def get_status(self) -> dict:
        """Get current bulb status."""
        try:
            return self._run_async(self._get_status_async())
        except Exception as e:
            print(f"Error getting status: {e}")
            return {"connected": False}

    def toggle(self) -> bool:
        """Toggle bulb on/off. Returns new state."""
        try:
            return self._run_async(self._toggle_async())
        except Exception as e:
            print(f"Error toggling: {e}")
            return False

    def set_brightness(self, brightness: int) -> bool:
        """Set brightness (0-255)."""
        try:
            return self._run_async(self._set_brightness_async(brightness))
        except Exception as e:
            print(f"Error setting brightness: {e}")
            return False

    def set_colortemp(self, temp: int) -> bool:
        """Set color temperature in Kelvin."""
        try:
            return self._run_async(self._set_colortemp_async(temp))
        except Exception as e:
            print(f"Error setting color temp: {e}")
            return False

    def set_scene(self, scene_id: int) -> bool:
        """Set scene by ID."""
        try:
            return self._run_async(self._set_scene_async(scene_id))
        except Exception as e:
            print(f"Error setting scene: {e}")
            return False

    def shutdown(self):
        """Shutdown the event loop and cleanup."""
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=2)


class BulbyApp(rumps.App):
    """Menu bar application for WiZ bulb control."""

    def __init__(self):
        super().__init__("Bulby", icon=None, quit_button=None)
        self.controller = BulbController(BULB_IP)
        self._is_on = False
        self._brightness = 0

        # Build menu
        self._build_menu()

        # Update icon based on initial state
        self._update_status()

        # Start background status polling
        self.timer = rumps.Timer(self._poll_status, POLL_INTERVAL)
        self.timer.start()

    def _build_menu(self):
        """Build the menu structure."""
        self.status_item = rumps.MenuItem("Status: Unknown")
        self.status_item.set_callback(None)  # Not clickable

        self.toggle_item = rumps.MenuItem("Toggle On/Off", callback=self._toggle)

        # Brightness submenu
        brightness_items = [
            rumps.MenuItem(label, callback=self._set_brightness)
            for label in BRIGHTNESS_LEVELS.keys()
        ]
        self.brightness_menu = rumps.MenuItem("Brightness")
        self.brightness_menu.update(brightness_items)

        # Color temp submenu
        colortemp_items = [
            rumps.MenuItem(label, callback=self._set_colortemp)
            for label in COLOR_TEMPS.keys()
        ]
        self.colortemp_menu = rumps.MenuItem("Color Temp")
        self.colortemp_menu.update(colortemp_items)

        # Scenes submenu
        scene_items = [
            rumps.MenuItem(label, callback=self._set_scene)
            for label in SCENES.keys()
        ]
        self.scenes_menu = rumps.MenuItem("Scenes")
        self.scenes_menu.update(scene_items)

        # Refresh and Quit
        self.refresh_item = rumps.MenuItem("Refresh", callback=self._refresh)
        self.quit_item = rumps.MenuItem("Quit", callback=self._quit)

        # Build final menu
        self.menu = [
            self.status_item,
            None,  # Separator
            self.toggle_item,
            None,
            self.brightness_menu,
            None,
            self.colortemp_menu,
            None,
            self.scenes_menu,
            None,
            self.refresh_item,
            self.quit_item,
        ]

    def _update_icon(self, is_on: bool):
        """Update menu bar icon based on bulb state."""
        self.title = "🟡" if is_on else "⚫"

    def _update_status(self):
        """Update status display."""
        status = self.controller.get_status()

        if not status.get("connected"):
            self.status_item.title = "Status: Disconnected"
            self._update_icon(False)
            return

        self._is_on = status.get("on", False)
        self._brightness = status.get("brightness") or 0

        if self._is_on:
            brightness_pct = int(self._brightness / 255 * 100) if self._brightness else 0
            self.status_item.title = f"Status: ON ({brightness_pct}%)"
        else:
            self.status_item.title = "Status: OFF"

        self._update_icon(self._is_on)

    def _poll_status(self, _):
        """Background polling callback."""
        self._run_in_thread(self._update_status)

    def _run_in_thread(self, func, *args):
        """Run function in background thread to avoid blocking UI."""
        thread = threading.Thread(target=func, args=args, daemon=True)
        thread.start()

    def _toggle(self, _):
        """Toggle bulb on/off."""
        def do_toggle():
            self.controller.toggle()
            self._update_status()
        self._run_in_thread(do_toggle)

    def _set_brightness(self, sender):
        """Set brightness from menu selection."""
        brightness = BRIGHTNESS_LEVELS.get(sender.title, 128)
        def do_set():
            self.controller.set_brightness(brightness)
            self._update_status()
        self._run_in_thread(do_set)

    def _set_colortemp(self, sender):
        """Set color temperature from menu selection."""
        temp = COLOR_TEMPS.get(sender.title, 4000)
        def do_set():
            self.controller.set_colortemp(temp)
            self._update_status()
        self._run_in_thread(do_set)

    def _set_scene(self, sender):
        """Set scene from menu selection."""
        scene_id = SCENES.get(sender.title, 6)
        def do_set():
            self.controller.set_scene(scene_id)
            self._update_status()
        self._run_in_thread(do_set)

    def _refresh(self, _):
        """Manual refresh."""
        self._run_in_thread(self._update_status)

    def _quit(self, _):
        """Quit the application."""
        self.controller.shutdown()
        rumps.quit_application()


if __name__ == "__main__":
    BulbyApp().run()
