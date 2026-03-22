"""
Bulb controller for async communication with WiZ bulb.
"""

import asyncio
import concurrent.futures
import threading
from typing import Optional

from pywizlight import wizlight, PilotBuilder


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

    def fire_async(self, coro):
        """Schedule a coroutine on the bulb loop without blocking the caller (for real-time paths)."""
        if self._loop is None:
            return

        def _log_err(fut: concurrent.futures.Future) -> None:
            try:
                fut.result()
            except Exception as e:
                print(f"fire_async error: {e}")

        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        fut.add_done_callback(_log_err)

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
            "scene": state.get_scene() if hasattr(state, "get_scene") else None,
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

    async def _set_rgb_async(self, r: int, g: int, b: int, brightness: int) -> bool:
        """Set RGB color (async)."""
        if self._bulb is None:
            return False
        r = max(0, min(255, r))
        g = max(0, min(255, g))
        b = max(0, min(255, b))
        brightness = max(0, min(255, brightness))
        await self._bulb.turn_on(PilotBuilder(rgb=(r, g, b), brightness=brightness))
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

    def set_rgb(self, r: int, g: int, b: int, brightness: int = 255) -> bool:
        """Set RGB color (0–255 per channel)."""
        try:
            return self._run_async(self._set_rgb_async(r, g, b, brightness))
        except Exception as e:
            print(f"Error setting RGB: {e}")
            return False

    def shutdown(self):
        """Shutdown the event loop and cleanup."""
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None:
                self._thread.join(timeout=2)
