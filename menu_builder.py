"""
Menu builder for Bulby app with improved UI/UX structure.
"""

import rumps

from config import (
    BRIGHTNESS_LEVELS,
    COLOR_TEMPS,
    ICONS,
    QUICK_ACTIONS,
    SCENES,
    SHORTCUTS,
)


class MenuBuilder:
    """Builds and manages the menu structure with improved UX."""

    def __init__(self, app, controller):
        self.app = app
        self.controller = controller
        self.status_item = None
        self.toggle_item = None
        self.night_mode_item = None
        self.red_light_item = None
        self.brightness_items = {}
        self.colortemp_items = {}
        self.scene_items = {}
        self.refresh_item = None
        self.quit_item = None

    def build_menu(self):
        """Build the complete menu structure."""
        # Status item (non-clickable)
        self.status_item = rumps.MenuItem("Status: Unknown")
        self.status_item.set_callback(None)

        # Quick Actions section
        self.toggle_item = rumps.MenuItem(
            f"Toggle On/Off\t⌘{SHORTCUTS['toggle'].upper()}",
            callback=self.app._toggle,
        )
        self.night_mode_item = rumps.MenuItem(
            f"{ICONS['night_mode']} Night Mode\t⌘{SHORTCUTS['night_mode'].upper()}",
            callback=self.app._set_night_mode,
        )
        self.red_light_item = rumps.MenuItem(
            f"{ICONS['red_light']} Red Light\t⌘{SHORTCUTS['red_light'].upper()}",
            callback=self.app._set_red_light,
        )

        # Brightness submenu
        brightness_items = []
        for label in BRIGHTNESS_LEVELS.keys():
            item = rumps.MenuItem(label, callback=self.app._set_brightness)
            brightness_items.append(item)
            self.brightness_items[label] = item
        self.brightness_menu = rumps.MenuItem(f"{ICONS['brightness']} Brightness")
        self.brightness_menu.update(brightness_items)

        # Color temp submenu
        colortemp_items = []
        for label in COLOR_TEMPS.keys():
            item = rumps.MenuItem(label, callback=self.app._set_colortemp)
            colortemp_items.append(item)
            self.colortemp_items[label] = item
        self.colortemp_menu = rumps.MenuItem(f"{ICONS['color_temp']} Color Temperature")
        self.colortemp_menu.update(colortemp_items)

        # Scenes submenu
        scene_items = []
        for label in SCENES.keys():
            item = rumps.MenuItem(label, callback=self.app._set_scene)
            scene_items.append(item)
            self.scene_items[label] = item
        self.scenes_menu = rumps.MenuItem("Scenes")
        self.scenes_menu.update(scene_items)

        # System actions
        self.refresh_item = rumps.MenuItem("Refresh", callback=self.app._refresh)
        self.quit_item = rumps.MenuItem("Quit", callback=self.app._quit)

        # Build final menu with proper grouping
        self.app.menu = [
            self.status_item,
            None,  # Separator
            self.toggle_item,
            self.night_mode_item,
            self.red_light_item,
            None,  # Separator
            self.brightness_menu,
            None,  # Separator
            self.colortemp_menu,
            None,  # Separator
            self.scenes_menu,
            None,  # Separator
            self.refresh_item,
            self.quit_item,
        ]

    def update_status_display(self, status: dict):
        """Update the status item with current bulb state."""
        if not status.get("connected"):
            self.status_item.title = f"Status: Disconnected {ICONS['disconnected']}"
            return

        is_on = status.get("on", False)
        brightness = status.get("brightness") or 0

        if is_on:
            brightness_pct = int(brightness / 255 * 100) if brightness else 0
            colortemp = status.get("colortemp")
            temp_str = f" | {colortemp}K" if colortemp else ""
            self.status_item.title = (
                f"Status: ON ({brightness_pct}%){temp_str} {ICONS['connected']}"
            )
        else:
            self.status_item.title = f"Status: OFF {ICONS['disconnected']}"

    def update_active_states(self, status: dict):
        """Update checkmarks for active brightness, color temp, and scenes."""
        # Clear all checkmarks first
        for item in self.brightness_items.values():
            item.state = 0
        for item in self.colortemp_items.values():
            item.state = 0
        for item in self.scene_items.values():
            item.state = 0

        if not status.get("connected") or not status.get("on"):
            return

        # Update brightness checkmark
        brightness = status.get("brightness") or 0
        brightness_pct = int(brightness / 255 * 100) if brightness else 0
        # Find closest brightness level
        closest_brightness = min(
            BRIGHTNESS_LEVELS.items(),
            key=lambda x: abs(x[1] - brightness),
        )
        if abs(closest_brightness[1] - brightness) < 20:  # Within tolerance
            if closest_brightness[0] in self.brightness_items:
                self.brightness_items[closest_brightness[0]].state = 1

        # Update color temp checkmark
        colortemp = status.get("colortemp")
        if colortemp:
            # Find closest color temp
            closest_temp = min(
                COLOR_TEMPS.items(),
                key=lambda x: abs(x[1] - colortemp),
            )
            if abs(closest_temp[1] - colortemp) < 500:  # Within tolerance
                if closest_temp[0] in self.colortemp_items:
                    self.colortemp_items[closest_temp[0]].state = 1

        # Update scene checkmark (if scene info is available)
        scene = status.get("scene")
        if scene:
            # Map scene ID to scene name
            scene_name = next(
                (name for name, sid in SCENES.items() if sid == scene),
                None,
            )
            if scene_name and scene_name in self.scene_items:
                self.scene_items[scene_name].state = 1

    def set_menu_enabled(self, enabled: bool):
        """Enable or disable menu items based on connection status."""
        self.toggle_item.set_callback(self.app._toggle if enabled else None)
        self.night_mode_item.set_callback(
            self.app._set_night_mode if enabled else None
        )
        self.red_light_item.set_callback(
            self.app._set_red_light if enabled else None
        )
