"""
Configuration constants for Bulby app.

Secrets and local network values (bulb IP, Spotify) live in `.env` — see `.env.example`.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

# Bulb — set BULB_IP in .env (your WiZ bulb’s LAN address)
BULB_IP = os.environ.get("BULB_IP", "").strip()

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

# Quick action scenes (for shortcuts)
QUICK_ACTIONS = {
    "Night Mode": 14,  # Night Light scene
    "Red Light": 21,  # Red Light scene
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

# Keyboard shortcuts (macOS key codes)
SHORTCUTS = {
    "toggle": "t",
    "night_mode": "n",
    "red_light": "r",
}

# Menu icons/emojis
ICONS = {
    "on": "🟡",
    "off": "⚫",
    "night_mode": "🌙",
    "red_light": "🔴",
    "brightness": "💡",
    "color_temp": "🌡️",
    "connected": "●",
    "disconnected": "○",
}
