#!/usr/bin/env python3
"""
Quick WiZ bulb test: set a solid RGB color (no Spotify).

Run from project root with venv active:
    python test_bulb_color.py

Uses BULB_IP from config (set in `.env`).
"""

from config import BULB_IP
from controller import BulbController


def main():
    print(f"Connecting to bulb at {BULB_IP} …")
    c = BulbController(BULB_IP)

    status = c.get_status()
    if not status.get("connected"):
        print("Could not reach the bulb. Check BULB_IP in .env and your network.")
        c.shutdown()
        return

    print("Status OK. Setting colour to magenta (red + blue) …")
    ok = c.set_rgb(255, 0, 255, brightness=220)
    if ok:
        print("Success — bulb should show magenta.")
    else:
        print("set_rgb failed (see errors above).")

    c.shutdown()


if __name__ == "__main__":
    main()
