#!/usr/bin/env python3
"""
Bulby - macOS Menu Bar App for WiZ Smart Bulb Control
Main entry point.
"""

import sys

from app import BulbyApp
from config import BULB_IP

if __name__ == "__main__":
    if not BULB_IP:
        print("Bulby: set BULB_IP in your .env file (copy .env.example to .env).")
        sys.exit(1)
    BulbyApp(BULB_IP).run()
