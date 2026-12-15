"""Tracepoint brand assets: the product name, tagline and logo files."""

from __future__ import annotations

from pathlib import Path

NAME = "Tracepoint"
TAGLINE = "From anomaly to source."

ASSETS = Path(__file__).parent / "assets"
LOGO = ASSETS / "tracepoint-logo.png"  # colour, on a dark background (screens)
LOGO_MONO = ASSETS / "tracepoint-logo-mono.png"  # white on black
LOGO_PRINT = ASSETS / "tracepoint-logo-print.png"  # black on white (PDF reports)
MARK = ASSETS / "tracepoint-mark.png"  # symbol only (browser tab, app icon)
