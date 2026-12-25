# SPDX-License-Identifier: GPL-3.0-or-later
"""Lengths as people type and read them. The app measures in metres everywhere: a plain number is metres, and a unit after it
says otherwise ("5mm", "2 cm", "3ft")."""

from __future__ import annotations

import math
import re

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "km": 1000.0, "in": 0.0254, '"': 0.0254, "ft": 0.3048, "'": 0.3048}
_TYPED = re.compile(r"""\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*(mm|cm|km|m|in|ft|"|')?\s*""")
_PART = re.compile(r"""\s*[+-]?\d*(?:[.,]\d*)?(?:[eE][+-]?\d*)?\s*(?:m|c|k|i|f|mm|cm|km|in|ft|"|')?\s*""")


def parse(text: str) -> float | None:
    """The length typed, in metres; None when it is no length."""
    m = _TYPED.fullmatch(text)
    if m is None:
        return None
    v = float(m[1].replace(",", ".")) * UNITS[m[2] or "m"]
    return v if math.isfinite(v) else None


def begun(text: str) -> bool:
    """Whether ``text`` can still become a length ("5c" on the way to "5cm")."""
    return _PART.fullmatch(text) is not None


def words(v: float, sign: bool = False) -> str:
    """A length to read: millimetres under a centimetre, centimetres under a metre, else metres, as Blender shows them."""
    a = abs(v)
    k, unit, places = (1000.0, "mm", 2) if a < 0.01 else (100.0, "cm", 2) if a < 1.0 else (1.0, "m", 3)
    return f"{v * k:{'+' if sign else ''}.{places}f} {unit}"
