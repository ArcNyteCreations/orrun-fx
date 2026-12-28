# SPDX-License-Identifier: GPL-3.0-or-later
"""Lengths as people type and read them. The app measures in metres everywhere; the scene's Units say how they are shown,
and what a plain number typed is. A unit after it says otherwise ("5mm", "2 cm", "3ft")."""

from __future__ import annotations

import math
import re

UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "km": 1000.0, "in": 0.0254, '"': 0.0254, "ft": 0.3048, "'": 0.3048, "mi": 1609.344}
# Scene > Units: the length units of each system, by the name shown; the first is the one a system starts with
SYSTEMS = {"metric": {"m": "Meters", "km": "Kilometers", "cm": "Centimeters", "mm": "Millimeters"},
           "imperial": {"ft": "Feet", "mi": "Miles", "in": "Inches"}, "none": {"": "None"}}  # fmt: skip
NAMES = {k: name for units in SYSTEMS.values() for k, name in units.items()}
_shown = "m"
_TYPED = re.compile(r"""\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*(mm|cm|km|mi|m|in|ft|"|')?\s*""")
_PART = re.compile(r"""\s*[+-]?\d*(?:[.,]\d*)?(?:[eE][+-]?\d*)?\s*(?:m|c|k|i|f|mm|cm|km|mi|in|ft|"|')?\s*""")


def system_of(unit: str) -> str:
    return next(k for k, units in SYSTEMS.items() if unit in units)


def use(unit: str) -> None:
    """Show lengths in this unit from now on ("": bare numbers, in metres)."""
    global _shown
    if unit not in NAMES:
        raise ValueError(f"no length unit {unit!r}")
    _shown = unit


def shown() -> str:
    return _shown


def size() -> float:
    """Metres in one of the unit shown."""
    return UNITS.get(_shown, 1.0)


def places(metres: int) -> int:
    """Decimals that say as much in the unit shown as ``metres`` do in metres."""
    return max(0, metres + math.ceil(math.log10(size()) - 1e-9))


def parse(text: str) -> float | None:
    """The length typed, in metres; None when it is no length."""
    m = _TYPED.fullmatch(text)
    if m is None:
        return None
    v = float(m[1].replace(",", ".")) * (UNITS[m[2]] if m[2] else size())
    return v if math.isfinite(v) else None


def begun(text: str) -> bool:
    """Whether ``text`` can still become a length ("5c" on the way to "5cm")."""
    return _PART.fullmatch(text) is not None


def words(v: float, sign: bool = False) -> str:
    """A length to read: millimetres under a centimetre, centimetres under a metre, else metres, as Blender shows them; or in the
    scene's own unit, where that is another."""
    if _shown != "m":
        return f"{v / size():{'+' if sign else ''}.{places(3) if _shown != 'mm' else 2}f} {_shown}".rstrip()
    a = abs(v)
    k, unit, digits = (1000.0, "mm", 2) if a < 0.01 else (100.0, "cm", 2) if a < 1.0 else (1.0, "m", 3)
    return f"{v * k:{'+' if sign else ''}.{digits}f} {unit}"
