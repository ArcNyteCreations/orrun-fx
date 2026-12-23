# SPDX-License-Identifier: GPL-3.0-or-later
"""One muscle or fat deposit with settings of its own, on top of the whole body's."""

from __future__ import annotations

from . import bust
from .shapes import MUSCLES, PASSIVE

MUSCLE_LIMITS = {"size": (0.7, 1.3), "firmness": (0.25, 4.0), "strength": (0.0, 2.0)}
MUSCLE_USUAL = {"size": 1.0, "firmness": 1.0, "strength": 1.0}
OWN = {n for n in MUSCLES if not any(k in n.lower() for k in PASSIVE)}


def limits(name: str) -> dict:
    """setting -> (least, most) of a part; KeyError for a name that is no part."""
    if name in bust.NAMES:
        return bust.LIMITS
    if name == bust.GROIN:
        return bust.GROIN_LIMITS
    if name in OWN:
        return MUSCLE_LIMITS
    raise KeyError(name)


def usual(name: str) -> dict:
    return bust.USUAL if name in bust.NAMES else bust.GROIN_USUAL if name == bust.GROIN else MUSCLE_USUAL


def other_side(name: str) -> str:
    """The same part on the other side of the body; itself for one in the middle."""
    swap = {"Left": "Right", "Right": "Left", "left": "right", "right": "left"}
    return " ".join(swap.get(w, w) for w in name.split(" "))


def checked(parts: dict) -> dict:
    """Every part's own settings, held to their limits; what equals the usual is left out."""
    out = {}
    for name, values in parts.items():
        try:
            lim = limits(name)
        except KeyError:
            raise ValueError(f"no muscle or fat deposit named {name!r}") from None
        for k, v in values.items():
            if k not in lim:
                raise ValueError(f"{name} has no setting {k!r} (it has {', '.join(lim)})")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lim[k][0] <= v <= lim[k][1]:
                raise ValueError(f"{name}: {k} must be between {lim[k][0]:g} and {lim[k][1]:g}, not {v!r}")
        own = {k: float(v) for k, v in values.items() if float(v) != usual(name)[k]}
        if own:
            out[name] = own
    return out
