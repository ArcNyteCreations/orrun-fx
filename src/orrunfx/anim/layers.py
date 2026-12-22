# SPDX-License-Identifier: GPL-3.0-or-later
"""A character's own animation layers and frame spans (docs/plans/animation-tools.md T3): plain data, in frames.

A layer is the store's ({name, mode, weight, mute, channels}), its channels named without the character. On one
channel at one frame every layer is linear in what lies under it, so a stack comes down to ``gain * value + offset``:
playing applies it, and an edit made on the pose the animator sees runs it backwards to find the key underneath.
"""

from __future__ import annotations

import math

from . import curve as C
from . import store as S

LOCKED = 0.05  # a stack that lets less than this of the keys through cannot be edited through


def check(layers: list) -> list[dict]:
    """Checked copies; names are unique."""
    st = {"channels": {}, "layers": [dict(ly, channels={f"c/{p}": ch for p, ch in dict(ly.get("channels") or {}).items()})
                                     for ly in layers]}  # fmt: skip
    out = [dict(ly, channels={p[2:]: ch for p, ch in ly["channels"].items()}) for ly in S.check(st)["layers"]]
    names = [ly["name"] for ly in out]
    if len(set(names)) != len(names):
        raise S.StoreError(f"two layers share a name: {names}")
    return out


def check_spans(spans: list, contact: bool = False) -> list[dict]:
    out = []
    for x in spans:
        a, b = float(x["start"]), float(x["end"])
        if not (math.isfinite(a) and math.isfinite(b) and b > a):
            raise S.StoreError(f"a span needs an end after its start; got {x['start']} to {x['end']}")
        d: dict = {"start": a, "end": b}
        if contact:
            state = x.get("state", "hold")
            if state not in ("hold", "free"):
                raise S.StoreError(f"a contact is 'hold' or 'free'; got {state!r}")
            d = {"joint": str(x["joint"]), **d, "state": state}
        out.append(d)
    return sorted(out, key=lambda d: (d["start"], d["end"], d.get("joint", "")))


def rescale(layers: list, factor: float) -> list[dict]:
    st = S.rescale_fps({"channels": {}, "layers": layers}, 1.0, factor)
    return st["layers"]


def targets(layers: list) -> set[str]:
    return {p for ly in layers if not ly.get("mute") for p in ly["channels"]}


def affine(layers: list, target: str, frame: float) -> tuple[float, float]:
    """(gain, offset) of the whole stack on channel ``target`` at ``frame``."""
    a, b = 1.0, 0.0
    for ly in layers:
        ch = None if ly.get("mute") else ly["channels"].get(target)
        if ch is None or not C.channel_parts(ch)[0]:
            continue
        w, v = float(ly.get("weight", 1.0)), float(C.sample(ch, frame)[0])
        if ly.get("mode", "add") == "add":
            b += w * v
        else:
            a, b = a * (1.0 - w), b * (1.0 - w) + w * v
    return a, b
