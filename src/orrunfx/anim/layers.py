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

NEAR = 1e-3  # frames: the same key
SHORTEST = 1.0  # frames: a live span shorter than this has nothing between its keys
LOCKED = 0.05  # a stack that lets less than this of the keys through cannot be edited through


def check(layers: list) -> list[dict]:
    """Checked copies; names are unique."""
    st = {"channels": {}, "layers": [dict(ly, channels={f"c/{p}": ch for p, ch in dict(ly.get("channels") or {}).items()})
                                     for ly in layers]}  # fmt: skip
    out = [dict(ly, channels={p[2:]: ch for p, ch in ly["channels"].items()}) for ly in S.check(st)["layers"]]
    names = [ly["name"] for ly in out]
    if len(set(names)) != len(names):
        raise S.StoreError(f"two layers share a name: {names}")
    for ly in out:
        for p, ch in ly["channels"].items():
            for k in C.channel_parts(ch)[0]:
                v = k["v"] if isinstance(k, dict) else k[1]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise S.StoreError(f"layer {ly['name']!r}, {p}: a key holds one number; got {v!r}")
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


def follow(live: list, old: list[float], new: list[float]) -> list[dict]:
    """Live spans after the keys went from frames ``old`` to ``new`` (sorted): an end goes where its key went (same
    number of keys: retimed) or, when its key is gone, on to the next key outwards; a key added inside splits the span."""
    if not live or len(old) == len(new) and all(abs(a - b) < NEAR for a, b in zip(old, new, strict=True)):
        return live
    retimed = len(old) == len(new)

    def to(f: float, side: int) -> float | None:
        if retimed:
            i = next((i for i, x in enumerate(old) if abs(x - f) < NEAR), None)
            if i is not None:
                return new[i]
        if any(abs(x - f) < NEAR for x in new):
            return f
        out = [x for x in new if (x - f) * side > 0]
        return (min(out) if side > 0 else max(out)) if out else None

    spans = set()
    for s in live:
        a, b = to(s["start"], -1), to(s["end"], 1)
        if a is None or b is None or b - a < NEAR:
            continue
        cuts = [a, *(x for x in new if a + NEAR < x < b - NEAR), b]
        spans |= {(x, y) for x, y in zip(cuts, cuts[1:], strict=False) if y - x >= SHORTEST}
    return [{"start": a, "end": b} for a, b in sorted(spans)]


def follow_contacts(contacts: list, old: list[float], new: list[float]) -> list[dict]:
    """What the animator said is held or free, after the keys went from frames ``old`` to ``new`` (sorted): an end that sat
    on a key goes with it."""
    if not contacts or len(old) != len(new) or all(abs(a - b) < NEAR for a, b in zip(old, new, strict=True)):
        return contacts

    def to(f: float) -> float:
        return next((b for a, b in zip(old, new, strict=True) if abs(a - f) < NEAR), f)

    moved = [dict(x, start=to(x["start"]), end=to(x["end"])) for x in contacts]
    return [m if m["end"] - m["start"] > NEAR else x for m, x in zip(moved, contacts, strict=True)]


def reach(layers: list) -> tuple[float, float] | None:
    """The first and last frame the playing layers have a key on (None: no keys)."""
    fs = [k["f"] if isinstance(k, dict) else k[0] for ly in layers if not ly.get("mute")
          for ch in ly["channels"].values() for k in C.channel_parts(ch)[0]]  # fmt: skip
    return (float(min(fs)), float(max(fs))) if fs else None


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
