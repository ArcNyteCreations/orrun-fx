# SPDX-License-Identifier: GPL-3.0-or-later
"""The animation store: every keyed channel of a scene in one plain-data dict, frames internally.

::

    {"channels": {"<owner>/<target>": channel, ...},
     "layers": [{"name": "fix arm", "mode": "add" | "replace", "weight": 1.0, "mute": False,
                 "channels": {"<owner>/<target>": channel, ...}}, ...]}

A channel is a key list or ``{"keys": [...], "extrapolation": ..., "modifiers": [...]}`` (``curve.py``). The channel
path is ``<owner>/<target>``: a character joint's Euler angle (``Hero/l_uparm.rx``), its root (``Hero/root.x``), a
muscle's activation (``Hero/muscle:biceps.L``), a rig joint's channel (``Excavator/boom``) or a node parameter
(``box1/position.z``). Owners and targets never contain ``/`` after the first.

Layers apply in order on top of the base channels: ``replace`` blends toward the layer's value by ``weight``,
``add`` adds ``weight`` times it. A layer only touches the channels it has.

Everything here is a pure function of (store, t): evaluating twice gives the same bits, at any sub-frame time.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from . import curve as C
from . import keys as K

LAYER_MODES = ("replace", "add")


class StoreError(ValueError):
    """A store that cannot work; the message says which part and why."""


def empty() -> dict:
    return {"channels": {}, "layers": []}


def split_path(path: str) -> tuple[str, str]:
    owner, sep, target = path.partition("/")
    if not sep or not owner or not target:
        raise StoreError(f"a channel path is <owner>/<target>; got {path!r}")
    return owner, target


def path(owner: str, target: str) -> str:
    if "/" in owner or not owner or not target:
        raise StoreError(f"owner {owner!r} / target {target!r}: owner has no '/', neither is empty")
    return f"{owner}/{target}"


def check(store: dict) -> dict:
    """A checked copy of a store."""
    if not isinstance(store, dict):
        raise StoreError("an animation store is a dict with channels and layers")
    out = empty()
    for p, ch in dict(store.get("channels", {})).items():
        split_path(p)
        out["channels"][p] = C.check_channel(ch)
    for ly in store.get("layers", []) or []:
        mode = ly.get("mode", "add")
        if mode not in LAYER_MODES:
            raise StoreError(f"layer mode must be one of {', '.join(LAYER_MODES)}; got {mode!r}")
        w = float(ly.get("weight", 1.0))
        if not math.isfinite(w):
            raise StoreError("a layer's weight must be finite")
        chans = {}
        for p, ch in dict(ly.get("channels", {})).items():
            split_path(p)
            chans[p] = C.check_channel(ch)
        out["layers"].append({"name": str(ly.get("name", f"layer{len(out['layers']) + 1}")), "mode": mode,
                              "weight": w, "mute": bool(ly.get("mute", False)), "channels": chans})  # fmt: skip
    return out


def channel_paths(store: dict, owner: str | None = None) -> list[str]:
    """Every channel path in the store (base and layers), sorted; only ``owner``'s when given."""
    ps = set(store.get("channels", {}))
    for ly in store.get("layers", []) or []:
        ps |= set(ly.get("channels", {}))
    if owner is not None:
        ps = {p for p in ps if p.split("/", 1)[0] == owner}
    return sorted(ps)


def _sample(store: dict, p: str, t: float):
    base = store.get("channels", {}).get(p)
    if base is not None and C.channel_parts(base)[0]:
        v, d = C.sample(base, t)
    else:
        v = d = None
    for ly in store.get("layers", []) or []:
        if ly.get("mute"):
            continue
        ch = ly.get("channels", {}).get(p)
        if ch is None or not C.channel_parts(ch)[0]:
            continue
        lv, ld = C.sample(ch, t)
        w = float(ly.get("weight", 1.0))
        if v is None:  # nothing underneath: add, or replace blending from zero
            v, d = lv * w, ld * w
        elif ly.get("mode", "add") == "add":
            v, d = v + w * lv, d + w * ld
        else:
            v, d = v + w * (lv - v), d + w * (ld - d)
    return v, d


def evaluate(store: dict, t: float, owner: str | None = None, paths: Iterable[str] | None = None) -> dict:
    """``{path: value}`` of every channel (or ``owner``'s, or ``paths``) at frame ``t`` (sub-frame allowed)."""
    ps = list(paths) if paths is not None else channel_paths(store, owner)
    out = {}
    for p in ps:
        v, _ = _sample(store, p, t)
        if v is not None:
            out[p] = v
    return out


def velocity(store: dict, t: float, owner: str | None = None, paths: Iterable[str] | None = None) -> dict:
    """``{path: d value / d frame}`` at frame ``t``, analytic from the curves (divide by fps for per second)."""
    ps = list(paths) if paths is not None else channel_paths(store, owner)
    out = {}
    for p in ps:
        v, d = _sample(store, p, t)
        if v is not None:
            out[p] = d
    return out


# ------------------------------------------------------------------ dirty ranges
def _norm_keys(ch) -> tuple:
    ks, ex, mods = C.channel_parts(ch)
    return [(K.frame(k), _plain(K.value(k)), K.interp(k), tuple(sorted((n, _plain(v)) for n, v in K.extras(k).items())))
            for k in ks], ex, tuple(repr(sorted(m.items())) for m in mods)  # fmt: skip


def _plain(v):
    if isinstance(v, (list, tuple)):
        return tuple(_plain(x) for x in v)
    if isinstance(v, str):
        return v
    return float(v)


def _channel_dirty(a, b) -> tuple[float, float] | None:
    """Frames whose value can differ between channel versions ``a`` and ``b`` (either may be None)."""
    if a is None and b is None:
        return None
    if a is None or b is None:
        return (-math.inf, math.inf)
    ka, exa, ma = _norm_keys(a)
    kb, exb, mb = _norm_keys(b)
    if (ka, exa, ma) == (kb, exb, mb):
        return None
    if exa != exb or ma != mb or not ka or not kb:
        return (-math.inf, math.inf)
    ex, mods = exa, C.channel_parts(a)[2]
    if ex in ("cycle", "cycle_offset", "bounce"):
        return (-math.inf, math.inf)
    da, db = dict((k[0], k) for k in ka), dict((k[0], k) for k in kb)
    changed = sorted(f for f in set(da) | set(db) if da.get(f) != db.get(f))
    lo_f, hi_f = changed[0], changed[-1]
    # widen: a segment depends on its two keys; smooth/auto-bezier slopes also depend on the next neighbours
    reach = 1
    if any(k[2] in ("smooth", "bezier") for k in ka + kb):
        reach = 2
    lo = _neighbour(ka, kb, lo_f, -reach)
    hi = _neighbour(ka, kb, hi_f, +reach)
    if ex != "linear":  # held ends: past an unchanged end key the value is that key's value
        frames = sorted(set(da) | set(db))
        if lo == -math.inf and da.get(frames[0]) == db.get(frames[0]):
            lo = frames[0]
        if hi == math.inf and da.get(frames[-1]) == db.get(frames[-1]):
            hi = frames[-1]
    if ex == "linear":  # the end slopes move the extrapolated parts
        if lo == -math.inf or _neighbour(ka, kb, lo_f, -reach - 1) == -math.inf:
            lo = -math.inf
        if hi == math.inf or _neighbour(ka, kb, hi_f, reach + 1) == math.inf:
            hi = math.inf
    for m in mods:
        if m["type"] == "stepped":
            step, off = float(m.get("step", 2.0)), float(m.get("offset", 0.0))
            if lo != -math.inf:
                lo = off + math.floor((lo - off) / step) * step
            if hi != math.inf:
                hi = off + math.ceil((hi - off) / step + 1e-9) * step + step
    return (lo, hi)


def _neighbour(ka, kb, f: float, n: int) -> float:
    """The frame ``n`` keys before (n < 0) or after f, over both versions' keys; +-inf past the ends (held)."""
    frames = sorted({k[0] for k in ka} | {k[0] for k in kb})
    i = frames.index(f)
    j = i + n
    if j < 0:
        return -math.inf
    if j >= len(frames):
        return math.inf
    return frames[j]


def dirty_channels(before: dict, after: dict) -> dict[str, tuple[float, float]]:
    """``{path: (first frame, last frame)}`` whose values can differ between two versions of a store (layers
    included: a changed layer dirties its channels where the layer acts). Infinite ends mean "from the start" /
    "to the end"."""
    out: dict[str, tuple[float, float]] = {}

    def add(p, r):
        if r is None:
            return
        lo, hi = out.get(p, (math.inf, -math.inf))
        out[p] = (min(lo, r[0]), max(hi, r[1]))

    ca, cb = before.get("channels", {}), after.get("channels", {})
    for p in set(ca) | set(cb):
        add(p, _channel_dirty(ca.get(p), cb.get(p)))
    la, lb = before.get("layers", []) or [], after.get("layers", []) or []
    for i in range(max(len(la), len(lb))):
        a = la[i] if i < len(la) else None
        b = lb[i] if i < len(lb) else None
        chans = set((a or {}).get("channels", {})) | set((b or {}).get("channels", {}))
        same_head = a is not None and b is not None and all(
            a.get(n, d) == b.get(n, d) for n, d in (("mode", "add"), ("weight", 1.0), ("mute", False)))
        for p in chans:
            if not same_head:
                add(p, (-math.inf, math.inf))
            else:
                add(p, _channel_dirty(a.get("channels", {}).get(p), b.get("channels", {}).get(p)))
    return out


def dirty_range(before: dict, after: dict) -> tuple[float, float] | None:
    """The frames any channel can differ on between two store versions: (first, last), or None if no value
    changes. The shared sim cache re-runs from ``first``."""
    rs = list(dirty_channels(before, after).values())
    if not rs:
        return None
    return min(r[0] for r in rs), max(r[1] for r in rs)


# ------------------------------------------------------------------ time
def seconds_to_frames(seconds: float, fps: float) -> float:
    return float(seconds) * float(fps)


def frames_to_seconds(frames: float, fps: float) -> float:
    return float(frames) / float(fps)


def rescale_fps(store: dict, old_fps: float, new_fps: float) -> dict:
    """The store retimed for a new frame rate, so every key keeps its time in seconds (Blender's "scale keys on fps
    change"); stepped modifiers' step and offset scale too."""
    if old_fps <= 0 or new_fps <= 0:
        raise StoreError("fps must be > 0")
    f = float(new_fps) / float(old_fps)

    def ch_scaled(ch):
        ks, ex, mods = C.channel_parts(ch)
        ks = K.scale_time(ks, f)
        if not isinstance(ch, dict):
            return ks
        out = dict(ch, keys=ks)
        if mods:
            out["modifiers"] = [_scale_mod(m, f) for m in mods]
        return out

    out = empty()
    out["channels"] = {p: ch_scaled(c) for p, c in store.get("channels", {}).items()}
    out["layers"] = [dict(ly, channels={p: ch_scaled(c) for p, c in ly.get("channels", {}).items()})
                     for ly in store.get("layers", []) or []]  # fmt: skip
    return out


def _scale_mod(m: dict, f: float) -> dict:
    m = dict(m)
    if m["type"] == "stepped":
        m["step"] = float(m.get("step", 2.0)) * f
        m["offset"] = float(m.get("offset", 0.0)) * f
    if m["type"] == "noise":
        m["scale"] = float(m.get("scale", 1.0)) * f
    return m


def frame_span(store: dict, owner: str | None = None) -> tuple[float, float] | None:
    """First and last key frame over the store's (or ``owner``'s) channels."""
    lo, hi = math.inf, -math.inf
    for p in channel_paths(store, owner):
        for ch in [store.get("channels", {}).get(p)] + [ly.get("channels", {}).get(p) for ly in store.get("layers", [])]:
            s = C.key_span(ch) if ch is not None else None
            if s:
                lo, hi = min(lo, s[0]), max(hi, s[1])
    return None if lo == math.inf else (lo, hi)


def set_key(store: dict, p: str, frame: float, value, interp: str | None = None, layer: str | None = None,
            **extra) -> dict:  # fmt: skip
    """A copy of the store with a key set on channel ``p`` (in ``layer`` when named, made if missing)."""
    split_path(p)
    out = {"channels": dict(store.get("channels", {})), "layers": [dict(ly) for ly in store.get("layers", [])]}
    if layer is None:
        tgt = out["channels"]
    else:
        ly: dict | None = next((ly for ly in out["layers"] if ly["name"] == layer), None)
        if ly is None:
            ly = {"name": layer, "mode": "add", "weight": 1.0, "mute": False, "channels": {}}
            out["layers"].append(ly)
        tgt = dict(ly.get("channels") or {})
        ly["channels"] = tgt
    ch = tgt.get(p, [])
    ks = C.channel_parts(ch)[0]
    ks = K.set_key(ks, float(frame), value, interp, **extra)
    tgt[p] = dict(ch, keys=ks) if isinstance(ch, dict) else ks
    return out


def as_array(v) -> np.ndarray:
    return np.asarray(v, np.float64)
