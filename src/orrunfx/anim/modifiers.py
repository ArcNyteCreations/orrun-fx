# SPDX-License-Identifier: GPL-3.0-or-later
"""What works on a channel after its keys (Blender's F-curve modifiers, and Lag and Spring).

A modifier is a dict with a ``type`` and the settings of :data:`FIELDS`; frames everywhere. They work from first to last, each on
what the one before gives at any time, so Smooth can look around a frame and Lag can look back. Every one takes :data:`COMMON`:
``mute``, ``influence`` 0..1, and ``start``/``end`` with ``blend_in``/``blend_out`` frames (Restrict Frame Range).

Lag and Spring are one damped spring pulled by the channel. It steps exactly from quarter frame to quarter frame (the channel
goes straight between them), always from the channel's start or a time so long ago that it is forgotten: a frame has the same
value whether it was played to or jumped to. Pure functions; what is kept only saves time."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np

Fn = Callable[[float], tuple[Any, Any]]  # a time in frames -> (value, change per frame)

BIG = 1e6
# setting: (kind, default, least, most); kind "number", "whole", "yes", "points", "numbers" or a tuple of choices
COMMON = {"mute": ("yes", False, 0, 1), "influence": ("number", 1.0, 0.0, 1.0), "start": ("number", None, -BIG, BIG),
          "end": ("number", None, -BIG, BIG), "blend_in": ("number", 0.0, 0.0, BIG), "blend_out": ("number", 0.0, 0.0, BIG)}  # fmt: skip
REPEATS = ("none", "repeat", "repeat_offset", "repeat_mirrored")
WAVES = ("sin", "cos", "tan", "sqrt", "ln", "sinc")
FIELDS: dict[str, dict[str, tuple]] = {
    "cycles": {"before": (REPEATS, "repeat", 0, 0), "after": (REPEATS, "repeat", 0, 0), "before_cycles": ("whole", 0, 0, BIG),
               "after_cycles": ("whole", 0, 0, BIG)},
    "envelope": {"reference": ("number", 0.0, -1e9, 1e9), "min": ("number", -1.0, -1e9, 1e9), "max": ("number", 1.0, -1e9, 1e9),
                 "points": ("points", (), 0, 0)},
    "function": {"function": (WAVES, "sin", 0, 0), "amplitude": ("number", 1.0, -1e9, 1e9), "multiplier": ("number", 1.0, -1e6, 1e6),
                 "offset": ("number", 0.0, -1e9, 1e9), "value_offset": ("number", 0.0, -1e9, 1e9), "additive": ("yes", False, 0, 1)},
    "generator": {"mode": (("expanded", "factorized"), "expanded", 0, 0), "coefficients": ("numbers", (0.0, 1.0), 0, 0),
                  "additive": ("yes", False, 0, 1)},
    "lag": {"frames": ("number", 6.0, 0.0, 1e4)},
    "limits": {"min": ("number", None, -1e12, 1e12), "max": ("number", None, -1e12, 1e12), "min_frame": ("number", None, -BIG, BIG),
               "max_frame": ("number", None, -BIG, BIG)},
    "noise": {"strength": ("number", 1.0, -1e9, 1e9), "scale": ("number", 1.0, 1e-9, 1e6), "phase": ("number", 0.0, -1e9, 1e9),
              "seed": ("whole", 0, -2**31, 2**31), "offset": ("number", 0.0, -BIG, BIG), "depth": ("whole", 0, 0, 16),
              "lacunarity": ("number", 2.0, 0.0, 100.0), "roughness": ("number", 0.5, 0.0, 1.0),
              "blend": (("add", "replace", "subtract", "multiply"), "add", 0, 0)},
    "smooth": {"sigma": ("number", 2.0, 0.01, 500.0), "width": ("whole", 6, 1, 500)},
    "spring": {"frames": ("number", 12.0, 0.1, 1e4), "damping": ("number", 0.2, 0.01, 1.0)},
    "stepped": {"step": ("number", 2.0, 1e-3, BIG), "offset": ("number", 0.0, -BIG, BIG)},
}  # fmt: skip
TYPES = tuple(sorted(FIELDS))
# what modifiers could be before scene format 41: a run of these alone is worked out the way it always was (curve.py)
_OLD = {"noise": {"type", "strength", "scale", "phase", "seed"}, "stepped": {"type", "step", "offset"}, "limits": {"type", "min", "max"},
        "cycles": {"type"}}  # fmt: skip
QUARTER = 4  # spring steps a frame
FORGOTTEN = 21.0  # a spring's start counts for exp(-this) of itself
MOST_POINTS = 1000
_KEPT = 512
_runs: OrderedDict = OrderedDict()
_lock = threading.Lock()


class ModifierError(ValueError):
    """A modifier that cannot work; the message says why."""


def old(m: dict) -> bool:
    return set(m) <= _OLD.get(m.get("type", ""), set())


def of(m: dict, name: str):
    """A modifier's setting, or its default."""
    v = m.get(name)
    return v if v is not None else (FIELDS[m["type"]].get(name) or COMMON[name])[1]


def check(m) -> dict:
    """A checked copy of a modifier, without settings that say nothing."""
    if not isinstance(m, dict) or m.get("type") not in FIELDS:
        raise ModifierError(f"a modifier is a dict with type one of {', '.join(TYPES)}; got {m!r}")
    fields = {**FIELDS[m["type"]], **COMMON}
    out = {"type": m["type"]}
    for k, v in m.items():
        if k == "type" or v is None:
            continue
        if k not in fields:
            raise ModifierError(f"{m['type']}: no setting {k!r}; it has {', '.join(fields)}")
        out[k] = _checked(f"{m['type']}: {k}", v, *fields[k])
    if out["type"] == "envelope" and of(out, "max") <= of(out, "min"):
        raise ModifierError("envelope: max must be above min")
    if out.get("start") is not None and out.get("end") is not None and out["end"] < out["start"]:
        raise ModifierError(f"{out['type']}: end is before start")
    return out


def _number(what: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ModifierError(f"{what} is a finite number; got {v!r}")
    return v


def _checked(what: str, v, kind, _default, lo, hi):
    if isinstance(kind, tuple):
        if v not in kind:
            raise ModifierError(f"{what} is one of {', '.join(kind)}; got {v!r}")
        return v
    if kind == "yes":
        if not isinstance(v, bool):
            raise ModifierError(f"{what} is true or false; got {v!r}")
        return v
    if kind == "numbers":
        if not isinstance(v, (list, tuple)) or not 1 <= len(v) <= 32:
            raise ModifierError(f"{what} is a list of 1 to 32 numbers")
        return [_number(what, x) for x in v]
    if kind == "points":
        if not isinstance(v, (list, tuple)) or len(v) > MOST_POINTS or any(not isinstance(p, (list, tuple)) or len(p) != 3 for p in v):
            raise ModifierError(f"{what} is a list of at most {MOST_POINTS} [frame, min, max]")
        out = sorted([_number(what, x) for x in p] for p in v)
        if len({p[0] for p in out}) != len(out):
            raise ModifierError(f"{what}: one point a frame")
        return out
    _number(what, v)
    if kind == "whole" and int(v) != v:
        raise ModifierError(f"{what} is a whole number; got {v!r}")
    if not lo <= v <= hi:
        raise ModifierError(f"{what} is between {lo:g} and {hi:g}; got {v!r}")
    return int(v) if kind == "whole" else v


# -- the spring ------------------------------------------------------------------------------------------------------------
def spring_step(w: float, z: float, h: float) -> tuple[float, float, float, float]:
    """A damped spring's exact step (``w`` its pace, ``z`` its damping): with distance e and speed u to where it rests, after
    ``h`` they are a e + b u and c e + d u."""
    if z > 0.9999:
        q = math.exp(-w * h)
        return q * (1.0 + w * h), q * h, -q * w * w * h, q * (1.0 - w * h)
    wd = w * math.sqrt(1.0 - z * z)
    q, c, s = math.exp(-z * w * h), math.cos(wd * h), math.sin(wd * h)
    return q * (c + z * w / wd * s), q * s / wd, -q * w * w / wd * s, q * (c - z * w / wd * s)


def pace(m: dict) -> tuple[float, float]:
    """(w, z) of a Lag, which has caught up to 9 parts in 10 after its ``frames``, or of a Spring, which swings once in them."""
    n = max(float(of(m, "frames")), 1e-6)
    return (4.0 / n, 1.0) if m["type"] == "lag" else (2.0 * math.pi / n, min(max(float(of(m, "damping")), 0.01), 1.0))


def memory(m: dict) -> float:
    """Frames after which a Lag or Spring has forgotten where it was."""
    w, z = pace(m)
    return FORGOTTEN / (w * z)


def advance(x, v, g0, g1, w: float, z: float, h: float, step=None):
    """(place, speed) after ``h`` frames, while what pulls goes evenly from ``g0`` to ``g1``."""
    a, b, c, d = step or spring_step(w, z, h)
    rate = (g1 - g0) / h
    behind = 2.0 * z / w * rate  # an evenly moving goal is followed this far behind, in the long run
    e, u = x - (g0 - behind), v - rate
    return g1 - behind + a * e + b * u, rate + c * e + d * u


def _sprung(fn: Fn, m: dict, t: float, start: float, key) -> tuple:
    if t <= start or float(of(m, "frames")) <= 1e-6:
        return fn(t)
    w, z = pace(m)
    first = math.floor(start * QUARTER)
    if key is None:  # nothing to keep it by: only as far back as it remembers
        first = max(first, math.floor((t - memory(m)) * QUARTER))
        run: list = []
    else:
        with _lock:
            run = _runs.setdefault(key, [])
            _runs.move_to_end(key)
            while len(_runs) > _KEPT:
                _runs.popitem(last=False)
    last = math.floor(t * QUARTER) - first
    step = spring_step(w, z, 1.0 / QUARTER)
    if len(run) <= last:  # (two threads may both work this out: they get the same numbers)
        more = list(run)
        if not more:
            g = fn(max(first / QUARTER, start))[0]
            more = [(g, 0.0 * g, g)]
        x, v, g0 = more[-1]
        for i in range(len(more), last + 1):
            g1 = fn((first + i) / QUARTER)[0]
            x, v = advance(x, v, g0, g1, w, z, 1.0 / QUARTER, step)
            g0 = g1
            more.append((x, v, g0))
        if key is not None:
            with _lock:
                if len(run) < len(more):
                    run.extend(more[len(run) :])
        run = more
    x, v, g0 = run[last]
    h = t - (first + last) / QUARTER
    return (x, v) if h <= 1e-9 else advance(x, v, g0, fn(t)[0], w, z, h)


# -- the others ------------------------------------------------------------------------------------------------------------
def gauss(sigma: float, width: int) -> np.ndarray:
    k = np.arange(-width, width + 1)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    return w / w.sum()


def _smooth(fn: Fn, m: dict, t: float) -> tuple:
    n = int(math.ceil(float(of(m, "width"))))
    v: Any = 0.0
    d: Any = 0.0
    for k, w in zip(range(-n, n + 1), gauss(max(float(of(m, "sigma")), 1e-3), n).tolist(), strict=True):
        a, b = fn(t + k)
        v, d = v + w * a, d + w * b
    return v, d


def _function(m: dict, t: float) -> tuple[float, float]:
    amp, k = float(of(m, "amplitude")), float(of(m, "multiplier"))
    x, kind = k * t + float(of(m, "offset")), of(m, "function")
    if kind == "sin":
        y, d = math.sin(x), math.cos(x)
    elif kind == "cos":
        y, d = math.cos(x), -math.sin(x)
    elif kind == "tan":
        c = math.cos(x)
        y, d = (0.0, 0.0) if abs(c) < 1e-9 else (math.tan(x), 1.0 / (c * c))
    elif kind == "sqrt":
        y, d = (math.sqrt(x), 0.5 / math.sqrt(x)) if x > 0.0 else (0.0, 0.0)
    elif kind == "ln":
        y, d = (math.log(x), 1.0 / x) if x > 0.0 else (0.0, 0.0)
    else:  # sinc, as Blender's: sin(pi x) / (pi x)
        p = math.pi * x
        y, d = (1.0, 0.0) if abs(p) < 1e-6 else (math.sin(p) / p, math.pi * (math.cos(p) / p - math.sin(p) / (p * p)))
    return amp * y + float(of(m, "value_offset")), amp * k * d


def _generator(m: dict, t: float) -> tuple[float, float]:
    c = [float(x) for x in of(m, "coefficients")]
    if of(m, "mode") == "expanded":  # A + B x + C x^2 ...
        y = d = 0.0
        for a in reversed(c):
            y, d = y * t + a, d * t + y
        return y, d
    y, d = 1.0, 0.0  # (A x + B)(C x + D) ...
    for i in range(0, len(c), 2):
        a, b = c[i], c[i + 1] if i + 1 < len(c) else 0.0
        y, d = y * (a * t + b), d * (a * t + b) + y * a
    return y, d


def _envelope(v, d, m: dict, t: float) -> tuple:
    points = of(m, "points")
    if not points:
        return v, d
    ref, lo, hi = (float(of(m, k)) for k in ("reference", "min", "max"))
    f = [p[0] for p in points]
    i = int(np.searchsorted(f, t, side="right"))
    if i == 0 or i == len(points):
        _, a, b = points[0 if i == 0 else -1]
        da = db = 0.0
    else:
        (f0, a0, b0), (f1, a1, b1) = points[i - 1], points[i]
        u = (t - f0) / (f1 - f0)
        a, b, da, db = a0 + (a1 - a0) * u, b0 + (b1 - b0) * u, (a1 - a0) / (f1 - f0), (b1 - b0) / (f1 - f0)
    s, ds = (v - ref - lo) / (hi - lo), d / (hi - lo)
    return ref + a + s * (b - a), da + ds * (b - a) + s * (db - da)


def _noise(v, d, m: dict, t: float, noise) -> tuple:
    sc = max(float(of(m, "scale")), 1e-9)
    x = (t - float(of(m, "offset"))) / sc + float(of(m, "phase"))
    seed, n, dn, size, pitch, total = int(of(m, "seed")), 0.0, 0.0, 1.0, 1.0, 0.0
    for k in range(int(of(m, "depth")) + 1):
        a, b = noise(x * pitch, seed + 7919 * k)
        n, dn, total = n + size * a, dn + size * pitch * b, total + size
        size, pitch = size * float(of(m, "roughness")), pitch * float(of(m, "lacunarity"))
        if size <= 0.0:
            break
    s = float(of(m, "strength")) / total
    n, dn, how = s * n, s * dn / sc, of(m, "blend")
    if how == "replace":
        return 0.0 * v + n, 0.0 * d + dn
    if how == "multiply":
        return v * n, d * n + v * dn
    return (v + n, d + dn) if how == "add" else (v - n, d - dn)


def _one(fn: Fn, m: dict, t: float, start: float, key, noise) -> tuple:
    kind = m["type"]
    if kind in ("lag", "spring"):
        return _sprung(fn, m, t, start, key)
    if kind == "smooth":
        return _smooth(fn, m, t)
    if kind == "stepped":
        step, off = max(float(of(m, "step")), 1e-9), float(of(m, "offset"))
        v, d = fn(off + math.floor((t - off) / step + 1e-9) * step)
        return v, 0.0 * d
    if kind == "limits":
        a, b = m.get("min_frame"), m.get("max_frame")
        at = max(t, a) if a is not None else t
        at = min(at, b) if b is not None else at
        v, d = fn(at)
        if at != t:
            d = 0.0 * d
        lo, hi = m.get("min"), m.get("max")
        c = np.clip(v, -math.inf if lo is None else lo, math.inf if hi is None else hi)
        return (c, np.where(c != v, 0.0, d)) if isinstance(v, np.ndarray) else (float(c), 0.0 if c != v else d)
    v, d = fn(t)
    if kind == "noise":
        return _noise(v, d, m, t, noise)
    if kind == "envelope":
        return _envelope(v, d, m, t)
    if kind in ("generator", "function"):
        y, r = (_generator if kind == "generator" else _function)(m, t)
        return (v + y, d + r) if of(m, "additive") else (0.0 * v + y, 0.0 * d + r)
    return v, d  # cycles: the keys' own reading of time (curve.py)


def weight(m: dict, t: float) -> tuple[float, float]:
    """(how much a modifier counts at a time, its change per frame)."""
    w, d, a, b = float(of(m, "influence")), 0.0, m.get("start"), m.get("end")
    if (a is not None and t < a) or (b is not None and t > b):
        return 0.0, 0.0
    if a is not None and (n := float(of(m, "blend_in"))) > 0.0 and t < a + n:
        w, d = w * (t - a) / n, w / n
    if b is not None and (n := float(of(m, "blend_out"))) > 0.0 and t > b - n:
        w, d = w * (b - t) / n, d * (b - t) / n - w / n
    return w, d


def chain(fn: Fn, mods: list[dict], start: float, key, noise) -> Fn:
    """``fn`` with ``mods`` on it. ``start``: where the channel begins, for what looks back. ``key`` names ``fn`` for good (or None):
    what a spring did so far is kept under it."""
    for i, m in enumerate(mods):
        if m.get("mute") or m["type"] == "cycles":
            continue
        fn = _with(fn, m, start, None if key is None else (key, repr(mods[: i + 1])), noise)
    return fn


def _with(before: Fn, m: dict, start: float, key, noise) -> Fn:
    def fn(t: float) -> tuple:
        w, dw = weight(m, t)
        if w == 0.0 and dw == 0.0:
            return before(t)
        v, d = _one(before, m, t, start, key, noise)
        if w == 1.0 and dw == 0.0:
            return v, d
        v0, d0 = before(t)
        return v0 + w * (v - v0), d0 + w * (d - d0) + dw * (v - v0)

    return fn


def reach(mods: list[dict]) -> tuple[float, float]:
    """(frames before, frames after) that a change at one frame can show."""
    back = on = 0.0
    for m in mods:
        if m.get("mute"):
            continue
        if m["type"] == "smooth":
            n = math.ceil(float(of(m, "width")))
            back, on = back + n, on + n
        elif m["type"] in ("lag", "spring"):
            on = math.inf
        elif m["type"] == "stepped" and not old(m):
            on += float(of(m, "step"))
        elif m["type"] == "cycles" or (m["type"] == "limits" and (m.get("min_frame") is not None or m.get("max_frame") is not None)):
            back = on = math.inf
    return back, on


def scaled(m: dict, f: float) -> dict:
    """The modifier for a frame rate ``f`` times as high: it takes the same seconds."""
    m = dict(m)
    for k in ("frames", "sigma", "width"):
        if k in FIELDS[m["type"]]:
            m[k] = of(m, k)
    for k in ("start", "end", "blend_in", "blend_out", "frames", "sigma", "min_frame", "max_frame"):
        if m.get(k) is not None:
            m[k] = float(m[k]) * f
    kind = m["type"]
    if kind == "stepped":
        m["step"], m["offset"] = float(m.get("step", 2.0)) * f, float(m.get("offset", 0.0)) * f
    elif kind == "noise":
        m["scale"] = float(m.get("scale", 1.0)) * f
        if m.get("offset") is not None:
            m["offset"] = float(m["offset"]) * f
    elif kind == "smooth":
        m["width"] = max(1, math.ceil(m["width"] * f - 1e-9))
    elif kind == "envelope" and m.get("points"):
        m["points"] = [[p[0] * f, p[1], p[2]] for p in m["points"]]
    elif kind == "function":
        m["multiplier"] = float(of(m, "multiplier")) / f
    elif kind == "generator":
        c = [float(x) for x in of(m, "coefficients")]
        m["coefficients"] = ([x / f**i for i, x in enumerate(c)] if of(m, "mode") == "expanded"
                             else [x / f if i % 2 == 0 else x for i, x in enumerate(c)])  # fmt: skip
    return m
