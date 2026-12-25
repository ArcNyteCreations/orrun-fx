# SPDX-License-Identifier: GPL-3.0-or-later
"""Curve evaluation: a channel's value and its rate (per frame) at any time, sub-frame times included.

Pure functions of (keys, extrapolation, modifiers, t); no state, no caches that change results.

Interpolation from a key to the next (the key's ``i``):

* ``constant``, ``linear``;
* ``smooth``: Hermite with Catmull-Rom slopes clamped so a segment never overshoots its keys (flat at the ends and
  at peaks and dips), exactly as scene formats up to 19 evaluated it;
* ``ease``: Hermite flat at both keys (= smoothstep between the two values, the old character in-between);
* ``bezier``: cubic Bezier through the keys' handles (``hr`` of this key, ``hl`` of the next; computed from the
  neighbours when a key has none or its handle type is ``auto``/``auto_clamped``/``vector``);
* an easing family (``sine`` ... ``bounce``) with direction ``e`` (in, out, in_out; Blender's automatic choice when
  unset: out for back/elastic/bounce, in for the rest).

Outside the keys the channel extrapolates: ``hold`` (default), ``linear`` (the end slope), ``cycle``,
``cycle_offset`` (each repeat continues from the last value), ``bounce`` (ping-pong). Modifiers then apply in order:
``{"type": "noise", "strength", "scale", "phase", "seed"}``, ``{"type": "stepped", "step", "offset"}``,
``{"type": "limits", "min", "max"}``, ``{"type": "cycles"}`` (cycle extrapolation on both sides); since scene format 41 also
smooth, lag, spring, generator, function and envelope, and more settings on all of them (``modifiers.py``).
"""

from __future__ import annotations

import bisect
import math

import numpy as np

from . import keys as K
from . import modifiers as M

EXTRAPOLATIONS = ("hold", "linear", "cycle", "cycle_offset", "bounce")
MODIFIERS = M.TYPES
_OUT_FIRST = ("back", "elastic", "bounce")
_C1 = 1.70158
_C3 = _C1 + 1.0
_C4 = 2.0 * math.pi / 3.0


class CurveError(ValueError):
    """A channel that cannot be evaluated; the message says why."""


# ------------------------------------------------------------------ channel spec
def channel_parts(ch) -> tuple[list, str, list]:
    """(keys, extrapolation, modifiers) of a channel given as a key list or a channel dict."""
    if isinstance(ch, dict):
        ks = ch.get("keys", [])
        ex = ch.get("extrapolation", "hold")
        mods = list(ch.get("modifiers", []) or [])
    else:
        ks, ex, mods = ch, "hold", []
    if ex not in EXTRAPOLATIONS:
        raise CurveError(f"extrapolation must be one of {', '.join(EXTRAPOLATIONS)}; got {ex!r}")
    for m in mods:
        if not isinstance(m, dict) or m.get("type") not in MODIFIERS:
            raise CurveError(f"a modifier is a dict with type one of {', '.join(MODIFIERS)}; got {m!r}")
    if any(m["type"] == "cycles" and M.old(m) for m in mods):
        ex = "cycle" if ex not in ("cycle", "cycle_offset", "bounce") else ex
    return ks, ex, mods


def check_channel(ch) -> dict | list:
    """A checked copy of a channel (keys sorted and checked, extrapolation and modifiers validated)."""
    ks, ex, mods = channel_parts(ch)
    ks = K.check(ks)
    if isinstance(ch, dict):
        out = {"keys": ks}
        if ch.get("extrapolation", "hold") != "hold":
            out["extrapolation"] = ch["extrapolation"]
        if mods:
            try:
                out["modifiers"] = [dict(m) if M.old(m) else M.check(m) for m in mods]
            except M.ModifierError as e:
                raise CurveError(str(e)) from None
        return out
    return ks


# ------------------------------------------------------------------ segments
def _arr(v):
    return np.asarray(v, np.float64) if isinstance(v, (list, tuple, np.ndarray)) else float(v)


def _slope(ks, i):
    """Clamped Catmull-Rom slope at key i (value per frame), the old ``smooth`` rule; elementwise for vectors."""
    if i == 0 or i == len(ks) - 1:
        return 0.0 * _arr(K.value(ks[i]))
    fa, va, _ = K.parts(ks[i - 1])
    fb, vb, _ = K.parts(ks[i])
    fc, vc, _ = K.parts(ks[i + 1])
    va, vb, vc = _arr(va), _arr(vb), _arr(vc)
    d0, d1 = (vb - va) / (fb - fa), (vc - vb) / (fc - fb)
    m = (vc - va) / (fc - fa)
    if isinstance(m, float):
        if d0 * d1 <= 0:
            return 0.0
        return math.copysign(min(abs(m), 3 * abs(d0), 3 * abs(d1)), m)
    out = np.copysign(np.minimum(np.minimum(np.abs(m), 3 * np.abs(d0)), 3 * np.abs(d1)), m)
    return np.where(d0 * d1 <= 0, 0.0, out)


def _auto_slope(ks, i):
    """Unclamped Catmull-Rom slope (Blender "auto" handles); flat at the ends."""
    if i == 0 or i == len(ks) - 1:
        return 0.0 * _arr(K.value(ks[i]))
    fa, va, _ = K.parts(ks[i - 1])
    fc, vc, _ = K.parts(ks[i + 1])
    return (_arr(vc) - _arr(va)) / (fc - fa)


def _handle(ks, i, side: str):
    """[dx, dy] of key i's left (``"hl"``) or right (``"hr"``) handle, stored or computed."""
    k = ks[i]
    ht = k.get("ht", "auto_clamped") if isinstance(k, dict) else "auto_clamped"
    if isinstance(k, dict) and side in k and ht in ("aligned", "free"):
        dx, dy = k[side]
        return float(dx), _arr(dy)
    f = K.frame(k)
    if side == "hr":
        if i == len(ks) - 1:
            return 0.0, 0.0 * _arr(K.value(k))
        h = K.frame(ks[i + 1]) - f
    else:
        if i == 0:
            return 0.0, 0.0 * _arr(K.value(k))
        h = f - K.frame(ks[i - 1])
    if ht == "vector":
        j = i + 1 if side == "hr" else i - 1
        m = (_arr(K.value(ks[j])) - _arr(K.value(k))) / (K.frame(ks[j]) - f)
    elif ht == "auto":
        m = _auto_slope(ks, i)
    else:  # auto_clamped (default), or aligned/free without a stored handle
        m = _slope(ks, i)
    dx = h / 3.0 if side == "hr" else -h / 3.0
    return dx, m * dx


def _bezier(ks, i, t):
    """Value and slope on the Bezier segment from key i to key i + 1 at frame t."""
    f0, v0, _ = K.parts(ks[i])
    f1, v1, _ = K.parts(ks[i + 1])
    v0, v1 = _arr(v0), _arr(v1)
    h = f1 - f0
    ax, ay = _handle(ks, i, "hr")
    bx, by = _handle(ks, i + 1, "hl")
    ax, bx = max(ax, 0.0), min(bx, 0.0)
    span = ax - bx
    if span > h:  # handles reaching past each other: scale both down (Blender's correction), x stays monotone
        s = h / span
        ax, ay, bx, by = ax * s, ay * s, bx * s, by * s
    x0, x1, x2, x3 = f0, f0 + ax, f1 + bx, f1
    y0, y1, y2, y3 = v0, v0 + ay, v1 + by, v1
    # solve x(s) = t, x monotone in s
    lo, hi, s = 0.0, 1.0, (t - f0) / h
    for _ in range(60):
        u = 1.0 - s
        x = u * u * u * x0 + 3 * u * u * s * x1 + 3 * u * s * s * x2 + s * s * s * x3
        dx = 3 * u * u * (x1 - x0) + 6 * u * s * (x2 - x1) + 3 * s * s * (x3 - x2)
        err = x - t
        if abs(err) < 1e-13 * max(1.0, abs(h)):
            break
        if err > 0:
            hi = s
        else:
            lo = s
        s_new = s - err / dx if dx > 1e-15 else 0.5 * (lo + hi)
        s = s_new if lo < s_new < hi else 0.5 * (lo + hi)
    u = 1.0 - s
    y = u * u * u * y0 + 3 * u * u * s * y1 + 3 * u * s * s * y2 + s * s * s * y3
    dy = 3 * u * u * (y1 - y0) + 6 * u * s * (y2 - y1) + 3 * s * s * (y3 - y2)
    dx = 3 * u * u * (x1 - x0) + 6 * u * s * (x2 - x1) + 3 * s * s * (x3 - x2)
    if dx < 1e-12:  # a zero-length handle at an end: the slope's limit is the chord to the next control point
        dx = max(dx, 1e-12)
    return y, dy / dx


def handles_at(ks, i: int) -> dict[str, tuple[float, float]]:
    """The handles key ``i`` of a number channel shows, {"hl": (frames, value), "hr": ...}: its own on a bezier
    segment, else the ones that draw the segment as it is. A side with no segment, or a constant one, has none."""
    out = {}
    for side, a in (("hl", i - 1), ("hr", i)):
        if not 0 <= a < len(ks) - 1 or K.interp(ks[a]) == "constant":
            continue
        if K.interp(ks[a]) == "bezier":
            dx, dy = _handle(ks, i, side)
            out[side] = (float(dx), float(dy))
            continue
        f0, f1 = K.frame(ks[a]), K.frame(ks[a + 1])
        p0, p3 = float(K.value(ks[a])), float(K.value(ks[a + 1]))
        p1, p2 = (float(_segment(ks, a, f0 + (f1 - f0) * u)[0]) for u in (1.0 / 3.0, 2.0 / 3.0))
        # the cubic through four points of the segment (exact for linear, smooth and ease)
        if side == "hr":
            out[side] = ((f1 - f0) / 3.0, (-5.0 * p0 + 18.0 * p1 - 9.0 * p2 + 2.0 * p3) / 6.0 - p0)
        else:
            out[side] = (-(f1 - f0) / 3.0, (2.0 * p0 - 9.0 * p1 + 18.0 * p2 - 5.0 * p3) / 6.0 - p3)
    return out


def held_at(ks, f: float) -> list:
    """The same curve with a key at frame ``f``, whose segments no longer depend on the keys further away (a smooth curve's do): what
    comes on one side of it can then change and the other side plays as before."""
    v = K.value(ks[0])
    if isinstance(v, (list, tuple)):  # one number at a time; they share their frames
        each = [held_at([K.make(K.frame(k), K.value(k)[c], K.interp(k), **{n: [x[0], x[1][c]] if n in ("hl", "hr") else x for n, x in K.extras(k).items()})
                         for k in ks], f) for c in range(len(v))]  # fmt: skip
        out = []
        for row in zip(*each, strict=True):
            ex = K.extras(row[0])
            for n in ("hl", "hr"):
                if n in ex:
                    ex[n] = [ex[n][0], [K.extras(k)[n][1] for k in row]]
            out.append(K.make(K.frame(row[0]), [K.value(k) for k in row], K.interp(row[0]), **ex))
        return out
    ks = [K.copy(k) for k in ks]
    if not K.frame(ks[0]) - 1e-6 <= f <= K.frame(ks[-1]) + 1e-6:
        return ks
    i = min(range(len(ks)), key=lambda n: abs(K.frame(ks[n]) - f))
    new = abs(K.frame(ks[i]) - f) > 1e-6
    if new:
        i = next(n for n, k in enumerate(ks) if K.frame(k) > f)
    flat = new and K.interp(ks[i - 1]) in ("constant", "linear")
    segments = [a for a in ((i - 2, i - 1, i) if new else (i - 1, i))
                if 0 <= a < len(ks) - 1 and (K.interp(ks[a]) in ("smooth", "bezier") or new and not flat and a == i - 1)]  # fmt: skip
    handles = {j: handles_at(ks, j) for a in segments for j in (a, a + 1)}
    for j, h in handles.items():
        ex = {**K.extras(ks[j]), **{n: [float(x), float(y)] for n, (x, y) in h.items()}, "ht": "free"}
        ks[j] = K.make(K.frame(ks[j]), K.value(ks[j]), "bezier" if j in segments else K.interp(ks[j]), **ex)
    if flat:
        ks.insert(i, K.make(f, float(value_at(ks, f)), K.interp(ks[i - 1])))
    elif new:  # cut the Bezier segment in two (de Casteljau)
        a, b = ks[i - 1], ks[i]
        one, four = np.array([K.frame(a), K.value(a)], float), np.array([K.frame(b), K.value(b)], float)
        p = [one, one + np.array(K.extras(a)["hr"]), four + np.array(K.extras(b)["hl"]), four]
        lo, hi, u = 0.0, 1.0, 0.5
        for _ in range(60):
            u = 0.5 * (lo + hi)
            x = (1 - u) ** 3 * p[0][0] + 3 * u * (1 - u) ** 2 * p[1][0] + 3 * u * u * (1 - u) * p[2][0] + u**3 * p[3][0]
            lo, hi = (u, hi) if x < f else (lo, u)
        q = [(1 - u) * p[n] + u * p[n + 1] for n in range(3)]
        r = [(1 - u) * q[n] + u * q[n + 1] for n in range(2)]
        m = (1 - u) * r[0] + u * r[1]

        def give(k, **h):
            return K.make(K.frame(k), K.value(k), K.interp(k), **{**K.extras(k), **{n: [float(z) for z in d] for n, d in h.items()}})

        ks[i - 1], ks[i] = give(a, hr=q[0] - p[0]), give(b, hl=q[2] - p[3])
        ks.insert(i, K.make(f, float(m[1]), "bezier", hl=[float(z) for z in r[0] - m], hr=[float(z) for z in r[1] - m], ht="free"))
    return ks


def with_handle(ks, i: int, side: str, dx: float, dy: float, align: bool = True) -> list:
    """The keys with key ``i``'s handle pulled to ``(dx, dy)`` from it. The segment becomes bezier and nothing else
    changes shape; with ``align`` the key's other handle turns with it, so the curve stays smooth through the key."""
    ks = [K.copy(k) for k in ks]
    now = {j: handles_at(ks, j) for j in range(max(0, i - 1), min(len(ks), i + 2))}
    if side not in now[i]:
        raise CurveError("no handle on that side of the key")
    h = abs(K.frame(ks[i + (1 if side == "hr" else -1)]) - K.frame(ks[i]))
    dx = min(max(dx, 0.0), h) if side == "hr" else max(min(dx, 0.0), -h)
    now[i][side] = (dx, dy)
    other = "hl" if side == "hr" else "hr"
    turned = align and other in now[i] and abs(dx) > 1e-6
    if turned:
        now[i][other] = (now[i][other][0], dy / dx * now[i][other][0])
    touched = {i if side == "hr" else i - 1} | ({i if other == "hr" else i - 1} if turned else set())
    for j, mine in now.items():
        ends = ({j, j - 1} & touched)  # segments of key j that are bezier from now on
        if not ends:
            continue
        ex = K.extras(ks[j])
        if j == i:
            ht = "aligned" if align else "free"
        elif ex.get("ht") in ("aligned", "free"):
            ht = ex["ht"]
        else:  # in line now: it stays so when it is dragged later
            (lx, ly), (rx, ry) = mine.get("hl", (0.0, 0.0)), mine.get("hr", (0.0, 0.0))
            ht = "aligned" if abs(lx * ry - ly * rx) <= 1e-6 * (1.0 + math.hypot(lx, ly) * math.hypot(rx, ry)) else "free"
        ex.update({n: [float(v[0]), float(v[1])] for n, v in mine.items()}, ht=ht)
        ks[j] = K.make(K.frame(ks[j]), K.value(ks[j]), "bezier" if j in touched else K.interp(ks[j]), **ex)
    return ks


def _ease_in(name: str, t: float) -> float:
    if name == "sine":
        return 1.0 - math.cos(t * math.pi / 2.0)
    if name == "quad":
        return t * t
    if name == "cubic":
        return t * t * t
    if name == "quart":
        return t**4
    if name == "quint":
        return t**5
    if name == "expo":
        return 0.0 if t <= 0.0 else 2.0 ** (10.0 * t - 10.0)
    if name == "circ":
        return 1.0 - math.sqrt(max(0.0, 1.0 - t * t))
    if name == "back":
        return _C3 * t * t * t - _C1 * t * t
    if name == "elastic":
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return -(2.0 ** (10.0 * t - 10.0)) * math.sin((t * 10.0 - 10.75) * _C4)
    if name == "bounce":
        return 1.0 - _bounce_out(1.0 - t)
    raise CurveError(f"unknown easing {name!r}")


def _bounce_out(t: float) -> float:
    n1, d1 = 7.5625, 2.75
    if t < 1.0 / d1:
        return n1 * t * t
    if t < 2.0 / d1:
        t -= 1.5 / d1
        return n1 * t * t + 0.75
    if t < 2.5 / d1:
        t -= 2.25 / d1
        return n1 * t * t + 0.9375
    t -= 2.625 / d1
    return n1 * t * t + 0.984375


def ease(name: str, mode: str | None, t: float) -> float:
    """Easing curve 0..1 -> 0..1 (Penner's), in the given direction."""
    mode = mode or ("out" if name in _OUT_FIRST else "in")
    if mode == "in":
        return _ease_in(name, t)
    if mode == "out":
        return 1.0 - _ease_in(name, 1.0 - t)
    if t < 0.5:
        return 0.5 * _ease_in(name, 2.0 * t)
    return 1.0 - 0.5 * _ease_in(name, 2.0 - 2.0 * t)


def _ease_rate(name: str, mode, t: float) -> float:
    e = 1e-6
    a, b = max(0.0, t - e), min(1.0, t + e)
    return (ease(name, mode, b) - ease(name, mode, a)) / (b - a)


def _segment(ks, i, t):
    """(value, slope per frame) on the segment that starts at key i, t inside [f_i, f_i+1)."""
    f0, v0, it = K.parts(ks[i])
    f1, v1, _ = K.parts(ks[i + 1])
    v0, v1 = _arr(v0), _arr(v1)
    if t == f0:
        val = v0
        if it == "constant":
            return val, 0.0 * v0
    h = f1 - f0
    u = (t - f0) / h
    if it == "constant":
        return v0, 0.0 * v0
    if it == "linear":
        return v0 + (v1 - v0) * u, (v1 - v0) / h
    if it in ("smooth", "ease"):
        if it == "ease":
            m0 = m1 = 0.0
        else:
            m0, m1 = _slope(ks, i), _slope(ks, i + 1)
        u2, u3 = u * u, u * u * u
        val = ((2 * u3 - 3 * u2 + 1) * v0 + (u3 - 2 * u2 + u) * h * m0
               + (-2 * u3 + 3 * u2) * v1 + (u3 - u2) * h * m1)  # fmt: skip
        der = ((6 * u2 - 6 * u) * v0 + (3 * u2 - 4 * u + 1) * h * m0
               + (-6 * u2 + 6 * u) * v1 + (3 * u2 - 2 * u) * h * m1) / h  # fmt: skip
        return val, der
    if it == "bezier":
        return _bezier(ks, i, t)
    mode = ks[i].get("e") if isinstance(ks[i], dict) else None
    return v0 + (v1 - v0) * ease(it, mode, u), (v1 - v0) * _ease_rate(it, mode, u) / h


def _end_slope(ks, i):
    """Slope at an end key for linear extrapolation: the first/last segment's slope at that key."""
    if len(ks) < 2:
        return 0.0 * _arr(K.value(ks[0]))
    if i == 0:
        return _segment(ks, 0, K.frame(ks[0]))[1]
    f_prev = K.frame(ks[-2])
    f_last = K.frame(ks[-1])
    return _segment(ks, len(ks) - 2, f_last - 1e-9 * max(1.0, f_last - f_prev))[1]


def _inside(ks, t):
    frames = [K.frame(k) for k in ks]
    if t >= frames[-1]:
        return _arr(K.value(ks[-1])), 0.0 * _arr(K.value(ks[-1]))
    i = bisect.bisect_right(frames, t) - 1
    return _segment(ks, i, t)


def _keyed(ks, ex, t):
    """Value and slope from the keys and the extrapolation (no modifiers)."""
    f0, fl = K.frame(ks[0]), K.frame(ks[-1])
    v_first, v_last = _arr(K.value(ks[0])), _arr(K.value(ks[-1]))
    if f0 <= t <= fl or len(ks) == 1:
        if t <= f0:
            return v_first, 0.0 * v_first
        return _inside(ks, t)
    if ex == "hold":
        v = v_first if t < f0 else v_last
        return v, 0.0 * v
    if ex == "linear":
        if t < f0:
            m = _end_slope(ks, 0)
            return v_first + m * (t - f0), m
        m = _end_slope(ks, len(ks) - 1)
        return v_last + m * (t - fl), m
    span = fl - f0
    n = math.floor((t - f0) / span)
    local = t - f0 - n * span
    if ex == "bounce" and n % 2:
        v, d = _inside(ks, fl - local)
        return v, -d
    v, d = _inside(ks, f0 + local)
    if ex == "cycle_offset":
        v = v + (v_last - v_first) * n
    return v, d


def _cycled(ks, ex, m: dict, t):
    """The keys repeated as a Cycles modifier says: each side its own way, and only so many times."""
    f0, fl = K.frame(ks[0]), K.frame(ks[-1])
    span = fl - f0
    if len(ks) == 1 or f0 <= t <= fl:
        return _keyed(ks, ex, t)
    side = "before" if t < f0 else "after"
    how, most = M.of(m, side), int(M.of(m, f"{side}_cycles"))
    if how == "none":
        return _keyed(ks, ex, t)
    hold = 1.0
    if most and (f0 - t if side == "before" else t - fl) > most * span:  # past the last copy: its end holds
        t, hold = (f0 - most * span if side == "before" else fl + most * span), 0.0
        inner = t + (1e-9 if side == "before" else -1e-9) * span
        v, d = _keyed(ks, {"repeat": "cycle", "repeat_offset": "cycle_offset", "repeat_mirrored": "bounce"}[how], inner)
        return v, hold * d
    return _keyed(ks, {"repeat": "cycle", "repeat_offset": "cycle_offset", "repeat_mirrored": "bounce"}[how], t)


# ------------------------------------------------------------------ public
def sample(ch, t: float):
    """(value, rate per frame) of a channel (key list or channel dict) at frame ``t``. Scalars come back as float,
    vector channels as numpy arrays."""
    ks, ex, mods = channel_parts(ch)
    if not ks:
        raise CurveError("a channel without keyframes has no keyed value")
    t = float(t)
    if all(M.old(m) for m in mods):
        return _as_ever(lambda t: _keyed(ks, ex, t), mods, t)
    cycles = next((m for m in mods if m["type"] == "cycles" and not M.old(m) and not m.get("mute")), None)
    start = K.frame(ks[0]) if ex == "hold" and cycles is None else min(K.frame(ks[0]), 0.0)
    fn = (lambda t: _keyed(ks, ex, t)) if cycles is None else (lambda t: _cycled(ks, ex, cycles, t))
    key = (repr(ks), ex, repr(cycles)) if any(m["type"] in ("lag", "spring") for m in mods) else None
    return _clean(*modified(fn, mods, start, key)(t))


def modified(fn, mods: list[dict], start: float, key=None):
    """``fn`` (a time -> value, rate) with modifiers on it, as a function of the same kind. ``start`` is where it begins, for what
    looks back; ``key`` stands for ``fn`` where the same key always means the same values (None: nothing is kept)."""
    i = 0
    while i < len(mods):
        j = i
        while j < len(mods) and M.old(mods[j]):
            j += 1
        if j > i:  # these go together the way they did before there were others
            fn = _run(fn, mods[i:j])
        else:
            j = i + 1
            fn = M.chain(fn, mods[i:j], start, None if key is None else (key, repr(mods[:i])), _noise)
        i = j
    return fn


def _run(fn, mods):
    return lambda t: _as_ever(fn, mods, t)


def _clean(v, d):
    return (v, d) if isinstance(v, np.ndarray) and v.ndim else (float(v), float(d))


def _as_ever(fn, mods, t: float):
    """The modifiers there were before scene format 41, exactly as they were worked out then."""
    stepped = [m for m in mods if m["type"] == "stepped"]
    for m in stepped:
        step = float(m.get("step", 2.0))
        off = float(m.get("offset", 0.0))
        if step <= 0:
            raise CurveError("a stepped modifier's step must be > 0 frames")
        t = off + math.floor((t - off) / step + 1e-9) * step
    v, d = fn(t)
    if stepped:
        d = 0.0 * d
    for m in mods:
        if m["type"] == "noise":
            s = float(m.get("strength", 1.0))
            sc = max(float(m.get("scale", 1.0)), 1e-9)
            x = t / sc + float(m.get("phase", 0.0))
            n, dn = _noise(x, int(m.get("seed", 0)))
            v = v + s * n
            if not stepped:
                d = d + s * dn / sc
        elif m["type"] == "limits":
            lo = m.get("min", -math.inf)
            hi = m.get("max", math.inf)
            clipped = np.clip(v, lo, hi)
            d = np.where(clipped != v, 0.0, d) if isinstance(v, np.ndarray) else (0.0 if clipped != v else d)
            v = float(clipped) if isinstance(clipped, float) or np.ndim(clipped) == 0 else clipped
    if isinstance(v, np.ndarray) and v.ndim == 0:
        v, d = float(v), float(d)
    elif not isinstance(v, np.ndarray):
        v, d = float(v), float(d)
    return v, d


def value_at(ch, t: float):
    return sample(ch, t)[0]


def rate_at(ch, t: float):
    return sample(ch, t)[1]


def _hash01(i: int, seed: int) -> float:
    x = (int(i) * 0x9E3779B97F4A7C15 + int(seed) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return (x >> 11) / float(1 << 53)


def _noise(x: float, seed: int) -> tuple[float, float]:
    """Smooth 1D value noise in [-1, 1] and its slope (same as expressions' ``noise``)."""
    i = math.floor(x)
    u = x - i
    a, b = _hash01(i, seed) * 2 - 1, _hash01(i + 1, seed) * 2 - 1
    s = u * u * (3 - 2 * u)
    return a + (b - a) * s, (b - a) * 6 * u * (1 - u)


def key_span(ch) -> tuple[float, float] | None:
    ks, _, _ = channel_parts(ch)
    if not ks:
        return None
    return K.frame(ks[0]), K.frame(ks[-1])
