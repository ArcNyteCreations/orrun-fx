# SPDX-License-Identifier: GPL-3.0-or-later
"""Edits of many keys at once, on any number of channels (docs/plans/motion-cleanup.md M5). Pure data: the Curves editor draws
and asks, these answer.

``Curves`` is {channel: keys} with number values, ``Rows`` {channel: indices of the chosen keys}. Every edit returns the channels
it changes and where the chosen keys are in them; ``None`` says that two keys would land on one frame."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from . import curve as C
from . import keys as K

Curves = dict[str, list]
Rows = dict[str, list[int]]
Edit = tuple[Curves, Rows]
SAME = 1e-6
TINY = 0.01  # the least a selection's length can be scaled to


def _with(k, frame: float | None = None, value: float | None = None, interp: str | None = None, **extra):
    f, v, i = K.parts(k)
    return K.make(f if frame is None else frame, v if value is None else value, i if interp is None else interp, **{**K.extras(k), **extra})


def _placed(curves: Curves, rows: Rows, move: Callable) -> Edit | None:
    """The chosen keys as ``move(channel, key)`` gives them, in order again."""
    out: Curves = {}
    now: Rows = {}
    for chan, mine in rows.items():
        if not mine:
            continue
        new = [K.copy(k) for k in curves[chan]]
        for i in mine:
            new[i] = move(chan, new[i])
        order = sorted(range(len(new)), key=lambda i: K.frame(new[i]))
        new = [new[i] for i in order]
        if any(K.frame(b) - K.frame(a) < SAME for a, b in zip(new, new[1:], strict=False)):
            return None
        at = {i: n for n, i in enumerate(order)}
        out[chan], now[chan] = new, sorted(at[i] for i in mine)
    return out, now


def move(curves: Curves, rows: Rows, frames: float, values: dict[str, float]) -> Edit | None:
    """The chosen keys ``frames`` later and, channel by channel, ``values`` higher."""
    return _placed(curves, rows, lambda c, k: _with(k, K.frame(k) + frames, K.value(k) + values.get(c, 0.0)))


def scale(curves: Curves, rows: Rows, time: float, value: float, frame: float, middle: dict[str, float], snap: bool = True) -> Edit | None:
    """The chosen keys stretched round a frame and each channel's middle value; handles go with them."""
    time = max(TINY, time)

    def to(c: str, k):
        ex = K.extras(k)
        for side in ("hl", "hr"):
            if side in ex:
                ex[side] = [ex[side][0] * time, ex[side][1] * value]
        f = frame + (K.frame(k) - frame) * time
        m = middle.get(c, 0.0)
        return K.make(round(f) if snap and time != 1.0 else f, m + (K.value(k) - m) * value, K.interp(k), **ex)

    return _placed(curves, rows, to)


def delete(curves: Curves, rows: Rows) -> Curves:
    out = {}
    for chan, mine in rows.items():
        if mine:
            gone = set(mine)
            out[chan] = [K.copy(k) for i, k in enumerate(curves[chan]) if i not in gone]
    return out


def interpolation(curves: Curves, rows: Rows, name: str, easing: str | None = None) -> Edit | None:
    """How the curve leaves the chosen keys; ``easing``: in, out or in_out."""
    more = {} if easing is None else {"e": easing}
    return _placed(curves, rows, lambda _c, k: _with(k, interp=name, **more))


def handles(curves: Curves, rows: Rows, kind: str) -> Edit:
    """The chosen keys' handle type (Blender's five). The curve is made Bezier on both sides of them; what the other keys hold
    stays in shape."""
    if kind not in K.HANDLE_TYPES:
        raise ValueError(f"handle type: one of {', '.join(K.HANDLE_TYPES)}")
    out: Curves = {}
    for chan, mine in rows.items():
        if not mine:
            continue
        old, gone = curves[chan], set(mine)
        bent = {j for i in mine for j in (i - 1, i) if 0 <= j < len(old) - 1}  # the segments either side
        new = []
        for i, k in enumerate(old):
            ex = K.extras(k)
            if i in gone or i in bent or i - 1 in bent:
                now = {side: list(at) for side, at in C.handles_at(old, i).items()}
                if i not in gone:
                    if ex.get("ht") in (None, "auto", "auto_clamped", "vector") and K.interp(k) != "bezier":
                        ex["ht"] = "free"
                    ex.update(now)
                elif kind in ("aligned", "free"):
                    ex.update(now, ht=kind)
                    if kind == "aligned" and len(now) == 2 and now["hr"][0] > SAME:
                        ex["hl"] = [now["hl"][0], now["hr"][1] / now["hr"][0] * now["hl"][0]]
                else:
                    ex = {n: v for n, v in ex.items() if n not in ("hl", "hr")}
                    ex["ht"] = kind
                ex.pop("e", None)
            new.append(K.make(K.frame(k), K.value(k), "bezier" if i in bent else K.interp(k), **ex))
        out[chan] = new
    return out, {c: list(r) for c, r in rows.items() if r}


# -- the slider tools: a factor pulled left and right ------------------------------------------------------------------------
def runs(mine: Iterable[int]) -> list[list[int]]:
    """Chosen keys that stand next to each other, group by group."""
    out: list[list[int]] = []
    for i in sorted(mine):
        if out and out[-1][-1] == i - 1:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _average(ks, run, x):
    m = sum(K.value(ks[i]) for i in run) / len(run)
    return [m + (K.value(ks[i]) - m) * x for i in run]


def _ends(ks, run):
    a, b = ks[max(0, run[0] - 1)], ks[min(len(ks) - 1, run[-1] + 1)]
    return (K.frame(a), K.value(a)), (K.frame(b), K.value(b))


def _push_pull(ks, run, x):
    (fa, va), (fb, vb) = _ends(ks, run)
    out = []
    for i in run:
        line = va + (vb - va) * (K.frame(ks[i]) - fa) / max(SAME, fb - fa)
        out.append(line + (K.value(ks[i]) - line) * x)
    return out


def _neighbor(ks, run, x):
    left, right = _ends(ks, run)
    to = (left if x < 0 else right)[1]
    return [K.value(ks[i]) + (to - K.value(ks[i])) * abs(x) for i in run]


def _shear(left: bool):
    def go(ks, run, x):
        (fa, va), (fb, vb) = _ends(ks, run)
        there = [va, vb, *(K.value(ks[i]) for i in run)]
        high, long = max(there) - min(there), max(SAME, fb - fa)
        return [K.value(ks[i]) + x * high * ((K.frame(ks[i]) - fa) if left else (fb - K.frame(ks[i]))) / long for i in run]

    return go


def _time_offset(ks, run, x):
    return [float(C.value_at(ks, K.frame(ks[i]) - x)) for i in run]


# name: (label, what it does, factor that changes nothing, least, most, "%" or "frames", the values it gives)
SLIDERS: dict[str, tuple] = {
    "scale_average": ("Scale Average", "Bigger or smaller round their average", 1.0, 0.0, 2.0, "%", _average),
    "push_pull": ("Push Pull", "Further from, or nearer to, the straight line between the keys on either side", 1.0, 0.0, 2.0, "%", _push_pull),
    "blend_to_neighbor": ("Blend to Neighbor", "Towards the key before (left) or after (right)", 0.0, -1.0, 1.0, "%", _neighbor),
    "shear_left": ("Shear Keys from Left", "Tilted, the left end staying", 0.0, -1.0, 1.0, "%", _shear(True)),
    "shear_right": ("Shear Keys from Right", "Tilted, the right end staying", 0.0, -1.0, 1.0, "%", _shear(False)),
    "time_offset": ("Time Offset", "The same keys with the curve moved earlier or later under them", 0.0, -10.0, 10.0, "frames", _time_offset),
}  # fmt: skip


def slide(curves: Curves, rows: Rows, name: str, x: float) -> Edit | None:
    """One of SLIDERS with factor ``x`` on the chosen keys, each group of neighbours by itself."""
    fn = SLIDERS[name][6]
    new: dict[tuple[str, float], float] = {}
    for chan, mine in rows.items():
        ks = curves[chan]
        for run in runs(mine):
            new.update({(chan, K.frame(ks[i])): v for i, v in zip(run, fn(ks, run, x), strict=True)})
    return _placed(curves, rows, lambda c, k: _with(k, value=float(new[(c, K.frame(k))])))


# -- copy and paste ----------------------------------------------------------------------------------------------------------
def copied(curves: Curves, rows: Rows) -> Curves:
    return {c: [K.copy(curves[c][i]) for i in sorted(mine)] for c, mine in rows.items() if mine}


def pasted(curves: Curves, clip: Curves, frame: float) -> Edit:
    """The copied keys from ``frame`` on: channels of the same name take their own; when none matches, one copied channel goes on
    every channel in ``curves``. A key already on a frame is replaced."""
    first = min(K.frame(k) for ks in clip.values() for k in ks)
    pairs = {c: clip[c] for c in curves if c in clip}
    if not pairs and len(clip) == 1:
        only = next(iter(clip.values()))
        pairs = dict.fromkeys(curves, only)
    out: Curves = {}
    now: Rows = {}
    for chan, ks in pairs.items():
        new = [_with(k, K.frame(k) + frame - first) for k in ks]
        at = [K.frame(k) for k in new]
        old = [K.copy(k) for k in curves[chan] if all(abs(K.frame(k) - f) > SAME for f in at)]
        out[chan] = sorted([*old, *new], key=K.frame)
        fresh = set(at)
        now[chan] = [i for i, k in enumerate(out[chan]) if K.frame(k) in fresh]
    return out, now
