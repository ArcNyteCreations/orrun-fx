# SPDX-License-Identifier: GPL-3.0-or-later
"""Parts of a window that show something going on (docs/WINDOWS.md "Screens"): graphs that run, a log that fills, drawings with things
that flow in them, maps of lamps, and groups to lay them out in. ``windows.py`` lays them out like its own parts; the nodes are in
``window_nodes.py``. What moves goes by ``time`` [s] in a part's settings, so a frame always looks the same."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import windows as X
from .geometry import GeometryError

SIGNALS = ("steady", "wave", "heartbeat", "breath", "noise", "typed")
FRAMES = ("none", "line", "corners", "side")
MOST = 400  # lines of a drawing, rows of a map or a log
SAMPLES = (160, 1400)  # points of a graph: least, most
BEAT = ((0.16, 0.025, 0.12), (0.255, 0.009, -0.14), (0.28, 0.010, 1.0), (0.31, 0.011, -0.24), (0.52, 0.045, 0.27))  # P Q R S T: when, how long, how high
BEAT_TAKES = 0.8  # s at most: a slow heart rests longer, its beat isn't slower
SIGNS = {"!": "bad", "+": "good", "*": "gold", "~": "dim"}  # in front of a log's line


def stroke(out: X.Sheets, layer: str, P, wide: float, colour, level=1.0, at=(0.0, 0.0), part: str = "", closed: bool = False) -> None:
    """A line through points, ``wide`` across, its corners kept sharp but not long. Colour and level may be one for each point."""
    P = np.asarray(P, float)
    colour, level = np.broadcast_to(np.asarray(colour, float), (len(P), 3)), np.broadcast_to(np.asarray(level, float), (len(P),))
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9]
    if closed and len(P) > 1 and np.linalg.norm(P[0] - P[-1]) <= 1e-9:
        keep[-1] = False
    P, colour, level = P[keep], colour[keep], level[keep]
    n = len(P)
    if n < 2 or wide <= 0:
        return
    way = np.roll(P, -1, 0) - P
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
    after, before = way.copy(), np.roll(way, 1, 0)
    if not closed or n < 3:
        closed = False
        after[-1], before[0] = way[n - 2], way[0]
    side = lambda v: np.c_[-v[:, 1], v[:, 0]]  # noqa: E731
    mid = side(after) + side(before)
    size = np.linalg.norm(mid, axis=1, keepdims=True)
    mid = np.where(size > 1e-6, mid / np.maximum(size, 1e-12), side(after))
    reach = 0.5 * wide / np.clip((mid * side(after)).sum(1), 0.4, 1.0)[:, None]
    q = np.concatenate([P + mid * reach, P - mid * reach]) + np.asarray(at, float)
    i = np.arange(n if closed else n - 1)
    j = (i + 1) % n
    out.add(layer, q, np.concatenate([np.c_[i + n, j + n, j], np.c_[i + n, j, i]]), np.tile(colour, (2, 1)), np.tile(level, 2), part=part)


def dashes(P, on: float, off: float, shift: float, closed: bool = False) -> list[np.ndarray]:
    """The pieces of a line that are drawn when it is dashed, moved along it by ``shift``."""
    P = np.asarray(P, float)
    if closed:
        P = np.concatenate([P, P[:1]])
    step = np.linalg.norm(np.diff(P, axis=0), axis=1)
    far = np.r_[0.0, np.cumsum(step)]
    total, period = far[-1], on + off
    if total <= 0 or period <= 0:
        return []
    if total / period > 400:
        period = total / 400
        on = period * on / (on + off)
    along = lambda d: np.c_[np.interp(d, far, P[:, 0]), np.interp(d, far, P[:, 1])]  # noqa: E731
    got = []
    for k in range(int(np.floor(-shift / period)) - 1, int(np.ceil((total - shift) / period)) + 1):
        a, b = max(k * period + shift, 0.0), min(k * period + shift + on, total)
        if b - a > 1e-3 * period:
            got.append(along(np.r_[a, far[(far > a) & (far < b)], b]))
    return got


def _noise(x: np.ndarray, seed: int) -> np.ndarray:
    """Smooth random values from -1 to 1, one new one at every whole number."""
    i = np.floor(x).astype(np.int64)
    each, of = np.unique(np.r_[i, i + 1], return_inverse=True)
    v = np.array([2.0 * X._rand("noise", seed, int(k)) - 1.0 for k in each])[of]
    f = x - i
    f = f * f * (3.0 - 2.0 * f)
    return v[: len(i)] * (1.0 - f) + v[len(i) :] * f


def _turns(d: dict, t: np.ndarray) -> np.ndarray:
    """How many times the signal has come round at times ``t``: with a keyed rate, what it adds up to."""
    hz, past = max(d["rate"], 0.0) / 60.0, d.get("past")
    if not past:
        return t * hz
    at = np.asarray(past["at"])
    return np.interp(t, at, past["turns"]) + np.minimum(t - at[0], 0.0) * past["rate"][0] / 60.0


def _when(d: dict, x: np.ndarray) -> np.ndarray:
    """The times at which the signal has come round ``x`` times."""
    hz, past = max(d["rate"], 0.0) / 60.0, d.get("past")
    if not past:
        return x / hz if hz > 0 else np.full(np.shape(x), np.inf)
    got = np.interp(x, past["turns"], past["at"])
    first = max(past["rate"][0], 1e-9) / 60.0
    return got + np.minimum(x - past["turns"][0], 0.0) / first


def _was(d: dict, name: str, t: np.ndarray):
    return np.interp(t, d["past"]["at"], d["past"][name]) if d.get("past") else d[name]


def signal(d: dict, t: np.ndarray) -> np.ndarray:
    """What a graph shows at times ``t`` [s]."""
    kind, amount, seed = d["signal"], _was(d, "amount", t), int(d["seed"])
    y = _was(d, "value", t) + d["drift"] * t / 60.0
    x = _turns(d, t)
    if kind == "wave":
        y = y + amount * np.sin(2.0 * np.pi * x)
    elif kind == "noise":
        y = y + amount * _noise(x, seed)
    elif kind == "breath":
        f = x - np.floor(x)
        y = y + amount * np.where(f < 0.4, 0.5 - 0.5 * np.cos(np.pi * f / 0.4), (0.5 + 0.5 * np.cos(np.pi * np.minimum((f - 0.4) / 0.45, 1.0))))
    elif kind == "heartbeat":
        beat = np.floor(x)
        each, of = np.unique(beat, return_inverse=True)
        s = ((x - beat) - _late(d, each)[of]) / _share(d, beat)  # through this beat, from 0
        y = y + amount * sum(h * np.exp(-0.5 * ((s - at) / w) ** 2) for at, w, h in BEAT)
    elif kind == "typed" and d["numbers"]:
        v = np.asarray(d["numbers"], float)
        n = len(v)
        k = (x * n) % n
        i = k.astype(np.int64) % n
        y = y + amount * (v[i] * (1.0 - (k - np.floor(k))) + v[(i + 1) % n] * (k - np.floor(k)))
    if d["rough"]:
        y = y + 0.12 * d["rough"] * np.where(amount == 0.0, 1.0, np.abs(amount)) * _noise(np.maximum(t, 0.0) * 6.0 if d.get("past") else t * max(6.0, d["rate"] / 10.0), seed + 1)
    return y


def _share(d: dict, beat: np.ndarray) -> np.ndarray:
    """How much of the time between two heartbeats one takes."""
    hz = _was(d, "rate", _when(d, beat)) / 60.0 if d.get("past") else d["rate"] / 60.0
    return np.clip(BEAT_TAKES * np.broadcast_to(hz, beat.shape), 1e-6, 1.0)


def _late(d: dict, beat: np.ndarray) -> np.ndarray:
    """How much later each heartbeat comes, as a share of the time between two."""
    room = np.minimum(0.35 * d["rough"], 1.0 - 0.7 * _share(d, beat))  # (the whole beat fits)
    return room * np.array([X._rand("beat", int(d["seed"]), int(k)) for k in beat])


def _beats(d: dict, a: float, b: float) -> np.ndarray:
    """Moments from ``a`` to ``b`` at which a heartbeat has its corners: a tip is far shorter than the time between two."""
    first, last = _turns(d, np.array([a, b]))
    if last - first > MOST or last <= first:
        return np.zeros(0)
    beat = np.arange(np.floor(first) - 1, np.floor(last) + 1)
    at = np.unique(np.concatenate([m + w * np.linspace(-3.0, 3.0, 13) for m, w, _h in BEAT]))
    t = _when(d, (beat + _late(d, beat))[:, None] + at * _share(d, beat)[:, None])
    return t[(t > a) & (t < b)]


def _typed(d: dict, a: float, b: float) -> np.ndarray:
    """Moments from ``a`` to ``b`` at which a typed number is reached, so that none is passed over."""
    n = len(d["numbers"])
    first, last = _turns(d, np.array([a, b])) * n
    if not n or last - first > 4 * SAMPLES[1] or last <= first:
        return np.zeros(0)
    t = _when(d, np.arange(np.ceil(first), np.floor(last) + 1) / n)
    return t[(t > a) & (t < b)]


class GraphPart(X.Part):
    """A value over the last seconds, now at the right. Marks show where it should be; outside them it is in the bad colour."""

    weight = 12

    def __init__(self, st: X.Style, d: dict, wide: float):
        self.st, self.d, self.wide = st, d, wide
        self.row = X.LINE * st.size * d["size"] if d["label"] or d["show"] else 0.0
        self.plot = d["high"] * st.size
        self.high = self.row + self.plot + 0.1 * st.size

    def draw(self, out, x, y, u):
        st, d, wide = self.st, self.d, self.wide
        u = float(np.clip(u * d["shown"], 0.0, 1.0))
        if u <= 0.0:
            return
        come, line = min(1.0, 4.0 * u), d["thick"] * 0.05 * st.size
        c, bad = np.asarray(st.colour(d["colour"], d["own"]), float), np.asarray(st.look.bad, float)
        lo, hi = d["least"], d["most"]
        if hi <= lo:
            raise GeometryError("a graph's bottom has to be below its top")
        t1 = d["time"]
        span = max(d["span"], 1e-3)
        n = int(np.clip(span * d["rate"] / 60.0 * (90.0 if d["signal"] != "heartbeat" else 8.0), *SAMPLES))
        dt = span / n
        t = np.r_[t1 - span, np.arange(np.ceil((t1 - span) / dt + 1e-6), np.floor(t1 / dt - 1e-6) + 1) * dt, t1]  # (the same moments from frame to frame, so it slides and doesn't shimmer)
        if d["signal"] == "heartbeat":
            t = np.unique(np.r_[t, _beats(d, t1 - span, t1)])
        elif d["signal"] == "typed":
            t = np.unique(np.r_[t, _typed(d, t1 - span, t1)])
        v = signal(d, t)
        top = y - self.row
        at_x = lambda s: wide * (s - (t1 - span)) / span  # noqa: E731
        at_y = lambda w: -self.plot * (1.0 - np.clip((np.asarray(w, float) - lo) / (hi - lo), 0.0, 1.0))  # noqa: E731
        low, high = (d["low"], d["top"]) if d["marks"] else (-np.inf, np.inf)
        out_of = (v < low) | (v > high)
        now = float(signal({**d, "rough": 0.0}, np.array([t1]))[0]) if d["signal"] == "typed" else d["value"] + d["drift"] * t1 / 60.0
        wrong = now < low or now > high
        if self.row:
            room = 0.0
            if d["show"]:
                said = f"{now:,.{d['decimals']}f}" + (f" {d['unit']}" if d["unit"] else "")
                w = X.words(st, said, 0.0, d["size"], bold=True)
                if w.wide > wide:
                    w = X.words(st, said, 0.0, d["size"] * wide / w.wide, bold=True)
                room = w.wide + 0.4 * st.size
                X.write(out, st, w, x + wide - w.wide, y, "bad" if wrong else d["colour"], d["own"], come, "fade", part="graph")
            if d["label"]:
                w = X.words(st, d["label"], 0.0, d["size"])
                if w.wide > wide - room:
                    w = X.words(st, d["label"], 0.0, d["size"] * max(wide - room, 0.05 * wide) / w.wide)
                X.write(out, st, w, x, y - 0.5 * (self.row - w.high), "text", None, come, "", part="graph")
        dim, thin = np.asarray(st.look.dim, float), 0.018 * st.size
        if d["grid"]:
            for i in range(d["grid"] + 1):
                stroke(out, "frame", [(0.0, -self.plot * i / d["grid"]), (wide, -self.plot * i / d["grid"])], thin, dim, 0.35 * come, (x, top), "grid")
            every = span / max(1, round(wide / max(self.plot, 1e-9) * d["grid"]))
            for k in range(int(np.ceil((t1 - span) / every)), int(np.floor(t1 / every)) + 1):
                stroke(out, "frame", [(at_x(k * every), -self.plot), (at_x(k * every), 0.0)], thin, dim, 0.35 * come, (x, top), "grid")
        if d["marks"]:
            a, b = float(at_y(low)), float(at_y(high))
            if b > a:
                out.area("bars", X.rect(0.0, a, wide, b), c, 0.06 * come, (x, top), part="mark")
            for h in (a, b):
                for q in dashes([(0.0, h), (wide, h)], 0.22 * st.size, 0.16 * st.size, 0.0):
                    stroke(out, "frame", q, thin, c, 0.5 * come, (x, top), "mark")
        X_, Y = at_x(t), at_y(v)
        k = X_ <= wide * u + 1e-12
        if k.sum() < 2:
            return
        X_, Y, off = X_[k], Y[k], out_of[k]
        age = np.clip(X_ / max(X_[-1], 1e-9), 0.0, 1.0)
        level = 0.35 + 0.65 * age if d["fade"] else np.ones(len(X_))
        col = np.where(off[:, None], bad, c)
        if d["fill"]:
            m = len(X_)
            i = np.arange(m - 1)
            foot = np.full(m, -self.plot)
            out.add("bars", np.concatenate([np.c_[X_, Y], np.c_[X_, foot]]) + (x, top), np.concatenate([np.c_[i + m, i + m + 1, i + 1], np.c_[i + m, i + 1, i]]), np.tile(col, (2, 1)), np.r_[0.28 * level, 0.02 * level] * come, part="graph")
        stroke(out, "text", np.c_[X_, Y], line, col, level, (x, top), "graph")
        if st.halo > 0:
            stroke(out, "halo", np.c_[X_, Y], line + 0.5 * st.halo * st.size, col, 0.22 * level, (x, top), "graph")
        r = 1.6 * line
        end = (float(np.clip(X_[-1], r, wide - r)), float(np.clip(Y[-1], -self.plot + r, -r)))
        out.area("text", X.outline(2 * r, 2 * r, "round", r - 1e-7), col[-1], 1.0, (x + end[0], top + end[1]), part="graph")


def clock(s: float) -> str:
    s = int(np.floor(s))
    return f"{s // 3600 % 24:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


class LogPart(X.Part):
    """Lines that come one after another, the newest at the foot, the oldest leaving at the top."""

    weight = 12

    def __init__(self, st: X.Style, d: dict, wide: float):
        self.st, self.d, self.wide = st, d, wide
        self.rows = [r.strip() for r in d["rows"].split("\n") if r.strip()][:MOST]
        self.step = X.LINE * d["lines"] * d["size"] * st.size
        self.high = self.step * int(d["seen"])
        self.gap = 0.6 * st.size * d["size"]
        s = d["size"]
        self.mark = X.words(st, "00:00:00", 0.0, s).wide + self.gap if d["clock"] else 0.0
        far = max((sum(X.words(st, c.strip(), 0.0, s).wide + self.gap for c in r.lstrip("!+*~").split("|")) for r in self.rows), default=0.0) + self.mark
        self.fit = min(1.0, wide / far) if far > 0 else 1.0

    def draw(self, out, x, y, u):
        st, d = self.st, self.d
        u = float(np.clip(u * d["shown"], 0.0, 1.0))
        if u <= 0.0 or not self.rows:
            return
        every, seen, many = max(d["every"], 1e-3), int(d["seen"]), len(self.rows)
        gone = d["time"] / every + int(d["before"])  # lines that have come
        if not d["again"]:
            gone = min(gone, many + 1.0 - 1e-6)  # (the last one stays)
        last = int(np.floor(gone + 1e-9)) if d["again"] else min(int(np.floor(gone + 1e-9)), many)
        since = (gone - last) * every  # s since the newest came
        slide = min(1.0, since / min(0.2, 0.5 * every))
        slide = 1.0 - (1.0 - slide) ** 3
        there = last <= int(d["before"])  # what is there at the start has come long ago
        if there:
            slide = 1.0
        size = d["size"] * self.fit
        for i in range(max(0, last - seen - 1), last):
            if i >= many and not d["again"]:
                continue
            place = last - i  # 1: the newest
            up = min(max(place - 1.0 + slide, 1.0), seen)  # lines above the foot, while it moves up; none leaves the log's room
            row = self.rows[i % many]
            role = SIGNS.get(row[0], d["colour"])
            row = row[1:].strip() if row[0] in SIGNS else row
            newest = place == 1
            edge = max(1.0 - 2.0 * slide, 0.0) if place > seen else 1.0  # (gone before the next is in its place)
            level = u * edge * (1.0 if newest else max(1.0 - 0.6 * (place - 1) / max(seen - 1, 1), 0.4)) * (max(2.0 * slide - 1.0, 0.0) if newest else 1.0)
            if level <= 0.0:
                continue
            top = y - self.high + up * self.step
            if d["clock"]:
                w = X.words(st, clock(d["start"] + (i + 1 - int(d["before"])) * every), 0.0, size)
                X.write(out, st, w, x, top - 0.5 * (self.step - w.high), "dim", None, 1.0, "fade", level, "log", halo=0.0)
            cells = [c.strip() for c in row.split("|")]
            for j, c in enumerate(cells):
                w = X.words(st, c, 0.0, size)
                left = x + self.mark * self.fit if j == 0 else x + self.wide - sum(X.words(st, q, 0.0, size).wide + self.gap * self.fit for q in cells[j:]) + self.gap * self.fit
                share = min(1.0, since / max(min(0.6, 0.8 * every), 1e-6)) if newest and d["types"] and not there else 1.0
                X.write(out, st, w, left, top - 0.5 * (self.step - w.high), role, d["own"], share, "letters", level, "log", halo=None if newest else 0.0)


def inside(P: np.ndarray, room, closed: bool = False) -> list[tuple[float, np.ndarray, bool]]:
    """The pieces of a line that lie in a box from 0, 0 to ``room``: how far along each begins, its points, whether it closes."""
    P, room = np.asarray(P, float), np.asarray(room, float)
    if ((P >= 0.0) & (P <= room)).all():
        return [(0.0, P, closed)]
    if closed:
        P = np.concatenate([P, P[:1]])
    got: list = []
    far = 0.0
    for a, b in zip(P[:-1], P[1:], strict=True):
        way = b - a
        lo, hi = 0.0, 1.0
        for k in (0, 1):
            if way[k] == 0.0:
                if not 0.0 <= a[k] <= room[k]:
                    hi = -1.0
            else:
                s = sorted((-a[k] / way[k], (room[k] - a[k]) / way[k]))
                lo, hi = max(lo, s[0]), min(hi, s[1])
        long = float(np.linalg.norm(way))
        if hi > lo:
            if lo == 0.0 and got and got[-1][2]:
                got[-1][1].append(a + way * hi)
            else:
                got.append([far + lo * long, [a + way * lo, a + way * hi], False])
            got[-1][2] = hi == 1.0  # (the next one goes on from here)
        elif got:
            got[-1][2] = False
        far += long
    return [(s, np.clip(np.array(q), 0.0, room), False) for s, q, _on in got]


DRAWS = {"size": 2, "line": 4, "loop": 6, "area": 6, "flow": 4, "circle": 3, "dot": 3, "text": 3, "thick": 1, "at": 0}
_DRAW_HELP = "size, line, loop, area, flow, circle, dot, text, thick or at"


@lru_cache(maxsize=512)
def read_drawing(text: str) -> tuple:
    """A drawing's lines as (what, colour, brightness, blinks, numbers, words), and its size."""
    got, size = [], (100.0, 60.0)
    rows = [r.strip() for r in text.split("\n")]
    if len(rows) > MOST:
        raise GeometryError(f"a drawing has at most {MOST} lines")
    for i, r in enumerate(rows, 1):
        if not r or r.startswith("#"):
            continue
        bits = r.split()
        what = bits.pop(0).lower()
        where = f"line {i} of the drawing"
        if what not in DRAWS:
            raise GeometryError(f"{where} starts with {what!r}: write {_DRAW_HELP}")
        role, bright, blink = "main", 1.0, False
        if what in ("line", "loop", "area", "flow", "circle", "dot", "text"):
            if not bits:
                raise GeometryError(f"{where} needs a colour: {', '.join(X.ROLES[:-1])}")
            role = bits.pop(0)
            blink = role.endswith("!")
            role, _, share = role.rstrip("!").partition("@")
            if role not in X.ROLES[:-1]:
                raise GeometryError(f"{where}: {role!r} is no colour of a look; they are {', '.join(X.ROLES[:-1])}")
            if share:
                bright = _number(share, where)
        words = ""
        if what == "text":
            words = " ".join(bits[3:])
            bits = bits[:3]
        v = [_number(b, where) for b in bits]
        if len(v) < DRAWS[what] or (what in ("line", "loop", "area", "flow") and len(v) % 2):
            raise GeometryError(f"{where}: {what} needs {'x and y for each point' if len(v) % 2 and what in ('line', 'loop', 'area', 'flow') else f'{DRAWS[what]} numbers'}")
        if what == "size":
            if min(v[:2]) <= 0:
                raise GeometryError(f"{where}: a size is above 0")
            size = (v[0], v[1])
        else:
            got.append((what, role, bright, blink, tuple(v), words))
    return tuple(got), size


def _number(t: str, where: str) -> float:
    try:
        v = float(t)
    except ValueError:
        v = np.nan
    if not np.isfinite(v) or abs(v) > 1e6:
        raise GeometryError(f"{where}: {t!r} is no number")
    return v


class DrawingPart(X.Part):
    """Lines, areas and texts at typed places: a plan, a body, a loop of pipes. ``flow`` lines run, colours with ! blink."""

    weight = 12

    def __init__(self, st: X.Style, d: dict, wide: float):
        self.st, self.d = st, d
        self.does, (w, h) = read_drawing(d["drawing"])
        self.size = (w, h)
        self.k = wide * d["size"] / w
        self.left = {"left": 0.0, "middle": 0.5, "right": 1.0}[d["across"]] * (wide - w * self.k)
        self.high = h * self.k

    def draw(self, out, x, y, u):
        st, d, k = self.st, self.d, self.k
        u = float(np.clip(u * d["shown"], 0.0, 1.0))
        if u <= 0.0:
            return
        base = np.array([x + self.left, y - self.high])
        room = np.array(self.size)
        thick, turn, shift = 1.0, np.eye(2), np.zeros(2)
        unit = d["thick"] * 0.045 * st.size
        on = d["blink"] % 1.0 < 0.6
        box = X.rect(0.0, 0.0, room[0] * k, room[1] * k)
        n = len(self.does)
        for i, (what, role, bright, blink, v, text) in enumerate(self.does):
            if what == "thick":
                thick = max(v[0], 0.0)
                continue
            if what == "at":
                a = np.radians(v[2]) if len(v) > 2 else 0.0
                turn, shift = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]), np.array(v[:2] if len(v) > 1 else (0.0, 0.0))
                continue
            come = float(np.clip(u * (n + 4) - i, 0.0, 4.0)) / 4.0
            level = bright * come * (1.0 if on or not blink else 0.12)
            if level <= 0.0:
                continue
            c = st.colour(role)
            P = (np.asarray(v if what in ("line", "loop", "area", "flow") else v[:2], float).reshape(-1, 2) @ turn + shift) * k
            wide = thick * unit
            if what in ("line", "loop"):
                for _far, q, closed in inside(P, room * k, what == "loop"):
                    stroke(out, "text", q, wide, c, level, base, "drawing", closed)
                    if st.halo > 0:
                        stroke(out, "halo", q, wide + 0.4 * st.halo * st.size, c, 0.18 * level, base, "drawing", closed)
            elif what == "area":
                if (P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]).sum() < 0:  # (typed the other way round)
                    P = P[::-1]
                area = X._M().CrossSection([P * X.K]) ^ box
                out.area("bars", area, c, 0.35 * level, base, part="drawing")
            elif what == "flow":
                for far, piece, _closed in inside(P, room * k):
                    stroke(out, "bars", piece, 0.5 * wide, c, 0.25 * level, base, "drawing")
                    for q in dashes(piece, 0.28 * st.size, 0.3 * st.size, d["flow"] * st.size - far):
                        stroke(out, "text", q, 1.3 * wide, c, level, base, "drawing")
            elif what in ("circle", "dot"):
                r = max(v[2], 0.0) * k
                if r <= 0.0:
                    continue
                a = 2.0 * np.pi * np.arange(40) / 40
                ring = P[0] + r * np.c_[np.cos(a), np.sin(a)]
                if what == "circle":
                    for _far, q, closed in inside(ring, room * k, True):
                        stroke(out, "text", q, wide, c, level, base, "drawing", closed)
                else:
                    out.area("bars", X._M().CrossSection([ring * X.K]) ^ box, c, level, base, part="drawing")
            elif text:
                P = np.clip(P[0], 0.0, room * k)
                s = max(v[2], 1e-3) * d["letters"]
                w = X.words(st, text, 0.0, s)
                free = room[0] * k - P[0]
                if free < 0.02 * st.size:  # (it lies past the edge)
                    continue
                if w.wide > free:
                    w = X.words(st, text, 0.0, s * free / w.wide)
                y0 = float(np.clip(P[1] + 0.5 * w.high, min(w.high, self.high), self.high))
                X.write(out, st, w, base[0] + P[0], base[1] + y0, role, None, 1.0, "fade", level, "drawing")


CELLS = "# on, o an empty frame, . a point, x crossed out, ! blinks, + good, * gold, a space: nothing"


class CellsPart(X.Part):
    """A map of lamps, one for each letter typed: rooms, seats, engines, and which of them are on."""

    weight = 10

    def __init__(self, st: X.Style, d: dict, wide: float):
        self.st, self.d = st, d
        self.rows = d["rows"].split("\n")[:MOST]
        self.cols = max((len(r) for r in self.rows), default=0) or 1
        if self.cols > MOST:
            raise GeometryError(f"a row has at most {MOST} lamps")
        self.step = wide / self.cols
        self.tall = self.step * d["shape"]
        self.high = self.tall * len(self.rows)

    def draw(self, out, x, y, u):
        st, d = self.st, self.d
        u = float(np.clip(u * d["shown"], 0.0, 1.0))
        if u <= 0.0:
            return
        gap = float(np.clip(d["gap"], 0.0, 0.9))
        w, h = self.step * (1.0 - gap), self.tall - self.step * gap
        if h <= 0:
            h = self.tall * (1.0 - gap)
        whole = X.outline(w, h, "cut" if st.look.corner in ("cut", "two cut") else "round" if st.look.corner in ("round", "scooped") else "square", 0.22 * min(w, h))
        line = min(0.1 * min(w, h), 0.03 * st.size)
        frame = whole - whole.offset(-line * X.K, X._M().JoinType.Miter)
        dot = X.outline(0.3 * min(w, h), 0.3 * min(w, h), "square", 0.0)
        cross = X._M().CrossSection([np.array([[-0.5 * w, -0.5 * h + line], [-0.5 * w, -0.5 * h], [-0.5 * w + line, -0.5 * h], [0.5 * w, 0.5 * h - line], [0.5 * w, 0.5 * h], [0.5 * w - line, 0.5 * h]]) * X.K])
        made = {"fill": X.faces(whole), "frame": X.faces(frame), "dot": X.faces(dot), "cross": X.faces(cross)}
        put: dict[tuple, list] = {}
        on = d.get("blink", 0.0) % 1.0 < 0.6
        total = len(self.rows) * self.cols
        for r, row in enumerate(self.rows):
            for c, ch in enumerate(row):
                if ch.isspace() or (r * self.cols + c) / total > u:
                    continue
                at = (x + (c + 0.5) * self.step, y - (r + 0.5) * self.tall)
                if ch in "#+*" and d["out"] > 0 and X._rand("lamp", int(d["seed"]), r, c) < d["out"]:
                    ch = "o"
                role = {"!": "bad", "+": "good", "*": "gold"}.get(ch, d["colour"])
                if ch == ".":
                    put.setdefault(("dot", "dim", 0.8), []).append(at)
                elif ch in "ox":
                    put.setdefault(("frame", "dim", 0.6), []).append(at)
                    if ch == "x":
                        put.setdefault(("cross", "dim", 0.8), []).append(at)
                elif ch == "!" and not on:
                    put.setdefault(("frame", role, 0.6), []).append(at)
                else:
                    put.setdefault(("fill", role, 1.0), []).append(at)
        for (shape, role, level), spots in put.items():
            P, t = made[shape]
            Q = np.asarray(spots)
            n = len(P)
            out.add("bars" if shape == "fill" else "frame", (P[None] + Q[:, None]).reshape(-1, 2), (t[None] + n * np.arange(len(Q))[:, None, None]).reshape(-1, 3), st.colour(role, d["own"]), level, part="lamp")


class GroupPart(X.Part):
    """Parts under one another, with a title and a frame of their own."""

    def __init__(self, st: X.Style, d: dict, wide: float):
        self.st, self.d, self.wide = st, d, wide
        pad = min(d["padding"] * st.size, 0.45 * wide)
        self.left = {"none": 0.0, "side": pad}.get(d["frame"], pad)
        self.right = 0.0 if d["frame"] in ("none", "side") else pad
        self.edge = 0.0 if d["frame"] in ("none", "side") else pad
        inner = max(wide - self.left - self.right, 0.1 * wide)
        self.title = X.words(st, d["title"], 0.0, d["size"], st.look.title_font) if d["title"] else None
        if self.title is not None and self.title.wide > inner:
            self.title = X.words(st, d["title"], 0.0, d["size"] * inner / self.title.wide, st.look.title_font)
        self.parts = [X.make(st, it, inner) for it in d["items"]]
        self.gap = d["gap"] * st.size
        head = self.title.high if self.title is not None else 0.0
        rows = len(self.parts) + (self.title is not None)
        self.high = max(2.0 * self.edge + head + sum(p.high for p in self.parts) + self.gap * max(rows - 1, 0), d["least"] * st.size)
        self.weight = (self.title.count if self.title is not None else 0) + sum(p.weight for p in self.parts) or 1

    def draw(self, out, x, y, u):
        st, d, w, h = self.st, self.d, self.wide, self.high
        if u <= 0.0:
            return
        c, line, come = st.colour(d["colour"], d["own"]), 0.03 * st.size, min(1.0, 4.0 * u)
        if d["frame"] == "side":
            stroke(out, "frame", [(0.0, 0.0), (0.0, -h * come)], 2.0 * line, c, 0.7, (x + line, y), "group")
        elif d["frame"] != "none":
            shape = X.outline(w, h, st.look.corner if st.look.corner != "scooped" else "round", min(0.4 * st.size, 0.2 * h))
            edge = shape - shape.offset(-line * X.K, X._M().JoinType.Miter)
            if d["frame"] == "corners":
                a = min(1.2 * st.size, 0.3 * w, 0.3 * h)
                edge = edge - X.rect(-0.5 * w + a, -h, 0.5 * w - a, h) - X.rect(-w, -0.5 * h + a, w, 0.5 * h - a)
            out.area("frame", edge, c, 0.55 * come, (x + 0.5 * w, y - 0.5 * h), part="group")
        shares = X.spread(([max(4, self.title.count)] if self.title is not None else []) + [p.weight for p in self.parts], u)
        y -= self.edge
        if self.title is not None:
            v = shares.pop(0)
            X.write(out, st, self.title, x + self.left, y, "main" if d["colour"] == "dim" else d["colour"], d["own"], v, part="group")
            y -= self.title.high + self.gap
        for p, v in zip(self.parts, shares, strict=True):
            if v > 0.0:
                p.place(out, x + self.left, y, v)
            y -= p.high + self.gap


PARTS = {"graph": GraphPart, "log": LogPart, "drawing": DrawingPart, "lamps": CellsPart, "group": GroupPart}
