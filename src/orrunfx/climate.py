# SPDX-License-Identifier: GPL-3.0-or-later
"""What a place is like to live in, as plain data: how warm, how wet, and what time of year (docs/plans/vegetation.md).

Nothing is simulated. An area is called temperate, or given its own numbers; areas blend into each other at their
edges; and plants, snow and dry grass all read the same numbers. ``Climate`` numbers are ordinary monthly normals: the
mean of the year, how far summer and winter are from it, and moisture from 0 (desert) to 1 (swamp).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np

from .plants.plant import State
from .plants.species import Species


@dataclass(frozen=True)
class Climate:
    warm: float = 10.0  # mean of the year, C
    swing: float = 9.0  # how much warmer the warmest month is than the mean, C
    wet: float = 0.6  # moisture, 0 desert .. 1 swamp
    wet_swing: float = 0.0  # how much wetter summer is (below 0: wet winters, dry summers)
    latitude: float = 50.0  # day length comes from this; below 0 the seasons are turned round
    by_height: float = 0.0065  # degrees colder per metre up; 0 leaves height out
    by_sun: float = 0.0  # degrees a steep slope facing the sun is warmer (and one facing away is colder)
    ground: float = 0.0  # the height ``warm`` was given at


KINDS: dict[str, Climate] = {
    "temperate": Climate(),
    "maritime": Climate(10.5, 5.5, 0.75, -0.05, 53.0),
    "continental": Climate(7.0, 14.5, 0.5, 0.1, 48.0),
    "mediterranean": Climate(16.0, 8.0, 0.35, -0.25, 39.0),
    "tropical": Climate(26.0, 1.5, 0.85, 0.05, 5.0),
    "monsoon": Climate(26.0, 4.0, 0.6, 0.35, 18.0),
    "savanna": Climate(24.0, 3.5, 0.32, 0.25, 12.0),
    "desert": Climate(23.0, 10.0, 0.06, 0.0, 26.0),
    "steppe": Climate(6.0, 14.0, 0.28, 0.05, 47.0),
    "boreal": Climate(0.0, 16.0, 0.6, 0.05, 61.0),
    "arctic": Climate(-9.0, 12.5, 0.55, 0.05, 71.0),
    "alpine": Climate(2.0, 8.0, 0.7, 0.05, 46.0),
}


@dataclass(frozen=True)
class Year:
    """How this world's year runs."""

    days: float = 365.25  # days in a year
    tilt: float = 23.44  # of the axis, degrees: what makes day length change
    midsummer: float = 0.47  # when the longest day of the north is, as a part of the year
    lag: float = 0.075  # how long after it the warmest day comes


EARTH = Year()
STEPS = 120  # samples of a year


def climate(value) -> Climate:
    """A climate from its name, from numbers, or from a name with some numbers changed ({"kind": "boreal", "warm": 2})."""
    if isinstance(value, Climate):
        return value
    if isinstance(value, str):
        value = {"kind": value}
    v = dict(value or {})
    kind = v.pop("kind", "temperate")
    if kind not in KINDS:
        raise ValueError(f"no climate called {kind!r}: choose from {', '.join(KINDS)}, or give the numbers")
    known = {f.name for f in fields(Climate)}
    if bad := set(v) - known:
        raise ValueError(f"a climate has no {', '.join(sorted(bad))} (it has {', '.join(sorted(known))})")
    return replace(KINDS[kind], **{k: float(x) for k, x in v.items()})


@dataclass
class Here:
    """The climate at many places: arrays of the fields of :class:`Climate` that differ from place to place."""

    warm: np.ndarray
    swing: np.ndarray
    wet: np.ndarray
    wet_swing: np.ndarray
    latitude: np.ndarray


def _area(a: dict, x, y, maps) -> np.ndarray:
    """How much of area ``a`` there is at each place, 0..1. No shape: everywhere."""
    soft = max(float(a.get("soft", 0.0)), 1e-6)
    if a.get("map"):
        if maps is None:
            raise ValueError(f"the area asks for the map {a['map']!r}, and there is none here")
        return np.clip(maps(a["map"], x, y), 0.0, 1.0)
    if "size" in a:
        d = np.hypot(x - a.get("at", (0, 0))[0], y - a.get("at", (0, 0))[1]) - float(a["size"])
    elif a.get("points"):
        from .usermaps import inside, nearest

        p = np.asarray(a["points"], float)[:, :2]
        d, _i, _t = nearest(np.vstack([p, p[:1]]), x, y)
        d = np.where(inside(p, x, y), -d, d)
    else:
        return np.ones(len(x))
    t = np.clip(0.5 - d / (2 * soft), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


BANK = 12.0  # metres from a river or lake over which its ground dries out


def here(areas, x, y, height=None, normal=None, wetness=None, maps=None, to_water=None) -> Here:
    """The climate at the places (x, y).

    ``areas``: a climate, or a list of ``{"climate", "at", "size" | "points" | "map", "soft"}`` with later ones laid over
    earlier ones (the first without a shape is the rest of the land). ``height`` and ``normal`` make high and shaded places
    colder where the climate says so; ``wetness`` (0..1, where rain gathers) makes the ground
    wetter by as much as there is rain to gather, so a desert's hollows stay dry; ``to_water`` (metres to a river or lake) makes
    its banks wet anywhere."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if not isinstance(areas, (list, tuple)):
        areas = [{"climate": areas}]
    got = None
    for a in areas:
        c = climate(a.get("climate"))
        t = c.warm + np.zeros(len(x))
        if height is not None:
            t = t - (np.asarray(height, float) - c.ground) * c.by_height
        if normal is not None and c.by_sun:
            t = t - np.asarray(normal, float)[:, 1] * c.by_sun * (1.0 if c.latitude >= 0 else -1.0)
        row = np.stack([t] + [np.full(len(x), v) for v in (c.swing, c.wet, c.wet_swing, c.latitude)])
        got = row if got is None else got + (row - got) * _area(a, x, y, maps)
    h = Here(*(got if got is not None else np.zeros((5, len(x)))))
    if wetness is not None:
        h.wet = h.wet + (1.0 - h.wet) * h.wet * np.clip(wetness, 0.0, 1.0)
    if to_water is not None:
        h.wet = np.maximum(h.wet, 0.9 * np.exp(-((np.maximum(np.asarray(to_water, float), 0.0) / BANK) ** 2)))
    return h


# -- the year --------------------------------------------------------------------------------------------------------
def warmth(warm, swing, latitude, when, year: Year = EARTH):
    """Temperature at ``when`` (0..1 of the year)."""
    turn = np.where(np.asarray(latitude) < 0, 0.5, 0.0)
    return warm + swing * np.cos(2 * np.pi * (when - year.midsummer - year.lag - turn))


def moisture(h: Here, when: float, year: Year = EARTH):
    turn = np.where(h.latitude < 0, 0.5, 0.0)
    return np.clip(h.wet + h.wet_swing * np.cos(2 * np.pi * (when - year.midsummer - year.lag - turn)), 0.0, 1.0)


def daylight(latitude, when, year: Year = EARTH):
    """Hours of day out of 24."""
    lean = np.radians(year.tilt) * np.cos(2 * np.pi * (when - year.midsummer))
    c = np.clip(-np.tan(np.radians(np.clip(latitude, -89.9, 89.9))) * np.tan(lean), -1.0, 1.0)
    return 24.0 / np.pi * np.arccos(c)


def snow(h: Here, when: float, year: Year = EARTH) -> np.ndarray:
    """How much of the ground is under snow, 0..1: it is freezing, and something fell."""
    t = warmth(h.warm, h.swing, h.latitude, when, year)
    f = np.clip((1.5 - t) / 4.0, 0.0, 1.0)
    return f * np.clip(moisture(h, when, year) / 0.25, 0.0, 1.0)


def dryness(h: Here, when: float, year: Year = EARTH) -> np.ndarray:
    """How brown the grass is, 0..1: warm and short of water."""
    t = warmth(h.warm, h.swing, h.latitude, when, year)
    return np.clip((0.42 - moisture(h, when, year)) / 0.3, 0.0, 1.0) * np.clip((t - 6.0) / 12.0, 0.0, 1.0)


def _ramp(v, a, b):
    t = np.clip((v - a) / np.where(np.abs(b - a) < 1e-9, 1e-9, b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fits(s: Species, h: Here) -> np.ndarray:
    """How well the plant lives at each place: 1 thrives, down to 0 where it doesn't live at all."""
    n = s.needs
    out = np.ones(len(h.warm))
    for v, good, most in ((h.warm, n.warm, n.warm_most), (h.wet, n.wet, n.wet_most)):
        lo, hi = min(most[0], good[0]), max(most[1], good[1])
        low = _ramp(v, lo, good[0]) if good[0] > lo else (v >= lo) * 1.0
        high = _ramp(v, hi, good[1]) if hi > good[1] else (v <= hi) * 1.0
        out = np.minimum(out, np.minimum(low, high))
    return out


def vigour(fit) -> np.ndarray:
    """How tall it gets for its age: plants near the end of their range stay small, they don't vanish at once."""
    return 0.35 + 0.65 * np.sqrt(np.clip(fit, 0.0, 1.0))


STANDS = ("grass", "moss", "mushroom")  # nothing on them falls in autumn


def season(s: Species, h: Here, when: float, year: Year = EARTH, early=0.0) -> dict[str, np.ndarray]:
    """What the plant is doing at ``when`` (0..1 of the year): ``open``, ``left``, ``turned``, ``flower``, ``fruit``, ``dry``.

    Buds open once enough warmth has added up since midwinter (degree days above 5 C, the forester's rule); leaves turn
    when the days get short, sooner where it freezes. ``early``: days each plant is ahead of the others."""
    n, evergreen = s.needs, s.leaf.kept > 1.0 or s.form in STANDS
    m = len(h.warm)
    south = h.latitude < 0
    # the year is walked from midwinter to midwinter
    now = np.mod(when - year.midsummer - 0.5 - np.where(south, 0.5, 0.0) + np.asarray(early) / year.days, 1.0)
    grid = np.arange(STEPS + 1) / STEPS
    at = np.mod(grid + year.midsummer + 0.5, 1.0)
    t = h.warm[:, None] + h.swing[:, None] * np.cos(2 * np.pi * (at - year.midsummer - year.lag))[None]
    day = year.days / STEPS
    heat = np.concatenate([np.zeros((m, 1)), np.cumsum(np.maximum(t[:, :-1] - 5.0, 0.0) * day, 1)], 1)
    lit = np.stack([daylight(np.abs(h.latitude), a, year) for a in at], 1)
    k = np.minimum(now * STEPS, STEPS - 1e-6)
    i = k.astype(int)
    f = k - i
    rows = np.arange(m)
    heat_now = heat[rows, i] * (1 - f) + heat[rows, i + 1] * f
    no_winter = (h.warm - h.swing) > 9.0  # nothing tells it to drop its leaves
    grown = np.where(no_winter, 1.0, _ramp(heat_now, n.bud_heat, n.full_heat))

    # when leaves start to turn: the days are short enough or the first cold, whichever is first, after midsummer
    late = grid[None] > 0.5
    begins = late & ((lit < n.turn_day) | (t < 4.0))
    start = np.where(begins.any(1), np.argmax(begins, 1) / STEPS, 2.0)
    start = np.where(no_winter, 2.0, start)
    since = (now - start) * year.days
    turned = _ramp(since, 0.0, n.turn_time)
    left = 1.0 - _ramp(since, n.turn_time * 0.55, n.turn_time * 1.45)
    if evergreen:
        grown, turned, left = np.ones(m), np.zeros(m), np.ones(m)

    fl = s.flower
    # the growing season of this place, from first buds to the turn, is what ``at`` and ``lasts`` are parts of
    first = np.where(no_winter, 0.0, np.argmax(heat >= n.bud_heat, 1) / STEPS)
    end = np.where(start > 1.0, 1.0, start)
    part = (now - first) / np.maximum(end - first, 1e-3)
    never = ~no_winter & (heat[:, -1] < n.bud_heat)
    flower = _ramp(part, fl.at, fl.at + 0.25 * fl.lasts) * (1.0 - _ramp(part, fl.at + 0.75 * fl.lasts, fl.at + fl.lasts))
    fruit = _ramp(part, fl.at + fl.lasts, fl.at + fl.lasts + 0.35) * (1.0 - _ramp(part, 1.0, 1.12))
    grown, flower, fruit = (np.where(never & (not evergreen), 0.0, a) for a in (grown, flower, fruit))
    dry = dryness(h, when, year)
    if s.form == "grass":  # it doesn't fall, it browns
        dry = np.maximum(dry, 0.75 * _ramp(-warmth(h.warm, h.swing, h.latitude, when, year), -4.0, 6.0))
    return {"open": grown, "left": left, "turned": turned, "flower": flower, "fruit": fruit, "dry": dry}


# A look has few states, so that plants which look alike can share one shape.
BUCKETS = {"open": 4, "left": 4, "turned": 4, "flower": 2, "fruit": 2, "dry": 3, "health": 3}


def groups(now: dict[str, np.ndarray]) -> tuple[list[State], np.ndarray]:
    """Plants that look alike share one shape: the few states there are, and which one each plant has."""
    cols = [np.rint(np.clip(np.broadcast_to(v, len(now["open"])), 0, 1) * BUCKETS[k]).astype(int) for k, v in now.items()]
    rows, which = np.unique(np.stack(cols, 1), axis=0, return_inverse=True)
    return [State(**{k: float(r[i]) / BUCKETS[k] for i, k in enumerate(now)}) for r in rows], which.reshape(-1)
