# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair, brows and lashes of a person (``person.py``), made from a few numbers kept on the scene's character.

``grow(package, settings)`` lays out guide hairs: each starts on the scalp, follows the way the style is combed over the
head and falls from there, and a cut ends it. The film's hairs (50,000 and more) are blends of the guides near them,
gathered into locks. ``Mover`` moves the guides with the head through the fibre solver (gravity, air, the head they
rest on); brows and lashes ride the skin under them, so they follow the face. ``HairPose`` is one frame: ``segments``
for the viewport, ``curves`` for a render."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

STYLES = {  # length: of a hair for the short ones and what is tied, else how far under the eyes the ends hang, in eye-to-crown heights
    "short": {"length": 0.55, "fringe": 0.0, "part": 0.5, "wave": 0.15, "volume": 1.0},
    "bob": {"length": 1.0, "fringe": 0.0, "part": 0.6, "wave": 0.2, "volume": 1.0},
    "buzz cut": {"length": 0.08, "fringe": 0.0, "part": 0.3, "wave": 0.0, "volume": 0.4},
    "crew cut": {"length": 0.26, "fringe": 0.0, "part": 0.3, "wave": 0.05, "volume": 0.7},
    "side part": {"length": 0.85, "fringe": 0.0, "part": 0.95, "wave": 0.15, "volume": 1.1},
    "slicked back": {"length": 0.95, "fringe": 0.0, "part": 0.0, "wave": 0.05, "volume": 0.6},
    "pixie": {"length": 0.60, "fringe": 0.5, "part": 0.7, "wave": 0.2, "volume": 1.0},
    "short curls": {"length": 0.60, "fringe": 0.0, "part": 0.3, "wave": 0.2, "volume": 1.3, "curl": 0.7},
    "afro": {"length": 0.62, "fringe": 0.0, "part": 0.0, "wave": 0.0, "volume": 1.0, "curl": 0.8},
    "bob with a fringe": {"length": 0.95, "fringe": 0.7, "part": 0.0, "wave": 0.1, "volume": 1.0},
    "shoulder length": {"length": 1.75, "fringe": 0.0, "part": 0.5, "wave": 0.35, "volume": 1.0},
    "long straight": {"length": 3.0, "fringe": 0.0, "part": 0.2, "wave": 0.08, "volume": 0.8},
    "long wavy": {"length": 2.9, "fringe": 0.0, "part": 0.5, "wave": 1.0, "volume": 1.1},
    "long curls": {"length": 2.5, "fringe": 0.0, "part": 0.4, "wave": 0.5, "volume": 1.5, "curl": 0.8},
    "ponytail": {"length": 2.4, "fringe": 0.0, "part": 0.0, "wave": 0.25, "volume": 0.7},
    "low ponytail": {"length": 2.2, "fringe": 0.0, "part": 0.2, "wave": 0.15, "volume": 0.7},
    "pigtails": {"length": 1.7, "fringe": 0.0, "part": 0.0, "wave": 0.3, "volume": 0.7},
    "bun": {"length": 2.6, "fringe": 0.0, "part": 0.0, "wave": 0.05, "volume": 0.7},
}
for _s in STYLES.values():
    _s.setdefault("curl", 0.0)
PINNED = ("bun", "buzz cut")  # goes with the head as it is
CUT = ("short", "buzz cut", "crew cut", "side part", "slicked back", "pixie", "short curls", "afro")  # short all over
# where tied hair is gathered: (to the side, back from the ears, over the eyes), in eye-to-crown heights
TIED = {"ponytail": (0.0, 1.0, 0.62), "low ponytail": (0.0, 0.86, -0.28), "pigtails": (0.72, 0.42, 0.12), "bun": (0.0, 0.92, 0.72)}
LENGTHS = {"short": (0.2, 1.2), "bob": (0.2, 1.15), "bob with a fringe": (0.2, 1.15), "buzz cut": (0.04, 0.3), "crew cut": (0.1, 0.6)}
LONG = 1.15  # further than this under the eyes hair lies on the shoulders
BEARDS: dict[str, dict | None] = {  # length in eye-to-crown heights, how many hairs, where: 1 the cheeks and jaw, 0 only round the mouth, "lip" the lip alone
    "none": None,
    "stubble": {"length": 0.014, "count": 9000, "where": 1.0},
    "short": {"length": 0.07, "count": 12000, "where": 1.0},
    "full": {"length": 0.24, "count": 15000, "where": 1.0},
    "long": {"length": 0.62, "count": 16000, "where": 1.0},
    "goatee": {"length": 0.13, "count": 5000, "where": 0.0},
    "moustache": {"length": 0.10, "count": 2200, "where": "lip"},
}
BEARD_AGE = 16
BROWS = {  # arch, thickness, hairs, their length: each times the natural brow's
    "natural": (1.0, 1.0, 1.0, 1.0),
    "thin": (1.15, 0.55, 0.65, 0.9),
    "thick": (0.9, 1.45, 1.6, 1.05),
    "straight": (0.25, 1.1, 1.1, 1.0),
    "arched": (1.9, 0.85, 0.95, 0.95),
    "bushy": (0.9, 1.6, 1.8, 1.45),
}
COLOURS = {  # melanin, redness (orrunrender.hair)
    "black": (0.93, 0.2), "dark brown": (0.82, 0.25), "brown": (0.68, 0.32), "light brown": (0.5, 0.35),
    "red": (0.48, 0.9), "blonde": (0.24, 0.3), "grey": (0.12, 0.05)}  # fmt: skip
COUNT = 60_000
COUNT_RANGE = (2_000, 200_000)
WIDTH = 7.5e-5  # diameter, metres
GUIDES = 420
N = 18  # points on a guide and on a film hair
BEARD_VIEW = 4_000
VIEW = 5_000  # hairs the viewport draws
OFF_BODY = 6e-3  # metres from the shoulders' skin or cloth to the guides on them
DEEP, CLEAR = 0.045, 0.001  # [m] how deep in the neck a guide is still found, how far off the skin it is put
RIM = 0.02  # [m] the same at the edge of the patch, which only covers the back: beside it lies hair in front of the neck
CARRIERS = 10  # skin points that carry a brow hair or a lash
LASH = 0.6  # melanin a lash has at least
GREY_AGE = 68  # brows nobody chose a colour for
SETTLE = 24  # frames the hair falls into place before the first one


def settings_of(raw: dict, age: float = 0.0) -> dict:
    """``raw`` checked and filled in (``Character.hairstyle``); {} for plain brows and nothing else. "style" is only there
    with hair on the head, "beard" with a beard, "brows" when they aren't the natural ones. Hair nobody picked a colour for is brown, and grey at an elder's ``age``."""
    if not raw:
        return {}
    d = dict(raw)
    face = {}
    for k, of, plain in (("beard", BEARDS, "none"), ("brows", BROWS, "natural")):
        v = d.pop(k, plain)
        if v not in of:
            raise ValueError(f"{k} must be one of {', '.join(of)}, not {v!r}")
        if v != plain:
            face[k] = v
    style = d.pop("style", None)
    if style is None and (face or raw.keys() <= {"beard", "brows", "melanin", "redness"}):
        if "beard" in face and "beard_length" in d:
            face["beard_length"] = d.pop("beard_length")
        bad = sorted(set(d) - {"melanin", "redness"})
        if bad:
            raise ValueError(f"without a hair style there is no setting {bad}")
        for k, v in d.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
                raise ValueError(f"hair {k} must be 0 to 1, not {v!r}")
        return _beard_long({**face, **d})
    if style not in STYLES:
        raise ValueError(f"hair style must be one of {', '.join(STYLES)}, not {style!r}")
    if "beard" in face and "beard_length" in d:
        face["beard_length"] = d.pop("beard_length")
    _beard_long(face)
    plain = "grey" if age >= GREY_AGE else "brown"
    out = {"style": style, **STYLES[style], "melanin": COLOURS[plain][0], "redness": COLOURS[plain][1],
           "count": COUNT, "seed": 0}  # fmt: skip
    bad = sorted(set(d) - set(out))
    if bad:
        raise ValueError(f"hair has no setting {bad}; there is {', '.join(out)}")
    out |= d
    for k, (lo, hi) in {"length": LENGTHS.get(style, (0.2, 1.3) if style in CUT else (0.4, 4.0)), "curl": (0, 1), "fringe": (0, 1), "part": (-1, 1), "wave": (0, 1),
                        "volume": (0.2, 3), "melanin": (0, 1), "redness": (0, 1), "count": COUNT_RANGE,
                        "seed": (0, 2**31)}.items():  # fmt: skip
        v = out[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"hair {k} must be {lo:g} to {hi:g}, not {v!r}")
    out["count"], out["seed"] = int(out["count"]), int(out["seed"])
    return {**out, **face}


def _beard_long(face: dict) -> dict:
    v = face.get("beard_length", 1.0)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.3 <= v <= 2.0:
        raise ValueError(f"beard_length must be 0.3 to 2 times the usual, not {v!r}")
    return face


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _step(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


@dataclass
class Marks:
    """Where things are on this head (metres, rest pose)."""

    eye: np.ndarray  # between the eyes
    half: float  # half the distance between them
    tall: float  # from the eyes to the crown
    ear: np.ndarray  # middle of the ears, on the midline
    brow: float  # height of the brows


def marks_of(coarse: np.ndarray) -> Marks:
    from . import person as P

    d = P.data()
    e = coarse[P.part_points("eye")]
    eye = e.mean(0)
    ears = coarse[d["mask"]["ears"] > 0.5]
    b = coarse[d["face_ids"]]
    w = np.linalg.norm(d["face"][list(d["face_names"]).index("browDownLeft")], axis=1) ** 2
    return Marks(eye, float(np.abs(e[:, 0]).mean()), float(coarse[P.part_points("body"), 2].max() - eye[2]),
                 np.array([0.0, ears[:, 1].mean(), ears[:, 2].mean()]), float((w * b[:, 2]).sum() / w.sum()))  # fmt: skip


def on_scalp(p: np.ndarray, m: Marks) -> np.ndarray:
    """0..1 how much hair grows at points of the head: inside the hairline, which runs over the forehead, back at the
    temples, down before the ears and round them to the nape."""
    centre_y = m.ear[1] - 0.05 * m.tall
    az = np.degrees(np.arctan2(np.abs(p[:, 0]), centre_y - p[:, 1]))
    line = np.interp(az, [0, 22, 42, 56, 70, 80, 98, 120, 150, 180],
                     [0.60, 0.58, 0.50, 0.30, -0.02, -0.12, 0.0, -0.38, -0.52, -0.50])
    return _step((p[:, 2] - m.eye[2]) / m.tall - line, -0.015, 0.05)


@dataclass
class Hairdo:
    settings: dict
    guides: np.ndarray  # (G, N, 3) at rest
    roots: np.ndarray  # (H, 3) film hairs' roots
    near: np.ndarray  # (H, K) the guides each blends
    weight: np.ndarray  # (H, K)
    detail: np.ndarray  # (H, N, 3) what a hair adds to that blend
    lock: np.ndarray  # (H,) pigment steps between locks, about 0
    face: np.ndarray  # (F, M, 3) brow hairs and lashes at rest
    face_width: np.ndarray  # (F,)
    carriers: np.ndarray  # (F, K) skin points under each
    share: np.ndarray  # (F, K)
    pigment: tuple  # (melanin, redness) of the brows and lashes
    surface: tuple  # (points, triangles) of the head and neck, for the solver
    neck: tuple  # (skin point ids, triangles into them) of the head and neck
    lash_from: int = 0  # the face hairs from here on are the lashes
    beard_from: int = 0  # and from here on the beard
    lash: float = LASH  # the least melanin of the lashes

    @property
    def darker(self) -> np.ndarray:
        """(F,) more melanin than the brows': grey or fair people's lashes stay darker."""
        out = np.zeros(len(self.face))
        out[self.lash_from : self.beard_from] = max(0.0, self.lash - self.pigment[0])
        return out

    @property
    def has_hair(self) -> bool:
        return len(self.roots) > 0

    @property
    def reaches_shoulders(self) -> bool:
        s = self.settings
        return s.get("style") in TIED and s["style"] != "bun" or "style" in s and s["style"] not in CUT and s["length"] > LONG


def _trace(roots, m: Marks, surface, s: dict, rng) -> np.ndarray:
    """The guides: hair by hair along the comb, over the head and down."""
    G = len(roots)
    T = m.tall
    if s["style"] in TIED:
        return _tie(roots, m, surface, s, rng)
    short = s["style"] in CUT
    if s["style"] == "afro":
        _, n, _ = surface.query(roots)
        way = _unit(0.55 * n + _unit(roots - [0.0, m.ear[1], m.eye[2] + 0.25 * T]) + 0.08 * rng.standard_normal((G, 3)))
        long = s["length"] * s["volume"] * T * (0.55 + 0.45 * _step((roots[:, 2] - m.eye[2]) / T, -0.5, 0.5)) * rng.uniform(0.94, 1.04, G)
        return roots[:, None] + np.linspace(0.0, 1.0, N)[None, :, None] * (long[:, None] * way)[:, None]
    part_x = s["part"] * m.half
    crown = np.array([0.3 * part_x, m.ear[1] + 0.35 * T, m.eye[2] + 0.92 * T])
    side = np.tanh((roots[:, 0] - part_x) / (0.12 * m.half))
    back = _step(roots[:, 1], m.ear[1] - 0.25 * T, m.ear[1] + 0.35 * T)
    lateral = np.stack([side, 0.35 + 0.55 * _step(-roots[:, 1], -m.ear[1], -m.eye[1]), np.full(G, -0.2)], 1)
    radial = _unit((roots - crown) * [1, 1, 0.6]) + [0, 0, -0.2]
    comb = (1 - back)[:, None] * _unit(lateral) + back[:, None] * _unit(radial)
    if short:  # brushed forward and to the side over the forehead
        comb = _unit(radial) + (1 - back)[:, None] * np.array([0.45 * np.sign(s["part"] or 1), -0.5, -0.1])
    if s["style"] == "slicked back":
        comb = np.stack([0.15 * roots[:, 0] / m.half, np.ones(G), np.full(G, 0.05)], 1)
    if s["style"] == "side part":  # over from the parting, back at the sides
        comb = np.stack([side, 0.25 + 0.5 * back, np.full(G, -0.1)], 1)
    az = np.degrees(np.arctan2(np.abs(roots[:, 0]), m.ear[1] - roots[:, 1]))
    height = (roots[:, 2] - m.eye[2]) / T
    fringe = np.zeros(G, bool)
    if s["fringe"] > 0:
        deep = 0.55 + 0.40 * s["fringe"]
        fringe = (az < 38) & (height < deep + 0.12) & (roots[:, 1] < m.ear[1] - 0.25 * T)
        comb[fringe] = np.stack([0.25 * roots[:, 0] / m.half, np.full(G, -1.0), np.full(G, -0.35)], 1)[fringe]
    comb = _unit(comb)
    up = _step(height, -0.4, 1.0)
    lift = s["volume"] * T * (0.03 + 0.085 * up) * (0.45 if short else 1.0)
    end = np.full(G, m.eye[2] - s["length"] * T) if not short else np.full(G, -1e9)
    end = end + 0.012 * T * rng.standard_normal(G)
    end[fringe] = m.brow + 0.05 * T + 0.01 * T * rng.standard_normal(int(fringe.sum()))
    longest = np.full(G, 4.0 * T) if not short else s["length"] * T * (0.45 + 0.55 * up) * rng.uniform(0.9, 1.05, G)
    ds = 0.03 * T
    steps = int(np.ceil(longest.max() / ds))
    p = roots.copy()
    _, n, _ = surface.query(p)
    way = _unit(0.8 * n + 0.6 * comb)
    away = np.where(np.abs(roots[:, 0]) > 0.9 * m.half, np.sign(roots[:, 0]), np.sign(side))
    path = [p.copy()]
    for k in range(steps):
        run = (k + 1) * ds
        pull = 0.9 * np.exp(-run / ((0.8 if short else 0.5) * T))
        # hair that isn't a fringe parts before the face
        rel = (p - m.eye) / [m.half, T, T]
        before = _step(-rel[:, 1], -0.55, -0.1) * _step(2.3 - np.abs(rel[:, 0]), 0.0, 0.7) * _step(0.70 - rel[:, 2], 0.0, 0.3)
        aside = np.where(fringe, 0.0, 3.0 * before)[:, None] * np.stack([away, np.full(G, 0.5), np.zeros(G)], 1)
        way = _unit(1.6 * way + pull * comb + aside + [0.0, 0.0, -0.45 if short else -0.8])
        p = p + ds * way
        d, n, _ = surface.query(p)
        want = lift * _step(run, 0, 0.45 * T) + 0.008 * T
        under = np.maximum(want - d, 0.0)
        p = p + under[:, None] * n
        if short:  # a short cut lies on the head, it doesn't leave it at the nape
            p = p - (0.6 * np.maximum(d - 1.15 * want, 0.0))[:, None] * n
        inward = np.minimum((way * n).sum(1), 0.0) * (d < want * 1.5)
        way = _unit(way - inward[:, None] * n)
        path.append(p.copy())
    path = np.stack(path, 1)  # (G, steps + 1, 3)
    out = np.empty((G, N, 3))
    for g in range(G):  # cut, then even points along it
        q = path[g]
        s_at = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        long = min(longest[g], s_at[-1])
        low = np.flatnonzero(q[:, 2] < end[g])
        if len(low):
            long = min(long, s_at[low[0]])
        long = max(long, min(0.14, 0.9 * s["length"]) * T)
        at = np.linspace(0.0, long, N)
        out[g] = np.stack([np.interp(at, s_at, q[:, c]) for c in range(3)], 1)
    return out


def _tie(roots, m: Marks, surface, s: dict, rng) -> np.ndarray:
    """Guides drawn over the head to where they are tied, then on as a tail, or wound into a bun."""
    G, T = len(roots), m.tall
    x, y, z = TIED[s["style"]]
    sign = np.where(roots[:, 0] >= 0, 1.0, -1.0)
    tie = np.stack([sign * x * T, np.full(G, m.ear[1] + y * T), np.full(G, m.eye[2] + z * T)], 1)
    d, n, on = surface.query(tie)
    tie = on + 0.05 * T * n  # just off the head, wherever the head is
    steps = 14
    path = [roots]
    lift = 0.03 * T * s["volume"]
    middle = np.array([0.0, m.ear[1], m.eye[2] + 0.2 * T])
    a, c = roots - middle, tie - middle
    ra, rc = np.linalg.norm(a, axis=1), np.linalg.norm(c, axis=1)
    a, c = a / ra[:, None], c / rc[:, None]
    angle = np.arccos(np.clip((a * c).sum(1), -0.98, 0.9999))[:, None]
    for k in range(1, steps + 1):  # round the head the short way, held on the surface
        t = k / steps
        way = _unit(np.sin((1 - t) * angle) * a + np.sin(t * angle) * c)
        p = middle + (1.1 * ((1 - t) * ra + t * rc))[:, None] * way
        d, nn, on = surface.query(p)
        out = on + (0.006 * T + lift * np.sin(np.pi * min(t, 1.0)) ** 0.7) * nn
        path.append(out if k < steps else tie + 0.018 * T * rng.standard_normal((G, 3)))
    over = np.stack(path, 1)
    for _ in range(3):
        over[:, 1:-1] = 0.25 * over[:, :-2] + 0.5 * over[:, 1:-1] + 0.25 * over[:, 2:]
    u = np.linspace(0.0, 1.0, 24)[1:]
    if s["style"] == "bun":
        r = 0.27 * T * (0.7 + 0.3 * s["volume"])
        a = _unit(n)
        e1 = _unit(np.cross(a, [1.0, 0.0, 0.0]))
        e2 = np.cross(a, e1)
        rel = roots - tie  # neighbours wind side by side
        start = np.arctan2((rel * e2).sum(1), (rel * e1).sum(1))
        lean = 1.8 * _step(np.linalg.norm(rel, axis=1), 0.3 * T, 1.9 * T) - 0.9
        turn = start[:, None] + 2 * np.pi * min(0.35 * s["length"], 1.1) * u[None]
        lat = lean[:, None] + 0.35 * np.sin(2.0 * np.pi * u)[None]
        ring = np.cos(lat)[..., None] * (np.cos(turn)[..., None] * e1[:, None] + np.sin(turn)[..., None] * e2[:, None]) + np.sin(lat)[..., None] * a[:, None]
        tail = (tie + 0.75 * r * a)[:, None] + (r * _step(u, 0.0, 0.12)[None, :, None]) * ring
    else:
        long = s["length"] * T * rng.uniform(0.86, 1.03, G)
        way = _unit(n * [1.0, 1.0, 0.0] + [0.0, 0.0, 0.35 if s["style"] != "low ponytail" else -0.6])
        spread = 0.10 * T * s["volume"] * rng.standard_normal((G, 3)) * [1.0, 0.8, 0.3]
        q, step = tie.copy(), long / len(u)
        tail = []
        for k in range(len(u)):
            way = _unit(way + np.array([0.0, 0.0, -0.42]))
            q = q + step[:, None] * way
            tail.append(q + np.sin(np.pi * min(0.15 + 0.6 * u[k], 1.0)) * spread)
        tail = np.stack(tail, 1)
        d, nn, _ = surface.query(tail.reshape(-1, 3))
        tail = (tail.reshape(-1, 3) + np.maximum(0.05 * T - d, 0.0)[:, None] * nn).reshape(tail.shape)
    path = np.concatenate([over, tail], 1)
    out = np.empty((G, N, 3))
    for g in range(G):
        at = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path[g], axis=0), axis=1))]
        out[g] = np.stack([np.interp(np.linspace(0, at[-1], N), at, path[g][:, c]) for c in range(3)], 1)
    return out


def _scatter(points, tris, density, count: int, rng) -> np.ndarray:
    q = points[tris]
    area = 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) * density[tris].mean(1)
    f = rng.choice(len(tris), count, p=area / area.sum())
    a, b = np.sqrt(rng.random(count)), rng.random(count)
    return (1 - a)[:, None] * q[f, 0] + (a * (1 - b))[:, None] * q[f, 1] + (a * b)[:, None] * q[f, 2]


def _tidy(guides, m: Marks, s: dict) -> np.ndarray:
    """(G,) the guides to keep of hair that hangs from a parting. A few that start on it swing over to the other side: one lock
    across the forehead, or standing up on the crown. Their hairs go the way of the guides around them instead."""
    keep = np.ones(len(guides), bool)
    if s["style"] in TIED or s["style"] in CUT:
        return keep
    x = guides[:, :, 0] - guides[:, :1, 0]
    keep &= (np.sign(x[:, -1:]) * x > -0.25 * m.half).all(1)  # sets out one way and hangs on the other
    if not s["fringe"]:
        rel = (guides[:, 3:] - m.eye) / [m.half, 1.0, m.tall]
        keep &= ~((rel[..., 1] < 0.0) & (np.abs(rel[..., 0]) < 1.4) & (rel[..., 2] < 0.60) & (rel[..., 2] > -0.3)).any(1)
    return keep if keep.mean() > 0.5 else np.ones(len(guides), bool)


def _flat_parting(guides, m: Marks, surface, s: dict) -> np.ndarray:
    """Hair lies on the head along its parting and gets its full lift 2 to 3 cm away from it; with all of it at once, locks stand up there."""
    if s["style"] in TIED or s["style"] in CUT:
        return guides
    out = guides.copy()
    q = out[:, 1:].reshape(-1, 3)
    away = np.abs(q[:, 0] - s["part"] * m.half) / m.half
    on = np.flatnonzero((away < 1.0) & (q[:, 2] > m.eye[2] + 0.55 * m.tall))
    d, n, _ = surface.query(q[on])
    most = m.tall * (0.015 + 0.10 * _step(away[on], 0.0, 1.0)) + 1.0 * _step(away[on], 0.8, 1.0)
    q[on] -= np.maximum(d - most, 0.0)[:, None] * n
    out[:, 1:] = q.reshape(out[:, 1:].shape)
    return out


def _spaced(p: np.ndarray, count: int) -> np.ndarray:
    """Indices of ``count`` points far from each other."""
    out = [0]
    d = np.linalg.norm(p - p[0], axis=1)
    for _ in range(count - 1):
        out.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(p - p[out[-1]], axis=1))
    return np.array(out)


def _brows(coarse, m: Marks, surface, age: float, rng, shape: str = "natural", growth: int = 2):
    """(hairs (F, M, 3), widths): two brows along the ridge the brow shapes move."""
    arched, wide, many, longer = BROWS[shape]
    per = round((260 if growth < 2 else 330) * many)
    out = []
    for sx in (-1.0, 1.0):
        t = rng.beta(1.1, 1.35, per)
        x = m.half * (0.42 + 1.22 * t)
        arch = arched * 0.16 * m.half * np.sin(np.pi * np.clip(t * 0.85 + 0.05, 0, 1)) - 0.26 * m.half * _step(t, 0.62, 1.05)
        thick = wide * 0.13 * m.half * (1.0 - 0.72 * t) * _step(t, -0.12, 0.15)
        z = m.brow + 0.05 * m.half + arch + thick * rng.uniform(-1, 1, per)
        p = np.stack([sx * x, np.full(per, m.eye[1] - 1.6 * m.half), z], 1)
        for _ in range(4):  # onto the skin, straight back
            d, n, _ = surface.query(p)
            p[:, 1] += np.clip(d / np.maximum(-n[:, 1], 0.35), -0.02, 0.02)
        _, n, p = surface.query(p)
        rise = 0.95 - 1.5 * t + 0.25 * rng.standard_normal(per)
        way = np.stack([sx * np.ones(per), np.zeros(per), rise], 1)
        way = _unit(way - (way * n).sum(1, keepdims=True) * n)
        long = longer * m.half * rng.uniform(0.17, 0.30, per) * (1.0 - 0.3 * t)
        u = np.linspace(0, 1, 5)
        droop = np.array([0, 0, -1.0]) * (0.18 * long)[:, None]
        out.append(p[:, None] + (u[None, :, None] * long[:, None, None]) * way[:, None]
                   + (0.35 * np.sin(np.pi * 0.62 * u)[None, :, None] * long[:, None, None]) * n[:, None] * 0.55
                   + (u**2)[None, :, None] * droop[:, None])  # fmt: skip
    hairs = np.concatenate(out)
    return hairs, np.full(len(hairs), (5.0e-5 if age >= 14 else 4.0e-5) * (1.0 if growth < 2 else 1.15))


def _beard(coarse, m: Marks, sp, st, surface, s: dict, rng):
    """(hairs (F, 6, 3), widths) of a beard: scattered where one grows, combed down (a moustache out from the middle)."""
    from . import person as P

    kind: Any = BEARDS[s["beard"]]
    d, T = P.data(), m.tall
    b, names = coarse[d["face_ids"]], list(d["face_names"])
    w = np.linalg.norm(d["face"][names.index("mouthPucker")], axis=1) ** 4
    mouth = (w[:, None] * b).sum(0) / w.sum()
    corner = np.linalg.norm(d["face"][names.index("mouthSmileLeft")], axis=1) ** 4
    half = abs(float((corner * b[:, 0]).sum() / corner.sum()))  # from the middle to a corner of the mouth
    front = sp[(np.abs(sp[:, 0]) < 0.3 * half) & (sp[:, 1] < mouth[1] + 0.45 * (m.ear[1] - mouth[1]))]
    chin = float(front[:, 2].min())
    _, normal, _ = surface.query(sp)

    def grows(p, n):
        az = np.degrees(np.arctan2(np.abs(p[:, 0]), m.ear[1] - p[:, 1]))
        lip = _step(1.35 * half - np.abs(p[:, 0]), 0.0, 0.25 * half) * _step(p[:, 2], mouth[2] + 0.02 * T, mouth[2] + 0.06 * T)
        nose = mouth[2] + 0.155 * T - 0.05 * T * np.clip(np.abs(p[:, 0]) / half, 0, 1.4)
        tash = lip * _step(nose - p[:, 2], -0.01 * T, 0.02 * T) * _step(-p[:, 1], -mouth[1] - 0.25 * T, -mouth[1] - 0.12 * T)
        if kind["where"] == "lip":
            return tash
        top = np.interp(az, [0, 18, 30, 50, 72, 86], [mouth[2] - 0.13 * T, mouth[2] - 0.05 * T, mouth[2] + 0.05 * T, mouth[2] + 0.16 * T,
                                                      m.ear[2] - 0.12 * T, m.ear[2] + 0.12 * T])  # fmt: skip
        low = np.interp(az, [0, 50, 86], [chin - 0.10 * T, chin - 0.02 * T, m.ear[2] - 0.42 * T])
        jaw = _step(top - p[:, 2], -0.02 * T, 0.05 * T) * _step(p[:, 2] - low, -0.02 * T, 0.05 * T) * _step(88.0 - az, 0.0, 6.0)
        if kind["where"] == 0.0:
            jaw = jaw * _step(1.05 * half - np.abs(p[:, 0]), 0.0, 0.3 * half) * _step(-p[:, 1], -mouth[1] - 0.6 * T, -mouth[1] - 0.45 * T)
            side = _step(0.22 * half - np.abs(np.abs(p[:, 0]) - 1.2 * half), 0.0, 0.1 * half)  # joins the lip to the chin
            jaw = np.maximum(jaw, side * _step(mouth[2] + 0.03 * T - p[:, 2], 0.0, 0.02 * T) * _step(p[:, 2] - chin, 0.0, 0.05 * T)
                             * _step(-p[:, 1], -mouth[1] - 0.4 * T, -mouth[1] - 0.3 * T))  # fmt: skip
        return np.maximum(jaw, tash)

    density = grows(sp, normal)
    if density.max() <= 0:
        return np.zeros((0, 6, 3)), np.zeros(0)
    count = kind["count"]
    p = _scatter(sp, st, np.maximum(density, 1e-9), 3 * count, rng)
    _, n, p = surface.query(p)
    p, n = (x[np.argsort(grows(p, n) < rng.uniform(0.02, 1.0, len(p)), kind="stable")[:count]] for x in (p, n))
    lip = (p[:, 2] > mouth[2] + 0.02 * T) & (np.abs(p[:, 0]) < 1.4 * half) & (p[:, 1] < mouth[1] + 0.25 * T)
    H = len(p)
    long = kind["length"] * s.get("beard_length", 1.0) * T * rng.uniform(0.7, 1.1, H)
    middle = np.exp(-((p[:, 0] / (1.3 * half)) ** 2)) * _step(mouth[2] - p[:, 2], 0.0, 0.2 * T)
    if kind["length"] > 0.1:
        long *= np.where(lip, min(1.0, 0.10 / kind["length"]), 0.35 + 0.65 * middle)
    down = np.stack([-0.25 * p[:, 0] / half * (kind["length"] > 0.1), np.full(H, -0.12), np.full(H, -1.0)], 1)
    down[lip] = np.stack([0.95 * np.tanh(3 * p[lip, 0] / half), np.full(int(lip.sum()), -0.1), np.full(int(lip.sum()), -0.75)], 1)
    down = _unit(down + 0.16 * rng.standard_normal((H, 3)))
    flat = down - np.minimum((down * n).sum(1), 0.0)[:, None] * n  # along the skin, never into it
    u = np.linspace(0.0, 1.0, 6)[None, :, None]
    first = _unit(_unit(flat) + (0.55 if kind["length"] > 0.02 else 0.8) * n)
    wave = 0.05 * kind["length"] * T * rng.standard_normal((H, 1, 3)) * np.sin(4.0 * u + rng.uniform(0, 6, (H, 1, 1)))
    hairs = p[:, None] + long[:, None, None] * (u * (1 - 0.5 * u) * first[:, None] + 0.5 * u**2 * _unit(flat + 0.5 * down)[:, None]) + wave * u
    if kind["length"] > 0.1:  # out of the chin and neck it hangs before
        q = hairs[:, 1:].reshape(-1, 3)
        far, qn, _ = surface.query(q)
        hairs[:, 1:] = (q + np.maximum(0.004 * T + 0.0 * far - far, 0.0)[:, None] * qn).reshape(H, 5, 3)
    return hairs, np.full(H, 9.0e-5)


def _lashes(coarse, m: Marks, rng, growth: int = 2):
    """(hairs, widths) along the artists' lash strips: from the lid's edge out, curved up (down on the lower lid)."""
    from . import person as P

    d = P.data()
    q = d["quads"][d["part"] == list(d["part_names"]).index("lashes")]
    ids = np.unique(q)
    x = coarse[ids]
    eyes = coarse[P.part_points("eye")]
    out = []
    for sx in (-1.0, 1.0):
        mine = np.sign(x[:, 0]) == sx
        c = eyes[np.sign(eyes[:, 0]) == sx]
        centre, radius = c.mean(0), 0.5 * np.ptp(c[:, 2])
        rel = x[mine] - centre
        out_by = np.linalg.norm(rel, axis=1) / radius
        root = rel[out_by < np.quantile(out_by, 0.4)]
        for upper, count in ((True, 95), (False, 55)) if growth < 2 else ((True, 160), (False, 55)):
            r = root[(root[:, 2] > np.median(root[:, 2])) == upper]
            r = r[np.argsort(r[:, 0])]
            lo, hi = r[0, 0], r[-1, 0]
            fit = [np.polyfit(r[:, 0], r[:, k], 4 if len(r) > 8 else 2) for k in (1, 2)]
            at = lo + (hi - lo) * np.clip(np.linspace(0.04, 0.97, count) + rng.normal(0, 0.004, count), 0.02, 0.98)
            p = np.stack([at, np.polyval(fit[0], at), np.polyval(fit[1], at)], 1)
            along = np.linspace(-1, 1, count)
            forward = _unit(np.stack([0.55 * along + 0.1 * rng.standard_normal(count), np.full(count, -1.0),
                                      np.full(count, 0.05 if upper else -0.45)], 1))  # fmt: skip
            mid = 1.0 - 0.45 * np.abs(along) ** 2
            long = m.half * (0.27 if upper else 0.15) * mid * rng.uniform(0.8, 1.1, count)
            curl = np.array([0, 0, 0.62 if upper else -0.12])
            u = np.linspace(0, 1, 6)
            out.append(centre + p[:, None] + long[:, None, None] * (u[None, :, None] * forward[:, None] + (u**2)[None, :, None] * curl))
    hairs = np.concatenate(out)
    if growth < 2:
        return hairs, np.full(len(hairs), 7.0e-5)
    return hairs, np.tile(np.repeat([1.05e-4, 6.5e-5], [160, 55]), 2)  # the lower ones are finer


def _resample(h: np.ndarray, n: int) -> np.ndarray:
    u, v = np.linspace(0, 1, h.shape[1]), np.linspace(0, 1, n)
    i = np.minimum((v * (len(u) - 1)).astype(int), len(u) - 2)
    f = v * (len(u) - 1) - i
    return h[:, i] * (1 - f)[None, :, None] + h[:, i + 1] * f[None, :, None]


def grow(package: str, settings: dict) -> Hairdo | None:
    """The hair of a person's package at rest, or None for a character that isn't one of these people."""
    f = Path(package).parent / "person.json"
    from . import person as P

    spec = P.spec_of(package)
    if spec is None:
        return None
    return _grow(str(package), f.stat().st_mtime_ns, json.dumps(settings_of(settings, spec.age), sort_keys=True))


@lru_cache(maxsize=6)
def _grow(package: str, _stamp: int, settings: str) -> Hairdo:
    from scipy.spatial import KDTree
    from splatchar.package import read_character

    from ..hair.field import MeshSurface
    from . import person as P

    s = json.loads(settings)
    spec = P.spec_of(package)
    if spec is None:
        raise ValueError(f"{package}: it isn't known who this is")
    coarse = P.shape(spec)
    m = marks_of(coarse)
    d = P.data()
    rng = np.random.Generator(np.random.PCG64([11, s.get("seed", 0)]))
    ch = read_character(package)
    skin = np.asarray(ch.body.points, float)
    quads = d["quads"][d["part"] == list(d["part_names"]).index("body")]
    tris = P.triangles(quads)
    head = tris[(coarse[tris][:, :, 2] > m.eye[2] - 1.6 * m.tall).all(1) & (np.abs(coarse[tris][:, :, 0]) < 1.1 * m.tall).all(1)]
    ids, small = np.unique(head, return_inverse=True)
    sp, st = coarse[ids], small.reshape(-1, 3)
    surface = MeshSurface(sp, st)

    brows, bw = _brows(coarse, m, surface, spec.age, rng, s.get("brows", "natural"), spec.growth)
    lashes, lw = _lashes(coarse, m, rng, spec.growth)
    face = np.concatenate([_resample(brows, 6), lashes])
    beard, dw = np.zeros((0, 6, 3)), np.zeros(0)
    if "beard" in s and spec.age >= BEARD_AGE:
        beard, dw = _beard(coarse, m, sp, st, surface, s, np.random.Generator(np.random.PCG64([23, s.get("seed", 0)])))
    face = np.concatenate([face, beard])
    reach = 1.6 * m.tall
    near_face = np.flatnonzero((np.abs(skin[:, 0]) < (reach if len(beard) else 2.2 * m.half)) & (skin[:, 1] < m.ear[1] + 0.1 * m.tall * (len(beard) > 0))
                               & (np.abs(skin[:, 2] - m.eye[2]) < (reach if len(beard) else 1.2 * m.tall)))  # fmt: skip
    far, at = KDTree(skin[near_face]).query(face[:, 0], k=CARRIERS)
    share = np.exp(-0.5 * (far / np.maximum(far.mean(1, keepdims=True), 1e-6)) ** 2)
    share /= share.sum(1, keepdims=True)

    none = np.zeros((0, 3))
    guides, roots, near, weight = np.zeros((0, N, 3)), none, np.zeros((0, 1), int), np.zeros((0, 1))
    detail, lock = np.zeros((0, N, 3)), np.zeros(0)
    if "style" in s:
        density = on_scalp(sp, m) * (1.0 - _step(d["mask"]["ears"][ids], 0.02, 0.2))

        def rooted(count):  # (the corners say which triangles, the place itself which hairs)
            p = _scatter(sp, st, density, 2 * count, rng)
            return p[np.argsort(on_scalp(p, m) < rng.uniform(0.02, 1.0, len(p)), kind="stable")[:count]]

        pool = rooted(12 * GUIDES)
        g_root = pool[_spaced(pool, GUIDES)]
        whole = surface
        if s["style"] in TIED or s["style"] not in CUT and s["length"] > LONG:  # it falls on the shoulders and the back
            q = coarse[tris]
            low = tris[(q[:, :, 2] > m.eye[2] - 5.0 * m.tall).all(1) & (np.abs(q[:, :, 0]) < 2.4 * m.tall).all(1)]
            i, j = np.unique(low, return_inverse=True)
            whole = MeshSurface(coarse[i], j.reshape(-1, 3))
        guides = _trace(g_root, m, whole, s, rng)
        for on in (whole, surface):  # evening the points out along a guide cut corners through the head
            q = guides[:, 1:].reshape(-1, 3)
            deep, out, _ = on.query(q)
            guides[:, 1:] = (q + (np.maximum(0.004 * m.tall - deep, 0.0) * (deep > -0.25 * m.tall))[:, None] * out).reshape(GUIDES, N - 1, 3)
        roots = rooted(s["count"])
        if spec.growth > 1:
            tidy = _tidy(guides, m, s)
            g_root, guides = g_root[tidy], _flat_parting(guides[tidy], m, surface, s)
        # the guides near a hair's root that go its way, so none is torn over the parting
        dist, near = KDTree(g_root).query(roots, k=6)
        goes = _unit(guides[:, N // 2] - guides[:, 0])
        same = np.einsum("hkc,hc->hk", goes[near], goes[near[:, 0]])
        weight = np.exp(-0.5 * (dist / (0.6 * dist[:, 2:3])) ** 2) * _step(same, 0.5, 0.9)
        weight /= weight.sum(1, keepdims=True)
        detail, lock = _detail(roots, guides, near, weight, m, s, rng)
    if "melanin" in s:
        colour = (min(1.0, s["melanin"] + 0.12), s["redness"])
    else:
        colour = COLOURS["grey" if spec.age >= GREY_AGE else "dark brown"]
    return Hairdo(s, guides, roots, near, weight, detail, lock, face, np.concatenate([bw, lw, dw]), near_face[at], share,
                  colour, (sp, st), _neck(ch.body, m), len(brows), len(face) - len(beard), LASH if spec.growth < 2 else 0.93)  # fmt: skip


def _neck(body, m: Marks) -> tuple[np.ndarray, np.ndarray]:
    p, t = np.asarray(body.points, float), np.asarray(body.face_indices).reshape(-1, 3)
    near = (np.abs(p[:, 0]) < 1.1 * m.tall) & (np.abs(p[:, 2] - m.eye[2] + 0.8 * m.tall) < 0.9 * m.tall) & (p[:, 1] > m.ear[1])
    ids, small = np.unique(t[near[t].all(1)], return_inverse=True)
    return ids, small.reshape(-1, 3)


def _detail(roots, guides, near, weight, m: Marks, s: dict, rng):
    """What sets a hair apart from the blend of its guides: its lock, its wave, a little frizz, a few strays."""
    from scipy.spatial import KDTree

    H = len(roots)
    u = np.linspace(0, 1, N)
    locks = roots[_spaced(roots[rng.choice(H, min(H, 12_000), replace=False)], min(1100, H // 8))] if H > 80 else roots[:1]
    _, mine = KDTree(locks).query(roots)
    to_lock = locks[mine] - roots
    out = (0.62 * _step(u, 0.05, 0.9))[None, :, None] * to_lock[:, None]
    T = m.tall
    L = len(locks)
    long = np.linalg.norm(np.diff(guides, axis=1), axis=2).sum(1)
    size = (long[near] * weight).sum(1) / T
    turn = rng.uniform(0, 2 * np.pi, (L, 3))[mine]
    swing = rng.uniform(1.3, 2.1, (L, 1))[mine]
    wave = 0.05 * s["wave"] * T * np.sin(2 * np.pi * swing[:, None] * (u[None, :, None] * size[:, None, None]) + turn[:, None])
    out += wave * _step(u, 0.0, 0.5)[None, :, None]
    if s["curl"] > 0:  # coils: each lock winds round its own line
        along = _unit((guides[:, -1] - guides[:, 0])[near[:, 0]])
        e1 = _unit(np.cross(along, np.where(np.abs(along[:, 2:]) > 0.8, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]])))
        e2 = np.cross(along, e1)
        turns = np.clip(size * 2.2, 1.2, 3.0) * rng.uniform(0.85, 1.15, L)[mine]
        a = 2 * np.pi * turns[:, None] * u[None] + turn[:, :1]
        r = s["curl"] * T * 0.075 * _step(u, 0.0, 0.3)
        out += r[None, :, None] * (np.cos(a)[..., None] * e1[:, None] + np.sin(a)[..., None] * e2[:, None])
    out += (0.022 * T * rng.standard_normal((L, 1, 3))[mine] + 0.010 * T * rng.standard_normal((H, 1, 3))) * (u**1.3)[None, :, None]
    stray = rng.random(H) < 0.03
    out[stray] += 0.05 * T * rng.standard_normal((int(stray.sum()), 1, 3)) * (u**1.5)[None, :, None]
    shift = rng.uniform(-0.05, 0.03, H)  # ends don't all stop on one line
    tip = np.einsum("hk,hkc->hc", weight, (guides[:, -1] - guides[:, -3])[near]) * (N - 1) / 2
    out += (u**2)[None, :, None] * (shift[:, None] * tip)[:, None]
    if s["style"] in TIED:  # what is tied lies closer
        out *= 0.3 if s["style"] == "bun" else 0.75
    out *= np.minimum(size / 0.4, 1.0)[:, None, None]  # a hair a few millimetres long strays less
    return out.astype(np.float32), (rng.standard_normal(L)[mine] * 0.045 + rng.standard_normal(H) * 0.03)


# -- in motion ------------------------------------------------------------------------------------------------------
class Mover:
    """The guides of one character through time: one call a frame."""

    def __init__(self, hairdo: Hairdo, bind: np.ndarray, fps: float = 24.0, gravity=(0.0, 0.0, -9.81), device: str = "cpu", still: bool = False):
        self.hairdo, self.fps = hairdo, float(fps)
        self.unbind = np.linalg.inv(bind)
        self.solver = None
        # (still: it rides the head and nothing more, as a bun and a buzz cut always do)
        if hairdo.has_hair and not still and hairdo.settings["style"] not in PINNED:
            self._solver(gravity, device)

    def _solver(self, gravity, device) -> None:
        from ..hair.field import MeshSurface
        from ..hair.solver import FibreParams, FibreSolver, SdfGrid
        from ..hair.strands import Strands

        h = self.hairdo
        G = len(h.guides)
        p = h.guides.reshape(-1, 3).astype(np.float32)
        out = np.tile([0.0, 0.0, 1.0], (len(p), 1)).astype(np.float32)
        s = Strands(p, np.full(G, N, np.int32), np.full(len(p), 0.5 * WIDTH, np.float32), out,
                    np.array(["hair"] * G, object), np.full((G, 3), -1, np.int64), np.zeros((G, 3), np.float32),
                    np.arange(G, dtype=np.int64))  # fmt: skip
        sp, st = h.surface
        body = SdfGrid.from_surface(MeshSurface(sp, st), sp.min(0) - 0.02, sp.max(0) + 0.02, 0.004)
        self.solver = FibreSolver(s, FibreParams(gravity=tuple(gravity), air=1.0, drag=0.0, damping=4.0, hold=1.0, hold_hz=9.0,
                                                 substeps=6), body=body, device=device)  # fmt: skip

    def _place(self, head: np.ndarray):
        from scipy.spatial.transform import Rotation

        a = head @ self.unbind
        return a[:3, 3], Rotation.from_matrix(a[:3, :3]).as_quat()

    def start(self, head: np.ndarray) -> None:
        if self.solver is not None:
            self.solver.move_rigidly(*self._place(head))
            pos, rot = self._place(head)
            from scipy.spatial.transform import Rotation

            x = Rotation.from_quat(rot).apply(self.hairdo.guides.reshape(-1, 3)) + pos
            self.solver.x.assign(x.astype(np.float32))
            self.solver.v.zero_()
            self.solver.asleep.zero_()
            for _ in range(SETTLE):
                self.solver.step(1.0 / self.fps)

    def step(self, head: np.ndarray) -> None:
        if self.solver is not None:
            self.solver.move_rigidly(*self._place(head))
            self.solver.step(1.0 / self.fps)

    def _on_shoulders(self, x: np.ndarray, over: list) -> np.ndarray:
        """Guides (G, N, 3) laid on the body and clothes (``over``: (points, normals)) they would hang into, each as long as
        it was. The solver knows the head and neck only, which go with the head; the shoulders don't."""
        from scipy.spatial import KDTree

        lo, hi = x.min((0, 1)) - 0.03, x.max((0, 1)) + 0.03
        trees = []
        for p, n in over:
            on = ((p > lo) & (p < hi)).all(1)
            if on.sum() > 8:
                trees.append((KDTree(p[on]), p[on], n[on]))
        long = np.linalg.norm(np.diff(x, axis=1), axis=2)
        x = np.array(x, float)
        for turn in range(4):
            q = x[:, 3:].reshape(-1, 3)
            for tree, p, n in trees:
                far, i = tree.query(q, distance_upper_bound=0.05)
                hit = np.flatnonzero(np.isfinite(far))
                up = np.einsum("ij,ij->i", q[hit] - p[i[hit]], n[i[hit]])
                q[hit] += np.maximum(OFF_BODY - up, 0.0)[:, None] * n[i[hit]]
            x[:, 3:] = q.reshape(x[:, 3:].shape)
            if turn == 3:
                break
            for k in range(1, x.shape[1]):
                x[:, k] = x[:, k - 1] + long[:, k - 1, None] * _unit(x[:, k] - x[:, k - 1])
        return x

    def pose(self, head: np.ndarray, skin: np.ndarray, rest: np.ndarray, offset, over: list | None = None) -> HairPose:
        """The hair now. ``skin``: the posed skin, ``rest``: the same points at rest; ``over``: (points, normals) long hair
        lies on."""
        a = head @ self.unbind
        guides = None
        if self.solver is not None:  # what the hair does beyond riding the head, in the head's own axes
            x = _off_the_neck(self.solver.points(), np.asarray(skin, float)[self.hairdo.neck[0]], self.hairdo.neck[1])
            x = x.reshape(self.hairdo.guides.shape)
            if over and self.hairdo.reaches_shoulders:
                x = self._on_shoulders(x, over)
            guides = (x - a[:3, 3]) @ a[:3, :3] - self.hairdo.guides
        h = self.hairdo
        r, q = rest[h.carriers], np.asarray(skin, float)[h.carriers]
        cr, cq = (h.share[..., None] * r).sum(1), (h.share[..., None] * q).sum(1)
        dr, dq = r - cr[:, None], q - cq[:, None]
        cov = np.einsum("fk,fki,fkj->fij", h.share, dq, dr)
        w, _, vt = np.linalg.svd(cov)  # the turn of the skin under each hair
        flip = np.linalg.det(w @ vt)
        w[:, :, 2] *= flip[:, None]
        face = np.einsum("fij,fmj->fmi", w @ vt, h.face - cr[:, None]) + cq[:, None]
        return HairPose(h, a, None if guides is None else guides.astype(np.float32), face, np.asarray(offset, float))


def _off_the_neck(x: np.ndarray, skin: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The guides ``x`` (G, N, 3) moved out of the posed neck. The solver's body is the head and neck at rest, which a bent neck leaves."""
    from scipy.spatial import KDTree

    f = np.cross(skin[tris[:, 1]] - skin[tris[:, 0]], skin[tris[:, 2]] - skin[tris[:, 0]])
    n = np.stack([np.bincount(tris.ravel(), f[:, k].repeat(3), len(skin)) for k in range(3)], 1)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    p = x[:, 2:].reshape(-1, 3)  # (the roots stay where they grow)
    far, i = KDTree(skin).query(p, distance_upper_bound=DEEP)
    on = np.isfinite(far)
    edges, times = np.unique(np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0, return_counts=True)
    rim = np.zeros(len(skin) + 1, bool)  # (one more: the tree's answer for "nothing near")
    rim[edges[times == 1].ravel()] = True
    on &= ~rim[i] | (far < RIM)
    up = np.einsum("ij,ij->i", p[on] - skin[i[on]], n[i[on]])
    out = p.copy()
    out[on] += np.maximum(CLEAR - up, 0.0)[:, None] * n[i[on]]
    return np.concatenate([x[:, :2], out.reshape(len(x), -1, 3)], 1)


@dataclass
class HairPose:
    """A character's hair at one frame."""

    hairdo: Hairdo
    head: np.ndarray  # (4, 4) rest to posed
    guides: np.ndarray | None  # (G, N, 3) moves of the guides in the head's axes
    face: np.ndarray  # (F, M, 3) brows and lashes, world
    offset: np.ndarray

    def hairs(self, pick=slice(None)) -> np.ndarray:
        """(H, N, 3) the film hairs, world metres."""
        h = self.hairdo
        shape = h.guides - h.guides[:, :1]
        if self.guides is not None:
            shape = shape + self.guides
        k, w = h.near[pick], h.weight[pick]
        p = h.roots[pick][:, None] + h.detail[pick]
        for j in range(k.shape[1]):
            p = p + w[:, j, None, None] * shape[k[:, j]]
        return p @ self.head[:3, :3].T + self.head[:3, 3] + self.offset

    def segments(self, most: int = VIEW) -> tuple[np.ndarray, np.ndarray]:
        """What the viewport draws: (pairs of points, a colour each), an even pick of the hairs, thinned along them."""
        from ..hair.pigment import preview_colour

        h = self.hairdo
        a, b = h.lash_from, h.beard_from
        melanin, redness = h.pigment
        parts = [(self.face[:a], melanin, redness), (self.face[a:b], max(melanin, h.lash), redness), (self.face[b : b + BEARD_VIEW], melanin, redness)]
        if h.has_hair:
            parts.append((self.hairs(slice(None, most))[:, [0, 1, 3, 5, 7, 9, 11, 13, 15, 17]], h.settings["melanin"], h.settings["redness"]))
        seg, rgb = [], []
        for p, melanin, redness in parts:
            n = p.shape[1]
            seg.append(np.stack([p[:, :-1], p[:, 1:]], 2).reshape(-1, 3))
            c = preview_colour(melanin, redness, np.linspace(0, 1, n - 1))
            rgb.append(np.tile(c, (len(p), 1)))
        return np.concatenate(seg).astype(np.float32), np.concatenate(rgb).astype(np.float32)

    def curves(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Every hair for the renderer: points (P, 3), points per hair (H,), diameters (P,), and per hair (melanin, redness,
        roughness, radial roughness, cuticle tilt). Straight between points."""
        h = self.hairdo
        sets = [_curves(self.face, h.face_width, *h.pigment, h.darker, 0.15)]
        if h.has_hair:
            p = self.hairs()
            wide = WIDTH * np.sqrt(COUNT / len(p)) if len(p) < COUNT else WIDTH
            sets.append(_curves(p, np.full(len(p), wide), h.settings["melanin"], h.settings["redness"], h.lock, 0.55))
        points, counts, widths, hair = (np.concatenate(x) for x in zip(*sets, strict=True))
        return points, counts, widths, hair


def _halved(p: np.ndarray) -> np.ndarray:
    """Twice the pieces, on the smooth curve through the points. The renderer then takes them as straight: left to cut the
    curves itself it makes 18 of each piece, 20 million on a head."""
    q = np.concatenate([2 * p[:, :1] - p[:, 1:2], p, 2 * p[:, -1:] - p[:, -2:-1]], 1)
    mid = (9.0 * (q[:, 1:-2] + q[:, 2:-1]) - q[:, :-3] - q[:, 3:]) / 16.0
    out = np.empty((len(p), 2 * p.shape[1] - 1, 3))
    out[:, ::2], out[:, 1::2] = p, mid
    return out


def _curves(p, width, melanin, redness, vary, tip: float):
    p = _halved(p)
    H, n = p.shape[:2]
    u = np.linspace(0, 1, n)
    hair = np.empty((H, 5))
    hair[:, 0], hair[:, 1] = np.clip(melanin + vary, 0.02, 0.98), redness
    hair[:, 2:] = (0.28, 0.35, 2.5)
    return p.reshape(-1, 3), np.full(H, n), (width[:, None] * (1 - (1 - tip) * u**2)).ravel(), hair
