# SPDX-License-Identifier: GPL-3.0-or-later
"""A pattern of stones: what the pictures reader found (``photo.stones``) or a ready one, kept as a small file (docs/PATTERNS.md).

{"version": 1, "name", "about", "size": [w, h] of the picture, "across": metres a stone is across, "gap": of the seams, in
stones across, "stones": [{"at": [x, y], "r": [radii], "colour": [[r, g, b] x 3], "by"}]}. Lengths in pixels of the picture, colours linear.

"placed" (optional): stones of a sculpted body, each at its own place: [{"at": [x, y, z], "out", "along": directions, "r": [radii], "height",
"lean": [along, across], how much higher it is a radius that way, "crisp", "bend", "colour"}], in metres on the resting body whose
features and joints lay at "marks": {name: [x, y, z]}. On another body they move along with those. With them may come "skin":
[[x, y, z, r, g, b], ...], what that body's skin showed between the stones."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .stones import SIDES, Kinds, area_of, shape_of

VERSION = 1
MOST = 5000  # stones in one
MOST_SKIN = 200_000
ACROSS = (0.002, 0.2)  # m


def folder() -> Path:
    from ..folders import home_dir

    env = os.environ.get("ORRUNFX_PATTERNS")
    return Path(env) if env else home_dir("patterns", "orrun-fx/patterns")


def slug(name: str) -> str:
    s = re.sub(r"[^\w-]+", "_", str(name).strip(), flags=re.UNICODE).strip("_").lower()[:60]
    if not s:
        raise ValueError("give the pattern a name")
    return s


def check(d: dict) -> dict:
    """The pattern, or ValueError saying what is wrong with it."""
    if not isinstance(d, dict) or d.get("version") != VERSION:
        raise ValueError("not a pattern this version reads")
    stones = d.get("stones")
    if not isinstance(stones, list) or not 1 <= len(stones) <= MOST:
        raise ValueError(f"a pattern has 1 to {MOST:,} stones")
    try:
        at = np.array([s["at"] for s in stones], float)
        r = np.array([s["r"] for s in stones], float)
        c = np.array([s["colour"] for s in stones], float)
        w, h = (float(x) for x in d["size"])
        across, gap = float(d["across"]), float(d["gap"])
        slug(d["name"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("the pattern's stones are damaged") from None
    if at.shape != (len(stones), 2) or r.shape != (len(stones), SIDES) or c.shape != (len(stones), 3, 3):
        raise ValueError("the pattern's stones are damaged")
    if not all(np.isfinite(x).all() for x in (at, r, c, [w, h, across, gap])) or r.min() <= 0 or c.min() < 0 or c.max() > 1 or min(w, h) <= 0:
        raise ValueError("the pattern has numbers that make no stone")
    if not ACROSS[0] <= across <= ACROSS[1] or not 0 <= gap <= 1:
        raise ValueError(f"a pattern's stones are {ACROSS[0] * 1e3:g} to {ACROSS[1] * 1e3:g} mm across, its gaps up to one stone")
    if "placed" in d:
        placed(d)
        skin(d)
    return d


def placed(d: dict) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(the stones of a sculpted body, one row each; where that body's features lay)"""
    rows, marks = d.get("placed"), d.get("marks")
    if not isinstance(rows, list) or not 1 <= len(rows) <= MOST or not isinstance(marks, dict) or len(marks) < 4:
        raise ValueError(f"placed stones are 1 to {MOST:,}, with the marks of the body they lie on")
    shapes = {"at": (3,), "out": (3,), "along": (3,), "r": (SIDES,), "height": (), "lean": (2,), "crisp": (), "bend": (3,), "colour": (3, 3)}
    usual = {"lean": [0.0, 0.0], "crisp": 1.0, "bend": [0.0, 0.0, 0.0]}
    try:
        got = {k: np.array([s.get(k, usual[k]) if k in usual else s[k] for s in rows], float) for k in shapes}
        at = {str(k): np.array(v, float) for k, v in marks.items()}
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("the placed stones are damaged") from None
    if any(got[k].shape != (len(rows), *v) or not np.isfinite(got[k]).all() for k, v in shapes.items()) or any(v.shape != (3,) or not np.isfinite(v).all() for v in at.values()):
        raise ValueError("the placed stones are damaged")
    square = np.linalg.norm(np.cross(got["out"], got["along"]), axis=1)
    if min(got["r"].min(), got["height"].min(), got["crisp"].min(), square.min()) <= 0 or got["colour"].min() < 0 or got["colour"].max() > 1:
        raise ValueError("the placed stones have numbers that make no stone")
    return got, at


def skin(d: dict) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]] | None:
    """(places, their linear colours, where that body's features lay) of a sculpted body's skin; None without any."""
    if not d.get("skin"):
        return None
    try:
        a = np.array([[float(v) for v in row] for row in d["skin"]]).reshape(len(d["skin"]), 6)
    except (TypeError, ValueError):
        raise ValueError("the sculpted body's skin colours are damaged") from None
    if len(a) > MOST_SKIN or not np.isfinite(a).all() or a[:, 3:].min() < 0 or a[:, 3:].max() > 1:
        raise ValueError("the sculpted body's skin colours are damaged")
    return a[:, :3], a[:, 3:], placed(d)[1]


def made(name: str, stones: list[dict], colours: np.ndarray, size: tuple[int, int], gap_px: float, across: float, about: str = "") -> dict:
    """A pattern from what was read: ``colours`` (n, 3, 3)."""
    r = np.array([s["r"] for s in stones], float).reshape(-1, SIDES)
    if not len(r):
        raise ValueError("there are no stones yet")
    usual = 2 * np.sqrt(np.median(area_of(r)) / np.pi)
    return check({"version": VERSION, "name": str(name), "about": str(about), "size": [int(size[0]), int(size[1])], "across": float(across),
                  "gap": float(np.clip(gap_px / usual, 0, 1)),
                  "stones": [{"at": [round(float(x), 2) for x in s["at"]], "r": [round(float(x), 2) for x in s["r"]],
                              "colour": np.round(c, 4).tolist(), "by": s.get("by", "hand")} for s, c in zip(stones, colours, strict=True)]})  # fmt: skip


def save(d: dict) -> Path:
    p = folder() / f"{slug(check(d)['name'])}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    os.replace(tmp, p)
    return p


def _pebbles() -> dict:
    """A ready one, drawn from numbers: river pebbles in cream, honey and rust."""
    rng = np.random.default_rng(7)
    n = 160
    a = np.arange(SIDES) * 2 * np.pi / SIDES
    tones = np.array([[0.62, 0.50, 0.33], [0.70, 0.62, 0.50], [0.42, 0.17, 0.08], [0.55, 0.28, 0.11], [0.30, 0.10, 0.06], [0.50, 0.37, 0.22]])
    stones, cols = [], []
    for k in range(n):
        size, long, turn = 12 * np.exp(rng.normal(0, 0.17)), np.exp(abs(rng.normal(0.38, 0.16))), rng.normal(0, 0.35)
        r = size / np.sqrt(np.cos(a - turn) ** 2 / long + np.sin(a - turn) ** 2 * long)
        stones.append({"at": [30.0 * (k % 16) + 20, 30.0 * (k // 16) + 20], "r": r, "by": "ready"})
        i, j = rng.integers(0, len(tones), 2)
        cols.append([tones[i], 0.6 * tones[j], [0.80, 0.74, 0.64]])
    return made("pebbles", stones, np.clip(np.array(cols), 0, 1), (500, 320), 2.4, 0.014, "River pebbles in cream, honey and rust")


READY = {"pebbles": _pebbles}


@lru_cache(maxsize=32)
def _read(path: str, _stamp: int) -> dict:
    try:
        return check(json.loads(Path(path).read_text(encoding="utf-8")))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: damaged ({e})") from None


@lru_cache(maxsize=4)
def _ready(name: str) -> dict:
    return READY[name]()


def find(name: str) -> dict:
    """A pattern by name: one of the user's own, else a ready one."""
    p = folder() / f"{slug(name)}.json"
    if p.is_file():
        return _read(str(p), p.stat().st_mtime_ns)
    if slug(name) in READY:
        return _ready(slug(name))
    raise ValueError(f"there is no pattern named {name!r} in {folder()}")


def stamp(name: str) -> str:
    """Changes when the pattern does."""
    p = folder() / f"{slug(name)}.json"
    return f"{name}:{p.stat().st_mtime_ns}" if p.is_file() else name


def same(a: str, b: str) -> bool:
    return bool(a) and bool(b) and slug(a) == slug(b)


def names() -> dict[str, str]:
    """{name: what it is}."""
    out = {n: _ready(n)["about"] for n in READY}
    for p in sorted(folder().glob("*.json")) if folder().is_dir() else ():
        try:
            out[p.stem] = _read(str(p), p.stat().st_mtime_ns).get("about", "")
        except (OSError, ValueError):
            continue
    return out


def arrays(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(middles in stones across from the picture's middle, y up; radii with y up, metres; colours; metres a pixel)."""
    at, r = (np.array([s[k] for s in d["stones"]], float) for k in ("at", "r"))
    scale = d["across"] / (2 * np.sqrt(np.median(area_of(r)) / np.pi))
    up = r[:, -np.arange(SIDES) % SIDES]  # the picture's y runs down
    at = (at - 0.5 * np.array(d["size"], float)) * [1, -1]
    return at * scale, up * scale, np.array([s["colour"] for s in d["stones"]], float), scale


def kinds(d: dict, size: float = 1.0, mixed: float = 1.0) -> Kinds:
    """What to draw grown stones from. ``mixed``: how far their colours keep from the usual one. Which way they lie is taken against the pattern's usual way, where it has one."""
    _at, r, c, _s = arrays(d)
    aspect, turn = shape_of(r)
    w = np.log(aspect)
    mean = 0.5 * np.angle((w * np.exp(2j * turn)).sum())
    off = 0.5 * np.angle(np.exp(2j * (turn - mean)))
    agree = abs((w * np.exp(2j * turn)).sum()) / max(w.sum(), 1e-9)
    # over a face stones follow its forms and point every way: on a limb that would be disorder, so they lie half as far off
    usual = np.median(c, axis=0)
    c = np.clip(usual + mixed * (c - usual), 0, 1)
    return Kinds(area_of(r) * size**2, np.clip(aspect, 1, 4), off * (0.5 if agree < 0.5 else 1.0), c)


def measures(d: dict) -> dict:
    """What a pattern is like, in words' worth of numbers."""
    _at, r, _c, _s = arrays(d)
    a = area_of(r)
    q = np.quantile(2 * np.sqrt(a / np.pi) * 1e3, [0.1, 0.5, 0.9])
    return {"stones": len(r), "across_mm": [round(float(x), 2) for x in q], "spread": round(float(a.std() / a.mean()), 3),
            "long": round(float(np.median(shape_of(r)[0])), 3), "gap_mm": round(d["gap"] * d["across"] * 1e3, 3),
            "wants_a_look": sum(s.get("by") == "seams" for s in d["stones"])}  # fmt: skip
