# SPDX-License-Identifier: GPL-3.0-or-later
"""Patterns made from pictures and put right by hand (docs/PATTERNS.md): what the commands and the Import Pattern window share."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..photo import stones as Q
from . import pattern as P

ACROSS = 0.014  # m, how large a stone is taken to be until someone says
LARGEST = 2048  # px, the picture's longer side as it is read


def picture(path: str) -> tuple[np.ndarray, str, float]:
    """(uint8 RGB, a name for it that changes with the file, times its own size) of a picture file."""
    from ..photo.models import resized
    from ..photo.outline import read as opened

    p = Path(path).expanduser()
    try:
        rgb, stamp = opened(str(p)), p.stat().st_mtime_ns
    except OSError as e:
        raise ValueError(f"{p} can't be opened as a picture ({e})") from None
    h, w = rgb.shape[:2]
    k = min(LARGEST / max(h, w), 1.0)
    if k < 1:
        rgb = np.round(255 * resized(rgb, max(round(w * k), 1), max(round(h * k), 1))).astype(np.uint8)
    return rgb, f"{p.resolve()}:{stamp}", k


def area_mask(rings, shape: tuple[int, int]) -> np.ndarray:
    """Outlines [[(x, y), ...], ...] as a mask; all of the picture when there are none. One outline may come without its outer list."""
    if rings is None or not len(rings):
        return np.ones(shape, bool)
    from ..photo.outline import filled

    if np.ndim(rings[0]) == 1:
        rings = [rings]
    try:
        them = [np.asarray(r, float).reshape(-1, 2) for r in rings]
    except (TypeError, ValueError):
        raise ValueError("an area is a list of [x, y] places in the picture") from None
    out = np.zeros(shape, bool)
    for r in them:
        if len(r) < 3 or not np.isfinite(r).all():
            raise ValueError("an area needs three places or more")
        out |= filled([r], shape) > 0.5
    return out


def read(path: str, name: str, area=None, size: float = 0.0, across: float = ACROSS, progress: Q.Progress = Q._nothing) -> dict:
    """The pattern in a picture. ``area`` in the picture's own pixels, ``size``: about how many of them a stone is across (0: found)."""
    rgb, key, k = picture(path)
    rings = None if area is None or not len(area) else [np.asarray(r, float) * k for r in ([area] if np.ndim(area[0]) == 1 else area)]
    stones, _size = Q.read(rgb, key, area_mask(rings, rgb.shape[:2]), size * k, progress)
    if not stones:
        raise ValueError("no stones were found there: circle the pattern more closely, or say about how large a stone is")
    return finished(rgb, stones, name, path, across, progress)


def finished(rgb: np.ndarray, stones: list[dict], name: str, path: str, across: float, progress: Q.Progress = Q._nothing, about: str = "") -> dict:
    progress(0.97, "Measuring the stones")
    d = P.made(name, stones, Q.colours(rgb, stones), (rgb.shape[1], rgb.shape[0]), Q.gap_of(stones, rgb.shape[:2]), across, about)
    d["picture"] = str(Path(path).expanduser().resolve())
    return d


def edited(d: dict, do: str, **what: Any) -> dict:
    """The pattern with one thing about its stones changed. Places are pixels of the pattern (``size``)."""
    if not d.get("picture"):
        raise ValueError(f"{d['name']} was not read from a picture")
    rgb, key, _k = picture(d["picture"])
    shape = rgb.shape[:2]
    if [shape[1], shape[0]] != list(d["size"]):
        raise ValueError("its picture has changed since: read the pattern again")
    s = [{"at": x["at"], "r": x["r"], "by": x.get("by", "hand")} for x in d["stones"]]
    usual = 2 * float(np.sqrt(np.median(P.area_of(np.array([x["r"] for x in s], float))) / np.pi))
    pt = lambda k: tuple(float(v) for v in what[k])  # noqa: E731
    try:
        if do == "add":
            s = Q.add(rgb, key, s, *pt("at"), usual)
        elif do == "remove":
            k = Q.at(s, *pt("at"))
            if k is None:
                raise ValueError("there is no stone there")
            s.pop(k)
        elif do == "keep":  # a guess that is right
            k = Q.at(s, *pt("at"))
            if k is None:
                raise ValueError("there is no stone there")
            s[k] = {**s[k], "by": "hand"}
        elif do == "keep all":
            s = [{**x, "by": "hand"} if x["by"] == "seams" else x for x in s]
        elif do == "join":
            these = {Q.at(s, *(float(v) for v in p)) for p in what["places"]}
            s = Q.join(s, [k for k in these if k is not None], shape)
        elif do == "split":
            s = Q.split(s, pt("start"), pt("end"), shape)
        elif do == "draw":
            s = Q.draw(s, what["ring"], shape)
        else:
            raise ValueError("do is add, remove, keep, keep all, join, split or draw")
    except KeyError as e:
        raise ValueError(f"{do} needs {e.args[0]}") from None
    if not s:
        raise ValueError("that is the last stone")
    # only what is new is looked at again: each stone's colour goes by its own pixels
    new = finished(rgb, s, d["name"], d["picture"], d["across"], about=d.get("about", ""))
    new |= {k: d[k] for k in ("placed", "marks", "skin") if k in d}  # a sculpt's own
    return {**new, "gap": d["gap"], "gap_by": "hand"} if d.get("gap_by") == "hand" else new


def pins_for(package: str, places: dict[str, list[float]]) -> list[list[float]]:
    """Pins for ``Character.hide``'s copies from {"left eye": [x, y], ...}: the same places found on the body."""
    from .hide_copy import landmarks

    there = landmarks(body(package))
    if odd := set(places) - set(there):
        raise ValueError(f"no place {sorted(odd)[0]!r}; there are {', '.join(there)}")
    return [[float(p[0]), float(p[1]), *(round(float(v), 5) for v in there[n])] for n, p in places.items()]


def body(package: str):
    from .hide_make import _body

    return _body(str(package), Path(package).stat().st_mtime_ns)
