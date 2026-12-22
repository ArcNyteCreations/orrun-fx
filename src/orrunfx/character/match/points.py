# SPDX-License-Identifier: GPL-3.0-or-later
"""The named points a match asks for, and a match as plain data (``scene.matches``).

A match holds body ``a`` (the artist's mesh, which stays) and body ``b`` (the one a feature comes from), each a file
with its content hash and the scale to metres, and ``points``: {name: {"a": [x, y, z], "b": [x, y, z]}} in the file's
own coordinates. Left and right are the body's own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ANCHOR, CHECK = "anchor", "check"
SIDES = ("a", "b")


@dataclass(frozen=True)
class Spot:
    key: str
    label: str
    role: str
    hint: str


def _both(key: str, label: str, role: str, hint: str) -> list[Spot]:
    return [Spot(f"left_{key}", f"Left {label}", role, hint), Spot(f"right_{key}", f"Right {label}", role, hint)]


# The chest list. Checks sit where a wrong match shows: the fold's two ends move with the breast, the collarbones do
# not. No fit, region or setting may read them (tests/character/test_match.py holds that).
CHEST = [
    Spot("neck_notch", "Neck notch", ANCHOR, "The soft dip at the base of the throat, between the inner ends of the collarbones"),
    *_both("shoulder", "shoulder tip", ANCHOR, "On top of the shoulder at its outer end, just before it rounds down into the arm"),
    *_both("armpit", "armpit crease", ANCHOR, "The top end of the front crease where the arm meets the chest"),
    *_both("nipple", "nipple", ANCHOR, "The centre of the tip"),
    *_both("fold_low", "breast fold, lowest point", ANCHOR, "The lowest point of the crease where the underside of the breast meets the ribs; the Below view helps"),
    *_both("side", "breast, outer edge", ANCHOR, "Level with the nipple, on the side, where the breast ends and the ribs begin; turn the body to see it"),
    Spot("breastbone", "Bottom of the breastbone", ANCHOR, "On the centre line below the breasts, where the ribs meet in an upside-down V"),
    Spot("navel", "Navel", ANCHOR, "The centre of the belly button"),
    *_both("collarbone", "collarbone, middle", CHECK, "On top of the collarbone, halfway between the neck notch and the shoulder tip"),
    *_both("fold_inner", "breast fold, inner end", CHECK, "Follow the crease under the breast towards the centre, to where it fades out"),
    *_both("fold_outer", "breast fold, outer end", CHECK, "Follow the crease under the breast outwards, to where it fades out below the armpit"),
]  # fmt: skip
LISTS = {"chest": CHEST}
LIST_LABELS = {"chest": "Chest"}
MIN_ANCHORS = 6  # fewer cannot hold the smooth warp


def spots(kind: str) -> list[Spot]:
    if kind not in LISTS:
        raise ValueError(f"point list is one of {', '.join(LISTS)}, not {kind!r}")
    return LISTS[kind]


def placed(match: dict, role: str) -> list[str]:
    """Names of the points with this role that are placed on both bodies, in the list's order."""
    pts = match.get("points", {})
    return [s.key for s in spots(match["list"]) if s.role == role and {"a", "b"} <= set(pts.get(s.key, {}))]


def pairs(match: dict, role: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(names, a points, b points) of the finished pairs with this role, in metres."""
    names = placed(match, role)
    at = {side: np.array([match["points"][n][side] for n in names], np.float64).reshape(-1, 3) * match[side]["scale"]
          for side in ("a", "b")}
    return names, at["a"], at["b"]


def next_point(match: dict) -> tuple[str, str] | None:
    """(name, side) of the next click the list asks for: a then b for each name; None when all are placed."""
    pts = match.get("points", {})
    for s in spots(match["list"]):
        for side in ("a", "b"):
            if side not in pts.get(s.key, {}):
                return s.key, side
    return None


MIRROR_MM = 15.0  # a pair that is this far from mirroring gets a second look


def doubts(match: dict) -> list[dict]:
    """Points that look misplaced on their own body: left and right do not mirror each other, a midline point is off
    the middle, or left and right are swapped. The check points alone miss some of these (a nipple 30 mm off can
    leave all six fine), and a real body is not perfectly even, so this asks for a look and decides nothing."""
    out: list[dict] = []
    keys = [s.key for s in spots(match["list"])]
    label = {s.key: s.label for s in spots(match["list"])}
    for side in SIDES:
        at = {k: np.array(match["points"][k][side], np.float64) * match[side]["scale"] * 1e3
              for k in keys if side in match["points"].get(k, {})}
        two = [k[5:] for k in at if k.startswith("left_") and f"right_{k[5:]}" in at]
        mid = [k for k in at if not k.startswith(("left_", "right_"))]
        if len(two) < 3:
            continue
        gap = np.array([at[f"left_{k}"] - at[f"right_{k}"] for k in two])
        way = gap / np.maximum(np.linalg.norm(gap, axis=1, keepdims=True), 1e-9)
        n = way[np.argmax((way @ way.T > 0.9).sum(1))]  # the direction most pairs agree on
        n = gap[way @ n > 0.9].sum(0)  # the wide pairs count for more: a short one points anywhere
        n /= np.linalg.norm(n)
        middle = np.median([*((at[f"left_{k}"] + at[f"right_{k}"]) @ n / 2 for k in two), *(at[k] @ n for k in mid)])
        turned = False
        if {"neck_notch", "navel"} <= set(mid) and {"nipple", "armpit"} <= set(two):
            ahead = sum(at[f"{w}_nipple"] - at[f"{w}_armpit"] for w in ("left", "right"))
            turned = float(ahead @ np.cross(n, at["neck_notch"] - at["navel"])) < 0
        if turned:
            out.append({"side": side, "point": "", "off_mm": None,
                        "why": "Left and right look swapped: left is the body's own left"})
        for k, w in zip(two, way, strict=True):
            left, right = at[f"left_{k}"], at[f"right_{k}"]
            off = float(np.linalg.norm(left - 2 * (left @ n - middle) * n - right))
            if w @ n < 0:
                out.append({"side": side, "point": f"left_{k}", "off_mm": None,
                            "why": f"{label[f'left_{k}']} and its right twin look swapped"})
            elif off > MIRROR_MM:
                out.append({"side": side, "point": f"left_{k}", "off_mm": round(off, 1),
                            "why": f"{label[f'left_{k}']} and its right twin are {off:.0f} mm from mirroring"})
        for k in mid:
            off = abs(float(at[k] @ n - middle))
            if off > MIRROR_MM:
                out.append({"side": side, "point": k, "off_mm": round(off, 1),
                            "why": f"{label[k]} is {off:.0f} mm off the middle"})
    return out


MAX_MATCHES = 64


def check_matches(matches) -> None:
    """Raise ValueError when ``scene.matches`` is not what this module writes (a hand-edited file, an agent)."""
    if not isinstance(matches, list) or len(matches) > MAX_MATCHES:
        raise ValueError(f"matches is a list of at most {MAX_MATCHES} matches")
    seen = set()
    for m in matches:
        if not isinstance(m, dict) or set(m) != {"name", "list", "a", "b", "points"}:
            raise ValueError("a match holds name, list, a, b and points")
        if not isinstance(m["name"], str) or not m["name"].strip() or len(m["name"]) > 80 or m["name"] in seen:
            raise ValueError(f"match names are unique text of up to 80 letters, not {m['name']!r}")
        seen.add(m["name"])
        if not isinstance(m["list"], str):
            raise ValueError("a match's point list is named by text")
        known = {s.key for s in spots(m["list"])}
        for side in SIDES:
            b = m[side]
            if not isinstance(b, dict) or set(b) != {"path", "sha256", "scale"} or not isinstance(b["path"], str) \
                    or not isinstance(b["sha256"], str):
                raise ValueError(f"match {m['name']!r}: body {side} holds path, sha256 and scale")
            if not _number(b["scale"]) or not 1e-6 <= b["scale"] <= 1e4:
                raise ValueError(f"match {m['name']!r}: body {side}'s scale is a number from 1e-6 to 1e4")
        if not isinstance(m["points"], dict) or not set(m["points"]) <= known:
            raise ValueError(f"match {m['name']!r}: points not on the {m['list']} list")
        for key, at in m["points"].items():
            if not isinstance(at, dict) or not at or not set(at) <= set(SIDES):
                raise ValueError(f"match {m['name']!r}: point {key} has a place on body a, on b or on both")
            for p in at.values():
                if not isinstance(p, (list, tuple)) or len(p) != 3 or not all(_number(x) and abs(x) <= 1e9 for x in p):
                    raise ValueError(f"match {m['name']!r}: point {key} is three numbers")


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))
