# SPDX-License-Identifier: GPL-3.0-or-later
"""The named points a match asks for, and a match as plain data (``scene.matches``).

A match holds body ``a`` (the artist's mesh, which stays) and body ``b`` (the one a feature comes from), each a file
with its content hash and the scale to metres, and ``points``: {name: {"a": [x, y, z], "b": [x, y, z]}} in the file's
own coordinates. Left and right are the body's own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ANCHOR, SPARE = "anchor", "spare"
SIDES = ("a", "b")


@dataclass(frozen=True)
class Spot:
    key: str
    label: str
    role: str
    hint: str


def _both(key: str, label: str, role: str, hint: str) -> list[Spot]:
    return [Spot(f"left_{key}", f"Left {label}", role, hint), Spot(f"right_{key}", f"Right {label}", role, hint)]


# The chest list. Only the nipples need care: the fold under each breast is found from them (fold.py), which gives
# both the guides that place the shape and the spots that check it. The others steady the fit and may be 5 mm off.
# Spare points are never asked for or used; files that hold them still open.
CHEST = [
    Spot("neck_notch", "Neck notch", ANCHOR, "The soft dip at the base of the throat, between the inner ends of the collarbones"),
    *_both("shoulder", "shoulder tip", ANCHOR, "On top of the shoulder at its outer end, just before it rounds down into the arm"),
    *_both("armpit", "armpit crease", ANCHOR, "The top end of the front crease where the arm meets the chest"),
    *_both("nipple", "nipple", ANCHOR, "The centre of the tip. Place these two with care: the fold under the breast is found from them"),
    *_both("side", "breast, outer edge", ANCHOR, "Level with the nipple, on the side, where the breast ends and the ribs begin; turn the body to see it"),
    Spot("navel", "Navel", ANCHOR, "The centre of the belly button"),
    *_both("fold_low", "breast fold, lowest point", SPARE, ""),
    *_both("fold_inner", "breast fold, inner end", SPARE, ""),
    *_both("fold_outer", "breast fold, outer end", SPARE, ""),
    *_both("collarbone", "collarbone, middle", SPARE, ""),
    Spot("breastbone", "Bottom of the breastbone", SPARE, ""),
]  # fmt: skip
# The mouth list. The line between the lips is found (mouth.py) from the corners and the two lip edges.
MOUTH = [
    *_both("corner", "corner of the mouth", ANCHOR, "Where the upper and lower lip meet at the side"),
    Spot("upper_lip", "Upper lip, top edge", ANCHOR, "The middle of the upper lip's edge, in the small dip under the nose"),
    Spot("lower_lip", "Lower lip, bottom edge", ANCHOR, "The middle of the lower lip's edge, straight below"),
    Spot("under_nose", "Under the nose", ANCHOR, "Where the nose meets the upper lip's skin, in the middle"),
    Spot("nose_tip", "Tip of the nose", ANCHOR, "The point that stands out furthest"),
    Spot("chin", "Chin", ANCHOR, "The point of the chin that stands out furthest, in the middle"),
]
LISTS = {"chest": CHEST, "mouth": MOUTH}
LIST_LABELS = {"chest": "Breasts", "mouth": "Lips"}
MIN_ANCHORS = 6  # fewer cannot hold the smooth warp


def known(kind: str) -> list[Spot]:
    """Every point a file may hold for this list, spare ones too."""
    if kind not in LISTS:
        raise ValueError(f"point list is one of {', '.join(LISTS)}, not {kind!r}")
    return LISTS[kind]


def spots(kind: str) -> list[Spot]:
    """The points this list asks for, in order."""
    return [s for s in known(kind) if s.role != SPARE]


def placed(match: dict) -> list[str]:
    """Names of the asked points that are placed on both bodies, in the list's order."""
    pts = match.get("points", {})
    return [s.key for s in spots(match["list"]) if {"a", "b"} <= set(pts.get(s.key, {}))]


def pairs(match: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(names, a points, b points) of the finished pairs, in metres."""
    names = placed(match)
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
    the middle, or left and right are swapped. The fold check alone misses some of these, and a real body is not
    perfectly even, so this asks for a look and decides nothing."""
    if match["list"] == "mouth":
        return _mouth_doubts(match)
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


LIPS_OFF = 0.12  # of the mouth's width: a middle point further to the side gets a second look


def _mouth_doubts(match: dict) -> list[dict]:
    """``doubts`` for a mouth: corners the wrong way round, and points of the middle that are not in the middle."""
    out: list[dict] = []
    label = {s.key: s.label for s in spots("mouth")}
    for side in SIDES:
        at = {k: np.array(p[side], np.float64) * match[side]["scale"] for k, p in match["points"].items() if side in p}
        if not {"left_corner", "right_corner", "nose_tip", "chin"} <= set(at):
            continue
        middle, across = (at["left_corner"] + at["right_corner"]) / 2, at["left_corner"] - at["right_corner"]
        wide = max(float(np.linalg.norm(across)), 1e-9)
        # which way is front: on any face, also one with a weak chin, the nose's tip stands before the line from the chin
        # up to just under the nose
        under = at.get("under_nose")
        if under is not None and float(np.cross(across, under - at["chin"]) @ (at["nose_tip"] - under)) < 0:
            out.append({"side": side, "point": "", "off_mm": None,
                        "why": "Left and right look swapped: left is the body's own left"})
        for k, p in at.items():
            off = abs(float((p - middle) @ across)) / wide
            if not k.endswith("_corner") and off > LIPS_OFF * wide:
                out.append({"side": side, "point": k, "off_mm": round(1e3 * off, 1),
                            "why": f"{label[k]} is {1e3 * off:.0f} mm off the middle"})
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
        names = {s.key for s in known(m["list"])}
        for side in SIDES:
            b = m[side]
            if not isinstance(b, dict) or set(b) != {"path", "sha256", "scale"} or not isinstance(b["path"], str) \
                    or not isinstance(b["sha256"], str):
                raise ValueError(f"match {m['name']!r}: body {side} holds path, sha256 and scale")
            if not _number(b["scale"]) or not 1e-6 <= b["scale"] <= 1e4:
                raise ValueError(f"match {m['name']!r}: body {side}'s scale is a number from 1e-6 to 1e4")
        if not isinstance(m["points"], dict) or not set(m["points"]) <= names:
            raise ValueError(f"match {m['name']!r}: points not on the {m['list']} list")
        for key, at in m["points"].items():
            if not isinstance(at, dict) or not at or not set(at) <= set(SIDES):
                raise ValueError(f"match {m['name']!r}: point {key} has a place on body a, on b or on both")
            for p in at.values():
                if not isinstance(p, (list, tuple)) or len(p) != 3 or not all(_number(x) and abs(x) <= 1e9 for x in p):
                    raise ValueError(f"match {m['name']!r}: point {key} is three numbers")


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))
