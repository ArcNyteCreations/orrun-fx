# SPDX-License-Identifier: GPL-3.0-or-later
"""What a character's stone hide is: choices as plain numbers (``Character.hide``), and the places on a body it can grow
(docs/plans/stone-hide.md, guide: docs/PATTERNS.md).

``hide`` = {"pattern": name, "seed", "all": {settings}, "areas": {area: {settings}}, "painted": [[x, y, z, radius], ...],
"rubbed": [...], "copies": {...}, "edits": [...], "marble": {...}}. Everything but the pattern has a usual value."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SIDES = ("both", "left", "right")
# what every area has: (usual value, least, most, what it is)
ALL: dict[str, tuple[float, float, float, str]] = {
    "size": (1.0, 0.2, 5.0, "Times the pattern's own size"),
    "height": (0.24, 0.05, 1.0, "How far they stand out, in stones' half width"),
    "tilt": (0.6, 0.0, 1.0, "0: level, 1: like scales, low in front and raised behind"),
    "gap": (1.0, 0.2, 4.0, "Times the pattern's own gap"),
    "even": (0.0, 0.0, 1.0, "0: sizes as mixed as in the pattern, 1: all alike"),
    "small_edge": (0.55, 0.2, 1.0, "How large they are at the area's edge, against its middle"),
    "edge": (0.03, 0.0, 0.2, "Metres from the edge over which they grow to full size"),
    "cover": (1.0, 0.05, 1.0, "The share of places that hold a stone"),
}
# what the whole hide has one of
WHOLE: dict[str, tuple[float, float, float, str]] = {
    "corner": (12.0, 2.0, 20.0, "2: round outlines, 20: sharp corners"),
    "full": (3.6, 2.0, 6.0, "2: domed, more: a flatter top with steeper sides"),
    "vivid": (0.6, 0.0, 1.0, "0: the pattern's colours as they are, 1: rich ones, with amber, rose and slate among them"),
    "agate": (0.35, 0.0, 1.0, "How strongly bands run through the stones"),
    "band": (0.004, 0.0005, 0.05, "Metres from band to band"),
    "gloss": (0.25, 0.0, 1.0, "0: dull, 1: polished"),
    "clear": (0.2, 0.0, 1.0, "How far light goes into them"),
    "rough": (0.45, 0.0, 1.0, "0: smooth tops, 1: worn and dented"),
    "mixed": (0.7, 0.0, 1.0, "0: all of one colour, 1: as many colours as in the picture"),
    "detail": (0.0, 0.0004, 0.004, "Metres of the field's cells; 0: by the stones' size"),
}
# where on the body, with what each area has besides: from and to (along it, 0 to 1) and how wide it is (degrees round a limb;
# for the back, the share of its width)
AREAS: dict[str, dict] = {
    "forearms": {"about": "The backs of the forearms", "from": 0.08, "to": 0.93, "width": 150.0},
    "upper arms": {"about": "The outsides of the upper arms", "from": 0.22, "to": 0.92, "width": 125.0},
    "shoulders": {"about": "The caps of the shoulders", "from": 0.0, "to": 1.0, "width": 105.0},
    "hands": {"about": "The backs of the hands", "from": 0.1, "to": 0.9, "width": 100.0},
    "thighs": {"about": "The fronts and outsides of the thighs", "from": 0.2, "to": 0.88, "width": 120.0},
    "shins": {"about": "The fronts and outsides of the lower legs", "from": 0.12, "to": 0.92, "width": 140.0},
    "feet": {"about": "The tops of the feet", "from": 0.15, "to": 0.85, "width": 110.0},
    "back": {"about": "Down the back", "from": 0.08, "to": 0.95, "width": 0.55},
    "neck": {"about": "The back and sides of the neck; its front stays soft", "from": 0.0, "to": 1.0, "width": 220.0},
    "crown": {"about": "The top and back of the head", "from": 0.0, "to": 1.0, "width": 118.0},
    "face": {"about": "The forehead, temples and cheeks; the eyes, nose, mouth and chin stay soft"},
    "brows": {"about": "A hard, sharp ridge of plates over each eye"},
    "painted": {"about": "Where you paint them"},
}
FIRST_AREAS = ("forearms", "upper arms", "shoulders", "thighs", "shins")  # what a hide starts with when nobody said where
HEAD_AREAS = ("face", "brows", "crown", "neck")  # what grows round the stones copied onto a face
PAIRS = ("forearms", "upper arms", "shoulders", "hands", "thighs", "shins", "feet", "brows")
BIG = {"face": {"size": 0.85}, "brows": {"height": 0.36}, "crown": {"size": 1.5, "height": 0.17}, "neck": {"size": 1.1, "height": 0.18, "edge": 0.045, "small_edge": 0.4}, "hands": {"size": 0.6}, "feet": {"size": 0.7}}
MARBLE: dict[str, tuple[float, float, float, str]] = {
    "amount": (0.0, 0.0, 1.0, "0: the skin as it is, 1: all marble"),
    "veins": (0.3, 0.0, 1.0, "Tiny darker veins; they should hardly be seen"),
    "vein_places": (0.25, 0.0, 1.0, "The share of the skin that has veins; the rest is clean"),
    "scale": (0.05, 0.005, 0.5, "Metres from vein to vein"),
    "grooves": (0.92, 0.0, 1.0, "How dark the skin is in the grooves between stones"),
    "clear": (0.8, 0.0, 1.0, "How far light goes into the skin"),
    "eyes": (0.0, 0.0, 1.0, "Bright color round the eyes, running out into the marble"),
    "eye_size": (1.0, 0.4, 2.0, "How far that color reaches"),
    "own": (1.0, 0.0, 1.0, "How much of the sculpted body's own skin colors shows, where the pattern holds them"),
    "ember": (0.0, 0.0, 1.0, "Eyes that glow like embers: how bright"),
}
MARBLE_COLOURS = {"colour": (0.93, 0.90, 0.87), "vein_colour": (0.50, 0.38, 0.44), "groove_colour": (0.37, 0.23, 0.10),
                  "eye_colour": (0.80, 0.30, 0.05), "eye_light": (0.96, 0.62, 0.13), "eye_edge": (0.52, 0.03, 0.07), "eye_dark": (0.035, 0.012, 0.014)}  # sRGB  # fmt: skip
EDITS = ("remove", "change")
MOST_DABS = 20000


def _number(what: str, v, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{what} must be {lo:g} to {hi:g}")
    return float(v)


def _colour(what: str, v) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError(f"{what} is three numbers from 0 to 1")
    return [_number(what, x, 0, 1) for x in v]


def _settings(of: str, given: dict, table: dict) -> dict:
    if not isinstance(given, dict):
        raise ValueError(f"{of} takes settings by name")
    if odd := set(given) - set(table):
        raise ValueError(f"{of} has no {sorted(odd)[0]!r}; it has {', '.join(table)}")
    return {k: _number(f"{of}: {k}", v, *table[k][1:3]) for k, v in given.items()}


def area_table(area: str) -> dict:
    """An area's settings as (usual, least, most, about)."""
    a = AREAS[area]
    out = {k: (BIG.get(area, {}).get(k, v[0]), *v[1:]) for k, v in ALL.items()}
    if "from" in a:
        share = area == "back"
        out |= {"from": (a["from"], 0.0, 1.0, "Where along it they begin"), "to": (a["to"], 0.0, 1.0, "Where along it they end"),
                "width": (a["width"], 0.05 if share else 10.0, 1.0 if share else 360.0, "Share of its width" if share else "Degrees round it")}  # fmt: skip
    return out


def _dabs(what: str, v) -> list[list[float]]:
    a = np.asarray(v if len(v) else np.zeros((0, 4)), float)
    if a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all() or (a[:, 3] <= 0).any() or (a[:, 3] > 0.5).any():
        raise ValueError(f"{what} is a list of [x, y, z, radius] in metres on the resting body")
    if len(a) > MOST_DABS:
        raise ValueError(f"{what}: more than {MOST_DABS:,} dabs")
    return a.tolist()


def settings_of(hide: dict) -> dict:
    """The whole of what ``Character.hide`` says, with the usual values filled in; {} for none. ValueError says what is wrong."""
    if not hide:
        return {}
    if not isinstance(hide, dict):
        raise ValueError("a hide is a set of settings")
    known = ("pattern", "seed", "all", "areas", "painted", "rubbed", "copies", "edits", "marble", *WHOLE)
    if odd := set(hide) - set(known):
        raise ValueError(f"a hide has no {sorted(odd)[0]!r}")
    pattern = hide.get("pattern", "")
    if not isinstance(pattern, str):
        raise ValueError("pattern is a name")
    seed = hide.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 1 << 31:
        raise ValueError("seed is a whole number from 0")
    every = _settings("all", hide.get("all", {}), ALL)
    areas = {}
    given = hide.get("areas", {})
    if not isinstance(given, dict):
        raise ValueError("areas is {name: settings}")
    for name, own in given.items():
        if name not in AREAS:
            raise ValueError(f"no area {name!r}; there are {', '.join(AREAS)}")
        own = dict(own)
        side = own.pop("side", "both")
        if side not in SIDES:
            raise ValueError(f"side is one of {', '.join(SIDES)}")
        table = area_table(name)
        got = {k: v[0] for k, v in table.items()}
        for k, v in every.items():  # "all" scales what an area is by itself
            got[k] = got[k] * v if k == "size" else v
        got |= _settings(name, own, table)
        if "from" in got and got["from"] >= got["to"]:
            raise ValueError(f"{name}: from must be less than to")
        areas[name] = {**got, "side": side}
    whole = {k: v[0] for k, v in WHOLE.items()}
    for k, table in WHOLE.items():
        if k in hide and not (k == "detail" and hide[k] == 0):
            whole[k] = _number(k, hide[k], *table[1:3])
    marble = dict(hide.get("marble", {}))
    tints = {k: _colour(k, marble.pop(k, v)) for k, v in MARBLE_COLOURS.items()}
    marble = {**{k: v[0] for k, v in MARBLE.items()}, **_settings("marble", marble, MARBLE), **tints}
    copies = dict(hide.get("copies", {}))
    if copies:
        copies = _copies(copies)
    edits = [_edit(e) for e in hide.get("edits", [])]
    if (areas or copies) and not pattern:
        raise ValueError("name a pattern for the stones")
    return {"pattern": pattern, "seed": seed, "areas": areas, "painted": _dabs("painted", hide.get("painted", [])),
            "rubbed": _dabs("rubbed", hide.get("rubbed", [])), "copies": copies, "edits": edits, "marble": marble, **whole}  # fmt: skip


def _copies(c: dict) -> dict:
    """{"pins": [[picture x, picture y, x, y, z], ...], "mirror": bool, "height", "vary", "neck": bool, whether the picture's stones below the jaw come along}
    or {"placed": True}: the stones of the sculpted body that the pattern holds, each at its own place"""
    if c.get("placed"):
        if odd := set(c) - {"placed"}:
            raise ValueError(f"placed stones have no {sorted(odd)[0]!r}")
        return {"placed": True}
    if odd := set(c) - {"pins", "mirror", "height", "vary", "neck"}:
        raise ValueError(f"copies has no {sorted(odd)[0]!r}")
    pins = np.asarray(c.get("pins", []), float)
    if pins.ndim != 2 or pins.shape[1] != 5 or not 4 <= len(pins) <= 200 or not np.isfinite(pins).all():
        raise ValueError("copying needs 4 pins or more, each a place in the picture and the same place on the body")
    return {"pins": pins.tolist(), "mirror": bool(c.get("mirror", True)), "neck": bool(c.get("neck", False)), "height": _number("height", c.get("height", ALL["height"][0]), *ALL["height"][1:3]),
            "vary": _number("vary", c.get("vary", 0.12), 0, 0.5)}  # fmt: skip


def _edit(e: dict) -> dict:
    """One stone changed by hand: the one nearest to "at" on the resting body, as it was laid."""
    if not isinstance(e, dict) or e.get("do") not in EDITS or len(np.shape(e.get("at", ()))) != 1 or len(e["at"]) != 3:
        raise ValueError('an edit is {"at": [x, y, z], "do": "remove" or "change", ...}')
    out = {"at": [_number("at", x, -100, 100) for x in e["at"]], "do": e["do"]}
    if odd := set(e) - {"at", "do", "size", "height", "turn", "move", "colour"}:
        raise ValueError(f"a stone has no {sorted(odd)[0]!r} to change")
    if e["do"] == "change":
        for k, lo, hi in (("size", 0.2, 3.0), ("height", 0.1, 5.0), ("turn", -360.0, 360.0)):
            if k in e:
                out[k] = _number(k, e[k], lo, hi)
        if "move" in e:
            out["move"] = [_number("move", x, -0.2, 0.2) for x in e["move"]]
            if len(out["move"]) != 2:
                raise ValueError("move is how far along and across, in metres")
        if "colour" in e:
            out["colour"] = _colour("colour", e["colour"])
    return out


# -- the body ---------------------------------------------------------------------------------------------------------
@dataclass
class Body:
    """A character at rest, as the areas read it."""

    points: np.ndarray
    tris: np.ndarray
    joints: dict[str, np.ndarray]
    names: list[str]
    weights: np.ndarray  # (V, J)
    cloth: np.ndarray | None = None  # (V,) which points are on clothes that are part of the body, where its look says so

    @classmethod
    def of(cls, ch) -> Body:
        from ..core.character_view import triangulate_faces

        b = ch.body
        w = np.zeros((len(b.points), len(ch.skeleton.joints)))
        if b.joint_indices is not None:
            k = b.joint_indices.shape[1]
            np.add.at(w, (np.repeat(np.arange(len(w)), k), b.joint_indices.ravel()), b.joint_weights.ravel())
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
        bind = np.asarray(ch.skeleton.bind, float)
        return cls(np.asarray(b.points, float), np.asarray(triangulate_faces(b.face_counts, b.face_indices), np.int64),
                   dict(zip(ch.skeleton.joints, bind[:, :3, 3], strict=True)), list(ch.skeleton.joints), w)

    def share(self, *starts: str) -> np.ndarray:
        return self.weights[:, [i for i, n in enumerate(self.names) if n.startswith(starts)]].sum(1)

    def at(self, name: str) -> np.ndarray:
        if name not in self.joints:
            raise ValueError(f"this body has no joint {name!r}: stones grow by themselves only on our own skeleton; paint them instead")
        return self.joints[name]


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def _limb(p, a, b, top, s) -> tuple[np.ndarray, np.ndarray]:
    """(metres inside the strip, which way along) of points round the bone from ``a`` to ``b``; ``top``: the middle of the strip."""
    way = b - a
    long = np.linalg.norm(way)
    way = way / long
    q = p - a
    t = q @ way
    side = q - t[:, None] * way
    r = np.linalg.norm(side, axis=1)
    top = _unit(top - way * (top @ way))
    other = np.cross(way, top)
    ang = np.abs(np.arctan2(side @ other, side @ top))
    inside = np.minimum(np.minimum(t - s["from"] * long, s["to"] * long - t), (_narrows(t / long, s) * np.radians(s["width"]) / 2 - ang) * r)
    return inside, np.broadcast_to(way, p.shape)


def _narrows(t, s) -> np.ndarray:
    """How wide a strip is along itself, 0 to 1: it runs out in round ends."""
    u = 2 * (t - s["from"]) / max(s["to"] - s["from"], 1e-6) - 1
    return (1 - np.clip(np.abs(u), 0, 1) ** 3.5) ** 0.6


def _ragged(p, size: float) -> np.ndarray:
    """-1 to 1, slowly over the skin, so that no strip ends in a straight line."""
    q = np.asarray(p) * (2 * np.pi / size)
    x, y, z = q.T
    return (np.sin(x + 1.7 * np.sin(0.7 * y + 1.0)) + np.sin(1.3 * y + 1.5 * np.sin(0.8 * z + 2.0)) + np.sin(1.1 * z + 1.6 * np.sin(0.9 * x + 3.0))) / 3


OUT, FRONT, BACK, UP = np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])


def _on_side(name: str, b: Body, p, side: str, s) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """An area on one side: (metres inside, along, the joints whose skin it may be on)."""
    j = lambda n: b.at(f"{side}_{n}")  # noqa: E731
    out = OUT * (1 if j("uparm")[0] > b.at("c_neck")[0] else -1)
    if name in ("forearms", "upper arms", "shoulders", "hands"):
        # the way the back of the hand faces: the elbow's outer side in a four-legged creature, away from the belly
        x = _unit(j("middle1") - j("wrist"))
        across = j("index1") - j("pinky1")
        back = np.cross(x, _unit(across - x * (across @ x)))
        thumb = j("thumb3") - j("wrist")
        back = -back if back @ thumb > 0 else back  # the thumb leans to the palm
        if name == "forearms":
            return *_limb(p, j("lowarm"), j("wrist"), back + 0.5 * out + 0.3 * BACK, s), (f"{side}_lowarm", f"{side}_uparm", f"{side}_wrist")
        if name == "hands":
            return *_limb(p, j("wrist"), j("middle1"), back, s), (f"{side}_wrist", *(f"{side}_{f}" for f in ("index", "middle", "ring", "pinky", "thumb")))
        if name == "upper arms":
            return *_limb(p, j("uparm"), j("lowarm"), out + 0.55 * BACK + 0.4 * UP, s), (f"{side}_uparm", f"{side}_lowarm")
        c, way = j("uparm"), _unit(j("lowarm") - j("uparm"))
        r = 0.42 * np.linalg.norm(j("lowarm") - c)
        axis = _unit(out + 0.75 * UP + 0.1 * BACK)
        q = p - c
        far = np.linalg.norm(q, axis=1)
        ang = np.arccos(np.clip(q @ axis / np.maximum(far, 1e-9), -1, 1))
        return np.minimum((np.radians(s["width"]) / 2 - ang) * far, r - far), np.broadcast_to(way, p.shape), (f"{side}_uparm", f"{side}_clavicle", "c_spine")
    if name == "thighs":
        return *_limb(p, j("upleg"), j("lowleg"), out + 0.7 * FRONT, s), (f"{side}_upleg", f"{side}_lowleg")
    if name == "shins":
        return *_limb(p, j("lowleg"), j("foot"), 0.8 * out + FRONT, s), (f"{side}_lowleg", f"{side}_foot", f"{side}_upleg")
    return *_limb(p, j("foot"), j("ball"), UP, s), (f"{side}_foot", f"{side}_ball", f"{side}_tal", f"{side}_sub", f"{side}_trans")


def _middle(name: str, b: Body, p, n, s) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """An area on the body's middle."""
    if name == "crown":
        head, eyes = b.at("c_head"), 0.5 * (b.at("l_eye") + b.at("r_eye"))
        wide = np.linalg.norm(b.at("l_eye") - b.at("r_eye"))
        c = np.array([eyes[0], 0.35 * eyes[1] + 0.65 * head[1], eyes[2] + 0.15 * wide])
        axis = _unit(UP + 0.55 * BACK)  # from the brow over the top down to the nape
        q = p - c
        far = np.linalg.norm(q, axis=1)
        ang = np.arccos(np.clip(q @ axis / np.maximum(far, 1e-9), -1, 1))
        inside = np.minimum((np.radians(s["width"]) / 2 + 0.35 - ang) * far, (p[:, 2] - eyes[2] - 0.55 * wide) + 0.9 * np.maximum(p[:, 1] - c[1] - 0.6 * wide, 0))
        way = np.cross(np.cross(q, axis), q)  # away from the top on all sides
        return inside, -way, ("c_head",)
    if name == "face":
        return _face(b, p)
    if name == "neck":
        return _neck(b, p, s)
    a, z = b.at("root"), b.at("c_neck")
    half = 0.8 * abs(b.at("l_uparm")[0] - b.at("r_uparm")[0]) / 2
    long = z[2] - a[2]
    t = (p[:, 2] - a[2]) / long
    x = np.abs(p[:, 0] - a[0])
    inside = np.minimum(np.minimum(t - s["from"], s["to"] - t) * long, _narrows(t, s) * s["width"] * half - x)
    inside = np.minimum(inside, (n[:, 1] - 0.15) * 0.1)  # what faces back
    return inside, np.broadcast_to(-UP, p.shape), ("c_spine", "root", "l_clavicle", "r_clavicle", "l_uparm", "r_uparm", "l_upleg", "r_upleg")


def _neck(b: Body, p, s) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """From the crown's lower edge and just behind the ears down the back and sides of the neck, drawing back to the spine as it
    goes down onto the shoulders."""
    from .hide_copy import landmarks

    a, z, eyes = b.at("c_neck"), b.at("c_head"), 0.5 * (b.at("l_eye") + b.at("r_eye"))
    apart = np.linalg.norm(b.at("l_eye") - b.at("r_eye"))
    foot, top = a - 0.35 * (z - a), np.array([z[0], z[1], eyes[2] - 0.1 * apart])  # the seventh vertebra; half way up the ears
    way = top - foot
    long = np.linalg.norm(way)
    way = way / long
    q = p - foot
    t = q @ way
    side = q - t[:, None] * way
    r = np.linalg.norm(side, axis=1)
    back = _unit(BACK - way * way[1])
    ang = np.abs(np.arctan2(side @ np.cross(way, back), side @ back))
    u = np.clip(t / long, 0, 1)
    inside = np.minimum(np.minimum(t - s["from"] * long, s["to"] * long - t), (np.radians(s["width"]) / 2 * (0.45 + 0.55 * u**0.7) - ang) * r)
    inside = np.minimum(inside, (1.05 + 0.5 * u) * apart - np.abs(p[:, 0] - foot[0]))  # in a point down between the shoulders, not out along them
    # not on the ears
    f = landmarks(b)
    head = b.points[b.share("c_head") > 0.5]
    for word in ("left", "right"):
        out = np.sign(f[f"{word} eye"][0] - eyes[0])
        near = head[np.abs(head[:, 2] - eyes[2] + 0.1 * apart) < 0.6 * apart]
        ear = near[np.argmax(out * near[:, 0])]
        d = (p - [ear[0], ear[1] - 0.1 * apart, eyes[2] - 0.1 * apart]) / [0.7 * apart, 0.42 * apart, 0.62 * apart]
        inside = np.minimum(inside, (np.linalg.norm(d, axis=1) - 1) * 0.42 * apart)
    return inside, np.broadcast_to(-way, p.shape), ("c_neck", "c_head", "c_spine", "l_clavicle", "r_clavicle")


def _face(b: Body, p) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    from .hide_copy import landmarks

    f = landmarks(b)
    eyes = [f["left eye"], f["right eye"]]
    apart = np.linalg.norm(eyes[0] - eyes[1])
    nose, chin, brow = f["nose tip"], f["chin"], f["brow"]
    inside = p[:, 2] - (nose[2] - 0.3 * (nose[2] - chin[2]))  # down to the upper lip
    ears = 0.5 * (f["left temple"][1] + f["right temple"][1]) + 0.25 * apart
    inside = np.minimum(inside, ears + 0.8 * np.maximum(p[:, 2] - brow[2] + 0.2 * apart, 0) - p[:, 1])
    for e in eyes:
        x = p[:, 0] - e[0]
        wide = np.where(x * (eyes[0] + eyes[1] - 2 * e)[0] > 0, 0.33, 0.5) * apart  # stones run up between the eyes to the forehead
        q = np.stack([x / wide, (p[:, 1] - e[1]) / (0.8 * apart), (p[:, 2] - e[2] - 0.06 * apart) / (0.31 * apart)], 1)
        inside = np.minimum(inside, (np.linalg.norm(q, axis=1) - 1) * 0.3 * apart)
    inside = np.minimum(inside, np.linalg.norm((p - nose) / [1, 1, 0.9], axis=1) - 0.27 * apart)
    inside = np.minimum(inside, brow[2] + 1.1 * apart - p[:, 2])
    # on the bridge of the nose they are as large as on the forehead, though it is narrow
    bridge = (inside > 0) & (np.abs(p[:, 0] - nose[0]) < 0.3 * apart) & (p[:, 2] < brow[2]) & (p[:, 2] > nose[2] + 0.45 * apart)
    inside = np.where(bridge, np.maximum(inside, 0.05), inside)
    return inside, np.broadcast_to(-UP, p.shape), ("c_head", "c_jaw")


def _dabbed(p, dabs) -> np.ndarray:
    """Metres inside a painted area, less than nothing outside it."""
    from scipy.spatial import KDTree

    d = np.asarray(dabs, float).reshape(-1, 4)
    out = np.full(len(p), -np.inf)
    for r in np.unique(np.round(d[:, 3], 4)):
        them = d[np.round(d[:, 3], 4) == r]
        out = np.maximum(out, r - KDTree(them[:, :3]).query(p)[0])
    return out


def places(b: Body, full: dict, p, n, on: Callable[[np.ndarray], np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(which area, -1 none; which way along; times the pattern's size; metres inside) at points ``p`` of the resting skin with
    normals ``n``. ``on``: a skin value (V,) at the points. Later areas go over earlier ones where they are further inside."""
    area, inside = np.full(len(p), -1), np.full(len(p), 0.0)
    way, size = np.tile([0.0, 0, 1], (len(p), 1)), np.ones(len(p))
    names = list(full["areas"])
    for i, name in enumerate(names):
        s = full["areas"][name]
        todo = []
        if name == "brows":
            continue  # plates of their own shape (hide_copy.brows): the others grow round them
        if name == "painted":
            if full["painted"]:
                todo.append((_dabbed(p, full["painted"]), None, ()))
        elif name in PAIRS:
            todo += [_on_side(name, b, p, x[0], s) for x in SIDES[1:] if s["side"] in ("both", x)]
        else:
            todo.append(_middle(name, b, p, n, s))
        for d, along, joints in todo:
            if name != "painted":
                d = d + 0.35 * s["edge"] * (_ragged(p, 0.05) - 0.5)
            if joints:
                d = np.where(on(b.share(*joints)) > 0.5, d, -1.0)
            better = d > inside
            area[better], inside[better] = i, d[better]
            if along is not None:
                way[better] = np.asarray(along)[better]
            else:
                way[better] = _nearest_way(b, p[better])
            small = s["small_edge"] + (1 - s["small_edge"]) * np.clip(d[better] / max(s["edge"], 1e-6), 0, 1)
            size[better] = s["size"] * small
    if full["rubbed"]:
        area[_dabbed(p, full["rubbed"]) > 0] = -1
    return area, way, size, inside


def _nearest_way(b: Body, p) -> np.ndarray:
    """Along the nearest bone, for what is painted."""
    bones = [(f"{s}_{x}", f"{s}_{y}") for s in "lr" for x, y in (("uparm", "lowarm"), ("lowarm", "wrist"), ("upleg", "lowleg"), ("lowleg", "foot"), ("foot", "ball"), ("wrist", "middle1"))]
    bones += [("root", "c_neck"), ("c_neck", "c_head")]
    bones = [(b.joints[x], b.joints[y]) for x, y in bones if x in b.joints and y in b.joints]
    if not bones:
        return np.tile([0.0, 0, 1], (len(p), 1))
    a, z = (np.array(x) for x in zip(*bones, strict=True))
    way = z - a
    t = np.clip(np.einsum("nbi,bi->nb", p[:, None] - a[None], way) / np.maximum((way**2).sum(1), 1e-12), 0, 1)
    far = np.linalg.norm(p[:, None] - a[None] - t[..., None] * way[None], axis=2)
    return way[far.argmin(1)]
