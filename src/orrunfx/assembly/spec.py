# SPDX-License-Identifier: GPL-3.0-or-later
"""An assembly as data: the panels, bolts and ribs a Field Parts node holds, checked and written as JSON.

A panel is an outline of corners on the hull, seen from outside counter-clockwise, with a thickness. A bolt is a place on
the hull; what it holds is read from where it is (``build.held``), so moving it moves its holes. A rib runs from one point
of the hull to another, behind the panels. A hinge belongs to one edge of a panel. Metres and degrees.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass

VERSION = 1
SIDES = ("in", "centre", "out")  # where a panel's thickness goes from the hull (Solidify's Offset)
STYLES = ("round", "flat")
HEADS = ("countersunk", "socket", "hex")
FITS = ("close", "medium", "free")
MOST = {"panels": 2000, "bolts": 20_000, "ribs": 2000}
MAX_CORNERS = 32


@dataclass(frozen=True)
class Size:
    """A metric bolt, millimetres: ISO 273 holes, ISO 10642 countersunk, ISO 4762 socket and ISO 4017 hex heads."""

    d: float
    holes: tuple[float, float, float]  # close, medium, free
    sunk: tuple[float, float]  # countersunk head across, key across flats
    socket: tuple[float, float]  # head across (as high as the bolt is wide), key
    hexagon: tuple[float, float]  # across flats, high


SIZES: dict[str, Size] = {
    "M3": Size(3, (3.2, 3.4, 3.6), (5.54, 2), (5.5, 2.5), (5.5, 2.0)),
    "M4": Size(4, (4.3, 4.5, 4.8), (7.53, 2.5), (7, 3), (7, 2.8)),
    "M5": Size(5, (5.3, 5.5, 5.8), (9.43, 3), (8.5, 4), (8, 3.5)),
    "M6": Size(6, (6.4, 6.6, 7.0), (11.34, 4), (10, 5), (10, 4.0)),
    "M8": Size(8, (8.4, 9.0, 10.0), (15.24, 5), (13, 6), (13, 5.3)),
    "M10": Size(10, (10.5, 11.0, 12.0), (19.22, 6), (16, 8), (16, 6.4)),
    "M12": Size(12, (13.0, 13.5, 14.5), (23.12, 8), (18, 10), (18, 7.5)),
}
SINK_LAND = 0.0002  # m: a countersunk head sits this far under the face

PANEL = {"name": "", "t": 0.005, "corner": 0.012, "style": "round", "edge": 0.0008, "side": "in", "slope": 0.0, "lift": 0.0, "material": "steel", "hinge": None,
         "open": 0.0, "off": False, "formed": False}  # formed: pressed or cast to a shape flat metal does not take
HINGE = {"edge": 0, "limit": 110.0, "with": ""}  # with: the panel that opens together with it (double doors)
BOLT = {"size": "M6", "head": "countersunk", "sink": 0.0, "length": 0.0}
RIB = {"name": "", "w": 0.05, "depth": 0.012, "material": "steel", "formed": False}


class AssemblyError(ValueError):
    pass


def empty() -> dict:
    return {"version": VERSION, "gap": 0.004, "fit": "medium", "panels": [], "bolts": [], "ribs": []}


def sink_depth(b: dict) -> float:
    """How deep the head needs the panel to be, metres (0 for a head that stands on it)."""
    s = SIZES[b["size"]]
    if b["head"] == "countersunk":
        return 0.0005 * (s.sunk[0] - s.d) + SINK_LAND
    return float(b["sink"])


def fresh_id(a: dict, kind: str) -> str:
    """The next free id: p1, b1, r1."""
    n = 1 + max((int(x["id"][1:]) for x in a[kind]), default=0)
    return f"{kind[0]}{n}"


def fresh_name(a: dict, kind: str) -> str:
    word = {"panels": "Panel", "ribs": "Rib"}[kind]
    have = {x["name"] for x in a[kind]}
    n = 1
    while f"{word} {n}" in have:
        n += 1
    return f"{word} {n}"


def find(a: dict, key: str) -> tuple[str, dict]:
    """(kind, part) of an id."""
    for kind in ("panels", "bolts", "ribs"):
        for x in a[kind]:
            if x["id"] == key:
                return kind, x
    raise AssemblyError(f"no part {key!r}")


def label(a: dict, key: str) -> str:
    kind, x = find(a, key)
    return x["name"] if kind != "bolts" else f"{x['size']} bolt"


def _num(v, what: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise AssemblyError(f"{what} must be a number")
    if not lo <= v <= hi:
        raise AssemblyError(f"{what} must be from {lo:g} to {hi:g}")
    return float(v)


def _point(v, what: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise AssemblyError(f"{what} must be a point [x, y, z]")
    return [_num(c, what, -1e4, 1e4) for c in v]


def _one(v, among, what: str) -> str:
    if v not in among:
        raise AssemblyError(f"{what} must be one of {', '.join(among)}")
    return v


def _whole(x: dict, own: dict, need: tuple, what: str) -> dict:
    if not isinstance(x, dict):
        raise AssemblyError(f"{what} must be an object")
    odd = set(x) - set(own) - set(need)
    if odd:
        raise AssemblyError(f"{what} has no setting {sorted(odd)[0]!r}")
    for k in need:
        if k not in x:
            raise AssemblyError(f"{what} needs {k!r}")
    return {**own, **x}


def _panel(x) -> dict:
    p = _whole(x, PANEL, ("id", "corners"), "a panel")
    w = p["name"] or p["id"]
    if not isinstance(p["corners"], list) or not 3 <= len(p["corners"]) <= MAX_CORNERS:
        raise AssemblyError(f"{w}: an outline has 3 to {MAX_CORNERS} corners")
    p["corners"] = [_point(c, f"{w}: a corner") for c in p["corners"]]
    if any(math.dist(p["corners"][i], p["corners"][i - 1]) < 1e-4 for i in range(len(p["corners"]))):
        raise AssemblyError(f"{w}: two corners are in the same place")
    p["t"] = _num(p["t"], f"{w}: thickness", 1e-4, 1.0)  # never zero: every part is a solid
    p["corner"] = _num(p["corner"], f"{w}: corner radius", 0.0, 10.0)
    p["edge"] = _num(p["edge"], f"{w}: edge bevel", 0.0, 1.0)
    p["open"] = _num(p["open"], f"{w}: opening", 0.0, 180.0)
    p["slope"] = _num(p["slope"], f"{w}: edge slope", 0.0, 45.0)  # degrees its sides lean in under the outer face
    p["formed"] = bool(p["formed"])
    p["lift"] = _num(p["lift"], f"{w}: lift", 0.0, 5.0)  # stands off the hull, over the panels beside it
    _one(p["style"], STYLES, f"{w}: corners")
    _one(p["side"], SIDES, f"{w}: offset")
    if not isinstance(p["off"], bool):
        raise AssemblyError(f"{w}: off must be true or false")
    if p["hinge"] is not None:
        h = _whole(p["hinge"], HINGE, (), f"{w}: the hinge")
        if isinstance(h["edge"], bool) or not isinstance(h["edge"], int) or not 0 <= h["edge"] < len(p["corners"]):
            raise AssemblyError(f"{w}: the hinge's edge is a number from 0 to {len(p['corners']) - 1}")
        h["limit"] = _num(h["limit"], f"{w}: the hinge's limit", 1.0, 180.0)
        if not isinstance(h["with"], str):
            raise AssemblyError(f"{w}: the panel its hinge opens with is an id, like p2")
        p["hinge"] = h
        p["open"] = min(p["open"], h["limit"])
    else:
        p["open"] = 0.0
    return p


def _bolt(x) -> dict:
    b = _whole(x, BOLT, ("id", "at"), "a bolt")
    b["at"] = _point(b["at"], "a bolt's place")
    _one(b["size"], tuple(SIZES), "a bolt's size")
    _one(b["head"], HEADS, "a bolt's head")
    b["sink"] = _num(b["sink"], "a bolt's counterbore", 0.0, 1.0)
    b["length"] = _num(b["length"], "a bolt's length", 0.0, 5.0)
    return b


def _rib(x) -> dict:
    r = _whole(x, RIB, ("id", "a", "b"), "a rib")
    w = r["name"] or r["id"]
    r["a"], r["b"] = _point(r["a"], f"{w}: an end"), _point(r["b"], f"{w}: an end")
    if math.dist(r["a"], r["b"]) < 1e-3:
        raise AssemblyError(f"{w}: its two ends are in the same place")
    r["w"] = _num(r["w"], f"{w}: width", 1e-4, 10.0)
    r["depth"] = _num(r["depth"], f"{w}: depth", 1e-4, 10.0)
    r["formed"] = bool(r["formed"])
    return r


def check(a: dict) -> dict:
    """The assembly with every setting filled in, or an AssemblyError that says what is wrong."""
    from ..destruction.materials import structural

    if not isinstance(a, dict):
        raise AssemblyError("an assembly is an object with panels, bolts and ribs")
    out = _whole(a, empty(), (), "an assembly")
    if out["version"] != VERSION:
        raise AssemblyError(f"this assembly is version {out['version']}; this app reads {VERSION}")
    out["gap"] = _num(out["gap"], "the gap", 0.0, 0.5)
    _one(out["fit"], FITS, "the hole fit")
    for kind, one in (("panels", _panel), ("bolts", _bolt), ("ribs", _rib)):
        if not isinstance(out[kind], list) or len(out[kind]) > MOST[kind]:
            raise AssemblyError(f"{kind} is a list of at most {MOST[kind]}")
        out[kind] = [one(x) for x in out[kind]]
        ids = [x["id"] for x in out[kind]]
        if any(not isinstance(i, str) or i[:1] != kind[0] or not i[1:].isdigit() for i in ids) or len(set(ids)) != len(ids):
            raise AssemblyError(f"each of the {kind} needs its own id, like {kind[0]}1")
    hinged = {p["id"]: p["hinge"] for p in out["panels"] if p["hinge"] is not None}
    for k, h in hinged.items():  # a pair is one only while both say so
        if h["with"] and (h["with"] == k or hinged.get(h["with"], {}).get("with") != k):
            h["with"] = ""
    for x in (*out["panels"], *out["ribs"]):
        if not isinstance(x["name"], str) or len(x["name"]) > 80:
            raise AssemblyError("a part's name is at most 80 letters")
        try:
            structural(x["material"])
        except (KeyError, ValueError) as e:
            raise AssemblyError(f"{x['name'] or x['id']}: {e}") from None
    return out


def parse(text) -> dict:
    if isinstance(text, dict):
        return check(copy.deepcopy(text))
    try:
        return check(json.loads(text or "{}"))
    except ValueError as e:
        if isinstance(e, AssemblyError):
            raise
        raise AssemblyError(f"the parts are not valid JSON: {e}") from None


def dumps(a: dict) -> str:
    return json.dumps(check(copy.deepcopy(a)), separators=(",", ":"), sort_keys=True)
