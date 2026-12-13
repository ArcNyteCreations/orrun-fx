# SPDX-License-Identifier: GPL-3.0-or-later
"""Lasting damage on fields (docs/FIELD_MODELING.md, FS1).

Damage is a list of small timed edits kept on a Field Damage node: a few numbers each, so a thousand bullet
holes cost about a hundred kilobytes and stay exact at any resolution.

- ``cut``: a round-ended tube along ``points`` taken away (bullet holes, gouges, blade, chisel and carving
  strokes); ``radius`` is half the tool's width.
- ``dent``: the surface pushed in at ``at`` along ``direction`` by ``depth``, over ``radius``, with a small
  raised lip around it (impacts on metal).
- ``scorch``: a burn or soot mark of ``strength`` 0 to 1 over ``radius``; it changes no shape and shows on
  meshes as the ``scorch`` face attribute.

Each edit has a ``frame`` (it appears from that frame on; none = from the start) and a ``tool`` name, so a
shot can list, keep or remove them. The maths lives in the character core's recipe (``damage`` nodes).
"""

from __future__ import annotations

import json

import numpy as np

from .model import FieldError, FieldModel

KINDS = ("cut", "dent", "scorch")
TOOLS = ("bullet", "blade", "chisel", "gouge", "carve", "impact", "torch", "soot")
MAX_EDITS = 100_000
MAX_CUT_POINTS = 10_000


def _vec(v, what: str) -> list[float]:
    try:
        a = np.asarray(v, np.float64).reshape(3)
    except (TypeError, ValueError):
        raise FieldError(f"{what} must be [x, y, z] numbers") from None
    if not np.all(np.isfinite(a)):
        raise FieldError(f"{what} must be finite numbers")
    return [float(x) for x in a]


def _pos(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
        raise FieldError(f"{what} must be a number above 0, got {v!r}")
    return float(v)


def check_edit(e: dict, i: int = 0) -> dict:
    """A clean copy of one edit, or a FieldError saying what is wrong with it."""
    if not isinstance(e, dict):
        raise FieldError(f"edit {i} must be an object")
    kind = e.get("kind")
    if kind not in KINDS:
        raise FieldError(f"edit {i}: kind must be one of {', '.join(KINDS)}, got {kind!r}")
    out: dict = {"kind": kind}
    fr = e.get("frame")
    if fr is not None:
        if isinstance(fr, bool) or not isinstance(fr, (int, float)) or not np.isfinite(fr):
            raise FieldError(f"edit {i}: frame must be a number (or left out: from the start)")
        out["frame"] = float(fr)
    tool = e.get("tool")
    if tool is not None:
        if tool not in TOOLS:
            raise FieldError(f"edit {i}: tool must be one of {', '.join(TOOLS)}, got {tool!r}")
        out["tool"] = tool
    if kind == "cut":
        pts = e.get("points")
        if not isinstance(pts, (list, tuple)) or not 2 <= len(pts) <= MAX_CUT_POINTS:
            raise FieldError(f"edit {i}: a cut needs 2 to {MAX_CUT_POINTS} points [[x, y, z], ...]")
        out["points"] = [_vec(p, f"edit {i}: each point") for p in pts]
        out["radius"] = _pos(e.get("radius"), f"edit {i}: radius")
    elif kind == "dent":
        out["at"] = _vec(e.get("at"), f"edit {i}: at")
        d = _vec(e.get("direction"), f"edit {i}: direction")
        if np.linalg.norm(d) <= 0:
            raise FieldError(f"edit {i}: direction must not be zero")
        out["direction"] = d
        out["radius"] = _pos(e.get("radius"), f"edit {i}: radius")
        out["depth"] = _pos(e.get("depth"), f"edit {i}: depth")
        if out["depth"] > 0.5 * out["radius"]:
            raise FieldError(f"edit {i}: a dent can be at most half as deep as its radius (make it wider)")
    else:
        out["at"] = _vec(e.get("at"), f"edit {i}: at")
        out["radius"] = _pos(e.get("radius"), f"edit {i}: radius")
        s = e.get("strength", 1.0)
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not 0.0 <= s <= 1.0:
            raise FieldError(f"edit {i}: strength must be from 0 to 1")
        out["strength"] = float(s)
    return out


def parse(text: str) -> list[dict]:
    """The edits stored on a node (JSON text), checked."""
    try:
        edits = json.loads(text or "[]")
    except ValueError:
        raise FieldError("the damage list is not valid JSON; clear it with field_damage_remove") from None
    if not isinstance(edits, list):
        raise FieldError("the damage list must be a JSON list of edits")
    if len(edits) > MAX_EDITS:
        raise FieldError(f"at most {MAX_EDITS} damage edits on one node")
    return [check_edit(e, i) for i, e in enumerate(edits)]


def dump(edits: list[dict]) -> str:
    return json.dumps(edits, separators=(",", ":"))


def active(edits: list[dict], frame: float) -> list[int]:
    """Indices of the edits that exist at ``frame``."""
    return [i for i, e in enumerate(edits) if e.get("frame") is None or e["frame"] <= frame + 1e-9]


def recipe_node(child: str, edits: list[dict]) -> dict:
    """The character core's ``damage`` recipe node for these edits."""
    cuts, dents, marks = [], [], []
    for e in edits:
        if e["kind"] == "cut":
            P, r = e["points"], e["radius"]
            cuts += [[*P[k], *P[k + 1], r] for k in range(len(P) - 1)]
        elif e["kind"] == "dent":
            dents.append([*e["at"], *e["direction"], e["radius"], e["depth"]])
        else:
            marks.append([*e["at"], e["radius"], e["strength"]])
    rn: dict = {"kind": "damage", "child": child}
    if cuts:
        rn["cuts"] = cuts
    if dents:
        rn["dents"] = dents
    if marks:
        rn["marks"] = marks
    return rn


def summary(e: dict) -> str:
    tool = e.get("tool") or {"cut": "cut", "dent": "impact", "scorch": "torch"}[e["kind"]]
    when = "from the start" if e.get("frame") is None else f"from frame {e['frame']:g}"
    if e["kind"] == "cut":
        P = np.asarray(e["points"])
        length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        return f"{tool}: {2000 * e['radius']:.1f} mm wide, {1000 * length:.0f} mm long, {when}"
    if e["kind"] == "dent":
        return f"{tool}: dent {1000 * e['depth']:.1f} mm deep, {2000 * e['radius']:.0f} mm across, {when}"
    return f"{tool}: mark {e['strength']:.2f} strong, {2000 * e['radius']:.0f} mm across, {when}"


# -- tools: where a shot or a blow meets the surface ---------------------------------------------------------
def ray_through(f: FieldModel, origin, direction, max_dist: float | None = None):
    """Where a ray first enters the solid and where it leaves it again: (entry, exit) points, exit None if
    it never leaves inside ``max_dist``, or (None, None) for a miss. Sphere tracing with the field's
    Lipschitz bound, then bisection to 1e-6 of the part's size."""
    o = np.asarray(origin, np.float64)
    d = np.asarray(direction, np.float64)
    d = d / np.linalg.norm(d)
    lo, hi = f.bounds()
    size = float(np.max(hi - lo))
    if max_dist is None:
        far = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        max_dist = float(np.linalg.norm(far - o, axis=1).max())
    L = max(f.lipschitz(), 1.0)
    eps = 1e-6 * size

    def dist(t):
        return float(f.distance((o + t * d)[None])[0])

    def march(t, inside):
        # walk until the sign flips: steps of |d| / L never jump over the surface; returns the last point
        # before the flip and the first after it
        v = dist(t)
        n = 0
        while (v < 0) != (not inside):
            prev = t
            t += max(abs(v) / L, 1e-4 * size)
            if t > max_dist or n > 20_000:
                return None
            v = dist(t)
            n += 1
            if (v < 0) == (not inside):
                return prev, t
        return t, t

    def bisect(a, b):
        va = dist(a)
        for _ in range(60):
            m = 0.5 * (a + b)
            if (dist(m) < 0) == (va < 0):
                a = m
            else:
                b = m
            if b - a < eps:
                break
        return 0.5 * (a + b)

    if dist(0.0) < 0:
        t_in = 0.0
    else:
        hit = march(0.0, inside=False)
        if hit is None:
            return None, None
        t_in = bisect(*hit)
    out = march(t_in + 2 * eps, inside=True)
    entry = o + t_in * d
    if out is None:
        return entry, None
    return entry, o + bisect(*out) * d


def bullet(f: FieldModel, origin, direction, calibre: float, through: bool = True, depth: float = 0.0) -> dict:
    """A bullet's cut: straight through the first solid wall it meets (``through``), or a blind hole ``depth``
    deep with a round bottom. Raises FieldError on a miss."""
    o, d = np.asarray(origin, np.float64), np.asarray(direction, np.float64)
    if np.linalg.norm(d) <= 0:
        raise FieldError("direction must not be zero")
    d = d / np.linalg.norm(d)
    r = 0.5 * float(calibre)
    entry, exit_ = ray_through(f, o, d)
    if entry is None:
        raise FieldError("the shot misses the part")
    a = entry - 2.0 * r * d  # start outside the surface, so the hole's rim is a clean cylinder cut
    if through and exit_ is not None:
        b = exit_ + 2.0 * r * d
    else:
        if depth <= 0:
            depth = 4.0 * float(calibre)
        b = entry + max(depth - r, 0.0) * d
    return {"kind": "cut", "tool": "bullet", "points": [a.tolist(), b.tolist()], "radius": r,
            "entry": entry.tolist(), "exit": None if exit_ is None or not through else exit_.tolist()}


def surface_point(f: FieldModel, at, direction, reach: float):
    """Where a ray along ``direction``, starting ``reach`` before ``at``, first meets the surface (so a point
    just inside or anywhere above the part snaps onto it), or ``at`` itself if it never does."""
    at, d = np.asarray(at, np.float64), np.asarray(direction, np.float64)
    d = d / np.linalg.norm(d)
    entry, _ = ray_through(f, at - reach * d, d)
    return at if entry is None else entry
