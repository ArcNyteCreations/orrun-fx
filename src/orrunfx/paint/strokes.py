# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint layers: recorded brush strokes, rasterised onto the brick texels on every cook.

A field has no fixed texel grid (a re-bake, an edit upstream or another ``detail`` makes new texels), so a paint
layer keeps what was painted, not the texels it landed on: each stroke is its dabs (``[x, y, z, radius, hardness,
flow]``, world metres, or rest space on a Character Body), the channel values it lays down, and how (erase, brush
tip, mirror planes). The cook turns the strokes into per-texel values and alpha (``rasterise``), stroke by stroke,
each stroke one coat (its dabs keep the most coverage, as ``splatchar.paint.layers.stroke_coverage``):

- paint: the stroke laid *over* the paint so far, ``alpha' = alpha + coverage * (1 - alpha)`` and
  ``value' = (value * alpha * (1 - coverage) + stroke value * coverage) / alpha'`` (faint old paint counts faintly);
- erase: ``alpha *= 1 - coverage`` on the stroke's channels (every channel when it names none);
- smudge, soften, clone (``"op"``, ``"strength"``, ``"touch"``: channels, ``"from"``: clone's source, as an offset
  from the dabs): they move the paint already there (``paint.pickup``).

A path is a stroke whose dabs are laid along a curve through a few points: ``"path": {"points", "closed", "smooth",
"radius", "hardness", "flow", "spacing"}`` instead of dabs, and ``"snap": true`` puts its dabs on the surface.

Strokes are resolution free, seam free across facings and bricks (they live in 3D) and move with the shape
(``anchors``), which is what paint that follows edits and poses needs (docs/plans/field-painter.md, P4).

Layer JSON (the Field Paint node's stack): ``{"kind": "paint", "name", "opacity", "enabled", "blend", "masks",
"frames" (a body's rest frames, or absent), "strokes": [stroke, ...]}``; a stroke is ``{"dabs": [[...6]] or "d64":
base64 float32 rows of 6, "channels": {channel: value}, "erase", "tip", "seed", "mirror": "x"/"xz"/..., "origin",
"radial": {"count", "axis"} (copies turned about the origin), "anchor": {"shape", "m", "s"}}``.
"""

from __future__ import annotations

import base64

import numpy as np

from . import pickup

TIPS = ("round", "square", "spatter", "grain", "chalk")  # paint.slang ps_dabs tips
PAINTABLE = ("albedo", "roughness", "specular", "metal", "anisotropy", "emission", "height", "opacity", "coat")
WIDTH3 = ("albedo", "emission")
MAX_STROKES = 20_000
MAX_PATH_DABS = 65_536


def encode_dabs(d: np.ndarray) -> str:
    """Dab rows (m, 6) as base64 float32: about half the characters of a JSON list."""
    return base64.b64encode(np.ascontiguousarray(np.asarray(d, np.float32).reshape(-1, 6)).tobytes()).decode()


def dabs_of(stroke: dict) -> np.ndarray:
    """A stroke's dab rows (m, 6) float64 from any of its forms."""
    if "path" in stroke:
        return path_dabs(stroke["path"])
    if "d64" in stroke:
        raw = base64.b64decode(stroke["d64"])
        if len(raw) % 24:
            raise ValueError("a stroke's d64 is not whole rows of 6 float32")
        return np.frombuffer(raw, np.float32).reshape(-1, 6).astype(np.float64)
    d = np.asarray(stroke.get("dabs", []), np.float64)
    if d.size == 0:
        return np.zeros((0, 6))
    if d.ndim != 2 or d.shape[1] < 4:
        raise ValueError("dabs are rows [x, y, z, radius, hardness, flow]")
    if d.shape[1] < 6:  # hardness 0.5, flow 1 where left out
        d = np.concatenate([d, np.tile([0.5, 1.0][d.shape[1] - 4:], (len(d), 1))], 1)
    return d[:, :6]


def path_dabs(path: dict) -> np.ndarray:
    """The dabs along a path: straight lines through its points, or a smooth curve (Catmull-Rom) through them."""
    pts = np.asarray(path.get("points", []), np.float64).reshape(-1, 3)
    if not len(pts):
        return np.zeros((0, 6))
    r = float(path.get("radius", 0.005))
    line = curve(pts, bool(path.get("closed", False)), bool(path.get("smooth", True)))
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    at = np.concatenate([[0.0], np.cumsum(seg)])
    n = int(np.ceil(at[-1] / max(float(path.get("spacing", 0.25)) * r, 1e-9))) + 1 if at[-1] > 0 else 1
    if n > MAX_PATH_DABS:
        raise ValueError(f"the path needs {n} dabs (at most {MAX_PATH_DABS}); use a larger spacing or radius")
    s = np.linspace(0.0, at[-1], n)
    out = np.zeros((n, 6))
    for k in range(3):
        out[:, k] = np.interp(s, at, line[:, k]) if at[-1] > 0 else line[0, k]
    out[:, 3:] = r, float(path.get("hardness", 0.5)), float(path.get("flow", 1.0))
    return out


def curve(pts: np.ndarray, closed: bool, smooth: bool, each: int = 16) -> np.ndarray:
    """Points along the line through ``pts``: ``each`` a span when smooth."""
    if len(pts) < 2:
        return pts
    ring = np.concatenate([pts, pts[:1]]) if closed else pts
    if not smooth or len(pts) < 3:
        return ring
    if closed:
        q = np.concatenate([pts[-1:], pts, pts[:2]])
    else:
        q = np.concatenate([2 * pts[:1] - pts[1:2], pts, 2 * pts[-1:] - pts[-2:-1]])
    t = np.linspace(0.0, 1.0, each, endpoint=False)[:, None]
    out = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)
           for a, b, c, d in zip(q[:-3], q[1:-2], q[2:-1], q[3:], strict=True)]
    return np.concatenate([*out, ring[-1:]])


def check_stroke(s, i: int = 0) -> None:
    """ValueError naming what is wrong with stroke ``s`` (before any GPU work)."""
    if not isinstance(s, dict):
        raise ValueError(f"stroke {i}: a stroke is a dict (dabs, channels, erase, tip, mirror)")
    d = dabs_of(s)
    if not np.isfinite(d).all():
        raise ValueError(f"stroke {i}: dabs must be finite numbers")
    if (d[:, 3] <= 0).any():
        raise ValueError(f"stroke {i}: a dab's radius must be above 0")
    ch = s.get("channels", {})
    if not isinstance(ch, dict):
        raise ValueError(f"stroke {i}: channels is a dict channel -> value")
    for c, v in ch.items():
        if c not in PAINTABLE:
            raise ValueError(f"stroke {i}: channel {c!r} isn't painted by brush (use {', '.join(PAINTABLE)})")
        a = np.asarray(v, np.float64).ravel()
        if a.size not in ((3, 1) if c in WIDTH3 else (1,)) or not np.isfinite(a).all():
            raise ValueError(f"stroke {i}: {c} is {'an rgb triple' if c in WIDTH3 else 'one number'}")
    op = s.get("op")
    if op is not None:
        if op not in pickup.OPS:
            raise ValueError(f"stroke {i}: op is one of {', '.join(pickup.OPS)}")
        t = s.get("touch", pickup.TOUCH)
        if not isinstance(t, (list, tuple)) or not t or any(c not in PAINTABLE for c in t):
            raise ValueError(f"stroke {i}: touch is a list of channels ({', '.join(PAINTABLE)})")
        g = s.get("strength", 1.0)
        if isinstance(g, bool) or not isinstance(g, (int, float)) or not 0.0 <= g <= 1.0:
            raise ValueError(f"stroke {i}: strength is 0 to 1")
        if op == "clone":
            v = np.asarray(s.get("from", []), np.float64)
            if v.shape != (3,) or not np.isfinite(v).all():
                raise ValueError(f"stroke {i}: a clone stroke needs from: [x, y, z], its source from the brush")
    q = s.get("radial")
    if q is not None and (not isinstance(q, dict) or q.get("axis", "z") not in ("x", "y", "z")
                          or isinstance(q.get("count"), bool) or not isinstance(q.get("count"), int) or not 1 <= q["count"] <= 64):
        raise ValueError(f"stroke {i}: radial is {{count: 1 to 64, axis: x, y or z}}")
    if not ch and not s.get("erase") and op is None:
        raise ValueError(f"stroke {i}: a paint stroke needs channels (an erase stroke may name none)")
    if s.get("tip", "round") not in TIPS:
        raise ValueError(f"stroke {i}: tip is one of {', '.join(TIPS)}")
    m = s.get("mirror", "")
    if not isinstance(m, str) or any(a not in "xyz" for a in m):
        raise ValueError(f"stroke {i}: mirror is letters of x, y, z (or empty)")


def mirrored(d: np.ndarray, mirror: str, origin) -> np.ndarray:
    """The dabs and their mirror images across the planes through ``origin`` normal to each axis in ``mirror``
    (two axes: four copies, as Blender's and Substance's symmetry)."""
    out = d
    o = np.asarray(origin if origin is not None else (0.0, 0.0, 0.0), np.float64)
    for a in sorted(set(mirror)):
        k = "xyz".index(a)
        m = out.copy()
        m[:, k] = 2.0 * o[k] - m[:, k]
        out = np.concatenate([out, m])
    return out


def copies(s: dict, d: np.ndarray) -> list[np.ndarray]:
    """The stroke's dabs ``d`` and every copy its symmetry makes: turned about the origin (``radial``), then mirrored."""
    o = np.asarray(s.get("origin") if s.get("origin") is not None else (0.0, 0.0, 0.0), np.float64)
    out = [d]
    q = s.get("radial")
    if q:
        a = "xyz".index(q.get("axis", "z"))
        u, v = (a + 1) % 3, (a + 2) % 3
        for k in range(1, int(q["count"])):
            t = 2.0 * np.pi * k / int(q["count"])
            m, x, y = d.copy(), d[:, u] - o[u], d[:, v] - o[v]
            m[:, u] = o[u] + np.cos(t) * x - np.sin(t) * y
            m[:, v] = o[v] + np.sin(t) * x + np.cos(t) * y
            out.append(m)
    if not len(d) or not s.get("mirror"):
        return out
    return [c for m in out for c in mirrored(m, s["mirror"], o).reshape(-1, *d.shape)]


def placed(s: dict, dab_map=None) -> list[tuple[np.ndarray, np.ndarray | None]]:
    """(dabs, clone's source dabs or None) of every copy of stroke ``s`` where the surface is now. Copies are made in
    the space the stroke is stored in (rest on a body, the shape as it was), then each moves with the surface."""
    d = dabs_of(s)
    if not len(d):
        return []
    move = (lambda x: dab_map(s, x)) if dab_map is not None else (lambda x: x)
    to = [move(c) for c in copies(s, d)]
    if s.get("op") != "clone":
        return [(c, None) for c in to]
    src = d.copy()
    src[:, :3] += np.asarray(s["from"], np.float64)
    return list(zip(to, [move(c) for c in copies(s, src)], strict=True))


def _rows(s: dict, sets: list) -> np.ndarray:
    d = np.concatenate([x for x, _ in sets])
    rows = np.zeros((len(d), 8))
    rows[:, :6] = d
    rows[:, 6] = TIPS.index(s.get("tip", "round"))
    rows[:, 7] = int(s.get("seed", 0))
    return rows


def dab_rows(s: dict, dab_map=None) -> np.ndarray | None:
    """What ``rasterise`` asks the coverage of for stroke ``s``; None for one that moves paint, or has no dabs."""
    sets = [] if s.get("op") else placed(s, dab_map)
    return _rows(s, sets) if sets else None


def rasterise(samples, strokes: list, dab_map=None, below=None, start=None) -> tuple[dict, dict]:
    """(painted, alpha) per channel per sample of a paint layer's strokes. ``dab_map(stroke, dabs) -> dabs`` moves
    stored dabs to where the surface is now (anchors, a body's pose); None leaves them. ``below()`` gives the channels
    under the layer, for the brushes that move paint. ``start``: (painted, alpha) that earlier strokes made (changed)."""
    n = len(samples)
    painted: dict[str, np.ndarray] = start[0] if start else {}
    alpha: dict[str, np.ndarray] = start[1] if start else {}
    for s in strokes:
        sets = placed(s, dab_map)
        if not sets:
            continue
        if s.get("op"):
            if below is None:
                raise ValueError(f"a {s['op']} stroke needs the paint under it (a Field Paint node)")
            under = below()
            look = pickup.looks(painted, alpha, under, s.get("touch", pickup.TOUCH))
            made = [pickup.play(samples, s["op"], d, src, float(s.get("strength", 1.0)), look) for d, src in sets]
            cov, new = pickup.meet(look, made)
            if cov.any():
                pickup.lay(painted, alpha, under, cov, new)
            continue
        at, cov = samples.covered(_rows(s, sets))  # (only there does anything change)
        if not len(at):
            continue
        chans = s.get("channels", {})
        if s.get("erase"):
            for c in (chans or list(alpha)):
                if c in alpha:
                    alpha[c][at] *= 1.0 - cov
            continue
        for c, v in chans.items():
            w = 3 if c in WIDTH3 else 1
            val = np.asarray(v, np.float64).ravel()
            val = np.repeat(val, 3) if (w == 3 and val.size == 1) else val[:w]
            if c not in painted:
                painted[c] = np.zeros((n, w)) if w == 3 else np.zeros(n)
                alpha[c] = np.zeros(n)
            a = alpha[c][at]
            new = a + cov * (1.0 - a)
            old, add, div = a * (1.0 - cov), cov, np.where(new > 0.0, new, 1.0)
            if w == 3:
                old, add, div = old[:, None], add[:, None], div[:, None]
            painted[c][at] = (painted[c][at] * old + val * add) / div
            alpha[c][at] = new
    return painted, alpha


def count_dabs(strokes: list) -> int:
    return int(sum(len(dabs_of(s)) for s in strokes))
