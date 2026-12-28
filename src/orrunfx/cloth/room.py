"""How roomy sewn clothes are: each piece's girth at the places a tailor measures, over what is worn under it.

The other checks of a fit (seams, stretch, what cuts through what) pass a coat three sizes too big. This one compares the room a piece
really has, folds and all, with the ease it was meant to be cut with (``outfit.EASE``).
"""

from __future__ import annotations

import numpy as np

from .fit import tape
from .outfit import EASE, Frame, Outfit, round_limb

FOLDS = 0.08  # [m] cloth in folds stands this much further out than it was cut
LEVELS = ("chest", "waist", "hips", "upper arm", "forearm", "thigh", "knee", "calf")
CUT_AS = {"upper arm": "sleeve", "forearm": "wrist", "thigh": "leg", "knee": "leg", "calf": "leg"}


def _places(f: Frame) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """Each level's cut: a point in the middle of the limb or trunk, which way it runs, and how far the cloth round it may reach."""
    up = np.array([0.0, 0.0, 1.0])
    out = {
        n: (np.array([f.cx, f.cy, z]), up, 0.45)
        for n, z in (("chest", f.z_chest + 0.02), ("waist", f.z_waist), ("hips", f.z_seat))
    }
    path = f.arm_path("l")
    if path is not None:
        for n, share in (("upper arm", 0.33), ("forearm", 0.68)):
            t = share * f.arm_len
            a, b = (np.array([np.interp(x, path[:, 0], path[:, k]) for k in (1, 2, 3)]) for x in (t - 0.01, t + 0.01))
            out[n] = (0.5 * (a + b), (b - a) / np.linalg.norm(b - a), 0.20)
    for n, z in (
        ("thigh", 0.75 * f.z_crotch + 0.25 * f.z_knee),
        ("knee", f.z_knee),
        ("calf", 0.35 * f.z_knee + 0.65 * f.z_ankle + 0.05),
    ):
        x, y, *_ = f.leg_at(z)
        out[n] = (np.array([f.cx + x, y, z]), up, 0.30)
    return out


def _round(x: np.ndarray, tris: np.ndarray, place: tuple[np.ndarray, np.ndarray, float], whole: bool = False) -> float:
    """How long a tape round what is cut there is: its hull, so folds and open seams are bridged (0: nothing there). ``whole``: no longer than
    the cloth itself, as a front that hangs open isn't room."""
    at, way, reach = place
    far = (x - at) @ way
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    a, b = e[(far[e[:, 0]] < 0) != (far[e[:, 1]] < 0)].T
    p = x[a] + (x[b] - x[a]) * (far[a] / (far[a] - far[b]))[:, None] - at
    p = p[np.linalg.norm(p, axis=1) < reach]
    if len(p) < 3:
        return 0.0
    u = np.cross(way, (0.0, 1.0, 0.0))
    u /= np.linalg.norm(u)
    size = tape(np.column_stack([p @ u, p @ np.cross(way, u)]))
    if not whole:
        return size
    cut = np.sort(far[tris], axis=1)
    cut = tris[(cut[:, 0] < 0) & (cut[:, 2] >= 0)]
    ends = [_crossing(x, far, cut[:, [i, (i + 1) % 3]]) for i in range(3)]  # two of a triangle's three sides are cut
    side = np.stack(ends, axis=1)
    has = ~np.isnan(side[:, :, 0])
    two = has.sum(axis=1) == 2
    q = side[two][has[two]].reshape(-1, 2, 3)
    q = q[np.linalg.norm(q.mean(axis=1) - at, axis=1) < reach]
    cloth = float(np.linalg.norm(q[:, 0] - q[:, 1], axis=1).sum())
    return min(size, cloth)


def _crossing(x: np.ndarray, far: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Where edges (n, 2) cross the cut (nan: they don't)."""
    a, b = e.T
    out = np.full((len(e), 3), np.nan)
    on = (far[a] < 0) != (far[b] < 0)
    a, b = a[on], b[on]
    out[on] = x[a] + (x[b] - x[a]) * (far[a] / (far[a] - far[b]))[:, None]
    return out


def girths(
    f: Frame, cloth: dict[str, tuple[np.ndarray, np.ndarray, list[str], np.ndarray]]
) -> dict[str, dict[str, float]]:
    """``cloth``: each piece's points, triangles, panel names and the panel of each triangle. [m], the body first."""
    out: dict[str, dict[str, float]] = {}
    for n, place in _places(f).items():
        limb = n in ("upper arm", "forearm")
        leg = n in ("thigh", "knee", "calf")
        row = {"body": (f.leg_girth(place[0][2]) if leg else 0.0 if limb else f.girth(place[0][2])) or 0.0}
        if limb:
            path = f.arm_path("l")
            assert path is not None  # (_places has no arm without one)
            t = path[np.argmin(np.linalg.norm(path[:, 1:4] - place[0], axis=1)), 0]
            row["body"] = round_limb(f, path, t, t + 0.01)
        for g, (x, tris, names, of) in cloth.items():
            if leg and not any(p.endswith("_l") and p.startswith(("front", "back")) for p in names):
                continue  # what hangs round both legs is measured at the hips
            on = np.array(
                [
                    ("sleeve_l" in p)
                    if limb
                    else p.endswith("_l")
                    if leg
                    else not p.startswith(("sleeve", "cuff", "hood", "pocket"))
                    for p in names
                ]
            )
            size = _round(x, tris[on[of]], place, n in ("waist", "hips"))  # (at the chest the armholes are gaps too)
            if size > 0.0:
                row[g] = size
        out[n] = row
    return out


def too_big(o: Outfit, name: str, sizes: dict[str, dict[str, float]]) -> list[str]:
    """What has more room over the layer under it than its cut should give. ``sizes``: ``girths``, pieces from the inside out."""
    from .tailor import thick

    faults, padding = [], {f"{name}_{p.name or p.kind}": thick(p) for p in o.pieces if p.kind in ("top", "pants")}
    for p in o.pieces:
        g = f"{name}_{p.name or p.kind}"
        if p.kind not in ("top", "pants") or p.sides == "open":
            continue
        for level, row in sizes.items():
            if (
                g not in row
                or level in ("thigh", "knee", "calf")
                and p.kind != "pants"
                or level in ("hips",)
                and p.flare
            ):
                continue
            below = max(list(row)[: list(row).index(g)], key=lambda n: row[n])
            # both are measured along the middle of their thickness
            under = row[below] + np.pi * (padding[g] + padding.get(below, 0.0))
            most = EASE[CUT_AS.get(level, level)][(p.sleeve_fit if "arm" in level else None) or p.fit] + FOLDS
            if row[g] - under > most:
                faults.append(f"{g}: {100 * (row[g] - under):.0f} cm of room at the {level} (at most {100 * most:.0f})")
    return faults


def of_fit(scene, r: dict) -> tuple[dict[str, dict[str, float]], list[str]]:
    """The girths of a fitted outfit at rest, and what is too big."""
    from . import worn as W
    from .outfit import character_frame
    from .pattern import build_garment

    o = Outfit.from_dict(r["spec"])
    f = character_frame(scene, o)
    if f is None:
        return {}, []
    by, cloth = {g.name: g for g in scene.garments}, {}
    for n in r["pieces"]:
        if n in by and n in r["fit"]["rest"]:
            g = by[n]
            m = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
            t = np.asarray(m.triangles)
            cloth[n] = (
                W._points(r["fit"]["rest"][n]),
                t,
                [p.name for p in g.panels],
                np.asarray(m.vertex_panel)[t[:, 0]],
            )
    got = girths(f, cloth)
    return got, too_big(o, r["name"], got)
