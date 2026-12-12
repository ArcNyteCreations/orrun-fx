# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H3 gate: a scripted brush session through the same commands the viewport's Groom tool sends.

On a 20k-fibre head: comb a parting along the top, comb the right side forward, cut a fringe, puff the
crown and clump the back. Checks the groom still meets the H1 measures (partings part, never inside,
fibres follow the field) and how long each stroke takes to show (a stroke regrows only the fibres it
reaches). Run: ``python -m orrunfx.hair.groom_gate``.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .gate import HEAD_R, follow_angle_deg, parting_share
from .gate import LIMITS as H1_LIMITS

LIMITS = {
    "parting_ok": H1_LIMITS["parting_ok"],
    "inside_mm": H1_LIMITS["inside_mm"],
    "follow_deg": H1_LIMITS["follow_deg"],
    "fringe_ratio": 0.7,  # fringe fibres' mean length vs the rest
    # median seconds from a stroke to new fibres, 20k fibres: 4-core CPU with numpy growth, or a CUDA GPU growing
    # with the Warp kernel (grow_wp.py)
    "update_s_20k": 0.8,
    "update_s_20k_gpu": 0.1,
}


def _arc(theta_deg, x=0.0, y_of=np.sin, z_of=np.cos):
    t = np.radians(np.asarray(theta_deg, float))
    return [[x, HEAD_R * float(y_of(a)), HEAD_R * float(z_of(a))] for a in t]


def session() -> list[dict]:
    """The scripted strokes: (brush, radius, strength, points)."""
    t = np.linspace(-50, 50, 21)
    parting = [[0.0, HEAD_R * np.sin(np.radians(a)), HEAD_R * np.cos(np.radians(a))] for a in t]
    side_t = np.radians(np.linspace(30, 80, 11))
    side = np.stack([HEAD_R * np.sin(side_t) * 0.8, HEAD_R * np.cos(side_t) * 0.6 - 0.02,
                     HEAD_R * np.cos(side_t) * 0.5], 1)
    side = (side / np.linalg.norm(side, axis=1, keepdims=True) * HEAD_R).tolist()
    f = np.radians(np.linspace(-35, 35, 9))  # across the forehead
    fringe = [[HEAD_R * np.sin(a) * np.cos(np.radians(55)), -HEAD_R * np.cos(a) * np.cos(np.radians(55)),
               HEAD_R * np.sin(np.radians(55))] for a in f]
    crown = _arc(np.linspace(-10, 25, 6), x=0.02)
    crown = (np.asarray(crown) / np.linalg.norm(crown, axis=1, keepdims=True) * HEAD_R).tolist()
    back = [[HEAD_R * np.sin(a) * 0.6, HEAD_R * 0.8, HEAD_R * np.cos(a) * 0.0] for a in np.radians([-40, 0, 40])]
    back = (np.asarray(back) / np.linalg.norm(back, axis=1, keepdims=True) * HEAD_R).tolist()
    return [
        {"brush": "part", "radius": 0.03, "strength": 1.0, "points": parting},
        {"brush": "comb", "radius": 0.03, "strength": 0.7, "points": side},
        {"brush": "length", "radius": 0.03, "strength": -0.8, "points": fringe},
        {"brush": "puff", "radius": 0.02, "strength": 0.5, "points": crown},
        {"brush": "clump", "radius": 0.04, "strength": 0.8, "points": back},
    ]


def run(fibres: int = 20_000, length: float = 0.15, seed: int = 0) -> dict:
    from ..core.commands import Engine
    from .field import GroomField, MeshSurface, Stroke
    from .kinds import KINDS
    from .strands import Strands

    e = Engine()
    e.create_node("sphere_mesh", "head", {"radius": HEAD_R, "rows": 64, "columns": 128, "center": [0, 0, 0]})
    e.create_node("hair_roots", "roots", {"count": fibres, "seed": seed})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": length, "length_jitter": 0.0, "seed": seed})
    e.create_node("groom_strokes", "gs")
    for a in [("head", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("head", "geometry", "groom", "skin"), ("gs", "strokes", "groom", "strokes")]:
        e.connect(*a)
    t0 = time.perf_counter()
    e.geometry("groom")
    res: dict = {"fibres": fibres, "first_s": time.perf_counter() - t0, "strokes": []}
    for s in session():
        e.groom_stroke("gs", s["points"], brush=s["brush"], radius=s["radius"], strength=s["strength"])
        t0 = time.perf_counter()
        e.geometry("groom")
        res["strokes"].append({"brush": s["brush"], "seconds": round(time.perf_counter() - t0, 4)})
    res["update_s"] = float(np.median([s["seconds"] for s in res["strokes"]]))
    from .grow_wp import wanted

    head = e.geometry("head")
    surf = MeshSurface(head.P, head.triangles()[0])
    res["device"] = wanted(surf) or "numpy"

    st = Strands.from_geometry(e.geometry("groom"))
    P = st.grid().astype(np.float64)
    roots = P[:, 0]
    normals = roots / np.linalg.norm(roots, axis=1, keepdims=True)
    res["parting_ok"], res["parting_pairs"] = parting_share(st, normals)
    res["inside_mm"] = float((np.linalg.norm(P[:, 1:], axis=2) - HEAD_R).min() * 1000)
    combs = [Stroke(np.asarray(s["points"]), s["radius"], s["strength"], parting=s["brush"] == "part",
                    brush=s["brush"]) for s in session() if s["brush"] in ("comb", "part")]
    field = GroomField(surf, strokes=combs)
    hair = KINDS["hair"]
    fringe_pts = np.asarray(session()[2]["points"])
    from .field import _closest_on_polylines

    d, _, _ = _closest_on_polylines(roots, fringe_pts[:-1], fringe_pts[1:])
    in_fringe, far = d < 0.01, d > 0.06
    lens = st.arc_lengths()
    res["fringe_ratio"] = float(lens[in_fringe].mean() / lens[far].mean()) if in_fringe.any() else 1.0
    res["follow_deg"] = follow_angle_deg(st, field, hair.lift, hair.volume)
    res["checks"] = {
        "partings part": res["parting_ok"] >= LIMITS["parting_ok"] and res["parting_pairs"] >= 5,
        "never inside": res["inside_mm"] >= LIMITS["inside_mm"],
        "follows the field": res["follow_deg"] <= LIMITS["follow_deg"],
        "fringe cut": res["fringe_ratio"] <= LIMITS["fringe_ratio"],
        "stroke updates fast": res["update_s"] <= LIMITS["update_s_20k_gpu" if res["device"] == "cuda"
                                                         else "update_s_20k"] * max(fibres / 20_000, 0.25),
    }
    res["passed"] = all(res["checks"].values())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fibres", type=int, default=20_000)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.fibres)
    if a.json:
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    print(f"groom session on {a.fibres:,} fibres ({res['device']}): first grow {res['first_s']:.2f} s")
    for s in res["strokes"]:
        print(f"  {s['brush']:7s} stroke -> fibres in {s['seconds'] * 1000:6.0f} ms")
    print(f"  parting {res['parting_ok']:.1%} of {res['parting_pairs']} pairs, lowest {res['inside_mm']:+.2f} mm, "
          f"follow {res['follow_deg']:.2f} deg, fringe {res['fringe_ratio']:.2f} of full length")
    for name, ok in res["checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
