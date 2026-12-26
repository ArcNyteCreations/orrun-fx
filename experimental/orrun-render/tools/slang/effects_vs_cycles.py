# SPDX-License-Identifier: GPL-3.0-or-later
"""A glowing beam and a burst of sparks over a floor, by Orrastra Render and by Cycles (docs/plans/energy-effects.md, acceptance 5).

Ours draws them as round points and curves whose light comes from stand-in lamps; Cycles gets the same shapes as glowing
meshes. The mean light of the floor and of the whole picture must agree within ``--limit``.

    ORRUN_BPY_PYTHON=/path/to/python-with-bpy python tools/slang/effects_vs_cycles.py [--spp N] [--size W H] [--device CPU]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE.parent)]

from lighting_check import cycles, display, ours  # noqa: E402
from orrunrender.scene import Camera, Scene, quad, uv_sphere  # noqa: E402


def tube(a, b, r: float, n: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """A round-ended rod from ``a`` to ``b`` along x."""
    v, f = uv_sphere((0.0, 0.0, 0.0), r, 24, n)
    v = np.asarray(v, float)[:, [2, 0, 1]]  # poles on x (an even turn: the faces keep their side)
    side = v[:, 0] > 1e-9
    v[side] += np.asarray(b, float)
    v[~side] += np.asarray(a, float)
    return v, f


def area(v, f) -> float:
    p = np.asarray(v)[np.asarray(f)]
    return 0.5 * float(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())


def scene(case: str, size, meshes: bool) -> Scene:
    sc = Scene(camera=Camera(position=(0.0, -5.0, 2.2), target=(0.0, 0.0, 0.5), fov_deg=42.0, width=size[0], height=size[1]), max_bounces=4)
    sc.add_mesh("floor", *quad((-5.0, -5.0, 0.0), (10.0, 0.0, 0.0), (0.0, 10.0, 0.0)), sc.add_material(albedo=(0.6, 0.6, 0.6)))
    sc.add_mesh("block", *quad((-1.2, 0.8, 0.0), (2.4, 0.0, 0.0), (0.0, 0.0, 1.6)), sc.add_material(albedo=(0.7, 0.3, 0.2)))
    if case == "beam":
        a, b, r, light = (-1.5, 0.0, 0.7), (1.5, 0.0, 0.7), 0.02, (9.0, 16.0, 30.0)
        if meshes:
            sc.add_mesh("beam", *tube(a, b, r), sc.add_material(albedo=(0.0, 0.0, 0.0), emission=light))
        else:
            sc.add_curves(np.array([a, b]), [2], r, emission=light)
        return sc
    rng = np.random.default_rng(3)
    d = rng.normal(size=(150, 3))
    P = np.array([0.0, 0.0, 0.8]) + d / np.linalg.norm(d, axis=1)[:, None] * 0.7 * rng.random((150, 1)) ** 0.5
    r, light = 0.012, (60.0, 28.0, 8.0)
    if not meshes:
        sc.add_points(P, r, emission=light)
        return sc
    v0, f0 = uv_sphere((0.0, 0.0, 0.0), 1.0, 12, 24)
    v0 = np.asarray(v0) * r * math.sqrt(4.0 * math.pi / area(v0, f0))  # as much glowing area as the round ones
    V = (P[:, None] + v0[None]).reshape(-1, 3)
    F = (np.asarray(f0)[None] + (np.arange(len(P)) * len(v0))[:, None, None]).reshape(-1, 3)
    sc.add_mesh("sparks", V, F, sc.add_material(albedo=(0.0, 0.0, 0.0), emission=light))
    return sc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--cycles-spp", type=int, default=1024)
    ap.add_argument("--size", type=int, nargs=2, default=(320, 180))
    ap.add_argument("--device", default="GPU", help="Cycles device")
    ap.add_argument("--limit", type=float, default=0.05)
    ap.add_argument("--case", choices=("beam", "sparks"), nargs="*", default=("beam", "sparks"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    bad = 0
    for case in a.case:
        img, t_ours = ours(scene(case, a.size, False), a.spp)
        ref, t_cy = cycles(scene(case, a.size, True), a.cycles_spp, a.device)
        img, ref = np.asarray(img)[..., :3], np.asarray(ref)[..., :3]
        floor = ref.max(-1) < 2.0  # what is lit, not what shines
        row = {"case": case, "whole": round(float(img.mean() / ref.mean()), 4), "lit": round(float(img[floor].mean() / ref[floor].mean()), 4),
               "ours_s": round(t_ours, 1), "cycles_s": round(t_cy, 1)}
        bad += any(abs(row[k] - 1.0) > a.limit for k in ("whole", "lit"))
        print("EFFECT_VS_CYCLES " + json.dumps(row), flush=True)
        if a.out:
            from PIL import Image

            a.out.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.concatenate([display(img, 0.0, "Standard"), display(ref, 0.0, "Standard")], 1)).save(a.out / f"{case}.png")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
