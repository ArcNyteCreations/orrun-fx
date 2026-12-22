# SPDX-License-Identifier: GPL-3.0-or-later
"""Import a body mesh, dress it in a long-sleeved shirt and trousers with the cloth solver, and render it clothed.

    python scripts/clothed_render.py body.obj out.png [--collider body-low.obj] [--device cuda:0] [--no-look] [--check-only]

The picture is only made when the clothes cover the body: rays from the skin must meet cloth all over the trunk, hips
and legs, and no camera pixel may see skin there. Otherwise it stops with the numbers and renders nothing. ``--collider``
is a lighter mesh of the same body for the cloth to rest on (default: the body itself)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

COVERED = ("root", "spine", "upleg", "lowleg", "pelvis", "hip")  # joints whose skin the outfit must hide


def rays(points, tris, origins, dirs, reach):
    """Distance along each ray to the mesh (inf: no hit)."""
    import warp as wp

    mesh = wp.Mesh(wp.array(np.asarray(points, np.float32), dtype=wp.vec3, device="cpu"),
                   wp.array(np.asarray(tris, np.int32).ravel(), dtype=wp.int32, device="cpu"))  # fmt: skip
    out = wp.zeros(len(origins), dtype=wp.float32, device="cpu")
    wp.launch(_ray, len(origins), [mesh.id, wp.array(np.asarray(origins, np.float32), dtype=wp.vec3, device="cpu"),
              wp.array(np.asarray(dirs, np.float32), dtype=wp.vec3, device="cpu"), float(reach), out], device="cpu")  # fmt: skip
    return out.numpy()


def _kernel():
    import warp as wp

    @wp.kernel(module="unique")
    def ray(
        mesh: wp.uint64,
        o: wp.array(dtype=wp.vec3),
        d: wp.array(dtype=wp.vec3),
        reach: float,
        out: wp.array(dtype=wp.float32),
    ):
        i = wp.tid()
        q = wp.mesh_query_ray(mesh, o[i], d[i], reach)
        out[i] = wp.where(q.result, q.t, wp.inf)

    return ray


def coverage(skin, tris, hidden, cloth, cloth_tris, cam, w=270, h=480) -> dict:
    """``hidden``: which skin points the outfit must cover."""
    from orrunfx.cloth.hero import vertex_normals

    n = vertex_normals(skin, tris)
    out = rays(cloth, cloth_tris, skin[hidden] + 0.0002 * n[hidden], n[hidden], 0.5)
    eye, target = np.asarray(cam.eye), np.asarray(cam.target)
    f = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(f, cam.up)
    r /= np.linalg.norm(r)
    u, t = np.cross(r, f), np.tan(cam.fov / 2)
    x, y = np.meshgrid((np.arange(w) + 0.5) / w * 2 - 1, 1 - (np.arange(h) + 0.5) / h * 2)
    d = f + x[..., None] * t * w / h * r + y[..., None] * t * u
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
    o = np.broadcast_to(eye, d.shape)
    bare = tris[hidden[tris].all(1)]
    seen, front = (
        rays(skin, bare, o, d, 100.0),
        np.minimum(rays(cloth, cloth_tris, o, d, 100.0), rays(skin, tris[~hidden[tris].all(1)], o, d, 100.0)),
    )
    z, miss = skin[hidden][:, 2], ~np.isfinite(out)
    bands = np.arange(np.floor(z.min() * 10) / 10, z.max(), 0.1)
    gaps = {
        f"{b:.1f} m": round(100 * float(miss[(z >= b) & (z < b + 0.1)].mean()), 1)
        for b in bands
        if miss[(z >= b) & (z < b + 0.1)].any()
    }
    return {"uncovered_pct_by_height": gaps, "points_that_must_be_covered": int(hidden.sum()), "covered_pct": round(100 * float(np.isfinite(out).mean()), 3),
            "bare_pixels": int((seen < front).sum()), "pixels": w * h}  # fmt: skip


def main() -> int:
    global _ray
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("png")
    ap.add_argument("--collider", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seconds", type=float, default=2.5)
    ap.add_argument("--resolution", type=float, default=0.02)
    ap.add_argument("--solver", default="auto", help="cloth solver: auto, unified, vbd or zozo")
    ap.add_argument("--no-look", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--keep", default="", help="also write the draped cloth's points here (.npz), to look into a gap")
    ap.add_argument("--size", type=int, nargs=2, default=(1080, 1920))
    ap.add_argument("--spp", type=int, default=256)
    a = ap.parse_args()
    if not a.png.lower().endswith(".png"):
        ap.error("the second argument is the picture to write, a .png")

    from splatchar.package import read_character

    from orrunfx.character.import_body import read_body, upright
    from orrunfx.core.commands import Engine
    from orrunfx.render import orrun
    from orrunfx.scene.scene import MeshCollider

    _ray = _kernel()
    os.environ["ORRUNFX_CHARACTER_DIR"] = tempfile.mkdtemp(prefix="clothed-")
    t0, e = time.time(), Engine()
    e.set_settings(device=a.device, cloth_backend=a.solver)
    made = e.import_body(a.mesh, name="model", tier="far", look=not a.no_look)
    ch = read_character(made["package"])
    skin = np.asarray(ch.body.points, np.float64)
    tris = np.asarray(ch.body.face_indices, np.int64).reshape(-1, 3)
    p, t = skin, tris
    if a.collider:
        p, t = read_body(a.collider)
        p = upright(p, t)[0]
    e.scene.add(
        MeshCollider("model_body", points=[tuple(map(float, x)) for x in p], triangles=[tuple(map(int, x)) for x in t])
    )
    print("imported", round(time.time() - t0, 1), "s", file=sys.stderr, flush=True)
    r = e.dress(outfit={"name": "outfit", "character": "model_body", "resolution": a.resolution, "pieces": [
        {"kind": "pants", "material": "denim", "length": "ankle", "rise": "high", "fit": "regular"},
        {"kind": "top", "material": "cotton", "length": "hip", "sleeves": "long", "neckline": "round", "fit": "regular"},
    ]})  # fmt: skip
    print("dressed", r["garments"], r["notes"], file=sys.stderr, flush=True)
    e.build()
    print("cloth solver", type(e.sim.solvers["cloth"]).__name__, file=sys.stderr, flush=True)
    for i in range(round(a.seconds * e.scene.settings.fps)):
        e.step(1)
        if i % 10 == 0:
            print("frame", i + 1, round(time.time() - t0, 1), "s", file=sys.stderr, flush=True)
    print("draped", round(time.time() - t0, 1), "s", file=sys.stderr, flush=True)

    shot = orrun.shot_from_engine(e)
    skin = np.asarray(shot.snap.characters["model"]["mesh"]["points"], np.float64)
    parts, faces, n = [], [], 0
    for c in shot.snap.cloth.values():
        parts.append(np.asarray(c["points"], np.float64))
        faces.append(np.asarray(c["triangles"], np.int64) + n)
        n += len(parts[-1])
    cloth, cloth_tris = np.concatenate(parts), np.concatenate(faces)
    if a.keep:
        np.savez(
            a.keep,
            **{f"{k}_{x}": np.asarray(c[x]) for k, c in shot.snap.cloth.items() for x in ("points", "triangles")},
        )
    names = np.array(ch.skeleton.joints)
    ji, jw = np.asarray(ch.body.joint_indices), np.asarray(ch.body.joint_weights)
    main_joint = names[ji.reshape(len(skin), -1)[np.arange(len(skin)), jw.reshape(len(skin), -1).argmax(1)]]
    world = {k: ch.skeleton.bind[i][:3, 3] for i, k in enumerate(names)}
    lo, hi = world["l_foot"][2] + 0.10, world["l_uparm"][2] - 0.02
    hidden = np.array([any(k in j for k in COVERED) for j in main_joint]) & (skin[:, 2] > lo) & (skin[:, 2] < hi)
    lo3, hi3 = skin.min(0), skin.max(0)
    w, h = a.size
    c, fov = 0.5 * (lo3 + hi3), np.radians(24.0)
    d = np.array([0.35, -1.0, 0.06]) / np.linalg.norm([0.35, -1.0, 0.06])
    dist = max((hi3[2] - lo3[2]), (hi3[0] - lo3[0]) * h / w) * 0.56 / np.tan(fov / 2)
    cam = orrun.ShotCamera(tuple(c + d * dist), tuple(c), (0.0, 0.0, 1.0), float(fov))
    report = {"look": made.get("look", {}).get("notes"), "z_range": [round(float(lo), 3), round(float(hi), 3)],
              "finite": bool(np.isfinite(cloth).all()), **coverage(skin, tris, hidden, cloth, cloth_tris, cam)}  # fmt: skip
    report["ok"] = report["finite"] and report["bare_pixels"] == 0 and report["covered_pct"] >= 99.5
    if report["ok"] and not a.check_only:
        shot.camera = cam
        shot.hidden = {*shot.hidden, *(b.name for b in e.scene.animated_boxes), "model_body"}
        scene, notes = orrun.build_scene(shot, w, h)
        report["render"] = {
            **orrun.render_scene(scene, orrun.Settings(width=w, height=h, spp=a.spp), png=a.png),
            "scene_notes": notes,
        }
    report["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(report, indent=1, default=str))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
