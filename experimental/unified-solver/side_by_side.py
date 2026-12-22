# SPDX-License-Identifier: GPL-3.0-or-later
"""Unified cloth solver vs ZOZO and VBD, side by side (docs/plans/unified-solid-solver.md B1/B2).

Runs on the 4090 (slang-render.yml cmd=experimental/unified-solver/side_by_side.py target=obelisk gpu=4090 app=true).
Cases: the cloth gate's tunic (sewn onto the swaying torso, straps and buckles left out), a drape on a sphere, two
layers dropped on a box. For each backend: ms per frame (after the first frame), body penetrations (> 1 mm inside
a collider), cloth-cloth crossings (an edge through a non-adjacent triangle) at the end, and the mean distance of
the final shape to ZOZO's. Writes slang-out/unified_side_by_side.json and prints a table.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from orrunfx.solid.checks import crossings  # noqa: E402

FRAMES = int(os.environ.get("FRAMES", "48"))
SNAP = 6  # frames between the snapshots the distance to ZOZO is averaged over
CASE_LIMIT = float(os.environ.get("CASE_LIMIT", "900"))  # seconds per case and backend, build included
DEVICE = os.environ.get("DEVICE", "cuda:0")
OUT = Path("slang-out")


def tunic_scene():
    from orrunfx.scene.presets import cloth_gate

    s = cloth_gate(resolution=0.03, device=DEVICE, motion=True)
    s.straps.clear()
    s.hardware.clear()
    s.attachments[:] = [a for a in s.attachments if a.object == "tunic"]
    return s


def sphere_mesh(r=0.25, n=24, c=(0.0, 0.0, 0.6)):
    u, v = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing="ij")
    p = np.stack([np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)], -1).reshape(-1, 3) * r + c
    tris = []
    m = 2 * n
    for i in range(n - 1):
        for j in range(m):
            a, b, cc, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
            tris += [(a, b, cc), (a, cc, d)]
    return p, np.array(tris)


def drape_scene():
    from orrunfx.scene.scene import Garment, MeshCollider, Panel, Scene, Settings

    p, t = sphere_mesh()
    s = Scene(settings=Settings(device=DEVICE))
    s.mesh_colliders.append(MeshCollider("ball", points=p.tolist(), triangles=t.tolist()))
    s.garments.append(Garment("sheet", [Panel("p", [(0, 0), (0.8, 0), (0.8, 0.8), (0, 0.8)], position=(-0.4, -0.4, 0.95))],
                              resolution=0.02, sew_time=0.0))
    return s


def layers_scene():
    from orrunfx.scene.scene import Garment, Panel, Scene, Settings

    s = Scene(settings=Settings(device=DEVICE))
    for k, z in enumerate((0.3, 0.33)):
        s.garments.append(Garment(f"layer{k}", [Panel("p", [(0, 0), (0.6, 0), (0.6, 0.6), (0, 0.6)],
                                                       position=(-0.3 + 0.05 * k, -0.3, z))], resolution=0.025,
                                  sew_time=0.0))
    # sew_time 0 on seamless sheets: ZOZO holds gravity off for a garment's sew_time even with no seams, VBD and the
    # unified solver only when there are seams, so at the default 0.5 s ZOZO fell half a second late
    # no ``layer``: layers are for dressing a body (stack_layers pushes them out from the garments' axis), and on two
    # flat sheets that push laid one into the other (ZOZO refused the start: 28297 triangle overlaps)
    return s


CASES = {"tunic": tunic_scene, "drape": drape_scene, "layers": layers_scene}


def penetrations(sim, x: np.ndarray) -> int:
    """Cloth points more than 1 mm inside a box collider (animated boxes at the end) or a mesh collider."""
    n = 0
    sc = sim.scene
    from scipy.spatial.transform import Rotation

    from orrunfx.solvers.animated import sample

    for b in sc.animated_boxes:  # the box where it is now (keys interpolated), not at its first key
        p, q = sample(b, sim.time)
        R = Rotation.from_quat(q).as_matrix()
        loc = (x - p) @ R
        inside = np.all(np.abs(loc) < np.asarray(b.half_extents) - 1e-3, axis=1)
        n += int(inside.sum())
    for mc in sc.mesh_colliders:
        p = np.asarray(mc.points)
        c = p.mean(0)
        r = np.linalg.norm(p - c, axis=1).mean()
        n += int((np.linalg.norm(x - c, axis=1) < r - 1e-3).sum())
    return n


MATCHED = os.environ.get("SBS_MATCHED", "1") == "1"


def matched_physics(on: bool) -> None:
    """ZOZO has no material damping and no air drag; with MATCHED our solvers run without them too, so the distance
    measures the solvers and not those two extras (2026-12-21 runs 50776279372/50790599557: drape 62 -> 29 mm against
    a 27.5 mm ZOZO chaos floor). Shipped defaults keep both: real cloth has them."""
    import dataclasses

    from orrunfx.cloth import materials
    from orrunfx.solvers import cloth_unified, cloth_vbd

    base = matched_physics.__dict__.setdefault("base", dict(materials.SHEETS))
    materials.SHEETS.update({k: dataclasses.replace(m, damping=0.0) if on else m for k, m in base.items()})
    for cls in (cloth_vbd.ClothSolver, cloth_unified.UnifiedClothSolver):
        init = cls.__dict__["__init__"]
        orig = getattr(init, "orig", init)

        def wrapped(self, *a, _orig=orig, **k):
            _orig(self, *a, **({**k, "air_drag": 0.0} if on else k))

        wrapped.orig = orig
        cls.__init__ = wrapped


def run(case: str, backend: str, nudge: float = 0.0) -> dict:
    """``nudge`` moves every panel that far in x first: ZOZO against a nudged ZOZO is the chaos floor (a swinging
    garment amplifies a 0.1 mm start difference to about a centimetre), the scale for the other solvers' distance."""
    from orrunfx.core.simulation import Simulation

    matched_physics(MATCHED and backend != "zozo")
    s = CASES[case]()
    for g in s.garments:
        g.pin = backend
        for pn in g.panels:
            pn.position = (pn.position[0] + nudge, *pn.position[1:])
    t0 = time.time()
    sim = Simulation(s)
    build = time.time() - t0
    c = sim.solvers["cloth"]
    names = [g.name for g in s.garments]
    snaps = []  # positions every SNAP frames from frame 12 (after the sewing settles)
    times = []
    for f in range(FRAMES):
        t = time.time()
        sim.step(1)
        times.append(time.time() - t)
        if f + 1 >= 12 and (f + 1) % SNAP == 0:
            snaps.append(np.concatenate([c.positions(n) for n in names]))
        if f % 8 == 0 or f == FRAMES - 1:
            print(f"  {case} {backend}: frame {f + 1}/{FRAMES} {1000 * times[-1]:.0f} ms", flush=True)
        if time.time() - t0 > CASE_LIMIT:  # a backend that slow (or stuck on a lost device) is cut, not waited on
            print(f"  {case} {backend}: cut after {f + 1} frames ({CASE_LIMIT:.0f} s limit)", flush=True)
            break
    x = np.concatenate([c.positions(n) for n in names])
    offs = np.cumsum([0] + [len(c.positions(n)) for n in names])
    tris = np.concatenate([np.asarray(c.triangles(n)) + offs[i] for i, n in enumerate(names)])
    out = {"case": case, "backend": backend, "solver": type(getattr(c, "parts", {}).get(backend, c)).__name__,
           "build_s": round(build, 2), "frames": len(times),
           "ms_per_frame": round(1000 * float(np.median(times[1:] or times)), 1),
           "penetrations": penetrations(sim, x), "crossings": crossings(x, tris), "nan": int(np.isnan(x).sum()),
           "x": x, "snaps": snaps}
    sim.close() if hasattr(sim, "close") else None
    return out


def main() -> int:
    from orrunfx.solvers import cloth_zozo

    OUT.mkdir(exist_ok=True)
    # installed even for a subset without ZOZO: the runner's Warp and Newton come with it
    if not cloth_zozo.available()[0]:  # the runner has none set up: install our release next to the checkout
        try:
            import subprocess
            import tomllib

            # ZOZO's own Python needs (pyproject extra "zozo"), as the ZOZO CI jobs install them
            extra = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"][
                "optional-dependencies"]["zozo"]
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *extra], check=False)
            root = cloth_zozo.install(str(Path("zozo-install").resolve()))
            os.environ["ORRUNFX_ZOZO_ROOT"] = root
            import importlib

            cloth_zozo = importlib.reload(cloth_zozo)
        except Exception as exc:  # noqa: BLE001 - compare without it and say why
            print("zozo install failed:", exc, flush=True)
    backends = ["unified", "vbd"] + (["zozo"] if cloth_zozo.available()[0] else [])
    if os.environ.get("SBS_BACKENDS"):  # a subset, e.g. a timing re-check of one backend
        backends = [b for b in backends if b in os.environ["SBS_BACKENDS"].split(",")]
    print("backends:", backends, "" if "zozo" in backends else f"(zozo: {cloth_zozo.available()[1]})", flush=True)
    rows = []
    for case in [c for c in CASES if not os.environ.get("SBS_CASES") or c in os.environ["SBS_CASES"].split(",")]:
        res = {}
        for b in backends:
            try:
                res[b] = run(case, b)
            except Exception as exc:  # noqa: BLE001 - report and go on with the next
                res[b] = {"case": case, "backend": b, "error": f"{type(exc).__name__}: {exc}"}
            r = res[b]
            print(case, b, {k: v for k, v in r.items() if k not in ("x", "snaps")}, flush=True)
        if "zozo" in res and "snaps" in res["zozo"]:
            try:
                res["zozo_nudged"] = run(case, "zozo", nudge=1e-4)
                res["zozo_nudged"]["backend"] = "zozo_nudged"
            except Exception as exc:  # noqa: BLE001
                print(case, "zozo_nudged", exc, flush=True)
        ref = res.get("zozo", {}).get("snaps")
        for b, r in res.items():
            if "x" in r:
                k = min(len(r["snaps"]), len(ref)) if ref is not None else 0
                if k and len(ref[0]) == len(r["snaps"][0]):
                    # mean distance over the snapshots, not one frame: a swinging hem's phase at one frame is chaos
                    d = [np.linalg.norm(r["snaps"][i] - ref[i], axis=1).mean() for i in range(k)]
                    r["mean_mm_vs_zozo"] = round(1000 * float(np.mean(d)), 2)
                    r["end_mm_vs_zozo"] = round(1000 * float(d[-1]), 2)
                r.pop("x")
                r.pop("snaps")
            rows.append(r)
        floor = res.get("zozo_nudged", {}).get("mean_mm_vs_zozo")
        for b in ("unified", "vbd"):
            d = res.get(b, {}).get("mean_mm_vs_zozo")
            if d is not None and floor is not None:
                # B1 shape gate: within ZOZO's own chaos (1.5x the nudged-ZOZO distance) or 5 mm, whichever is larger
                res[b]["shape_ok"] = bool(d <= max(5.0, 1.5 * floor))
    sp = {r["case"]: {} for r in rows}
    for r in rows:
        sp[r["case"]][r["backend"]] = r.get("ms_per_frame")
    for case, d in sp.items():
        if d.get("unified") and d.get("vbd"):
            print(f"{case}: unified/vbd frame time {d['unified'] / d['vbd']:.2f}x")
    (OUT / "unified_side_by_side.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
