# SPDX-License-Identifier: GPL-3.0-or-later
"""One head-to-head case on one backend; appends a JSON line to --out.

    python bench.py CASE --backend vbd|nedo [--seed N] [--repeat] --out results.jsonl
    (NEDO_ITERS / NEDO_STRIDE / NEDO_ROOT pick NeDO's iterations, steps a frame and code)

Cases: cantilever1, cantilever10, cantilever100 (leather strip vs the elastica), tunic (cloth gate tunic without its
straps and buckles: sewn, then the torso sways and turns), layers / layers_fast (linen tunic under a wool cloak on the
outfit mannequin, sway motion, fast = the sway played 3x faster), hood1 (hood over hair one way), hood2 (two way,
hair pushes back: lagged surface forces + hair volume shell), buckles (the full cloth gate, to record what NeDO
refuses)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import warp as wp  # noqa: E402

import measures  # noqa: E402
import nedo_cloth  # noqa: E402


def _sync():
    wp.synchronize()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _hair_tests():
    spec = importlib.util.spec_from_file_location("hair_tests", REPO / "tests" / "hair" / "test_hair_cloth.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cloth_mesh(cloth):
    """All garments and straps as one mesh, with each vertex's object index."""
    pts, vel, tri, _ = cloth.surface()
    obj = []
    for i, (name, o) in enumerate(cloth.objects.items()):
        if o.get("kind") in ("garment", "strap") and not name.startswith("__"):
            obj.append(np.full(o["count"], i))
    return pts, vel, tri, np.concatenate(obj) if obj else np.zeros(0)


def _body(cloth):
    if not hasattr(cloth, "_body_local"):
        nedo_cloth.NedoClothSolver._body_shapes(cloth)
    pts = nedo_cloth.NedoClothSolver._body_world_host(cloth)
    return pts, cloth._body_tris[cloth._body_closed]


def frame_metrics(cloth, device) -> dict:
    pts, vel, tri, obj = _cloth_mesh(cloth)
    out = {"finite": bool(np.isfinite(pts).all() and np.isfinite(vel).all())}
    if not out["finite"]:
        return out
    out["max_speed"] = float(np.linalg.norm(vel, axis=1).max())
    out.update({f"isect_{k}": v for k, v in measures.intersections(pts, tri, obj, device).items()})
    bp, bt = _body(cloth)
    out.update({f"body_{k}": v for k, v in measures.body_depth(pts, bp, bt, device).items()})
    out["stretch"] = {n: cloth.max_stretch(n) for n, o in cloth.objects.items()
                      if o.get("kind") in ("garment", "strap") and not n.startswith("__")}
    out["seam_gap"] = {n: cloth.seam_gap(n) for n, o in cloth.objects.items() if o.get("kind") == "garment"}
    return out


def run_frames(sim, frames, cloth, device, every=24, on_frame=None):
    """Step ``frames`` frames timing each; metrics every ``every`` frames and at the end."""
    times, track = [], []
    frames = min(frames, int(os.environ.get("BENCH_MAX_FRAMES", frames)))  # smoke runs
    for f in range(frames):
        _sync()
        t0 = time.perf_counter()
        sim.step(1)
        _sync()
        times.append(time.perf_counter() - t0)
        if on_frame:
            on_frame(f)
        bad = sim.unstable_solvers() if hasattr(sim, "unstable_solvers") else []
        x = cloth.positions()
        if bad or not np.isfinite(x).all():
            return times, track, f"NaN at frame {f + 1}"
        if (f + 1) % every == 0 or f + 1 == frames:
            m = frame_metrics(cloth, device)
            m["frame"] = f + 1
            track.append(m)
            if m.get("max_speed", 0) > 50.0:
                return times, track, f"exploded (speed {m['max_speed']:.0f} m/s) at frame {f + 1}"
    return times, track, None


def _timing(times, sewing_frames=0):
    t = np.array(times[max(sewing_frames, 2):]) * 1000 if len(times) > max(sewing_frames, 2) else np.array(times) * 1000
    return {"frame_ms_median": float(np.median(t)), "frame_ms_p90": float(np.percentile(t, 90)),
            "frames": len(times), "total_s": float(np.sum(times))}


# -- cases ---------------------------------------------------------------------------------------------------
def _elastica(w, ei, length, n=400, it=4000):
    s = np.linspace(0, length, n)
    ds = s[1] - s[0]
    th = np.zeros(n)
    for _ in range(it):
        x = np.concatenate([[0], np.cumsum(np.cos(th[:-1]) * ds)])
        m = np.array([np.sum(w * ds * (x[i:] - x[i])) for i in range(n)])
        th = 0.9 * th + 0.1 * np.concatenate([[0], np.cumsum(m[:-1] / ei * ds)])
    return -float(np.sum(np.sin(th[:-1]) * ds))


def case_cantilever(factor, device, args):
    from orrunfx.cloth import materials as mats
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import Attachment, Scene, Settings, Strap

    leather = mats.sheet("leather")
    mats.SHEETS["leather_test"] = replace(leather, name="leather_test", bend=leather.bend * factor)
    s = Scene(settings=Settings(device=device, repeatable=args.repeat))
    s.settings.cloth_backend = "vbd"
    s.straps.append(Strap("s", (0.0, 0.0, 1.0), (0.095, 0.0, 1.0), width=0.025, material="leather_test",
                          resolution=0.00625))  # fmt: skip
    s.attachments.append(Attachment("s", "start", "world", length=0.02))
    sim = Simulation(s)
    cloth = sim.solvers["cloth"]
    v = cloth.objects["s"]["rest_uv"][:, 1]
    tip = np.isclose(v, v.max())
    drops = []

    def on_frame(f):
        if f >= 72:
            drops.append(float(cloth.positions("s")[tip, 2].mean() - 1.0))

    times, track, fail = run_frames(sim, 96, cloth, device, on_frame=on_frame)
    m = mats.sheet("leather")
    expect = _elastica(m.areal_density * 9.81 * 0.025, m.bend * factor * 0.025, 0.075)
    got = float(np.mean(drops)) if drops else float("nan")
    res = {"tip_drop_mm": got * 1000, "elastica_mm": expect * 1000,
           "rel_error": abs(got - expect) / abs(expect) if drops else None,
           "gate_pass": bool(drops and abs(got - expect) <= max(0.15 * abs(expect), 1e-3))}
    return sim, times, track, fail, res, 0


def _strip_hardware(scene):
    names = {h.name for h in scene.hardware}
    scene.hardware = []
    straps = {s.name for s in scene.straps}
    scene.straps = []
    scene.attachments = [a for a in scene.attachments if a.object not in straps and a.target not in names]


def case_tunic(device, args, full=False):
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.presets import cloth_gate

    s = cloth_gate(device=device)
    s.settings.repeatable = args.repeat
    s.settings.cloth_backend = "vbd"
    if not full:
        _strip_hardware(s)
    sim = Simulation(s)
    cloth = sim.solvers["cloth"]
    sew = int(np.ceil(cloth.sew_time * 24))
    times, track, fail = run_frames(sim, 120, cloth, device)
    return sim, times, track, fail, {"sew_frames": sew}, sew


def case_layers(device, args, fast=False):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene(device=device)
    e.set_settings(cloth_backend="vbd")
    e.dress(description="a knee-length linen tunic with long sleeves and a wool cloak", name="kestrel", motion="sway",
            resolution=0.035)
    if fast:
        for b in e.scene.animated_boxes:
            if len(b.keys) > 2:
                t0 = b.keys[1].time
                b.keys = [k if k.time <= t0 else replace(k, time=t0 + (k.time - t0) / 3.0) for k in b.keys]
        e._invalidate()
    e.scene.settings.repeatable = args.repeat
    sim = e._ensure_sim()
    cloth = sim.solvers["cloth"]
    sew = int(np.ceil(cloth.sew_time * 24))
    times, track, fail = run_frames(sim, int(3.5 * 24), cloth, device)
    return sim, times, track, fail, {"sew_frames": sew, "objects": list(cloth.objects)}, sew


def case_hood(device, args, two_way):
    T = _hair_tests()
    e = T._hood(True, "lagged", 600.0) if two_way else T._hood(True)
    e.scene.settings.device = device
    e.scene.settings.repeatable = args.repeat
    e._invalidate()
    sim = e._ensure_sim()
    cloth = sim.solvers["cloth"]

    def on_frame(f):
        if f == 0 and args.seed:
            s = sim.solvers["hair"].solvers["mane"]
            X = s.x.numpy()
            s.x.assign(X + np.random.default_rng(args.seed).normal(0.0, 1e-7, X.shape).astype(np.float32))

    times, track, fail = run_frames(sim, 20, cloth, device, every=10, on_frame=on_frame)
    res = {}
    if not fail:
        through = T._through(e)
        limit = 0.01 if two_way else 0.05
        res = {"through": through, "limit": limit, "gate_pass": bool(through < limit),
               "max_surface_speed": float(np.abs(cloth.surface()[1]).max())}
        if two_way:
            res["gate_pass"] = res["gate_pass"] and res["max_surface_speed"] < 5.0
    return sim, times, track, fail, res, 0


CASES = {
    "cantilever1": lambda d, a: case_cantilever(1.0, d, a),
    "cantilever10": lambda d, a: case_cantilever(10.0, d, a),
    "cantilever100": lambda d, a: case_cantilever(100.0, d, a),
    "tunic": lambda d, a: case_tunic(d, a),
    "buckles": lambda d, a: case_tunic(d, a, full=True),
    "layers": lambda d, a: case_layers(d, a),
    "layers_fast": lambda d, a: case_layers(d, a, fast=True),
    "hood1": lambda d, a: case_hood(d, a, False),
    "hood2": lambda d, a: case_hood(d, a, True),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--backend", choices=("vbd", "nedo"), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", action="store_true", help="repeatable mode (VBD deterministic kernels)")
    ap.add_argument("--save", default=None, help="save final cloth positions (.npy) here")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    nedo_cloth.install(a.backend)
    row = {"case": a.case, "backend": a.backend, "seed": a.seed, "repeat": a.repeat,
           "nedo_iters": int(os.environ.get("NEDO_ITERS", "15")) if a.backend == "nedo" else None,
           "nedo_stride": int(os.environ.get("NEDO_STRIDE", "4")) if a.backend == "nedo" else None}
    t0 = time.perf_counter()
    try:
        sim, times, track, fail, res, sew = CASES[a.case](a.device, a)
        cloth = sim.solvers["cloth"]
        row.update(res)
        row["status"] = "failed" if fail else "ok"
        row["failure"] = fail
        row["timing"] = _timing(times, sew)
        row["track"] = track
        row["final"] = track[-1] if track else None
        row["vertices"] = int(cloth.model.particle_count)
        row["triangles"] = int(cloth.model.tri_count)
        if a.backend == "nedo":
            row["nedo"] = cloth.stats().get("nedo")
        if a.save:
            np.save(a.save, cloth.positions())
    except nedo_cloth.BackendUnavailable as ex:
        row["status"] = "unsupported"
        row["failure"] = str(ex)
    except Exception as ex:  # a crash is a result too
        row["status"] = "error"
        row["failure"] = f"{type(ex).__name__}: {ex}"
        row["traceback"] = traceback.format_exc()[-3000:]
    row["wall_s"] = time.perf_counter() - t0
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k not in ("track", "traceback")}))


if __name__ == "__main__":
    main()
