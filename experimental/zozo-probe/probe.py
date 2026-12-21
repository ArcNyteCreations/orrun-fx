"""ZOZO capability probe (2026-12-21, project files orrun-fx/sims/cloth-lineup/DECISION.md).

Measurement only, nothing here ships. Answers, on the ZOZO build Orrun FX pins:
  rigid    - are ZOZO's own rigid bodies (PDRD) two-way with cloth? A cube dropped on a hammock: the sheet must sag
             more under a heavier cube, and the cube must rest on the sheet, not fall through.
  force    - can outside forces reach a run mid-way? A hanging sheet held at frame H, then a force field (script) or a
             fluid velocity grid (FluidVolume, what our FLIP/gas could feed) is swapped in; compare with a run left alone.
  wardrobe - many garments in ONE scene: N sheets dropped on a sphere, time per frame and peak GPU memory.
  logs     - what the solver reports (any contact-force channel?).
Run: ORRUNFX_ZOZO_ROOT=... python probe.py [cases] [--scale small|full] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from orrunfx.solvers.cloth_zozo import _frontend  # noqa: E402

fe = _frontend()
App = fe.App
SEQ = [0]


def app(name):
    SEQ[0] += 1
    return App.create(f"probe-{name}-{os.getpid()}-{SEQ[0]}")


def ids_by_object(zs_objects, frame0):
    """Map each object's initial vertices to rows of ZOZO's output (it may reorder objects)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(frame0)
    out = {}
    for name, obj in zs_objects.items():
        x = np.asarray(obj.vertex(True), float)
        d, i = tree.query(x)
        out[name] = i
        if float(d.max()) > 1e-5:
            print(f"  warn: {name} vertex match off by {d.max():.2e}")
    return out


def run_fixed(session, frames):
    session.start(blocking=True)
    got = session.get.vertex(frames)
    if got is None:
        raise RuntimeError("no frame: " + " | ".join(session.get.log.stderr()[-5:]))
    return np.asarray(got[0], float)


def log_numbers(session, name):
    try:
        v = session.get.log.numbers(name)
        return [float(b) for _, b in v] if v else []
    except Exception:  # noqa: BLE001
        return []


# ------------------------------------------------------------------ rigid two-way
def hammock(res, cube_density, with_cube=True, frames=40):
    a = app("rigid")
    V, F = a.mesh.square(res=res, ex=[1, 0, 0], ey=[0, 0, 1])
    a.asset.add.tri("sheet", V, F)
    cube = a.mesh.box(0.2, 0.2, 0.2)
    a.asset.add.tri("cube", cube[0], cube[1])
    scene = a.scene.create()
    sheet = scene.add("sheet").at(0, 0, 0)
    sheet.pin(sheet.grab([-1, 0, 0]) + sheet.grab([1, 0, 0]))
    sheet.param.set("strain-limit", 0.05)
    objs = {"sheet": sheet}
    if with_cube:
        c = scene.add("cube").at(0, 0.25, 0).as_pdrd()
        c.param.set("density", cube_density)
        objs["cube"] = c
    built = scene.build()
    s = a.session.create(built)
    s.param.set("dt", 0.01).set("frames", frames).set("fps", 24)
    s = s.build()
    s.start(blocking=True)
    f0 = np.asarray(s.get.vertex(0)[0], float)
    fl = np.asarray(s.get.vertex(frames)[0], float)
    ids = ids_by_object(objs, f0)
    sv = fl[ids["sheet"]]
    centre = sv[np.argmin(np.linalg.norm(np.asarray(sheet.vertex(True))[:, [0, 2]], axis=1))]
    out = {"sheet_centre_y_mm": round(1000 * float(centre[1]), 2), "sheet_min_y_mm": round(1000 * float(sv[:, 1].min()), 2)}
    if with_cube:
        cv = fl[ids["cube"]]
        out["cube_min_y_mm"] = round(1000 * float(cv[:, 1].min()), 2)
        out["cube_centre_y_mm"] = round(1000 * float(cv[:, 1].mean()), 2)
        out["cube_above_sheet_mm"] = round(1000 * float(cv[:, 1].min() - sv[:, 1].min()), 2)
    out["ms_per_frame"] = log_numbers(s, "time-per-frame")[-5:]
    return out


def case_rigid(scale):
    res = 24 if scale == "small" else 64
    r = {"none": hammock(res, 0, with_cube=False), "light": hammock(res, 100.0), "heavy": hammock(res, 2000.0)}
    sag_light = r["none"]["sheet_centre_y_mm"] - r["light"]["sheet_centre_y_mm"]
    sag_heavy = r["none"]["sheet_centre_y_mm"] - r["heavy"]["sheet_centre_y_mm"]
    r["verdict"] = {
        "extra_sag_light_mm": round(sag_light, 2), "extra_sag_heavy_mm": round(sag_heavy, 2),
        "two_way": bool(sag_heavy > sag_light + 2.0 and r["heavy"]["cube_above_sheet_mm"] > -5.0),
    }
    return r


# ------------------------------------------------------------------ outside forces mid-run
def hanging(res, kind, hold=12, after=12):
    a = app("force")
    V, F = a.mesh.square(res=res, ex=[1, 0, 0], ey=[0, 1, 0])
    a.asset.add.tri("sheet", V, F)
    scene = a.scene.create()
    sheet = scene.add("sheet").at(0, 0, 0)
    sheet.pin(sheet.grab([0, 1, 0]))
    built = scene.build()
    s = a.session.create(built)
    s.param.set("dt", 0.01).set("frames", hold + after).set("fps", 24)
    s = s.build()
    s.run_until_frame(hold)
    t_hold = hold / 24.0
    if kind == "script":
        scene.force_field.clear().script("def eval(x, y, z, t):\n    return (0.0, 0.0, 6.0)\n")
        s.update_force_field(scene.force_field)
    elif kind == "fluid":
        n = 8
        u = np.zeros((n, n, n, 3))
        u[..., 2] = 4.0  # 4 m/s air along +z through a 3 m box around the sheet
        vol = fe.FluidVolume([u], cell=3.0 / n, corner=(-1.5, -2.0, -1.5), start=t_hold)
        scene.force_field.clear().add("fluid", fluid=vol, strength=5.0, flow=1.0)
        s.update_force_field(scene.force_field)
    s.step_frame(after)
    held_ok = s.held_frame()
    xs = np.asarray(s.get.vertex(hold + after)[0], float)
    xh = np.asarray(s.get.vertex(hold)[0], float)
    try:
        s.release(blocking=True)
    except Exception:  # noqa: BLE001
        pass
    return {"mean_z_at_hold_mm": round(1000 * float(xh[:, 2].mean()), 2),
            "mean_z_end_mm": round(1000 * float(xs[:, 2].mean()), 2), "held_frame_after_step": held_ok}


def case_force(scale):
    res = 16 if scale == "small" else 48
    r = {}
    for kind in ("none", "script", "fluid"):
        try:
            r[kind] = hanging(res, kind)
        except Exception as e:  # noqa: BLE001
            r[kind] = {"error": f"{type(e).__name__}: {e}"[:400], "trace": traceback.format_exc()[-1500:]}
    base = r["none"].get("mean_z_end_mm")
    r["verdict"] = {k: (None if base is None or "error" in r[k] else round(r[k]["mean_z_end_mm"] - base, 2))
                    for k in ("script", "fluid")}
    return r


# ------------------------------------------------------------------ many garments in one scene
class GpuPeak:
    def __init__(self):
        self.peak, self.base, self._stop = 0, None, False

    def _q(self):
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10).stdout.split()
            return int(o[0])
        except Exception:  # noqa: BLE001
            return None

    def __enter__(self):
        self.base = self._q()
        def loop():
            while not self._stop:
                v = self._q()
                if v is not None:
                    self.peak = max(self.peak, v)
                time.sleep(0.5)
        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self.t.join(timeout=5)


def wardrobe(n, res, frames):
    a = app("wardrobe")
    V, F = a.mesh.square(res=res, ex=[1, 0, 0], ey=[0, 0, 1])
    a.asset.add.tri("sheet", V, F)
    B, BF = a.mesh.icosphere(r=0.5, subdiv_count=4)
    a.asset.add.tri("body", B, BF)
    scene = a.scene.create()
    scene.add("body").at(0, 0, 0).pin()
    for i in range(n):
        sh = scene.add("sheet").at(0, 0.56 + 0.012 * i, 0).rotate(7.0 * i, "y")
        sh.param.set("strain-limit", 0.05)
    built = scene.build()
    s = a.session.create(built)
    s.param.set("dt", 0.01).set("frames", frames).set("fps", 24)
    s = s.build()
    t0 = time.time()
    with GpuPeak() as g:
        s.start(blocking=True)
    wall = time.time() - t0
    ok = s.get.vertex(frames) is not None
    tpf = log_numbers(s, "time-per-frame")
    return {"garments": n, "verts_per_garment": int(len(V)), "total_verts": int(n * len(V) + len(B)), "frames": frames,
            "finished": bool(ok), "wall_s": round(wall, 1), "ms_per_frame_median": (round(float(np.median(tpf)), 1) if tpf else None),
            "gpu_mem_base_mb": g.base, "gpu_mem_peak_mb": g.peak or None,
            "log_names": (s.get.log.names() if hasattr(s.get.log, "names") else None)}


def case_wardrobe(scale):
    if scale == "small":
        return {"n2": wardrobe(2, 12, 6)}
    return {"n1": wardrobe(1, 64, 48), "n20": wardrobe(20, 64, 48)}


# ------------------------------------------------------------------ tight strap on soft tissue
def strap_on_flesh(young, frames=36, res=48):
    """A soft slab (flesh, 30 x 10 x 20 cm, bottom face pinned like a ribcage) and a strap across its top whose pinned
    ends move 12 cm down. Dent = how far the slab top under the strap sinks; bulge = slab top away from it."""
    a = app("tissue")
    tet = a.mesh.box(0.3, 0.1, 0.2).tetrahedralize(edge_length_fac=0.06)
    a.asset.add.tet("flesh", *tet)
    S, SF = a.mesh.rectangle(res_x=res, width=0.6, height=0.04, ex=[1, 0, 0], ey=[0, 0, 1])
    a.asset.add.tri("strap", S, SF)
    scene = a.scene.create()
    flesh = scene.add("flesh").at(0, 0, 0)
    xv = np.asarray(flesh.vertex(False))
    bottom = [int(i) for i in np.where(xv[:, 1] < xv[:, 1].min() + 1e-4)[0]]
    flesh.pin(bottom)
    flesh.param.set("model", "snhk").set("young-mod", young).set("poiss-rat", 0.45)
    top0 = float(xv[:, 1].max())
    strap = scene.add("strap").at(0, top0 + 0.008, 0)
    ends = strap.grab([-1, 0, 0]) + strap.grab([1, 0, 0])
    strap.pin(ends).move_by([0, -0.12, 0], t_start=0.0, t_end=1.0)
    objs = {"flesh": flesh, "strap": strap}
    s = a.session.create(scene.build())
    s.param.set("dt", 0.01).set("frames", frames).set("fps", 24).set("gravity", [0.0, 0.0, 0.0])
    s = s.build()
    s.start(blocking=True)
    f0 = np.asarray(s.get.vertex(0)[0], float)
    fl = np.asarray(s.get.vertex(frames)[0], float)
    ids = ids_by_object(objs, f0)
    fv, sv, x0 = fl[ids["flesh"]], fl[ids["strap"]], f0[ids["flesh"]]
    topmask = x0[:, 1] > top0 - 1e-4
    under = topmask & (np.abs(x0[:, 0]) < 0.04) & (np.abs(x0[:, 2]) < 0.015)
    away = topmask & (np.abs(x0[:, 0]) < 0.04) & (np.abs(x0[:, 2]) > 0.06)
    sc = sv[np.abs(sv[:, 0]) < 0.02]
    return {"young_per_density": young, "flesh_verts": int(len(xv)),
            "dent_under_strap_mm": round(1000 * float(top0 - fv[under, 1].mean()), 2) if under.any() else None,
            "top_away_from_strap_mm": round(1000 * float(fv[away, 1].mean() - top0), 2) if away.any() else None,
            "strap_centre_above_top0_mm": round(1000 * float(sc[:, 1].mean() - top0), 2),
            "strap_centre_z_spread_mm": round(1000 * float(np.ptp(sc[:, 2])), 2)}


def case_tissue(scale):
    r = {}
    for y in (3.0, 30.0, 300.0):
        try:
            r[f"E{y:g}"] = strap_on_flesh(y, res=48 if scale == "small" else 96)
        except Exception as e:  # noqa: BLE001
            r[f"E{y:g}"] = {"error": f"{type(e).__name__}: {e}"[:400], "trace": traceback.format_exc()[-1500:]}
    return r


def case_busy(scale):
    return {"busy_now": bool(App.busy()), "worker_scoped_env": [k for k in os.environ if "PPF" in k or "WORKER" in k]}


CASES = {"rigid": case_rigid, "force": case_force, "wardrobe": case_wardrobe, "busy": case_busy, "tissue": case_tissue}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cases", nargs="*", default=list(CASES))
    p.add_argument("--scale", default="full", choices=["small", "full"])
    p.add_argument("--out", default="zozo-probe-out")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for c in a.cases:
        t = time.time()
        try:
            res[c] = CASES[c](a.scale)
        except Exception as e:  # noqa: BLE001
            res[c] = {"error": f"{type(e).__name__}: {e}"[:600], "trace": traceback.format_exc()[-2500:]}
        res[c]["_seconds"] = round(time.time() - t, 1)
        print(c, json.dumps(res[c], default=str)[:3000], flush=True)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
