# SPDX-License-Identifier: GPL-3.0-or-later
"""Upper-arm test run (docs/plans/flesh-arm-test.md): slang-render cmd=experimental/flesh-arm/run_arm.py, or here.

FLESH_CASES picks cases (bend, relaxed, swing, reference), FLESH_MESH the grid, FLESH_SUB / FLESH_NEWTON / FLESH_CG the
effort. Prints FLESH <json> lines and writes the states to slang-out/flesh-<case>.npz."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from arm import FPS, Arm, smooth  # noqa: E402

from orrunfx.solid.core import SolidCore  # noqa: E402

ENV = os.environ.get
OUT = Path(ENV("FLESH_OUT", str(HERE.parents[1] / "slang-out")))
FULL = np.radians(110.0)
PARTS = 4  # calls per frame; the substeps are shared between them


def say(**k):
    print("FLESH " + json.dumps(k), flush=True)


def play(arm, pose, act, frames, sub, newton, cg, watch=(), bone=None):
    """pose(t) -> node positions as the bones carry them, act(t) -> activation; t in frames. bone(t) -> points of a bone
    surface tissue slides on (triangles arm.bone_tris)."""
    c = SolidCore(arm.m)
    c.newton_steps, c.cg_iterations = newton, cg
    c.carry, c.cmesh_mu = True, 0.0
    c.rest_min = float(ENV("FLESH_REST_MIN", "0.02"))
    c.redetect = ENV("FLESH_REDETECT", "0") == "1"
    c.contact_k = float(ENV("FLESH_CONTACT_K", "1000"))  # [N/m]
    prev, ms, keep, gpu = pose(0), [], {}, []
    for f in range(frames):
        t = time.perf_counter()
        for a in range(PARTS):  # bones move in a straight line within one call, so a frame is cut into smooth pieces
            nxt = pose(f + (a + 1) / PARTS)
            c.set_activation(arm.activation(act(f + (a + 0.5) / PARTS)))
            c.set_kinematic(prev, nxt)
            if bone is not None:  # stands still within a call, so take it from the middle of the motion
                p, q = bone(f + a / PARTS), bone(f + (a + 1) / PARTS)
                c.set_collider_mesh(0.5 * (p + q), arm.bone_tris if f + a == 0 else None, (q - p) * FPS * PARTS)
            c.step(1 / FPS / PARTS, sub // PARTS)
            prev = nxt
        x = c.positions()
        ms.append(1e3 * (time.perf_counter() - t))
        rec = next(iter(c._recs.values()), None)
        if rec is not None:
            gpu.append(PARTS * rec.gpu_ms())
        if not np.isfinite(x).all():
            say(error="not finite", frame=f)
            break
        if ENV("FLESH_TRACE"):
            J = arm.J(x)
            say(frame=f + 1, ms=round(ms[-1]), inside_out=int((J <= 0).sum()), J=[round(float(J.min()), 2), round(float(J.max()), 2)], off_mm=round(1e3 * float(np.linalg.norm(x - nxt, axis=1).max()), 1))
        if f + 1 in watch:
            keep[f + 1] = x.astype(np.float64)
    c.close()
    return x.astype(np.float64), keep, {"ms_frame": round(float(np.median(ms[2:] or ms)), 1), "gpu_ms_frame": round(float(np.median(gpu)), 1) if gpu else None}


def run(mesh="arm-5.npz", cases="bend,relaxed,swing", pull=1.5e5, tag=""):
    mesh = ENV("FLESH_MESH", mesh)
    sub, newton, cg = (int(ENV(k, d)) for k, d in (("FLESH_SUB", "8"), ("FLESH_NEWTON", "2"), ("FLESH_CG", "50")))
    cases = ENV("FLESH_CASES", cases).split(",")
    frames = int(ENV("FLESH_FRAMES", "30"))
    OUT.mkdir(parents=True, exist_ok=True)
    arm = Arm(HERE / mesh, contact=ENV("FLESH_CONTACT", "1") == "1", bulk=float(ENV("FLESH_BULK", "5e5")), pull=float(ENV("FLESH_PULL", str(pull))),
              slide=float(ENV("FLESH_SLIDE", "0")), skin=float(ENV("FLESH_SKIN", "20")))
    say(mesh=mesh, tag=tag, nodes=arm.m.n, free=int((arm.m.mass > 0).sum()), tets=len(arm.tet), contact_tris=len(arm.m.tri), sub=sub, newton=newton, cg=cg,
        girth_rest_mm=round(1e3 * arm.girth(arm.x), 1))
    move = frames * 0.8

    def bend(t):
        return arm.posed(FULL * smooth(t / move))

    for case in cases:
        if case in ("bend", "relaxed"):
            on = 1.0 if case == "bend" else 0.0
            solid = (lambda t: arm.bone(FULL * smooth(t / move))) if arm.bone_pts is not None else None
            x, _, tm = play(arm, bend, lambda t: on * smooth(t / move), frames, sub, newton, cg, bone=solid)
            np.savez_compressed(OUT / f"flesh-{case}{tag}.npz", x=x.astype(np.float32))
            say(case=case, **tm, **arm.report(x))
            say(case=case, girth_mm=round(1e3 * arm.girth(x), 1), pct=round(100 * (arm.girth(x) / arm.girth(arm.x) - 1), 1))
        elif case == "swing":  # 90 degrees at the shoulder in a quarter second, stop dead, then settle
            def pose(t):
                return arm.posed(0.0, np.radians(90) * smooth(t / 6))

            marks = tuple(range(1, 13))
            _, a, tm = play(arm, pose, lambda t: 0.0, 12, sub, newton, cg, marks)
            far = {}
            for name, kw in (("effort_4x", (sub, 2 * newton, 2 * cg)), ("substeps_4x", (4 * sub, newton, cg))):
                _, b, tb = play(arm, pose, lambda t: 0.0, 12, *kw, marks)
                d = [1e3 * np.linalg.norm(a[f] - b[f], axis=1) for f in a if f in b]
                lag = max(1e3 * np.linalg.norm(b[f] - pose(f), axis=1).max() for f in b)
                far[name] = {"worst_mm": round(max(v.max() for v in d), 2), "mean_mm": round(max(v.mean() for v in d), 3), "jiggle_mm": round(lag, 1), **tb}
            lag = max(1e3 * np.linalg.norm(a[f] - pose(f), axis=1).max() for f in a)
            say(case=case, **tm, jiggle_mm=round(lag, 1), worst_inside_out=max(int((arm.J(v) <= 0).sum()) for v in a.values()), **far, **arm.report(a[max(a)]))
            np.savez_compressed(OUT / f"flesh-swing{tag}.npz", **{f"f{k}": v.astype(np.float32) for k, v in a.items()})
        elif case == "reference":  # the separate solver, same steps, no contact
            from reference import Reference

            arm2 = Arm(HERE / mesh, contact=False)
            ref, c = Reference(arm2.m), SolidCore(arm2.m)
            c.newton_steps, c.cg_iterations = newton, cg
            prev, n = arm2.posed(0), int(ENV("FLESH_REF_STEPS", "40"))
            for k in range(n):
                nxt = arm2.posed(np.radians(1.0) * (k + 1))  # the bend case's fastest speed
                act = arm2.activation(0.02 * (k + 1))
                ref.act[:] = act[: len(ref.act)]
                c.set_activation(act)
                c.set_kinematic(prev, nxt)
                c.step(1 / FPS / sub, 1)
                its = ref.step(1 / FPS / sub, nxt)
                prev = nxt
            e = 1e3 * np.linalg.norm(c.positions() - ref.x, axis=1)
            say(case=case, steps=n, last_newton_steps=its, mean_mm=round(e.mean(), 4), worst_mm=round(e.max(), 3))
            c.close()


if __name__ == "__main__":
    if ENV("FLESH_CASES"):
        run()
    else:  # the GPU run
        run("arm-8.npz", "swing", tag="-coarse")
        run()
        os.environ["FLESH_SUB"] = "16"
        run(cases="swing", tag="-swing16")
