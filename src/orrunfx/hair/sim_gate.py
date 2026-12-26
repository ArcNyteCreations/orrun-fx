# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase H2 gate: the fibre solver bends like the material, holds a groom, never stretches, keeps out
of the body in a hard head shake and does not gain energy (docs/HAIR.md, "H2").

    python -m orrunfx.hair.sim_gate              # full: 2,000 guides on a head, 20k-guide speed run
    python -m orrunfx.hair.sim_gate --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .field import GroomField, MeshSurface, SdfSurface
from .gate import HEAD_R, icosphere
from .grow import grow, scatter_roots
from .kinds import KINDS, kind
from .solver import FibreParams, FibreSolver, SdfGrid
from .strands import Strands

FPS = 24.0
LIMITS = {
    "cantilever_err": 0.05,  # tip deflection vs Euler-Bernoulli (48 segments)
    "hold_drift_mm": 1.0,  # movement over 3 s once settled (2 s)
    "hold_p99_speed_mm_s": 2.0,
    "stretch": 0.01,  # worst segment stretch during the shake
    "shake_p99_mm": -0.5,  # p99 (lowest 1%) signed distance to the exact head during the shake
    "energy_gain": 0.01,  # most the total energy may rise above its start, free swing without damping
    "ms_per_frame_20k_gpu": 8.0,
}


def straight_fibre(n: int, length: float, radius: float = 40e-6, kind_name: str = "hair") -> Strands:
    P = np.zeros((n, 3))
    P[:, 0] = np.linspace(0.0, length, n)
    return Strands(P.astype(np.float32), np.array([n], np.int32), np.full(n, radius, np.float32),
                   np.tile([0.0, 0.0, 1.0], (n, 1)).astype(np.float32), np.array([kind_name], object),
                   np.full((1, 3), -1, np.int64), np.zeros((1, 3), np.float32), np.array([0]))


def cantilever(n: int = 49, length: float = 0.03, radius: float = 40e-6) -> dict:
    """A straight hair clamped level at its root sags under gravity; Euler-Bernoulli for the free length
    (the clamp holds the first segment)."""
    s = FibreSolver(straight_fibre(n, length, radius), FibreParams(hold=0.0, damping=20.0, drag=0.0))
    for _ in range(48):
        s.step(1 / FPS)
    tip = -s.points()[0, -1, 2]
    k = KINDS["hair"]
    free = length * (1 - 1 / (n - 1))
    w = k.density * np.pi * radius**2 * 9.81
    eb = w * free**4 / (8 * k.youngs * np.pi * radius**4 / 4)
    return {"tip_m": float(tip), "euler_bernoulli_m": float(eb), "err": float(abs(tip / eb - 1))}


def free_swing_energy(seconds: float = 10.0) -> dict:
    """A 10 cm hair released level, no damping, no air: total energy must not grow."""
    s = FibreSolver(straight_fibre(25, 0.1), FibreParams(hold=0.0, damping=0.0, drag=0.0))
    e0 = s.energy()
    hi = e0
    for _ in range(int(seconds * FPS)):
        s.step(1 / FPS)
        hi = max(hi, s.energy())
    scale = abs(e0) if e0 != 0 else 1.0
    return {"start_J": e0, "max_J": hi, "end_J": s.energy(), "gain": float((hi - e0) / scale)}


def head_setup(guides: int, voxel: float = 0.003, seed: int = 0):
    V, F = icosphere(HEAD_R, 4)
    scalp = F[V[F].mean(1)[:, 2] > -0.2 * HEAD_R]
    field = GroomField(MeshSurface(V, F))
    st = grow(scatter_roots(V, scalp, guides, seed=seed), field, kind("hair"), length=0.15, segments=24,
              length_jitter=0.1, seed=seed)
    exact = SdfSurface(lambda p: np.linalg.norm(p, axis=1) - HEAD_R)
    body = SdfGrid.from_surface(exact, [-0.16] * 3, [0.16] * 3, voxel)
    return st, body


def hold_test(st: Strands, body: SdfGrid) -> dict:
    s = FibreSolver(st, FibreParams(), body=body)
    for _ in range(int(2 * FPS)):
        s.step(1 / FPS)
    settled = s.points()
    sag = np.linalg.norm(settled[:, -1] - st.grid()[:, -1], axis=1)
    speeds = []
    for _ in range(int(3 * FPS)):
        s.step(1 / FPS)
        speeds.append(np.linalg.norm(s.velocities(), axis=2).ravel())
    drift = np.linalg.norm(s.points() - settled, axis=2)
    return {"drift_mm": float(drift.max() * 1000), "p99_speed_mm_s": float(np.percentile(np.concatenate(speeds), 99) * 1000),
            "tip_sag_mm_mean": float(sag.mean() * 1000)}


def shake_test(st: Strands, body: SdfGrid, seconds: float = 2.0, hz: float = 3.0, amp_deg: float = 30.0) -> dict:
    """The head turns left and right (+-30 deg at 3 Hz: about 2 g at the scalp) and nods."""
    s = FibreSolver(st, FibreParams(), body=body)
    rest = st.grid().astype(np.float64)
    seg0 = np.linalg.norm(rest[:, 1:] - rest[:, :-1], axis=2)
    worst_stretch, lows = 0.0, []
    sub = 4
    for f in range(int(seconds * FPS * sub)):
        t = (f + 1) / (FPS * sub)
        a = np.radians(amp_deg) * np.sin(2 * np.pi * hz * t)
        b = 0.5 * np.radians(amp_deg) * np.sin(2 * np.pi * 0.5 * hz * t)
        r = Rotation.from_euler("zx", [a, b])
        s.move_rigidly(np.zeros(3), r.as_quat())
        s.step(1 / (FPS * sub))
        X = s.points()
        seg = np.linalg.norm(X[:, 1:] - X[:, :-1], axis=2)
        worst_stretch = max(worst_stretch, float(np.abs(seg / seg0 - 1).max()))
        lows.append(np.linalg.norm(X[:, 2:], axis=2).ravel() - HEAD_R - st.width.reshape(X.shape[:2])[:, 2:].ravel())
    lows = np.concatenate(lows)
    return {"stretch": worst_stretch, "p1_mm": float(np.percentile(lows, 1) * 1000), "min_mm": float(lows.min() * 1000)}


def speed(guides: int = 20_000, frames: int = 12) -> dict:
    st, body = head_setup(guides)
    s = FibreSolver(st, FibreParams(), body=body)
    s.step(1 / FPS)  # compile
    s.points()
    t0 = time.perf_counter()
    for _ in range(frames):
        s.step(1 / FPS)
    s.points()  # waits for the last step
    dt = time.perf_counter() - t0
    from ..core.vulkan_backend import is_cpu_adapter
    from ..simkit.device import sim_device

    return {"device": "cpu" if is_cpu_adapter(sim_device().info.adapter_name, 0) else "gpu", "guides": guides, "points": int(s.n), "ms_per_frame": dt / frames * 1000}


def run(guides: int = 2000, speed_guides: int = 20_000) -> dict:
    res = {"cantilever": cantilever(), "cantilever_24": cantilever(25), "energy": free_swing_energy()}
    st, body = head_setup(guides)
    res["hold"] = hold_test(st, body)
    res["shake"] = shake_test(st, body)
    res["speed"] = speed(speed_guides) if speed_guides else None
    sp = res["speed"]
    res["checks"] = {
        "bends like the material (48 segments)": res["cantilever"]["err"] <= LIMITS["cantilever_err"],
        "holds a groom": res["hold"]["drift_mm"] <= LIMITS["hold_drift_mm"]
        and res["hold"]["p99_speed_mm_s"] <= LIMITS["hold_p99_speed_mm_s"],
        "never stretches": res["shake"]["stretch"] <= LIMITS["stretch"],
        "keeps out of the head in a 2 g shake": res["shake"]["p1_mm"] >= LIMITS["shake_p99_mm"],
        "no energy gain": res["energy"]["gain"] <= LIMITS["energy_gain"],
    }
    if sp and sp["device"] == "gpu":
        res["checks"]["20k guides fast on the GPU"] = sp["ms_per_frame"] <= LIMITS["ms_per_frame_20k_gpu"]
    res["passed"] = all(res["checks"].values())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--guides", type=int, default=2000)
    ap.add_argument("--speed-guides", type=int, default=20_000)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = run(a.guides, a.speed_guides)
    c, c24, e, h, sh = res["cantilever"], res["cantilever_24"], res["energy"], res["hold"], res["shake"]
    print(f"cantilever: 48 segments {c['err']:.1%} off Euler-Bernoulli; 24 segments {c24['err']:.1%}")
    print(f"free swing: energy rose at most {e['gain']:.2%}")
    print(f"hold: drift {h['drift_mm']:.3f} mm, p99 speed {h['p99_speed_mm_s']:.3f} mm/s, mean tip sag {h['tip_sag_mm_mean']:.1f} mm")
    print(f"shake: stretch {sh['stretch']:.3%}, lowest 1% at {sh['p1_mm']:+.3f} mm (worst {sh['min_mm']:+.3f} mm)")
    if res["speed"]:
        s = res["speed"]
        print(f"speed: {s['guides']:,} guides x {s['points']} points on {s['device']}: {s['ms_per_frame']:.1f} ms per frame")
    for name, ok in res["checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
