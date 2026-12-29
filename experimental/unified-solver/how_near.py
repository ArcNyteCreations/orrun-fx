# SPDX-License-Identifier: GPL-3.0-or-later
"""Does a solver that stops sooner leave cloth more stretched? For the ``cmd`` input of slang-render.yml.

Plays the first frames of a walk in mail and in four layers with the solver as it is, with rounds that go on to the end, without the
stitched sets, and with far more of everything. A line each: every piece's stretch (99 % of its cloth is below), over the second half."""

from __future__ import annotations

import json
import time

import where_time_goes as W  # noqa: I001  (beside this script; it sets up the paths and numpy's threads)
import numpy as np

from orrunfx.cloth.costume_gate import stretched
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.commands import Engine
from orrunfx.solvers import cloth_unified

FRAMES = 24
# Newton steps, rounds, how near, stitched sets
WAYS = {"as it is": (2, 30, cloth_unified.NEAR, True), "ten times nearer": (2, 30, cloth_unified.NEAR / 10, True), "all 30 rounds": (2, 30, 0.0, True), "as before": (2, 30, 0.0, False),
        "4 Newton steps": (4, 60, 0.0, True), "truth": (6, 120, 0.0, True), "as it is, again": (2, 30, cloth_unified.NEAR, True)}  # fmt: skip


def play(scene: str, newton: int, rounds: int, near: float, stitch: bool) -> dict:
    cloth_unified.NEAR = near
    e = Engine()
    e.load_scene(scene)
    e.step(1)
    cloth = e.sim.solvers["cloth"]
    cloth.core.newton_steps, cloth.core.cg_iterations = newton, rounds
    if not stitch:
        cloth.core.n_stitch, cloth.core._dirty = 0, True
        cloth.core._drop_recordings()
    cut = {g.name: build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners) for g in e.scene.garments}
    seen: dict[str, list] = {}
    t = time.perf_counter()
    for f in range(FRAMES):
        e.step(1)
        if f >= FRAMES // 2:
            for g in e.scene.garments:
                s = 100 * stretched(g, cut[g.name], np.array(cloth.positions(g.name), float))[1]
                seen.setdefault(g.name.split("_")[-1], []).append((np.percentile(s, 99), np.percentile(s, 90)))
    e.sim.close()
    return {k: [round(float(x), 2) for x in np.mean(v, 0)] for k, v in seen.items()} | {"s": round(time.perf_counter() - t, 1)}


for case in (("mail", "woman"), ("layers", "woman")):
    scene = W.fitted(*case)
    for name, way in WAYS.items():
        print(f"NEAR {' '.join(case)} | {name}: {json.dumps(play(scene, *way))}", flush=True)
print("END", flush=True)
