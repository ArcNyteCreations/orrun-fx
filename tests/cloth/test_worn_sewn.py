# SPDX-License-Identifier: GPL-3.0-or-later
"""A sewn outfit on a person made in the app, really sewn and carried into the pose a shot starts in (cloth/worn.py)."""

import numpy as np
import pytest
import warp as wp

from orrunfx.character import person as P
from orrunfx.cloth import tuck
from orrunfx.cloth import worn as W
from orrunfx.cloth.costume_gate import SHOWS, showing
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.commands import Engine
from orrunfx.scene.scene import PoseKey

pytestmark = [pytest.mark.slow, pytest.mark.usefixtures("vulkan")]


@wp.kernel
def _outside(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):  # ty: ignore
    i = wp.tid()
    q = wp.mesh_query_point_sign_winding_number(mesh, x[i], 0.5)
    out[i] = q.sign * wp.length(wp.mesh_eval_position(mesh, q.face, q.u, q.v) - x[i]) if q.result else 0.5


def outside(x: np.ndarray, skin: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """How far each point lies out of the skin; negative inside."""
    mesh = wp.Mesh(wp.array(skin, dtype=wp.vec3, device="cpu"), wp.array(tris.ravel(), dtype=int, device="cpu"), support_winding_number=True)
    out = wp.zeros(len(x), dtype=float, device="cpu")
    wp.launch(_outside, len(x), [mesh.id, wp.array(x, dtype=wp.vec3, device="cpu"), out], device="cpu")
    return out.numpy()


@pytest.mark.gpu  # minutes on a processor
def test_a_sleeveless_tunic_is_sewn_on_and_follows_into_the_pose(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "MOVE", 0.5)
    e = Engine()
    e.create_object("character", "Ann", package=P.build("Ann", P.Spec(age=30, sex="female"), tmp_path, look=False)[0], tier="far")
    e.dress("a sleeveless linen tunic to the thigh", character="Ann", resolution=0.05)
    e.set_param("Ann", "keys", [PoseKey(0.0, {"l_uparm": (0.0, 25.0, 0.0)})])
    r = e.fit_outfit("Ann")
    assert r["status"] == "done" and r["posed"] and max(r["seam_gaps"].values()) < 0.012, r
    g = e.scene.garments[0]
    x = W.starts(e.scene)[g.name]["points"]
    tris = build_garment(g.panels, g.seams, g.resolution).triangles
    e.step(1)  # the shot starts dressed, and goes on from there
    cloth, people = e.sim.solvers["cloth"], e.sim.solvers["character"]
    now, skin = np.asarray(cloth.positions(g.name)), tuck.drawn(e.sim, "Ann", np.asarray(people.skin_mesh("Ann")[0], np.float32))
    assert len(now) == len(x) and tris.max() < len(x) and np.abs(now - x).max() < 0.02
    # cloth lies in the armpit and between hand and thigh, so a few points are deep in a fold: what counts is what one sees of it
    assert (outside(now, skin, np.asarray(people.runs[0].triangles)) < -0.005).sum() <= 0.01 * len(now)
    assert showing(tuck.of_outfit(e.scene, "Ann"), skin, now, tris) < SHOWS
