# SPDX-License-Identifier: GPL-3.0-or-later
"""F4b gate (docs/FIELD_MODELING.md): a sci-fi panel and a gun receiver modeled with the hard-surface tools
alone, in a scripted session that counts steps (one tool use each, like a click-drag in the viewport), then
meshed. The step budgets are our estimate of the same models made with BoxCutter: each step here is one drag
there."""

from __future__ import annotations

import time

import numpy as np
import pytest

pytest.importorskip("orrunfx.fields.core.gesture")

from orrunfx.core.commands import Engine

DOWN = [0.0, 0.0, -1.0]


class Session:
    """Counts steps: every tool use is one."""

    def __init__(self):
        self.e = Engine()
        self.steps = 0

    def __call__(self, cmd, **kw):
        self.steps += 1
        return getattr(self.e, cmd)(**kw)

    @property
    def shown(self) -> str:
        return self.e.scene.graph["display"]


def sci_fi_panel() -> Session:
    s = Session()
    s("create_node", type="field_box", name="panel", params={"size": [0.6, 0.4, 0.04], "center": [0, 0, 0.02]})
    s.e.set_node_flag("panel", "display")
    top = 0.04
    s("field_bevel", node=s.shown, origin=[0.0, -3.0, top - 0.002], direction=[0, 1, 0], radius=0.004)
    s("field_draw_cut", node=s.shown, origin=[-0.1, 0.0, 1.0], direction=DOWN, shape="box",
      points=[[-0.25, -0.15, top], [0.05, 0.15, top]], depth=0.01, grid=0.01)  # a recessed bay
    s("field_plug", node=s.shown, origin=[-0.1, 0.0, 1.0], direction=DOWN, plug="vent", size=0.2)  # in the bay
    s("field_draw_cut", node=s.shown, origin=[0.18, 0.08, 1.0], direction=DOWN, shape="circle",
      points=[[0.18, 0.08, top], [0.22, 0.08, top]], depth=0.006)  # a round port
    s("field_draw_cut", node=s.shown, origin=[0.18, -0.08, 1.0], direction=DOWN, shape="ngon",
      points=[[0.18, -0.08, top], [0.21, -0.08, top]], depth=0.01, mode="join", sides=6)  # a hex boss
    s("field_plug", node=s.shown, origin=[0.18, -0.08, 1.0], direction=DOWN, plug="bolt", size=0.03)
    s("field_panel_line", node=s.shown, points=[[[0.1, -0.19, 1.0], DOWN], [[0.1, 0.19, 1.0], DOWN]], width=0.002,
      depth=0.002)
    for x, y in ((-0.27, -0.17), (-0.27, 0.17), (0.27, 0.17), (0.27, -0.17)):
        s("field_plug", node=s.shown, origin=[x, y, 1.0], direction=DOWN, plug="rivet", size=0.012)
    return s


def gun_receiver() -> Session:
    s = Session()
    s("create_node", type="field_box", name="receiver", params={"size": [0.3, 0.03, 0.07], "center": [0, 0, 0.035]})
    s.e.set_node_flag("receiver", "display")
    top, side = 0.07, -0.015
    s("field_draw_cut", node=s.shown, origin=[-0.07, 0.0, 1.0], direction=DOWN, shape="box",
      points=[[-0.09, -0.008, top], [-0.05, 0.008, top]], depth=0.2)  # magazine well, right through
    s("field_draw_cut", node=s.shown, origin=[0.02, -1.0, 0.05], direction=[0, 1, 0], shape="box",
      points=[[-0.01, side, 0.04], [0.06, side, 0.06]], depth=0.012)  # ejection port in the right side
    s("field_draw_cut", node=s.shown, origin=[0.0, 0.0, 1.0], direction=DOWN, shape="box",
      points=[[-0.14, -0.006, top], [0.14, 0.006, top]], depth=0.008, mode="join")  # top rail
    s("field_bevel_edge", node=s.shown, origin=[0.149, 0.011, 1.0], direction=DOWN, radius=0.003)  # muzzle edge
    s("field_panel_line", node=s.shown, points=[[[-0.12, -1.0, 0.02], [0, 1, 0]], [[0.12, -1.0, 0.02], [0, 1, 0]]],
      width=0.0015, depth=0.001)
    for x in (-0.11, 0.1):
        s("field_plug", node=s.shown, origin=[x, -1.0, 0.02], direction=[0, 1, 0], plug="hole", size=0.008)  # pins
    s("field_draw_cut", node=s.shown, origin=[0.12, -1.0, 0.045], direction=[0, 1, 0], shape="lasso",
      points=[[0.10, side, 0.035], [0.135, side, 0.035], [0.135, side, 0.055]], depth=0.003)  # a lightening cut
    return s


@pytest.mark.serial
@pytest.mark.parametrize("make, budget", [(sci_fi_panel, 14), (gun_receiver, 10)])
def test_hard_surface_models_in_few_steps_and_mesh_cleanly(make, budget):
    t0 = time.perf_counter()
    s = make()
    assert s.steps <= budget, (make.__name__, s.steps)
    f = s.e.field(s.shown)
    lo, hi = f.bounds()
    s.e.create_node("field_to_mesh", "out", {"resolution": 192})
    s.e.connect(s.shown, "field", "out", "field")
    geo = s.e.geometry("out")
    assert geo.count("prim") > 1000
    tris, _ = geo.triangles()
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, n = np.unique(edges, axis=0, return_counts=True)
    assert (n == 2).mean() > 0.995, (make.__name__, (n != 2).mean())  # closed (thin < 2-cell details aside)
    took = time.perf_counter() - t0
    assert took < 120, took  # the whole session including the mesh, on a 4-core CI runner
