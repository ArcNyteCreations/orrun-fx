# SPDX-License-Identifier: GPL-3.0-or-later
"""The NeDO preview cloth backend on the 4090 (solvers/cloth_nedo.py): layers that never pass through each other
under fast motion, cloth that stays out of the body, "auto" picking NeDO in a preview and VBD for a buckle, and the
speed it was chosen for. Needs the `nedo` component (gpu-tests.yml installs it)."""

from dataclasses import replace

import numpy as np
import pytest
from cloth_measures import body_depth, cloth_mesh, intersections
from orrunfx_testing import check_speed

from orrunfx.solvers import cloth_nedo

pytestmark = [pytest.mark.gpu, pytest.mark.nedo,
              pytest.mark.skipif(not cloth_nedo.available()[0], reason=cloth_nedo.available()[1])]
DEVICE = "cuda:0"


def _layers(backend: str, fast: bool):
    """A linen tunic under a wool cloak on a swaying body (3x faster sway with ``fast``), sewn, then 3.5 s."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene(device=DEVICE)
    e.set_settings(cloth_backend=backend)
    e.dress(description="a knee-length linen tunic with long sleeves and a wool cloak", name="kestrel", motion="sway",
            resolution=0.035)
    if fast:
        for b in e.scene.animated_boxes:
            if len(b.keys) > 2:
                t0 = b.keys[1].time
                b.keys = [k if k.time <= t0 else replace(k, time=t0 + (k.time - t0) / 3.0) for k in b.keys]
        e._invalidate()
    e.step(int(3.5 * 24))
    return e


@pytest.mark.slow
@pytest.mark.parametrize("fast", [False, True], ids=["sway", "fast_sway"])
def test_nedo_layers_never_pass_through_and_stay_out_of_the_body(fast):
    """Cloak through tunic: 0 edges on NeDO (VBD as shipped: 223-246). Deepest cloth point inside the body under
    the fast sway: 2.5 mm on NeDO (VBD 39 mm). Stretch stays in the health check's range."""
    e = _layers("nedo", fast)
    cloth = e.sim.solvers["cloth"]
    st = e.get_scene_stats()["cloth"]
    assert st["backend"] == "nedo", st["nedo"]["fallback"]
    pts, tri, obj = cloth_mesh(cloth)
    assert np.isfinite(pts).all()
    hits = intersections(pts, tri, obj, DEVICE)
    body = cloth.body_points()
    depth = body_depth(pts, body, cloth.body_triangles()[cloth.body_closed], DEVICE)
    print(f"NeDO layers ({'fast' if fast else 'sway'}): {hits}, body {depth}, stretch "
          f"{max(o['max_stretch'] for o in st['objects'].values()):.3f}")
    assert hits["layer_edges"] <= 5, f"cloak through tunic: {hits['layer_edges']} edges"
    assert depth["max_mm"] < 10.0, f"cloth {depth['max_mm']:.1f} mm inside the body"
    assert max(o["max_stretch"] for o in st["objects"].values()) < 0.10


def test_auto_previews_soft_garments_on_nedo_and_a_buckle_on_the_rest():
    from orrunfx.core.commands import Engine
    from orrunfx.scene.presets import cloth_gate

    def preview(scene):
        e = Engine(scene)
        e.preview = True  # the app's live view (MainWindow sets it)
        e.step(1)
        return e

    e = preview(cloth_gate(device=DEVICE))  # a tunic with a leather belt and a brass buckle
    assert e.get_scene_stats()["cloth"]["backend"] != "nedo"
    s = cloth_gate(device=DEVICE)
    _strip_hardware(s)
    e = preview(s)
    assert e.get_scene_stats()["cloth"]["backend"] == "nedo"
    s = cloth_gate(device=DEVICE)
    _strip_hardware(s)
    s.settings.repeatable = True  # film frames and caches never get NeDO
    e = preview(s)
    assert e.get_scene_stats()["cloth"]["backend"] != "nedo"


def _strip_hardware(scene):
    names = {h.name for h in scene.hardware}
    straps = {s.name for s in scene.straps}
    scene.hardware, scene.straps = [], []
    scene.attachments = [a for a in scene.attachments if a.object not in straps and a.target not in names]


@pytest.mark.serial
@pytest.mark.slow
def test_nedo_is_several_times_faster_than_vbd_on_the_gate_tunic():
    """Median frame time after sewing, the gate tunic without its belt: 55 ms on NeDO vs 848 ms on VBD (15x) on the
    pod. The limit asks for 4x, so a busy GPU does not fail it."""
    import time

    import warp as wp

    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.presets import cloth_gate

    ms = {}
    for backend in ("vbd", "nedo"):
        s = cloth_gate(device=DEVICE)
        _strip_hardware(s)
        sim = Simulation(s, cloth_backend=backend)
        cloth = sim.solvers["cloth"]
        sew = int(np.ceil(cloth.sew_time * 24)) + 2
        sim.step(sew)
        times = []
        for _ in range(24):
            wp.synchronize()
            t0 = time.perf_counter()
            sim.step(1)
            wp.synchronize()
            times.append(time.perf_counter() - t0)
        if backend == "nedo":
            assert cloth.stats()["backend"] == "nedo", cloth.fallback
        ms[backend] = 1000 * float(np.median(times[4:]))
        sim.close()
    print(f"gate tunic per frame: VBD {ms['vbd']:.0f} ms, NeDO {ms['nedo']:.0f} ms ({ms['vbd'] / ms['nedo']:.1f}x)")
    check_speed(ms["nedo"] * 4 < ms["vbd"], f"NeDO {ms['nedo']:.0f} ms/frame vs VBD {ms['vbd']:.0f} (want 4x faster)")
