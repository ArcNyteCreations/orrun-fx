# SPDX-License-Identifier: GPL-3.0-or-later
"""An object's small settings in a render (render/object_settings.py): hidden, seen by some rays only, holdout, shadow catcher, light
linking, its own motion blur and held frames."""

import numpy as np
import pytest

pytest.importorskip("orrunrender")
from orrunfx.core.commands import Engine
from orrunfx.core.snapshot import snapshot
from orrunfx.render import object_settings as OS
from orrunfx.render import orrun as O


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    e.create_object("rigid_box", "crate", position=[0.0, 0.0, 2.0], half_extents=[0.1, 0.2, 0.1])
    e.create_object("rigid_box", "other", position=[1.0, 0.0, 2.0], half_extents=[0.1, 0.1, 0.1])
    e.build()
    return e


def built(e, **kw):
    shot = O.shot_from_engine(e)
    for k, v in kw.items():
        setattr(shot, k, v)
    sc, notes = O.build_scene(shot, 32, 24)
    return sc, {m.name: sc.materials[m.material] for m in sc.meshes}, notes


@pytest.mark.usefixtures("vulkan")
def test_nothing_set_adds_nothing(engine):
    sc, mats, _ = built(engine)
    assert mats["crate"] is mats["other"] and all(m.seen is None for m in sc.materials)


@pytest.mark.usefixtures("vulkan")
def test_hidden_in_renders_or_in_the_view(engine):
    engine.set_object_props("crate", {"show_render": False})
    engine.set_object_props("other", {"show_viewport": False})
    assert "crate" not in built(engine)[1] and "other" in built(engine)[1]
    assert "crate" in built(engine, view=True)[1] and "other" not in built(engine, view=True)[1]


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize(("key", "attr"), list(OS.RAYS.items()))
def test_each_ray_setting_reaches_that_object_only(engine, key, attr):
    was = attr not in ("holdout", "catcher")
    engine.set_object_props("crate", {key: not was})
    _, mats, _ = built(engine)
    assert getattr(mats["crate"].seen, attr) is (not was) and mats["other"].seen is None


@pytest.mark.usefixtures("vulkan")
def test_light_linking_names_lamps(engine):
    engine.apply_light_preset(name="portrait")
    names = [la.name for la in built(engine)[0].lamps]
    assert len(names) > 1
    engine.set_object_props("crate", {"lit_by": names[0], "shadows_from": f"not {names[1]}"})
    sc, mats, _ = built(engine)
    on = {la.name: la.link for la in sc.lamps}
    seen = mats["crate"].seen
    assert seen.lights == 1 << on[names[0]] and seen.shadows == ~(1 << on[names[1]])
    engine.set_object_props("crate", {"lit_by": "nobody"})
    assert any("no lamp named 'nobody'" in n for n in built(engine)[2])


@pytest.mark.usefixtures("vulkan")
def test_blur_can_be_off_for_one_object(engine):
    engine.step(2)
    a = snapshot(engine, full=True)
    engine.step(1)
    shot = O.shot_from_engine(engine)
    engine.step(1)
    b = snapshot(engine, full=True)
    engine.scene.graph["props"] = {"crate": {"motion_blur": False}}
    sc, notes = O.build_motion_scene(shot, 32, 24, 0.5, a, b)
    m = {x.name: x for x in sc.meshes}
    assert m["crate"].vertices_prev is None and m["other"].vertices_prev is not None and not any("crate" in n for n in notes)


@pytest.mark.usefixtures("vulkan")
def test_held_frames_keep_the_pose(engine):
    engine.set_object_props("crate", {"held_frames": 3})
    engine.build()
    snaps = {}
    for f in range(1, 6):
        engine.step(1)
        snaps[f] = snapshot(engine, full=True)
    got = {f: OS.hold(s, engine.scene, snaps.get).bodies for f, s in snaps.items()}
    assert np.allclose(got[4][0], snaps[3].bodies[0]) and np.allclose(got[5][0], snaps[3].bodies[0]) and np.allclose(got[3][0], snaps[3].bodies[0])
    assert np.allclose(got[5][1], snaps[5].bodies[1])  # the other one moves on
    assert not np.allclose(snaps[4].bodies[0], snaps[3].bodies[0])  # and the simulation is untouched


@pytest.mark.usefixtures("vulkan")
def test_a_final_render_holds_them_too(engine, tmp_path, monkeypatch):
    engine.set_object_props("crate", {"held_frames": 3})
    seen = {}

    def build(shot, *a):
        seen[shot.frame] = shot.snap.bodies[:, 2].copy()
        return O.build_scene(shot, 16, 16)

    monkeypatch.setattr(O, "build_motion_scene", build)
    monkeypatch.setattr(O, "render_scene", lambda *a, **k: {"seconds": 0.0, "notes": [], "png": "x.png", "denoised": False})
    engine.set_render_settings(width=16, height=16, spp=1, output=str(tmp_path / "k_##.png"))
    engine.render_final(frames="4-6")  # it holds frame 3, which is not rendered itself
    assert seen[4][0] == seen[5][0] != seen[6][0] and seen[4][1] != seen[5][1]


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("moved", [False, True])
def test_a_field_shape_has_them_too(moved):
    e = Engine()
    e.new_scene()
    one, two = (e.add_shape("field_box")["id"] for _ in range(2))
    if moved:
        e.place_object(one, location=[2, 0, 0])
    e.set_object_props(one, {"shadow_catcher": True, "ray_glossy": False})
    sc, _ = O.build_scene(O.shot_from_engine(e), 32, 24)
    seen = [sc.materials[f.material].seen for f in sc.fields]
    assert len(seen) == 2 and sorted(s is None for s in seen) == [False, True]
    s = next(s for s in seen if s is not None)
    assert s.catcher and not s.glossy
    assert two not in (e.scene.graph.get("props") or {})
