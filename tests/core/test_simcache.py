# SPDX-License-Identifier: GPL-3.0-or-later
"""Re-sim from the edited frame (core/simcache.py, docs/plans/sims-cache-boxless.md gates C1-C5): which frame an edit
changes, cutting a frame cache after a checkpoint, and an edited scene carried on from the cut that matches a fresh
run of the edited scene byte for byte."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

import orrunfx.core.commands as C
from orrunfx.core import checkpoint as K
from orrunfx.core import simcache as S
from orrunfx.core.cache import CacheRecorder, _DiskFrames
from orrunfx.core.commands import Engine
from orrunfx.core.framecache import open_reader, open_writer
from orrunfx.scene.scene import AnimatedBox, Keyframe, RigidBox, Scene, Settings, Tank

FPS = 24.0


def _pusher_scene(x_last: float = 0.6) -> Scene:
    s = Scene(settings=Settings(device="cpu", repeatable=True, fps=FPS), tank=Tank((-1, -1, 0), (1, 1, 2)))
    s.animated_boxes.append(AnimatedBox("pusher", (0.1, 0.1, 0.1), [
        Keyframe(0.0, (-0.6, 0.0, 0.1)), Keyframe(0.4, (-0.4, 0.0, 0.1)), Keyframe(0.8, (-0.2, 0.0, 0.1)),
        Keyframe(1.2, (0.0, 0.0, 0.1)), Keyframe(1.6, (x_last, 0.0, 0.1))]))
    for k in range(3):
        s.rigid_boxes.append(RigidBox(f"b{k}", (0.1 + 0.2 * k, 0.0, 0.1), (0.08, 0.08, 0.08), density=400.0))
    return s


# -- C1: which frame an edit changes ------------------------------------------------------------------------------
def test_same_scene_and_render_only_edits_change_nothing():
    a = _pusher_scene()
    b = copy.deepcopy(a)
    assert S.first_changed_frame(a, b, FPS) is None
    d = b.to_dict()
    d["render"] = {"samples": 999}
    d["lighting"] = {"exposure": 3.0}
    assert S.first_changed_frame(a, d, FPS) is None


def test_wrinkles_are_no_part_of_a_simulation():
    d = {"characters": [{"name": "Ann", "wrinkles": {"strength": 0.5}}]}
    assert S.sim_dict(d) == S.sim_dict({"characters": [{"name": "Ann", "wrinkles": {}}]}) == {"characters": [{"name": "Ann"}]}
    assert d["characters"][0]["wrinkles"]  # the scene keeps its own


def test_a_moved_key_keeps_the_frames_before_the_key_two_back():
    a, b = _pusher_scene(0.6), _pusher_scene(0.9)  # the key at 1.6 s moved: smooth reach goes back to 0.8 s
    assert S.first_changed_frame(a, b, FPS) == int(0.8 * FPS)


def test_a_static_change_or_a_new_object_is_frame_0():
    a, b = _pusher_scene(), _pusher_scene()
    b.rigid_boxes[0].density = 500.0
    assert S.first_changed_frame(a, b, FPS) == 0
    c = _pusher_scene()
    c.rigid_boxes.append(RigidBox("new", (0.0, 0.5, 0.1), (0.05, 0.05, 0.05)))
    assert S.first_changed_frame(a, c, FPS) == 0
    d = _pusher_scene()
    d.settings.gravity = (0.0, 0.0, -5.0)
    assert S.first_changed_frame(a, d, FPS) == 0


def test_a_motion_activated_character_key_is_frame_0():
    a = {"characters": [{"name": "c", "activation": "motion", "keys": [{"time": 0.0}, {"time": 1.0}, {"time": 2.0}]}]}
    b = copy.deepcopy(a)
    b["characters"][0]["keys"][2]["time"] = 2.5
    assert S.first_changed_frame(a, b, FPS) == 0
    a["characters"][0]["activation"] = b["characters"][0]["activation"] = "keys"
    assert S.first_changed_frame(a, b, FPS) == 0 + int(0.0 * FPS)  # key 2 changed: back to key 0 at 0 s
    b["characters"][0]["keys"].append({"time": 3.0})
    a2 = copy.deepcopy(b)
    a2["characters"][0]["keys"][3]["time"] = 3.5
    assert S.first_changed_frame(b, a2, FPS) == int(1.0 * FPS)


def _graph(anim=None, expr=None, end=-1) -> dict:
    n = {"type": "gas_source", "version": 1, "params": {"density": 1.0, "start": 0, "end": end}, "pos": [0, 0]}
    if anim:
        n["anim"] = {"density": anim}
    if expr:
        n["expr"] = {"density": expr}
    return {"graph": {"nodes": {"src": n}, "links": []}}


def test_graph_keys_and_expressions_are_evaluated_frame_by_frame():
    a = _graph(anim=[[0, 1.0, "linear"], [30, 2.0, "linear"], [60, 3.0, "linear"]])
    b = _graph(anim=[[0, 1.0, "linear"], [30, 2.0, "linear"], [60, 4.0, "linear"]])
    f = S.first_changed_frame(a, b, FPS, end=100)
    assert 29 <= f <= 30  # values differ from frame 31 on
    c = _graph(expr="1 + (F > 40) * 2")
    d = _graph(expr="1 + (F > 50) * 2")
    assert 40 <= S.first_changed_frame(c, d, FPS, end=100) <= 41
    e = _graph(end=50)
    assert S.first_changed_frame(_graph(end=-1), e, FPS) == 49  # a source that now stops at frame 50
    g = _graph()
    g["graph"]["nodes"]["src"]["pos"] = [100, 50]  # moving a node in the editor changes nothing
    assert S.first_changed_frame(_graph(), g, FPS) is None


# -- C3: cutting a frame cache -------------------------------------------------------------------------------------
def _fake_cache(path, frames, ckpts, dup_from=None):
    w = open_writer(path, codec="raw")
    order = list(frames) + (list(range(dup_from, frames[-1] + 1)) if dup_from is not None else [])
    for f in order:
        w.write_array(f, "x", np.full(4, f, np.float32))
        if f in ckpts:
            w.write_array(f, "ckpt/a", np.full(2, f, np.float32))
            w.meta({"checkpoint": f, "time": f / FPS, "arrays": ["a"], "scalars": {}})
        w.commit(f)
    w.close()


def test_truncate_after_cuts_after_the_last_commit_of_the_checkpoint(tmp_path):
    p = tmp_path / "c.orc"
    _fake_cache(p, range(0, 31), {10, 20, 30}, dup_from=21)  # frames 21..30 written twice (a crash resume)
    assert S.truncate_after(p, 20) is not None
    r = open_reader(p)
    assert r.frames() == list(range(0, 21)) and K.checkpoints(r) == [10, 20]
    assert S.truncate_after(p, 25) is None  # no checkpoint there
    w = open_writer(p, codec="raw")  # a writer carries on after the cut
    w.write_array(21, "x", np.zeros(4, np.float32))
    w.commit(21)
    w.close()
    assert open_reader(p).frames()[-1] == 21


# -- C2/C3/C5: an edited scene carried on from the cut equals a fresh run --------------------------------------------
def _moved(scene: Scene, x_last: float) -> Scene:
    """The scene an engine holds (graph and all), with the pusher's last key moved."""
    s = copy.deepcopy(scene)
    k = s.animated_boxes[0].keys[-1]
    s.animated_boxes[0].keys[-1] = Keyframe(k.time, (x_last, *k.position[1:]))
    return s


def _run(scene: Scene, frames: int, path=None) -> Engine:
    e = Engine(scene)
    if path is not None:
        e.start_recording(str(path))
    e.step(frames)
    return e


def _carry_on(path, old: Scene, new: Scene, frames: int) -> tuple[Engine, int]:
    kept = S.prepare_resume(path, old, new, FPS)
    e = Engine(new)
    e.recorder = CacheRecorder(path, resume=True)
    e._resume_recording = True
    e.build()
    e.step(frames - e.sim.frame)
    return e, kept


def _snap(e: Engine) -> dict:
    a, _ = K.snapshot(e.sim)
    return a


def _diff(a: dict, b: dict) -> list[str]:
    return [k for k in a if k not in b or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind in "fc")]


@pytest.mark.usefixtures("vulkan")
def test_an_edited_key_resims_from_the_checkpoint_before_it_and_matches_a_fresh_run(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "CHECKPOINT_FRAMES", 10)
    p = tmp_path / "shot.orc"
    first = _run(_pusher_scene(0.6), 40, p)
    first.recorder.close()
    old, new = first.scene, _moved(first.scene, 0.9)
    before = [np.asarray(f["bodies"]).copy() for f in _DiskFrames(p) if f["frame"] <= 10]
    e, kept = _carry_on(p, old, new, 40)
    assert kept == 10 and e.resumed_from == 10  # first changed frame 19 (0.8 s): newest checkpoint before it
    ref = _run(copy.deepcopy(new), 40)
    assert not _diff(_snap(ref), _snap(e)), _diff(_snap(ref), _snap(e))[:5]
    e.recorder.close()
    frames = {f["frame"]: f for f in _DiskFrames(p)}
    assert sorted(frames) == list(range(0, 41))
    for f, b in zip(range(0, 11), before, strict=True):  # the frames before the cut were not cooked again
        assert np.array_equal(frames[f]["bodies"], b)
    # the edit took effect: frames after the cut differ from the old run and equal the fresh run of the new scene
    assert _diff(_snap(first), _snap(ref)), "the edit must change the sim, or this test proves nothing"
    assert np.array_equal(frames[40]["bodies"], ref.sim.solvers["rigid"].body_transforms())


@pytest.mark.usefixtures("vulkan")
def test_a_second_edit_after_a_carry_on_resumes_again(tmp_path, monkeypatch):
    """The cut drops checkpoints that later ones were deduplicated against: the next checkpoint writes in full."""
    monkeypatch.setattr(C, "CHECKPOINT_FRAMES", 10)
    p = tmp_path / "shot.orc"
    r = _run(_pusher_scene(0.6), 40, p)
    r.recorder.close()
    a = r.scene
    b, c = _moved(a, 0.9), _moved(a, 1.0)
    e, _ = _carry_on(p, a, b, 40)
    e.recorder.close()
    e2, kept = _carry_on(p, b, c, 40)
    assert kept == 10
    assert not _diff(_snap(_run(copy.deepcopy(c), 40)), _snap(e2))


@pytest.mark.usefixtures("vulkan")
def test_an_edit_at_frame_0_starts_over(tmp_path):
    p = tmp_path / "shot.orc"
    r = _run(_pusher_scene(), 12, p)
    r.recorder.close()
    a = r.scene
    b = copy.deepcopy(a)
    b.rigid_boxes[1].density = 900.0
    assert S.prepare_resume(p, a, b, FPS) is None and not p.exists()


@pytest.mark.usefixtures("vulkan")
def test_checkpoints_get_sparser_when_they_cost_too_much(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "CHECKPOINT_FRAMES", 2)
    monkeypatch.setattr(C, "CHECKPOINT_SHARE", 0.0)  # every checkpoint "costs too much"
    e = _run(_pusher_scene(), 30, tmp_path / "s.orc")
    e.recorder.close()
    got = K.checkpoints(open_reader(tmp_path / "s.orc"))
    gaps = np.diff(got)
    assert len(got) >= 3 and (gaps[1:] >= gaps[:-1]).all() and gaps[-1] > 2, got


@pytest.mark.usefixtures("vulkan")
def test_view_freezing_is_not_saved_in_a_checkpoint():
    e = _run(_pusher_scene(), 2)
    arrays, scalars = K.snapshot(e.sim)
    assert not any(k.startswith("scheduler/activity") for k in [*arrays, *scalars])


def _sand_scene(x_last: float = 0.3, material: str = "sand") -> Scene:
    from orrunfx.scene.scene import MpmBody, MpmDomain

    s = Scene(settings=Settings(device="cpu", repeatable=True, fps=FPS))
    s.mpm_domains.append(MpmDomain("sandbox", lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 0.5), cell=0.04))
    s.mpm_bodies.append(MpmBody("dune", material=material, lo=(-0.15, -0.15, 0.0), hi=(0.15, 0.15, 0.15)))
    s.animated_boxes.append(AnimatedBox("pusher", (0.05, 0.05, 0.05), [
        Keyframe(0.0, (-0.35, 0.0, 0.05)), Keyframe(0.3, (-0.3, 0.0, 0.05)), Keyframe(0.6, (-0.2, 0.0, 0.05)),
        Keyframe(0.9, (-0.1, 0.0, 0.05)), Keyframe(1.2, (x_last, 0.0, 0.05))]))
    s.coupling = [{"source": "anim", "target": "mpm", "mode": "one_way"}]
    return s


def test_sand_resumes_bit_identical_and_an_edit_resims_from_its_checkpoint(tmp_path, monkeypatch, vulkan):
    """Gate M0 + C2 for MPM: a run carried on from a checkpoint equals a straight run, and an edited run carried on
    from the checkpoint before the edit equals a fresh run of the edited scene."""
    from orrunfx.core.simulation import Simulation

    a = Simulation(_sand_scene())
    a.step(9)
    arrays, scalars = K.snapshot(a)
    a.step(9)
    b = Simulation(_sand_scene())
    K.resume(b, arrays, scalars)
    b.step(9)
    assert not _diff(K.snapshot(a)[0], K.snapshot(b)[0])
    monkeypatch.setattr(C, "CHECKPOINT_FRAMES", 6)
    p = tmp_path / "sand.orc"
    r = _run(_sand_scene(0.3), 24, p)
    r.recorder.close()
    old, new = r.scene, _moved(r.scene, 0.1)
    e, kept = _carry_on(p, old, new, 24)
    assert kept == 12  # the key at 1.2 s moved: back to the key at 0.6 s (frame 14), checkpoint 12
    assert not _diff(_snap(_run(copy.deepcopy(new), 24)), _snap(e))


def test_smoke_resims_from_the_checkpoint_before_a_source_stops(tmp_path, monkeypatch, vulkan):
    """C2 for gas: a source that now stops at frame 16 keeps the frames before it; the carried-on smoke equals a
    fresh run of the edited scene."""
    from orrunfx.scene.scene import GasDomain, GasSource

    monkeypatch.setattr(C, "CHECKPOINT_FRAMES", 5)
    s = Scene(settings=Settings(device="cpu", repeatable=True, fps=FPS))
    s.add(GasDomain("air", lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 1.2), voxel_size=0.05))
    s.add(GasSource("jet", center=(0.0, 0.0, 0.15), size=(0.15, 0.15, 0.15), velocity=(0.0, 0.0, 2.0),
                    temperature=80.0))
    p = tmp_path / "smoke.orc"
    r = _run(s, 20, p)
    r.recorder.close()
    new = copy.deepcopy(r.scene)
    new.gas_sources[0].end = 16
    if new.graph:  # the source is a graph node too: the graph is what the engine cooks
        new.graph["nodes"]["jet"]["params"]["end"] = 16
    e, kept = _carry_on(p, r.scene, new, 20)
    assert kept == 10  # changed from frame 15 on
    ref = _run(copy.deepcopy(new), 20)
    assert _diff(_snap(r), _snap(ref))
    assert not _diff(_snap(ref), _snap(e)), _diff(_snap(ref), _snap(e))[:5]


# -- the hook animation plugs into (rigging: clips evaluated at any time, edits that report dirty frames) ---------
def test_a_dirty_source_decides_the_first_changed_frame_of_its_part():
    old = {"characters": [{"name": "hero", "rig": 1}], "rigid_boxes": []}
    new = {"characters": [{"name": "hero", "rig": 2}], "rigid_boxes": []}
    assert S.first_changed_frame(old, new, 24) == 0  # no source: any change of it re-sims all
    try:
        S.register_dirty_source("characters", lambda a, b, fps: {"hero.arm": (37.6, 40.0),
                                                                        "hero.leg": (52.0, 60.0)})
        assert S.first_changed_frame(old, new, 24) == 37
        S.register_dirty_source("characters", lambda a, b, fps: {})
        assert S.first_changed_frame(old, new, 24) is None  # nothing a sim reads
    finally:
        S.register_dirty_source("characters", None)
    assert S.first_changed_frame(old, new, 24) == 0


class _Wave:
    def __init__(self, wrong=False, drift=False):
        self.wrong, self.drift, self.calls = wrong, drift, 0

    def evaluate(self, t):
        self.calls += 1
        return {"x": np.array([np.sin(0.1 * t), 2.0 * t]) + (self.calls * 1e-12 if self.drift else 0.0)}

    def velocity(self, t):
        return {"x": np.array([0.1 * np.cos(0.1 * t) * (2.0 if self.wrong else 1.0), 2.0])}


def test_verify_clip_wants_pure_evaluation_and_the_true_velocity():
    assert S.verify_clip(_Wave(), 0.0, 48.0) == []
    assert any("velocity" in p for p in S.verify_clip(_Wave(wrong=True), 0.0, 48.0))
    assert any("differs between two calls" in p for p in S.verify_clip(_Wave(drift=True), 0.0, 48.0))


def test_an_expression_reading_a_changed_value_re_sims_from_where_it_differs():
    """A plain value changed at a late time (a source's start) that an expression on another node reads through
    ch(): the expression's channel differs from frame 0, so the re-sim does too."""
    def graph(start):
        return {"nodes": {"src": {"type": "gas_source", "params": {"start": start, "end": 200}},
                          "dom": {"type": "gas_domain", "params": {"wind": [0.0, 0.0, 0.0]},
                                  "expr": {"buoyancy": "ch('../src/start') * 0.01"}}},
                "links": []}
    first = S._graph_frame(graph(100), graph(120), 24.0, 200)
    assert first in (0, 99)  # never later than where the plain value's own change shows
    with_reader = first
    no_reader = S._graph_frame({**graph(100), "nodes": {**graph(100)["nodes"], "dom": {"type": "gas_domain",
                                "params": {"wind": [0.0, 0.0, 0.0]}}}},
                               {**graph(120), "nodes": {**graph(120)["nodes"], "dom": {"type": "gas_domain",
                                "params": {"wind": [0.0, 0.0, 0.0]}}}}, 24.0, 200)
    assert no_reader == 99 and with_reader == 0


@pytest.mark.usefixtures("vulkan")
def test_a_bake_after_an_edit_says_where_it_carried_on_from(tmp_path, monkeypatch):
    """C2 for the bake: an edited key re-bakes from its checkpoint (resim_from), a frame-0 edit says why it starts over."""
    monkeypatch.setenv("ORRUNFX_CHECKPOINT_FRAMES", "6")
    e = Engine()
    e.scene = _pusher_scene(0.6)
    p = str(tmp_path / "b.orc")
    assert e.bake(30, p)["status"] == "done"
    e.scene = _moved(e.scene, 0.9)
    out = e.bake(30, p)
    assert out["status"] == "done" and 0 < out["resim_from"] < 30 and "resim_reason" not in out
    e.scene.settings.gravity = (0.0, 0.0, -5.0)
    out = e.bake(30, p)
    assert out["status"] == "done" and out["resim_from"] == 0 and "frame 0" in out["resim_reason"]


@pytest.mark.usefixtures("vulkan")
def test_a_bake_from_the_old_rigid_engine_starts_over(tmp_path, monkeypatch):
    """Its boxes moved on Newton: carrying on would join two engines' frames in one shot."""
    monkeypatch.setenv("ORRUNFX_CHECKPOINT_FRAMES", "6")
    e = Engine()
    e.scene = _pusher_scene(0.6)
    p, saved = str(tmp_path / "b.orc"), tmp_path / "b.scene.json"
    assert e.bake(14, p)["status"] == "done"
    d = json.loads(saved.read_text())
    d["format"]["version"] = 46
    for engine, start in (("slang", False), ("newton", True)):
        d["settings"]["rigid_engine"] = engine
        saved.write_text(json.dumps(d))
        assert S.made_on_old_rigid(saved) is start
    assert e.bake(14, p)["resim_from"] == 0


@pytest.mark.parametrize("material", ["packed_snow", "mud"])
def test_snow_and_mud_resume_bit_identical(material, vulkan):
    """Gate M0 for the other MPM materials (snow hardens, mud is viscous): carried on equals straight."""
    from orrunfx.core.simulation import Simulation

    a = Simulation(_sand_scene(material=material))
    a.step(9)
    arrays, scalars = K.snapshot(a)
    a.step(9)
    b = Simulation(_sand_scene(material=material))
    K.resume(b, arrays, scalars)
    b.step(9)
    assert not _diff(K.snapshot(a)[0], K.snapshot(b)[0])


def _animated(blend: str, frames=(0, 12, 24, 36, 48, 60)) -> Scene:
    from orrunfx.scene.scene import Character, PoseKey

    rng = np.random.default_rng(3)
    keys = [PoseKey(f / 24.0, {j: tuple(float(v) for v in rng.uniform(-40, 40, 3)) for j in ("arm", "leg", "head")
                               if i == 0 or (i + len(j)) % 3}, root=(0.1 * i, 0.0, 0.0, 5.0 * i))
            for i, f in enumerate(frames)]
    s = Scene(settings=Settings(device="cpu", fps=FPS))
    s.characters.append(Character("hero", "hero.usda", keys=keys, blend=blend, fps=24.0,
                                  muscles={"biceps": [[0.0, 0.0], [1.0, 1.0], [2.0, 0.2]]}))
    return s


@pytest.mark.parametrize("blend", ["channels", "limits", "euler", "curves"])
def test_a_rig_key_edit_keeps_the_frames_its_curves_do_not_touch(blend):
    """The frame the rig's channels give (anim/store.py) is safe and useful: before it the pose, root and muscles are the
    same at every sub-frame time, and for late edits it is not frame 0."""
    from orrunfx.solvers.character import activation_at, pose_at, root_at

    rng = np.random.default_rng(7)
    late = []
    for trial in range(40):
        a = _animated(blend)
        b = copy.deepcopy(a)
        c = b.characters[0]
        ch = copy.deepcopy(c.channels)
        path = sorted(ch)[int(rng.integers(len(ch)))]
        keys = [list(k) for k in ch[path]]
        i = int(rng.integers(len(keys)))
        what = trial % 3
        if what == 0:
            keys[i][1] = float(keys[i][1]) + 3.0
        elif what == 1:
            keys[i][0] = float(keys[i][0]) + 1.5
        else:
            keys.insert(i + 1, [float(keys[i][0]) + 5.0, 1.0, keys[i][2]])
        ch[path] = keys
        c.channels = ch
        got = S.first_changed_frame(a, b, FPS)
        assert got is not None
        x = a.characters[0]
        for t in np.arange(0.0, got, 0.25) / FPS:
            pa, pb = pose_at(x, t), pose_at(c, t)
            assert set(pa) == set(pb) and all(np.array_equal(pa[j], pb[j]) for j in pa), (path, i, what, got, t * FPS)
            assert root_at(x, t) == root_at(c, t)
            assert activation_at(x, t, fps=FPS) == activation_at(c, t, fps=FPS)
        if i >= 4:
            late.append(got)
    assert late and min(late) > 0


def test_scene_animation_and_rig_pose_nodes_say_where_they_change():
    a = {"anim": {"channels": {"cam/fov": [[0, 1.0, "linear"], [10, 2.0, "linear"], [20, 3.0, "linear"]]}, "layers": []}}
    b = copy.deepcopy(a)
    b["anim"]["channels"]["cam/fov"][2][1] = 4.0
    assert S.first_changed_frame(a, b, FPS) == 10
    b = copy.deepcopy(a)
    b["anim"]["layers"].append({"name": "l", "channels": {"cam/fov": [[0, 1.0, "linear"]]}})
    assert S.first_changed_frame(a, b, FPS) == 0

    def rig(v, still=0.0):
        ch = {"arm": {"rest": still, "keys": [[0, 1.0, "linear"], [30, 2.0, "linear"], [60, v, "linear"]]}}
        return {"graph": {"nodes": {"p": {"type": "rig_pose", "version": 1, "params": {"channels": json.dumps(ch)}}},
                          "links": []}}

    assert S.first_changed_frame(rig(3.0), rig(4.0), FPS) == 30
    assert S.first_changed_frame(rig(3.0), rig(3.0, 1.0), FPS) == 0


def test_a_character_at_its_own_frame_rate_counts_in_scene_frames():
    a = _animated("channels")
    b = copy.deepcopy(a)
    ch = copy.deepcopy(b.characters[0].channels)
    ch["muscle:biceps"][2][1] = 0.9
    b.characters[0].channels = ch
    at24 = S.first_changed_frame(a, b, FPS)
    a.characters[0].fps = b.characters[0].fps = 48.0  # the same seconds, twice the frames
    assert S.first_changed_frame(a, b, FPS) == at24
