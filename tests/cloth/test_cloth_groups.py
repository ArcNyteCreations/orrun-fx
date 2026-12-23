# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth solver per contact group (docs/plans/cloth-contact-groups.md): planning, pins, old files, the wrapper."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from orrunfx.cloth import groups as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene import fileformat as F
from orrunfx.scene.scene import Attachment, Garment, Hardware, Keyframe, Panel, RigidBox, Scene, Settings, Strap
from orrunfx.solvers.cloth_groups import ClothGroups

OK = {"vbd": True, "zozo": True, "nedo": True}


def tunic(name, x=0.0, **kw):
    return Garment(name=name, panels=[Panel(name="p", outline=[(0, 0), (0.4, 0), (0.4, 0.6), (0, 0.6)],
                                            position=(x, 0, 1.0))], **kw)


def scene(*garments, **kw):
    return Scene(settings=Settings(device="cpu", **kw), garments=list(garments))


def test_far_garments_are_separate_groups_and_near_ones_share_one():
    s = scene(tunic("a", 0.0), tunic("b", 0.1), tunic("c", 5.0))
    gs = G.contact_groups(s)
    assert [g.garments for g in gs] == [["a", "b"], ["c"]]


def test_auto_gives_every_non_coupled_group_to_zozo():
    p = G.plan(scene(tunic("a", 0.0), tunic("c", 5.0)), available=OK)
    assert [g.backend for g in p.groups] == ["zozo", "zozo"] and p.backends == ["zozo"]
    assert "Auto -> Hero" in G.plan_text(p)


def test_hardware_keeps_its_group_on_vbd_under_auto_but_a_pin_wins():
    s = scene(tunic("a", 0.0), tunic("c", 5.0))
    s.hardware.append(Hardware(name="buckle", position=(0.2, 0.3, 1.05), half_extents=(0.02, 0.02, 0.02)))
    p = G.plan(s, available=OK)
    assert p.group_of("buckle").backend == "vbd" and p.group_of("c").backend == "zozo"
    assert "rigid parts ride on it" in p.group_of("a").reason
    s.garments[0].pin = "zozo"  # one pin forces the whole group, buckle included
    p = G.plan(s, available=OK)
    assert p.group_of("buckle").backend == "zozo" and p.group_of("a").pinned == "zozo"


def test_two_way_rigid_body_near_a_group_sends_only_that_group_to_vbd():
    s = scene(tunic("a", 0.0), tunic("c", 5.0))
    s.rigid_boxes.append(RigidBox(name="ball", position=(0.2, 0, 1.4), half_extents=(0.1, 0.1, 0.1)))
    s.coupling.append({"source": "rigid", "target": "cloth", "mode": "lagged"})
    p = G.plan(s, available=OK)
    assert p.group_of("a").backend == "vbd" and p.group_of("c").backend == "zozo"
    assert p.backends == ["vbd", "zozo"] or p.backends == ["zozo", "vbd"]


def test_unified_takes_the_groups_auto_gave_vbd_in_new_files_only():
    s = scene(tunic("a", 0.0), tunic("c", 5.0))
    s.rigid_boxes.append(RigidBox(name="ball", position=(0.2, 0, 1.4), half_extents=(0.1, 0.1, 0.1)))
    s.coupling.append({"source": "rigid", "target": "cloth", "mode": "lagged"})
    on = dict(OK, unified=True)
    p = G.plan(s, available=on)
    assert p.group_of("a").backend == "unified" and p.group_of("c").backend == "zozo"  # hero stays ZOZO for now
    assert "Auto -> Unified" in G.plan_text(p)
    s.settings.cloth_unified = False  # a file from before format 20
    assert G.plan(s, available=on).group_of("a").backend == "vbd"
    s.settings.cloth_unified = True
    s.hardware.append(Hardware(name="buckle", position=(0.2, 0.3, 1.05), half_extents=(0.02, 0.02, 0.02)))
    p = G.plan(s, available=on)
    assert p.group_of("a").backend == "unified" == p.group_of("buckle").backend  # rigid pieces ride in it too
    s.hardware[0].fixed, s.hardware[0].keys = True, [Keyframe(0.0, (0.2, 0.3, 1.05))]
    assert G.plan(s, available=on).group_of("a").backend == "vbd"  # a piece moved by keys: not yet
    s.hardware[0].fixed, s.hardware[0].keys = False, []
    s.straps.append(Strap("strap", (0.2, 0.3, 1.3), (0.2, 0.3, 1.08), width=0.02, across=(1, 0, 0)))
    s.attachments += [Attachment("strap", "start", "world"), Attachment("strap", "end", "buckle")]
    assert G.plan(s, available=on).group_of("buckle").backend == "unified"  # a free piece hanging on cloth
    s.settings.cloth_unified_hung = False  # a file from before format 29
    assert G.plan(s, available=on).group_of("buckle").backend == "vbd"


def test_pin_conflict_in_one_group_follows_the_first_and_says_so():
    s = scene(tunic("a", 0.0, pin="vbd"), tunic("b", 0.1, pin="zozo"))
    p = G.plan(s, available=OK)
    assert [g.backend for g in p.groups] == ["vbd"] and any("b wants Hero" in n for n in p.notes)


def test_unavailable_pick_explains_and_offers_the_nearest_option():
    s = scene(tunic("a", 0.0, pin="zozo"))
    p = G.plan(s, available={"zozo": False, "vbd": True, "nedo": True})
    assert p.groups[0].backend == "vbd" and "nearest option: Fast" in p.notes[0]


def test_scene_wide_setting_pins_every_group():
    p = G.plan(scene(tunic("a", 0.0), tunic("c", 5.0), cloth_backend="vbd"), available=OK)
    assert {g.backend for g in p.groups} == {"vbd"} and all(g.pinned == "vbd" for g in p.groups)


def test_heavier_group_is_solved_first_and_handed_over_to_the_lighter_one():
    big = Garment(name="big", panels=[Panel(name="p", outline=[(0, 0), (1, 0), (1, 1), (0, 1)], position=(0, 0, 1))])
    small = tunic("small", 1.3, pin="vbd")  # 0.3 m apart: not touching, but near
    p = G.plan(scene(big, small), available=OK)
    assert p.backends == ["zozo", "vbd"] and p.handover == [("group 1", "group 2")]


def test_old_scene_keeps_the_scene_wide_setting_exactly():
    s = scene(tunic("a", 0.0), tunic("c", 5.0), cloth_groups=False, cloth_backend="vbd")
    p = G.plan(s)
    assert p.legacy and len(p.groups) == 1 and p.backends == ["vbd"]


def test_format16_file_migrates_with_groups_off_and_new_scene_has_them_on():
    path = Path(__file__).parent.parent / "data" / "scenes" / "format16-cloth-scene-wide.orrun"
    new, done = F.migrate(json.loads(path.read_text()))
    assert new["settings"]["cloth_groups"] is False and len(done) == F.FORMAT_VERSION - 16
    assert Scene().settings.cloth_groups is True
    assert sorted(F.MIGRATIONS) == list(range(F.FORMAT_VERSION))


def test_format18_file_keeps_vbd_and_new_scene_takes_unified():
    path = Path(__file__).parent.parent / "data" / "scenes" / "format18-cloth-groups.orrun"
    new, done = F.migrate(json.loads(path.read_text()))
    assert new["settings"]["cloth_unified"] is False and new["settings"]["cloth_groups"] is True and len(done) == F.FORMAT_VERSION - 18
    assert Scene().settings.cloth_unified is True


def test_format26_buckle_on_a_strap_keeps_vbd_and_new_scene_takes_unified():
    path = Path(__file__).parent.parent / "data" / "scenes" / "format26-buckle-on-strap.orrun"
    new, done = F.migrate(json.loads(path.read_text()))
    assert new["settings"]["cloth_unified_hung"] is False and new["settings"]["cloth_unified"] is True
    assert len(done) == F.FORMAT_VERSION - 26
    assert Scene().settings.cloth_unified_hung is True


def test_commands_report_the_plan_and_check_pins():
    e = Engine()
    e.scene = scene(tunic("a", 0.0), tunic("c", 5.0))
    with pytest.raises(CommandError):
        e.set_param("a", "pin", "maya")
    e.set_param("a", "pin", "vbd")
    out = e.cloth_plan()
    assert [g["pinned"] for g in out["groups"]] == ["vbd", ""] and "Fast (pinned)" in out["text"]
    with pytest.raises(CommandError):
        e.set_settings(cloth_groups="yes")


class Fake:
    """A cloth solver that holds some garments."""

    name = "cloth"
    substeps = 4

    def __init__(self, tag):
        self.tag, self.steps, self.names = tag, 0, []

    def build(self, scene, device):
        self.names = [g.name for g in scene.garments]
        self.x = {n: np.full((3, 3), float(len(self.tag))) for n in self.names}

    def step(self, dt):
        self.steps += 1

    def reset(self):
        pass

    def stats(self):
        return {"particles": 3 * len(self.names)}

    def state_arrays(self):
        return []

    def positions(self, name=None):
        return np.concatenate(list(self.x.values())) if name is None else self.x[name]

    def max_stretch(self, name):
        return float(len(self.tag))


def test_wrapper_builds_each_solver_from_its_own_groups_and_routes_names():
    s = scene(tunic("a", 0.0, pin="vbd"), tunic("c", 5.0, pin="zozo"), tunic("d", 9.0, pin="zozo"))
    p = G.plan(s, available=OK)
    parts = {"vbd": Fake("vbd"), "zozo": Fake("zozo")}
    w = ClothGroups(p, parts)
    w.build(s, "cpu")
    assert parts["vbd"].names == ["a"] and parts["zozo"].names == ["c", "d"]  # all ZOZO groups in ONE scene
    w.step(0.01)
    assert parts["vbd"].steps == parts["zozo"].steps == 1
    assert w.positions("a").shape == (3, 3) and w.positions().shape == (9, 3)
    assert w.max_stretch("a") == 3.0 and w.max_stretch("c") == 4.0
    assert w.stats()["particles"] == 9 and [g["tier"] for g in w.stats()["groups"]] == ["Fast", "Hero", "Hero"]


def test_wrapper_passes_the_couplers_collider_checks():
    from orrunfx.coupling.interfaces import ColliderConsumer, ForceEmitter

    w = ClothGroups(G.plan(scene(tunic("a", 0.0, pin="vbd"), tunic("c", 5.0, pin="zozo")), available=OK),
                    {"vbd": Fake("vbd"), "zozo": Fake("zozo")})
    assert isinstance(w, ColliderConsumer) and isinstance(w, ForceEmitter)


def test_mixed_groups_all_step_when_one_part_steps_in_one_submit():
    """A unified group beside a VBD one: the scheduler's one-submit path (ClothGroups.step_many) steps every part,
    not just the one that has its own step_many."""
    from orrunfx.core.simulation import Simulation
    from orrunfx.solvers import cloth_unified

    if not cloth_unified.available()[0]:
        pytest.skip(cloth_unified.available()[1])
    s = scene(tunic("a", 0.0), tunic("c", 5.0, pin="vbd"))
    sim = Simulation(s)
    c = sim.solvers["cloth"]
    assert isinstance(c, ClothGroups) and sorted(c.parts) == ["unified", "vbd"]
    a0, c0 = c.positions("a").copy(), c.positions("c").copy()
    sim.step(2)
    assert c.positions("a")[:, 2].mean() < a0[:, 2].mean() - 0.01  # both fall
    assert c.positions("c")[:, 2].mean() < c0[:, 2].mean() - 0.01


def test_mixed_groups_slice_the_water_between_their_parts():
    class Part:
        def __init__(self, n):
            self.n, self.flow, self.j = n, None, np.full((n, 3), float(n))

        def surface(self):
            return np.zeros((self.n, 3)), np.zeros((self.n, 3)), np.zeros((0, 3), int), np.zeros(0)

        def set_surface_flow(self, source, flow):
            self.flow = flow

        def surface_impulses(self, target):
            return self.j

    class Dry:
        def surface(self):
            return np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((0, 3), int), np.zeros(0)

    g = ClothGroups.__new__(ClothGroups)
    g.parts = {"unified": Part(3), "zozo": Dry(), "vbd": Part(4)}
    g.order = ["unified", "zozo", "vbd"]
    wet, u = np.arange(9.0), np.arange(27.0).reshape(9, 3)
    g.set_surface_flow("water", (1000.0, 0.02, wet, u))
    assert list(g.parts["unified"].flow[2]) == [0, 1, 2] and list(g.parts["vbd"].flow[2]) == [5, 6, 7, 8]
    j = g.surface_impulses("water")
    assert j.shape == (9, 3) and (j[:3] == 3).all() and (j[3:5] == 0).all() and (j[5:] == 4).all()


def test_auto_falls_back_to_vbd_when_the_unified_build_refuses(monkeypatch):
    from orrunfx.core.simulation import Simulation
    from orrunfx.solvers import cloth_unified

    if not cloth_unified.available()[0]:
        pytest.skip(cloth_unified.available()[1])

    def refuse(self, scene, device):
        raise ValueError("the unified cloth solver can't take colliders of type ['cylinder'] yet")

    monkeypatch.setattr(cloth_unified.UnifiedClothSolver, "build", refuse)
    alone = Simulation(scene(tunic("a", 0.0)))  # one group: the scene-wide path
    assert type(alone.solvers["cloth"]).__name__ == "ClothSolver" and "VBD took" in alone.cloth_plan.notes[-1]
    mixed = Simulation(scene(tunic("a", 0.0), tunic("c", 5.0, pin="zozo")), cloth_backend=None)
    if isinstance(mixed.solvers["cloth"], ClothGroups):  # zozo installed: the unified part became VBD
        assert type(mixed.solvers["cloth"].parts["unified"]).__name__ == "ClothSolver"
