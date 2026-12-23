# SPDX-License-Identifier: GPL-3.0-or-later
"""Pieces that break again where something hits them (rigid/breaker.py; docs/plans/destruction-film.md B1-B5)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import checkpoint
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Breakable, RigidBox, Scene
from orrunfx.solvers.rigid_slang import SlangRigidSolver

pytestmark = pytest.mark.usefixtures("vulkan")
H = 1.0 / 1152


def scene(speed=20.0, breaks=2, gravity=(0.0, 0.0, 0.0), **kw) -> Scene:
    s = Scene()
    s.settings.gravity = gravity
    s.settings.sleep = False
    s.rigid_boxes.append(RigidBox("ball", (0.02, -0.3, 1.02), (0.06, 0.06, 0.06), density=7000.0, velocity=(0.0, speed, 0.0)))
    s.breakables.append(Breakable("slab", (0.0, 0.0, 1.0), (0.4, 0.05, 0.3), pieces=6, breaks=breaks, anchored=False, seed=3, **kw))
    return s


def solver(s: Scene) -> SlangRigidSolver:
    r = SlangRigidSolver()
    r.build(s, "cpu")
    return r


def momentum(r) -> tuple[np.ndarray, float]:
    c = r.core
    on = (c.read("held", np.int32)[: c.nb] & 4) == 0
    v = c.read("v").reshape(-1, 6)[on].astype(float)
    return (c.mass[on, None] * v[:, :3]).sum(0), float(0.5 * (c.mass[on, None] * v[:, :3] ** 2).sum())


def test_a_hit_breaks_a_piece_and_keeps_its_mass_and_momentum():
    r = solver(scene())
    c = r.core
    mass = c.mass[: c.made].sum()
    b = r.breaker
    seen, whole = [], b._cut

    def cut(*args):  # what the cut itself does (a hard blow loses some in the solver, whole or not)
        before = momentum(r)
        whole(*args)
        seen.append((before, momentum(r)))

    b._cut = cut
    r.step_many(H, 60)
    assert b.cuts and len(b.dead) == len(b.cuts)
    on = (c.read("held", np.int32)[: c.nb] & 4) == 0
    assert c.mass[on].sum() == pytest.approx(mass, rel=1e-5)
    for (p0, e0), (p1, e1) in seen:
        assert p1 == pytest.approx(p0, abs=1e-5 * np.linalg.norm(p0))
        assert e1 <= e0 * (1 + 1e-5) + 0.01 * mass  # (turning becomes moving, no faster than 0.14 m/s here)
    for cut in b.cuts:  # a part of the volume is a part of the piece
        kids = [b.pieces[cut.first + i] for i in range(cut.count)]
        assert sum(k.volume for k in kids) == pytest.approx(b.pieces[cut.body].volume, rel=0.02)
        at = np.array(cut.at)
        near = min(np.linalg.norm(k.centre - at) for k in kids)
        assert near < 0.7 * b.pieces[cut.body].volume ** (1 / 3)
    st = r.stats()["breakables"]["slab"]
    assert st["pieces"] == on.sum() - 1 and st["broke_again"] == len(b.cuts)


def test_a_soft_touch_and_a_slab_at_rest_break_nothing():
    r = solver(scene(speed=0.05))
    r.step_many(H, 300)
    assert not r.breaker.cuts
    r = solver(scene(speed=0.0, gravity=(0.0, 0.0, -9.81)))
    r.core.write("x", np.concatenate([r.core.read("x").reshape(-1, 3)[:, :2], r.core.read("x").reshape(-1, 3)[:, 2:] - 0.699], 1))
    r.step_many(H, 200)
    assert not r.breaker.cuts


def test_levels_and_room_are_the_limit():
    r = solver(scene(speed=60.0, breaks=1))
    r.step_many(H, 60)
    assert r.breaker.cuts and max(r.breaker.level.values()) == 1
    r = solver(scene(speed=60.0, breaks=4, max_pieces=14))
    r.step_many(H, 60)
    assert 0 < len(r.core.bodies) - r.core.made <= 14 - 4


def test_a_run_repeats_and_batches_do_not_matter():
    a, b = solver(scene()), solver(scene())
    a.step_many(H, 48)
    for _ in range(16):
        b.step_many(H, 3)
    assert a.breaker.cuts == b.breaker.cuts
    assert np.array_equal(a.core.read("x"), b.core.read("x"))
    a.reset()
    assert not a.breaker.cuts
    a.step_many(H, 48)
    assert np.array_equal(a.core.read("x"), b.core.read("x"))


def test_a_checkpoint_after_a_cut_resumes_to_the_bit():
    a = solver(scene(shards=2000.0))
    a.step_many(H, 36)
    assert a.breaker.cuts
    a.core.before_checkpoint()
    a.shards.before_checkpoint()
    kept = a.core.ckpt.copy(), list(a.core.ckpt_sizes), a.core.parity, a.shards.ckpt.copy()
    a.step_many(H, 24)
    b = solver(scene(shards=2000.0))
    b.core.ckpt, b.core.ckpt_sizes, b.core.parity, b.shards.ckpt = kept
    b.core.after_restore()
    b.shards.after_restore()
    b.step_many(H, 24)
    assert a.breaker.cuts == b.breaker.cuts
    assert np.array_equal(a.core.read("x"), b.core.read("x"))
    assert np.array_equal(a.shards._read("state"), b.shards._read("state"))
    assert np.array_equal(a.shards._read("x"), b.shards._read("x"))


def test_a_frame_in_which_pieces_break_can_be_taken_back():
    """A render steps one frame ahead for its motion blur and back: also from before the first break, with dust in the air."""
    s = Scene()
    s.breakables.append(Breakable("wall", position=(0, 0, 0.6), half_extents=(0.5, 0.08, 0.6), material="concrete", pieces=20,
                                  impact=(0, 0.08, 0.7), shards=50, dust_cloud=1.0, breaks=1, max_pieces=80))
    s.rigid_boxes.append(RigidBox("ram", position=(0, 0.3, 0.7), half_extents=(0.12,) * 3, density=7800, velocity=(0, -12, 0)))
    sim = Simulation(s)
    rigid = sim.solvers["rigid"]
    state = checkpoint.snapshot(sim)
    ends = []
    for _ in range(2):
        sim.step(1)
        ends.append(np.array(rigid.body_transforms()))
        cuts = len(rigid.breaker.cuts)
        checkpoint.restore(sim, *state)
        assert cuts and not rigid.breaker.cuts
    assert np.array_equal(*ends)


def test_the_engine_records_draws_and_exports_what_broke(tmp_path):
    pytest.importorskip("orrunrender")
    pytest.importorskip("pxr")
    from orrunfx.core.commands import Engine
    from orrunfx.core.snapshot import snapshot
    from orrunfx.destruction import cuts
    from orrunfx.render import orrun

    e = Engine()
    e.scene.breakables, e.scene.rigid_boxes = [], []
    e.create_object("rigid_box", "ball", position=[0.02, -0.3, 1.02], half_extents=[0.06] * 3, density=7000.0, velocity=[0, 30, 0])
    e.create_object("breakable", "slab", position=[0, 0, 1], half_extents=[0.4, 0.05, 0.3], pieces=6, breaks=2, anchored="off", seed=3)
    e.start_recording()
    snaps = []
    for _ in range(3):
        e.step(1)
        snaps.append(snapshot(e))
    b = e.sim.solvers["rigid"].breaker
    assert b.cuts and cuts.from_array(snaps[-1].cuts) == b.cuts
    alive = cuts.tree_of(e.scene).alive(b.cuts)[0]
    assert set(alive) == set(b.pieces) - b.dead
    assert sum(p.volume for _, p in alive.values()) == pytest.approx(0.8 * 0.1 * 0.6, rel=0.02)
    # a frame before the break, drawn with the parts of the one after it: each part where it was in its piece
    tree = cuts.tree_of(e.scene)
    whole = tree.poses(snaps[0].bodies, cuts.from_array(snaps[0].cuts) if snaps[0].cuts is not None else [], b.cuts)
    assert np.isfinite(whole).all()
    shot = orrun.Shot(e.scene, snaps[-1])
    sc, notes = orrun.build_motion_scene(shot, 64, 36, 0.5, snaps[-2], None)
    m = next(m for m in sc.meshes if m.name == "slab")
    assert m.vertices_prev is not None and np.abs(m.vertices_prev - m.vertices).max() < 3.0
    path = tmp_path / "a.usda"
    e.export_cache(str(path))
    from pxr import Usd

    st = Usd.Stage.Open(str(path))
    first = st.GetPrimAtPath("/World/slab/piece_0000")
    assert first and len(list(st.GetPrimAtPath("/World/slab").GetChildren())) == len(b.pieces)


@pytest.mark.parametrize("breaks,through", [(0, False), (1, True)])
def test_a_slug_goes_through_the_pane_it_used_to_bounce_off(breaks, through):
    s = Scene()
    s.breakables.append(Breakable("pane", (0, 0, 0.8), (0.6, 0.005, 0.8), material="glass", pieces=160, impact=(0.05, 0, 0.95),
                                  impact_focus=1.6, breaks=breaks, max_pieces=700))  # fmt: skip
    s.rigid_boxes.append(RigidBox("slug", (0.05, -0.2, 0.95), (0.04, 0.04, 0.04), density=7800.0, velocity=(0, 20.0, 0)))
    r = solver(s)
    r.step_many(H, 48)
    y = float(r.body_transforms()[0, 1])
    v = float(r.core.read("v").reshape(-1, 6)[0, 1])
    assert (y > 0.1 and 5.0 < v < 20.0) if through else v < 0.0
    if through:  # shattered where it was hit, not knocked out whole
        broken = r.glue.broken_mask()
        assert 0.1 * len(broken) < broken.sum() < 0.9 * len(broken)


def test_a_cut_moves_nothing():
    """B2: no corner of a piece moves over 0.1 mm as it is cut (a concrete slab, whose hulls weigh more than it does)."""
    r = solver(scene())
    b, c, seen, whole = r.breaker, r.core, [], r.breaker._cut

    def cut(*args):
        n = len(b.cuts)
        before = c.read("x").reshape(-1, 3).astype(float), c.read("q").reshape(-1, 4).astype(float)
        whole(*args)
        x, q = c.read("x").reshape(-1, 3).astype(float), c.read("q").reshape(-1, 4).astype(float)
        for k in b.cuts[n:]:
            for i in range(k.first, k.first + k.count):
                v = c.bodies[i].hull.verts + c.x0[i]
                was = _placed(v - c.x0[k.body], before[0][k.body], before[1][k.body])
                seen.append(np.abs(_placed(v - c.x0[i], x[i], q[i]) - was).max())

    b._cut = cut
    r.step_many(H, 60)
    assert len(seen) > 4 and max(seen) < 1.0e-4


def _placed(v, x, q):
    t = 2.0 * np.cross(q[:3], v)
    return x + v + q[3] * t + np.cross(q[:3], t)


def test_parts_are_smaller_the_nearer_the_hit():
    """B1, over the cuts of a few hits."""
    near, far = [], []
    for seed in range(4):
        s = scene()
        s.breakables[0].seed = seed
        r = solver(s)
        r.step_many(H, 24)
        for k in r.breaker.cuts:
            kids = [r.breaker.pieces[k.first + i] for i in range(k.count)]
            d = np.array([np.linalg.norm(p.centre - np.array(k.at)) for p in kids])
            size = np.array([p.volume for p in kids]) ** (1 / 3)
            size /= size.mean()
            o = np.argsort(d)
            near += list(size[o[: len(o) // 2]])
            far += list(size[o[-(len(o) // 2):]])
    assert len(near) >= 12 and np.mean(near) < 0.95 * np.mean(far)


def test_a_loose_solid_in_one_piece_breaks_like_any_other():
    """Nothing is glued at the start: its shards, its dust and glue that gives are there once it breaks."""
    s = scene(shards=4000.0, bend=0.01)
    s.breakables[0].pieces = 1
    one = Simulation(s)
    a = one.solvers["rigid"]
    assert a.core.yields and a.shards is not None
    one.step(1)
    assert a.breaker.cuts
    saved = checkpoint.snapshot(one)
    one.step(1)
    assert a.shards.counts()["chunks"] > 10
    two = Simulation(s)
    b = two.solvers["rigid"]
    checkpoint.restore(two, *saved)
    two.step(1)
    assert np.array_equal(a.core.read("x"), b.core.read("x")) and np.array_equal(a.core.read("bdata"), b.core.read("bdata"))


def test_what_would_not_break_is_still_left_whole_after_a_resume():
    one, two = Simulation(scene()), Simulation(scene())
    a, b = one.solvers["rigid"], two.solvers["rigid"]
    a.breaker.keep.add(0 if 0 in a.breaker.pieces else next(b for b in a.breaker.pieces if b not in a.breaker.dead))
    checkpoint.restore(two, *checkpoint.snapshot(one))
    assert b.breaker.keep == a.breaker.keep
    assert all(b.breaker.crush()[i, 0] == 0 for i in b.breaker.keep)


def test_parts_go_on_moving_where_nothing_off_screen_is_frozen():
    """The room kept for parts is no body: relevance leaves it alone, so parts are not stopped when the rest thaws."""
    r = solver(scene())
    n = r.core.made
    assert len(r.regions()) == len(np.unique(r._region_of[:n])) and (r._region_of[n:] == -1).all()
    r.set_relevance(np.zeros(len(r.regions())))
    assert r.frozen_mask()[:n].all() and not r.frozen_mask()[n:].any()
    r.set_relevance(None)
    r.step_many(H, 60)
    assert r.breaker.cuts
    before = momentum(r)
    r.regions()
    r.set_relevance(np.ones(int(r._region_of.max()) + 1))
    assert momentum(r)[0] == pytest.approx(before[0]) and np.linalg.norm(before[0]) > 1.0


def test_spots_hold_for_pieces_that_break_again():
    """A strong place is as much stronger against being crushed, and in its parts' glue."""
    def limits(spots):
        r = solver(scene(spots=spots))
        return r, r.breaker.crush()[:, 0]

    _, plain = limits("")
    r, strong = limits('[{"at": [0, 0, 1], "radius": 9, "strength": 10}]')
    on = plain > 0
    assert on.any() and strong[on] == pytest.approx(10 * plain[on], rel=1e-3)
    assert r.breaker._spot(0, (0, 0, 1)) == pytest.approx(10) and r.breaker._spot(0, (50, 0, 0)) == 1.0


def test_shards_of_a_solid_in_one_piece_get_cells_of_their_size():
    s = scene(shards=400)
    s.breakables[0].pieces = 1
    r = solver(s)
    r.step_many(H, 60)
    assert r.breaker.cuts and r.shards is not None
    biggest = float(np.frombuffer(r.shards.b["facet"].to_numpy().tobytes(), np.float32).reshape(-1, 4)[:, 2].max())
    assert r.shards.cell >= 2 * biggest * 0.999 and biggest > 0.003
