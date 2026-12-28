# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth that rips and is cut (solid/tear.py): the mesh work alone, then a hanging sheet through the whole simulation."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from orrunfx.solid.model import SolidModel, grid_cloth
from orrunfx.solid.tear import Part, Tears

N = 21


def _sheet(limit=0.12):
    x, t = grid_cloth(N, N, 0.8, 0.8, axis="xz")
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.add_cloth(x, t, 0.15, 2000.0, 1000.0, 1e-5)
    k = m.n
    m.add_vertices(np.repeat(x[:1], k, 0), np.zeros(k))
    rest = np.concatenate([x, np.repeat(x[:1], k, 0)])
    return m, Tears(m, [Part("a", 0, k, k, limit, 0.04)], rest, np.full(len(m.tri), 0.15))


def _pieces(tri, n) -> int:
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]]])
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]
    return len(np.unique(lab[tri[:, 0]]))


def test_a_blade_cuts_a_sheet_in_two_along_a_straight_line():
    m, t = _sheet(limit=0.0)
    x, v = m.x.copy(), np.zeros_like(m.x)
    t.before[...], t.looked = x, True
    a = 0.2
    R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    at = [(np.array([s, 0.0, -0.3 - 0.2 * s]), R) for s in np.linspace(-0.1, 1.0, 30)]
    for was, now in zip(at[:-1], at[1:], strict=True):
        t.look(x, v, [(["a"], np.array([0.01, 0.4, 0.02]), was, now)])
    assert _pieces(m.tri, m.n) == 2
    assert m.mass.sum() == pytest.approx(0.15 * 0.64) and m.tri_p[:, 4].sum() == pytest.approx(0.64)
    lips = np.flatnonzero(t.kind == 2)
    p = x[lips][:, [0, 2]].astype(float)
    fit = np.polyfit(p[:, 0], p[:, 1], 1)
    assert np.abs(np.polyval(fit, p[:, 0]) - p[:, 1]).max() < 3e-3 and fit[0] == pytest.approx(-0.2, abs=0.02)
    assert (np.sort(m.hinge[m.hinge[:, 0] >= 0], 1)[:, 1:] > np.sort(m.hinge[m.hinge[:, 0] >= 0], 1)[:, :-1]).all()


def test_a_short_blade_leaves_the_sheet_whole():
    m, t = _sheet(limit=0.0)
    x, v = m.x.copy(), np.zeros_like(m.x)
    t.before[...], t.looked = x, True
    I = np.eye(3)
    far = [(np.array([s, 0.5, -0.3]), I) for s in (-0.1, 1.0)]  # it passes 10 cm in front of the cloth
    assert not t.look(x, v, [(["a"], np.array([0.01, 0.4, 0.02]), *far)]) and not t.used.any()


def test_a_pull_rips_square_to_itself_and_only_past_the_limit():
    m, t = _sheet()
    x, v = m.x.copy(), np.zeros_like(m.x)
    x[: N * N, 0] *= 1.10
    assert not t.look(x, v)
    x[: N * N, 0] *= 1.10
    assert t.look(x, v) and t.used[0] > 0
    lips = np.flatnonzero((t.kind == 2) & (np.arange(m.n) >= N * N))
    around = [t.rest[m.tri[r]].mean(0) - t.rest[q] for q in lips for r in t.ring[q]]
    assert np.abs(np.array(around)[:, 0]).mean() > 0.01  # the two sides parted to the left and right


def test_reset_puts_it_back():
    m, t = _sheet()
    tri = m.tri.copy()
    x, v = m.x.copy(), np.zeros_like(m.x)
    x[: N * N, 0] *= 1.3
    assert t.look(x, v) and not np.array_equal(m.tri, tri)
    t.reset()
    assert np.array_equal(m.tri, tri) and not t.used.any() and (m.mass[N * N:] == 0).all()


def test_after_going_back_a_rip_starts_from_the_triangles_of_then():
    m, t = _sheet()
    x, v = m.x.copy(), np.zeros_like(m.x)
    tri, state = m.tri.copy(), {k: (a.copy() if isinstance(a, np.ndarray) else a) for k, a in vars(t).items() if isinstance(a, (np.ndarray, int, bool))}
    x[: N * N, 0] *= 1.3
    assert t.look(x, v)
    m.tri[...] = tri
    vars(t).update(state)
    t.after_restore()
    assert all(k in m.tri[j] for k, ts in t.ring.items() for j in ts)


def test_a_strap_pinned_over_a_length_leaves_the_spare_points_alone(vulkan):
    from orrunfx.core.simulation import Simulation
    from orrunfx.scene.scene import Attachment, Scene, Strap

    s = Scene()
    s.straps.append(Strap("belt", (0.0, 0.0, 1.0), (0.5, 0.0, 1.0), tear=1.0))
    s.attachments.append(Attachment("belt", "start", "world", length=0.05))
    sim = Simulation(s)
    c = sim.solvers["cloth"]
    o = c.objects["belt"]
    ids = c.select("belt", "start", 0.05)
    assert o["spare"] and max(ids) < o["start"] + o["count"] - o["spare"]
    sim.close()


def _hanging(resolution=0.1, **k):
    from orrunfx.scene.scene import AnimatedBox, Attachment, Garment, Keyframe, Panel, Scene

    s = Scene()
    s.garments.append(Garment("flag", resolution=resolution, sew_time=0.0, panels=[Panel(
        name="f", outline=[(0, 0), (0.8, 0), (0.8, 0.8), (0, 0.8)], material="cotton", position=(-0.4, 0, 1.0), rotation=(90, 0, 0))], **k))
    s.attachments.append(Attachment("flag", "f:2", "world"))
    s.animated_boxes.append(AnimatedBox("sword", (0.01, 0.4, 0.02), keys=[
        Keyframe(0, (-0.75, 0, 1.6), (0, -25, 0)), Keyframe(0.1, (0.75, 0, 1.25), (0, -25, 0))]))
    return s


def test_a_sword_cuts_a_hanging_sheet_and_the_run_resumes_the_same(vulkan):
    from orrunfx.core import checkpoint as K
    from orrunfx.core.simulation import Simulation

    s = _hanging(cut_by="sword")
    a = Simulation(s)
    c = a.solvers["cloth"]
    whole = c.triangles("flag").copy()
    a.step(2)
    arrays, scalars = K.snapshot(a)
    a.step(3)
    tri = c.triangles("flag")
    assert _pieces(tri, len(c.positions("flag"))) == 2
    x = c.positions("flag")
    assert np.isfinite(x).all() and x[:, 2].min() < 0.99 and x[:, 2].min() > 0.5  # the lower half falls
    b = Simulation(s)
    K.resume(b, arrays, scalars)
    b.step(3)
    assert np.array_equal(b.solvers["cloth"].triangles("flag"), tri)
    assert np.array_equal(b.solvers["cloth"].positions("flag"), x)
    c.reset()
    assert np.array_equal(c.triangles("flag"), whole)
    a.close()
    b.close()


def test_the_cache_keeps_the_torn_triangles(tmp_path, vulkan):
    from orrunfx.core.cloth_view import gather
    from orrunfx.core.commands import Engine

    e = Engine()
    e.scene = _hanging(tear=1.0, cut_by="sword")
    e.step(1)
    first = gather(e)["flag"]
    e.step(3)
    last = gather(e)["flag"]
    assert len(first["triangles"]) == len(last["triangles"]) and not np.array_equal(first["triangles"], last["triangles"])
    assert last["panels"][0][0] == "f"


def _pulled(far, **k):
    """A flag held by its top edge whose lower one is pulled down ``far`` metres in 0.4 s."""
    from orrunfx.scene.scene import AnimatedBox, Attachment, Garment, Keyframe, Panel, Scene

    s = Scene()
    s.garments.append(Garment("flag", sew_time=0.0, tear=1.0, panels=[Panel(
        name="f", outline=[(0, 0), (0.8, 0), (0.8, 0.8), (0, 0.8)], material="cotton", position=(-0.4, 0, 1.0), rotation=(90, 0, 0))], **k))
    s.attachments.append(Attachment("flag", "f:2", "world"))
    if far:
        s.animated_boxes.append(AnimatedBox("bar", (0.5, 0.02, 0.02), keys=[Keyframe(0, (0, 0, 1.0)), Keyframe(0.4, (0, 0, 1.0 - far))]))
        s.attachments.append(Attachment("flag", "f:0", "bar"))
        s.coupling = [{"source": s.animated_boxes[0].solver, "target": "cloth", "mode": "one_way"}]
    return s


def test_a_hard_pull_rips_a_sheet_in_two_not_to_shreds(vulkan):
    from orrunfx.core.simulation import Simulation

    a = Simulation(_pulled(0.3, resolution=0.05))
    a.step(14)
    c = a.solvers["cloth"]
    t = c.triangles("flag")
    n = len(c.positions("flag"))
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]])
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]
    big = np.sort(np.bincount(lab[t[:, 0]]))[::-1]
    a.close()
    # it may give way along the held edge, which leaves one row of 26 triangles there: a whole strip, not a shred
    assert big[1] >= 26 and big[:3].sum() > 0.95 * len(t)


def test_playing_again_after_reset_rips_the_same(vulkan):
    from orrunfx.core.simulation import Simulation

    s = _hanging(cut_by="sword")
    a = Simulation(s)
    c = a.solvers["cloth"]
    a.step(5)
    t, x = c.triangles("flag").copy(), c.positions("flag").copy()
    a.reset()
    a.step(5)
    assert np.array_equal(c.triangles("flag"), t) and np.array_equal(c.positions("flag"), x)
    a.close()


def test_cloth_that_can_tear_needs_no_other_body(vulkan):
    from orrunfx.core.simulation import Simulation

    a = Simulation(_pulled(0, resolution=0.1))
    a.step(2)
    assert np.isfinite(a.solvers["cloth"].positions("flag")).all()
    a.close()


def test_metal_keeps_the_shape_it_was_stretched_to_when_a_blade_moves_its_points():
    """A sheet stretched for good rests where it is; moving a point within it leaves it at rest."""
    m, t = _sheet()
    m.tri_m = np.zeros((len(m.tri), 4), np.float32)
    m.tri_m[:, 0] = 1.0
    stretch = np.array([[1.2, 0.1], [0.1, 0.9]])
    axes = np.linalg.svd(t.rest[m.tri[0]] - t.rest[m.tri[0]].mean(0))[2][:2]
    x = (t.rest @ axes.T) @ stretch @ axes
    u, w, _, D = t._frames(t.ids)
    way = np.stack([u, w], 1) @ axes.T  # each triangle's own axes in the sheet's
    now = D.reshape(-1, 2, 2) @ way @ np.linalg.inv(stretch) @ np.swapaxes(way, 1, 2)
    m.tri_p[t.ids, :4] = now.reshape(-1, 4)

    def off(ids):
        X = np.stack([x[m.tri[ids, 1]] - x[m.tri[ids, 0]], x[m.tri[ids, 2]] - x[m.tri[ids, 0]]], 2)
        F = X @ m.tri_p[ids, :4].reshape(-1, 2, 2)
        return np.abs(np.swapaxes(F, 1, 2) @ F - np.eye(2)).max()

    assert off(t.ids) < 1e-5
    q = next(q for q in range(m.n) if len(t.ring.get(q, ())) >= 5)
    o = next(int(v) for v in m.tri[t.ring[q][0]] if v != q)
    ids = np.array(t.ring[q])
    before = m.tri_p[ids, :4].copy()
    assert t._snap(q, 0.6 * t.rest[q] + 0.4 * t.rest[o], x, np.zeros_like(x), 1.0)
    assert np.abs(m.tri_p[ids, :4] - before).max() > 1.0
    assert off(t.ids) < 1e-5
