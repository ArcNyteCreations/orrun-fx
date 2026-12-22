# SPDX-License-Identifier: GPL-3.0-or-later
"""The Slang fibre solver against the Warp one it was ported from: the same fibres, step for step."""

import numpy as np
import pytest
import warp as wp

pytest.importorskip("slangpy")

from orrunfx.coupling.liquid import LiquidField  # noqa: E402
from orrunfx.hair.cloth_contact import ClothContact  # noqa: E402
from orrunfx.hair.contact import ContactParams  # noqa: E402
from orrunfx.hair.solver import FibreParams, FibreSolver, SdfGrid, _has_sim_device  # noqa: E402
from orrunfx.hair.strands import Strands  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _device():
    if not _has_sim_device():
        pytest.skip("no Vulkan device")


def tuft(k=5, n=12, length=0.06, gap=0.003):
    """k x k straight hairs hanging down with a small lean."""
    r = np.array([[gap * i, gap * j, 0.0] for i in range(k) for j in range(k)])
    down = np.stack([np.linspace(0, 0.01, n), np.zeros(n), -np.linspace(0, length, n)], 1)
    S, m = k * k, k * k * n
    return Strands((r[:, None] + down[None]).reshape(-1, 3).astype(np.float32), np.full(S, n, np.int32), np.full(m, 40e-6, np.float32),
                   np.tile([1.0, 0.0, 0.0], (m, 1)).astype(np.float32), np.array(["hair"] * S, object),
                   np.full((S, 3), -1, np.int64), np.zeros((S, 3), np.float32), np.arange(S))


def both(params, drive=None, frames=8, body=None):
    out = []
    for engine in ("warp", "slang"):
        s = FibreSolver(tuft(), params, body=body, device="cpu", engine=engine)
        for f in range(frames):
            if drive is not None:
                drive(s, f, engine)
            s.step(1.0 / 24.0)
        out.append(s)
    a, b = out
    moved = np.linalg.norm(a.points() - a._P0, axis=2).max()
    assert moved > 1e-3, "the test needs fibres that move"
    return a, b, np.linalg.norm(a.points() - b.points(), axis=2).max()


@pytest.mark.parametrize("params", [
    FibreParams(wind=(2.0, 1.0, 0.0), hold=0.3), FibreParams(wind=(2.0, 1.0, 0.0), air=1.0, drag=0.0, hold=0.3),
    FibreParams(wind=(2.0, 1.0, 0.0), hold=0.3, hair_contact=ContactParams(friction=0.3, volume=1000.0))],
    ids=["wind", "air", "hair on hair"])
def test_the_same_fibres(params):
    assert both(params)[2] < 5e-6


def test_the_same_on_a_moving_body():
    P = tuft().grid().reshape(-1, 3)
    c, ax = P.min(0) - [0, 0, 0.02], np.linspace(-0.2, 0.2, 41)
    X = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1)
    body = SdfGrid((np.linalg.norm(X - c, axis=-1) - 0.03).astype(np.float32), np.full(3, -0.2), 0.01)
    turn = lambda s, f, _: s.move_rigidly([0.002 * f, 0, 0], [0, 0, np.sin(0.02 * f), np.cos(0.02 * f)])  # noqa: E731
    assert both(FibreParams(hold=0.3), turn, body=body)[2] < 5e-4  # contact switches on at a hair's breadth


def test_the_same_under_cloth():
    P = tuft().grid().reshape(-1, 3)
    lo, hi = P.min(0) - 0.05, P.max(0) + 0.05
    # a sheet just under the free ends, across the fibres, which push against it
    tip = tuft().grid()[0, -1] - tuft().grid()[0, 0]
    axis = int(np.argmax(np.abs(tip)))
    u, w = [k for k in range(3) if k != axis]
    at = P[:, axis].min() + 0.8 * (P[:, axis].max() - P[:, axis].min())
    q = np.zeros((4, 3))
    q[:, axis] = at
    q[:, u] = [lo[u], hi[u], hi[u], lo[u]]
    q[:, w] = [lo[w], lo[w], hi[w], hi[w]]
    push = np.zeros(3)
    push[axis] = -0.05

    def sweep(s, f, engine):
        if s.cloth is None:
            s.cloth = ClothContact("cpu", engine=engine)
        s.cloth.set_surface(q + push * f / 24.0, np.tile(push, (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]), np.full(2, 1e-3))

    a, b, diff = both(FibreParams(wind=(3.0, 3.0, 3.0), hold=0.3), sweep)
    assert a.cloth.hits > 0 and abs(a.cloth.hits - b.cloth.hits) <= 0.02 * a.cloth.hits
    assert diff < 5e-4
    fa, fb = a.cloth.forces().sum(0), b.cloth.forces().sum(0)
    assert np.linalg.norm(fa - fb) < 0.02 * np.linalg.norm(fa)


def test_the_same_in_water():
    P = tuft().grid().reshape(-1, 3)
    lo, hi = P.min(0) - 0.03, P.max(0) + 0.03
    x = np.random.default_rng(0).uniform(lo, hi, (4000, 3)).astype(np.float32)
    keep = {}

    def soak(s, f, engine):
        if f == 0:
            keep[engine] = pts = wp.array(x, dtype=wp.vec3, device="cpu")
            keep[engine, "g"] = g = wp.HashGrid(64, 64, 64, device="cpu")
            g.build(pts, 0.02)
            v = wp.array(np.tile(np.float32([0.3, 0.1, 0.0]), (len(x), 1)), dtype=wp.vec3, device="cpu")
            s.set_liquid_field(LiquidField(g.id, pts, v, 0.02, 1000.0 * float(np.prod(hi - lo)) / len(x), 1000.0))

    a, b, diff = both(FibreParams(air=1.0), soak, frames=4)
    assert np.allclose(a.wet.wetness(a.S, a.n), b.wet.wetness(b.S, b.n), atol=1e-5) and a.wet.wetness(a.S, a.n).max() > 0.9
    assert diff < 1e-5  # out of the water clumps pull, and a push of 1e-7 m grows to a different clump


def test_a_rewound_hood_over_hair_runs_again_like_the_first_time():
    """A reset makes new fibre solvers: the cloth contact, made of the old ones' GPU buffers, is not carried over."""
    from types import SimpleNamespace

    from orrunfx.solvers.hair import HairSolver

    s = HairSolver()
    s.device, s.fps = "cpu", 24.0
    s.objects = [SimpleNamespace(name="mane", substeps=1)]
    p = FibreParams(hold=0.3)
    s._grooms = {"mane": (tuft(), None)}
    s.solvers = {"mane": FibreSolver(tuft(), p, device="cpu", engine="slang")}
    P = tuft().grid().reshape(-1, 3)
    lo, hi = P.min(0) - 0.05, P.max(0) + 0.05
    z = lo[2] + 0.05 + 0.01  # a sheet across the free ends, rising
    q = np.array([[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]])
    runs = []
    for _ in range(2):
        s.reset()
        assert s.solvers["mane"].cloth is None
        for f in range(3):
            s.set_surface("cloth", (q + [0, 0, 0.1 * f / 24.0], np.tile([0, 0, 0.1], (4, 1)),
                                    np.array([[0, 1, 2], [0, 2, 3]]), np.full(2, 1e-3)))
            s.step(1.0 / 24.0)
        assert s.solvers["mane"].cloth.hits > 0
        runs.append(s.solvers["mane"].points().copy())
    assert np.array_equal(*runs)


def test_hair_in_water_smoke_and_cloth_resumes_bit_for_bit():
    """A resumed shot goes on as a straight one, the fibres and what they borrow from (the water, the smoke) alike."""
    from test_hair_cloth import _hood

    from orrunfx.core import checkpoint

    def shot():
        e = _hood(False)  # hair under a hood, nothing wired
        e.scene.settings.cloth_backend = "auto"
        e.create_object("liquid_body", "water", lo=[-0.15, -0.15, 0.85], hi=[0.15, 0.15, 0.95], cell=0.05)
        e.create_object("gas_domain", "air", lo=[-0.4, -0.4, 0.6], hi=[0.4, 0.4, 1.4], voxel_size=0.1)
        e.create_object("gas_source", "smoke", center=[0, 0, 0.8], size=[0.1, 0.1, 0.1])
        e.build()
        return e

    a, b = shot(), shot()
    a.step(3)
    assert {r.source for r in a.sim.coupler.rules if r.target == "hair"} == {"gas", "liquid", "cloth"}
    saved = checkpoint.snapshot(a.sim)
    a.step(2)
    checkpoint.resume(b.sim, *saved)
    b.step(2)
    mane = b.sim.solvers["hair"].solvers["mane"]  # its recordings hold the cloth's tree they were made for
    assert mane.sim.made_for[0] is mane.cloth.mesh.bvh
    for read in (lambda s: s["hair"].solvers["mane"].points(), lambda s: s["liquid"].c.read("x"),
                 lambda s: s["cloth"].positions("hood")):
        assert np.array_equal(read(a.sim.solvers), read(b.sim.solvers))
