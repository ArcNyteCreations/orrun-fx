# SPDX-License-Identifier: GPL-3.0-or-later
"""Copies reach the renderer as one mesh and its places, and mean the same as the same things laid out."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("orrunrender")
from orrunfx.core import nodegraph  # noqa: F401  (first: the nodes import each other)
from orrunfx.core import instances as I
from orrunfx.core import looks as L
from orrunfx.core import values as V
from orrunfx.core.geometry import Geometry
from orrunfx.core.look_nodes import put
from orrunfx.render import orrun as O


def thing(attrs=("obj_random", "tint")):
    g = Geometry.from_polys(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]), [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    c = V.attr("obj_random", 1) * V.attr("tint", 3)
    return put(g, L.dump(L.Shader([L.Lobe(V.vec(1.0, 1.0, 1.0), {"base": V.to(c, 3)})])))


def spread(n, refs, seed=1, **attrs):
    rng = np.random.default_rng(seed)
    g = Geometry.from_points(rng.uniform(-5, 5, (n, 3)))
    for k, v in attrs.items():
        g.set_attrib("point", k, v)
    q, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    return I.make(g, refs, rng.integers(0, len(refs), n), q * rng.uniform(0.5, 2, (n, 1, 1)))


def laid(shot):
    """Every triangle with what its look reads, in an order of its own."""
    rows = []
    for m in shot.meshes:
        M = m.copies if m.copies is not None else np.eye(3, 4)[None]
        P = np.einsum("kij,nj->kni", M[:, :, :3], m.points) + M[:, None, :, 3]
        cols = [P]
        for name in ("obj_random", "tint"):
            v = m.copy_attrs[name] if name in m.copy_attrs else m.attrs[name]
            v = np.asarray(v, float).reshape(len(v), -1)
            cols.append(np.repeat(v[:, None], P.shape[1], 1) if name in m.copy_attrs else np.repeat(v[None], len(M), 0))
        t = np.concatenate(cols, 2)[:, m.triangles].mean(2).reshape(-1, sum(c.shape[2] for c in cols))
        rows.append(t)
    r = np.concatenate(rows)
    return r[np.lexsort(np.round(r, 5).T)]


@pytest.mark.parametrize("deep", [False, True])
def test_light_copies_are_the_same_as_laid_out(monkeypatch, deep):
    rng = np.random.default_rng(4)
    g = spread(30, [thing()], tint=rng.random((30, 3)))
    if deep:
        g = spread(12, [g, thing()], 2, tint=rng.random((12, 3)))
    a, b = O.Shot(SimpleNamespace()), O.Shot(SimpleNamespace())
    monkeypatch.setattr(O, "LIGHT_FROM", 0)
    O.geometry_items(a, "g", g)
    monkeypatch.setattr(O, "LIGHT_FROM", 10**9)
    O.geometry_items(b, "g", g)
    assert all(m.copies is None for m in b.meshes) and any(m.copies is not None for m in a.meshes)
    assert np.allclose(laid(a), laid(b), atol=1e-6)


def test_the_part_that_is_no_copy_stays(monkeypatch):
    monkeypatch.setattr(O, "LIGHT_FROM", 0)
    alone = Geometry.from_polys(np.eye(3), [[0, 1, 2]])
    g = Geometry.merge([alone, spread(9, [thing()], tint=np.ones((9, 3)))])
    rest, many = I.light(g, lambda t, k: True)
    assert rest.count("prim") == 1 and len(many) == 1 and len(many[0].M) == 9


def test_what_gives_light_is_laid_out(monkeypatch):
    monkeypatch.setattr(O, "LIGHT_FROM", 0)
    t = put(Geometry.from_polys(np.eye(3), [[0, 1, 2]]), L.dump(L.Shader(emit=V.vec(1.0, 1.0, 1.0))))
    s = O.Shot(SimpleNamespace())
    O.geometry_items(s, "g", spread(5, [t]))
    assert [m.copies for m in s.meshes] == [None] and len(s.meshes[0].triangles) == 5


def test_leaves_keep_their_colour_while_the_view_moves():
    """The moving view runs no material graphs: things that share one still show each its own colour, not black."""
    from orrunfx.core.commands import Engine
    from orrunfx.render.orrun import build_scene, shot_from_engine
    from orrunrender.slang.renderer import core_scene

    e = Engine()
    for kind in ("one oak", "one birch"):
        e.plants_add(kind)
    sc = build_scene(shot_from_engine(e), 32, 24)[0]
    before = [m.material for m in sc.meshes]
    core = core_scene(sc)[0]
    assert [m.material for m in sc.meshes] == before  # the shot itself is as it was
    leaves = [np.asarray(core.materials[m.material].albedo) for m in core.meshes if "reflect" in (m.attrs or {}) or "reflect" in (m.copy_attrs or {})]
    assert leaves and all(c[1] > 0.05 for c in leaves)
    assert len(core.materials) < len(sc.materials) + len(sc.meshes) + 1
