# SPDX-License-Identifier: GPL-3.0-or-later
"""Copies that stay light: their real geometry is what copying by hand gives, and nothing on the way loses them."""

import pickle

import numpy as np
import pytest

from orrunfx.core import instances as I
from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.geometry import Geometry
from orrunfx.core.nodecache import read_file, write_file


def tri(size=1.0):
    g = Geometry.from_polys(np.array([[0, 0, 0], [size, 0, 0], [0, size, 0]]), np.array([[0, 1, 2]]))
    g.set_attrib("point", "N", np.tile([0.0, 0, 1], (3, 1)))
    return g


def forest(n=5):
    rng = np.random.default_rng(3)
    pts = Geometry.from_points(rng.random((n, 3)) * 9)
    pts.set_attrib("point", "Cd", rng.random((n, 3)))
    A = rng.normal(size=(n, 3, 3))
    return I.make(pts, [tri(), tri(2.0)], np.arange(n) % 2, A), A


def test_real_copies_are_the_things_turned_and_moved():
    g, A = forest()
    r = I.realize(g)
    assert r.count("prim") == 5 and r.count("point") == 15 and not r.refs and not r.has_attrib("point", I.REF)
    want = np.sort(np.concatenate([tri(1.0 + k % 2).P @ A[k].T + g.P[k] for k in range(5)]), axis=0)
    np.testing.assert_allclose(np.sort(r.P, axis=0), want, atol=1e-12)
    # the point's colour is on its copy, normals stay square to the faces, mirrored ones too
    tris, _own = r.triangles()
    a, b, c = (r.P[tris[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    np.testing.assert_allclose(n / np.linalg.norm(n, axis=1, keepdims=True), r.read("point", "N")[tris[:, 0]], atol=1e-9)
    assert {tuple(x) for x in r.read("point", "Cd")} == {tuple(x) for x in g.read("point", "Cd")}


def test_copies_survive_joining_deleting_saving_and_nesting(tmp_path):
    g, _ = forest()
    both = Geometry.merge([tri(), g, g])
    assert I.realize(both).count("prim") == 11 and len(both.refs) == 4
    half = g.delete("point", np.arange(5) > 1)
    assert I.realize(half).count("prim") == 2
    nested = I.make(Geometry.from_points(np.array([[0.0, 0, 0], [50, 0, 0]])), [g], 0, np.eye(3))
    assert I.real_count(nested) == 30 and I.realize(nested).count("point") == 30
    one = I.realize(nested, None, 1)
    assert one.count("point") == 10 and I.is_copy(one).all()
    np.testing.assert_allclose(np.sort(I.realize(one).P, 0), np.sort(I.realize(nested).P, 0), atol=1e-12)
    write_file(tmp_path / "a.bin", {"geometry": nested})
    for back in (read_file(tmp_path / "a.bin")["geometry"], pickle.loads(pickle.dumps(nested))):
        np.testing.assert_array_equal(I.realize(back).P, I.realize(nested).P)
    lo, hi = I.box_of(nested)
    P = I.realize(nested).P
    assert (lo <= P.min(0) + 1e-9).all() and (hi >= P.max(0) - 1e-9).all()


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene()
    return e


def chain(e, *nodes):
    """Nodes one after another on their geometry sockets: (type, name, params)."""
    last = None
    for t, name, p in nodes:
        e.create_node(t, name, p)
        if last:
            e.connect(last, "geometry", name, "geometry")
        last = name


def test_the_nodes(engine):
    e = engine
    chain(e, ("box_mesh", "box", {"size": (1.0, 1.0, 1.0)}))
    chain(e, ("grid", "floor", {}))
    e.create_node("instance_on_points", "copies", {"scale": (0.1, 0.1, 0.1)})
    e.connect("floor", "geometry", "copies", "points")
    e.connect("box", "geometry", "copies", "things")
    g = e.geometry("copies")
    n = g.count("point")
    assert I.is_copy(g).all() and n == e.geometry("floor").count("point")
    e.create_node("instance_transform", "up", {"move": (0.0, 0.0, 5.0), "rotation": (0.0, 0.0, 90.0)})
    e.connect("copies", "geometry", "up", "geometry")
    np.testing.assert_allclose(e.geometry("up").P[:, 2], g.P[:, 2] + 0.5)  # along its own, smaller, axes
    e.set_node_param("up", "space", "scene")
    np.testing.assert_allclose(e.geometry("up").P[:, 2], g.P[:, 2] + 5.0)
    np.testing.assert_allclose(e.geometry("up").P[:, 0], -g.P[:, 1], atol=1e-6)
    # a node that knows nothing of copies gets their real faces
    e.create_node("scatter", "dots", {"count": 100})
    e.connect("up", "geometry", "dots", "geometry")
    assert abs(e.geometry("dots").P[:, 2] - 5).max() < 0.06
    # the box round each copy, read as a value
    e.create_node("instance_info", "info", {})
    e.create_node("value_store", "keep", {"name": "high"})
    e.connect("up", "geometry", "keep", "geometry")
    e.connect("info", "high", "keep", "value")
    np.testing.assert_allclose(e.geometry("keep").read("point", "high") - e.geometry("up").P, 0.05, atol=1e-6)
    e.create_node("instance_to_points", "plain", {})
    e.connect("up", "geometry", "plain", "geometry")
    assert not e.geometry("plain").refs and e.geometry("plain").count("point") == n
    e.create_node("instance_set_transform", "home", {})
    e.connect("up", "geometry", "home", "geometry")
    assert abs(I.realize(e.geometry("home")).P).max() == pytest.approx(0.5)
    e.create_node("instance_realize", "real", {})
    e.connect("up", "geometry", "real", "geometry")
    whole = e.geometry("real")
    assert whole.count("prim") == 6 * n
    # split and put together again
    e.create_node("instance_split", "split", {})
    e.create_node("value_position", "which", {})
    e.connect("real", "geometry", "split", "geometry")
    e.connect("which", "index", "split", "group")
    s = e.geometry("split")
    assert s.count("point") == 6 * n and I.realize(s).count("prim") == 6 * n
    e.connect("box", "geometry", "home", "geometry")
    with pytest.raises(CommandError, match="there are none here"):
        e.geometry("home")


def test_a_look_on_copies_goes_on_every_thing(engine):
    from orrunfx.core.look_nodes import looks_on

    e = engine
    chain(e, ("box_mesh", "box", {}))
    e.create_node("instance_make", "one", {})
    e.connect("box", "geometry", "one", "things")
    e.create_node("look_surface", "paint", {})
    e.create_node("look_output", "look", {"name": "red"})
    e.connect("paint", "shader", "look", "shader")
    e.connect("one", "geometry", "look", "geometry")
    g = e.geometry("look")
    assert len(g.refs) == 1 and len(looks_on(g)) == 1
    r = I.realize(g)
    assert set(r.read("prim", "look")) == set(looks_on(r))


def test_copies_take_random_turns_and_sizes_and_their_points_size():
    def cook(n=6, **p):
        e = Engine()
        e.create_node("grid", "g", {"rows": 2, "columns": n})
        e.create_node("box_mesh", "ball")
        e.create_node("instance_on_points", "copies", p)
        e.connect("g", "geometry", "copies", "points")
        e.connect("ball", "geometry", "copies", "things")
        return I.matrices(e.geometry("copies"))[:, :3, :3]

    plain = cook()
    np.testing.assert_allclose(plain, np.broadcast_to(np.eye(3), plain.shape))
    M = cook(random_turn=360.0, random_size=0.5)
    size = np.cbrt(np.linalg.det(M))
    assert size.min() >= 0.5 and size.max() <= 1.5 and size.std() > 0.1
    np.testing.assert_allclose(M[:, 2, 2], size)  # they turn about their own upright
    assert (M[:, 0, 1] / size).std() > 0.3
    np.testing.assert_array_equal(M, cook(random_turn=360.0, random_size=0.5))
    assert not np.allclose(M, cook(random_turn=360.0, random_size=0.5, seed=1))
    k = len(M)
    np.testing.assert_allclose(cook(n=12, random_turn=360.0, random_size=0.5)[:k], M)  # more points: the first keep theirs
