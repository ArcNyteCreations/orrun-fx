# SPDX-License-Identifier: GPL-3.0-or-later
"""Field Import: a textured glTF or GLB prop in as a field with surface tiles (core/import_nodes.py)."""

import numpy as np
import pytest

pytest.importorskip("splatchar")
pytest.importorskip("PySide6.QtGui")

from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.core import import_nodes as IN  # noqa: E402

from orrunfx_gltf import CHECK, write_prop  # noqa: E402


@pytest.fixture
def cache(tmp_path, monkeypatch):
    d = tmp_path / "imports"
    monkeypatch.setenv("ORRUNFX_IMPORT_CACHE_DIR", str(d))
    # stores are found by content: a checker prop another test still holds would skip this test's bake (issue 478)
    IN._STORES.clear()
    return d


@pytest.mark.parametrize("glb", [False, True])
def test_import_bakes_tiles_and_reads_the_mesh(tmp_path, cache, glb):
    """A .gltf (files beside it) and a .glb (one file) import the same: Z-up, colour tiles of the checker, and a
    field whose distance is the mesh's (the box's faces at +-0.1 m)."""
    p = write_prop(tmp_path / "prop", glb=glb)
    e = Engine()
    o = e.field_import(str(p))
    assert o["node"] == "prop" and o["stores"] == 1 and o["tiles"] > 0
    f = e.field("prop")
    d = f.distance(np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.2]]))
    assert abs(d[0]) < 1e-3 and d[1] < -0.09 and abs(d[2] - 0.1) < 1e-3
    parts = IN.textured_parts(f)
    assert parts is not None and len(parts) == 1
    st = IN.store_of(f)
    assert IN.has_tiles(st) and set(st.refs[0].tile_channels) == {"colour", "roughmetal", "occlusion", "normal"}
    # the checker's colours on the +z face (glTF +y: turned Z-up)
    p_top = np.array([[x, y, 0.1] for x in np.linspace(-0.08, 0.08, 9) for y in np.linspace(-0.08, 0.08, 9)])
    c = st.sample("colour", p_top, np.tile([0.0, 0.0, 1.0], (len(p_top), 1)))
    near = [np.min(np.abs(c - np.asarray(k)).sum(1)) for k in CHECK]
    assert max(near) < 30, "both checker colours show on the top face"


def test_import_cache_and_errors(tmp_path, cache, monkeypatch):
    p = write_prop(tmp_path / "prop")
    IN.import_store(p)
    assert len(list(cache.iterdir())) == 1 and (next(cache.iterdir()) / IN.MESHES).is_file()
    IN._STORES.clear()
    from orrunfx.unified import materials as M

    monkeypatch.setattr(M, "import_parts", lambda *a, **k: pytest.fail("a cached import is baked again"))
    st, _ = IN.import_store(p)
    assert IN.has_tiles(st)
    e = Engine()
    with pytest.raises(CommandError, match="gltf"):
        e.field_import(str(tmp_path / "x.obj"))
    with pytest.raises(CommandError, match="no file"):
        e.field_import(str(tmp_path / "missing.glb"))
    with pytest.raises(CommandError, match="scale"):
        e.field_import(str(p), scale=0)


def test_textured_parts_follow_moves_and_unions_but_not_cuts(tmp_path, cache):
    p = write_prop(tmp_path / "prop")
    e = Engine()
    e.field_import(str(p), name="a")
    e.field_import(str(p), name="b")
    e.create_node("field_transform", "moved", {"translate": [1.0, 0.0, 0.0], "rotate": [0, 0, 90], "scale": 2.0})
    e.connect("b", "field", "moved", "field")
    e.create_node("field_boolean", "both", {"mode": "union"})
    e.connect("a", "field", "both", "a")
    e.connect("moved", "field", "both", "b")
    parts = IN.textured_parts(e.field("both"))
    assert parts is not None and len(parts) == 2
    m = parts[1][1]
    assert np.allclose(m[:, 3], [1, 0, 0]) and np.allclose(m[:, :3] @ [1, 0, 0], [0, 2, 0])
    e.create_node("field_boolean", "cut", {"mode": "subtract"})
    e.connect("a", "field", "cut", "a")
    e.connect("moved", "field", "cut", "b")
    assert IN.textured_parts(e.field("cut")) is None
    e.create_node("field_box", "plain", {"size": [0.1, 0.1, 0.1]})
    assert IN.textured_parts(e.field("plain")) is None


def test_compiled_core_reads_the_import_mesh(tmp_path, cache):
    """The compiled core evaluates an import as its triangles (a "mesh" node): same distance as the numpy twin."""
    from orrunfx.core import native
    from orrunfx.unified import sdf_native

    p = write_prop(tmp_path / "prop")
    e = Engine()
    e.field_import(str(p))
    f = e.field("prop")
    meshes: list = []
    prog = sdf_native.compile_model(f, meshes)
    assert prog is not None and len(meshes) == 1
    assert sdf_native.compile_model(f) is None  # meshes need a list to go into
    q = np.random.default_rng(0).uniform(-0.2, 0.2, (500, 3))
    from orrunfx.unified import meshsdf

    want = meshsdf.distance_np(*meshes[0], q)
    assert np.allclose(f.distance(q), want, atol=1e-6)  # the recipe's own read (the shape's twin)
    if native.wants("sdf_eval", None):
        got = sdf_native.distance(f, prog, None, meshes)(q)
        assert np.allclose(got, want, atol=1e-6)


def _off(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each point of ``a``'s distance to the nearest point of ``b``."""
    from scipy.spatial import cKDTree

    return cKDTree(b).query(a)[0]


@pytest.mark.parametrize("shell", [True, False])
def test_an_open_mesh_is_viewed_as_a_shell_without_phantom_sheets(tmp_path, cache, monkeypatch, shell):
    """An open box (no lid: open edges, like most game props) has no inside. Signed by the nearest face's side it
    grew sheets off its rim (the SciFi Helmet's shape-only view: 13% of its surface 2+ cm off the mesh); read as a
    shell a bake cell or so thick, its view keeps every wall and adds nothing. ``shell=False`` checks the test
    sees the old fault."""
    from orrunfx.core.field_nodes import view_bricks
    from orrunfx.unified.views import surface
    from orrunfx_gltf import box_mesh

    if not shell:
        monkeypatch.setattr(IN.StoreShape, "shell_halves", lambda self: [0.0] * len(self.open))
    e = Engine()
    e.field_import(str(write_prop(tmp_path / "cup", open_top=True)), name="cup")
    f = e.field("cup")
    assert IN.is_open(IN.load_meshes(IN.store_of(f).folder)[0][1])
    st = view_bricks(f, 48, False)
    P = surface(st).P
    V, _N, _UV, T = box_mesh(0.2, open_top=True)
    V = V.astype(np.float64) @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float).T  # Z-up, as imported
    rng = np.random.default_rng(1)
    t = rng.integers(0, len(T), 20000)
    u = rng.random((20000, 2))
    u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
    T = T.astype(np.int64)
    S = V[T[t, 0]] + u[:, :1] * (V[T[t, 1]] - V[T[t, 0]]) + u[:, 1:] * (V[T[t, 2]] - V[T[t, 0]])
    cell = float(st.cell)
    far = (IN.SHELL_CELLS + 1.0) * cell  # the shell's own offset and a cell of slack
    phantom = float((_off(P, S) > far).mean())  # view surface away from every wall
    missing = float((_off(S, P) > far).mean())  # walls the view lost
    if shell:
        assert phantom < 1e-3 and missing == 0.0, (phantom, missing)  # (a few points round the rim's corners)
    else:
        assert phantom > 0.01 or missing > 0.01, (phantom, missing)


def test_a_closed_mesh_keeps_its_inside(tmp_path, cache):
    """The checker box is closed: no shell, so its view is a solid box (the centre inside)."""
    from splatchar.model.recipe import EXTERNALS

    from orrunfx.core.field_nodes import view_bricks

    e = Engine()
    e.field_import(str(write_prop(tmp_path / "prop")))
    f = e.field("prop")
    shape = EXTERNALS[f.nodes[f.root]["ref"]]
    assert shape.open == [False] and shape.shell_halves() == [0.0]
    st = view_bricks(f, 32, False)
    assert st.sample_sdf(np.zeros((1, 3)))[0] < -0.05
