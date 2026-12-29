# SPDX-License-Identifier: GPL-3.0-or-later
"""Import Model: a textured glTF or GLB prop in as a field with surface tiles (core/import_nodes.py)."""

import numpy as np
import pytest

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
    assert max(near) < 30, "both checker colors show on the top face"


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


@pytest.mark.parametrize("step", [1, 2, 3])
def test_a_first_import_names_its_steps_and_stops_at_any(tmp_path, cache, step):
    from orrunfx.core import progress

    p = write_prop(tmp_path / "prop")
    e = Engine()
    before, seen = e.scene.to_dict(), []

    def ours() -> bool:
        return bool(seen) and seen[-1][:2] == (step, 3)

    with progress.reporting(lambda *_: seen.append(progress.where() or (0, 0, ""))), pytest.raises(progress.Stopped):
        with progress.reporting(progress.current(), ours, nodes=True):
            e.field_import(str(p))
    assert ours() and e.scene.to_dict() == before
    assert step == 3 or not cache.exists() or not list(cache.iterdir())  # (one that was already baked stays in the cache)
    IN._STORES.clear()
    assert e.field_import(str(p))["stores"] == 1  # the next one is not in its way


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

    want = meshsdf.distance(*meshes[0])[0](q)
    assert np.allclose(f.distance(q), want, atol=1e-6)  # the recipe's own read
    assert np.allclose(sdf_native.distance(f, prog, meshes)(q), want, atol=1e-6)


def _off(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each point of ``a``'s distance to the nearest point of ``b``."""
    from scipy.spatial import cKDTree

    return cKDTree(b).query(a)[0]


def test_an_open_mesh_is_viewed_as_plates_without_phantom_sheets(tmp_path, cache):
    """An open box (no lid: open edges, like most game props) has no inside. Signed by the nearest face's side it grew
    sheets off its rim; read as plates its view keeps every wall, on the wall, and adds nothing but their thickness."""
    from orrunfx.core.field_nodes import view_bricks
    from orrunfx.unified import mesh_repair as MR
    from orrunfx.unified.views import surface
    from orrunfx_gltf import box_mesh

    e = Engine()
    o = e.field_import(str(write_prop(tmp_path / "cup", open_top=True)), name="cup")
    assert o["repaired"] == "1 sheet read as a thin plate"
    f = e.field("cup")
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
    phantom = float((_off(P, S) > (MR.PLATE_CELLS + 1.0) * cell).mean())  # view surface away from every wall
    missing = float((_off(S, P) > cell).mean())  # walls the view lost
    assert phantom < 1e-3 and missing == 0.0, (phantom, missing)  # (a few points round the rim's corners)


def test_a_closed_mesh_keeps_its_inside(tmp_path, cache):
    """The checker box is closed: nothing to repair, and its view is a solid box (the centre inside)."""
    from orrunfx.fields.core.recipe import EXTERNALS

    from orrunfx.core.field_nodes import view_bricks

    e = Engine()
    assert e.field_import(str(write_prop(tmp_path / "prop")))["repaired"] == ""
    f = e.field("prop")
    assert not EXTERNALS[f.nodes[f.root]["ref"]].thin
    st = view_bricks(f, 32, False)
    assert st.sample_sdf(np.zeros((1, 3)))[0] < -0.05


def test_export_writes_the_import_back_out(tmp_path, cache):
    """field_export (File > Export > Textured Mesh): quads + maps as glTF, USD and MaterialX; the exported colour
    map, read back by the glTF importer's own code, is what the import's tiles hold."""
    from orrunfx.unified import colour as C

    p = write_prop(tmp_path / "prop")
    e = Engine()
    e.field_import(str(p))
    o = e.field_export("prop", str(tmp_path / "out" / "crate.gltf"), faces=400, size=256)
    assert o["textured"] and {"gltf", "usd", "mtlx"} <= set(o) and "crate_normal.png" in o["maps"]
    parts = C.load_gltf(o["gltf"])
    s = C.sample(parts, 4000, np.random.default_rng(0))
    st = IN.store_of(e.field("prop"))
    up = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # glTF is Y up; the app Z up
    at = s.p @ up.T
    want = st.sample("colour", at, st.normal(at))
    err = np.abs(s.c - want).max(1)  # a 256 map: about one point in six sits within a texel of a checker edge
    assert np.median(err) < 3 and (err < 12).mean() > 0.75, (np.median(err), (err < 12).mean())
    # moved, turned and scaled: the maps follow the prop (each texel read in the import's own space)
    e.create_node("field_transform", "moved", {"translate": [1.0, 0.0, 0.0], "rotate": [0, 0, 90], "scale": 2.0})
    e.connect("prop", "field", "moved", "field")
    om = e.field_export("moved", str(tmp_path / "out3" / "moved.gltf"), faces=400, size=256, formats=["gltf"])
    sm = C.sample(C.load_gltf(om["gltf"]), 4000, np.random.default_rng(0))
    a = np.array([[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]])  # world = a @ local + (1, 0, 0)
    loc = (sm.p @ up.T - [1.0, 0.0, 0.0]) @ np.linalg.inv(a).T
    wm = st.sample("colour", loc, st.normal(loc))
    em_ = np.abs(sm.c - wm).max(1)
    assert np.median(em_) < 3, np.median(em_)
    plain = e.field_export("prop", str(tmp_path / "out2"), faces=200, size=256, formats=["gltf"])
    assert set(plain) >= {"gltf"} and "usd" not in plain
    with pytest.raises(CommandError, match="size"):
        e.field_export("prop", str(tmp_path / "x"), size=300)
    with pytest.raises(CommandError, match="formats"):
        e.field_export("prop", str(tmp_path / "x"), formats=["fbx"])
