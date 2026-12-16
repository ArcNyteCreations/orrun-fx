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
