"""FR3: Orrastra Render reads the U1 brick store (orrunrender.field_store) and its sharp-edge planes.

The golden store (``tests/data/unified/golden-bricks``, written by U1's ``python -m orrunfx.unified.budget --golden``)
holds the hard object at 48 cells with edge cells, four tile channels, a smooth subtract layer and an assembly
placing it twice; ``expected.npz`` has what U1's own reader returns at 4000 points near the surface. The reader here
imports no Orrastra and must return the same."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from orrunrender import field as F
from orrunrender import field_store as FS

GOLDEN = Path(__file__).resolve().parents[3] / "tests" / "data" / "unified" / "golden-bricks"


@pytest.fixture(scope="module")
def golden():
    return FS.open_store(GOLDEN / "assembly"), dict(np.load(GOLDEN / "expected.npz"))


def test_golden_store_reads_as_u1_reads_it(golden):
    asm, z = golden
    obj = asm.refs[0]
    plain = FS.Store(obj.name, obj.bricks, obj.meta)  # the object before its edit layer
    q = z["points"]
    cell = obj.bricks.cell
    assert np.abs(plain.distance(q) - z["distance_object"]).max() < 1e-5 * cell
    assert np.abs(obj.distance(q) - z["distance_layered"]).max() < 1e-5 * cell
    assert np.abs(asm.distance(q) - z["distance_assembly"]).max() < 1e-5 * cell
    n = plain.normal(q)
    assert np.degrees(np.arccos(np.clip((n * z["normal_field"]).sum(1), -1, 1))).max() < 0.1
    for name in ("colour", "roughmetal", "occlusion", "normal"):
        got = plain.read(name, q, z["normal_field"])
        assert np.abs(got - z[f"tile_{name}"]).max() < 1e-3, name  # 0..255
    assert len(obj.bricks.levels[0].edge_cell) == obj.meta["level_edges"][0] > 0


def test_flatten_bakes_the_layers_into_bricks(golden):
    asm, z = golden
    obj = asm.refs[0]
    flat = obj.flatten()
    assert not flat.layers and flat.bricks is not obj.bricks
    q = z["points"]
    near = np.abs(z["distance_layered"]) < 3 * obj.bricks.cell  # past that both only say "far"
    e = np.abs(flat.distance(q) - z["distance_layered"])[near] / obj.bricks.cell
    # measured p50 0, p99 0.11, max 0.22 cell: the error is in sharp-edge cells the dent reshapes, which lose
    # their planes (U1's resolve() finds new ones)
    assert np.median(e) < 1e-3 and np.percentile(e, 99) < 0.15 and e.max() < 0.3
    kept = len(flat.bricks.levels[0].edge_cell)
    assert 0 < kept < len(obj.bricks.levels[0].edge_cell)
    # tiles stay with their bricks: away from the dent, reads are unchanged
    same = np.abs(z["distance_layered"] - z["distance_object"]) < 1e-9
    got = FS.Store("f", flat.bricks, obj.meta).read("colour", q[same], z["normal_field"][same])
    assert np.abs(got - z["tile_colour"][same]).max() < 1e-3


def test_reader_refuses_what_it_cannot_read(tmp_path):
    def copy():
        dst = tmp_path / f"s{len(list(tmp_path.iterdir()))}"
        shutil.copytree(GOLDEN / "assembly" / "refs" / "00", dst)
        return dst

    def edit(folder, fn):
        meta = json.loads((folder / "meta.json").read_text())
        fn(meta)
        (folder / "meta.json").write_text(json.dumps(meta))
        return folder

    with pytest.raises(ValueError, match="newer than this reader"):
        FS.open_store(edit(copy(), lambda m: m.update(version=FS.VERSION + 1)))
    with pytest.raises(ValueError, match="newer than this reader"):
        FS.open_store(edit(copy(), lambda m: m["layers"][0].update(op="melt")))
    with pytest.raises(ValueError, match="leaves the store's folder"):
        FS.open_store(edit(copy(), lambda m: m["layers"][0].update(path="../../elsewhere")))
    with pytest.raises(ValueError, match="another layout"):
        FS.open_store(edit(copy(), lambda m: m["edges"].update(bytes=12)))
    bad = copy()
    (bad / "L0.sdf.u8").write_bytes((bad / "L0.sdf.u8").read_bytes()[:-512])
    with pytest.raises(ValueError, match="truncated or corrupt"):
        FS.open_store(bad)


def _rays(bs, n, seed):
    lo, hi = bs.brick_box(0)
    lo, hi = lo.min(0), hi.max(0)
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return lo + (hi - lo) * rng.random((n, 3)) - d * np.linalg.norm(hi - lo), d


def test_edge_planes_keep_edges_sharp(golden):
    """Without its planes the same store rounds its edges: hits there sit off the planes' surface."""
    bs = golden[0].refs[0].bricks
    plain = F.BrickSet(bs.cell, bs.origin, [F.BrickLevel(lv.coord, lv.sdf) for lv in bs.levels], bs.band,
                       top_box=bs.top_box)
    o, d = _rays(bs, 2000, 5)
    with_e, without = F.intersect(bs, o, d), F.intersect(plain, o, d)
    both = with_e.hit & without.hit
    gap = np.abs(with_e.t[both] - without.t[both]) / bs.cell
    assert np.percentile(gap, 99) > 0.05  # the planes move edge hits (measured: surface error p99 0.19 -> 0.04 cell)
    assert np.median(gap) < 1e-6  # and nothing else




def test_saddle_corner_records_read_as_the_writer_reads_them():
    """A corner where convex and concave edges meet (a knife cut's corner in its face): the distance matches U1's, the
    ray root is where that distance changes sign, and the GPU's header carries the saddle bit."""
    B = pytest.importorskip("orrunfx.unified.bricks")
    from types import SimpleNamespace

    from orrunrender import field as F
    from orrunrender import field_layout as FL

    r = np.random.default_rng(1)
    rec = r.integers(1, 255, (400, F.EDGE_BYTES)).astype(np.uint8)
    rec[:, 0] = 3 | (r.integers(0, 2, 400) << 2) | B.EDGE_SADDLE
    rec[:, [3, 6, 9]] = r.integers(110, 146, (400, 3))
    p = r.uniform(-0.5, 0.5, (400, 3))
    np.testing.assert_allclose(F.edge_distance(rec, p, 1.0)[0], B.edge_distance(rec, p, 1.0), atol=1e-5)
    s = np.linspace(0, 1, 2001)[:, None]
    roots = 0
    for one in rec[:60]:
        a, b = r.uniform(-0.5, 0.5, (2, 3))
        inside = F.edge_distance(np.repeat(one[None], len(s), 0), a + s * (b - a), 1.0)[0] < 0
        flips = np.nonzero(inside[1:] != inside[:-1])[0]
        got = F.edge_root(one[None], a, b)
        assert (got is None) == (not len(flips))
        if got is not None:
            roots += 1
            assert abs(got[0] - s[flips[0], 0]) < 1e-3
    assert roots > 10

    class Level(SimpleNamespace):
        def __len__(self):
            return 1

    head = FL.edge_arrays(Level(edge_cell=np.arange(400), edge_planes=rec))[2]
    np.testing.assert_array_equal(head, rec[:, 0])
