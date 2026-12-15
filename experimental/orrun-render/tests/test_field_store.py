"""FR3: Orrun Render reads the U1 brick store (orrunrender.field_store) and its sharp-edge planes.

The golden store (``tests/data/unified/golden-bricks``, written by U1's ``python -m orrunfx.unified.budget --golden``)
holds the hard object at 48 cells with edge cells, four tile channels, a smooth subtract layer and an assembly
placing it twice; ``expected.npz`` has what U1's own reader returns at 4000 points near the surface. The reader here
imports no Orrun FX and must return the same."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from orrunrender import field as F
from orrunrender import field_gpu as G
from orrunrender import field_store as FS
from orrunrender.scene import FieldInstance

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


def test_assembly_places_its_instances(golden, device):
    asm, _z = golden
    inst = asm.field_instances()
    assert len(inst) == 2 and all(b is inst[0][1] for _n, b, _m in inst)  # one flattened store, placed twice
    up = G.FieldUpload([FieldInstance(n, b, m, 0) for n, b, m in inst], device)
    lo, hi = asm.bounds()
    rng = np.random.default_rng(3)
    tgt = lo + (hi - lo) * rng.random((3000, 3))
    d = rng.normal(size=(3000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = tgt - d * 2 * np.linalg.norm(hi - lo)
    t, k, _n = G.trace_rays(up, o, d, device=device)
    hit = np.isfinite(t)
    assert hit.mean() > 0.2 and set(np.unique(k[hit])) == {0, 1}
    x = o[hit] + d[hit] * t[hit, None]
    # each hit is on the (flattened) assembly's surface
    assert np.abs(asm.flatten().distance(x)).max() < 0.02 * asm.refs[0].bricks.cell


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


def test_edge_planes_on_the_gpu_match_the_cpu_reference(golden, device):
    """Sharp-edge cells are solved against their planes: GPU hits equal ``field.intersect``, the hit is on the
    store's distance (planes in edge cells), and a hit in an edge cell takes one of its planes' normals."""
    bs = golden[0].refs[0].bricks
    o, d = _rays(bs, 3000, 2)
    t, _k, n = G.trace_rays(G.FieldUpload([FieldInstance("a", bs, np.eye(3, 4), 0)], device, smooth=False), o, d,
                            device=device)
    ref = F.intersect(bs, o, d)
    hit = np.isfinite(t)
    assert np.array_equal(hit, ref.hit)
    assert np.abs(t[hit] - ref.t[hit]).max() < 0.005 * bs.cell
    assert np.degrees(np.arccos(np.clip((n[hit] * ref.normal[hit]).sum(1), -1, 1))).max() < 0.1
    x = o[hit] + d[hit] * t[hit, None]
    assert np.abs(bs.sample(x)).max() < 1e-3 * bs.cell
    lv = bs.levels[0]
    u = (x - bs.origin) / bs.cell
    b = np.floor(u / F.BRICK).astype(np.int64)
    e = lv.edge_index(lv.find(b), np.clip(np.floor(u - b * F.BRICK).astype(np.int64), 0, 7))
    on = e >= 0
    assert on.sum() > 50
    planes = F.edge_planes(lv.edge_planes[e[on]], 1.0)[2]
    best = np.abs(np.einsum("mkc,mc->mk", planes, n[hit][on])).max(1)
    assert best.min() > 1 - 1e-5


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


def test_edge_cell_distance_off_the_surface_is_the_planes_solid(golden, device):
    """Off the surface an edge cell's distance is the true distance to its planes' solid (U1 c785811): the GPU's
    equals the CPU reference's, which equals a constrained least-distance solve."""
    import warp as wp

    @wp.kernel
    def k(fld: G.FieldTree, b: wp.array(dtype=int), p: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
        i = wp.tid()
        out[i] = G.sample_brick_e(fld, b[i], p[i])

    bs = golden[0].refs[0].bricks
    lv = bs.levels[0]
    rng = np.random.default_rng(5)
    pick = rng.choice(len(lv.edge_cell), min(400, len(lv.edge_cell)), replace=False)
    ec = lv.edge_cell[pick].astype(np.int64)
    row, c = ec // 512, ec % 512
    cell = np.stack([c % 8, (c // 8) % 8, c // 64], 1)
    rel = rng.uniform(-0.5, 0.5, (len(ec), 3))
    up = G.FieldUpload([FieldInstance("a", bs, np.eye(3, 4), 0)], device)
    out = wp.zeros(len(ec), dtype=float, device=device)
    wp.launch(k, len(ec), [up.tree, wp.array(row.astype(np.int32), dtype=int, device=device),
                           wp.array((cell + 0.5 + rel).astype(np.float32), dtype=wp.vec3, device=device), out],
              device=device)
    want = F.edge_distance(lv.edge_planes[pick], rel * bs.cell, bs.cell)[0] / bs.cell
    assert np.abs(out.numpy() - want).max() < 1e-4
    cnt, concave, n, o = F.edge_planes(lv.edge_planes[pick], 1.0)
    dk = np.einsum("mkc,mc->mk", n, rel) - o
    outside = np.where(concave, (np.where(np.arange(3) < np.maximum(cnt, 1)[:, None], dk, np.inf)).min(1) < 0,
                       (np.where(np.arange(3) < np.maximum(cnt, 1)[:, None], dk, -np.inf)).max(1) > 0)
    assert outside.mean() > 0.2
