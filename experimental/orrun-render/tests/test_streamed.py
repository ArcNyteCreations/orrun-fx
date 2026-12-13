"""S1: splats streamed from an orrunfx.stream/1 folder (data/make_stream_v1.py wrote the fixture with Orrun FX's
own stream.build + lod.SplatLOD). Level 0 must decode to the source splats exactly, the level pick must respect
the error bound and the budget, and a render of the streamed cut must match the full-detail render."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from orrunrender import Renderer
from orrunrender.scene import Camera, Scene
from orrunrender.streamed import ChunkCache, StreamedSplats, streamed_gaussians

DATA = Path(__file__).parent / "data"
NEAR = Camera(position=(0.0, -4.5, 2.2), target=(0.2, 0.3, 0.3), fov_deg=45, width=96, height=64)
FAR = Camera(position=(0.0, -12.0, 6.0), target=(0.2, 0.3, 0.3), fov_deg=30, width=96, height=64)


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("stream")
    with zipfile.ZipFile(DATA / "stream_v1.zip") as zf:
        zf.extractall(root)
    return root / "stream_v1"


def _scene(cam, g) -> Scene:
    s = Scene(camera=cam, environment=(1.0, 1.0, 1.0), max_bounces=3)
    s.add_gaussians(g)
    return s


def test_level0_is_the_source_splats(folder):
    s = StreamedSplats(folder)
    assert s.splats and s.n == 12216 and s.k > 8
    g = s.gather(s.select(NEAR, max_error_px=1e-9))
    exp = np.load(DATA / "stream_v1_expected.npz")
    order = np.load(folder / "order.npy")
    assert len(g) == s.n
    assert np.array_equal(g.positions, exp["positions"][order].astype(np.float64))
    assert np.allclose(g.scales, exp["scales"][order], rtol=1e-6)
    assert np.allclose(g.albedos, exp["albedos"][order], atol=1e-3)  # float16 in the file
    assert np.allclose(g.opacities, exp["opacities"][order], rtol=1e-6)
    assert np.array_equal(g.shell, exp["shell"][order])
    q, e = g.rotations, exp["rotations"][order].astype(np.float64)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    assert np.allclose(np.abs((q * e).sum(1)), 1.0, atol=1e-5)
    assert (g.material == -1).all()  # no material map: the plain splat surface
    mapped = s.gather(s.select(NEAR, max_error_px=1e-9), material_map={0: 2, 1: 5})
    assert set(np.unique(mapped.material)) == {2, 5}


def test_select_respects_bound_and_budget(folder):
    s = StreamedSplats(folder)
    sel = s.select(FAR, max_error_px=2.0)
    assert 0 < sel.count < s.n and sel.level.max() > 0
    capped = s.select(FAR, max_error_px=0.5, budget=1000)
    assert capped.count <= 1000 and capped.error_px > 0.5
    # chunks the camera can't see stay in the set (shadows, bounce light), only coarser
    behind = Camera(position=(0.0, -12.0, 6.0), target=(0.0, -24.0, 6.0), fov_deg=30, width=96, height=64)
    assert not s.in_view(behind).any()
    sb = s.select(behind, max_error_px=2.0)
    assert (sb.level >= 0).all() and sb.count < sel.count


def test_streamed_render_matches_full_detail(folder, device):
    s = StreamedSplats(folder)
    ref = Renderer(_scene(FAR, s.gather(s.select(FAR, max_error_px=1e-9))), device=device).render(128, seed=1)
    full = Renderer(_scene(FAR, s.gather(s.select(FAR, max_error_px=1e-9))), device=device).render(128, seed=2)
    floor = np.abs(full - ref).mean() / ref.mean()
    sel = s.select(FAR, max_error_px=2.0)
    assert sel.count < 0.7 * s.n
    im = Renderer(_scene(FAR, s.gather(sel)), device=device).render(128, seed=2)
    assert abs(im.mean() / ref.mean() - 1.0) < 0.01  # unwidened coarse nodes were +2.2% here
    assert np.abs(im - ref).mean() / ref.mean() < 2.5 * floor


def test_cache_reads_only_changed_chunks(folder):
    s = StreamedSplats(folder)
    cache = ChunkCache()
    a = s.select(FAR, max_error_px=2.0)
    s.gather(a, cache)
    first = cache.misses
    s.gather(a, cache)
    assert cache.misses == first and cache.hits == first
    small = ChunkCache(max_bytes=1)
    s.gather(a, small)
    assert len(small._d) == 1  # past the budget only the newest block stays


def test_point_stream_without_splat_attrs(folder, tmp_path):
    """A plain point stream (no splat attributes) still renders: isotropic nodes from the radius, Cd colour."""
    meta = json.loads((folder / "meta.json").read_text())
    plain = tmp_path / "plain"
    plain.mkdir()
    for f in folder.iterdir():
        (plain / f.name).symlink_to(f)
    (plain / "meta.json").unlink()
    meta.pop("kind")
    meta["attrs"] = {"Cd": meta["attrs"]["Cd"]}
    (plain / "meta.json").write_text(json.dumps(meta))
    g, sel = streamed_gaussians(plain, FAR, max_error_px=2.0)
    assert len(g) == sel.count and (g.opacities == 1.0).all()
    assert np.allclose(g.scales[:, 0], g.scales[:, 2]) and (g.albedos > 0).all()
    with pytest.raises(ValueError):
        StreamedSplats(tmp_path)


def test_axis_reorder_keeps_rotations_proper():
    """Coarse nodes reorder their axes (widest first); half turns must keep their axis signs."""
    from orrunrender.scene import quat_to_matrix
    from orrunrender.streamed import _quat_from_matrix
    rng = np.random.default_rng(0)
    q = rng.normal(size=(5000, 4))
    ax = rng.normal(size=(500, 3))
    half = np.concatenate([np.zeros((500, 1)), ax], 1)
    q = np.concatenate([q, half, [[0.0, 1.0, -1.0, 0.0]]])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    m = quat_to_matrix(q)
    assert np.abs(quat_to_matrix(_quat_from_matrix(m)) - m).max() < 1e-9


def test_over_budget_warns_and_cache_survives_reopen(folder):
    s = StreamedSplats(folder)
    with pytest.warns(UserWarning, match="over the budget"):
        sel = s.select(FAR, budget=3)
    assert sel.over_budget and sel.count > 3
    cache = ChunkCache()
    a = s.select(FAR, max_error_px=2.0)
    s.gather(a, cache)
    StreamedSplats(folder).gather(a, cache)  # the same folder opened again: every block is a hit
    assert cache.hits == cache.misses
