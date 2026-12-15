"""S2: splats as chunks, one BVH per chunk under a top-level BVH. Splitting a set into chunks must not change a
single pixel (same rows, same random numbers), and swapping chunks in and out must keep the image."""

import copy
import zipfile
from pathlib import Path

import numpy as np
import pytest

from orrunrender import Renderer
from orrunrender.bench import scenes
from orrunrender.scene import Camera, Scene
from orrunrender.streamed import StreamedSplats, StreamedView, renderer_capacity

DATA = Path(__file__).parent / "data"
NEAR = Camera(position=(0.0, -4.5, 2.2), target=(0.2, 0.3, 0.3), fov_deg=45, width=96, height=64)
FAR = Camera(position=(0.0, -12.0, 6.0), target=(0.2, 0.3, 0.3), fov_deg=30, width=96, height=64)


def _split(scene: Scene, k: int, seed: int = 0) -> Scene:
    """The same scene with its Gaussians cut into k chunks of random sizes (rows in the same order)."""
    s = copy.deepcopy(scene)
    n = len(s.gaussians)
    cuts = np.sort(np.random.default_rng(seed).choice(np.arange(1, n), k - 1, replace=False))
    s.gaussians.chunks = np.diff(np.concatenate([[0], cuts, [n]]))
    return s


def _hybrid_hair(w: int, h: int, n: int) -> Scene:
    """FR8: the hybrid room with strand hair on its splat sphere, so chunked splats and strands meet in one trace."""
    s = scenes.hybrid(w, h)
    s.add_strands(scenes.strand_curves(scenes.curly_groom(n, head=(-0.45, 0.0, 0.45), head_radius=0.42), 0.02))
    return s


@pytest.mark.parametrize("name", ["hybrid", "skin_splat", "hybrid_hair"])
def test_chunks_change_no_pixel(name, device):
    scene = {"hybrid": lambda: scenes.hybrid(48, 48),
             "skin_splat": lambda: scenes.skin(48, 48, kind="surfel", surfels=3000),
             "hybrid_hair": lambda: _hybrid_hair(48, 48, 300)}[name]()
    one = Renderer(scene, device=device).render(8, seed=3)
    many = Renderer(_split(scene, 13), device=device).render(8, seed=3)
    assert np.abs(many - one).max() < 1e-4 * max(one.max(), 1.0)


@pytest.mark.parametrize("name", ["hybrid", "hybrid_hair"])
def test_chunks_change_no_pixel_cached_frame(name, device):
    """The real-time path: splat peeling and the cache update trace through the same two levels."""
    scene = scenes.hybrid(48, 48) if name == "hybrid" else _hybrid_hair(40, 40, 200)
    ims = []
    for s in (scene, _split(scene, 9)):
        r = Renderer(s, device=device, cache=True)
        for f in range(3):
            r.update_cache(seed=f)
        ims.append(r.render(2, seed=5))
    if str(device).startswith("cpu"):
        assert np.abs(ims[1] - ims[0]).max() < 1e-4 * max(ims[0].max(), 1.0)
    else:  # GPU cache updates add with atomics, in no fixed order: not bit for bit even with one chunk
        assert np.abs(ims[1] - ims[0]).mean() < 1e-3 * ims[0].mean()


def test_swap_back_gives_the_same_image(device):
    scene = _split(scenes.hybrid(48, 48), 6)
    ref = Renderer(scene, device=device).render(8, seed=2)
    r = Renderer(scene, device=device, splat_capacity=len(scene.gaussians))
    handles = sorted(r.chunks)
    rows = r.chunks[handles[2]]
    g = scene.gaussians
    a = rows[0]
    part = copy.deepcopy(g)
    for f in ("positions", "scales", "rotations", "opacities", "albedos", "subsurface", "subsurface_radius",
              "object_index", "material", "shell"):
        setattr(part, f, getattr(g, f)[a:a + rows[1]])
    part.chunks = None
    new = r.swap_chunks(remove=[handles[2]], add=[part])
    assert r.chunks[new[0]] == rows  # the only free run: the same rows again
    assert np.abs(r.render(8, seed=2) - ref).max() < 1e-4 * max(ref.max(), 1.0)
    before = dict(r.chunks)
    with pytest.raises(MemoryError):  # nothing fits: nothing changes, not even the removal asked for
        r.swap_chunks(remove=[new[0]], add=[part, part])
    assert r.chunks == before
    with pytest.raises(ValueError):
        bad = copy.deepcopy(scene)
        bad.gaussians.chunks = bad.gaussians.chunks[:-1]
        Renderer(bad, device=device)


def test_swap_out_everything_then_back(device):
    scene = _split(scenes.hybrid(40, 40), 4)
    r = Renderer(scene, device=device, splat_capacity=len(scene.gaussians))
    r.swap_chunks(remove=list(r.chunks))
    assert r.n_gaussians == 0 and not r.chunks
    empty = r.render(4, seed=1)  # the splats are gone, the meshes stay
    full = Renderer(scene, device=device).render(4, seed=1)
    assert np.isfinite(empty).all() and abs(empty.mean() - full.mean()) > 1e-3


@pytest.fixture(scope="module")
def folder(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("stream")
    with zipfile.ZipFile(DATA / "stream_v1.zip") as zf:
        zf.extractall(root)
    return root / "stream_v1"


def test_streamed_view_follows_the_camera(folder, device):
    """A view coarsened and refined again ends with the same blocks as a fresh cut, renders like it, keeps the
    blocks that didn't change, and a repeat update swaps nothing."""
    src = StreamedSplats(folder)
    base = Scene(camera=copy.deepcopy(NEAR), environment=(1.0, 1.0, 1.0), max_bounces=3)
    r = Renderer(base, device=device, splat_capacity=renderer_capacity(src.n))
    view = StreamedView(src, r, max_error_px=2.0, budget=None)
    near = view.update(NEAR)
    first = dict(view.resident)
    view.max_error_px = 4.0  # the last chunks coarsen, the rest stay
    view.update(NEAR)
    assert view.last["kept"] > 0 and view.last["in"] == view.last["out"] > 0
    view.update(FAR)  # every chunk changes level
    view.max_error_px = 2.0
    view.update(NEAR)
    assert set(view.resident) == set(first)
    view.update(NEAR)
    assert view.last == {"in": 0, "out": 0, "kept": len(first)}
    im = r.render(64, seed=1)
    fresh = Scene(camera=copy.deepcopy(NEAR), environment=(1.0, 1.0, 1.0), max_bounces=3)
    fresh.add_gaussians(src.gather(near))
    ref = Renderer(fresh, device=device).render(64, seed=1)
    assert abs(im.mean() / ref.mean() - 1.0) < 0.01
