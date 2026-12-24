# SPDX-License-Identifier: GPL-3.0-or-later
"""One mesh drawn many times (Mesh.copies): the picture is that of the same triangles laid out one by one."""

import numpy as np
import pytest

from orrunrender.scene import Camera, Lamp, Scene

pytest.importorskip("slangpy")


def _some(n: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = np.zeros((n, 3, 4))
    q, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    M[:, :, :3] = q * rng.uniform(0.12, 0.35, (n, 1, 3))  # turned, stretched, some mirrored
    M[:, :, 3] = rng.uniform((-1.2, -1.0, 0.3), (1.2, 1.0, 1.6), (n, 3))
    return M


def _scene(n: int = 40) -> Scene:
    sc = Scene(camera=Camera(position=(0.0, -4.5, 1.6), target=(0.0, 0.0, 0.8), fov_deg=40.0, width=64, height=48))
    sc.environment = (0.4, 0.45, 0.5)
    grey, red, glow = sc.add_material(albedo=(0.6, 0.6, 0.6)), sc.add_material(albedo=(0.8, 0.2, 0.1)), sc.add_material(albedo=(0, 0, 0), emission=(2.0, 3.0, 1.0))
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    t = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    sc.add_mesh("floor", [[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], [[0, 1, 2], [0, 2, 3]], grey)
    sc.add_mesh("many", v, t, red, copies=_some(n))
    sc.add_mesh("wall", [[-3, 2, 0], [3, 2, 0], [3, 2, 3], [-3, 2, 3]], [[0, 1, 2], [0, 2, 3]], grey)
    sc.add_mesh("lights", v, t, glow, copies=_some(4, 8))
    sc.lamps.append(Lamp(kind="point", position=(1.5, -2.0, 3.0), power=60.0, radius=0.1))
    return sc


def _picture(sc, spp=16):
    from orrunrender.slang.film import FilmRenderer

    try:
        r = FilmRenderer(sc)
    except RuntimeError as e:
        pytest.skip(f"no Vulkan device ({e})")
    r.render(spp)
    return np.asarray(r.image("acescg"), float)


def test_copies_look_like_real_triangles():
    sc = _scene()
    a, b = _picture(sc, 64), _picture(sc.without_copies(), 64)
    assert abs(a.mean() / b.mean() - 1.0) < 0.02
    # the same surfaces in the same places: only noise from how the lights are sampled is left
    assert np.abs(a - b).mean() < 0.08 * b.mean()


def test_many_copies_pack_like_few():
    """Above 2,000 instances the records are filled in with numpy; the picture may not notice."""
    sc = _scene(2500)
    sc.meshes = [m for m in sc.meshes if m.name != "lights"]
    a, b = _picture(sc), _picture(sc.without_copies())
    assert np.abs(a - b).mean() < 0.01 * b.mean()


@pytest.mark.parametrize("n", [40, 2500])
def test_the_preview_draws_copies_too(n):
    """The view's own core (Rendered while things move): the same picture as with real triangles, few copies or many."""
    from orrunrender.slang.renderer import SlangRenderer

    sc = _scene(n)
    sc.meshes = [m for m in sc.meshes if m.name != "lights"]
    got = []
    for s in (sc, sc.without_copies()):
        try:
            r = SlangRenderer(s, still=True)
        except RuntimeError as e:
            pytest.skip(f"no Vulkan device ({e})")
        r.render(16)
        got.append(np.asarray(r.image(), float))
        r.close()
    assert got[0].mean() > 0.01 and np.abs(got[0] - got[1]).mean() < 0.01 * got[1].mean()


def test_saved_and_opened(tmp_path):
    sc = _scene(5)
    sc.meshes[1].copy_attrs = {"tone": np.arange(5.0)}
    sc.save(tmp_path / "s")
    got = Scene.load(tmp_path / "s")
    assert np.allclose(got.meshes[1].copies, sc.meshes[1].copies) and got.meshes[1].copy_attrs["tone"][3] == 3
    r = got.meshes[1].real()
    assert len(r.vertices) == 20 and r.attrs["tone"][4:8].tolist() == [1, 1, 1, 1]


def test_a_wrong_row_count_is_refused():
    sc = Scene()
    with pytest.raises(ValueError, match="one row for each"):
        sc.add_mesh("x", np.eye(3), [[0, 1, 2]], copies=_some(3), copy_attrs={"tone": np.zeros(2)})


def test_a_renderer_looks_from_another_camera():
    """``look_from``: only the camera moved, so the picture is a new renderer's, with nothing built again; anything else that
    differs is refused."""
    from orrunrender.slang.film import FilmRenderer

    from orrunrender import field as F
    from orrunrender.scene import FieldInstance

    def scene(x):
        sc = _scene()
        sc.fields.append(FieldInstance("ball", F.from_sdf(lambda p: np.linalg.norm(p - [0.0, 0.0, 0.5], axis=-1) - 0.4, (-0.5, -0.5, 0.0), (0.5, 0.5, 1.0), 0.05), np.eye(4)[:3], 0))  # (its store keeps things once it is drawn)
        sc.camera = Camera(position=(x, -4.5, 1.6), target=(0.0, 0.0, 0.8), fov_deg=40.0 + x, width=64, height=48)
        sc.shutter = 0.5
        sc.camera_prev = Camera(position=(x - 0.4, -4.5, 1.6), target=(0.0, 0.0, 0.8), fov_deg=40.0 + x, width=64, height=48)
        return sc

    try:
        r = FilmRenderer(scene(0.0), passes=True)
    except RuntimeError as e:
        pytest.skip(f"no Vulkan device ({e})")
    r.render(4, seed=1)
    first, tlas = np.asarray(r.image("acescg"), float), r.tlas
    assert r.look_from(scene(1.0)) and r.tlas is tlas
    r.render(4, seed=1)
    got, passes = np.asarray(r.image("acescg"), float), r.light_passes()
    other = scene(1.0)
    other.meshes[1].copies = _some(40, 9)
    small = scene(1.0)
    small.camera.width = 32
    held = scene(1.0)
    held.shutter = 0.0
    assert not any(r.look_from(sc) for sc in (other, small, held))
    r.close()
    fresh = FilmRenderer(scene(1.0), passes=True)
    fresh.render(4, seed=1)
    want = np.asarray(fresh.image("acescg"), float)
    assert np.abs(first - want).max() > 0.05
    np.testing.assert_array_equal(got, want)
    for k, p in fresh.light_passes().items():
        np.testing.assert_array_equal(passes[k], p)
    fresh.close()
