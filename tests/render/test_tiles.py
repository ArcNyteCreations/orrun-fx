# SPDX-License-Identifier: GPL-3.0-or-later
"""A large still in tiles, and one that goes on after a stop (render/tiles.py): the same picture as in one go."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("orrunrender")

from orrunfx.render import orrun as O
from orrunfx.render import tiles as T


def scene(width=48, height=32):
    from orrunrender.scene import Camera, Lamp, Material, Mesh, Scene

    floor = Mesh("floor", np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]), 0)
    wedge = Mesh("wedge", np.array([[-0.5, 0, 0], [0.5, 0, 0], [0.0, 0.4, 0], [0.0, 0.1, 0.9]], float), np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]]), 1)
    return Scene(camera=Camera(position=(0.6, -3.0, 1.4), target=(0, 0, 0.3), up=(0, 0, 1), width=width, height=height, fov_deg=50.0),
                 materials=[Material(albedo=(0.5, 0.45, 0.4)), Material(albedo=(0.7, 0.2, 0.1))], meshes=[floor, wedge],
                 lamps=[Lamp("area", power=80.0, position=(0.5, -0.5, 2.5), size=(0.4, 0.4), name="key", lightgroup="k")], environment=(0.1, 0.12, 0.15))


def settings(spp=24, **options):
    return O.Settings(width=48, height=32, spp=spp, denoise=False, max_bounces=3, options=options)


def channels(path) -> dict[str, np.ndarray]:
    exr = pytest.importorskip("OpenEXR")
    with exr.File(str(path), separate_channels=True) as f:
        return {k: np.nan_to_num(c.pixels) for k, c in f.channels().items()}


def test_an_edited_picture_on_a_lamp_starts_over(tmp_path):
    from orrunrender.lampfx import LampFx, Pattern

    f = tmp_path / "slide.png"
    f.write_bytes(b"one")
    sc = scene()
    sc.lamps[0].fx = LampFx(pattern=Pattern(str(f)))
    was = T.files_of(sc)
    f.write_bytes(b"two")
    assert len(was) == 1 and T.files_of(sc) != was and not T.files_of(scene())


# -- without a graphics program ------------------------------------------------------------------------------------------


def test_only_what_is_too_large_is_split():
    assert T.split(3840, 2160, layers=True)[2] == [(0, 0)]  # 4K with every pass stays whole
    assert T.split(1920, 1080) == (1920, 1080, [(0, 0)])
    w, h, at = T.split(15360, 8640, layers=True)
    assert len(at) > 1 and w * h * (T.SUMS + T.PASSES + T.FIRST_HIT) <= T.MOST_BYTES


@pytest.mark.parametrize("size", [(48, 32), (49, 31), (7, 100)])
def test_tiles_cover_the_picture_once(size):
    w, h, at = T.split(*size, tile=20)
    n = np.zeros(size[::-1], int)
    for x, y in at:
        n[y:y + h, x:x + w] += 1
    assert (n == 1).all() and max(w, h) <= 20


def test_a_scene_is_known_by_what_it_holds(tmp_path):
    a = T.content_key(scene())
    assert a == T.content_key(scene()) == T.content_key(copy.deepcopy(scene()))
    other = scene()
    other.meshes[1].vertices[3, 2] += 1e-6
    assert T.content_key(other) != a
    env = {**os.environ, "PYTHONHASHSEED": "7"}  # in another process, as after a crash
    code = f"import sys; sys.path.insert(0, {os.path.dirname(__file__)!r}); import test_tiles as t; print(t.T.content_key(t.scene(), {{'b', 'a', 'c'}}))"
    keys = {subprocess.run([sys.executable, "-c", code], env={**env, "PYTHONHASHSEED": s}, capture_output=True, text=True, check=True).stdout for s in "17"}
    assert len(keys) == 1


def test_a_spoiled_file_starts_over(tmp_path):
    p = T.Progress(tmp_path / "x", lambda: "k")
    p.save(0, {"a": np.arange(3)}, 2.0)
    assert T.Progress(tmp_path / "x", lambda: "k").load()[1] == 2.0
    (tmp_path / "x" / "tile_000.npz").write_bytes(b"PK half a file")
    assert p.load() is None
    p.save(0, {"a": np.arange(3)}, 2.0)
    assert T.Progress(tmp_path / "x", lambda: "other").load() is None and not (tmp_path / "x").exists()


# -- pictures ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("threshold", [0.0, 0.05])
def test_a_stopped_render_goes_on_to_the_same_bits(tmp_path, threshold):
    s = O.replace(settings(), noise_threshold=threshold, min_samples=8)
    whole = O.render_scene(scene(), s, exr=tmp_path / "a.exr")
    n = [0]

    def stop():
        n[0] += 1
        return n[0] == 3  # after 16 of 24 samples

    with pytest.raises(O.Cancelled):
        O.render_scene(scene(), s, exr=tmp_path / "b.exr", cancelled=stop)
    kept = T.folder_for(tmp_path / "b.exr")
    assert json.loads((kept / "picture.json").read_text())["key"]
    got = O.render_scene(scene(), s, exr=tmp_path / "b.exr")
    assert any(x.startswith("went on from 16 of 24") for x in got["notes"])
    assert np.array_equal(got["image"], whole["image"]) and not kept.exists()
    a, b = channels(tmp_path / "a.exr"), channels(tmp_path / "b.exr")
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") for k in a)


def glass_scene():
    from orrunrender.principled import Principled
    from orrunrender.scene import Material, Mesh

    s = scene()
    s.materials.append(Material(bsdf=Principled(transmission_weight=1.0, roughness=0.0, ior=1.5)))
    pane = np.array([[-0.4, -0.9, 0.1], [0.4, -0.9, 0.1], [0.4, -0.9, 0.7], [-0.4, -0.9, 0.7]], float)
    s.meshes.append(Mesh("pane", pane, np.array([[0, 1, 2], [0, 2, 3]]), len(s.materials) - 1))
    return s


@pytest.mark.parametrize("threshold", [0.0, 0.5])
def test_glass_samples_stop_and_go_on_to_the_same_bits(tmp_path, threshold):
    s = O.replace(settings(glass_samples=48), noise_threshold=threshold, min_samples=8)
    whole = O.render_scene(glass_scene(), s, exr=tmp_path / "a.exr")
    assert any(x.startswith("glass samples:") for x in whole["notes"])
    stopped = []

    def stop():
        return bool(stopped) and stopped[-1] > 24  # in the glass: the frame's own samples are over

    with pytest.raises(O.Cancelled, match="into the glass"):
        O.render_scene(glass_scene(), s, exr=tmp_path / "b.exr", cancelled=stop, progress=lambda done, n: stopped.append(done))
    got = O.render_scene(glass_scene(), s, exr=tmp_path / "b.exr")
    assert np.array_equal(got["image"], whole["image"])
    a, b = channels(tmp_path / "a.exr"), channels(tmp_path / "b.exr")
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") for k in a)


def test_more_samples_after_a_stop_in_the_glass_start_over(tmp_path):
    seen = []
    with pytest.raises(O.Cancelled, match="into the glass"):
        O.render_scene(glass_scene(), settings(glass_samples=48), exr=tmp_path / "a.exr",
                       cancelled=lambda: bool(seen) and seen[-1] > 24, progress=lambda done, n: seen.append(done))
    got = O.render_scene(glass_scene(), settings(spp=32, glass_samples=48), exr=tmp_path / "a.exr")
    assert not any(x.startswith("went on from") for x in got["notes"])
    assert np.array_equal(got["image"], O.render_scene(glass_scene(), settings(spp=32, glass_samples=48))["image"])


def test_glass_samples_change_the_glass_alone(tmp_path):
    plain = O.render_scene(glass_scene(), settings())["image"]
    more = O.render_scene(glass_scene(), settings(glass_samples=48))["image"]
    same = np.all(plain == more, axis=-1)
    assert 0.3 < same.mean() < 0.99, same.mean()


def test_a_changed_scene_starts_over(tmp_path):
    n = [0]

    def stop():
        n[0] += 1
        return n[0] == 2

    with pytest.raises(O.Cancelled):
        O.render_scene(scene(), settings(), png=tmp_path / "a.png", cancelled=stop)
    other = scene()
    other.lamps[0].power = 10.0
    got = O.render_scene(other, settings(), png=tmp_path / "a.png")
    assert not got["notes"] and np.array_equal(got["image"], O.render_scene(other, settings())["image"])


def test_tiles_show_the_same_picture(tmp_path):
    one = O.render_scene(scene(), settings(), exr=tmp_path / "a.exr")
    tiled = O.render_scene(scene(), settings(tile_size=20), exr=tmp_path / "b.exr")
    d = np.abs(one["image"] - tiled["image"])
    assert np.quantile(d, 0.98) < 1e-3 * one["image"].mean()  # the same samples; an edge may round to the other side
    assert abs(one["image"].mean() - tiled["image"].mean()) < 1e-3 * one["image"].mean()
    a, b = channels(tmp_path / "a.exr"), channels(tmp_path / "b.exr")
    assert a.keys() == b.keys()
    far = {k: np.mean(np.abs(a[k] - b[k]) > 1e-3 * (1.0 + np.abs(a[k]))) for k in a if ".AO." not in k}  # (AO takes other random numbers there)
    assert max(far.values()) < 0.03, far
    assert abs(a["ViewLayer.AO.R"].mean() - b["ViewLayer.AO.R"].mean()) < 0.005


def test_a_stopped_worker_keeps_its_picture(tmp_path):
    """What Stop does: a file beside the jobs; the worker ends by itself and the next one goes on."""
    out = tmp_path / "out.png"
    job = tmp_path / "jobs" / "job.pkl"
    job.parent.mkdir()
    O.write_job(job, scene(), settings(spp=4000), None, out)
    p = subprocess.Popen([sys.executable, "-m", "orrunfx.app", "--render", str(job)], stdout=subprocess.PIPE, text=True, env=O.worker_env())
    for line in p.stdout:
        if line.startswith("RENDER_PROGRESS"):
            (job.parent / O.STOP_FILE).touch()
            break
    p.communicate(timeout=120)
    assert p.returncode == 3 and not out.exists() and list(T.folder_for(out).glob("tile_*.npz"))
