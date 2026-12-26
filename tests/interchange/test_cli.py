# SPDX-License-Identifier: GPL-3.0-or-later
"""``orrunfx-shot`` in a process of its own: the pictures ``render_final`` makes, files other tools read, and an exit
code that tells the truth."""

import json
import os
import subprocess
import sys
from importlib.util import find_spec

import numpy as np
import pytest

import shot
from orrunfx.core.commands import Engine
from orrunfx.interchange import read, write
from orrunfx.interchange.cli import chunk_of, main


def _vulkan() -> bool:
    if find_spec("orrunrender") is None or find_spec("slangpy") is None:
        return False
    from orrunfx.app.vk.viewport import vulkan_available

    return vulkan_available()


VULKAN = _vulkan()


def run(*args, code=0):
    r = subprocess.run([sys.executable, "-m", "orrunfx.interchange.cli", *map(str, args)], capture_output=True, text=True,
                       timeout=500, env=os.environ)
    assert r.returncode == code, r.stderr[-2000:]
    return json.loads(r.stdout) if r.stdout else {}, r.stderr  # the result alone, whatever libraries print


def test_parts_cover_the_frames_once():
    for n in (1, 7, 48):
        for k in (1, 3, 8, 50):
            frames = list(range(5, 5 + n))
            parts = [chunk_of(frames, f"{i}/{k}") for i in range(1, k + 1)]
            assert sum(parts, []) == frames
            assert max(map(len, parts)) - min(map(len, parts)) <= 1
    for bad in ("0/3", "4/3", "2", "a/b", "1/0", "-1/2"):
        with pytest.raises(ValueError):
            chunk_of([1], bad)


def test_a_wrong_command_line_is_code_2(capsys):
    for bad in (["render", "a.orrun"], ["render", "a.orrun", "--frames", "x"], ["convert", "a.fbx"], ["boil"],
                ["render", "a.orrun", "--frames", "1-4", "--chunk", "5/4"], ["convert", "a", "b", "--scale", "0"],
                ["export", "a.orrun", "b.abc", "--frames", "1-6x2"]):
        with pytest.raises(SystemExit) as e:
            main(bad)
        assert e.value.code == 2, bad
    capsys.readouterr()


def test_convert_and_info(tmp_path):
    write(shot.make(), tmp_path / "a.glb")
    out, _ = run("convert", tmp_path / "a.glb", tmp_path / "b.usdc", "--scale", 2)
    assert out["ok"] and out["bytes"] > 0
    a, b = read(tmp_path / "a.glb"), read(tmp_path / "b.usdc")
    size = [np.ptp(np.concatenate([d.at(1.0).world_points(i) for i, n in enumerate(d.nodes)
                                   if type(n.data).__name__ == "Mesh"]), axis=0) for d in (a, b)]
    np.testing.assert_allclose(size[1], 2 * size[0], rtol=1e-5)
    said, _ = run("info", tmp_path / "b.usdc")
    assert said["moves"] and {"mesh", "camera", "skeleton"} <= {o["kind"] for o in said["objects"]}
    (tmp_path / "bad.fbx").write_bytes(b"not a scene")
    out, err = run("convert", tmp_path / "bad.fbx", tmp_path / "c.abc", code=1)
    assert not out["ok"] and out["error"] and "Traceback" not in err and not (tmp_path / "c.abc").exists()


@pytest.mark.usefixtures("vulkan")
def test_export_simulates_to_the_range(tmp_path):
    e = Engine()
    e.create_object(kind="rigid_box", name="crate", position=[0.0, 0.0, 1.0], half_extents=[0.1, 0.1, 0.1])
    e.save_scene(str(tmp_path / "s.orrun"))
    out, _ = run("export", tmp_path / "s.orrun", tmp_path / "s.abc", "--frames", "2-6")
    assert (out["start"], out["end"]) == (2, 6)
    e.start_recording()
    e.step(6)
    e.export_scene(str(tmp_path / "here.abc"), start=2, end=6)
    a, b = read(tmp_path / "s.abc"), read(tmp_path / "here.abc")
    for f in (2, 6):
        pa, pb = ([d.at(f).world_points(i) for i, n in enumerate(d.nodes) if type(n.data).__name__ == "Mesh"][0]
                  for d in (a, b))
        np.testing.assert_allclose(pa, pb, atol=1e-6)


@pytest.mark.skipif(not VULKAN, reason="needs Orrastra Render and a Vulkan device")
def test_render_is_render_final(tmp_path):
    from PIL import Image

    e = Engine()
    e.create_object(kind="rigid_box", name="crate", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    e.set_render_settings(width=48, height=32, spp=2, denoise=False, seed=3,
                          camera={"eye": [2, -2, 1], "target": [0, 0, 0.3], "fov": 35})
    e.save_scene(str(tmp_path / "s.orrun"))
    out, err = run("render", tmp_path / "s.orrun", "--frames", "1-3", "--out", tmp_path / "cli_##.exr")
    assert out["frames"] == [1, 2, 3] and "[3/3]" in err
    e.render_final(frames="1-3", output=str(tmp_path / "py_##.exr"))
    pics = []
    for f in (1, 2, 3):
        a, b = (np.asarray(Image.open(tmp_path / f"{k}_{f:02d}.png")) for k in ("cli", "py"))
        assert (a == b).all(), f
        pics.append(a)
    assert (pics[0] != pics[2]).any()  # the crate falls
    # a farm's second machine, and a run after a crash
    (tmp_path / "cli_03.png").unlink()
    out, _ = run("render", tmp_path / "s.orrun", "--frames", "1-3", "--chunk", "2/2", "--skip-existing", "--out",
                 tmp_path / "cli_##.exr")
    assert out["frames"] == [3] and out["skipped"] == [2]
    assert (np.asarray(Image.open(tmp_path / "cli_03.png")) == pics[2]).all()


@pytest.mark.skipif(not VULKAN, reason="needs Orrastra Render and a Vulkan device")
def test_a_frame_that_fails_is_code_1(tmp_path):
    out, _ = run("render", tmp_path / "none.orrun", "--frames", "1", code=1)
    assert "none.orrun" in out["error"]
    write(shot.make(), tmp_path / "set.usda")
    e = Engine()
    e.import_scene(str(tmp_path / "set.usda"), kind="geometry")
    e.set_render_settings(width=32, height=24, spp=1, denoise=False)
    e.save_scene(str(tmp_path / "s.orrun"))
    run("render", tmp_path / "s.orrun", "--frames", "2", "--out", tmp_path / "a.png")
    assert (tmp_path / "a.png").stat().st_size
    (tmp_path / "set.usda").unlink()
    out, _ = run("render", tmp_path / "s.orrun", "--frames", "2", "--out", tmp_path / "b.png", code=1)
    assert "set.usda" in out["error"], out


@pytest.mark.skipif(not VULKAN, reason="needs Orrastra Render and a Vulkan device")
def test_a_picture_without_its_node_is_rendered_again(tmp_path):
    write(shot.make(), tmp_path / "set.usda")
    e = Engine()
    e.import_scene(str(tmp_path / "set.usda"), kind="geometry")
    e.create_object(kind="rigid_box", name="crate", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    e.set_render_settings(width=32, height=24, spp=1, denoise=False)
    e.save_scene(str(tmp_path / "s.orrun"))
    (tmp_path / "set.usda").rename(tmp_path / "away.usda")
    args = ("render", tmp_path / "s.orrun", "--frames", "1", "--out", tmp_path / "r_##.exr", "--skip-existing")
    run(*args, code=1)
    assert not list(tmp_path.glob("r_*"))
    (tmp_path / "away.usda").rename(tmp_path / "set.usda")
    out, _ = run(*args)
    assert out["frames"] == [1] and not out["skipped"] and (tmp_path / "r_01.png").exists()
