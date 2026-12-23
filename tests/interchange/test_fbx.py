# SPDX-License-Identifier: GPL-3.0-or-later
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import shot

from orrunfx.core import native
from orrunfx.interchange import fbx_in, fbx_out, images
from orrunfx.interchange import model as M

pytestmark = pytest.mark.skipif(not native.has("fbx_scene"), reason="needs the compiled core")


def test_round_trip(tmp_path):
    a = shot.make()
    assert fbx_out.write(a, tmp_path / "s.fbx") == []
    b = fbx_in.read(tmp_path / "s.fbx")
    assert b.fps == 24 and np.allclose(b.frames, a.frames) and b.notes == []
    for name in ("crate", "flag", "arm"):
        ma, mb = (d.nodes[shot.by_name(d, name)].data for d in (a, b))
        assert np.array_equal(ma.counts, mb.counts) and np.array_equal(ma.indices, mb.indices)
        assert np.abs(shot.corners(a, name) - shot.corners(b, name)).max() < 1e-5
    ma, mb = (d.nodes[shot.by_name(d, "crate")].data for d in (a, b))
    assert np.abs(ma.uv - mb.uv).max() < 1e-9 and np.abs(ma.normals - mb.normals).max() < 1e-6
    assert np.array_equal(ma.material, mb.material)
    ca, cb = shot.by_name(a, "shot_cam"), shot.by_name(b, "shot_cam")
    assert np.abs(a.world(ca) - b.world(cb)).max() < 1e-5
    lens_a, lens_b = a.nodes[ca].data, b.nodes[cb].data
    assert lens_b.fov_y() == pytest.approx(lens_a.fov_y(), rel=1e-6)
    assert (lens_b.near, lens_b.far) == pytest.approx((lens_a.near, lens_a.far))
    sa, sb = (d.nodes[shot.by_name(d, "arm_rig")].data for d in (a, b))
    assert sb.names == sa.names and np.array_equal(sa.parents, sb.parents)
    assert np.abs(sa.posed() - sb.posed()).max() < 1e-5 and np.abs(sa.bind - sb.bind).max() < 1e-6
    for x, y in zip(a.materials, b.materials, strict=True):
        assert (x.name, x.metallic) == (y.name, y.metallic) and y.colour == pytest.approx(x.colour)
        assert y.roughness == pytest.approx(x.roughness)


def test_turns_past_half_a_circle_stay_smooth():
    t = np.linspace(0, 720, 97)
    m = (shot.turn(2, t) @ shot.turn(1, 80 * np.sin(np.radians(t))) @ shot.turn(0, 2 * t))[:, :3, :3]
    e = fbx_out.euler(m)
    assert np.abs(np.diff(e, axis=0)).max() < 40
    back = shot.turn(2, e[:, 2]) @ shot.turn(1, e[:, 1]) @ shot.turn(0, e[:, 0])
    assert np.abs(back[:, :3, :3] - m).max() < 1e-9


def test_textures_travel_inside_the_file(tmp_path):
    rng = np.random.default_rng(1)
    pix = rng.integers(0, 256, (4, 6, 4), np.uint8)
    pix[..., 3] = 255
    a = shot.make(1)
    a.materials[0].images = {"colour": images.png(pix, "paint"), "metal_rough": images.png(pix, "mr")}
    a.materials[0].colour, a.materials[0].metallic, a.materials[0].roughness = (1, 1, 1), 1.0, 1.0
    fbx_out.write(a, tmp_path / "s.fbx")
    got = fbx_in.read(tmp_path / "s.fbx").materials[0]
    assert np.array_equal(images.pixels(got.images["colour"]), pix)
    assert np.array_equal(images.pixels(got.images["metal_rough"])[..., 1:3], pix[..., 1:3])
    assert (got.metallic, got.roughness) == (1.0, 1.0)


def test_cut_short_or_odd_files_say_so(tmp_path):
    fbx_out.write(shot.make(), tmp_path / "s.fbx")
    raw = (tmp_path / "s.fbx").read_bytes()
    bad = tmp_path / "bad.fbx"
    for n in (0, 5, 23, 40, len(raw) // 3, len(raw) // 2):
        bad.write_bytes(raw[:n])
        with pytest.raises(M.InterchangeError):
            fbx_in.read(bad)
    rng = np.random.default_rng(0)
    for _ in range(60):  # damaged bytes: an answer or a plain error, never a crash
        b = bytearray(raw)
        for at in rng.integers(27, len(raw), 6):
            b[at] = rng.integers(0, 256)
        bad.write_bytes(b)
        try:
            fbx_in.read(bad)
        except M.InterchangeError:
            pass
    with pytest.raises(M.InterchangeError):
        fbx_in.read(tmp_path / "missing.fbx")


def test_children_of_cameras_and_skinned_meshes_stay_put(tmp_path):
    a = shot.make()
    for parent in ("shot_cam", "arm"):
        a.add(M.Node(f"on_{parent}", shot.by_name(a, parent), shot.shift([0.1, 0.2, 0.3]), shot.box((0.1, 0.2, 0.3))))
    fbx_out.write(a, tmp_path / "s.fbx")
    b = fbx_in.read(tmp_path / "s.fbx")
    for name in ("on_shot_cam", "on_arm"):
        assert np.abs(shot.corners(a, name) - shot.corners(b, name)).max() < 1e-5
