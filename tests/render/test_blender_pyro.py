# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke and fire in Blender: a real gas sequence from the engine, shaded and rendered in Cycles (needs bpy)."""

import json
import shutil

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from orrunfx.gas.vdb import VdbGrid, write_vdb  # noqa: E402
from orrunfx.render import blender_pyro as bp  # noqa: E402


@pytest.fixture(scope="module")
def gas(tmp_path_factory):
    """A small fire written the way export_gas_sequence writes it (numpy only: this job has no warp)."""
    folder = tmp_path_factory.mktemp("pyro") / "gas"
    folder.mkdir()
    tiles = np.array([[i, j, k] for i in (-1, 0) for j in (-1, 0) for k in (0, 1)])
    ijk = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1)
    frames = []
    for f in (3, 6):
        pos = (tiles[:, None, None, None, :] * 8 + ijk[None] + 0.5) * 0.05
        r = np.linalg.norm(pos - (0.0, 0.0, 0.25 + 0.02 * f), axis=-1)
        blob = np.clip(1.0 - r / 0.3, 0.0, 1.0).astype(np.float32)
        grids = [VdbGrid("density", tiles, blob * 0.5, 0.05, (0, 0, 0)),
                 VdbGrid("temperature", tiles, blob * 1800.0, 0.05, (0, 0, 0)),
                 VdbGrid("flame", tiles, (blob > 0.6).astype(np.float32), 0.05, (0, 0, 0))]
        write_vdb(folder / f"gas_{f:04d}.vdb", grids)
        frames.append({"frame": f, "file": f"gas_{f:04d}.vdb"})
    (folder / "pyro.json").write_text(json.dumps({
        "format": "orrunfx-pyro-1", "domain": "fire", "lo": [-0.4, -0.4, 0.0], "hi": [0.4, 0.4, 0.8],
        "voxel_size": 0.05, "ambient": 293.15, "fps": 24, "burns": True, "frames": frames}))
    return folder


@pytest.mark.parametrize("text,expected", [("all", [3, 6]), ("6", [6]), ("1-6", [3, 6]), ("6 3 9", [6, 3])])
def test_parse_frames_keeps_written_frames(text, expected):
    assert bp.parse_frames(text, [3, 6]) == expected


def test_manifest_describes_the_domain(gas):
    man = json.loads((gas / "pyro.json").read_text())
    assert man["format"] == "orrunfx-pyro-1" and man["burns"] is True
    assert [f["file"] for f in man["frames"]] == ["gas_0003.vdb", "gas_0006.vdb"]
    assert all((gas / f["file"]).is_file() for f in man["frames"])


@pytest.mark.parametrize("brightness", [None, 40.0])
def test_the_domains_flame_brightness_reaches_the_material(gas, tmp_path, brightness):
    gas = shutil.copytree(gas, tmp_path / "gas")
    man = json.loads((gas / "pyro.json").read_text())
    if brightness is not None:  # (exports from before it have none)
        (gas / "pyro.json").write_text(json.dumps({**man, "flame_brightness": brightness}))
    bp.build(bp.args(["--dir", str(gas), "--out", str(tmp_path / "f_####"), "--frames", "6", "--device", "CPU"]))
    nt = bpy.data.objects["Pyro"].active_material.node_tree
    vol = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeVolumePrincipled")
    times = vol.inputs["Blackbody Intensity"].links[0].from_node.inputs[1].default_value
    assert times == pytest.approx(6.0 * (brightness or 1.0))


@pytest.mark.parametrize("soot", [False, True])
def test_the_domains_look_settings_reach_the_material(soot):
    m = bp.pyro_material(293.15, 6.0, 6.0, "smoke", soot, {"smoke_color": [1.0, 0.5, 0.0], "smoke_opacity": 2.0,
                                                            "smoke_scatter": 0.6, "flame_tint": [0.2, 0.4, 1.0]})
    vol = next(n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeVolumePrincipled")
    assert tuple(vol.inputs["Color"].default_value)[:3] == pytest.approx([0.86, 0.425, 0.0])
    assert vol.inputs["Anisotropy"].default_value == pytest.approx(0.6)
    assert vol.inputs["Density"].links[0].from_node.inputs[1].default_value == pytest.approx(12.0)
    assert tuple(vol.inputs["Blackbody Tint"].default_value)[:3] == pytest.approx([0.2, 0.4, 1.0])


def test_build_and_render_fire(gas, tmp_path):
    a = bp.args(["--dir", str(gas), "--out", str(tmp_path / "f_####"), "--frames", "6", "--samples", "4",
                 "--res", "64x36", "--device", "CPU", "--blend", str(tmp_path / "s.blend")])  # fmt: skip
    info = bp.build(a)
    assert info["frames"] == [6] and info["burns"]
    vol = bpy.data.objects["Pyro"]
    assert vol.type == "VOLUME" and vol.active_material.name == "Pyro"
    nodes = {n.bl_idname for n in vol.active_material.node_tree.nodes}
    assert "ShaderNodeVolumePrincipled" in nodes
    out = bp.render(a, info)
    assert len(out) == 1 and (tmp_path / "f_0006.png").stat().st_size > 0
    vol.data.grids.load()
    assert {"density", "temperature", "flame"} <= {g.name for g in vol.data.grids}
    assert (tmp_path / "s.blend").is_file()


def test_missing_frames_are_a_clear_error(gas, tmp_path):
    a = bp.args(["--dir", str(gas), "--out", str(tmp_path / "f"), "--frames", "99"])
    with pytest.raises(RuntimeError, match="were written"):
        bp.build(a)


def test_soot_glows_as_much_as_planck_says(tmp_path):
    """A slab of hot soot seen straight on: (1 - exp(-k d)) of black-body light at its temperature, relative between two
    temperatures as in the app's own renderers (burning with oxygen, docs/PYRO.md)."""
    n, light = 16, {}
    tiles = np.array([[i, j, k] for i in (-1, 0) for j in (-1, 0) for k in (0, 1)])
    one = np.ones((len(tiles), 8, 8, 8), np.float32)
    for kelvin in (1500.0, 1800.0):
        folder = tmp_path / f"t{kelvin:.0f}"
        folder.mkdir()
        write_vdb(folder / "gas_0001.vdb", [VdbGrid("density", tiles, one * 1e-6, 0.05, (0, 0, 0)),
                                            VdbGrid("temperature", tiles, one * (kelvin - 293.15), 0.05, (0, 0, 0)),
                                            VdbGrid("flame", tiles, one * 0.1, 0.05, (0, 0, 0))])
        (folder / "pyro.json").write_text(json.dumps({
            "format": "orrunfx-pyro-1", "domain": "fire", "lo": [-0.4, -0.4, 0.0], "hi": [0.4, 0.4, 0.8], "voxel_size": 0.05,
            "ambient": 293.15, "fps": 24, "burns": True, "fire": "soot", "frames": [{"frame": 1, "file": "gas_0001.vdb"}]}))
        a = bp.args(["--dir", str(folder), "--out", str(tmp_path / "x_####"), "--frames", "1", "--device", "CPU"])
        bp.build(a)
        sc = bpy.context.scene
        for o in list(sc.objects):
            if o.type in ("LIGHT", "MESH"):
                bpy.data.objects.remove(o)
        sc.world = None
        cam = sc.camera
        cam.data.type, cam.data.ortho_scale = "ORTHO", 0.2
        cam.animation_data_clear()
        cam.constraints.clear()
        cam.rotation_mode, cam.rotation_euler, cam.location = "XYZ", (np.pi / 2, 0.0, 0.0), (0.0, -3.0, 0.4)
        r = sc.render
        r.resolution_x = r.resolution_y = n
        r.resolution_percentage = 100
        r.image_settings.file_format, r.image_settings.color_depth = "OPEN_EXR", "32"
        r.filepath = str(tmp_path / f"p{kelvin:.0f}.exr")
        sc.cycles.samples, sc.cycles.use_denoising = 32, False
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(r.filepath)
        px = np.array(im.pixels[:]).reshape(n, n, -1)[..., :3].mean((0, 1))
        light[kelvin] = float(px @ (0.2126, 0.7152, 0.0722))
    want = bp.FIRE_EXPOSURE * (1.0 - np.exp(-bp.SOOT_K * 0.1 * 0.8))
    assert light[1800.0] == pytest.approx(want, rel=0.1)
    assert light[1800.0] / light[1500.0] == pytest.approx(np.exp(bp.LUM_K * (1 / 1500 - 1 / 1800)), rel=0.05)
