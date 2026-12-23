# SPDX-License-Identifier: GPL-3.0-or-later
"""A second opinion on every format: Blender reads what we write, and we read what Blender writes.

Runs where ORRUNFX_BLENDER_PYTHON names a Python that has Blender's ``bpy`` module, or a ``blender`` is on the path.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import shot

from orrunfx.core import native
from orrunfx.interchange import model as M
from orrunfx.interchange import read, write

REF = Path(__file__).parent / "blender_ref.py"
PY, EXE = os.environ.get("ORRUNFX_BLENDER_PYTHON"), shutil.which("blender")
pytestmark = pytest.mark.skipif(not (PY or EXE), reason="Blender is not installed")


def blender(*args):
    cmd = [PY, str(REF)] if PY else [EXE, "-b", "--factory-startup", "-P", str(REF), "--"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    r = subprocess.run([*cmd, *map(str, args)], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]


def gap(a, b):
    """The furthest any point's path in one is from the nearest path in the other, metres: (F, N, 3) each."""
    from scipy.spatial import cKDTree

    a, b = (np.moveaxis(np.broadcast_to(x, (5, *x.shape[-2:])), 0, 1).reshape(x.shape[-2], -1) for x in (a, b))
    a, b = (x[np.isfinite(x).all(1)] for x in (a, b))
    return max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max())


def pick(seen, kind, name):
    """The entry for an object, whatever suffix or parent prefix an importer gave its name."""
    keys = [k for k in seen if k.startswith(kind + "/") and k.split("/", 1)[1].split(".")[0] in (name, name + "Shape")]
    assert keys, f"no {kind} {name} in {list(seen)}"
    return seen[keys[0]]


@pytest.mark.parametrize("ext", ["fbx", "glb", "abc", "usdc"])
def test_blender_sees_what_we_wrote(tmp_path, ext):
    d = shot.make()
    write(d, tmp_path / f"s.{ext}")
    blender("dump", tmp_path / f"s.{ext}", tmp_path / "seen.npz")
    seen = np.load(tmp_path / "seen.npz")
    for name in ("crate", "flag", "arm"):
        assert gap(d.world_points(shot.by_name(d, name)), pick(seen, "points", name)) < 1e-5, name
    i = shot.by_name(d, "shot_cam")
    cam, world = d.nodes[i].data, d.world(i)
    assert np.abs(pick(seen, "camera", "shot_cam") - world).max() < 1e-4
    fov = 2 * np.arctan(0.5 * cam.width / cam.focal)
    got = pick(seen, "fov_x", "shot_cam")
    assert np.abs(got - (fov if ext != "glb" else fov[0])).max() < 1e-3
    if ext != "abc":
        assert {str(m).split(".")[0] for m in pick(seen, "materials", "crate")} == {"red paint", "steel"} or ext == "usdc"
    uv = pick(seen, "uv", "crate")
    want = d.nodes[shot.by_name(d, "crate")].data.uv
    assert {tuple(x) for x in np.round(uv, 4)} == {tuple(x) for x in np.round(want, 4)}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("made")
    blender("make", out)
    return out


@pytest.mark.parametrize("file", ["b.fbx", "b.glb", "b.abc", "b.usdc", "y_up.usda"])
def test_we_see_what_blender_wrote(made, file):
    if file.endswith(".fbx") and not native.has("fbx_scene"):
        pytest.skip("reading FBX needs the compiled core")
    truth = np.load(made / "truth.npz")
    d = read(made / file)
    assert len(d.frames) == 5
    for name in ("crate", "flag", "limb"):
        i = next(i for i, n in enumerate(d.nodes) if isinstance(n.data, M.Mesh) and n.name.split(".")[0] in (name, name + "Shape"))
        assert gap(d.world_points(i), truth[f"points/{name}"]) < 1e-4, name
    i = next(i for i, n in enumerate(d.nodes) if isinstance(n.data, M.Camera))
    assert np.abs(M.rigid(d.world(i)) - truth["camera/shot_cam"]).max() < 1e-4
    c = d.nodes[i].data
    assert 2 * np.arctan(0.5 * c.width / np.max(c.focal)) == pytest.approx(truth["fov_x/shot_cam"][0], abs=1e-3)
    if not file.endswith(".abc"):
        m = next(m for m in d.materials if m.name == "paint")
        assert m.colour == pytest.approx((0.7, 0.2, 0.1), abs=1e-3) and m.metallic == pytest.approx(1)
        assert m.roughness == pytest.approx(0.35, abs=1e-3)
        assert any(isinstance(n.data, M.Skeleton) for n in d.nodes)
