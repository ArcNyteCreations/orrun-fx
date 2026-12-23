# SPDX-License-Identifier: GPL-3.0-or-later
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import shot

from orrunfx.interchange import gltf_io
from orrunfx.interchange import model as M


@pytest.mark.parametrize("ext", [".glb", ".gltf"])
def test_round_trip(tmp_path, ext):
    a = shot.make()
    notes = gltf_io.write(a, tmp_path / f"s{ext}")
    b = gltf_io.read(tmp_path / f"s{ext}")
    assert b.fps == 24 and np.allclose(b.frames, a.frames)
    for name in ("crate", "flag", "arm"):
        assert np.abs(shot.sorted_corners(a, name) - shot.sorted_corners(b, name)).max() < 1e-5
    ca, cb = shot.by_name(a, "shot_cam"), shot.by_name(b, "shot_cam")
    assert np.abs(a.world(ca) - b.world(cb)).max() < 1e-5
    assert b.nodes[cb].data.fov_y() == pytest.approx(a.nodes[ca].data.fov_y()[0], rel=1e-6)
    assert any("lens" in n for n in notes)
    assert [m.name for m in b.materials] == ["red paint", "steel"]
    assert b.materials[1].metallic == 1 and b.materials[0].colour == pytest.approx((0.8, 0.1, 0.05))


def test_uv_and_materials_follow_their_corners(tmp_path):
    a = shot.make()
    gltf_io.write(a, tmp_path / "s.glb")
    b = gltf_io.read(tmp_path / "s.glb")

    def rows(d):
        i = shot.by_name(d, "crate")
        m = d.nodes[i].data
        c, poly = M.triangles(m.counts, m.indices)
        p = d.world_points(i)[0][m.indices[c.ravel()]]
        r = np.concatenate([p, m.uv[c.ravel()], np.repeat(m.material[poly], 3)[:, None]], 1)
        return r[np.lexsort(np.round(r, 4).T)]

    assert np.abs(rows(a) - rows(b)).max() < 1e-5


def test_cut_short_or_odd_files_say_so(tmp_path):
    gltf_io.write(shot.make(), tmp_path / "s.glb")
    raw = (tmp_path / "s.glb").read_bytes()
    bad = tmp_path / "bad.glb"
    for n in (0, 3, 12, 40, len(raw) // 2, len(raw) - 5):
        bad.write_bytes(raw[:n])
        with pytest.raises(M.InterchangeError):
            gltf_io.read(bad)
    g = tmp_path / "x.gltf"
    for doc in ([], {"asset": {"version": "1.0"}}, {"asset": {"version": "2.0"}, "nodes": [{"children": [0]}]},
                {"asset": {"version": "2.0"}, "extensionsRequired": ["KHR_draco_mesh_compression"]},
                {"asset": {"version": "2.0"}, "buffers": [{"uri": "../secret.bin", "byteLength": 4}]}):
        g.write_text(json.dumps(doc))
        with pytest.raises(M.InterchangeError):
            gltf_io.read(g)


def test_one_clip_of_several(tmp_path):
    gltf_io.write(shot.make(), tmp_path / "s.gltf")
    g = json.loads((tmp_path / "s.gltf").read_text())
    g["animations"].append({**g["animations"][0], "name": "again", "channels": g["animations"][0]["channels"][:1]})
    (tmp_path / "s.gltf").write_text(json.dumps(g))
    assert "again" in gltf_io.read(tmp_path / "s.gltf").notes[0]
    assert gltf_io.read(tmp_path / "s.gltf", clip="again").notes == []
    with pytest.raises(M.InterchangeError, match="shot, again"):
        gltf_io.read(tmp_path / "s.gltf", clip="run")
