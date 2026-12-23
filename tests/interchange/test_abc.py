# SPDX-License-Identifier: GPL-3.0-or-later
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import shot

from orrunfx.interchange import abc_in, abc_out
from orrunfx.interchange import model as M


def test_round_trip(tmp_path):
    a = shot.make()
    notes = abc_out.write(a, tmp_path / "s.abc")
    assert len(notes) == 2 and "skeleton" in notes[0] and "material settings" in notes[1]
    b = abc_in.read(tmp_path / "s.abc")
    assert b.fps == 24 and np.allclose(b.frames, a.frames) and b.notes == []
    for name in ("crate", "flag", "arm"):
        ma, mb = (d.nodes[shot.by_name(d, name)].data for d in (a, b))
        assert np.array_equal(ma.counts, mb.counts) and np.array_equal(ma.indices, mb.indices)
        assert np.abs(shot.corners(a, name) - shot.corners(b, name)).max() < 1e-6
    ma, mb = (d.nodes[shot.by_name(d, "crate")].data for d in (a, b))
    assert np.abs(ma.uv - mb.uv).max() < 1e-7 and np.abs(ma.normals - mb.normals).max() < 1e-6
    assert [b.materials[k].name for k in mb.material] == [a.materials[k].name for k in ma.material]
    ca, cb = shot.by_name(a, "shot_cam"), shot.by_name(b, "shot_cam")
    assert np.abs(a.world(ca) - b.world(cb)).max() < 1e-9
    assert np.abs(a.nodes[ca].data.fov_y() - b.nodes[cb].data.fov_y()).max() < 1e-9


def test_what_changes_in_number_keeps_every_frame(tmp_path):
    rng = np.random.default_rng(2)
    a = M.Doc(frames=np.arange(3.0) + 10, fps=30.0)
    drops = [rng.random((n, 3)) for n in (4, 0, 7)]
    a.add(M.Node("spray", -1, np.eye(4), M.Points(drops, 0.02)))
    boxes = [shot.box((1, 1, k + 1.0)) for k in range(3)]
    boxes[1] = M.Mesh(np.eye(3), np.array([3]), np.arange(3), np.zeros((3, 2)), np.ones((3, 3)))
    a.add(M.Node("water", -1, np.eye(4), M.MeshFrames(boxes)))
    a.add(M.Node("hair", -1, np.eye(4), M.Curves(rng.random((3, 5, 3)), np.array([2, 3]), 0.004)))
    abc_out.write(a, tmp_path / "s.abc")
    b = abc_in.read(tmp_path / "s.abc")
    assert b.fps == 30 and list(b.frames) == [10, 11, 12]
    spray, water, hair = (b.nodes[shot.by_name(b, n)].data for n in ("spray", "water", "hair"))
    for x, y in zip(drops, spray.points, strict=True):
        assert x.shape == y.shape and np.allclose(x, y, atol=1e-6)
    assert spray.widths == pytest.approx(0.02)
    for x, y in zip(boxes, water.frames, strict=True):
        assert np.array_equal(x.indices, y.indices) and np.allclose(x.points, y.points, atol=1e-6)
    assert np.allclose(hair.points, a.nodes[2].data.points, atol=1e-6) and list(hair.counts) == [2, 3]


def test_another_rate_reads_between_the_samples(tmp_path):
    a = shot.make()
    abc_out.write(a, tmp_path / "s.abc")
    b = abc_in.read(tmp_path / "s.abc", fps=48)
    assert len(b.frames) == 9
    flag = b.world_points(shot.by_name(b, "flag"))
    truth = a.world_points(shot.by_name(a, "flag"))
    assert np.allclose(flag[::2], truth, atol=1e-6) and np.allclose(flag[1::2], (truth[1:] + truth[:-1]) / 2, atol=1e-6)


def test_cut_short_or_odd_files_say_so(tmp_path):
    abc_out.write(shot.make(), tmp_path / "s.abc")
    raw = (tmp_path / "s.abc").read_bytes()
    bad = tmp_path / "bad.abc"
    for n in (0, 5, 12, 40, len(raw) // 3, len(raw) - 5):
        bad.write_bytes(raw[:n])
        with pytest.raises(M.InterchangeError):
            abc_in.read(bad)
    bad.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(100))
    with pytest.raises(M.InterchangeError, match="HDF5"):
        abc_in.read(bad)
    rng = np.random.default_rng(0)
    for _ in range(300):
        b = bytearray(raw)
        for at in rng.integers(8, len(raw), 6):
            b[at] = rng.integers(0, 256)
        bad.write_bytes(b)
        try:
            abc_in.read(bad)
        except M.InterchangeError:
            pass


def test_every_kind_of_transform_step():
    v = np.array([[0.0, 0, 2, 90]])
    turn = abc_in._op(2, v)[0]
    assert np.allclose(turn, shot.turn(2, 90.0)) and np.allclose(abc_in._op(4, np.array([30.0])), shot.turn(0, 30.0))
    assert np.allclose(abc_in._op(1, np.array([1.0, 2, 3])), shot.shift([1, 2, 3]))
    assert np.allclose(abc_in._op(0, np.array([1.0, 2, 3])), np.diag([1, 2, 3, 1]))


def test_hidden_objects_and_what_is_under_them_stay_out(tmp_path, monkeypatch):
    box = replace(shot.box(), material=None)
    d = M.Doc([M.Node("group"), M.Node("hull", 0, np.eye(4), box), M.Node("shown_again", 0, np.eye(4), box),
               M.Node("cam", 0, np.eye(4), M.Camera()), M.Node("other", -1, np.eye(4), box)])
    cls = next(c for c in vars(abc_out).values() if isinstance(c, type) and hasattr(c, "_xform"))
    inner = cls._xform

    def with_visible(self, name, *a):
        o = inner(self, name, *a)
        if name in ("group", "shown_again"):
            o.props.scalar("visible", 0 if name == "group" else 1, np.int8)
        return o

    monkeypatch.setitem(abc_out.PODS, np.dtype(np.int8), 2)
    monkeypatch.setattr(cls, "_xform", with_visible)
    abc_out.write(d, tmp_path / "v.abc")
    got = abc_in.read(tmp_path / "v.abc")
    shapes = [n for n in got.nodes if isinstance(n.data, M.Mesh)]
    assert len(shapes) == 2 and not any("hull" in n.name for n in shapes)
    assert any(isinstance(n.data, M.Camera) for n in got.nodes) and "1 hidden object" in got.notes[-1]
