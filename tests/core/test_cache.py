# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from orrunfx.core.cache import CacheRecorder, _ident
from orrunfx.scene.scene import LiquidBody, RigidBox, Scene


class FakeSim:
    def __init__(self, scene):
        self.scene, self.frame = scene, 0
        rigid = type("R", (), {"body_transforms": lambda s: np.array([[1, 2, 3 + self.frame, 0, 0, 0, 1]], np.float32)})()
        fluid = type("F", (), {"positions": lambda s: np.full((4, 3), float(self.frame), np.float32),
                                "flags": lambda s: np.zeros(4, np.uint32)})()
        self.solvers = {"rigid": rigid, "liquid": fluid}


def scene():
    s = Scene()
    s.rigid_boxes.append(RigidBox("crate 1", (0, 0, 0), (0.1, 0.2, 0.3)))
    s.liquid_bodies.append(LiquidBody("water", lo=(0, 0, 0), hi=(1, 1, 1)))
    return s


def test_record_and_write(tmp_path):
    sim, rec = FakeSim(scene()), CacheRecorder()
    for f in range(3):
        sim.frame = f
        rec.record(sim)
    rec.record(sim)  # same frame twice is replaced, not duplicated
    assert len(rec.frames) == 3
    info = rec.write_usda(tmp_path / "c.usda", sim.scene)
    assert info == {"path": str(tmp_path / "c.usda"), "frames": 3, "start": 0, "end": 2}
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(tmp_path / "c.usda"))
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/crate_1"))
    assert tuple(xf.ComputeLocalToWorldTransform(2).ExtractTranslation()) == pytest.approx((1, 2, 5))
    pts = UsdGeom.Points(stage.GetPrimAtPath("/World/water")).GetPointsAttr().Get(1)
    assert len(pts) == 4 and tuple(pts[0]) == pytest.approx((1, 1, 1))
    del pxr


def test_quaternion_order(tmp_path):
    # Our arrays hold quaternions as (x, y, z, w); USD's quatf is (w, x, y, z)
    from pxr import Usd

    sim, rec = FakeSim(scene()), CacheRecorder()
    sim.solvers["rigid"].body_transforms = lambda: np.array([[0, 0, 0, 0.1, 0.2, 0.3, 0.9]], np.float32)
    rec.record(sim)
    rec.write_usda(tmp_path / "q.usda", sim.scene)
    stage = Usd.Stage.Open(str(tmp_path / "q.usda"))
    q = stage.GetPrimAtPath("/World/crate_1").GetAttribute("xformOp:orient").Get(0)
    assert (q.GetReal(), *q.GetImaginary()) == pytest.approx((0.9, 0.1, 0.2, 0.3))


def test_identifiers():
    assert _ident("crate 1") == "crate_1"
    assert _ident("1st") == "_1st"


def test_tank_written_as_guide_cube(tmp_path):
    from orrunfx.scene.scene import Tank

    s = scene()
    s.tank = Tank((0, 0, 0), (1.2, 0.6, 1.0))
    sim, rec = FakeSim(s), CacheRecorder()
    rec.record(sim)
    text = (tmp_path / "t.usda").read_text() if rec.write_usda(tmp_path / "t.usda", s) else ""
    assert 'def Cube "tank"' in text and 'purpose = "guide"' in text
    assert "xformOp:translate = (0.6, 0.3, 0.5)" in text and "xformOp:scale = (0.6, 0.3, 0.5)" in text


def test_no_tank_no_tank_prim(tmp_path):
    s = scene()
    s.tank = None
    rec = CacheRecorder()
    rec.record(FakeSim(s))
    rec.write_usda(tmp_path / "n.usda", s)
    assert '"tank"' not in (tmp_path / "n.usda").read_text()


# -- recording to a crash-safe frame cache file ----------------------------------------------------------------
class RichSim(FakeSim):
    def __init__(self, scene):
        super().__init__(scene)
        me = self
        deb = type("D", (), {"chunks": lambda s: (np.full((2, 3), me.frame, np.float32), np.ones(2, np.float32), np.zeros((2, 3), np.float32)),
                             "dust": lambda s: (np.zeros((3, 3), np.float32), np.zeros(3, np.float32))})()
        self.solvers["rigid"].debris = deb
        ch = type("C", (), {"runs": [type("Run", (), {"obj": type("O", (), {"name": "kid"})()})()],
                            "skin_mesh": lambda s, n: (np.full((5, 3), me.frame, np.float64),),
                            "skin_faces": lambda s, n: (np.array([3]), np.array([0, 1, 2]))})()
        self.solvers["character"] = ch


def test_disk_recording_matches_memory(tmp_path):
    s = scene()
    mem, disk = CacheRecorder(), CacheRecorder(tmp_path / "rec.orc")
    sim = RichSim(s)
    for f in [0, 1, 2, 2]:
        sim.frame = f
        mem.record(sim)
        disk.record(sim)
    assert len(disk.frames) == 3 and disk.frames[-1]["frame"] == 2
    for a, b in zip(mem.frames, disk.frames):
        assert a.keys() == b.keys()
        np.testing.assert_array_equal(a["bodies"], b["bodies"])
        np.testing.assert_array_equal(a["debris"][0], b["debris"][0])
        np.testing.assert_array_equal(a["skins"]["kid"], b["skins"]["kid"])
    mem.write_usda(tmp_path / "m.usda", s)
    disk.write_usda(tmp_path / "d.usda", s)
    assert (tmp_path / "m.usda").read_text() == (tmp_path / "d.usda").read_text()
    disk.close()
    again = CacheRecorder(tmp_path / "rec.orc", resume=True)  # reopened (as after a crash): frames and faces kept
    assert len(again.frames) == 3 and set(again.faces) == {"kid"}
    again.write_usda(tmp_path / "r.usda", s)
    assert (tmp_path / "r.usda").read_text() == (tmp_path / "m.usda").read_text()
    again.close()  # Windows cannot delete a file that is still open
    fresh = CacheRecorder(tmp_path / "rec.orc")  # a new recording starts empty
    assert len(fresh.frames) == 0


def test_disk_recording_clear(tmp_path):
    sim, rec = FakeSim(scene()), CacheRecorder(tmp_path / "rec.orc")
    rec.record(sim)
    rec.clear()
    assert not rec.frames
    sim.frame = 4
    rec.record(sim)
    assert [f["frame"] for f in rec.frames] == [4]


def test_disk_full_stops_recording_not_the_sim(tmp_path, monkeypatch):
    sim, rec = FakeSim(scene()), CacheRecorder(tmp_path / "rec.orc")
    rec.record(sim)

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(rec._writer, "commit", full)
    sim.frame = 1
    rec.record(sim)  # does not raise
    assert rec.error and "frame 1" in rec.error and "No space" in rec.error
    monkeypatch.undo()
    sim.frame = 2
    rec.record(sim)  # stays stopped: no gap-filled cache
    assert [f["frame"] for f in rec.frames] == [0]
