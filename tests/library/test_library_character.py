# SPDX-License-Identifier: GPL-3.0-or-later
"""An imported character saved to the Library comes back whole: its skin, face and rig, without converting anything again."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from orrunfx.character import body_look as BL
from orrunfx.character import face
from orrunfx.character import look_read as LR
from orrunfx.character.core.full_body import zanatomy_body
from orrunfx.character.core.package import Body, publish, read_character
from orrunfx.core.commands import Engine
from orrunfx.library.files import closure


@pytest.fixture
def someone(tmp_path, monkeypatch):
    """(engine, package folder) of a character with a baked look, a face and moving wrinkles' arrays; its shape is a small ball."""
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "library"))
    ch = zanatomy_body(name="someone", ligaments=False)
    t = np.linspace(0, np.pi, 9)[1:-1]
    u = np.arange(12) * np.pi / 6
    v = np.array([[0.1 * np.sin(a) * np.cos(b), 0.1 * np.sin(a) * np.sin(b), 1 + 0.1 * np.cos(a)] for a in t for b in u] + [[0, 0, 1.1], [0, 0, 0.9]])
    n = len(t) * 12
    f = [q for i in range(len(t) - 1) for j in range(12) for q in
         ([12 * i + j, 12 * i + 12 + j, 12 * i + (j + 1) % 12], [12 * i + (j + 1) % 12, 12 * i + 12 + j, 12 * i + 12 + (j + 1) % 12])]
    f = np.array(f + [[n, j, (j + 1) % 12] for j in range(12)] + [[n + 1, n - 12 + (j + 1) % 12, n - 12 + j] for j in range(12)])
    ch.body = Body(points=v, face_counts=np.full(len(f), 3), face_indices=f.ravel(), joint_indices=np.zeros((len(v), 1), int), joint_weights=np.ones((len(v), 1)))
    pub = publish(ch, tmp_path / "characters")
    img = np.zeros((64, 64, 3), np.uint8) + np.uint8([90, 120, 170])
    uv = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]), (len(f), 1, 1))
    look = LR.FileLook(np.zeros(len(f), int), uv, [LR.Material("Shell", img, img, np.full((4, 4), 255, np.uint8), mapped=True)])
    BL.bake(pub.path, v, f, look, 4.0, skin=False)
    (Path(pub.path).parent / face.FILE).write_bytes(b"the face shapes")
    e = Engine()
    e.create_object("character", "someone", package=str(pub.path), tier="far")
    return e, Path(pub.path).parent


def names(d: Path) -> dict[str, bytes]:
    return {f.relative_to(d).as_posix(): f.read_bytes() for f in d.rglob("*") if f.is_file()}


def test_a_saved_character_keeps_its_skin_and_face(someone, monkeypatch):
    e, home = someone
    want = names(home)
    (home / "look" / "shell0.77.tmp.npz").write_bytes(b"half written")
    r = e.library_save("Someone", objects=["someone"])
    assert not r["missing"]
    shutil.rmtree(home)  # as on another computer, or in a year
    monkeypatch.setattr(BL, "bake", lambda *a, **k: pytest.fail("converted again"))
    new = Engine()
    placed = new.library_place(r["ref"])["objects"]
    package = Path(new.scene.find(placed[0]).package)
    assert names(package.parent) == want
    ch = read_character(str(package))
    got = BL.find(package, np.asarray(ch.body.face_indices).reshape(-1, 3))
    assert got is not None and got.stores()[0] is not None and len(ch.muscles) > 300
    (package.parent / "look" / "shell0.npz").write_bytes(b"noted down by a render")
    assert new.library_export([r["ref"]], str(home.parent / "someone.orrunlib"))


def test_a_character_that_lost_its_skin_says_so(someone):
    e, home = someone
    (home / BL.FOLDER / "mesh.npz").unlink()
    assert [Path(m).name for m in e.library_save("Someone", objects=["someone"])["missing"]] == ["mesh.npz"]
    shutil.rmtree(home / BL.FOLDER)
    assert [Path(m).name for m in e.library_save("Someone", objects=["someone"])["missing"]] == ["look.json"]


def test_somebody_elses_usd_brings_only_what_it_names(tmp_path):
    from pxr import Usd, UsdGeom

    for n in ("geo", "rig", "prop"):
        st = Usd.Stage.CreateNew(str(tmp_path / f"{n}.usda"))
        UsdGeom.Xform.Define(st, "/Prop")
        if n == "prop":
            st.GetRootLayer().subLayerPaths = ["./geo.usda"]
        st.GetRootLayer().Save()
    (tmp_path / "notes.txt").write_text("mine")
    assert sorted(f.name for f in closure(tmp_path / "prop.usda")[0]) == ["geo.usda", "prop.usda"]
