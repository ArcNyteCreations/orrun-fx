# SPDX-License-Identifier: GPL-3.0-or-later
"""Characters in the viewport: the posed mesh from the snapshot."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import character_view as CV  # noqa: E402
from orrunfx.app.theme import TOKENS  # noqa: E402
from orrunfx.app.viewport import Viewport  # noqa: E402
from orrunfx.app.worker import Snapshot  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402

DATA = Path(__file__).parents[1] / "data" / "insideout"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    wait_until(cond, timeout, pump=app.processEvents)


def tetra():
    pts = np.array([[0, 0, 1.0], [0.3, 0, 1.0], [0, 0.3, 1.0], [0, 0, 1.4]], np.float32)
    tris = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)
    return pts, tris


def test_faces_triangulate_and_normals_face_out():
    assert CV.triangulate_faces([3, 4], [0, 1, 2, 3, 4, 5, 6]).tolist() == [[0, 1, 2], [3, 4, 5], [3, 5, 6]]
    pts, tris = tetra()
    n = CV.vertex_normals(pts, tris)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    centre = pts.mean(0)
    assert ((n * (pts - centre)).sum(1) > 0).all()  # outward, for an outward-wound mesh
    lo, hi = CV.bounds({"a": {"mesh": {"points": pts, "triangles": tris}}})
    assert np.allclose(lo, pts.min(0)) and np.allclose(hi, pts.max(0))
    assert CV.bounds({}) is None


@pytest.mark.usefixtures("vulkan")
def test_gather_reads_a_package_and_poses_it_through_the_shot():
    pytest.importorskip("pxr")
    e = Engine()
    e.import_character(str(DATA / "shot_lean.usda"), name="leaning", position=[1, 0, 0])
    g = CV.gather(e)["leaning"]
    assert g["source"] == "package"
    first = g["mesh"]["points"].copy()
    assert g["mesh"]["triangles"].shape == (176, 3) and first[:, 0].min() == pytest.approx(1 - 0.16, abs=1e-5)
    e.new_scene(preset="fluid_tank_gate", spacing=0.1, device="cpu")
    e.import_character(str(DATA / "shot_lean.usda"), name="leaning")
    e.build()
    e.step(24)  # one second in: the hips walked 10 cm along x
    later = CV.gather(e)["leaning"]["mesh"]["points"]
    assert later[:, 0].mean() > first[:, 0].mean() - 1 + 0.05


def test_gather_takes_core_characters_from_their_solver():
    pts, tris = tetra()

    class Solver:
        def skin_mesh(self, name):
            return pts, tris

        def skin_faces(self, name):
            return [3] * len(tris), tris.ravel()

    engine = SimpleNamespace(scene=SimpleNamespace(characters=[SimpleNamespace(name="Kestrel")], mesh_colliders=[]),
                             sim=SimpleNamespace(time=0.5, solvers={"character": Solver()}))
    g = CV.gather(engine)["Kestrel"]
    assert g["source"] == "core" and g["mesh"]["triangles"].tolist() == tris.tolist()
    broken = SimpleNamespace(skin_mesh=lambda n: 1 / 0, skin_faces=lambda n: None)  # never takes the viewport down
    engine.sim.solvers["character"] = broken
    assert CV.gather(engine)["Kestrel"] == {"mesh": None, "hair": None, "source": "core"}


def make_viewport(app):
    v = Viewport()
    v.resize(800, 500)
    v.show()
    pts, tris = tetra()
    v.set_scene(SimpleNamespace(tank=None, rigid_boxes=[], liquid_bodies=[]))
    v.set_snapshot(Snapshot(0, 0.0, characters={"K": {"mesh": {"points": pts, "triangles": tris},
                                                       "source": "core"}}))
    v.frame_all()
    app.processEvents()
    return v


def colours(img, x0, x1):
    """Colours in a vertical strip, leaving out the axis gizmo in the bottom-left corner (its red and green
    lines blend into warm, skin-like pixels where they antialias, depending on the machine's rasteriser)."""
    h = img.height()
    return {img.pixelColor(x, y).name() for x in range(x0, x1, 3) for y in range(0, h, 3)
            if not (x < 80 and y > h - 80)}


def near(c, target, tol=40):
    a, b = QColor(c), QColor(target)
    return all(abs(p - q) < tol for p, q in zip(a.getRgb()[:3], b.getRgb()[:3], strict=True))


def test_a_character_draws_in_clay(app):
    v = make_viewport(app)
    img = v.grab().toImage()
    assert any(near(c, TOKENS["char.clay"], 70) for c in colours(img, 0, img.width()))
    v.close()


def test_hidden_characters_are_not_drawn(app):
    v = make_viewport(app)
    v.hidden.add("K")
    assert v.characters() == {} and v.character_bounds() is None
    v.close()


@pytest.mark.usefixtures("undrawn_water")
def test_imported_character_draws_in_the_window(app):
    pytest.importorskip("pxr")
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(end_frame=24)
    w.resize(1400, 900)
    w.show()
    try:
        w.load_preset("fluid_tank_gate", spacing=0.08, device="cpu")
        wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
        w.import_character(str(DATA / "TestBody"))
        wait(app, lambda: not w.busy and w.frames and "TestBody" in (w.frames[min(w.frames)].characters or {}))
        wait(app, lambda: "TestBody" in w.viewport.characters())
        w.set_workspace("Poly")
        assert w.character_panel.current["triangles"] == 176
        w.viewport.frame_all()
        lo, hi = w.viewport.character_bounds()
        assert hi[2] == pytest.approx(1.5, abs=1e-4)
    finally:
        w.close()


def test_the_dots_view_draws_each_view_where_it_is_picked(app, monkeypatch):
    v = make_viewport(app)
    h = v.height()
    v.set_views([(1, (0, 0, 300, h), {}), (2, (306, 0, 200, h), {})])
    seen = []
    monkeypatch.setattr(v, "_draw_contents", lambda p, w, h: seen.append((round(p.transform().dx()), w)))
    v.grab()
    assert set(seen) == {(0, 300), (306, 200)} and seen[-1] == v.view_span()
    v.close()
