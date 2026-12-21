# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit box clear of its object with an x-ray leader (bible v3 section 4, plan B4).

Gates: over 200 random object placements x 4 object sizes the box never overlaps the object's brackets plus the
48 px gap, stays inside the shot and off every panel; it takes the side with the most room; the x-ray leader runs
from an anchor ring on the object to the box, dashed only inside the object and never through another panel.
In the real window the same holds over 200 random camera poses."""

import math
import random

import pytest
from PySide6.QtCore import QPointF, QRect, QRectF, QSize
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx.app.stage.selection import GAP, XRay, crosses, marked, place_box, xray_leader

FREE = QRect(70, 64, 1780, 950)  # the shot between the Ls at 1920 x 1080
PANELS = [QRect(1500, 64, 350, 420), QRect(70, 860, 520, 154)]  # a floating drawer and the shelf
BOX = QSize(272, 236)
SIZES = (24, 120, 320, 520)


def _keep(obj: QRectF) -> QRectF:
    return marked(obj).adjusted(-GAP + 1, -GAP + 1, GAP - 1, GAP - 1)


@pytest.mark.parametrize("size", SIZES)
def test_box_never_covers_the_object_over_200_placements(size):
    r = random.Random(size)
    for _ in range(200):
        w, h = size * r.uniform(0.6, 1.4), size * r.uniform(0.6, 1.4)
        obj = QRectF(r.uniform(FREE.left(), FREE.right() - w), r.uniform(FREE.top(), FREE.bottom() - h), w, h)
        pl = place_box(obj, BOX, FREE, PANELS)
        box = QRectF(pl.rect)
        assert pl.side != "park", (obj, pl)  # there is always room somewhere at these sizes
        assert not box.intersects(_keep(obj)), (obj, pl)
        assert QRectF(FREE).contains(box), (obj, pl)
        assert not any(pl.rect.intersects(p) for p in PANELS), (obj, pl)


def test_the_side_with_the_most_room_wins():
    obj = QRectF(300, 400, 120, 120)  # far more room to the right than to the left
    assert place_box(obj, BOX, FREE, []).side == "right"
    obj = QRectF(1500, 600, 120, 120)  # more room to the left
    assert place_box(obj, BOX, FREE, []).side == "left"
    tall = QRect(500, 64, 700, 950)
    assert place_box(QRectF(560, 120, 580, 100), BOX, tall, []).side == "below"  # the room is under it


def test_a_box_too_big_for_every_side_still_finds_clear_shot():
    free = QRect(0, 0, 1200, 800)
    obj = QRectF(380, 260, 440, 280)  # each side has under a box's width, but the corners are clear
    pl = place_box(obj, QSize(300, 200), free, [])
    assert pl.side in ("free", "right", "left", "below", "above")
    assert not QRectF(pl.rect).intersects(_keep(obj)) and free.contains(pl.rect)


def test_object_filling_the_view_parks_covering_least():
    pl = place_box(QRectF(40, 40, 1700, 900), BOX, FREE, [])
    assert pl.side == "park"


@pytest.mark.parametrize("size", SIZES)
def test_xray_leader_dashed_inside_solid_outside_never_through_a_panel(size):
    r = random.Random(100 + size)
    drawn = 0
    for _ in range(200):
        w, h = size * r.uniform(0.6, 1.4), size * r.uniform(0.6, 1.4)
        obj = QRectF(r.uniform(FREE.left(), FREE.right() - w), r.uniform(FREE.top(), FREE.bottom() - h), w, h)
        pl = place_box(obj, BOX, FREE, PANELS)
        box = QRectF(pl.rect)
        end = {"left": QPointF(box.left(), box.center().y()), "right": QPointF(box.right() + 1, box.center().y()),
               "top": QPointF(box.center().x(), box.top()), "bottom": QPointF(box.center().x(), box.bottom() + 1)}[pl.near]
        ring = QPointF(obj.left() + w * r.random(), obj.top() + h * r.random())  # the clicked surface point
        x = xray_leader(ring, obj, box, end, [QRectF(p) for p in PANELS])
        if x is None:
            continue
        drawn += 1
        assert isinstance(x, XRay) and x.ring == ring
        o = marked(obj)
        assert o.adjusted(-0.01, -0.01, 0.01, 0.01).contains(x.out)  # the dash stops at the object's edge
        assert not crosses(x.out, x.end, o)  # the solid part is in the open
        assert not crosses(x.ring, x.end, box)
        assert not any(crosses(x.ring, x.end, QRectF(p)) for p in PANELS)
    assert drawn >= 170  # most placements get their leader (hidden only where it would pass under a panel)


def test_xray_leader_starts_at_the_pivot_when_nothing_was_clicked():
    obj = QRectF(400, 400, 100, 80)
    x = xray_leader(None, obj, QRectF(600, 380, 272, 236), QPointF(600, 440))
    assert x is not None and x.ring == obj.center()


# -- the real window: 200 random camera poses -------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _settle(app, n=4):
    for _ in range(n):
        app.processEvents()


def test_window_box_stays_clear_over_200_camera_poses(app):
    from orrunfx.app import theme as T
    from orrunfx.app.main_window import MainWindow

    win = MainWindow(layout="stage")
    try:
        win.show()
        app.processEvents()
        win.resize(1920, 1080)
        _settle(app, 5)
        win.send("create_object", kind="rigid_box", name="crate", position=[0.3, 0.2, 0.3], half_extents=[0.1] * 3)
        for _ in range(200):
            app.processEvents()
            if not win.busy and "crate" in win.engine.scene.object_names():
                break
            QTest.qWait(25)
        win.select("crate")
        _settle(app, 6)
        L, cam = win.sel_layer, win.viewport.camera
        r = random.Random(3)
        checked = 0
        for _ in range(200):
            cam.yaw = r.uniform(0, 2 * math.pi)
            cam.pitch = math.radians(r.uniform(-30, 70))
            cam.distance = r.uniform(1.2, 6.0)
            L.sync()
            obj = L.rect_of("crate")
            if obj is None or L.placement is None:
                continue
            box = QRectF(L.box.geometry())
            free = QRectF(L.free())
            assert free.contains(box), (box, free)
            if L.placement.side != "park":
                checked += 1
                assert not box.intersects(_keep(obj)), (obj, box, L.placement)
                assert isinstance(L.marks.line, XRay)  # the x-ray leader ties them
        assert checked >= 150
    finally:
        win.close()
        T.use_theme("classic")
