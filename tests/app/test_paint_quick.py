# SPDX-License-Identifier: GPL-3.0-or-later
"""A fill on a finely painted object shows at once, then sharpens (docs/plans/painter-instant.md). Runs
tests/app/paint_quick_bench.py in its own process."""

import os
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("slangpy")

from test_paint_mode import bench

pytestmark = pytest.mark.timeout(900)


@pytest.fixture(scope="module")
def run():
    return bench("paint_quick_bench.py", timeout=840)


def test_a_fill_shows_the_quick_picture_then_the_fine_one(run):
    assert run["fill"] == [True, False]
    assert run["r"] == 16


def test_render_image_during_the_fine_cook_gets_the_fine_paint(run):
    assert run["final"] == [16]


def test_a_stroke_during_the_fine_cook_leaves_it_running(run):
    got = run["stroke meanwhile"]
    assert got["stopped"] == 0
    assert got["whole cooks"] == [], "after the stroke, only its own tiles cook: quick ones, then fine ones"


def test_another_change_stops_the_fine_cook(run):
    assert run["another change meanwhile"]["stopped"] == 1


def test_the_fine_paint_is_what_a_fresh_cook_gives(run):
    assert run["same"], "byte for byte, after quick pictures, a stroke half way and a stopped cook"


def test_a_job_lets_another_kind_through_half_way():
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.geo_jobs import GeoJobs

    app = QApplication.instance() or QApplication([])
    jobs = GeoJobs(sync=False)
    order, started, go = [], threading.Event(), threading.Event()

    def long():
        started.set()
        assert go.wait(20)
        assert not jobs.between("nothing of this kind")
        assert jobs.between("small")
        order.append("long")

    jobs.submit("long", long, lambda _r: None)
    assert started.wait(20)
    jobs.submit("small", lambda: order.append("small"), lambda _r: None)
    go.set()
    end = threading.Event()
    for _ in range(2000):
        app.processEvents()
        if jobs.idle:
            break
        end.wait(0.005)
    assert jobs.idle and order == ["small", "long"]
    jobs.close()
