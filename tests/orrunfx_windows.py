# SPDX-License-Identifier: GPL-3.0-or-later
"""Free the windows a test made (tests/app/conftest.py says why); also for tests outside tests/app that open the app."""

from __future__ import annotations

import gc

import numpy as np


def pool(scene, top: float = 0.2, speed: float = 2.0) -> dict:
    """A still, made-up pool in the scene's tank, as a Snapshot's fields: the Water's surface and its flow (0 to ``speed`` m/s
    along x). Needs Vulkan (the ``vulkan`` fixture)."""
    from orrunfx.core.flow_cells import cells_of
    from orrunfx.mpm.surface import points_store

    gap = 0.03
    lo, hi = np.array(scene.tank.lo) + 0.5 * gap, np.array(scene.tank.hi) - 0.5 * gap
    hi[2] = lo[2] + top
    x = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i], gap) for i in range(3)], indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    v = np.zeros_like(x)
    v[:, 0] = np.linspace(0, speed, len(x))
    name = scene.liquid_bodies[0].name
    return {"liquid_surfaces": {name: points_store(x, gap, name)}, "flows": {name: cells_of(x, v, 0.1)}}


def free_windows_made_here():
    """Fixture body: close and delete every top-level window made between the setup and the teardown."""
    try:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication
        from shiboken6 import isValid
    except ImportError:  # pragma: no cover - app tests skip without Qt anyway
        yield
        return
    app = QApplication.instance()
    before = {id(w) for w in app.topLevelWidgets()} if app else set()
    was = gc.isenabled()
    # Python collects on whichever thread allocates: a node preview or a flesh worker would take a dropped window's Qt
    # objects apart off the GUI thread, which segfaults now and then. So nothing is collected on its own from before the
    # test: turning it off only at the teardown came too late for a collection a worker had already begun, and then
    # gc.collect() here returns at once and does nothing (test_node_look, 2026-12-23 and 24).
    gc.disable()
    try:
        yield
        app = QApplication.instance()
        if app is None:
            return
        new = [w for w in app.topLevelWidgets() if id(w) not in before]
        for w in new:
            timer = getattr(w, "play_timer", None)
            if timer is not None:
                timer.stop()
            w.close()
        for _ in range(3 if new else 0):  # (one timer may start the next)
            # PySide never lets go of QTimer.singleShot(0, widget, slot) when the widget is deleted before it fires, and
            # through the slot the whole window stays, about 60 MB each: fire what a closed window left waiting first
            app.processEvents()
        for w in new:
            if isValid(w):  # (a popup may have deleted itself just now)
                w.deleteLater()
        if new:
            w = None
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
        del new
        gc.collect()
    finally:
        if was:
            gc.enable()
