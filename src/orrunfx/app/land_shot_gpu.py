# SPDX-License-Identifier: GPL-3.0-or-later
"""The Terrain page at work in the real app on a hardware GPU, with a simulated mouse and no window on the screen (slang-render.yml:
target=obelisk or moonhome, app=true, cmd=src/orrunfx/app/land_shot_gpu.py). Docs: docs/plans/terrain-gaea.md, acceptance.

Every part starts from what a person clicks: a landform's picture, a tool, points on the land. ``LAND_TIMES`` lines say how
long each took to show, first as a quick look and then sharp, and
``LAND_WHERE`` lines what the app was busy with until the first look. Pictures go to the log like ground_shot_gpu.py's (GROUND_SHOT lines);
``ORRUNFX_SHOT_PARTS`` picks parts, ``ORRUNFX_SHOT_DIR`` also writes files."""

from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from orrunfx.app.ground_shot_gpu import FAILURES, _emit, aim, close, main, rendered, settled
from orrunfx.app.mpm_shot_gpu import _wait

LIGHT = "clear_noon"
LAKE = "42.9420, -122.1090"  # Crater Lake, Oregon
TIMES: dict = {}


@contextmanager
def _where(name: str, every: float = 0.02):
    """Log what each thread was busy with until the first look came (LAND_WHERE lines: seconds, thread, the innermost of our functions)."""
    seen, done, me = Counter(), threading.Event(), threading.main_thread().ident

    def watch():
        while not done.wait(every):
            for i, f in list(sys._current_frames().items()):
                ours = [x for x in traceback.extract_stack(f) if "orrun" in x.filename and x.name != "watch"][-4:]
                if ours:
                    seen["window" if i == me else "beside", " > ".join(f"{Path(x.filename).stem}.{x.name}" for x in ours)] += 1
            seen["", "looks taken"] += 1

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        yield
    finally:
        done.set()
        th.join()
        for (who, what), n in seen.most_common(14):
            print(f"LAND_WHERE {name}: {n} {who} {what}", flush=True)


class Hand:
    """A person at the Terrain page."""

    def __init__(self):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        from orrunfx.app.main_window import MainWindow

        self.app = QApplication.instance() or QApplication([])
        QSettings().remove("stage/bench/Terrain")
        self.w = w = MainWindow(layout="stage")
        w.resize(1920, 1080)
        w.show()
        w.worker.failed.connect(FAILURES.append)
        _wait(self.app, 3.0)
        w._stage_verb("Terrain")
        w.set_shading("solid")
        self.rest()
        self.page = w.terrain_panel

    def rest(self) -> None:
        settled(self.app, self.w)
        _wait(self.app, 600.0, lambda: not self.w.terrain_watch.busy())

    def timed(self, name: str, do) -> None:
        """Do it, and time until the picture changes and until it is sharp."""
        v = self.w.viewport
        was, t = v.overlay_field, time.time()
        with _where(name):
            do()
            _wait(self.app, 300.0, lambda: v.overlay_field is not was)
            first = time.time() - t
        self.rest()
        TIMES[name] = {"first_s": round(first, 2), "sharp_s": round(time.time() - t - 1.0, 1)}
        print("LAND_TIMES " + json.dumps({name: TIMES[name]}), flush=True)

    def pick(self, landform: str) -> None:
        from PySide6.QtCore import Qt

        g, it = next((g, g.item(i)) for g in self.page.galleries.values() for i in range(g.count()) if g.item(i).data(Qt.ItemDataRole.UserRole) == landform)
        self.timed(f"start {landform}", lambda: g.itemClicked.emit(it))

    def light(self, name: str = LIGHT) -> None:
        import numpy as np

        c = self.w.viewport.camera
        toward = np.asarray(c.target, float) + 100.0 * (np.asarray(c.eye(), float) - np.asarray(c.target, float))
        self.w.send("apply_light_preset", name=name, set_view=False, eye=toward.tolist())
        self.rest()

    def look(self, eye, target, fov: float = 45.0) -> None:
        aim(self.w.viewport.camera, eye, target, fov)
        self.w.viewport.show_grid = False

    def shot(self, name: str, real: bool = True) -> None:
        if real:
            rendered(self.app, self.w, 3.0)
            self.sky()
        else:
            self.w.set_shading("solid")
            self.w.viewport.render_to_image()
            _wait(self.app, 1.5)
        _emit(self.w.grab().toImage(), name)

    def sky(self, most: float = 120.0) -> None:
        """Wait for the still view's full picture: until then the sky is one colour."""
        v, t = self.w.viewport, time.time()
        r = v._rendered
        while time.time() - t < most and not (r.info is not None and r.info.film_spp and not r.converging()):
            self.app.processEvents()
            v.render_to_image()
            time.sleep(0.02)
        print(f"full picture after {time.time() - t:.0f} s, {getattr(r.info, 'film_spp', 0)} samples", flush=True)

    # -- the mouse ---------------------------------------------------------------------------------------------
    def land(self):
        """The land that is shown."""
        t = self.w.terrain_watch.terrain
        assert t is not None
        return t

    def at(self, x: float, y: float):
        """Where a place on the land is in the picture."""
        import numpy as np
        from PySide6.QtCore import QPoint

        z = float(self.land().quick().height(np.array([x]), np.array([y]))[0])
        xy, _z = self.w.land_mode.project([np.array([x, y, z])])
        return QPoint(int(xy[0][0]), int(xy[0][1]))

    def stroke(self, tool: str, places: list, size: float, strength: float | None = None, name: str = "", under_way: str = "") -> None:
        """Take a tool up on the page and draw with it. ``under_way``: a picture just before the last click."""
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtTest import QTest

        from orrunfx.app.land_draw import LINES

        v, page = self.w.viewport, self.page
        page.hand_btns[tool].click()
        page.brush["size"].setValue(size)
        if strength is not None:
            page.brush["strength"].setValue(strength)
        _wait(self.app, 0.5)
        way = [self.at(*p) for p in places]
        left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier

        def move(q, held) -> None:
            self.app.sendEvent(v, QMouseEvent(QEvent.Type.MouseMove, QPointF(q), QPointF(v.mapToGlobal(q)), Qt.MouseButton.NoButton, held, none))
            _wait(self.app, 0.02)

        if tool in LINES:
            for q in way:
                move(q, Qt.MouseButton.NoButton)
                QTest.mouseClick(v, left, none, q)
                _wait(self.app, 0.05)
        else:
            move(way[0], Qt.MouseButton.NoButton)
            QTest.mousePress(v, left, none, way[0])
            for q in way[1:]:
                move(q, left)
        if under_way:
            self.shot(under_way, real=False)
        self.timed(name or tool, (lambda: QTest.keyClick(v, Qt.Key.Key_Return)) if tool in LINES else (lambda: QTest.mouseRelease(v, left, none, way[-1])))
        if page.hand_btns[tool].isChecked():
            page.hand_btns[tool].click()


def _between(a, b, n: int) -> list:
    return [(a[0] + (b[0] - a[0]) * k / (n - 1), a[1] + (b[1] - a[1]) * k / (n - 1)) for k in range(n)]


def start(h: Hand) -> None:
    """The page before there is any land, and the first landform."""
    _wait(h.app, 2.0)
    h.shot("1_pick_a_landform", real=False)
    h.pick("alpine")
    h.light()
    h.shot("1_alpine")


def close_up(h: Hand) -> None:
    import numpy as np

    h.pick("alpine")
    h.light()
    ground = lambda x, y: float(h.land().height(np.array([x]), np.array([y]))[0])  # noqa: E731
    best = max(((x, y) for x in range(-2500, 2501, 500) for y in range(-2500, 2501, 500)), key=lambda q: ground(*q))  # a summit, from a hill in front of it
    away = (best[0] + 700.0, best[1] - 1900.0)
    h.look((*away, max(ground(*away), ground(*best) - 350.0) + 180.0), (*best, ground(*best) - 250.0), 40.0)
    h.shot("1_alpine_close")


def rivers(h: Hand) -> None:
    h.pick("hills")
    h.stroke("river", [(-3200, 1500), (-1500, 400), (300, 300), (1800, -900), (3200, -1400)], 45.0, under_way="3_river_drawing")
    h.light()
    h.look((-900.0, -2300.0, 1100.0), (300.0, 200.0, 100.0), 45.0)
    h.shot("3_river")


def coast(h: Hand) -> None:
    h.pick("sea_cliffs")
    h.light()
    h.shot("3_sea_cliffs")


def hands(h: Hand) -> None:
    h.pick("hills")
    h.stroke("range", [(-2600, 900), (-600, 1500), (1500, 1300)], 700.0, 900.0, under_way="6_range_drawing")
    h.stroke("raise", _between((900, -1500), (2000, -1200), 14), 450.0, 180.0, under_way="6_raise_drawing")
    h.stroke("valley", [(200, 1300), (0, -200), (-700, -2200)], 260.0, 120.0)
    h.stroke("smooth", _between((-2400, -1500), (-1400, -1300), 10), 350.0)
    h.stroke("snow", _between((-1200, 1400), (800, 1500), 14), 500.0)
    h.timed("undo", h.w.act_undo.trigger)
    h.timed("redo", h.w.act_redo.trigger)
    h.light()
    h.shot("6_shaped_by_hand")


def lake(h: Hand) -> None:
    """A lake and the mountain round it, by its place alone."""
    p = h.page
    p.place_box.setEditText(LAKE)
    p.wide_box.setValue(12.0)
    h.timed("a real place", p.place_btn.click)
    h.light()
    h.shot("7_real_place")


def forms(name: str):
    def run(h: Hand) -> None:
        h.pick(name)
        h.light()
        h.shot(f"5_{name}")

    return run


PARTS = {"start": start, "close_up": close_up, "rivers": rivers, "coast": coast, "hands": hands, "lake": lake,
         **{n: forms(n) for n in ("mesas", "red_canyon", "volcanic_island", "badlands", "river_plain", "dune_sea")}}  # fmt: skip


def one(part: str) -> int:
    h = Hand()
    PARTS[part](h)
    return close(h.w)


if __name__ == "__main__":
    if "--part" in sys.argv:
        sys.exit(one(sys.argv[sys.argv.index("--part") + 1]))
    sys.exit(main(tuple(PARTS), __file__))
