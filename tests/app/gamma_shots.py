# SPDX-License-Identifier: GPL-3.0-or-later
"""Real-app review shots of the Gamma look (the owner reviews these before a UI PR merges; nobody runs them by hand).

    xvfb-run -s "-screen 0 3840x2160x24" python tests/app/gamma_shots.py OUT_DIR [--scale 2]

Opens the real MainWindow in the Stage layout at 1920 x 1080 logical px (2x device pixels by default, fonts from
the font components when installed), loads a test scene and grabs the whole screen, so pop-up menus and tooltips
are in the picture. Each shot is a PNG named after the state it shows. CI runs it (ui-shots.yml) and uploads the
pictures; locally it needs Xvfb (QT_QPA_PLATFORM=xcb: the viewport draws with software GL).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "tests" / "data" / "scenes"


def _prefs(home: Path, appearance: str) -> None:
    """A fresh prefs file: Stage preset, the chosen appearance (the shots never read the user's own prefs)."""
    from orrunfx.folders import app_dir

    d = app_dir(home)
    d.mkdir(parents=True, exist_ok=True)
    (d / "prefs.json").write_text(json.dumps({"orrunfx_prefs": 1, "version": 1, "values": {
        "theme.preset": "stage", "theme.appearance": appearance}}))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--only", default="", help="comma-separated shot names")
    ap.add_argument("--scene", default="grid-and-spheres.orrun")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="orrunfx-shots-"))
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    os.environ["QT_SCALE_FACTOR"] = str(a.scale)
    os.environ["XDG_CONFIG_HOME"] = str(tmp / "config")
    os.environ.setdefault("XDG_STATE_HOME", str(tmp / "state"))
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("ORRUNFX_MSAA", "0")
    _prefs(tmp / "config", "dark")

    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtWidgets import QApplication, QMenu

    app = QApplication.instance() or QApplication(sys.argv[:1])
    from orrunfx.app.main_window import MainWindow

    only = {s for s in a.only.split(",") if s}
    shots: list[str] = []

    def settle(sec: float = 0.6) -> None:
        end = time.monotonic() + sec
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)

    def shot(name: str) -> None:
        if only and name not in only:
            return
        settle()
        pm = app.primaryScreen().grabWindow(0)
        path = out / f"{name}.png"
        pm.save(str(path))
        shots.append(str(path))
        print(path, flush=True)

    win = MainWindow(layout="stage")
    win.show()
    settle(0.3)
    win.move(0, 0)
    win.resize(1920, 1080)
    scene = SCENES / a.scene
    if scene.exists():
        win.open_path(str(scene))
    settle(2.0)
    shot("01-main")

    names = list(win.engine.scene.object_names())
    if names:
        win.select(names[0])
        settle(1.0)
        shot("02-selected-editbox")
        win.toggle_drawer("Lens", True)
        shot("03-lens")
        win.toggle_drawer("Lens", False)

    win.toggle_drawer("Graph", True)
    settle(1.0)
    win.node_view.frame_all()
    settle(0.5)
    shot("04-graph")
    win.toggle_drawer("Graph", False)

    # a menu from the menu button: the popup is a separate window, so grab the whole screen
    menu = next((m for m in win.findChildren(QMenu) if m.actions() and m.title()), None)
    if menu is not None:
        menu.popup(win.mapToGlobal(QPoint(60, 60)))
        shot("05-menu")
        menu.hide()

    # the node editor in full view on a real network (title-only cards, neutral wires, flags only when on)
    net = SCENES / "node-network.orrun"
    if net.exists() and (not only or "07-graph-full" in only):
        win.open_path(str(net))
        settle(2.0)
        win.toggle_drawer("Graph", True)
        win.toggle_graph_full(True)
        settle(1.0)
        win.node_view.frame_all()
        shot("07-graph-full")
        win.toggle_graph_full(False)
        win.toggle_drawer("Graph", False)

    win.close()
    settle(0.3)
    if not only or "06-light" in only:
        from orrunfx.app import prefs as P

        win = MainWindow(layout="stage", prefs=P.Preferences())
        win.prefs.set("theme.appearance", "light")  # the real setting, applied live (Preferences > Themes)
        win.show()
        settle(0.3)
        win.move(0, 0)
        win.resize(1920, 1080)
        if scene.exists():
            win.open_path(str(scene))
        settle(2.0)
        shot("06-light")
        win.close()
    (out / "shots.json").write_text(json.dumps(shots, indent=1))
    _ = Qt
    return 0


if __name__ == "__main__":
    sys.exit(main())
