# SPDX-License-Identifier: GPL-3.0-or-later
"""Grown bodies P3 in the real app (not collected by pytest; runs on CPU with lavapipe, or on a PC GPU through
slang-render.yml with cmd=tests/app/grown_tissue_shots.py, app=true; docs/plans/grown-tissue-p3.md, "Shots").

The real app window (Stage layout, 1920 x 1080, Character workspace) makes grown characters through the Create
area's own commands: the average woman and man, then physique extremes (a lean muscular man, a heavy woman, a slim
woman), and a body drag on the belly. Each step's window is grabbed. A second sheet draws the released skins
themselves (front and side, to scale, flat shaded, 10 cm grid) with each body's mass.

Prints ``P3_SHOTS {json}`` and the sheets as ``VK_SHOT`` lines. Taken once for the owner's look; nothing here is a
gate (the gates are CPU tests: packages/splatchar/tests/test_grown_tissue.py).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BODIES = (
    ("woman", {"sex": 0.0}, {}),
    ("man", {"sex": 1.0}, {}),
    ("muscular_man", {"sex": 1.0}, {"muscle": 2.0, "body_fat": -1.0}),
    ("heavy_woman", {"sex": 0.0}, {"body_fat": 2.0}),
    ("slim_woman", {"sex": 0.0}, {"body_fat": -1.5, "muscle": -0.5}),
)


def step(what: str) -> None:
    print(f"P3_STEP {time.strftime('%H:%M:%S')} {what}", flush=True)


def _rgb(img) -> np.ndarray:
    from PySide6.QtGui import QImage

    img = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h = img.width(), img.height()
    rows = np.frombuffer(img.constBits(), np.uint8, count=img.bytesPerLine() * h).reshape(h, img.bytesPerLine())
    return rows[:, : w * 3].reshape(h, w, 3).copy()


def _save(path: Path, img: np.ndarray) -> None:
    from PySide6.QtGui import QImage

    img = np.ascontiguousarray(img)
    QImage(img.data, img.shape[1], img.shape[0], 3 * img.shape[1], QImage.Format.Format_RGB888).copy().save(
        str(path), "JPEG", 88)


def _log_shot(name: str, path: Path) -> None:
    import base64

    print(f"VK_SHOT {name} " + base64.b64encode(path.read_bytes()).decode(), flush=True)


def _fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    img = np.ascontiguousarray(img)
    q = QImage(img.data, img.shape[1], img.shape[0], 3 * img.shape[1], QImage.Format.Format_RGB888).copy()
    return _rgb(q.scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation))


def skins_sheet(people: list[tuple[str, object]], path: Path) -> None:
    """Front (x, z) and side (y, z) of each released skin, to scale, flat shaded (painter's order), 10 cm grid."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPolygonF

    px = 300.0
    col_w, h = int(0.75 * px), int(2.15 * px)
    W = col_w * 2 * len(people) + 40
    img = QImage(W, h + 60, QImage.Format.Format_RGB888)
    img.fill(QColor(246, 244, 240))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setFont(QFont("Sans", 11))
    for z in np.arange(0.0, 2.11, 0.1):
        y = h + 20 - z * px
        p.setPen(QPen(QColor(222, 218, 210), 1))
        p.drawLine(0, int(y), W, int(y))
        if abs(z % 0.5) < 1e-6:
            p.setPen(QColor(150, 145, 135))
            p.drawText(2, int(y) - 2, f"{z:.1f} m")
    light = np.array([0.35, -0.8, 0.5])
    light /= np.linalg.norm(light)
    for i, (label, gb) in enumerate(people):
        pts = np.asarray(gb.character.body.points, np.float64)
        pts = pts - [pts[:, 0].mean(), pts[:, 1].mean(), 0.0]
        tris = gb.skin.skin.faces
        for view in range(2):
            x0 = 40 + (2 * i + view) * col_w + col_w / 2
            # view direction: front looks along +y (camera at -y), side along -x (camera at +x)
            u = pts[:, 0] if view == 0 else -pts[:, 1]
            depth = pts[:, 1] if view == 0 else -pts[:, 0]
            a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
            n = np.cross(b - a, c - a)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            to_cam = np.array([0.0, -1.0, 0.0]) if view == 0 else np.array([1.0, 0.0, 0.0])
            lit = light if view == 0 else np.array([0.8, 0.35, 0.5]) / np.linalg.norm([0.8, 0.35, 0.5])
            face = n @ to_cam > 0
            shade = np.clip(0.25 + 0.75 * (n @ lit), 0.2, 1.0)
            order = np.argsort(-depth[tris].mean(1))
            p.setPen(Qt_NoPen())
            for t in order:
                if not face[t]:
                    continue
                g = int(70 + 160 * shade[t])
                p.setBrush(QBrush(QColor(g, int(g * 0.93), int(g * 0.86))))
                p.drawPolygon(QPolygonF([QPointF(x0 + u[k] * px, h + 20 - pts[k, 2] * px) for k in tris[t]]))
            if view == 0:
                p.setPen(QColor(30, 30, 30))
                p.drawText(int(x0 - col_w / 2) + 4, h + 48,
                           f"{label}  {100 * (pts[:, 2].max() - pts[:, 2].min()):.0f} cm  {gb.mass['mass_kg']:.0f} kg")
    p.end()
    img.save(str(path), "JPEG", 90)


def Qt_NoPen():  # noqa: N802
    from PySide6.QtCore import Qt

    return Qt.NoPen


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ORRUNFX_CHARACTER_DIR", tempfile.mkdtemp(prefix="p3-characters-"))
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.main_window import MainWindow

    def pump(sec: float) -> None:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.002)

    def idle(timeout: float = 300.0) -> None:
        t0 = time.perf_counter()
        while (win.busy or win.pending) and time.perf_counter() - t0 < timeout:
            pump(0.1)
        pump(1.0)

    rep: dict = {"bodies": {}}
    win = MainWindow(layout="stage")
    win.resize(1920, 1080)
    win.show()
    pump(2.0)
    win.set_workspace("Character")
    pump(1.0)
    grabs = []
    e = win.engine
    for i, (name, opts, sliders) in enumerate(BODIES):
        step(f"new {name}")
        t0 = time.perf_counter()
        win.new_character(name, tier="hero", output="mesh", position=[0.7 * i, 0.0, 0.0], **opts)
        idle()
        if sliders:
            win.edit_sliders(name, sliders, final=True)
            idle()
        rep["bodies"][name] = {"seconds": round(time.perf_counter() - t0, 1),
                               "height_cm": e.character_sliders(name)["height_cm"]}
        win._on_character_picked(name)
        if name in ("woman", "man"):
            win.create_panel.show_page("Physique")
        win.frame_all()
        pump(2.0)
        grabs.append((name, _rgb(win.grab().toImage())))
    step("belly drag")
    from splatchar.grown.tissue import grow_skin

    name = win.create_name
    g = e._genome(name)
    r = grow_skin(g.sex, g.stature, g.traits, iterations=1, measured=False)
    k = int(np.argmax(r.regions["waistdepth"]))
    pos = np.asarray(e._creator_obj(name).position, np.float64)
    pt = (r.skin.points[k] + pos).tolist()
    for a in (0.5, 1.0, 1.5):
        win.drag_body(pt, a, False)
        pump(0.3)
    win.drag_body(pt, 1.5, True)
    idle()
    win.create_panel.show_page("Physique")
    pump(1.0)
    grabs.append((f"{name} after a belly drag", _rgb(win.grab().toImage())))
    rep["after_drag"] = {x["id"]: x["value"] for x in e.character_sliders(name)["sliders"] if abs(x["value"]) > 0.05}
    rep["status_after_drag"] = win.status_left.text()
    rows = []
    for i in range(0, len(grabs), 2):
        pair = [_fit(g, 960, 540) for _n, g in grabs[i:i + 2]]
        if len(pair) == 1:
            pair.append(np.full_like(pair[0], 240))
        rows.append(np.concatenate(pair, 1))
    _save(out / "p3_app.jpg", np.concatenate(rows, 0))
    rep["app_sheet"] = [n for n, _g in grabs]

    step("skin sheet")
    from splatchar.grown.creator import Genome, solve

    people = []
    for name, opts, sliders in BODIES:
        g = Genome(opts["sex"])
        if sliders:
            g = solve(g, sliders)["genome"]
        people.append((name.replace("_", " "), g.body(name)))
    skins_sheet(people, out / "p3_skins.jpg")
    rep["mass_kg"] = {n: round(gb.mass["mass_kg"], 1) for n, gb in people}
    print("P3_SHOTS " + json.dumps(rep), flush=True)
    for n in ("p3_app", "p3_skins"):
        _log_shot(n, out / f"{n}.jpg")
    win.close()
    return 0


if __name__ == "__main__":
    code = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("p3-out"))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
