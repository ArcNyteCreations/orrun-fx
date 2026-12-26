# SPDX-License-Identifier: GPL-3.0-or-later
"""Grown bodies P2 in the real app on a PC GPU (not collected by pytest): slang-render.yml with
cmd=tests/app/grown_skeleton_shots.py, app=true, target obelisk (docs/plans/grown-skeleton-p2.md, "Shots").

The real app window (Stage layout, 1920 x 1080, Character workspace) makes grown characters through the Create
area's own commands (the same calls the panel and an agent send): the average woman and man, a short woman and a
tall broad man at the slider extremes, and a live drag of the leg slider. Each step's window is grabbed (Create
area, viewport, outliner). A second sheet draws the grown bones themselves (front and side, to scale, with a 10 cm
grid): the four bodies, and two parents with two children grown through the family inheritance rule.

Prints ``P2_SHOTS {json}`` (heights, times) and the two sheets as ``VK_SHOT`` lines. Taken once for the owner's
look; nothing here is a gate (the gates are CPU tests: tests/anatomy/test_grown_skeleton.py).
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
    ("short_woman", {"sex": 0.0}, {"height": -2.0, "shoulder_width": -1.5, "head_width": 1.0}),
    ("tall_man", {"sex": 1.0}, {"height": 2.0, "shoulder_width": 2.0, "leg_length": 1.0}),
)


def step(what: str) -> None:
    print(f"P2_STEP {time.strftime('%H:%M:%S')} {what}", flush=True)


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


def bone_points(gs) -> list[np.ndarray]:
    """Every grown bone chain as world points (rest pose), for drawing."""
    from orrunfx.character.core.grown.skeleton import _chain_points_world, _reference

    ref_sk, _b, _h, chains = _reference()
    return [gs.world(j, p) for j, p in _chain_points_world(ref_sk, chains, tuple(chains))]


def bones_sheet(people: list[tuple[str, object]], path: Path) -> None:
    """Front (x, z) and side (y, z) views of each grown skeleton, to scale, side by side, with a 10 cm grid."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

    px = 300.0  # pixels per metre
    col_w, h = int(0.75 * px), int(2.15 * px)
    W = col_w * 2 * len(people) + 40
    img = QImage(W, h + 60, QImage.Format.Format_RGB888)
    img.fill(QColor(246, 244, 240))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setFont(QFont("Sans", 11))
    grid = QPen(QColor(222, 218, 210), 1)
    for z in np.arange(0.0, 2.11, 0.1):
        y = h + 20 - z * px
        p.setPen(grid)
        p.drawLine(0, int(y), W, int(y))
        if abs(z % 0.5) < 1e-6:
            p.setPen(QColor(150, 145, 135))
            p.drawText(2, int(y) - 2, f"{z:.1f} m")
    bone = QPen(QColor(70, 64, 58), 1.6)
    for i, (label, gs) in enumerate(people):
        pts = bone_points(gs)
        for view in range(2):
            x0 = 40 + (2 * i + view) * col_w + col_w / 2
            p.setPen(bone)
            for c in pts:
                u = c[:, 0] if view == 0 else -c[:, 1]
                for a, b in zip(range(len(c) - 1), range(1, len(c)), strict=True):
                    p.drawLine(QPointF(x0 + u[a] * px, h + 20 - c[a, 2] * px),
                               QPointF(x0 + u[b] * px, h + 20 - c[b, 2] * px))
            if view == 0:
                p.setPen(QColor(30, 30, 30))
                p.drawText(int(x0 - col_w / 2) + 4, h + 48,
                           f"{label}  {100 * gs.stature:.1f} cm")
    p.end()
    img.save(str(path), "JPEG", 90)


def family(seed: int = 5):
    """Two parents drawn from the population and two children through the family inheritance rule (resemblance
    0.5, the app's default), every skeleton trait inherited with its own heritability."""
    from orrunfx.character.core.family.inherit import inherit_value, trait_rng
    from orrunfx.character.core.grown import skeleton as G
    from orrunfx.character.core.grown.creator import random_genome

    mum, dad = random_genome(seed, 0.0), random_genome(seed + 1, 1.0)
    own = dict(zip(G.measure_names(), G.stats()["own_heritability"], strict=True))
    kids = []
    for k, sex in ((0, 0.0), (1, 1.0)):
        t = {}
        for name in mum.traits:
            h = own.get(name[len(G.TRAIT_PREFIX):], 0.75)
            v, _ = inherit_value([mum.traits[name], dad.traits[name]], [1, 1], 0.0, h, 0.5, 1.0, 0.0,
                                 trait_rng(100 + k, name), lambda g: g.standard_normal())
            t[name] = float(v)
        # stature: each parent's z for its own sex, inherited with h 0.81, back to metres for the child's sex
        zs = [(g.stature - G.mean_sd(g.sex)[0][0]) / G.mean_sd(g.sex)[1][0] for g in (mum, dad)]
        z, _ = inherit_value(zs, [1, 1], 0.0, 0.81, 0.5, 1.0, 0.0, trait_rng(100 + k, "height"),
                             lambda g: g.standard_normal())
        m, s = G.mean_sd(sex)
        kids.append(G.grow_skeleton(sex, float(m[0] + s[0] * float(z)), t))
    return [("mother", mum.skeleton()), ("father", dad.skeleton()), ("daughter", kids[0]), ("son", kids[1])]


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ORRUNFX_CHARACTER_DIR", tempfile.mkdtemp(prefix="p2-characters-"))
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
        win.frame_all()
        pump(2.0)
        grabs.append((name, _rgb(win.grab().toImage())))
    step("live drag")
    row = win.create_panel.rows["leg_length"]
    row.slider.setSliderDown(True)
    for v in range(0, 200, 10):
        row.slider.setValue(v)
        pump(0.05)
    t0 = time.perf_counter()
    while win.create_name not in e.character_preview and time.perf_counter() - t0 < 30:
        pump(0.05)
    grabs.append(("leg slider while dragging", _rgb(win.grab().toImage())))
    row.slider.setSliderDown(False)
    idle()
    rep["status_after_drag"] = win.status_left.text()
    rep["after_drag_height_cm"] = e.character_sliders(win.create_name)["height_cm"]
    rows = []
    for i in range(0, len(grabs), 2):
        pair = [_fit(g, 960, 540) for _n, g in grabs[i:i + 2]]
        if len(pair) == 1:
            pair.append(np.full_like(pair[0], 240))
        rows.append(np.concatenate(pair, 1))
    _save(out / "p2_app.jpg", np.concatenate(rows, 0))
    rep["app_sheet"] = [n for n, _g in grabs]

    step("bone sheets")
    from orrunfx.character.core.grown.creator import Genome, solve

    people = []
    for name, opts, sliders in BODIES:
        g = Genome(opts["sex"])
        if sliders:
            g = solve(g, sliders)["genome"]
        people.append((name.replace("_", " "), g.skeleton()))
    bones_sheet(people, out / "p2_bones.jpg")
    fam = family()
    bones_sheet(fam, out / "p2_family.jpg")
    rep["family_cm"] = {n: round(100 * gs.stature, 1) for n, gs in fam}
    print("P2_SHOTS " + json.dumps(rep), flush=True)
    for n in ("p2_app", "p2_bones", "p2_family"):
        _log_shot(n, out / f"{n}.jpg")
    win.close()
    return 0


if __name__ == "__main__":
    code = main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("p2-out"))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
