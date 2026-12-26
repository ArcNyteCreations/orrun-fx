# SPDX-License-Identifier: GPL-3.0-or-later
"""Placing things in the real app window (docs/PLACING.md). Not a pytest file: ``python tests/app/placing_shots.py <out> [name ...]``
(slang-render workflow: cmd=tests/app/placing_shots.py, app=true).

- ``basket``: apples, lemons and onions dropped into a basket.   - ``bench``: tools settled on a table, small things dropped between them.
- ``street``: lanterns, flags and washing between houses.   - ``refs``: front and side pictures round a figure being modelled.
Prints the pictures as VK_SHOT lines. PLACING_LOOK=lit: the quick view in place of Rendered, for a processor."""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # (nothing appears on a PC that someone is using)
if sys.platform == "win32":  # (without it the offscreen window has no letters)
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts"))
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "scripts")]
import library_pictures as LP  # noqa: E402  (also keeps the person's own Library out of this)
from vk_gate import _log_shot  # noqa: E402

LOOK = os.environ.get("PLACING_LOOK", "rendered")
DETAIL = os.environ.get("PLACING_DETAIL", "1k")


def prop(e, item: str, at, turn: float = 0.0) -> str:
    r = e.library_place(f"prop:{item}", position=[float(x) for x in at], resolution=DETAIL)
    if turn:
        e.set_node_param(r["nodes"][0], "rotation", [0.0, 0.0, turn])
    return r["nodes"][0]


def away(e, *keys: str) -> None:
    """What was copied leaves the picture."""
    for k in keys:
        e.show_object(k, view=False, render=False)


def timed(what: str, do) -> None:
    t = time.perf_counter()
    got = do()
    print(f"{what}: {time.perf_counter() - t:.1f} s", got, flush=True)


def basket(e, _out):
    box = prop(e, "wicker_basket_01", (0, 0, 0), 12.0)
    fruit = [prop(e, k, (2.0 + 0.3 * i, 0, 0)) for i, k in enumerate(("food_apple_01", "lemon", "yellow_onion"))]
    timed("TIME basket", lambda: e.drop_copies(fruit, count=22, on=box, random_size=0.12, seed=2))
    lo, hi = e.object_box(box)
    away(e, *fruit)
    return (0.5 * (lo + hi)).tolist(), 2.0 * float(max(hi - lo)) + 0.3, 235.0, 38.0


def bench(e, _out):
    table = prop(e, "wooden_table_02", (0, 0, 0))
    lo, hi = e.object_box(table)
    c, top, (wide, deep) = 0.5 * (lo + hi), float(hi[2]), (hi - lo)[:2]
    tools = ("wooden_hammer_01", "cross_pein_hammer", "handsaw_wood", "hand_plane_no4", "hatchet", "trowel_01", "wooden_bowl_01", "metal_jug", "brass_goblet_01")
    keys = []
    for i, k in enumerate(tools):  # roughly over the table, some over others
        x, y = (i % 5 - 2) / 5.0 * wide * 0.85, (-0.18 if i < 5 else 0.2) * deep
        keys.append(prop(e, k, (c[0] + x, c[1] + y, top + 0.05 + 0.03 * (i % 3)), 37.0 * i))
    timed("TIME tools", lambda: e.settle_objects(keys))
    e.undo()
    timed("TIME tools again", lambda: e.settle_objects(keys))
    small = [prop(e, k, (3.0 + 0.3 * i, 0, 0)) for i, k in enumerate(("food_apple_01", "wooden_spoon", "lemon"))]
    timed("TIME clutter", lambda: e.drop_copies(small, count=9, at=[float(c[0]), float(c[1]), top + 0.2], spread=0.3 * float(min(wide, deep)), seed=5))
    away(e, *small)
    return [float(c[0]), float(c[1]), top], 1.25 * float(max(wide, deep)), 250.0, 30.0


def street(e, _out):
    for i, (x, turn) in enumerate(((-4.6, 90.0), (4.6, -90.0))):
        for j, y in enumerate((-4.0, 4.0)):
            e.building_add(["cottage", "house", "cottage", "house"][2 * i + j] if "house" in str(e.village_lists()["buildings"]) else "cottage", at=[x, y, 0.0], turn=turn, seed=3 + 2 * i + j)
    lamp = prop(e, "wooden_lantern_01", (0.0, -9.0, 0.0))
    for n, (y, kind, what) in enumerate(((-3.2, "rope", None), (0.0, "cable", "bulbs"), (3.0, "rope", "cloths"), (6.0, "rope", "flags"))):
        line = e.hang_cable([-2.6, y, 3.1], [2.6, y + 0.8, 3.3], kind=kind, sag=0.45, thickness=0.015)["id"]
        print("line", e.hang_on_cable(line, **({"objects": [lamp]} if what is None else {"hang": what}), count=(5, 11, 5, 12)[n], seed=n, uneven=0.3), flush=True)
    return [0.0, 0.5, 2.1], 9.5, 268.0, -2.0


def refs(e, out):
    from PySide6.QtGui import QColor, QImage, QPainter

    files = {}
    for side, half in (("front", 0.5), ("side", 0.3)):  # a plain figure, drawn here
        q = QImage(int(1000 * half), 1200, QImage.Format.Format_RGB32)
        q.fill(QColor(232, 228, 218))
        p = QPainter(q)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QColor(60, 60, 60))
        mid, w = q.width() // 2, int(210 * half)
        p.setBrush(QColor(205, 160, 130))
        p.drawEllipse(mid - 70, 10, 140, 180)
        p.setBrush(QColor(86, 104, 132))
        p.drawRoundedRect(mid - w, 200, 2 * w, 480, 40, 40)
        p.setBrush(QColor(64, 56, 50))
        p.drawRoundedRect(mid - int(0.8 * w), 660, int(1.6 * w), 530, 30, 30)
        p.end()
        files[side] = str(out / f"figure_{side}.png")
        q.save(files[side])
    e.add_reference_pictures(files, height=1.8)
    e.add_shape("field_capsule", "Body", {"center": [0.0, 0.0, 1.15], "radius": 0.15, "length": 0.45})
    e.add_shape("field_sphere", "Head", {"center": [0.0, 0.0, 1.65], "radius": 0.12})
    return [0.0, 0.0, 0.9], 4.6, 302.0, 12.0


SCENES = {"refs": refs, "basket": basket, "bench": bench, "street": street}


def shoot(name: str, out: Path) -> None:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.main_window import MainWindow

    start = time.perf_counter()

    def told(what: str) -> None:
        print(f"  {name} {time.perf_counter() - start:.0f} s: {what}", flush=True)

    def pump(sec: float) -> None:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.001)

    def quiet(w) -> None:
        end = time.perf_counter() + 180.0
        pump(0.5)
        while (w.busy or w.pending or w.geo_jobs._busy) and time.perf_counter() < end:
            pump(0.2)
        pump(0.5)
        told("quiet" if time.perf_counter() < end else f"still busy: {w.busy} {w.pending} {w.geo_jobs._busy}")

    w = MainWindow(layout="stage")
    w.resize(1600, 900)
    w.show()
    pump(1.0)
    try:
        w.engine.new_scene()
        if name != "refs":
            w.engine.set_render_settings(floor=True)
        look, far, yaw, pitch = SCENES[name](w.engine, out)
        told("made")
        if name != "refs":
            w.engine.apply_light_preset("golden_hour" if name == "street" else "partly_cloudy")
        w._refresh_scene()
        quiet(w)
        c = w.viewport.camera
        c.target, c.distance, c.yaw, c.pitch = np.array(look), far, np.radians(yaw - 180.0), np.radians(pitch)
        w.set_shading("solid" if name == "refs" else LOOK)
        quiet(w)
        vp = w.viewport
        if name != "refs" and LOOK == "rendered":
            end = time.perf_counter() + 300.0
            while (getattr(vp._rendered, "sv", None) is None or vp._rendered.preparing) and time.perf_counter() < end:
                vp.request_frame()  # (its programs are made the first time)
                pump(0.2)
            for _ in range(240):
                vp.request_frame()
                app.processEvents()
            told("rendered")
        pump(1.0)
        for tag, img in (("view", vp.render_to_image(chrome=False)), ("window", w.grab().toImage())):
            img.save(str(out / f"{name}_{tag}.png"))
            _log_shot(f"{name}_{tag}", img)
    finally:
        w.close()
        pump(0.5)


def main(argv: list[str]) -> int:
    out, want = Path(argv[0] if argv else "placing_shots"), argv[1:]
    out.mkdir(parents=True, exist_ok=True)
    LP.skies()
    bad = 0
    for name in want or SCENES:
        t = time.perf_counter()
        try:
            shoot(name, out)
        except Exception:  # noqa: BLE001  (the other pictures still come)
            traceback.print_exc()
            bad += 1
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    os._exit(main(sys.argv[1:]))
