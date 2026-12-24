# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made models as a person sees them: finals and the real app window (slang-render workflow:
cmd=tests/app/library_props_shots.py, app=true). Not a pytest file: ``python tests/app/library_props_shots.py <out> [name ...]``.

- ``yard``, ``animals``, ``monsters``: finals of models that library_place put on rolling ground.
- ``app_yard``: the window with that yard and the Library open on its models.
- ``library``: the Library's own picture of every ready-made model.
Prints the pictures as VK_SHOT lines. PROPS_QUICK=1: tiny pictures for a smoke run."""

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

QUICK = bool(os.environ.get("PROPS_QUICK"))
W, H, SPP = (240, 136, 4) if QUICK else tuple(int(x) for x in os.environ.get("PROPS_SIZE", "1600,900,192").split(","))
DETAIL = os.environ.get("PROPS_DETAIL", "1k" if QUICK else "2k")

# item, x, y (metres), turned (degrees), height above the ground or the table it stands on, then other settings
YARD = (
    ("wooden_picnic_table", 0.0, 0.0, 90, 0.0, {}),
    ("Lantern_01", 0.15, 0.05, 20, 0.74, {}), ("jug_01", -0.45, 0.12, 40, 0.74, {}), ("wooden_bowl_01", 0.62, 0.05, 0, 0.74, {}),
    ("croissant", -0.1, -0.2, 30, 0.74, {}), ("brass_goblet_01", 0.35, -0.2, 0, 0.74, {}), ("food_apple_01", 0.62, 0.05, 0, 0.77, {}),
    ("wine_barrel_01", -2.6, 1.9, 0, 0.0, {}), ("wooden_barrels_01_barrel01", -3.45, 2.1, 50, 0.0, {}), ("wooden_crate_02", -2.7, 0.75, 15, 0.0, {}),
    ("wooden_bucket_01", -1.9, 1.3, 0, 0.0, {}), ("spinning_wheel_01", 2.3, 1.5, 200, 0.0, {}), ("painted_wooden_chair_01", 3.1, 1.2, 130, 0.0, {}),
    ("arabian_horse", -0.4, 3.9, 80, 0.0, {"motion": "idle"}), ("golden_retriever", 2.0, -0.9, 60, 0.0, {"motion": "sit"}),
    ("maine_coon_cat", -1.9, -0.6, 300, 0.0, {"motion": "walk", "offset": 0.3}),
)
ANIMALS = (
    ("red_deer_stag", -2.6, 2.6, 60, 0.0, {"motion": "walk"}), ("grizzly_bear", 1.9, 3.4, 300, 0.0, {"motion": "walk", "offset": 0.4}),
    ("arctic_wolf", -0.6, 0.6, 40, 0.0, {"motion": "walk", "offset": 0.2}), ("wild_boar", 2.3, 0.7, 290, 0.0, {"motion": "run"}),
    ("dromedary_camel", 5.2, 5.6, 290, 0.0, {"motion": "walk"}), ("alpaca", -5.0, 4.8, 40, 0.0, {}),
    ("crested_porcupine", 0.9, -0.7, 330, 0.0, {}), ("river_otter", -1.9, -0.6, 60, 0.0, {}),
)
MONSTERS = (
    ("stone_golem", 0.2, 3.2, 0, 0.0, {"motion": "walk"}), ("troll", -2.6, 2.2, 15, 0.0, {}), ("werewolf", 2.6, 1.9, 345, 0.0, {"motion": "run"}),
    ("dragonkin", -1.0, 0.7, 10, 0.0, {}), ("mummy", 1.1, 0.5, 350, 0.0, {"motion": "walk", "offset": 0.4}),
    ("modular_fort_01_wall_thin_gate_01", 0.0, 8.5, 90, 0.0, {}),
)


def height(field, x: float, y: float) -> float:
    """The ground's height at x, y."""
    z = np.linspace(-12.0, 12.0, 4801)
    d = field.distance(np.column_stack([np.full_like(z, x), np.full_like(z, y), z]))
    return float(z[np.nonzero(np.asarray(d) < 0)[0][-1]])


def lay(e, things) -> float:
    """Place ``things`` with library_place and set them up; returns the ground's height in the middle."""
    land = e.field("painted_ground")
    for item, x, y, turn, up, more in things:
        on = (0.0, 0.0) if up else (x, y)  # (what lies on the table stands level with it)
        r = e.library_place(f"prop:{item}", position=[x, y, height(land, *on) + up - (0.0 if up else 0.015)], resolution=DETAIL)
        for k, v in {"rotation": [0.0, 0.0, float(turn)], **more}.items():
            e.set_node_param(r["nodes"][0], k, v)
    return height(land, 0.0, 0.0)


def view(e, floor: float, eye, target, fov: float, light: str) -> None:
    e.set_render_settings(camera={"eye": [eye[0], eye[1], floor + eye[2]], "target": [target[0], target[1], floor + target[2]], "fov": fov})
    e.apply_light_preset(light)


SCENES = {"yard": (YARD, (1.6, -5.2, 1.9), (-0.1, 1.0, 0.75), 46.0, "partly_cloudy"),
          "animals": (ANIMALS, (0.0, -7.5, 1.9), (0.0, 2.4, 0.9), 50.0, "partly_cloudy"),
          "monsters": (MONSTERS, (0.0, -7.0, 1.7), (0.0, 2.0, 1.5), 48.0, "partly_cloudy")}


def final(name: str, out: Path) -> None:
    from PySide6.QtGui import QImage

    from orrunfx.core.commands import Engine

    things, *cam = SCENES[name]
    e = Engine()
    LP.earth(e, 0.5, 0.35)
    view(e, lay(e, things), *cam)
    e.set_render_settings(denoise=True)
    r = e.render_final(output=str(out / f"{name}.png"), width=W, height=H, spp=SPP)
    print(name, r.get("seconds"), "s", r.get("notes"), flush=True)
    _log_shot(name, QImage(str(r["image"])))


def window(name: str, out: Path) -> None:
    """The app itself: the yard in Rendered, with the Library open on its models."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.main_window import MainWindow

    def pump(sec: float) -> None:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.001)

    def quiet(w) -> None:
        end = time.perf_counter() + 900.0
        pump(0.5)
        while (w.busy or w.pending or w.geo_jobs._busy) and time.perf_counter() < end:
            pump(0.2)
        pump(0.5)

    w = MainWindow(layout="stage")
    w.resize(1920, 1080)
    w.show()
    pump(2.0)
    try:
        LP.earth(w.engine, 0.5, 0.35)
        floor = lay(w.engine, YARD)
        w.engine.apply_light_preset("partly_cloudy")
        w._refresh_scene()
        quiet(w)
        c = w.viewport.camera
        c.target, c.distance, c.pitch = np.array([0.0, 1.0, floor + 0.7]), 8.0, 0.25
        w.set_shading("rendered")
        w.open_library("model")
        quiet(w)
        vp = w.viewport
        end = time.perf_counter() + 600.0
        while hasattr(vp, "gpu_ms") and getattr(vp._rendered, "sv", None) is None and time.perf_counter() < end:
            vp.request_frame()  # (its programs are made the first time)
            pump(0.2)
        pump(2.0)
        while getattr(vp._rendered, "preparing", False) and time.perf_counter() < end:  # (a scene that changed since)
            vp.request_frame()
            pump(0.2)
        for _ in range(8 if QUICK else 240):
            vp.request_frame() if hasattr(vp, "request_frame") else None
            app.processEvents()
        pump(3.0)  # (the drawer's pictures)
        for tag, img in (("view", vp.render_to_image(chrome=True) if hasattr(vp, "gpu_ms") else None), ("drawer", w.library_dock.grab().toImage()),
                         ("window", w.grab().toImage())):
            if img is not None:
                img.save(str(out / f"{name}_{tag}.png"))
                _log_shot(f"{name}_{tag}", img)
    finally:
        w.close()
        pump(0.5)


def library(_name: str, _out: Path) -> None:
    """The Library's own pictures, made again (the workflow gives a script no arguments)."""
    if LP.main(["prop:"]):
        raise RuntimeError("some Library pictures failed")


def main(argv: list[str]) -> int:
    out, want = Path(argv[0] if argv else "library_props_shots"), argv[1:]
    out.mkdir(parents=True, exist_ok=True)
    LP.skies()
    bad = 0
    for name in want or [*SCENES, "app_yard", "library"]:
        t = time.perf_counter()
        try:
            {"app_yard": window, "library": library}.get(name, final)(name, out)
        except Exception:  # noqa: BLE001  (the other pictures still come)
            traceback.print_exc()
            bad += 1
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
