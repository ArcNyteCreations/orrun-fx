# SPDX-License-Identifier: GPL-3.0-or-later
"""Destruction as a film shot has it, through the app's own engine and final render (docs/plans/destruction-film.md: S2, H1,
H2). Not a pytest file. slang-render workflow: cmd=tests/app/destruction_shots.py, app=true, target=moonhome; or
``python tests/app/destruction_shots.py <out> [part ...]`` with parts from PARTS.

- pieces: 20,000 pieces fall and break; seconds a frame and the card's memory
- wall, glass, plate: a reinforced concrete wall, a pane and a steel plate, each hit; stills and a clip
- fissure: a character stomps and a crack runs along a drawn curve to its mark; stills and a clip

Prints DESTRUCTION <json>, stills as VK_SHOT lines and clip frames as CLIP lines (base64 JPEG: the log can be read where
artifacts can't). SHOTS_QUICK=1: tiny pictures for a smoke run."""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vk_gate import _log_shot  # noqa: E402

QUICK = bool(os.environ.get("SHOTS_QUICK"))
SIZE = (256, 144, 4) if QUICK else (1280, 720, 64)


def _clip(e, out: Path, name: str, last: int, camera: dict, stills=()) -> dict:
    """Frames 1 to ``last`` through Render Animation's own path."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImage

    w, h, spp = SIZE
    if QUICK:
        last = min(last, 3)
    e.set_render_settings(width=w, height=h, spp=spp, denoise=True, motion_blur=True, shutter=0.5, camera=camera,
                          output=str(out / f"{name}_###.png"))  # fmt: skip
    t0, notes = time.perf_counter(), []
    for k in range(1, last + 1):
        r = e.render_final(frames=str(k))
        notes += [n for n in r["notes"] if n not in notes]
        img = QImage(r["image"])
        data = QByteArray()
        buf = QBuffer(data)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.scaledToWidth(min(960, img.width())).save(buf, "JPEG", 82)
        print(f"CLIP {name} {k} " + base64.b64encode(bytes(data.data())).decode(), flush=True)
        if k in stills:
            _log_shot(f"{name}-{k}", img)
    return {"frames": last, "seconds": round(time.perf_counter() - t0, 1), "notes": notes, "stats": e.get_scene_stats()}


def pieces(out: Path) -> dict:
    from orrunfx.core.commands import Engine

    rep = {}
    for n in (2000, 200) if QUICK else (20000,):
        e = Engine()
        e.create_object("breakable", "tower", position=[0, 0, 3.0], half_extents=[3.0, 0.6, 3.0], pieces=n, detail=0.0,
                        strength=0.05, shards=0, breaks=0, debris=0, dust=0)
        e.create_object("rigid_box", "ball", position=[0, -3.0, 2.5], half_extents=[0.6] * 3, density=7800, velocity=[0, 25, 0])
        t = time.perf_counter()
        e.build()
        row = {"build_s": round(time.perf_counter() - t, 1), "frame_s": []}
        for _ in range(3 if QUICK else 24):
            t = time.perf_counter()
            e.step(1)
            row["frame_s"].append(round(time.perf_counter() - t, 2))
        st = e.get_scene_stats()["rigid"]
        row |= {"pieces": st["breakables"]["tower"]["pieces"], "bonds_broken": st["breakables"]["tower"].get("broken")}
        core = e.sim.solvers["rigid"].core
        row["gpu_mb"] = round(sum(getattr(b, "size", 0) for b in core.b.values()) / 1e6)
        rep[str(n)] = row
        print("PIECES " + json.dumps(row), flush=True)
    return rep


def wall(out: Path) -> dict:
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("breakable", "wall", position=[0, 0, 1.25], half_extents=[1.6, 0.11, 1.25], material="concrete", pieces=140,
                    impact=[0.1, 0.11, 1.3], impact_focus=1.2, shards=1500, dust_cloud=1.0, breaks=2, max_pieces=900, bend=0.02,
                    rebar=0.28, rebar_size=0.014)  # fmt: skip
    e.create_object("rigid_box", "ram", position=[0.1, 0.6, 1.3], half_extents=[0.16] * 3, density=7800, velocity=[0, -14, 0])
    e.apply_light_preset("golden_hour", subject="wall")
    return _clip(e, out, "wall", 60, {"eye": [-3.4, -4.6, 1.5], "target": [0.1, -0.5, 1.05], "fov": 38}, (3, 8, 20, 60))


def glass(out: Path) -> dict:
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("breakable", "pane", position=[0, 0, 0.8], half_extents=[0.6, 0.005, 0.8], material="glass", pieces=160,
                    impact=[0.05, 0, 0.95], impact_focus=1.6, shards=6000, breaks=1, max_pieces=700, strength=0.1)
    e.create_object("rigid_box", "slug", position=[0.05, 0.5, 0.95], half_extents=[0.1] * 3, density=7800, velocity=[0, -16, 0])
    e.apply_light_preset("golden_hour", subject="pane")
    return _clip(e, out, "glass", 36, {"eye": [-1.9, -2.9, 1.1], "target": [0, -0.3, 0.75], "fov": 38}, (1, 4, 12, 36))


def plate(out: Path) -> dict:
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("metal_sheet", "plate", position=[0, 0, 1.0], size=[1.8, 1.8], rotation=[90, 0, 0], resolution=0.05,
                    thickness=0.003, tear=1.0, tear_size=0.01)
    e.create_object("breakable", "wedge", position=[0, 0.42, 1.0], half_extents=[0.18] * 3, rotation=[45, 0, 35.26],
                    material="sheet_steel", anchored="off", pieces=1, velocity=[0, -12, 0], shards=0, breaks=0)
    e.apply_light_preset("golden_hour", subject="plate")
    return _clip(e, out, "plate", 24, {"eye": [-1.7, -2.9, 1.7], "target": [0, -0.2, 1.0], "fov": 34}, (1, 2, 4, 24))


LAND = 14  # frame the foot comes down on


def _stomp(e, name: str) -> None:
    """The character lifts its right knee, holds, and stamps: the foot is back on the ground on frame LAND."""
    fps = e.scene.settings.fps
    up = {"r_upleg": {"flexion": 85}, "r_lowleg": {"flexion": 95}, "r_talocrural": {"dorsiflexion": 10}, "c_spine1": {"flexion": -6},
          "l_lowarm": {"flexion": 60}, "r_lowarm": {"flexion": 60}, "l_uparm": {"flexion": 45}, "r_uparm": {"flexion": 25}}
    down = {"c_spine1": {"flexion": 14}, "c_spine2": {"flexion": 12}, "c_head": {"flexion": 8}, "l_lowarm": {"flexion": 35},
            "r_lowarm": {"flexion": 35}, "l_uparm": {"flexion": -20}, "r_uparm": {"flexion": -20}}
    for frame, pose in ((0, {}), (LAND - 6, up), (LAND - 3, up), (LAND, down), (LAND + 14, down), (LAND + 26, {})):
        e.char_rig_key(name, frame / fps, pose)


def fissure(out: Path) -> dict:
    import orrunfx.render.orrun as O
    from orrunfx.core.commands import Engine

    O.CHARACTER_MATERIAL = "clay"  # (a grey figure: the shot is about the ground)
    e = Engine()
    e.new_character("figure", tier="far")
    _stomp(e, "figure")
    ground = e.create_object("breakable", "ground", position=[0, -4.5, -0.3], half_extents=[4.5, 7.0, 0.3], material="concrete",
                             pieces=1, shards=900, dust_cloud=0.15, breaks=0)["name"]
    path = [[-0.12, -0.35, 0], [0.5, -2.2, 0], [-0.7, -4.6, 0], [0.4, -7.0, 0], [1.4, -9.2, 0], [1.9, -10.6, 0]]
    curve = e.curve_new("crack_path", path)["node"]
    e.create_fissure(curve=curve, ground=ground, start=LAND, speed=11.0, width=0.6, branches=6, lift=0.18, burst=0.6)
    # the mark it has to reach: it stands until the crack is there, is narrower than the crack (a wider one spans it and
    # stays up) and too weak to hold together as it tips in
    e.create_object("breakable", "mark", position=[1.4, -9.2, 0.6], half_extents=[0.2, 0.2, 0.6], material="stone", pieces=30,
                    shards=600, dust_cloud=0.3, active_from=LAND + 21, anchored="off", strength=0.05)
    e.apply_light_preset("golden_hour", subject="figure")
    return _clip(e, out, "fissure", 60, {"eye": [8.3, -6.9, 5.6], "target": [0.8, -5.3, 0.2], "fov": 46}, (8, 14, 18, 26, 40, 60))


PARTS = {f.__name__: f for f in (wall, fissure, glass, plate, pieces)}


def main(out: Path, parts: list[str]) -> int:
    out.mkdir(parents=True, exist_ok=True)
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    rep, bad = {}, 0
    for name in parts or os.environ.get("SHOTS_PARTS", "").split() or list(PARTS):
        t = time.perf_counter()
        try:
            rep[name] = PARTS[name](out)
        except Exception as e:  # noqa: BLE001 - the other parts still run
            traceback.print_exc()
            rep[name], bad = {"error": f"{type(e).__name__}: {e}"}, bad + 1
        rep[name]["total_s"] = round(time.perf_counter() - t, 1)
        print("DESTRUCTION " + json.dumps({name: rep[name]}, default=str), flush=True)
    (out / "destruction.json").write_text(json.dumps(rep, default=str, indent=1))
    del app
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "slang-out"), sys.argv[2:]))
