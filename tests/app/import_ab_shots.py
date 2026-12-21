# SPDX-License-Identifier: GPL-3.0-or-later
"""Imported body skin A/B on a PC GPU, run BY HAND on the machine that holds the file (not collected by pytest, not
a CI job: an imported character may be under a licence that forbids publishing it, and CI logs are public).

    python tests/app/import_ab_shots.py <body.obj> <out folder>

With no arguments (a slang-render ``cmd=`` dispatch takes none) it imports the free Lee Perry-Smith head (CC BY 3.0,
fetched with a checksum by the head check) and, as that scan may be shown, also prints its pictures as ``VK_SHOT``
(the log's picture channel). Only free scans are ever logged.

Env IMPORT_SCALE (file units to metres, default 1; a Character Creator OBJ export in centimetres needs 0.01, one in
1/100 units 100), IMPORT_PARTS (default "skin"), IMPORT_SPP (default 256), IMPORT_CELL (mm, default 0.2).

The app's own command (``field_import_scan``) imports the file three ways: the file's normal map only ("file
relief"), our detail recipe only ("our pores": follicle pores and furrows by region, no normal map), and both. The
final render path (``render.orrun``, film mode) draws a face and a torso close-up of each. Pictures and a side-by-side
sheet go to the out folder only, never to the log. Prints ``IMPORT_AB {json}`` (what each import found, times).
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

VARIANTS = (("file relief", {"normal_map": True, "recipe": False}),
            ("our pores", {"normal_map": False, "recipe": True}),
            ("both", {"normal_map": True, "recipe": True}))


def step(what: str) -> None:
    print(f"IMPORT_STEP {time.strftime('%H:%M:%S')} {what}", flush=True)


def views(st) -> dict[str, tuple[np.ndarray, float]]:
    """(target, distance) of the face and torso close-ups. Z up, the body faces -Y."""
    lo, hi = (np.asarray(v, np.float64) for v in st.bounds())
    h = hi[2] - lo[2]
    info = getattr(st, "scan_info", {}) or {}
    mid_x = 0.5 * (lo[0] + hi[0])
    eye_c = np.asarray(info["eye_c"]) if info.get("eye_c") else np.array([mid_x, lo[1], hi[2] - 0.06 * h])
    face = eye_c + np.array([0.0, 0.0, -0.045])
    torso = np.array([mid_x, 0.5 * (lo[1] + hi[1]), lo[2] + 0.70 * h])
    if h < 1.0:  # a head or bust: the face only
        return {"face": (face, 0.55)}
    return {"face": (face, 0.55), "torso": (torso, 1.3)}


def render(e, node: str, out: Path, name: str, target, dist: float, spp: int, size: int = 1000) -> np.ndarray:
    from PySide6.QtGui import QImage

    from orrunfx.look import studio_look
    from orrunfx.render import orrun as O

    from textures_shots import _rgb

    cam = O.ShotCamera(eye=tuple(target + np.array([0.0, -dist, 0.0])), target=tuple(target), fov=np.radians(28.0))
    look = studio_look()
    shot = O.shot_from_engine(e, camera=cam, look=look)
    rs = replace(e.scene.render, spp=spp, width=size, height=size)
    scene, notes = O.build_scene(shot, rs.width, rs.height)
    if notes:
        print("IMPORT_NOTES", json.dumps(notes), flush=True)
    png = out / f"{name}.png"
    O.render_scene(scene, O.Settings.of(rs.__dict__), None, png, exposure=float(look.exposure))
    return _rgb(QImage(str(png)))


def main(path: Path, out: Path, scale: float | None = None, public: bool = False) -> int:
    from PySide6.QtWidgets import QApplication

    from orrunfx.core.commands import Engine
    from orrunfx.core.import_nodes import store_instances, store_of

    from textures_shots import _log_shot, _save

    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # a headless pod: Vulkan renders, no window needed
    QApplication.instance() or QApplication([])
    out.mkdir(parents=True, exist_ok=True)
    spp = int(os.environ.get("IMPORT_SPP", "256"))
    scale = float(os.environ.get("IMPORT_SCALE", "1")) if scale is None else scale
    parts = os.environ.get("IMPORT_PARTS", "skin" if not public else "first")
    cell = float(os.environ.get("IMPORT_CELL", "0.2"))
    rep: dict = {"file": path.name, "scale": scale, "parts": parts}
    shots: dict[str, list] = {}
    failed = 0
    for label, kw in VARIANTS:
        e = Engine()
        t0 = time.perf_counter()
        step(f"import {label}")
        r = e.field_import_scan(str(path), scale=scale, cell=cell, face=True, parts=parts, **kw)
        st = store_instances(store_of(e.field(r["node"])))[0][0]
        rep[label] = {"import_s": round(time.perf_counter() - t0, 1), "bricks": r["bricks"],
                      "info": {k: v for k, v in (getattr(st, "scan_info", {}) or {}).items() if k != "uv_check"}}
        step(f"{label}: {json.dumps(rep[label], default=str)}")
        for view, (target, dist) in views(st).items():
            tag = f"{view}_{label.replace(' ', '_')}"
            try:
                t1 = time.perf_counter()
                img = render(e, r["node"], out, tag, target, dist, spp)
                rep[label][f"{view}_s"] = round(time.perf_counter() - t1, 1)
                _save(out / f"{tag}.jpg", img)
                shots.setdefault(view, []).append(img)
            except Exception as ex:  # noqa: BLE001 - a failed render is reported, the others still run
                failed += 1
                print(f"IMPORT_FAIL {tag}: {type(ex).__name__}: {ex}", flush=True)
    for view, imgs in shots.items():
        h = min(i.shape[0] for i in imgs)
        _save(out / f"{view}_sheet.jpg", np.concatenate([i[:h] for i in imgs], 1))
        if public:
            _log_shot(f"import_ab_{view}", out / f"{view}_sheet.jpg")
    print("IMPORT_AB " + json.dumps(rep, default=str), flush=True)
    return 1 if failed or not shots else 0


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
    sys.path.insert(0, str(HERE.parents[1] / "experimental" / "orrun-render" / "tools" / "slang"))
    from scan_skin_shots import scan_file

    lee, lee_scale = scan_file("lee")
    code = main(Path(lee), Path("import-ab-out"), scale=lee_scale, public=True)
    sys.stdout.flush()
    os._exit(code)
