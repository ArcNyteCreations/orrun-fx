# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures that show motion blur at a glance (slang-render workflow: cmd=tests/app/motion_shots.py, app=true). Not a pytest file:
``python tests/app/motion_shots.py <out>``.

A crate dropped from 2 m into the tank, rendered with ``render_final`` (the same path as Render Image):
- frame 12, shutter 0 (sharp) and shutter 1.0 (a full frame open): the crate is falling about 0.2 m a frame, so
  the blurred picture shows a vertical smear;
- a camera pan on the same frame (``camera_prev`` / ``camera_next`` swung 0.5 m sideways, shutter 1.0) against the
  still camera: the whole picture smears sideways.
Prints MOTION <json> and the pictures as VK_SHOT lines. FINALS_QUICK=1: tiny pictures for a smoke run."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vk_gate import _log_shot  # noqa: E402


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    from PySide6.QtGui import QGuiApplication, QImage

    QGuiApplication.instance() or QGuiApplication([])
    import numpy as np

    from orrunfx.core.commands import Engine
    from orrunfx.render import orrun as O

    q = os.environ.get("FINALS_QUICK")
    w, h, spp = (192, 108, 12) if q else (960, 540, 48)
    e = Engine()
    e.new_scene()
    e.set_tank(lo=[-1.0, -1.0, 0.0], hi=[1.0, 1.0, 2.5])
    e.create_object("rigid_box", "crate", position=[0.0, 0.0, 2.0], half_extents=[0.18, 0.18, 0.18])
    e.build()
    rep: dict = {}
    t0 = time.perf_counter()
    for tag, blur in (("sharp", False), ("blur", True)):
        e.set_render_settings(width=w, height=h, spp=spp, denoise=True, motion_blur=blur, shutter=1.0,
                              output=str(out / f"fall_{tag}_##.png"))
        if e.sim is not None and e.sim.frame > 11:
            e.reset()
        r = e.render_final(frames="12")
        rep[f"fall_{tag}"] = {"png": r["image"], "s": r["seconds"]}
        _log_shot(f"motion-fall-{tag}", QImage(r["image"]))
    # camera pan: the same frame, the camera swung sideways over the shutter
    shot = O.shot_from_engine(e)
    settings = O.Settings.of({**e.scene.render.__dict__, "width": w, "height": h, "spp": spp, "denoise": True})
    for tag, pan in (("still", 0.0), ("pan", 0.5)):
        sc, _ = O.build_scene(shot, w, h)
        if pan:
            c = sc.camera
            sh = np.array([pan, 0.0, 0.0])
            sc.camera_prev = dataclasses.replace(c, position=tuple(np.array(c.position) - sh),
                                                  target=tuple(np.array(c.target) - sh))
            sc.camera_next = dataclasses.replace(c, position=tuple(np.array(c.position) + sh),
                                                  target=tuple(np.array(c.target) + sh))
            sc.shutter = 1.0
        png = str(out / f"pan_{tag}.png")
        O.render_scene(sc, settings, None, png)
        rep[f"pan_{tag}"] = {"png": png}
        _log_shot(f"motion-pan-{tag}", QImage(png))

    def px(p: str):
        im = QImage(p).convertToFormat(QImage.Format.Format_RGB888)
        return np.frombuffer(im.constBits(), np.uint8, im.sizeInBytes()).astype(np.float32)

    def changed(a: str, b: str) -> float:  # the 99.5th percentile of the pixel change: a crate is a small part of the picture
        return float(np.percentile(np.abs(px(a) - px(b)), 99.5))

    rep["change_p995"] = {"fall": changed(rep["fall_blur"]["png"], rep["fall_sharp"]["png"]),
                          "pan": changed(rep["pan_pan"]["png"], rep["pan_still"]["png"])}
    rep["gates"] = {"fall_blur_differs": rep["change_p995"]["fall"] > 10.0,
                    "pan_blur_differs": rep["change_p995"]["pan"] > 10.0}
    rep["total_s"] = round(time.perf_counter() - t0, 1)
    print("MOTION " + json.dumps(rep), flush=True)
    return 0 if all(rep["gates"].values()) else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "motion-out")))
