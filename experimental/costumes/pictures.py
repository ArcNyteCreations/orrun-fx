"""Fitted costumes in the real app: the window as it shows them, and a final render of each.

    ORRUNFX_SHOT_DIR=OUT python experimental/costumes/pictures.py SCENE.orrun ...

Run by on_gpu.py on the scenes the costume gate leaves. ``ORRUNFX_SHOT_SPP`` sets the render's samples (0: no render)."""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path


def picture(scene: str) -> int:
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from orrunfx.app import final_render as FR
    from orrunfx.app.main_window import MainWindow
    from orrunfx.app.mpm_shot_gpu import _wait
    from orrunfx.render import orrun as O

    out, name = Path(os.environ["ORRUNFX_SHOT_DIR"]), Path(scene).stem
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=2)
    w.resize(1500, 950)
    w.show()
    failures: list = [w.viewport.fallback] if getattr(w.viewport, "fallback", "") else []
    w.worker.failed.connect(failures.append)
    _wait(app, 3.0)
    w.open_path(scene)
    _wait(app, 300.0, lambda: failures or not w.pending)
    w.send("set_render_settings", floor=True)
    w.set_shading("lit")
    tall = 1.45 if "child" in name else 1.85
    target = np.array([0.0, 0.0, 0.52 * tall])
    eye = target + np.array([0.9, -2.6, 0.25]) * tall / 1.8
    d = target - eye
    cam = w.viewport.camera
    cam.target, cam.distance, cam.fov = target, float(np.linalg.norm(d)), math.radians(42.0)
    cam.yaw, cam.pitch = math.atan2(d[1], d[0]), math.asin(-d[2] / cam.distance)
    w.viewport.show_grid = False
    _wait(app, 15.0)
    w.grab().save(str(out / f"{name}_window.png"))
    spp = int(os.environ.get("ORRUNFX_SHOT_SPP", "384"))
    if spp and not failures:
        got = FR.shot_from_view(w.viewport, w.engine)
        width, height = 1000, 1400
        t = time.time()
        sc, notes = O.build_scene(got, width, height)
        r = O.render_scene(sc, O.Settings(width=width, height=height, spp=spp), png=str(out / f"{name}_film.png"),
                           exposure=float(getattr(got.look, "exposure", 0.0) or 0.0))  # fmt: skip
        print("FILM " + json.dumps({"name": name, "seconds": round(time.time() - t, 1), "notes": notes + r["notes"]}), flush=True)
    print(name, "failures", failures, flush=True)
    w.stop()
    w.cancel_cook()
    w.close()
    return 1 if failures else 0


def main() -> int:
    if sys.argv[1:2] == ["--one"]:
        return picture(sys.argv[2])
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    if sys.platform == "win32":
        env.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts"))
    return max([subprocess.run([sys.executable, __file__, "--one", s], env=env, check=False, timeout=1200).returncode for s in sys.argv[1:]], default=0)


if __name__ == "__main__":
    raise SystemExit(main())
