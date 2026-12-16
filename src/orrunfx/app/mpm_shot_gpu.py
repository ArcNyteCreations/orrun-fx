# SPDX-License-Identifier: GPL-3.0-or-later
"""A real-app look shot of MPM on a hardware GPU (slang-render.yml target=runpod,
cmd=src/orrunfx/app/mpm_shot_gpu.py; app side, as it opens the main window): installs the app and Qt's system libraries on the pod, opens the app offscreen, adds an MPM Domain with a fine
cell and a body (default: mud at 1 cm, about 500k particles), cooks it and grabs the viewport in Lit and Solid.
The pictures go to the log as base64 JPEG lines ("MPM_SHOT <mode> <part>/<parts> <data>": artifact downloads are
blocked where the threads read the result). ``ORRUNFX_SHOT`` = "material,cell,frames" overrides the scene."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LINE = 60_000  # base64 characters per log line


def _install() -> None:
    sudo = [] if os.geteuid() == 0 else (["sudo", "-n"] if shutil.which("sudo") else [])
    libs = ["libegl1", "libgl1", "libxkbcommon0", "libxkbcommon-x11-0", "libfontconfig1", "libdbus-1-3",
            "libglib2.0-0"]
    subprocess.run([*sudo, "apt-get", "-o", "Acquire::Retries=3", "install", "-y", "-qq", "--no-install-recommends",
                    *libs], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)


def _wait(app, seconds: float, until=None) -> None:
    t0 = time.time()
    while time.time() - t0 < seconds:
        app.processEvents()
        if until is not None and until():
            return
        time.sleep(0.02)


def shot() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    material, cell, frames = (os.environ.get("ORRUNFX_SHOT") or "mud,0.01,24").split(",")
    cell_f, frames_i = float(cell), int(frames)
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=max(frames_i, 2))
    w.resize(1400, 900)
    w.show()
    failures: list = []
    w.worker.failed.connect(failures.append)
    _wait(app, 5.0)
    w.send("create_object", kind="mpm_domain", name="mpm_domain1", lo=[-1.0, -1.0, 0.0], hi=[1.0, 1.0, 1.5],
           cell=cell_f)
    _wait(app, 3.0)
    w.add_mpm(material)
    _wait(app, 5.0)
    t0 = time.time()
    w.cook_to(frames_i)
    _wait(app, 3600.0, lambda: w.cooking is None)
    print(f"cooked to {w.last_cooked} in {time.time() - t0:.1f} s", flush=True)
    w.slider.setValue(frames_i)
    _wait(app, 20.0)
    snap = w.viewport.snapshot
    surf = getattr(snap, "mpm_surfaces", {}) if snap is not None else {}
    print("surfaces", {k: [len(lv) for lv in s.levels] for k, s in surf.items()}, flush=True)
    print("stats", getattr(snap, "stats", {}).get("mpm") if snap is not None else None, flush=True)
    for mode in ("lit", "solid"):
        w.set_shading(mode)
        _wait(app, 8.0)
        img = w.viewport.grab()
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(buf, "JPG", 88)
        data = base64.b64encode(bytes(buf.data().data())).decode()
        parts = [data[i:i + LINE] for i in range(0, len(data), LINE)]
        for k, part in enumerate(parts):
            print(f"MPM_SHOT {mode} {k + 1}/{len(parts)} {part}", flush=True)
    print("failures", failures, flush=True)
    w.stop()
    w.cancel_cook()
    w.close()
    return 1 if any("Traceback" in f for f in failures) else 0


def main() -> int:
    if "--shot" in sys.argv:
        return shot()
    _install()
    return subprocess.run([sys.executable, __file__, "--shot"], env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
                          check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
