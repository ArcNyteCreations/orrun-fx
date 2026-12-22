# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint mode in the real app on a PC GPU, for the owner's review (not collected by pytest), in the Rendered view:
a machined housing painted from the Paint box and with the mouse (``showcase``), then paint_bench.py's steps, one
picture a step, printed as ``VK_SHOT`` lines. slang-render.yml with cmd=tests/app/paint_mode_shots.py, app=true,
target=obelisk, gpu=4090.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "paint-mode-out").resolve()
os.environ.update(ORRUNFX_PAINT_GPU="1", ORRUNFX_PAINT_SHOTS=str(OUT))
os.environ.setdefault("ORRUNFX_PAINT_SETTLE", "4")


def housing(w) -> str:
    """A machined pump housing (base plate with bolts, a body with a recessed panel, a flanged boss, ribs): edges for
    wear, corners for dirt. Returns the shown node."""
    send = w.send

    def shape(kind, name, **params):
        send("create_node", type=kind, name=name, params=params)
        return name

    def join(name, mode, a, bs, **params):
        send("create_node", type="field_boolean", name=name, params={"mode": mode, **params})
        send("connect", source=a, output="field", target=name, input="a")
        for b in bs:
            send("connect", source=b, output="field", target=name, input="b")
        return name

    base = shape("field_box", "base", size=[0.34, 0.24, 0.024], center=[0, 0, 0.012], corner_radius=0.004)
    body = shape("field_box", "body", size=[0.22, 0.16, 0.13], center=[0, 0, 0.085], corner_radius=0.012)
    solids = join("casting", "union", base, [body], seam="round", radius=0.008)
    panel = shape("field_box", "panel", size=[0.16, 0.012, 0.08], center=[0, -0.08, 0.09], corner_radius=0.005)
    cut = join("recessed", "subtract", solids, [panel])
    more = [shape("field_cylinder", "boss", radius=0.05, height=0.05, edge_radius=0.003, center=[0, 0, 0.17]),
            shape("field_cylinder", "flange", radius=0.066, height=0.012, edge_radius=0.002, center=[0, 0, 0.19])]
    bolts = [shape("field_cylinder", f"bolt{i}", radius=0.011, height=0.014, edge_radius=0.0015,
                   center=[x, y, 0.029]) for i, (x, y) in enumerate(
                       [(-0.145, -0.095), (0.145, -0.095), (-0.145, 0.095), (0.145, 0.095)])]
    ribs = [shape("field_box", f"rib{i}", size=[0.05, 0.012, 0.07], center=[x, y, 0.055], corner_radius=0.002)
            for i, (x, y) in enumerate([(-0.125, -0.045), (-0.125, 0.045), (0.125, -0.045), (0.125, 0.045)])]
    full = join("joined", "union", cut, [*more, *bolts, *ribs])
    bore = shape("field_cylinder", "bore", radius=0.036, height=0.08, center=[0, 0, 0.18])
    join("housing", "subtract", full, [bore])
    send("set_node_flag", node="housing", flag="display")
    return "housing"


def showcase() -> dict:
    """The housing painted from the Paint box and with the mouse: chipped paint, hazard stripes, a label, dirt, dust."""
    import math

    import numpy as np
    import paint_bench as B
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    w = B.MainWindow(layout="stage")
    w.show()
    B.app.processEvents()
    w.resize(1600, 1000)
    vp = w.viewport
    vp.set_textures("full", 2048 << 20)
    w.set_shading("lit")  # Paint mode itself goes to Rendered, on a real GPU
    housing(w)
    B.wait(w)
    w.stage.mode_buttons["paint"].click()
    B.wait(w)
    view = vp.shading
    pm, cam = w.paint_mode, vp.camera
    if not pm.active:
        raise RuntimeError(f"Paint mode did not start: {w.engine.get_node_status()}")
    cam.yaw, cam.pitch = math.radians(90.0 + 28.0), math.radians(24.0)
    cam.frame(np.array([-0.17, -0.12, 0.0]), np.array([0.17, 0.12, 0.2]))
    vp.update()
    B.app.processEvents()

    def smart(name):
        menu = next(a for a in pm.panel.add_btn.menu().actions() if a.menu() is not None and "Smart" in a.text())
        next(a for a in menu.menu().actions() if a.text() == name).trigger()
        B.wait(w)

    smart("Chipped Paint")
    if B.VIEW == "rendered":  # 16 times the texels: a PC GPU only
        pm.send("paint_detail", detail=32)
        B.wait(w)
    B.shot(w, "06-housing-chipped.png")
    pm.set_color([0.93, 0.68, 0.05])
    pm.radius_px, pm.hardness, pm.tip = 9.0, 0.9, "round"
    pm.pick_layer(None)
    y = -0.074  # the recess's floor
    stroke_s = []
    for x in (-0.055, -0.025, 0.005, 0.035):
        B.drag(w, [[x, y, 0.062], [x + 0.022, y, 0.084]], "stripe")
        t0 = time.perf_counter()  # the mouse is up: the paint cook, then the first Rendered frame that shows it
        B.wait(w)
        t1 = time.perf_counter()
        vp.render_to_image()
        stroke_s.append([round(t1 - t0, 3), round(time.perf_counter() - t1, 3)])
    pm.send("paint_text", text="ORRUN 07", origin=[-0.06, y, 0.1], u=[0.12, 0, 0], v=[0, 0, 0.022],
            color=[0.95, 0.95, 0.9])
    B.wait(w)
    B.shot(w, "07-housing-strokes-label.png")
    smart("Dirt Cavities")
    smart("Dust")
    row = pm.rows[0]
    pm.send("paint_set_layer", index=row["path"], changes={"opacity": 0.5})
    B.wait(w)
    B.shot(w, "08-housing-dirt-dust.png")
    QTest.keyClick(vp, Qt.Key.Key_Tab)
    B.wait(w)
    B.shot(w, "09-housing-object-mode.png")
    return {"rows": [[r["kind"], r["name"], r["strokes"]] for r in pm.rows], "exposed": B.exposed, "view": view,
            "stroke_cook_and_frame_s": stroke_s}


def part(name: str) -> int:
    """One part's steps in this process, its report and pictures printed."""
    import faulthandler

    faulthandler.enable()
    code = 1
    try:
        if name == "bench":
            import paint_bench  # same folder (run as a script)

            rep = paint_bench.main()
            print("PAINT " + json.dumps(rep), flush=True)
            code = 0 if rep["entered"] and rep["box"] and rep["back"] and not rep["cooks_on_the_mouse"] else 1
        else:
            rep = showcase()
            print("PAINT_HOUSING " + json.dumps(rep), flush=True)
            code = 0 if rep["view"] == "rendered" else 1
    except BaseException:  # noqa: BLE001 - print it here: the app's hooks may swallow it
        traceback.print_exc(file=sys.stdout)
    sys.stdout.flush()
    sys.stderr.flush()
    return code


if __name__ == "__main__":
    if os.environ.get("ORRUNFX_PAINT_PART"):
        os._exit(part(os.environ["ORRUNFX_PAINT_PART"]))  # as textures_shots.py: skip teardown after a real swapchain
    import subprocess

    from PySide6.QtGui import QImage
    from textures_shots import _log_shot

    code = 0
    for name in ("housing", "bench"):  # a process each: a second app window after a real swapchain's crashed
        rc = subprocess.run([sys.executable, __file__, str(OUT)], env={**os.environ, "ORRUNFX_PAINT_PART": name},
                            timeout=2400).returncode  # fmt: skip
        print(f"PAINT_PART {name} exit {rc}", flush=True)
        code = code or rc
    for f in sorted(OUT.glob("*.png")):
        jpg = f.with_suffix(".jpg")
        QImage(str(f)).save(str(jpg), quality=88)
        _log_shot(f.stem, jpg)
    sys.stdout.flush()
    os._exit(1 if code else 0)
