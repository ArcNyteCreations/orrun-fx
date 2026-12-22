# SPDX-License-Identifier: GPL-3.0-or-later
"""Choosing Rendered on a machine that never compiled it (docs/plans/rendered-first-compile.md; workflow
vk-viewport.yml, not collected by pytest): in the real app window, with the path tracer's program made new to every
cache (``ORRUN_COLD_SALT``), the window must never stop answering for more than ``LIMIT_S``. The small programs may come from a cache; that none is
missing from the helper's list is test_slang_realtime.py's to check.

    python tests/app/rendered_cold_check.py [scene.orrun] [--no-helper] [--light PRESET] [--shot PNG]

``--no-helper``: the window compiles for itself, as before the fix (shows what the check catches; never fails).
``--light``: a preset picked as the bottom arm's menu picks it, once Rendered draws; ``--shot``: a picture after it.
Prints ``COLD_CHECK {json}``; exits 1 when the window stopped for longer, or Rendered never drew. ``STACKS`` before
it shows where the window's thread was during a stop, a dump every ``STACK_S`` of it."""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import random
import sys
import tempfile
import time

LIMIT_S = 2.0
WAIT_S = 900.0
SCENE_S = 300.0
STACK_S = 4.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="?")
    ap.add_argument("--no-helper", action="store_true")
    ap.add_argument("--light", default="")
    ap.add_argument("--shot", default="")
    a = ap.parse_args()
    os.environ["ORRUN_COLD_SALT"] = str(random.randrange(1, 1 << 30))  # this process, the helper and the film worker
    os.environ.setdefault("ORRUNFX_STALL_S", "0")

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.main_window import MainWindow
    from orrunfx.app.vk import rendered as RD
    from orrunfx.core.commands import Engine

    if a.no_helper:
        RD.can_warm = lambda: False
    win = MainWindow(engine=Engine(), layout="stage")
    win.resize(1600, 900)
    win.show()
    vp = win.viewport
    # through the window's own commands, as a person does: only they bring the view a picture of the shot (a scene
    # put straight into the engine leaves the view with nothing to draw)
    if a.scene:
        win.send("load_scene", path=a.scene)
    else:
        win.send("new_scene")
        win.send("create_object", kind="rigid_box", name="subject", position=[0.0, 0.0, 0.9],
                 half_extents=[0.2, 0.15, 0.9])
    beats: list[float] = []
    says: list[str] = []

    def pump(cond, limit: float) -> bool:
        end = time.perf_counter() + limit
        while time.perf_counter() < end:
            app.processEvents()
            s = vp.rendered_status() if hasattr(vp, "rendered_status") else None
            if s and (not says or says[-1] != s):
                says.append(s)
            if cond():
                return True
            time.sleep(0.002)
        return False

    if not pump(lambda: not win.pending and vp.snapshot is not None, SCENE_S):
        print("COLD_CHECK " + json.dumps({"error": f"the view got no shot in {SCENE_S:.0f} s"}), flush=True)
        win.close()
        return 1
    pump(lambda: False, 2.0)
    vp.frame_all()
    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(lambda: beats.append(time.perf_counter()))
    timer.start()
    stacks = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")  # noqa: SIM115 - faulthandler's
    watch = QTimer()  # re-armed while the window answers; its watchdog needs no Python lock, so it sees any stop
    watch.setInterval(500)
    watch.timeout.connect(lambda: faulthandler.dump_traceback_later(STACK_S, repeat=True, file=stacks))
    watch.start()
    pump(lambda: len(beats) > 5, 5.0)

    def stop_since(t: float) -> float:
        b = [x for x in beats if x >= t - 0.05]
        return round(max((y - x for x, y in zip(b, b[1:])), default=0.0), 2)

    def drawing(n: int):
        r = getattr(vp, "_rendered", None)
        return r is not None and r.sv is not None and r.info is not None and r.info.still_n >= n

    t0 = time.perf_counter()
    win.stage.view_buttons["rendered"].click()
    ok = pump(lambda: drawing(5) or (vp._rendered is not None and vp._rendered.failed is not None), WAIT_S) and drawing(5)
    rep = {"helper": RD.can_warm(), "drew": ok, "first_frame_s": round(time.perf_counter() - t0, 1),
           "longest_stop_s": stop_since(t0), "status": says}
    if ok and a.light:
        t1 = time.perf_counter()
        win.light_preset(a.light)
        rv = vp._rendered
        rep["light_drew"] = pump(lambda: vp.render_look().preset == a.light, 30.0) and pump(
            lambda: rv.key is not None and vp.render_look() in rv.key and drawing(5), WAIT_S)
        rep["light_s"], rep["light_stop_s"] = round(time.perf_counter() - t1, 1), stop_since(t1)
        rep["light_button"] = win.stage.light_btn.text() if win.stage.light_btn.isVisible() else None
    if ok and a.shot:
        pump(lambda: rv_spp(vp) >= 64, 120.0)
        vp.render_to_image(chrome=True).save(a.shot)
    watch.stop()
    faulthandler.cancel_dump_traceback_later()
    stacks.seek(0)
    print("STACKS\n" + stacks.read() + "END STACKS")
    print("COLD_CHECK " + json.dumps(rep), flush=True)
    longest = max(rep["longest_stop_s"], rep.get("light_stop_s", 0.0))
    win.close()
    return 0 if a.no_helper or (ok and rep.get("light_drew", True) and longest <= LIMIT_S) else 1


def rv_spp(vp) -> int:
    info = getattr(vp._rendered, "info", None)
    return int(getattr(info, "film_spp", 0) or 0)


if __name__ == "__main__":
    sys.exit(main())
