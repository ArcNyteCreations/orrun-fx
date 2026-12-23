# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint in the real app on a PC GPU, in the Rendered view (not collected by pytest): a machined housing painted by
an agent's scripts (``scripted``, code mode, no mouse or keys), one Rendered rebuild a stroke, timed. With ``--ui``
also the same housing painted from the Paint box and with the mouse (``showcase``) and paint_bench.py's steps.
Pictures are printed as ``VK_SHOT`` lines. slang-render.yml with cmd=tests/app/paint_mode_shots.py, app=true,
target=obelisk or moonhome.
"""

from __future__ import annotations

import faulthandler
import gc
import json
import os
import sys
import time
import traceback
import weakref
from concurrent.futures import Future
from pathlib import Path

PROFILE = "--profile" in sys.argv or bool(os.environ.get("ORRUNFX_PAINT_PROFILE"))  # where a stroke's time goes
MORE = not PROFILE  # also the later tools' pictures
UI = "--ui" in sys.argv  # also the parts that send mouse and key events (not while someone uses the PC)
OUT = Path(next((a for a in sys.argv[1:] if not a.startswith("-")), "paint-mode-out")).resolve()
os.environ.update(ORRUNFX_PAINT_GPU="1", ORRUNFX_PAINT_SHOTS=str(OUT))
os.environ.setdefault("ORRUNFX_PAINT_SETTLE", "4")
os.environ.setdefault("ORRUNFX_PAINT_QUIET", "1")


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
    KEEP.append(w)
    B.show(w)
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
        t0, taken, seen, stop = time.perf_counter(), getattr(vp._rendered, "retiled", 0), None, 0.0
        while seen is None or w.busy or w.pending or w.geo_jobs._busy:  # the mouse is up: until its paint is drawn
            t = time.perf_counter()
            if seen is None and (B.VIEW != "rendered" or vp._rendered.retiled > taken):
                if B.VIEW == "rendered":
                    vp.device.wait()
                seen = round(time.perf_counter() - t0, 3)
            if t - t0 > 60:
                raise RuntimeError("the stroke never showed")
            B.app.processEvents()
            stop = max(stop, time.perf_counter() - t)
            time.sleep(0.001)
        stroke_s.append([seen, round(time.perf_counter() - t0, 3), round(stop, 3)])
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
            "stroke_shown_done_stop_s": stroke_s}


class Sampler:
    """Where every thread is, 200 times a second while ``on``: the share of the time each of this repo's functions is
    on a thread's stack, and what the window's thread is in while it has not come round (``beat``) for 0.1 s."""

    def __init__(self):
        import collections
        import threading

        self.on, self.ticks, self.beat = False, 0, time.perf_counter()
        self.inside, self.stalls = collections.Counter(), collections.Counter()
        self.gaps: list = []
        self.main = threading.get_ident()
        threading.Thread(target=self._run, name="paint-sampler", daemon=True).start()

    def _run(self) -> None:
        import threading

        me, was = threading.get_ident(), time.perf_counter()
        while True:
            time.sleep(0.005)
            now = time.perf_counter()
            gap, was = now - was, now
            if not self.on:
                continue
            self.ticks += 1
            names = {t.ident: t.name for t in threading.enumerate()}
            if gap > 0.1:  # one thread kept Python to itself: where each is now, the first moment after
                for ident, f in sys._current_frames().items():
                    if ident != me:
                        at = " < ".join(f"{os.path.basename(x.filename)}:{x.lineno}:{x.name}"
                                        for x in reversed(traceback.extract_stack(f)[-7:]))
                        self.gaps.append(f"{gap:.3f} s {names.get(ident, '?')} | {at}")
            for ident, f in sys._current_frames().items():
                if ident == me:
                    continue
                rows = []
                while f is not None:
                    c = f.f_code
                    if ("orrunfx" in c.co_filename or "orrunrender" in c.co_filename) and c.co_name != "_run":
                        rows.append(f"{os.path.basename(c.co_filename)}:{c.co_name}")
                    f = f.f_back
                for r in set(rows):
                    self.inside[f"{names.get(ident, '?')} | {r}"] += 1
                if ident == self.main and time.perf_counter() - self.beat > 0.1:
                    self.stalls[" < ".join(rows[:9])] += 1

    def report(self) -> None:
        self.on = False
        for k, v in self.inside.most_common(75):
            print(f"PAINT_PROFILE {v / max(self.ticks, 1):6.1%} {k}", flush=True)
        for k, v in self.stalls.most_common(12):
            print(f"PAINT_STALL {v} samples {k}", flush=True)
        for x in self.gaps:
            print(f"PAINT_GAP {x}", flush=True)
        self.ticks, self.gaps = 0, []
        self.inside.clear()
        self.stalls.clear()


class Freezes:
    """What every thread is in when the window's thread has not come round (``beat``) for 0.25 s. The watchdog is
    faulthandler's own C thread, so it sees a call that keeps Python's lock, which no Python thread can."""

    def __init__(self):
        import tempfile

        self.file = tempfile.TemporaryFile("w+")  # noqa: SIM115 - open as long as the watchdog may write

    def beat(self) -> None:
        faulthandler.dump_traceback_later(0.25, file=self.file)

    def off(self) -> None:
        faulthandler.cancel_dump_traceback_later()

    def report(self) -> None:
        self.off()
        self.file.seek(0)
        for x in self.file.read().splitlines()[:400]:
            print(f"PAINT_FREEZE {x}", flush=True)
        self.file.seek(0)
        self.file.truncate()


WHOLE = {
    "fill": 'paint_fill_region("housing", point=[0.05, 0.0, 0.196], by="flat", color=[0.80, 0.55, 0.22])',
    "smart material": 'paint_smart_material("housing", "dirt_cavities")',
    "library material": 'paint_library_add("housing", "polyhaven", "rusty_metal_02", resolution="2k", scale=0.35)',
    "filter": 'paint_add_filter("housing", "hue", {"hue": 150.0, "saturation": 1.1})',
    "a value of it": 'paint_set_layer("housing", 0, {"opacity": 0.8})',
}

KEEP: list = []  # the windows, so that Python never takes one down (part() leaves the process at once)


def scripted() -> dict:
    """The same housing painted by an agent's script (code mode's run_script) with no mouse or keys: each script is a
    stroke, which the Rendered view takes in place. Seconds of each script and its first frame."""
    import math

    import numpy as np
    import paint_bench as B

    from orrunfx.app.vk.rendered import _quick

    w = B.MainWindow(layout="stage")
    KEEP.append(w)
    B.show(w)
    vp = w.viewport
    vp.set_textures("full", 2048 << 20)
    housing(w)
    B.wait(w)
    w.set_shading(B.VIEW)
    cam = vp.camera
    cam.yaw, cam.pitch = math.radians(90.0 + 28.0), math.radians(24.0)
    cam.frame(np.array([-0.17, -0.12, 0.0]), np.array([0.17, 0.12, 0.2]))

    def rendered(t=1200):
        """Frames until the Rendered view draws (its first compile runs in a helper; Solid shows meanwhile)."""
        end = time.monotonic() + t
        while B.VIEW == "rendered" and (vp._rendered is None or vp._rendered.sv is None):
            B.app.processEvents()
            vp.render_to_image()
            if vp._rendered is not None and vp._rendered.failed is not None:
                raise RuntimeError(f"Rendered did not start: {vp._rendered.status}")
            if time.monotonic() > end:
                raise RuntimeError(f"Rendered still not drawing after {t} s: {vp._rendered and vp._rendered.status}")
            time.sleep(0.05)

    def fine():
        """Nothing is cooking, and Rendered draws the last cook's fine paint."""
        rd = vp._rendered
        return w.geo_jobs.idle and not w.busy and not w.pending and (rd is None or B.VIEW != "rendered" or (
            rd._prep is None and rd._ready is None and not _quick(rd.key)))

    def rested(t=2.5):
        """Hands off until all is drawn, and a moment more (the app gets ready for the next change)."""
        end = time.perf_counter() + t
        while time.perf_counter() < end or not fine():
            B.app.processEvents()
            time.sleep(0.001)
            if time.perf_counter() > end + 300:
                raise RuntimeError("the fine paint never came")

    begun_at = [0.0]

    def run(code, whole=False, leave=False):
        """``whole``: a change of all the paint, whose fine paint comes after the first picture; ``leave``: not waited for."""
        was = weakref.ref(vp._rendered.sv) if B.VIEW == "rendered" else None
        taken = vp._rendered.retiled if was is not None else 0
        t0 = begun_at[0] = time.perf_counter()
        answer: Future = Future()
        w.agent_link.request.emit("run_script", {"code": code, "label": "paint"}, answer)  # as a connected agent's
        stop = 0.0  # the longest the window's thread was busy at a stretch: here events, below the picture
        shown = None  # when the live view's own frame first had the paint, on the GPU to the end
        while not answer.done() or (was is not None and shown is None) or (
                not leave and (w.busy or w.pending or w.geo_jobs._busy or (whole and not fine()))):
            if was is not None and shown is None and answer.done():
                rd = vp._rendered
                if rd.retiled > taken or (rd.sv is not None and rd.sv is not was()):
                    vp.device.wait()
                    shown = time.perf_counter()
            if time.perf_counter() - t0 > 300:
                raise RuntimeError(f"the live view never showed: {code[:80]}")
            a = time.perf_counter()
            if freezes is not None:
                freezes.beat()
            if sampler is not None:
                sampler.beat = a
            B.app.processEvents()
            stop = max(stop, time.perf_counter() - a)
            time.sleep(0.001)
        if freezes is not None:
            freezes.off()
        answer.result()  # a script that failed raises here
        t1 = time.perf_counter()
        if sampler is not None:
            sampler.beat = t1 + 1e9  # the picture is waited for: no stall
        if was is None:  # not a Rendered run: the picture that has it
            vp.render_to_image()
            shown = time.perf_counter()
        seconds.append([round(shown - t0, 3), round(t1 - t0, 3)])
        stops.append([round(stop, 3), seconds[-1][1]])  # (the picture waits for its scene; a live view draws on)
        if leave:
            return seconds[-1][0]
        if was is not None and vp._rendered.retiled > taken:
            retiled.append(len(seconds))
        elif was is not None and vp._rendered.sv is not None and vp._rendered.sv is not was():
            rebuilt.append(len(seconds))
            if was() is not None:
                print(f"PAINT_HELD the old renderer after script {len(seconds)}: "
                      f"{[type(x).__name__ for x in gc.get_referrers(was())]}", flush=True)
            sv = vp._rendered.sv
            parts.append({"load_s": round(sv.load_s, 3), **{k: round(v, 3) for k, v in sv.r.timings.items()}})

    marks: list = []  # what a change went through until it showed: (perf_counter, step)

    def marked(obj, name, step):
        f = getattr(obj, name)

        def g(*a, **k):
            marks.append((time.perf_counter(), step + ">"))
            try:
                return f(*a, **k)
            finally:
                marks.append((time.perf_counter(), step + "."))

        setattr(obj, name, g)

    def steps(n=14) -> str:
        """The first steps of the last ``run``, ms after it began."""
        return " ".join(f"{s}{(t - begun_at[0]) * 1e3:.0f}" for t, s in marks if t >= begun_at[0])[: n * 16]

    from orrunfx.paint import quick as Q

    marked(w, "_refresh_flags", "refresh")
    marked(Q, "_picture", "cook")
    marked(Q, "coarse", "coarse")
    sampler = Sampler() if PROFILE else None
    freezes: Freezes | None = None  # on for the strokes only
    rebuilt: list = []  # the scripts after which Rendered drew with a new renderer
    retiled: list = []  # the scripts whose painted tiles the renderer that was up took in place
    parts: list = []  # where each new renderer's time went
    seconds: list = []
    stops: list = []
    t0 = time.perf_counter()
    rendered()
    start_s = round(time.perf_counter() - t0, 1)
    if vp._rendered is not None:
        for name, step in (("_make", "scene"), ("_prepared", "ready"), ("_adopt", "adopt")):
            marked(vp._rendered, name, step)
    run('paint_smart_material("housing", "chipped_paint")')
    pauses: list = []  # Python's own collections over 50 ms: [after how many scripts, generation, seconds]
    began = [0.0]

    def collected(phase, info):
        if phase == "start":
            began[0] = time.perf_counter()
        elif time.perf_counter() - began[0] > 0.05:
            pauses.append([len(seconds), info["generation"], round(time.perf_counter() - began[0], 3)])

    gc.callbacks.append(collected)
    rounds = {}  # per detail: 10 strokes from the script's start to the Rendered picture that shows them
    for detail in (8, 32):
        run(f'paint_detail("housing", {detail})')
        first = len(seconds)
        if sampler is not None:
            sampler.on = True
        freezes = Freezes()
        for i in range(10):
            x, z = -0.06 + 0.024 * (i % 5), 0.062 + 0.03 * (i // 5)
            run(f'paint_stroke("housing", [[{x}, -0.074, {z}], [{x + 0.014}, -0.074, {z + 0.02}]], 0.004, '
                f"color=[0.93, 0.68, {0.05 + 0.08 * i}], hardness=0.9)")
        if sampler is not None:
            print(f"PAINT_PROFILE detail {detail}", flush=True)
            sampler.report()
        film = getattr(vp._rendered.sv, "film", None) if B.VIEW == "rendered" else None
        print(f"PAINT_FILM {detail}: strokes took {stops[first:]}; "
              f"the preview's worker {film and (film.status, film.timings)}", flush=True)
        freezes.report()
        freezes = None
        mine = [x[0] for x in seconds[first:]]
        rounds[detail] = {"stroke_s": round(float(np.median(mine)), 3), "worst_s": round(max(mine), 3),
                          "window_stop_s": max(a for a, _b in stops[first:])}
    whole = {}  # changes of the whole object, at the finest detail: [shown, longest stop, fine], seconds
    for name, code in WHOLE.items():
        rested()
        if sampler is not None:
            sampler.on = True
        run(code, whole=True)
        whole[name] = [seconds[-1][0], stops[-1][0], seconds[-1][1]]
        print(f"PAINT_WHOLE {name}: shown, longest stop, fine {whole[name]} s", flush=True)
        print(f"PAINT_STEPS {name}: {steps()}", flush=True)
        if sampler is not None:
            sampler.report()
    if B.VIEW == "rendered":  # a second change, then a stroke, while the first one's fine paint cooks
        rested()
        begun = [run(x, whole=True, leave=True) for x in (
            'paint_set_layer("housing", 0, {"opacity": 0.4})', 'paint_set_layer("housing", 0, {"opacity": 0.9})',
            'paint_stroke("housing", [[-0.03, -0.074, 0.12], [0.03, -0.074, 0.12]], 0.004, color=[0.9, 0.1, 0.1])')]
        whole["one after another"] = [max(begun), max(x[0] for x in stops[-3:]), None]
        print(f"PAINT_WHOLE one after another: {begun}, stops {stops[-3:]}", flush=True)
        rested()
    B.shot(w, "10-housing-by-script.png")
    drawn = len(rebuilt) + len(retiled) == len(seconds) - 3 * (B.VIEW == "rendered")
    layers = w.engine.paint_layers(w.engine.scene.graph["display"])["layers"]
    if MORE:  # the later tools (docs/plans/painter-2.md), one script a picture
        y = -0.074
        run(f'''paint_stroke("housing", [[-0.07, {y}, 0.072], [0.07, {y}, 0.072]], 0.007, brush="smudge", strength=0.8)
paint_stroke("housing", [[-0.07, {y}, 0.102], [0.07, {y}, 0.102]], 0.007, brush="soften", strength=0.9)''')
        B.shot(w, "11-housing-smudge-soften.png")
        run('''paint_fill_region("housing", point=[0.05, 0.0, 0.196], by="flat", color=[0.80, 0.55, 0.22],
                  channels={"metal": 1.0, "roughness": 0.25})
paint_path("housing", [[-0.095, -0.08, 0.035], [0.095, -0.08, 0.035], [0.095, -0.08, 0.142], [-0.095, -0.08, 0.142]],
           0.0025, color=[0.75, 0.76, 0.78], channels={"metal": 1.0, "roughness": 0.3, "height": 0.8}, closed=True,
           smooth=False, spacing=4.0, hardness=0.9, name="Rivets")''')
        B.shot(w, "12-housing-fill-rivets.png")
        run('''g = paint_smart_material("housing", "dirt_cavities")
paint_add_filter("housing", "hue", {"hue": 150.0, "saturation": 1.1})''')
        B.shot(w, "13-housing-dirt-hue-filter.png")
        run('''paint_library_add("housing", "polyhaven", "rusty_metal_02", resolution="2k", scale=0.35)''')
        B.shot(w, "14-housing-library-rust.png")
    return {"view": vp.shading, "start_s": start_s, "seconds": seconds, "rebuilt": len(rebuilt), "retiled": len(retiled),
            "rounds": rounds, "whole": whole, "stops": stops, "gc_pauses": pauses,
            "parts": parts[-3:], "drawn": drawn, "strokes": sum(len(r.get("strokes") or []) if isinstance(
        r.get("strokes"), list) else int(r.get("strokes") or 0) for r in layers)}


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
        elif name == "script":
            rep = scripted()
            print("PAINT_SCRIPT " + json.dumps(rep), flush=True)
            drew = rep["view"] != "rendered" or rep["drawn"]  # every script's paint was drawn
            slow = [k for k, v in rep["rounds"].items() if v["stroke_s"] > 0.5 or v["worst_s"] > 1.0 or v["window_stop_s"] > 0.1]
            if slow and not PROFILE:  # gates L1 and L3, on a PC GPU
                print(f"PAINT_GATE too slow at detail {slow}: {rep['rounds']}", flush=True)
            late = {k: v for k, v in rep["whole"].items() if v[0] > 1.0 or v[1] > 0.1}
            if late and not PROFILE:  # gates Q1, Q2 and Q4 (docs/plans/painter-instant.md)
                print(f"PAINT_GATE whole-object changes too slow: {late}", flush=True)
            code = 0 if rep["strokes"] >= 20 and drew and (PROFILE or not (slow or late)) else 1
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
    for name in ("script", "housing", "bench") if UI else ("script",):  # a process each: a second app window after a real swapchain's crashed
        rc = subprocess.run([sys.executable, __file__, str(OUT)], env={**os.environ, "ORRUNFX_PAINT_PART": name,
                                                                          **({"ORRUNFX_PAINT_PROFILE": "1"} if PROFILE else {})},
                            timeout=2400).returncode  # fmt: skip
        print(f"PAINT_PART {name} exit {rc}", flush=True)
        code = code or rc
    for f in sorted(OUT.glob("*.png")):
        jpg = f.with_suffix(".jpg")
        QImage(str(f)).save(str(jpg), quality=88)
        _log_shot(f.stem, jpg)
    sys.stdout.flush()
    os._exit(1 if code else 0)
