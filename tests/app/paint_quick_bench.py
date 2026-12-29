# SPDX-License-Identifier: GPL-3.0-or-later
"""A change of all of a finely painted object in the app (docs/plans/painter-instant.md): the view gets the quick picture,
then the fine one; a stroke made while the fine paint cooks doesn't stop that cook, another whole change does. Prints
one ``PAINT `` line (tests/app/test_paint_quick.py)."""

import faulthandler
import json
import os
import time

os.environ["ORRUNFX_UI_GEO_SYNC"] = "0"
import paint_bench as B

from orrunfx.core import commands  # noqa: F401
from orrunfx.paint import node as PN
from orrunfx.paint import quick
from orrunfx.paint.gpu import gpu


def main() -> dict:
    from orrunfx.fields.core.recipe import EXTERNALS

    gpu()  # raises where there is no Vulkan device (the app only logs it, and no paint would ever come)
    quick.WORTH, PN.BATCH = 1, 1 << 13  # a small box cooks as a big object does
    w = B.MainWindow(layout="stage")
    B.show(w)
    e = w.engine
    e.create_node("field_box", "box", {"size": [0.4, 0.3, 0.2], "corner_radius": 0.02})
    e.set_node_flag(e.paint_smart_material("box", "chipped_paint")["node"], "display")
    e.paint_detail("box", 16)
    batches, fine, stopped, views = [], [], [], []  # fine: those of the fine cook alone, not of a quick picture
    run = PN._run_batches

    def counted(*a):
        batches.append(len(a[1]))
        if quick._FINE.get():
            fine.append(1)
        try:
            run(*a)
        except quick.Superseded:
            stopped.append(1)
            raise

    PN._run_batches = counted
    held, breathe = [False], quick.breathe

    def slow(stop=True):  # a cook as long as a big object's: it goes on when the test says so
        breathe(stop)
        while held[0] and (way := quick._WAY.get()) is not None and way.cooking is not None:
            time.sleep(0.005)
            breathe(stop)

    quick.breathe = slow

    def look():
        lv = w.viewport.overlay_field
        root = lv.field.nodes[lv.field.root] if lv is not None else {}
        ref = str(root.get("ref", ""))
        if ref and (not views or views[-1] != ref):
            views.append(ref)
        return ref

    def until(ok, t=120):
        end = time.monotonic() + t
        while not ok():
            B.app.processEvents()
            look()
            if time.monotonic() > end:
                faulthandler.dump_traceback(all_threads=True)  # what it was busy with
                raise RuntimeError(f"nothing after {t} s: {views[-3:]}")
            time.sleep(0.001)

    def rested(t=120):
        until(lambda: w.geo_jobs.idle and not w._paint_idle.isActive() and not look().endswith("-quick"), t)

    def change(f, *a, **k):
        views.clear()
        batches.clear()
        fine.clear()
        stopped.clear()
        f(*a, **k)
        w._refresh_flags()

    w._refresh_flags()
    # The first cook also compiles the kernels. Without a GPU, LLVM does that, and for AMD's Zen 3 (some of GitHub's
    # machines) it takes about five times as long; Mesa keeps nothing on disk on Windows, so each run pays for it.
    rested(500)
    out = {}
    change(e.paint_fill_region, "box", point=[0.0, 0.0, 0.1], by="flat", color=[0.8, 0.1, 0.1])
    rested()
    out["fill"] = [v.endswith("-quick") for v in views[-2:]]
    held[0] = True
    change(e.paint_add_filter, "box", "hue", {"hue": 90.0})
    until(lambda: look().endswith("-quick"))
    first = views[-1]
    from orrunfx.app.final_render import shot_from_view

    held[0] = False
    shot = shot_from_view(w.viewport)  # Render Image pressed now
    f0 = shot.fields[0]
    out["final"] = [st.tile_channels["colour"].r for st in ([f0.store] if f0.parts is None else [p[0] for p in f0.parts])]
    held[0] = True
    fine.clear()
    e.paint_set_layer("box", 0, {"opacity": 0.9})
    w._refresh_flags()
    until(lambda: look().endswith("-quick") and views[-1] != first and fine)  # on a busy machine the fine cook starts well after the quick picture shows
    first = views[-1]
    batches.clear()
    stopped.clear()
    e.paint_stroke("box", [[-0.1, 0.0, 0.1], [0.1, 0.0, 0.1]], 0.01, color=[0.1, 0.9, 0.1])
    w._refresh_flags()
    until(lambda: look().endswith("-quick") and views[-1] != first)
    held[0] = False
    rested()
    out["stroke meanwhile"] = {"whole cooks": batches[:], "stopped": len(stopped)}
    held[0] = True
    change(e.paint_set_layer, "box", 1, {"opacity": 0.4})
    until(lambda: look().endswith("-quick") and fine)
    first = views[-1]
    e.paint_set_layer("box", 1, {"opacity": 0.7})
    w._refresh_flags()
    until(lambda: look().endswith("-quick") and views[-1] != first)
    held[0] = False
    rested()
    out["another change meanwhile"] = {"stopped": len(stopped)}
    import numpy as np

    shown = EXTERNALS[views[-1]].store
    PN._DONE.clear()
    PN._SAMPLES.clear()
    f = e.field(e.scene.graph["display"])
    from orrunfx.core.field_nodes import unpainted

    node = e.scene.graph["display"]
    stack = json.loads(json.dumps(DONE_STACK[-1]))
    fresh = PN.paint_field(unpainted(f), PN.parse(stack), int(e.scene.graph["nodes"][node]["params"].get("resolution", 256)), 16)
    out["same"] = all(np.array_equal(a.tiles[k], b.tiles[k]) for a, b in zip(shown.levels, fresh.levels, strict=True) for k in b.tiles)
    out["r"] = shown.tile_channels["colour"].r
    return out


DONE_STACK: list = []
_cook = PN._cook


def _noted(field, s, layers, cell, stack, images, done):
    if done is PN._DONE and stack is not None:
        DONE_STACK.append(stack)
    return _cook(field, s, layers, cell, stack, images, done)


PN._cook = _noted

if __name__ == "__main__":
    print("PAINT " + json.dumps(main()), flush=True)
    os._exit(0)
