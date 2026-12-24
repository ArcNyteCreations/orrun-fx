# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint mode's second set of tools in the real app (docs/plans/painter-2.md): smudge, clone, path, fill, straight
lines, steady stroke, copies, filters, duplicate, mask view, the materials window and "Show in Node Editor". Run by
tests/app/test_paint_mode.py in its own process; prints one JSON line."""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import paint_bench as B
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest

SITE = {"materials": [{"source": "polyhaven", "id": "oak", "name": "Oak", "tags": ["wood"], "size_m": 1.0,
                       "here": False}], "found": 1, "offline": ["ambientcg"]}  # fmt: skip


def click(w, p, mod=Qt.NoModifier):
    q = B.screen(w, p)
    B._mouse(w.viewport, QEvent.MouseMove, q, Qt.NoButton)
    B._mouse(w.viewport, QEvent.MouseButtonPress, q, Qt.LeftButton, mod)
    B._mouse(w.viewport, QEvent.MouseButtonRelease, q, Qt.NoButton, mod)


def main() -> dict:
    from orrunfx.paint import library as L

    B.need_vulkan()
    w = B.MainWindow(layout="stage")
    B.show(w)
    vp, out, sent = w.viewport, {}, []
    said, plain_notice = [], w.notice
    w.notice = lambda text, ms=5000: (said.append(text), plain_notice(text, ms))
    w.send("create_node", type="field_box", name="crate", params={"size": [0.3, 0.3, 0.3]})
    w.send("set_node_flag", node="crate", flag="display")
    B.wait(w)
    w.stage.mode_actions["paint"].trigger()
    B.wait(w)
    pm, box = w.paint_mode, w.paint_mode.panel
    plain = pm.send
    pm.send = lambda command, **a: (sent.append((command, a)), plain(command, **a))
    cam = vp.camera
    cam.yaw, cam.pitch = math.radians(115.0), math.radians(18.0)
    cam.frame(np.full(3, -0.17), np.full(3, 0.17))
    vp.setFocus()
    B.app.processEvents()
    y = -0.15

    def last(name):
        return next((a for c, a in reversed(sent) if c == name), None)

    # a fill by a click on the front face: only that face
    pm.set_color([0.1, 0.2, 0.8])
    box.tool_buttons["fill"].click()
    out["fill_btn"] = not box.fill_btn.isHidden()
    click(w, [0.0, y, 0.0])
    B.wait(w)
    out["front_top"] = B.albedo_at(w, [[0.0, y, 0.0], [0.0, 0.0, 0.15]]).round(2).tolist()
    # a click, then Shift-click: a straight line between them
    pm.set_color([0.85, 0.05, 0.04])
    box.tool_buttons["paint"].click()
    pm.radius_px = 12.0
    click(w, [-0.1, y, 0.08])
    B.wait(w)
    click(w, [0.1, y, 0.08], Qt.ShiftModifier)
    B.wait(w)
    out["line"] = B.albedo_at(w, [[-0.04, y, 0.08], [0.05, y, 0.08]]).round(2).tolist()
    # steady: the brush stays behind the cursor
    pm.steady = 40.0
    B.drag(w, [[-0.1, y, -0.12], [0.05, y, -0.12]], "steady")
    B.wait(w)
    end = B.screen(w, last("paint_stroke")["points"][-1])
    gap = B.screen(w, [0.05, y, -0.12]) - end
    out["steady_px"] = round(math.hypot(gap.x(), gap.y()), 1)
    pm.steady = 0.0
    # copies round the axis, then smudge and clone (its first click only sets the source)
    pm.copies = 4.0
    click(w, [0.1, y, 0.0])
    B.wait(w)
    out["radial"] = last("paint_stroke").get("radial")
    out["round_back"] = B.albedo_at(w, [[-0.1, 0.15, 0.0]]).round(2).tolist()
    pm.copies = 1.0
    QTest.keyClick(vp, Qt.Key_S)
    B.drag(w, [[0.0, y, 0.08], [0.0, y, 0.02]], "smudge")
    B.wait(w)
    out["smudge"] = {k: last("paint_stroke").get(k) for k in ("brush", "strength")}
    out["smudged"] = B.albedo_at(w, [[0.0, y, 0.055]]).round(2).tolist()
    box.tool_buttons["clone"].click()
    pm.strength = 1.0  # a whole copy
    n = len(sent)
    click(w, [-0.05, y, 0.08])
    out["clone_first_click_paints"] = len(sent) > n
    B.drag(w, [[-0.06, y, -0.05], [-0.04, y, -0.05]], "clone")
    B.wait(w)
    out["cloned"] = B.albedo_at(w, [[-0.05, y, -0.05]]).round(2).tolist()
    # a path: three clicks and Enter; then its middle point is dragged up
    box.tool_buttons["path"].click()
    for p in ([-0.12, y, -0.09], [0.0, y, -0.09], [0.12, y, -0.09], [0.13, y, -0.05]):
        click(w, p)
    QTest.keyClick(vp, Qt.Key_Backspace)
    out["path_points"] = len(pm.path)
    vp.repaint()
    QTest.keyClick(vp, Qt.Key_Return)
    B.wait(w)
    row = next(r for r in pm.rows if r["path_layer"])
    pm.pick_layer(row["path"])
    out["path_row"] = [row["kind"], len(pm.path_points())]
    vp.repaint()
    B.drag(w, [[0.0, y, -0.09], [0.0, y, -0.04]], "path point")
    B.wait(w)
    out["path_moved"] = [round(float(v), 2) for v in pm.path_points()[1]]
    # the layer menu: duplicate, a generator, its mask alone, everything again; a filter from the Add menu
    def layer(text):
        box._fill_layer_menu()
        next(a for a in box.layer_btn.menu().actions() if a.text() == text).trigger()
        B.wait(w)

    before = len(pm.rows)
    layer("Duplicate")
    out["duplicated"] = len(pm.rows) - before
    box._generator("dirt")
    B.wait(w)
    layer("Show Its Mask")
    out["mask_shown"] = [pm.show, not box.back_btn.isHidden()]
    box.back_btn.click()
    B.wait(w)
    out["all_shown"] = [pm.show, not box.back_btn.isHidden()]
    fm = next(a for a in box.add_btn.menu().actions() if a.menu() is not None and a.text().startswith("Filter"))
    next(a for a in fm.menu().actions() if a.text() == "Blur").trigger()
    B.wait(w)
    out["kinds"] = sorted({r["kind"] for r in pm.rows})
    out["data_layers"] = pm.data_layers
    # the node behind a layer
    f = next((r for r in pm.rows if r["kind"] == "filter"), None)
    if f is None:
        raise SystemExit(f"no filter: {out} {said} {sent[-4:]}")
    pm.pick_layer(f["path"])
    layer("Show in Node Editor")
    out["node"] = [f["node"], w.node_view.selected_nodes(), "Graph" in w.stage_open]
    menu = w.node_view.add_menu(place=False)
    out["node_menu"] = any(a.text().startswith("Paint ") for a in menu.actions())
    # the Library on Materials, with the sites stood in for
    L.search, L.picture = lambda *a, **k: SITE, lambda *a, **k: None
    L.fetch = lambda source, material, res, *a, **k: {"source": source, "id": material, "res": res}
    pm.send = lambda command, **a: sent.append((command, a))
    w.send_args = lambda command, a: sent.append((command, a))
    box.free_materials()
    d = w.library_panel

    def until(ok):
        end = time.monotonic() + 20
        while not ok() and time.monotonic() < end:
            B.app.processEvents()
            time.sleep(0.01)

    def oak():
        return next((i for i, r in enumerate(d.rows.rows) if r["ref"] == "web:polyhaven/oak"), None)

    until(lambda: oak() is not None)
    out["library"] = ["Library" in w.stage_open, d.kind, d.says.text()]
    d.grid.setCurrentIndex(d.rows.index(oak()))
    d.library_add_btn.click()
    until(lambda: last("paint_library_add") is not None)
    out["library_add"] = last("paint_library_add")
    out["cooks_on_the_mouse"] = B.cooks.callers
    w.close()
    return out


if __name__ == "__main__":
    sys.stdout.write("PAINT " + json.dumps(main()) + "\n")
