# SPDX-License-Identifier: GPL-3.0-or-later
"""How the Qt node editor (app/node_editor.py + render/node_look.py) holds up on very large graphs.

Builds graphs of 1k-50k real node records (cloned from a cooked 8-node module, with real statuses: sentences,
counts, cook times), opens them in NodeView and times, per zoom level (far, mid, near):

- pan: middle-drag mouse events, each followed by a synchronous repaint
- zoom: wheel events (in and out inside one level), each followed by a repaint
- drag: left-drag of one wired node, and of a 200-node selection, with repaints
- open: set_graph + set_status + first frame; "edit": set_graph again (every edit rebuilds the scene today)
- LOD switch: the frame that crosses mid -> far and mid -> near (relayout of every node)
- memory: process RSS after open and after the frames (item pixmap caches)

A frame = event handling + QGraphicsView paint, timed around the event and viewport().repaint().

    python experimental/node-editor-scale/bench.py --sizes 1000,5000 --out out/
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import sys
import time
import zlib

os.environ.setdefault("ORRUNFX_NODE_CACHE", "0")

import psutil  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

PROC = psutil.Process()


def rss_mb() -> float:
    return PROC.memory_info().rss / 2**20


# -- graph ---------------------------------------------------------------------------------------------
MODULE = [  # (name, type, wired from), x column, row
    ("grid", "grid", None, 0, 0),
    ("xf", "transform_geometry", "grid", 1, 0),
    ("rand", "attribute_randomize", "xf", 2, 0),
    ("grp", "group_create", "rand", 3, 0),
    ("sph", "sphere_mesh", None, 0, 1),
    ("xf2", "transform_geometry", "sph", 1, 1),
    ("blast", "blast", "grp", 4, 0),
    ("merge", "merge_geometry", "blast", 5, 0),
]
COL, ROW = 160.0, 72.0  # graph units (editor = x2.0, x2.4): 320 x 173 editor units per slot


def template():
    """One cooked module from the real engine: node records (describe_graph) and statuses (node_status)."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    for name, typ, src, c, r in MODULE:
        e.create_node(typ, name=name, pos=[c * COL, r * ROW])
        if src:
            e.connect(src, "geometry", name, "geometry")
    e.connect("xf2", "geometry", "merge", "geometry")
    g = e.describe_graph()
    st = e.node_status()["nodes"]
    nodes = {n["id"]: n for n in g["nodes"] if n["id"] in {m[0] for m in MODULE}}
    edges = [x for x in g["edges"] if x["from"] in nodes and x["to"] in nodes]
    return nodes, edges, {k: st[k] for k in nodes}, e.describe_node_types()


def build(n: int, tpl) -> tuple[dict, dict]:
    """``n`` nodes: modules on a near-square grid of slots; each module's merge also takes the previous merge
    (a long wire every module, like a real chain of networks)."""
    nodes_t, edges_t, st_t, _ = tpl
    per = len(MODULE)
    mods = math.ceil(n / per)
    cols = max(1, round(math.sqrt(mods * 2.0)))  # modules are 6 slots wide, 2 tall: keep the graph squarish
    nodes, edges, status = [], [], {}
    for m in range(mods):
        mx, my = (m % cols) * 7 * COL, (m // cols) * 3 * ROW
        for name, _typ, _src, c, r in MODULE:
            if len(nodes) >= n:
                break
            nid = f"{name}_{m}"
            rec = json.loads(json.dumps(nodes_t[name]))
            rec["id"] = nid
            rec["title"] = nid
            rec["pos"] = [mx + c * COL, my + r * ROW]
            rec["flags"] = dict(rec.get("flags", {}), display=False)
            nodes.append(rec)
            s = dict(st_t[name])
            s["cook_ms"] = 0.4 + (zlib.crc32(nid.encode()) % 900) / 10.0
            s["key"] = f"{s.get('key')}-{m}"
            status[nid] = s
        ids = {x["id"] for x in nodes}
        for x in edges_t:
            a, b = f"{x['from']}_{m}", f"{x['to']}_{m}"
            if a in ids and b in ids:
                edges.append({**x, "from": a, "to": b})
        if m and f"merge_{m}" in ids:
            edges.append({**edges_t[0], "from": f"merge_{m - 1}", "out": "geometry", "to": f"merge_{m}",
                          "in": "geometry"})
    return {"nodes": nodes, "edges": edges, "display": None}, status


# -- events --------------------------------------------------------------------------------------------
def mouse(view, kind, pos: QPointF, button, buttons, mods=Qt.KeyboardModifier.NoModifier):
    vp = view.viewport()
    ev = QMouseEvent(kind, pos, vp.mapToGlobal(pos), button, buttons, mods)
    QApplication.sendEvent(vp, ev)


def wheel(view, pos: QPointF, delta: int):
    vp = view.viewport()
    ev = QWheelEvent(pos, vp.mapToGlobal(pos), QPoint(0, 0), QPoint(0, delta), Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(vp, ev)


def frame(view, action) -> float:
    t = time.perf_counter()
    action()
    view.viewport().repaint()
    return (time.perf_counter() - t) * 1000.0


def stats(ms: list[float]) -> dict:
    s = sorted(ms)
    return {"median": round(statistics.median(s), 2), "p95": round(s[min(len(s) - 1, int(0.95 * len(s)))], 2),
            "max": round(s[-1], 2), "n": len(s)}


def set_zoom(view, app, scale: float, centre: QPointF) -> None:
    view.resetTransform()
    view.scale(scale, scale)
    view.centerOn(centre)
    view._update_lod()
    app.processEvents()
    view.viewport().repaint()


def visible(view) -> tuple[int, int]:
    from orrunfx.app.node_editor import EdgeItem, NodeItem

    r = view.mapToScene(view.viewport().rect()).boundingRect()
    its = view.scene().items(r)
    return sum(isinstance(i, NodeItem) for i in its), sum(isinstance(i, EdgeItem) for i in its)


def measure_zoom(view, app, name: str, scale: float, centre: QPointF, frames: int) -> dict:
    set_zoom(view, app, scale, centre)
    vp = view.viewport()
    mid = QPointF(vp.width() / 2, vp.height() / 2)
    nodes_vis, edges_vis = visible(view)
    out: dict = {"scale": scale, "lod": view.lod, "visible_nodes": nodes_vis, "visible_wires": edges_vis}
    # pan: middle-drag left/right in 24 px steps (a brisk drag), the way a user pans
    mouse(view, QEvent.Type.MouseButtonPress, mid, Qt.MouseButton.MiddleButton, Qt.MouseButton.MiddleButton)
    pos, ms = QPointF(mid), []
    for i in range(frames):
        step = 24 if (i // 10) % 2 == 0 else -24
        pos = QPointF(pos.x() + step, pos.y() + step * 0.5)
        ms.append(frame(view, lambda p=QPointF(pos): mouse(view, QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton,
                                                        Qt.MouseButton.MiddleButton)))
    mouse(view, QEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.MiddleButton, Qt.MouseButton.NoButton)
    out["pan"] = stats(ms)
    # zoom: wheel notches in and out by one step (x1.15), staying inside this level's range
    set_zoom(view, app, scale, centre)
    ms = []
    for i in range(frames):
        d = 40 if i % 2 == 0 else -40  # a third of a notch: x1.047, inside the level
        ms.append(frame(view, lambda d=d: wheel(view, mid, d)))
    out["zoom"] = stats(ms)
    # drag one wired node near the middle of the view
    set_zoom(view, app, scale, centre)
    target = view.mapToScene(mid.toPoint())
    item = min(view.items_by_id.values(),
               key=lambda it: (it.sceneBoundingRect().center() - target).manhattanLength())
    view.scene().clearSelection()
    grab = view.mapFromScene(item.sceneBoundingRect().center() + QPointF(0, -item.lay.h / 2 + 8))  # the header
    grab = QPointF(grab)
    t = time.perf_counter()
    mouse(view, QEvent.Type.MouseButtonPress, grab, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
    out["press_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
    pos, ms = QPointF(grab), []
    for i in range(frames):
        step = 6 if (i // 10) % 2 == 0 else -6
        pos = QPointF(pos.x() + step, pos.y() + step)
        ms.append(frame(view, lambda p=QPointF(pos): mouse(view, QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton,
                                                        Qt.MouseButton.LeftButton)))
    t = time.perf_counter()
    mouse(view, QEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
    out["release_ms"] = round((time.perf_counter() - t) * 1000.0, 2)
    out["drag1"] = stats(ms)
    out["drag1_moved"] = bool((item.sceneBoundingRect().center() - target).manhattanLength() > 0)
    # drag a 200-node selection (a box-selected branch): select near the middle, drag one of them
    set_zoom(view, app, scale, centre)
    near = sorted(view.items_by_id.values(), key=lambda it: (it.sceneBoundingRect().center() - target).manhattanLength())
    view._syncing = True
    for it in near[:200]:
        it.setSelected(True)
    view._syncing = False
    item = near[0]
    grab = QPointF(view.mapFromScene(item.sceneBoundingRect().center() + QPointF(0, -item.lay.h / 2 + 8)))
    mouse(view, QEvent.Type.MouseButtonPress, grab, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
          )  # pressing a selected node keeps the selection (Qt)
    out["drag200_pressed_selected"] = len(view.selected_nodes())
    pos, ms = QPointF(grab), []
    for i in range(frames):
        step = 6 if (i // 10) % 2 == 0 else -6
        pos = QPointF(pos.x() + step, pos.y() + step)
        ms.append(frame(view, lambda p=QPointF(pos): mouse(view, QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton,
                                                        Qt.MouseButton.LeftButton)))
    mouse(view, QEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
    out["drag200"] = stats(ms)
    out["drag200_selected"] = len(view.selected_nodes())
    view.scene().clearSelection()
    return out


ZOOMS = {"far_min": 0.26, "far": 0.5, "mid": 1.0, "near": 1.6}


def run_size(app, n: int, tpl, frames: int, w: int, h: int, near_limit: int, log) -> dict:
    from orrunfx.app.node_editor import NodeView

    gc.collect()
    graph, status = build(n, tpl)
    res: dict = {"nodes": len(graph["nodes"]), "wires": len(graph["edges"])}
    base = rss_mb()
    view = NodeView()
    view.node_types = tpl[3]
    view.resize(w, h)
    view.show()
    app.processEvents()
    view.user_view = True  # measured views are placed by the bench, not re-framed by set_graph
    t = time.perf_counter()
    view.set_graph(graph)
    t1 = time.perf_counter()
    view.set_status(status)
    t2 = time.perf_counter()
    app.processEvents()
    view.viewport().repaint()
    t3 = time.perf_counter()
    res["open"] = {"set_graph_ms": round((t1 - t) * 1000), "set_status_ms": round((t2 - t1) * 1000),
                   "first_frame_ms": round((t3 - t2) * 1000), "total_ms": round((t3 - t) * 1000)}
    res["rss_open_mb"] = round(rss_mb() - base, 1)
    res["viewport"] = [view.viewport().width(), view.viewport().height()]
    log(f"  {n}: open {res['open']}  rss +{res['rss_open_mb']} MB  viewport {res['viewport']}")
    # an edit: today every graph change rebuilds the whole scene
    t = time.perf_counter()
    view.set_graph(graph)
    view.set_status(status)
    view.viewport().repaint()
    res["edit_rebuild_ms"] = round((time.perf_counter() - t) * 1000)
    log(f"  {n}: edit rebuild {res['edit_rebuild_ms']} ms")
    centre = view.scene().itemsBoundingRect().center()
    res["zooms"] = {}
    for name, scale in ZOOMS.items():
        if name == "near" and n > near_limit:
            res["zooms"][name] = {"skipped": f"near level lays out with an O(N^2) neighbour scan (_fit_near); "
                                             f"measured up to {near_limit} nodes, see fit_near"}
            continue
        t = time.perf_counter()
        res["zooms"][name] = measure_zoom(view, app, name, scale, centre, frames)
        z = res["zooms"][name]
        log(f"  {n} {name}: vis {z['visible_nodes']}n/{z['visible_wires']}w pan {z['pan']['median']}/"
            f"{z['pan']['p95']} zoom {z['zoom']['median']}/{z['zoom']['p95']} drag1 {z['drag1']['median']}/"
            f"{z['drag1']['p95']} drag200 {z['drag200']['median']}/{z['drag200']['p95']} press {z['press_ms']} "
            f"release {z['release_ms']} ({time.perf_counter() - t:.1f}s)")
    # crossing a level: every node lays out again (mid -> far, mid -> near)
    res["lod_switch_ms"] = {}
    for to, scale in (("far", 0.6), ("near", 1.45)):
        if to == "near" and n > near_limit:
            continue
        set_zoom(view, app, 1.0, centre)
        vp = view.viewport()
        mid = QPointF(vp.width() / 2, vp.height() / 2)
        delta = -120 * 2 if to == "far" else 120 * 3  # two notches out (x0.76), three in (x1.52)
        res["lod_switch_ms"][to] = round(frame(view, lambda d=delta: wheel(view, mid, d)), 1)
        log(f"  {n}: LOD switch to {to}: {res['lod_switch_ms'][to]} ms (lod now {view.lod})")
    res["rss_after_mb"] = round(rss_mb() - base, 1)
    view.hide()
    view.scene().clear()
    view.deleteLater()
    app.processEvents()
    return res


def fit_near_cost(app, tpl, sizes: list[int], log) -> dict:
    """Time NodeView._fit_near (the near level's neighbour scan) alone at growing sizes."""
    from orrunfx.app.node_editor import NodeView

    out = {}
    for n in sizes:
        graph, status = build(n, tpl)
        view = NodeView()
        view.node_types = tpl[3]
        view.resize(800, 600)
        view.user_view = True
        view.set_graph(graph)
        view.set_status(status)
        view.lod = "near"
        t = time.perf_counter()
        view._fit_near()
        out[str(n)] = round((time.perf_counter() - t) * 1000)
        log(f"  _fit_near at {n}: {out[str(n)]} ms")
        view.scene().clear()
        view.deleteLater()
        app.processEvents()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1000,5000,10000,20000,50000")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--size", default="1600x900")
    ap.add_argument("--near-limit", type=int, default=5000)
    ap.add_argument("--fit-near", default="500,1000,2000,4000")
    ap.add_argument("--out", default="node-editor-out")
    ap.add_argument("--label", default="")
    ap.add_argument("--fixes", default="", help="comma list from fixes.py (grid,bounds,fit_near,press) or all")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    lines: list[str] = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    w, h = (int(v) for v in a.size.split("x"))
    fixes: set[str] = set()
    if a.fixes:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import fixes as F

        fixes = F.ALL if a.fixes == "all" else set(a.fixes.split(","))
        F.apply(fixes)
    import PySide6

    cpu = platform.processor() or platform.machine()
    report: dict = {"label": a.label, "platform": app.platformName(), "os": platform.platform(), "cpu": cpu,
                    "cores": os.cpu_count(), "python": sys.version.split()[0], "pyside6": PySide6.__version__,
                    "frames": a.frames, "window": [w, h], "fixes": sorted(fixes), "sizes": {}}
    log(f"Qt platform {report['platform']} on {report['os']} ({cpu}, {os.cpu_count()} cores)")
    tpl = template()
    for n in (int(s) for s in a.sizes.split(",") if s):
        t = time.perf_counter()
        report["sizes"][str(n)] = run_size(app, n, tpl, a.frames, w, h, a.near_limit, log)
        log(f"  {n} done in {time.perf_counter() - t:.0f}s")
        with open(os.path.join(a.out, "report.json"), "w") as f:
            json.dump(report, f, indent=1)
    if a.fit_near:
        report["fit_near_ms"] = fit_near_cost(app, tpl, [int(s) for s in a.fit_near.split(",")], log)
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(a.out, "log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("REPORT_JSON " + json.dumps(report, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
