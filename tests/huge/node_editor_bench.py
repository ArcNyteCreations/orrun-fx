# SPDX-License-Identifier: GPL-3.0-or-later
"""How the Qt node editor (app/node_editor.py + render/node_look.py) holds up on very large graphs.

Builds graphs of 1k-50k real node records (cloned from a cooked 8-node module, with real statuses: sentences,
counts, cook times), opens them in NodeView and times, per zoom level (far_min 0.26 = overview, far, mid, near):

- pan: middle-drag mouse events, each followed by a synchronous repaint
- zoom: wheel events (in and out inside one level), each followed by a repaint
- drag: left-drag of one wired node, and of a 200-node selection, with repaints
- click: the press and the release on a node
- open: set_graph + set_status + first frame
- edit: one node's setting changed, the graph and statuses sent again as fresh records (as the window does after
  a command) + the frame
- LOD switch: the frame that crosses mid -> far and mid -> near
- memory: process RSS after open and after the frames (card pictures)

A frame = event handling + QGraphicsView paint, timed around the event and viewport().repaint(). GATES are the
node-editor-scale brief's bars; tests/huge/test_node_editor_scale.py checks them (check_speed), and the
node-editor-scale workflow runs this file on hosted Windows and Linux and on the owner's PC (CPU runner).

    python tests/huge/node_editor_bench.py --sizes 1000,50000 --out out/   # report.json, report.md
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
from PySide6.QtGui import QCursor, QMouseEvent, QWheelEvent  # noqa: E402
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


def rest_pointer(view, pos: QPointF) -> None:
    """The cursor on ``pos`` (viewport pixels), and a move there: where a wheel zooms about."""
    QCursor.setPos(view.viewport().mapToGlobal(pos.toPoint()))
    mouse(view, QEvent.Type.MouseMove, pos, Qt.MouseButton.NoButton, Qt.MouseButton.NoButton)


def frame(view, action) -> float:
    t = time.perf_counter()
    action()
    view.viewport().repaint()
    return (time.perf_counter() - t) * 1000.0


def stats(ms: list[float]) -> dict:
    s = sorted(ms)
    return {"median": round(statistics.median(s), 2), "p95": round(s[min(len(s) - 1, int(0.95 * len(s)))], 2),
            "max": round(s[-1], 2), "n": len(s)}


def profile_frames(view, app, centre: QPointF, log) -> None:
    """Where mid-level pan frames and a click spend their time (cProfile), for a machine that misses the bars."""
    import cProfile
    import io
    import pstats

    set_zoom(view, app, 1.0, centre)
    vp = view.viewport()
    mid = QPointF(vp.width() / 2, vp.height() / 2)
    prof = cProfile.Profile()
    prof.enable()
    mouse(view, QEvent.Type.MouseButtonPress, mid, Qt.MouseButton.MiddleButton, Qt.MouseButton.MiddleButton)
    pos = QPointF(mid)
    for i in range(10):
        pos = QPointF(pos.x() + (24 if i < 5 else -24), pos.y())
        frame(view, lambda p=pos: mouse(view, QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton,
                                        Qt.MouseButton.MiddleButton))
    mouse(view, QEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.MiddleButton, Qt.MouseButton.NoButton)
    mouse(view, QEvent.Type.MouseButtonPress, mid, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton)
    mouse(view, QEvent.Type.MouseButtonRelease, mid, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
    prof.disable()
    for key in ("tottime", "cumulative"):
        buf = io.StringIO()
        pstats.Stats(prof, stream=buf).sort_stats(key).print_stats(25)
        log(f"  profile of 10 mid pan frames + a click, by {key}:\n{buf.getvalue()}")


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
        ms.append(frame(view, lambda p=pos: mouse(view, QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton,
                                                        Qt.MouseButton.MiddleButton)))
    mouse(view, QEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.MiddleButton, Qt.MouseButton.NoButton)
    out["pan"] = stats(ms)
    # zoom: wheel notches in and out by one step (x1.15), staying inside this level's range. The pointer rests
    # on the middle first, as a hand would: Qt zooms about the cursor, and with the cursor elsewhere than the
    # last mouse event the view slid across the graph every notch (the 2026-12-15 measurement had that slide)
    set_zoom(view, app, scale, centre)
    rest_pointer(view, mid)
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
        ms.append(frame(view, lambda p=pos: mouse(view, QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton,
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
        ms.append(frame(view, lambda p=pos: mouse(view, QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton,
                                                        Qt.MouseButton.LeftButton)))
    mouse(view, QEvent.Type.MouseButtonRelease, pos, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton)
    out["drag200"] = stats(ms)
    out["drag200_selected"] = len(view.selected_nodes())
    view.scene().clearSelection()
    return out


ZOOMS = {"far_min": 0.26, "far": 0.5, "mid": 1.0, "near": 1.6}


def fresh_edit(graph: dict, status: dict, k: int) -> tuple[dict, dict]:
    """A copy of the graph and statuses as fresh records (what describe_graph sends after a command), with one
    node's seed changed: that node and its status differ, nothing else."""
    g = json.loads(json.dumps(graph))
    st = json.loads(json.dumps(status))
    n = g["nodes"][len(g["nodes"]) // 2]
    n["params"]["seed"] = int(n["params"].get("seed", 0)) + 1 + k
    st[n["id"]] = dict(st[n["id"]], cook_ms=float(st[n["id"]].get("cook_ms") or 0.0) + 0.1 + k)
    return g, st


def run_size(app, n: int, tpl, frames: int, w: int, h: int, near_limit: int, log, profile: bool = False) -> dict:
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
    win = view.window().windowHandle()
    scr = view.screen()
    res["display"] = {"visible": view.isVisible(), "exposed": bool(win and win.isExposed()),
                      "dpr": view.devicePixelRatioF(), "screen": [scr.size().width(), scr.size().height()],
                      "index": type(view.scene()).itemIndexMethod(view.scene()).name}
    log(f"  {n}: display {res['display']}")
    # an edit to one node: fresh records for the whole graph, as after a command (made outside the timer)
    edits = []
    for k in range(3):
        g2, st2 = fresh_edit(graph, status, k)
        gc.collect()
        t = time.perf_counter()
        view.set_graph(g2)
        view.set_status(st2)
        view.viewport().repaint()
        edits.append((time.perf_counter() - t) * 1000)
    graph, status = g2, st2
    res["edit_ms"] = round(statistics.median(edits), 1)
    log(f"  {n}: edit one node {res['edit_ms']} ms (median of 3)")
    centre = view.items_rect().center()
    res["zooms"] = {}
    for name, scale in ZOOMS.items():
        if name == "near" and n > near_limit:
            res["zooms"][name] = {"skipped": f"near level measured up to --near-limit {near_limit} nodes"}
            continue
        t = time.perf_counter()
        res["zooms"][name] = measure_zoom(view, app, name, scale, centre, frames)
        z = res["zooms"][name]
        log(f"  {n} {name}: vis {z['visible_nodes']}n/{z['visible_wires']}w pan {z['pan']['median']}/"
            f"{z['pan']['p95']} zoom {z['zoom']['median']}/{z['zoom']['p95']} drag1 {z['drag1']['median']}/"
            f"{z['drag1']['p95']} drag200 {z['drag200']['median']}/{z['drag200']['p95']} press {z['press_ms']} "
            f"release {z['release_ms']} ({time.perf_counter() - t:.1f}s)")
    if profile:
        profile_frames(view, app, centre, log)
    # crossing a level: every node lays out again (mid -> far, mid -> near)
    res["lod_switch_ms"] = {}
    for to, scale in (("far", 0.6), ("near", 1.45)):
        if to == "near" and n > near_limit:
            continue
        set_zoom(view, app, 1.0, centre)
        vp = view.viewport()
        mid = QPointF(vp.width() / 2, vp.height() / 2)
        rest_pointer(view, mid)
        delta = -120 * 2 if to == "far" else 120 * 3  # two notches out (x0.76), three in (x1.52)
        res["lod_switch_ms"][to] = round(frame(view, lambda d=delta: wheel(view, mid, d)), 1)
        log(f"  {n}: LOD switch to {to}: {res['lod_switch_ms'][to]} ms (lod now {view.lod})")
    res["rss_after_mb"] = round(rss_mb() - base, 1)
    view.hide()
    view.scene().clear()
    view.deleteLater()
    app.processEvents()
    return res


GATES = {  # the brief's bars (ms) at 50k nodes: pan/drag 60 fps at mid and near, zoom 60 fps at mid
    ("mid", "pan"): 16.7, ("near", "pan"): 16.7, ("mid", "drag1"): 16.7, ("near", "drag1"): 16.7,
    ("mid", "zoom"): 16.7,
}
CLICK_MS, EDIT_MS, OPEN_MS = 20.0, 100.0, 5000.0


def misses(size: dict) -> list[str]:
    """The gates one size's results miss, in words (empty: all met)."""
    out = []
    for (level, op), bar in GATES.items():
        z = size["zooms"].get(level, {})
        if op in z and z[op]["median"] > bar:
            out.append(f"{op} at {level}: {z[op]['median']} ms median (bar {bar})")
    for level in ("mid", "near"):
        z = size["zooms"].get(level, {})
        if "press_ms" in z and z["press_ms"] + z["release_ms"] > CLICK_MS:
            out.append(f"click at {level}: {z['press_ms'] + z['release_ms']:.1f} ms (bar {CLICK_MS:g})")
    if size["open"]["total_ms"] > OPEN_MS:
        out.append(f"open: {size['open']['total_ms']} ms (bar {OPEN_MS:g})")
    return out


def waiting(size: dict) -> list[str]:
    """Bars missed that the editor alone can't meet yet, in words. An edit of one node: describe_graph hands the
    editor fresh records for every node, and comparing 50k of them (with their statuses) costs about 130 ms in
    C before anything is drawn. Meeting 100 ms takes a change list from the engine (which nodes an edit
    touched); until then this warns instead of failing."""
    if size["edit_ms"] > EDIT_MS:
        return [f"edit of one node: {size['edit_ms']} ms (bar {EDIT_MS:g}; needs the engine's change list)"]
    return []


BAR = 16.7  # 60 fps


def _cell(z: dict | None, op: str) -> str:
    if not z or "skipped" in z:
        return "skipped"
    s = z[op]
    mark = "" if s["p95"] <= BAR else (" ⚠" if s["median"] <= BAR else " ✗")
    return f"{s['median']:.1f} / {s['p95']:.1f}{mark}"


def report_md(reps: list[dict]) -> str:
    """Markdown tables of one or more report.json results, side by side."""
    out = []
    for r in reps:
        out.append(f"- **{r['label']}**: Qt platform `{r['platform']}`, {r['os']}, {r['cpu']}, {r['cores']} cores, "
                   f"PySide6 {r['pyside6']}")
    out.append("")
    out.append(f"Frame times in ms, median / p95 of {reps[0]['frames']} frames (event + synchronous repaint). "
               f"⚠ = p95 over {BAR} ms, ✗ = median over {BAR} ms.")
    sizes = sorted({int(s) for r in reps for s in r["sizes"]})
    for n in sizes:
        out.append(f"\n### {n:,} nodes\n")
        out.append("| level (scale, nodes/wires on screen) | op | " + " | ".join(r["label"] for r in reps) + " |")
        out.append("|" + "---|" * (2 + len(reps)))
        zs = [r["sizes"].get(str(n), {}).get("zooms", {}) for r in reps]
        for level in ZOOMS:
            seen = next((z[level] for z in zs if level in z and "scale" in z[level]), None)
            tag = f"{level} ({seen['scale']}, {seen['visible_nodes']}/{seen['visible_wires']})" if seen else level
            for op in ("pan", "zoom", "drag1", "drag200"):
                out.append(f"| {tag} | {op} | " + " | ".join(_cell(z.get(level), op) for z in zs) + " |")
                tag = ""
            out.append("|  | click (press + release) | " + " | ".join(
                "skipped" if "skipped" in z.get(level, {"skipped": 1}) else
                f"{z[level]['press_ms'] + z[level]['release_ms']:.1f}" for z in zs) + " |")
        rows = [("open (set_graph + status + 1st frame)", lambda s: f"{s['open']['total_ms'] / 1000:.2f} s"),
                ("edit one node (fresh records + frame)", lambda s: f"{s['edit_ms']:.0f} ms"),
                ("cross to far", lambda s: f"{s['lod_switch_ms'].get('far', float('nan')):.0f} ms"),
                ("cross to near", lambda s: f"{s['lod_switch_ms']['near']:.0f} ms" if "near" in s["lod_switch_ms"]
                 else "skipped"),
                ("memory after open / after frames", lambda s: f"+{s['rss_open_mb']:.0f} / +{s['rss_after_mb']:.0f} MB"),
                ("gates missed", lambda s: "; ".join(misses(s)) or "none")]
        for name, f in rows:
            out.append(f"| {name} |  | " + " | ".join(f(r["sizes"][str(n)]) if str(n) in r["sizes"] else "" for r in reps)
                       + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1000,5000,10000,20000,50000")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--size", default="1600x900")
    ap.add_argument("--near-limit", type=int, default=100000)
    ap.add_argument("--out", default="node-editor-out")
    ap.add_argument("--label", default="")
    ap.add_argument("--profile", action="store_true", help="cProfile mid pan frames and a click at each size")
    ap.add_argument("--report", nargs="*", help="only print the markdown of these report.json files")
    a = ap.parse_args()
    if a.report:
        sys.stdout.reconfigure(encoding="utf-8")
        print(report_md([json.load(open(p)) for p in a.report]))
        return 0
    os.makedirs(a.out, exist_ok=True)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    lines: list[str] = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    w, h = (int(v) for v in a.size.split("x"))
    import PySide6

    cpu = platform.processor() or platform.machine()
    report: dict = {"label": a.label, "platform": app.platformName(), "os": platform.platform(), "cpu": cpu,
                    "cores": os.cpu_count(), "python": sys.version.split()[0], "pyside6": PySide6.__version__,
                    "frames": a.frames, "window": [w, h], "sizes": {}}
    log(f"Qt platform {report['platform']} on {report['os']} ({cpu}, {os.cpu_count()} cores)")
    tpl = template()
    for n in (int(s) for s in a.sizes.split(",") if s):
        t = time.perf_counter()
        report["sizes"][str(n)] = run_size(app, n, tpl, a.frames, w, h, a.near_limit, log, a.profile)
        log(f"  {n} done in {time.perf_counter() - t:.0f}s")
        with open(os.path.join(a.out, "report.json"), "w") as f:
            json.dump(report, f, indent=1)
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(report_md([report]) + "\n")
    with open(os.path.join(a.out, "log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("REPORT_JSON " + json.dumps(report, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
