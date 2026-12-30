# SPDX-License-Identifier: GPL-3.0-or-later
"""UI stress tests: seeded random sequences of real user actions against the whole window.

Each run drives the app the way a hurried user would (clicks, drags, keys, undo
bursts, node edits, resizing, workspace switches) and fails on any exception
raised inside Qt, any worker error, or any broken invariant between the engine,
the node editor, the outliner and the viewport. Seeds are fixed so a failure
reproduces; set ORRUNFX_STRESS_SEEDS / ORRUNFX_STRESS_STEPS for longer runs.
"""

from __future__ import annotations

import importlib.util
import os
import random
import sys
import tempfile
import time
import numpy as np
import traceback
import warnings
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_NO_UPDATE_CHECK", "1")  # Help > Check for Updates answers without asking GitHub
os.environ.setdefault("ORRUNFX_LIVESIM_STACKS", "240")  # a sim process stuck on one request logs where it is
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QComboBox, QDockWidget, QDoubleSpinBox, QMenu, QPushButton, QSlider, QToolButton)  # fmt: skip

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.joint_tree import JointTree  # noqa: E402
from orrunfx.app.main_window import WORKSPACE_DOCKS, MainWindow  # noqa: E402
from orrunfx.app.stage.window import VERBS as STAGE_VERBS  # noqa: E402
from orrunfx.core import nodegraph as G  # noqa: E402
from orrunfx.hair.nodes import BRUSHES

TEST_BODY = Path(__file__).parents[1] / "data" / "insideout" / "TestBody"  # a real InsideOut package
HAVE_USD = importlib.util.find_spec("pxr") is not None
SEEDS = [int(s) for s in os.environ.get("ORRUNFX_STRESS_SEEDS", "1,2,3").split(",")]
STEPS = int(os.environ.get("ORRUNFX_STRESS_STEPS", "120"))
SESSION_S = 2400.0  # a session starts no new steps after this: a few build scenes that take a graphics card
PRESET_OPTS = dict(spacing=0.1)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class Errors:
    """Collects exceptions that Qt slots raise (PySide6 hands them to sys.excepthook) and worker failures."""

    def __init__(self):
        self.items: list[str] = []

    def hook(self, kind, value, tb):
        self.items.append("".join(traceback.format_exception(kind, value, tb)))


@pytest.fixture
def errors():
    e = Errors()
    old = sys.excepthook
    sys.excepthook = e.hook
    yield e
    sys.excepthook = old


def pump(app, seconds=0.0):
    end = time.time() + seconds
    while True:
        app.processEvents()
        if time.time() >= end:
            break
        time.sleep(0.005)


def settle(app, w, timeout=1200, cancel_cooks=True):
    # A hang detector, not a speed limit: ``timeout`` runs from the last thing that got done. Seeds share 4 CPUs on a
    # CI runner without a graphics card, where the 200 commands a session leaves behind take longer than any one
    # limit (2026-12-25), and one snow solver compiled for over 600 s on a slow Windows machine
    # (2026-12-29). A real hang still fails here, and says what the window was waiting for.
    # ``cancel_cooks``: a cook gets one frame, then is cancelled as with Esc. An edit with the playhead at frame 46 cooks
    # 46 frames again, each up to two minutes there, and every one counts as progress: 70 minutes in all (2026-12-27).
    # "Effect Where Things Hit" plays the whole shot in one command: its frames count too, and it is cancelled the same way
    # (without a graphics card, 72 frames of fire took over 600 s with nothing said, 2026-12-29).
    looked: list[int] = []

    def at(name, done, *_):
        if name in ("effect_at_hits", "find_hits"):
            looked.append(done)
            if cancel_cooks and done > 0:
                w.worker.stop_command(name)

    w.worker.at.connect(at)
    try:
        _settle(app, w, timeout, cancel_cooks, looked)
    finally:
        w.worker.at.disconnect(at)
    pump(app)


def _settle(app, w, timeout, cancel_cooks, looked):
    end, last = time.time() + timeout, None
    while w.busy or w.pending:
        live = getattr(w.worker, "live", None)
        now = (w.pending, getattr(w, "_work", None), w.log.count(), live.frame if live is not None else None, len(looked))
        if now != last:
            end, last = time.time() + timeout, now
        if time.time() >= end:
            activity = [w.log.item(i).text() for i in range(max(0, w.log.count() - 15), w.log.count())]
            import faulthandler
            import sys

            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)  # where the worker thread is stuck
            live = getattr(w.worker, "live", None)  # and the sim process, when the worker waits on it
            if live is not None:
                print(f"sim process (alive {live.alive}, frame {live.frame}), last output:\n{live.log}", file=sys.stderr)
            pytest.fail(f"the window got nothing done for {timeout} s: {w.pending} command(s) still unanswered; "
                        f"working on {getattr(w, '_work', None)!r}; cooking {w.cooking!r}\nactivity: {activity}")
        if cancel_cooks and w.cooking is not None and w.last_cooked > 0:
            w.cancel_cook()
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def _no_sites(monkeypatch):
    """The Library asks Poly Haven and ambientCG when Materials opens; stress runs never do."""
    from orrunfx.library import sources

    monkeypatch.setattr(sources, "web", lambda words, limit: ([], {}))


@pytest.fixture(autouse=True)
def _small_lands(monkeypatch):
    """A landform is worked out and built coarsely: software drawing is slow."""
    from orrunfx.core import terrain_commands as TC
    from orrunfx.terrain import presets as TP

    monkeypatch.setattr(TC, "ACROSS", 128)
    for k, p in list(TP.PRESETS.items()):
        world = p["world"]
        monkeypatch.setitem(TP.PRESETS, k, {**p, "world": {**world, "size": 97, "cell": world["cell"] * world["size"] / 97}})


@pytest.fixture(autouse=True)
def _coarse_water(monkeypatch):
    """The sim process gets water of 5 cm cells at the finest. A small tap brings its own 7.5 mm cells to a whole tank:
    2.3 million particles, and without a graphics card one frame of them takes five minutes and more, so a run that met
    both got nothing done in ``settle``'s time (2026-12-25). What the window shows and edits stays as it is.

    Its frames are a quarter as long too: water with sand and metal sheets in one scene took over 20 minutes for one
    frame there (seeds 48901, 48908, 49221, 2026-12-30), all of it small steps, and still did with 3 cm cells.
    With 5 cm cells a piece flying at hundreds of m/s still made 500 of them a frame, the default of Max Substeps
    (seed 49409, the same day), so here a frame has at most 40."""
    from orrunfx.core.livesim import SimProcess

    send = SimProcess._request

    def coarse(b: dict) -> dict:
        return {**b, "cell": max(b.get("cell") or 0.05, 0.05), "most_steps": min(b.get("most_steps") or 40, 40),
                "least_steps": min(b.get("least_steps") or 0, 40)}

    def request(self, msg):
        if msg[0] == "load" and msg[1]:
            d = dict(msg[1])
            if st := d.get("settings"):
                d["settings"] = {**st, "fps": max(st["fps"], min(4.0 * st["fps"], 240.0))}
            d["liquid_bodies"] = [coarse(b) for b in d.get("liquid_bodies") or []]
            if graph := d.get("graph"):
                d["graph"] = {**graph, "nodes": {n: {**v, "params": coarse(v["params"])} if v["type"] == "liquid_body" else v
                                                 for n, v in graph["nodes"].items()}}
            msg = (msg[0], d, *msg[2:])
        return send(self, msg)

    monkeypatch.setattr(SimProcess, "_request", request)


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_PATTERNS", str(tmp_path / "patterns"))  # what it keeps stays out of the user's own patterns
    w = MainWindow(end_frame=24)
    w.resize(1400, 900)
    w.show()
    w.failures = []
    w.worker.failed.connect(w.failures.append)
    w.load_preset("fluid_tank_gate", **PRESET_OPTS)
    settle(app, w)
    yield w
    w.stop()
    w.cancel_cook()
    w.close()
    pump(app, 0.05)


# -- actions ---------------------------------------------------------------------------------------
def rand_point(r, widget):
    return QPoint(r.randrange(2, max(3, widget.width() - 2)), r.randrange(2, max(3, widget.height() - 2)))


def a_click_viewport(r, w):
    w.set_tool(r.choice(["select", "select", "move", "add"]))
    QTest.mouseClick(w.viewport, Qt.LeftButton, pos=rand_point(r, w.viewport))


def a_drag_viewport(r, w):
    w.set_tool(r.choice(["select", "move"]))
    button = r.choice([Qt.LeftButton, Qt.MiddleButton, Qt.RightButton])
    a, b = rand_point(r, w.viewport), rand_point(r, w.viewport)
    QTest.mousePress(w.viewport, button, pos=a)
    for t in (0.25, 0.5, 0.75, 1.0):
        QTest.mouseMove(w.viewport, a + (b - a) * t)
    QTest.mouseRelease(w.viewport, button, pos=b)


def a_wheel(r, w):
    target = r.choice([w.viewport, w.node_view.viewport()])
    w_ev = QTest  # noqa: F841  (wheel via the widget API keeps it platform-independent)
    if target is w.viewport and hasattr(w.viewport, "camera"):
        w.viewport.camera.distance *= r.choice([0.8, 1.25])
        w.viewport.update()
    elif r.random() < 0.5:
        w.node_view.scale(*(r.choice([0.8, 1.25]),) * 2)
    else:  # real notches through wheelEvent: scaled card pictures, the settle timer, overview blocks far out
        vp = w.node_view.viewport()
        at = QPointF(r.uniform(0, vp.width()), r.uniform(0, vp.height()))
        for _ in range(r.randint(1, 8)):
            ev = QWheelEvent(at, vp.mapToGlobal(at), QPoint(0, 0), QPoint(0, r.choice([-240, -120, 120, 240])),
                             Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
            QApplication.sendEvent(vp, ev)


def a_key(r, w):
    key, mod = r.choice([
        (Qt.Key_W, Qt.NoModifier), (Qt.Key_G, Qt.NoModifier), (Qt.Key_X, Qt.NoModifier),
        (Qt.Key_Delete, Qt.NoModifier), (Qt.Key_Escape, Qt.NoModifier), (Qt.Key_Space, Qt.NoModifier),
        (Qt.Key_Right, Qt.NoModifier), (Qt.Key_Left, Qt.NoModifier), (Qt.Key_Home, Qt.NoModifier),
        (Qt.Key_M, Qt.NoModifier), (Qt.Key_Z, Qt.ControlModifier), (Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier),
        (Qt.Key_L, Qt.NoModifier),
    ])  # fmt: skip
    target = r.choice([w, w.viewport, w.node_view])
    target.setFocus()
    QTest.keyClick(target, key, mod)


def a_undo_burst(r, w):
    for _ in range(r.randint(2, 8)):
        (w.undo if r.random() < 0.6 else w.redo)()


def a_select(r, w):
    names = w.engine.scene.object_names()
    if names and r.random() < 0.8:
        w.select(r.choice(names))
    else:
        w.deselect()


def a_edit_param(r, w):
    names = w.engine.scene.object_names()
    if not names:
        return
    name = r.choice(names)
    w.select(name)
    from orrunfx.core import params as P
    from orrunfx.core.commands import CommandError

    try:  # the test's own read can race the worker; the window's must not
        obj = w.engine.get_object(name)
    except CommandError:
        return

    keys = [k for k in obj if P.spec(obj["kind"], k)]
    if not keys:  # an imported character has no scrubbable params yet (its panel still opens)
        return
    key = r.choice(keys)
    spec = P.spec(obj["kind"], key)
    if spec.choices:  # a drop-down: a listed pick, or now and then one that must be refused
        w._edit(name, key, None, r.choice(spec.choices) if r.random() < 0.9 else "teapot")
        return
    if spec.text:  # a name to ride on: a real box, nothing, or one that must be refused
        w._edit(name, key, None, r.choice([*(b.name for b in w.engine.scene.rigid_boxes), "", "ghost"]))
        return
    value = r.uniform(spec.soft_min, spec.soft_max)
    if r.random() < 0.1:
        value = spec.max * 10 if spec.max != float("inf") else 1e9  # past the limit: must be refused, not crash
    if spec.text:
        value = r.choice(["all", "none", "left,top", "middle"]) if obj["kind"] == "metal_sheet" else str(value)
    w._edit(name, key, r.choice("xyz"[: len(obj[key] or "xyz")]) if spec.vector else None, value)


def a_add_node(r, w):
    t = r.choice(list(G.NODE_TYPES))
    w.add_node(t, [r.uniform(-100, 600), r.uniform(-100, 400)])


def a_wire(r, w):
    """Wire a random output to a random input of the same type, the way a drag in the editor would."""
    g = G.Graph(w.engine.scene.graph)
    outs = [(k, s) for k in g.nodes for s in g.type_of(k).outputs]
    ins = [(k, s) for k in g.nodes for s in g.type_of(k).inputs]
    if not outs or not ins:
        return
    k1, s1 = r.choice(outs)
    match = [(k, s) for k, s in ins if s.type == s1.type and k != k1]
    if match:
        k2, s2 = r.choice(match)
        w.add_link(k1, s1.name, k2, s2.name)


def a_delete_in_editor(r, w):
    view = w.node_view
    choice = r.random()
    if choice < 0.5 and view.edges:
        view.select_node(None)
        r.choice(view.edges).setSelected(True)
    elif view.items_by_id:
        k = r.choice(list(view.items_by_id))
        view.select_node(k)
        w._on_graph_node(k)
    w.delete_selected()


def a_drag_node(r, w):
    view = w.node_view
    if not view.items_by_id:
        return
    item = r.choice(list(view.items_by_id.values()))
    start = view.mapFromScene(item.pos() + QPointF(40, 8))
    end = start + QPoint(r.randint(-80, 80), r.randint(-60, 60))
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)


def a_drag_socket(r, w):
    """Drag from a random socket to a random point: exercises wire drawing, refusals and drops on nothing."""
    view = w.node_view
    if not view.items_by_id:
        return
    item = r.choice(list(view.items_by_id.values()))
    # the sockets the card draws: a zone's pairing socket is drawn as the zone region, not as a socket (N4)
    names = [(n, False) for n in item.lay.outputs] + [(n, True) for n in item.lay.inputs]
    if not names:
        return
    name, is_input = r.choice(names)
    start = view.mapFromScene(item.socket_pos(name, is_input))
    end = rand_point(r, view.viewport())
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)


def a_node_param(r, w):
    nodes = [k for k, n in w.engine.scene.graph["nodes"].items() if G.NODE_TYPES[n["type"]].params]
    if not nodes:
        return
    k = r.choice(nodes)
    node = w.engine.scene.graph["nodes"].get(k)
    if node is None:
        return
    t = G.NODE_TYPES[node["type"]]
    key = r.choice(list(t.params))
    spec = t.params[key]
    if spec.choices:
        value = r.choice(spec.choices)
    elif spec.text:  # names, groups, patterns: good ones and ones the node must refuse with a message
        value = r.choice(["", "pscale", "density", "heavy", "0-9", "!heavy", "0-99:2", "bad name", "P", "v", "*"])
    elif spec.toggle:
        value = r.random() < 0.5
    else:
        value = r.uniform(spec.soft_min, spec.soft_max)
    w.node_view.select_node(k)
    w._on_graph_node(k)
    w._edit("__node__:" + k, key, r.choice("xyz") if spec.vector else None, value)


def a_spreadsheet(r, w):
    """Look at nodes in the Spreadsheet: pick a node, switch element tabs, type group filters, pin, scroll."""
    sh = w.spreadsheet
    op = r.choice(["node", "class", "group", "pin", "scroll", "show"])
    if op == "node" and w.node_view.items_by_id:
        k = r.choice(list(w.node_view.items_by_id))
        w.node_view.select_node(k)
        w._on_graph_node(k)
    elif op == "class":
        sh.tabs[r.choice(list(sh.tabs))].click()
    elif op == "group":
        sh.set_group(r.choice(["", "heavy", "!heavy", "0-9", "0-99:3", "nope", "bad name", "5-2"]))
    elif op == "pin":
        sh.pin_btn.click()
    elif op == "scroll":
        sh.table.verticalScrollBar().setValue(r.randint(0, max(0, sh.table.verticalScrollBar().maximum())))
    else:
        w.spreadsheet_dock.show()
        w.spreadsheet_dock.raise_()


def a_geometry_chain(r, w):
    """Build a small geometry network (grid -> scatter -> attributes -> copy to points) as a user would."""
    nodes = w.engine.scene.graph["nodes"]
    src = r.choice([k for k, n in nodes.items() if n["type"] in ("grid", "sphere_mesh", "box_mesh")] or [None])
    if src is None:
        w.add_node(r.choice(["grid", "sphere_mesh", "box_mesh"]), [r.uniform(-100, 300), r.uniform(-100, 300)])
        return
    t = r.choice(["scatter", "attribute_randomize", "attribute_create", "group_create", "blast",
                  "transform_geometry", "attribute_promote", "copy_to_points"])
    w.add_node(t, [r.uniform(-100, 300), r.uniform(-100, 300)])


def a_animate(r, w):
    """Key, unkey, add expressions (good and bad), drag keys in Curves, and scrub, as an animator would."""
    nodes = [k for k, n in w.engine.scene.graph["nodes"].items()
             if any(not (s.choices or s.text or s.toggle) for s in G.NODE_TYPES[n["type"]].params.values())]
    if not nodes:
        return
    k = r.choice(nodes)
    node = w.engine.scene.graph["nodes"].get(k)
    if node is None:
        return
    t = G.NODE_TYPES[node["type"]]
    key, spec = r.choice([(n, s) for n, s in t.params.items() if not (s.choices or s.text or s.toggle)])
    chan = f"{key}.{r.choice('xyz')}" if spec.vector else key
    op = r.choice(["toggle", "toggle", "edit", "expr", "bad_expr", "clear", "curves", "scrub", "menu"])
    if op == "toggle":
        w.toggle_key(k, chan)
    elif op == "edit":
        w.go_to(r.randint(0, 48))
        w._anim_edit("set_keyframe", k, chan, frame=float(w.slider.value()), value=r.uniform(spec.soft_min, spec.soft_max))
    elif op == "expr":
        w.edit_expression(k, chan, r.choice(["value", "value + sin(F) * 0.01", "value * 1.0", "F * 0", "value"]))
    elif op == "bad_expr":
        w.edit_expression(k, chan, r.choice(["nope", "1/0", "ch(\"missing.x\")", "value +", "__import__('os')"]))
    elif op == "clear":
        w._anim_edit("clear_animation", k, chan)
    elif op == "curves":
        w._on_graph_node(k)
        ed = w.curves
        for c, data in list(ed.channels.items()):
            if data.get("keys"):
                keys = [list(x) for x in data["keys"]]
                i = r.randrange(len(keys))
                keys[i][1] = r.uniform(spec.soft_min, spec.soft_max)
                ed.keysEdited.emit(k, c, keys)
                break
    elif op == "scrub":
        w.go_to(r.randint(0, 48))
    else:
        w.anim_menu(k, chan)


def a_timeline(r, w):
    op = r.choice(["scrub", "step", "prev", "start", "end", "play", "range", "marker", "cook"])
    if op == "scrub":
        w.slider.setValue(r.randint(0, w.slider.maximum()))
    elif op == "step":
        w.step()
    elif op == "prev":
        w.prev_frame()
    elif op == "start":
        w.jump_start()
    elif op == "end":
        w.jump_end()
    elif op == "play":
        w.toggle_play()
    elif op == "range":
        a = r.randint(0, w.slider.maximum())
        w.set_play_range(a, r.randint(a, w.slider.maximum()))
    elif op == "marker":
        w.add_marker()
    else:
        w.cook_to(r.randint(0, 12))


_PROP: list = []


def _test_prop() -> Path:
    """A small textured glTF (orrunfx_gltf), written once per run into a temporary folder."""
    if not _PROP:
        from orrunfx_gltf import write_prop

        _PROP.append(write_prop(Path(tempfile.mkdtemp(prefix="monkey-prop-"))))
    return _PROP[0]


_SCAN: list = []


def _test_scan() -> Path:
    """A small OBJ scan (orrunfx_gltf.write_scan), written once per run; its fit uses the coarse skin grid."""
    if not _SCAN:
        from orrunfx_gltf import write_scan

        from orrunfx.character import scan_skin

        os.environ["ORRUNFX_SCAN_SKIN_GRID"] = "coarse"
        scan_skin.COARSE = True  # the flag is read at import, and the module is usually loaded by now
        _SCAN.append(write_scan(Path(tempfile.mkdtemp(prefix="monkey-scan-"))))
    return _SCAN[0]


_SCENE_FILE: list = []


def _test_scene_file() -> Path:
    """A small glTF with a box that slides past a camera."""
    if not _SCENE_FILE:
        import numpy as np

        from orrunfx.interchange import write
        from orrunfx.interchange.model import Camera, Doc, Mesh, Node

        move = np.repeat(np.eye(4)[None], 4, 0)
        move[:, 0, 3] = np.arange(4) * 0.1
        p = np.array([[x, y, z] for x in (0, 0.2) for y in (0, 0.2) for z in (0, 0.2)], float)
        faces = np.array([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
        back = np.eye(4)
        back[2, 3] = 3.0
        out = Path(tempfile.mkdtemp(prefix="monkey-scene-")) / "slide.glb"
        write(Doc([Node("slider", -1, move, Mesh(p, np.full(6, 4), faces)), Node("cam", -1, back, Camera(35.0))],
                  frames=np.arange(4.0), fps=24.0), out)
        _SCENE_FILE.append(out)
    return _SCENE_FILE[0]


def objects_by_keys(r, w):
    """While an object follows the mouse: axes, digits, arrows, another of G R S; then keep it or put it back."""
    for _ in range(r.randint(0, 4)):
        if w.ops.moving:
            QTest.keyClick(w.viewport, r.choice([Qt.Key_X, Qt.Key_Y, Qt.Key_Z, Qt.Key_1, Qt.Key_2, Qt.Key_Minus, Qt.Key_Period, Qt.Key_Backspace,
                                                 Qt.Key_Up, Qt.Key_Left, Qt.Key_G, Qt.Key_R, Qt.Key_S]))
    if w.ops.moving:
        w.ops.finish() if r.random() < 0.6 else w.ops.cancel()
    assert not w.ops.moving


def _right_click(w, r) -> None:
    """The menu of whatever is under a place in the view, opened and closed again."""
    v = w.viewport
    at = QPointF(r.uniform(0, v.width()), r.uniform(0, v.height()))
    v.follow(at)
    w.menus.view(at)
    m = QApplication.activePopupWidget()
    if m is not None:
        m.close()


def _areas(w, r) -> None:
    """One step on the split areas."""
    c, lay = w.stage.split, w.area_layouts
    ids = [n.id for n in c.areas.leaves()]
    i = r.choice(ids)
    r.choice([lambda: c.split(i, r.choice("xy"), r.random(), r.random() < 0.5), lambda: c.close(i),
              lambda: c.swap(i, r.choice(ids)), lambda: c.show(i, r.choice(["view", *c.kinds()])), lay.fill, lay.toggle_quad,
              lay.reset, w.act_ortho.trigger, lambda: w.set_view(r.choice(["front", "side", "top"])), lambda: w.viewport.activate(i), lambda: c.resize("", r.uniform(0, 1500)),
              lambda: c.kind_menu(i), lambda: c.view_menu(i) if i in c.heads else None,
              lambda: _type_picker(w), lambda: _preferences(w, r)])()


def _type_picker(w) -> None:
    """The button that says what the area shows, and its menu."""
    w.stage.kind_btn.click()
    m = QApplication.activePopupWidget()
    if m is not None:
        m.close()


def _preferences(w, r) -> None:
    """Preferences from the Edit menu: another section, a search, and sometimes shut."""
    from orrunfx.app.prefs import SECTIONS

    w.act_preferences.trigger()
    p = w.preferences
    p.open_section(r.choice(SECTIONS))
    p.finder.setText(r.choice(["", "smooth", "ctrl", "no such thing"]))
    if r.random() < 0.7:
        p.close()


def a_window(r, w):
    op = r.choice(["resize", "workspace", "workspace_key", "character", "view", "display", "maximize",
                   "maximize_dock", "pin", "palette", "dock", "repeatable", "components", "updates", "shading",
                   "view_mode_options", "create", "start", "menus", "shelf",
                   "wedge", "save", "solid", "groom", "shader_check", "field_physical", "field_hardware", "field_collider", "field_pick",
                   "stage", "bake", "grab", "shape", "shape", "tab_menu", "export", "prop", "scan", "scene_file"])
    if op == "grab":  # G: the selection follows the mouse; a click places it, Esc puts it back
        w.grab_selected()
        objects_by_keys(r, w)
    elif op == "shape":  # Add > Shape, then G, R or S on it, a copy, a key, another name, its two eyes
        if len(w.engine.list_objects()["objects"]) < 6:
            w.add_shape(r.choice([s[0] for s in w.SHAPES]))
        for _ in range(r.randint(1, 3)):
            do = r.choice(["turn", "scale", "move", "copy", "key", "rename", "view", "render", "pick", "delete", "join"])
            got = w.ops.current()
            if do in ("turn", "scale", "move"):
                w.ops.start(do)
                objects_by_keys(r, w)
            elif do == "copy" and len(w.engine.list_objects()["objects"]) < 8:
                w.ops.duplicate()
            elif do == "key":
                w.ops.key(r.choice(["all", "location", "rotation", "scale"]))
            elif do == "rename" and got:
                w.ops.rename(got[0], r.choice(["Leg", "Leg", "  ", "a very long name " * 6]))
            elif do in ("view", "render") and got and got[1]:
                w.ops.show(got[0], **{do: r.random() < 0.5})
            elif do == "pick" and w._shape_items():
                w.outliner.setCurrentItem(r.choice(list(w._shape_items().values())))
            elif do == "delete" and r.random() < 0.3:
                w.delete_selected()
            elif do == "join":  # Ctrl+J, with one picked too: it says what it needs
                w.ops.set_picked(r.sample(w.ops.seen(), min(len(w.ops.seen()), r.randint(1, 3))))
                w.ops.join()
    elif op == "tab_menu" and r.random() < 0.4:  # the Graph's title row: Add (its menu, closed again), Group
        if r.random() < 0.5:
            w.graph_group_btn.click()
        else:
            w.graph_add_btn.click()
            if (m := QApplication.activePopupWidget()) is not None:
                m.close()
    elif op == "tab_menu":  # the Graph's Tab menu: type to filter, Enter adds the first match
        m = w.node_view.add_menu()
        m.search.setText(r.choice(["rigid", "box", "sol", "zzz", ""]))
        if r.random() < 0.3:
            m.search.returnPressed.emit()
        m.deleteLater()
    elif op == "export":  # File > Export: refresh the greyed reasons, try one (a refused one says why)
        from orrunfx.app import export as EX

        EX.refresh(w)
        kind = r.choice(list(EX.KINDS))
        EX.export(w, kind, str(Path(tempfile.gettempdir()) / f"monkey_{EX.KINDS[kind][1]}"))
        if w.selected_node and r.random() < 0.3:  # a solver's Lens: click what it simulates to select it
            from PySide6.QtWidgets import QPushButton

            rows = [b for b in w.params.findChildren(QPushButton) if "  ·  " in b.text()]
            if rows:
                r.choice(rows).click()
    elif op == "bake":  # Bake (a separate process); short, so the run stays quick; a second press is refused
        w.bake(end=r.randint(1, 3))
        if r.random() < 0.3:
            w.bake_btn.click()
    elif op == "resize":
        w.resize(r.randint(640, 1800), r.randint(480, 1100))
    elif op == "workspace":
        w.set_workspace(r.choice(list(WORKSPACE_DOCKS)))
    elif op == "workspace_key":  # Ctrl+PgUp / Ctrl+PgDn / Ctrl+1..6
        w.setFocus()
        QTest.keyClick(w, r.choice([Qt.Key_PageUp, Qt.Key_PageDown, Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_6]),
                       Qt.ControlModifier)
    elif op == "start":  # the start screen: open it, then pick something or close it
        from orrunfx.app.start_screen import Check

        scr = w.show_start_screen(checks=[Check("ok", "GPU: test")])
        pick = r.choice(["esc", "outside", "focus", "preset"])
        if pick == "esc":
            QTest.keyClick(scr, Qt.Key_Escape)
        elif pick == "outside":
            QTest.mouseClick(scr, Qt.LeftButton, pos=scr.card.geometry().topLeft() / 2)
        elif pick == "focus":
            scr.focus_buttons[r.choice(list(scr.focus_buttons))].click()
            scr.close_screen()
        else:
            scr.new_buttons[r.choice(["fluid_tank_gate", "dam_break"])].click()
    elif op == "wedge":  # one-click wedge on a box's density; stopped half the time
        boxes = [b.name for b in w.engine.scene.rigid_boxes]
        if boxes and w.wedge_run is None and not w.busy:
            run = w.wedge(r.choice(boxes), "density", None, [300.0, 900.0], frame=1,
                          folder=str(Path(tempfile.gettempdir()) / "orrunfx-monkey-wedge"), show=False)
            if r.random() < 0.5:
                run.cancel()
    elif op == "prefs":  # Preferences change live (and back)
        pick = r.choice(["set", "set", "reset"])
        p = w.prefs
        if pick == "reset":
            p.reset_all()
        else:
            key = r.choice([k for k in p.settings if k not in ("paths.autosave", "paths.logs",
                                                                "theme.colours", "components.home", "save.auto_save")])
            s = p.setting(key)
            if s.kind == "bool":
                p.set(key, not p.get(key))
            elif s.kind == "choice":
                p.set(key, r.choice(s.options()))
            elif s.kind in ("int", "float"):
                p.set(key, r.uniform(s.lo, min(s.hi, (s.lo or 0) + 10 * (s.step or 1))))
    elif op == "menus":  # Object / Select menu items that act on the scene
        r.choice([w.toggle_selected_hidden, w.show_all, lambda: w.select_step(r.choice([-1, 1])),
                  w.act_select_none.trigger, lambda: _right_click(w, r)])()
    elif op == "shelf":  # shelf tools, tear-off and back, hide and show
        pick = r.choice(["tool", "float", "hide", "reorder"])
        if pick == "tool":
            key = r.choice([k for k in w.shelf.buttons if k not in ("character", "cook")])
            w.shelf.buttons[key].click()
        elif pick == "float":
            w.shelf.float_btn.toggle()
        elif pick == "reorder":
            w.shelf.move_tool(r.choice(list(w.shelf.buttons)), r.randint(0, 4))
        else:
            w.set_shelf_visible(not w.shelf_visible())
    elif op == "shading":  # Wire, Solid, X-ray, Heatmap, Color, Debug or Lit (film look)
        w.shading_buttons[r.choice(list(w.shading_buttons))].click()
    elif op == "view_mode_options":  # Heatmap's quantity (Z menu or the bottom arm's scale) and Color's grouping
        from orrunfx.app import view_modes as VM

        if r.random() < 0.5:
            w.set_heat(r.choice(list(VM.HEAT_QUANTITIES)))
        else:
            w.set_color_by(r.choice(list(VM.COLOR_BY)))
    elif op == "solid":  # Solid's lighting, matcap, cavity and outline, from the header arrow's menu
        from orrunfx.app import matcap as MC

        w.set_solid(**r.choice([{"light": r.choice(["studio", "matcap", "flat"])},
                                {"light": "matcap", "matcap": r.choice(MC.NAMES)},
                                {"cavity": r.random() < 0.5}, {"outline": r.random() < 0.5},
                                {"tint": r.random() < 0.5}]))
    elif op == "stage":  # Stage (the only layout): its drawers and verbs
        if r.random() < 0.15:  # the X on an open drawer, N (the sidebar) or T (the tool column)
            shut = [w.stage.drawers[n].close_btn for n in w.stage_open if hasattr(w.stage.drawers[n], "close_btn")]
            if shut and r.random() < 0.5:
                r.choice(shut).click()
            else:
                QTest.keyClick(w.viewport, r.choice([Qt.Key_N, Qt.Key_T]))
        elif r.random() < 0.5:
            w.toggle_drawer(r.choice(["Find", "Pattern", "Lens", "Timeline", "Graph"]))
        elif r.random() < 0.35:  # split areas: cut, close, swap, fill, change what one shows, Quad View, another view live
            _areas(w, r)
        elif r.random() < 0.15:  # a second panel beside the open one, and the line between them
            if r.random() < 0.6:
                m = w.stage.split_menu(r.choice(list(w.stage.split_btns)))
                acts = [a for a in m.actions() if a.isEnabled()]
                if acts:
                    r.choice(acts).trigger()
                m.deleteLater()
            else:
                w.stage.low_splits = tuple(sorted(r.random() for _ in range(r.randint(1, 3))))
                w.stage.place()
        elif r.random() < 0.3:  # F6 / Shift+F6 area cycle, F10 menus (closed again), Ctrl+K toggle, Quick start
            k = r.choice(["f6", "shift_f6", "f10", "palette", "quick", "lesson"])
            if k in ("f6", "shift_f6"):
                w.cycle_area(back=k == "shift_f6")
            elif k == "f10":
                w.open_menus()
                w.stage_menu.hide()
            elif k == "palette":
                w.open_palette()
                w.open_palette()
            elif k == "lesson":
                w.show_lesson()
                w.lesson.show_page(r.randrange(len(w.lesson.pages)))
                w.lesson.close()
            else:
                w.show_quick_start()
                w.quick_start.close()
        elif r.random() < 0.6:  # the bottom arm, the sidebar, the left leg's tools and the view's own controls
            k = r.choice(["ruler", "ruler_key", "view_mode", "transport", "range", "page", "tray", "split", "hover",
                          "tool", "mode", "mode_menu", "overlays", "side", "frame", "axis", "nav", "width"])
            if k == "ruler":
                w.stage.ruler.scrubbed.emit(r.randint(0, max(1, w.end_frame)))
            elif k == "ruler_key":
                QTest.keyClick(w.stage.ruler, r.choice([Qt.Key_Left, Qt.Key_Right]),
                               r.choice([Qt.NoModifier, Qt.ShiftModifier]))
            elif k == "view_mode":
                w.stage.view_buttons[r.choice(list(w.stage.view_buttons))].click()
            elif k == "transport":
                r.choice([b for n, b in w.stage.transport.items() if n != "play"]).click()
            elif k == "range":
                r.choice(list(w.stage.range_fields.values())).setValue(r.randint(0, 60))
            elif k == "page":  # a tab of the sidebar's settings
                r.choice([b for b in w.stage.sidebar.tabs.values() if not b.isHidden()]).click()
            elif k == "tray":  # a group of the selected object's settings
                trays = [b for b in w.stage.sidebar.tray_tabs.values() if not b.isHidden() and b.isEnabled()]
                if trays:
                    r.choice(trays).click()
            elif k == "split":
                w.stage.sidebar.split.moveSplitter(r.randint(-50, 900), 1)
            elif k == "width":
                w.stage.resize_sidebar(r.choice([None, 0, 260, 500, 5000]))
            elif k == "tool":
                r.choice(list(w.stage.tool_buttons.values())).click()
            elif k == "mode":
                w.stage.mode_actions[r.choice(["object", "edit", "sculpt"])].trigger()
            elif k == "mode_menu":
                w.stage.mode_btn.menu().popup(QPoint(20, 20))
                w.stage.mode_btn.menu().close()
            elif k == "overlays":
                w.stage.show_btn.click()
                if QApplication.activePopupWidget() is not None:
                    QApplication.activePopupWidget().close()
            elif k == "side":
                w.stage.side_btn.click()
            elif k == "frame":
                w.stage.nav_buttons["frame"].click()
            elif k == "axis":
                w.stage.axis_ball.on_axis(r.choice("xyz"), r.choice([1, -1]))
            elif k == "nav":
                w.viewport.nav_drag(r.choice(["orbit", "zoom", "pan"]), r.randint(-80, 80), r.randint(-80, 80))
            elif k == "hover":  # the thin brackets follow the object under the mouse
                w.viewport._hover_at(QPointF(r.uniform(0, w.viewport.width()), r.uniform(0, w.viewport.height())))
        elif r.random() < 0.5:
            r.choice([b for b in w.stage.tab_buttons.values() if not b.isHidden()]).click()
        else:
            b = w.stage.verb_buttons[r.choice(list(w.stage.verb_buttons))]
            if b.isEnabled():
                b.click()
    elif op == "shader_check":  # library-material spheres in front of the scene (View > Shading)
        w.act_shader_check.toggle()
    elif op == "field_physical":  # Simulate > Make Physical Parts from Field, on whatever is selected
        g = w.engine.scene.graph or {"nodes": {}}
        if "monkey_part" not in g["nodes"] and r.random() < 0.5:
            w.send("create_node", type="field_sphere", name="monkey_ball", params={"radius": 0.1, "center": [0, 0, 1]})
            w.send("create_node", type="field_material", name="monkey_part", params={"material": "oak"})
            w.send("connect", source="monkey_ball", output="field", target="monkey_part", input="field")
        elif "monkey_part" in g["nodes"] and r.random() < 0.5:
            w.selected_node = "monkey_part"
        if "monkey_part_monkey_part" not in w.engine.scene.object_names():  # a second run would clash names
            w.act_field_physical.trigger()
    elif op == "field_hardware":  # Simulate > Make Cloth Hardware from Field, on whatever is selected
        g = w.engine.scene.graph or {"nodes": {}}
        if "monkey_clasp" not in g["nodes"] and r.random() < 0.5:
            w.send("create_node", type="field_box", name="monkey_clasp",
                   params={"size": [0.04, 0.005, 0.03], "center": [0, 0, 1]})
        elif "monkey_clasp" in g["nodes"] and r.random() < 0.5:
            w.selected_node = "monkey_clasp"
        w.act_field_hardware.trigger()
    elif op == "field_collider":  # Simulate > Use Field As Collider (FS4), on whatever is selected
        g = w.engine.scene.graph or {"nodes": {}}
        if "monkey_mould" not in g["nodes"] and r.random() < 0.5:
            w.send("create_node", type="field_box", name="monkey_mould",
                   params={"size": [0.3, 0.3, 0.05], "center": [0, 0, 0.5]})
        elif "monkey_mould" in g["nodes"] and r.random() < 0.5:
            w.selected_node = "monkey_mould"
        if r.random() < 0.7:
            w.act_field_collider.trigger()
        else:  # its shape as water, as a tap or as a drain
            r.choice([w.act_field_water, w.act_field_pour, w.act_field_drain, *w.field_smoke_menu.actions()]).trigger()
            if r.random() < 0.15:
                # this plays the shot inside one command. Three seconds of water passed the 600 s limit without a graphics
                # card (nightly, 2026-12-27), so only half a second here, the menu's shortest
                end, at = w.slider.maximum(), w.slider.value()
                w.slider.blockSignals(True)
                w.slider.setRange(0, min(end, 6))
                try:
                    w.effect_at_hits(r.choice(["sparks", "dust"]))
                finally:
                    w.slider.setRange(0, end)
                    w.slider.setValue(at)
                    w.slider.blockSignals(False)
    elif op == "field_pick":  # F4: click a field surface (or nothing) to select the node that made it
        g = w.engine.scene.graph or {"nodes": {}}
        w.pick_node(r.choice([*list(g["nodes"])[:8], "no_such_node"]))
        if r.random() < 0.3:  # a field modeling tool (Pull, Bevel, Slot, Loop Cut), then a gesture at the centre
            kind = r.choice(list(w.FIELD_TOOLS))
            if kind == "draw":
                w.set_draw_cut(shape=r.choice(w.DRAW_SHAPES), mode=r.choice(w.DRAW_MODES),
                               depth=r.uniform(0.005, 0.1), grid=r.choice([0.0, 0.01]))
            elif kind in ("bevel", "edgebevel") and r.random() < 0.5:  # the profile: picked, or C switches it
                w.set_bevel_mode(r.choice([*w.BEVEL_MODES, None]))
            else:
                w.set_field_tool(kind)
            live = w.viewport.overlay_field
            if live is not None:
                c = (np.asarray(live.lo) + np.asarray(live.hi)) / 2
                fd = {"node": live.node, "origin": [float(c[0]), float(c[1]), 5.0], "direction": [0.0, 0.0, -1.0],
                      "amount": r.uniform(-0.05, 0.05), "press": (400.0, 300.0),
                      "cursor": (400.0 + r.choice([1.0, 60.0]), 300.0),  # a click, or a drag
                      "end": ([float(c[0]) + 0.1, float(c[1]), 5.0], [0.0, 0.0, -1.0])}
                if kind == "draw":  # points on the top of the field's box (a miss is refused, never a crash)
                    top = float(live.hi[2])
                    fd["points"] = [[float(c[0]) + dx, float(c[1]) + dy, top]
                                    for dx, dy in ((0, 0), (0.05, 0.03), (0.0, 0.06))[: r.choice([2, 3])]]
                w._field_gesture(kind, fd)  # a miss or a refused gesture lands in the log, never a crash
                cm = w.cut_mode
                if cm.cut is not None:  # Draw Cut leaves a live cutter: move, press its keys, then confirm or give up
                    for _ in range(r.randrange(6)):
                        cm.key(r.choice("XJABQCTVRGE12Y")) if r.random() < 0.6 else cm._mouse(
                            (r.uniform(0, 600), r.uniform(0, 400)), Qt.KeyboardModifier.NoModifier)
                    if cm.cut is not None:
                        r.choice([cm.confirm, cm.confirm_through, cm.cancel, cm.pause])()
            if r.random() < 0.3:
                w.reopen_cutter()
            if r.random() < 0.2:
                w.bevel_every_edge(r.choice(["chamfer", "round", "chamfer_inside", "fillet"]))
            w.set_tool("select")
    elif op == "prop":  # File > Import Textured Prop with a small textured glTF (no dialog: the path is given)
        w.import_prop(str(_test_prop()))
    elif op == "scene_file":  # File > Import Scene File: a moving box and a camera (no dialog: the path is given)
        w.import_scene_file(str(_test_scene_file()))
    elif op == "scan":  # File > Import Scanned Skin with a small OBJ scan, then Skin Adjust on it (no dialog)
        w.import_scan_skin(str(_test_scan()))
        if r.random() < 0.7:  # queued behind the import; a refusal (no node yet) lands in the log
            w.send("field_skin_adjust", node="scan", tan=r.uniform(-1, 1), flush=r.uniform(-1, 1),
                   age=r.random(), gloss=r.uniform(-1, 1), hair=r.uniform(0, 2))
    elif op == "character":  # import the test character (once per name), or pick one in the Character area
        if r.random() < 0.5 and HAVE_USD and "TestBody" not in w.engine.scene.object_names():
            w.import_character(str(TEST_BODY))
        elif w.character_panel.picker.count():
            w.character_panel.picker.setCurrentIndex(r.randrange(w.character_panel.picker.count()))
    elif op == "create":  # the Character workspace's Create area: pages, sliders, tier, batch (no dialogs)
        p = w.create_panel
        p.show_page(r.choice(p.PAGES))
        what = r.choice(["slider", "skin", "tier", "batch", "preset", "new"])
        if what == "slider" and p.rows:
            row = r.choice(list(p.rows.values()))
            row.slider.setValue(r.randint(row.slider.minimum(), row.slider.maximum()))
        elif what == "skin" and p.skin.rows:  # the Skin page: a setting, a swatch or a people
            row = r.choice(list(p.skin.rows.values()))
            if r.random() < 0.3:
                r.choice(p.skin.swatches).click()
            elif r.random() < 0.3:
                p.skin.people[r.randrange(3)].setCurrentIndex(r.randrange(p.skin.people[1].count()))
                r.choice([p.skin.next_btn, p.skin.apply_btn]).click()
            elif row.slider is not None:
                row.slider.setValue(r.randint(row.slider.minimum(), row.slider.maximum()))
            elif row.number is not None:
                row.number.setValue(r.randint(0, 999))
            else:
                row.picked(QColor(r.randrange(256), r.randrange(256), r.randrange(256)))
        elif what == "tier" and p.name:
            p.tier_buttons[r.choice(list(p.tier_buttons))].click()
        elif what == "batch":
            p.batch_count.setValue(r.randint(1, 4))
            p.batch_btn.click()
        elif what == "preset" and p.name:
            p._apply_preset(r.choice(["body", "face"]))
        elif what == "new":
            w.new_character(f"monkey{r.randint(0, 3)}")
    elif op == "view":
        w.set_view(r.choice(["persp", "front", "side", "top"]))
    elif op == "display":
        w.set_display(r.choice(["grid", "tank", "particles", "outline"]), r.random() < 0.5)
    elif op == "maximize":
        w.toggle_maximize()
    elif op == "maximize_dock":
        w.toggle_maximize(r.choice(w.docks()))
    elif op == "pin":
        d = r.choice(w.docks())
        d.pin_btn.setChecked(not d.pin_btn.isChecked())
    elif op == "palette":
        if r.random() < 0.5:
            w.setFocus()
            QTest.keyClick(w, Qt.Key_F3)  # Blender's search key opens the same palette
        else:
            w.open_palette()
        w.palette.input.setText(r.choice(["", "pre", "undo", "zz", "node"]))
        QTest.keyClick(w.palette.input, Qt.Key_Escape)
    elif op == "groom":  # the Groom tool: a stroke on whatever is shown (no groom -> a notice)
        w.set_tool("groom")
        pts = [[r.uniform(-0.2, 0.2), r.uniform(-0.2, 0.2), r.uniform(0.7, 1.1)] for _ in range(r.randint(2, 5))]
        if r.random() < 0.4:  # the Groom verb, then a brush picked on the shelf's Groom tab
            if getattr(w, "stage", None) is not None:
                w._stage_verb("Groom")
            else:
                w.set_workspace("Groom")
            w.set_groom_brush(r.choice(BRUSHES))
        w._on_groom(pts, invert=r.random() < 0.3, smooth=r.random() < 0.3)  # Shift: smooth
        if r.random() < 0.3:
            w.escape()  # Esc with no stroke puts the brush down
        if r.random() < 0.5:  # F / Shift+F brush adjust, kept or cancelled
            w.viewport.start_groom_adjust(r.choice(["radius", "strength"]))
            w.viewport._end_groom_adjust(keep=r.random() < 0.5)
        w.set_tool("select")
    elif op == "save":  # Ctrl+S: asks once, then saves in place (the dialog is answered for it)
        from orrunfx.app import main_window as MW

        path = str(Path(tempfile.gettempdir()) / f"monkey_{r.randint(0, 3)}.orrun")
        real = MW.QFileDialog.getSaveFileName
        MW.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (path, ""))
        try:
            w.act_save_quick.trigger()
        finally:
            MW.QFileDialog.getSaveFileName = real
    elif op == "repeatable":
        w.repeat_badge.click()
    elif op == "updates":  # Help > Check for Updates (offline answer: ORRUNFX_NO_UPDATE_CHECK), then close its box
        from orrunfx.app import main_window as MW

        w.act_check_updates.trigger()
        wait_until(lambda: [b for b in w.findChildren(MW.DLG.Message) if b.isVisible()], 10,
                   pump=QApplication.processEvents)
        for b in w.findChildren(MW.DLG.Message):
            b.close()
    elif op == "components":  # Help > Components: tick things about, never start a download
        d = w.show_components()
        for row in d.rows.values():
            if row.check.isEnabled() and r.random() < 0.5:
                row.check.setChecked(not row.check.isChecked())
            if row.accept is not None and r.random() < 0.5:
                row.accept.setChecked(not row.accept.isChecked())
        if r.random() < 0.3:  # what "Check for updates" does with its answer (no lookup online)
            d.on_updates({cid: "9.9" for cid in d.rows if d.rows[cid].status.installed and r.random() < 0.5})
        d.refresh()
        d.close()
    else:
        a_panels(r, w)


AREAS = [Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea, Qt.TopDockWidgetArea, Qt.BottomDockWidgetArea]


def docks(w) -> list[QDockWidget]:
    return [w.outliner_dock, w.params_dock, w.log_dock, w.node_dock, w.pattern_dock]


def a_stage_bits(r, w):
    """Stage pieces from the 12-13 judge fixes: the Graph's Frame all, a side drawer's resize grip, a verb, a
    plain-word search, and A/H over the graph."""
    st = getattr(w, "stage", None)
    if st is None:
        return
    op = r.choice(["frame", "resize", "verb", "search", "keys", "mode", "header", "history", "hits", "settings"])
    if op == "frame" and hasattr(w, "graph_frame_btn"):
        w.graph_frame_btn.click()
        w.graph_group_btn.click()
        w.graph_add_btn.click()
        if (menu := QApplication.activePopupWidget()) is not None:
            menu.close()
    elif op == "resize":
        n = r.choice([n for n, d in st.drawers.items() if d.resizable])
        st.resize_drawer(n, None if r.random() < 0.2 else r.randint(-100, 3000))
    elif op == "verb":
        w._stage_verb(r.choice([v.name for v in STAGE_VERBS if v.workspace]))
    elif op == "search":
        from orrunfx.app.palette import rank

        rank(r.choice(["garment", "sew a shirt", "water", "zz", ""]), w.palette_entries())
    elif op == "keys":
        QTest.keyClick(w.node_view, r.choice([Qt.Key_A, Qt.Key_H, Qt.Key_Home]))
    elif op == "mode":  # the mode menu (M1): Object, Edit (needs a shown field), Sculpt and Rig say they are not ready
        a = r.choice(list(st.mode_actions.values()))
        if a.isVisible() and a.isEnabled():
            a.trigger()
    elif op == "header":  # Edit Mode's Vertex, Edge, Face and Part, or the pivot point
        shown = [b for b in st.select_buttons.values() if b.isVisible()]
        if shown and r.random() < 0.7:
            r.choice(shown).click()
        elif (menu := st.pivot_btn.menu()) is not None and menu.actions():
            r.choice(menu.actions()).trigger()
    elif op == "history":
        w.act_undo_history.trigger()
        if (menu := QApplication.activePopupWidget()) is not None:
            menu.close()
    elif op == "hits" and w.act_hits:
        r.choice(w.act_hits).trigger()
    elif op == "settings":
        b = r.choice([w.cameras_panel.settings_btn, w.lighting_panel.settings_btn, w.rig_panel.xmirror_btn])
        if b.isVisible() and b.isEnabled():
            b.click()


def a_lens_trays(r, w):
    """The Lens's tabbed trays: switch trays, filter across them, Changed only, set or reset a setting, add and
    remove a custom property."""
    import shiboken6

    t = getattr(w, "lens_trays", None)
    if t is None or not shiboken6.isValid(t) or not t.isVisible():  # Qt deletes it when the Lens shows something else
        return
    op = r.choice(["tab", "filter", "changed", "set", "reset", "custom"])
    if op == "tab":
        r.choice([b for b in t.tabs.values() if b.isEnabled()] or [t.tabs["DATA"]]).click()
    elif op == "filter":
        t.filter.setText(r.choice(["", "ray", "lock", "zz", "motion", "show"]))
    elif op == "changed":
        t.changed_btn.toggle()
    elif op in ("set", "reset"):
        rows = t.all_rows()
        if not rows:
            return
        row = r.choice(rows)
        if op == "reset":
            row.on_set(row.p.key, None)
            return
        p = row.p
        v = {"bool": lambda: r.random() < 0.5, "int": lambda: r.randint(max(int(p.lo), 0), min(int(p.hi), 99)),
             "float": lambda: r.uniform(0, 1), "vec3": lambda: [r.uniform(-1, 1) for _ in range(3)],
             "bvec3": lambda: [r.random() < 0.5 for _ in range(3)], "enum": lambda: r.choice(p.options),
             "text": lambda: r.choice(["", "set_a", "hero"]), "colour": lambda: [r.random() for _ in range(4)]}[p.kind]()
        row.on_set(p.key, v)
    elif op == "custom":
        name = r.choice(["hero", "take", "note"])
        t.on_set({"custom": {name: None if r.random() < 0.4 else r.choice([1, 2.5, "x"])}})


def a_scene_dope(r, w):
    """The scene Dope Sheet: key a node, then box-select, move, scale (snapped or not), change interpolation,
    select all and delete through the sheet."""
    sd = getattr(w, "scene_dope", None)
    if sd is None:
        return
    nodes = [k for k, n in w.engine.scene.graph["nodes"].items() if n.get("type") == "rigid_box"]
    sh = sd.sheet
    op = r.choice(["key", "box", "move", "scale", "snap", "interp", "all", "delete", "open", "only"])
    if op == "key" and nodes:
        try:
            w.engine.set_keyframe(r.choice(nodes), "position", r.randint(0, 60), r.uniform(0.1, 0.9), component="z")
        except Exception:  # noqa: BLE001 - a node a cook just removed
            return
        w._refresh_dope()
    elif op == "box" and sh.model.channels:
        rows = sh.model.rows()
        lo = r.uniform(-5, 60)
        sh.model.box(r.sample(rows, min(len(rows), r.randint(1, 3))), lo, lo + r.uniform(0, 40), r.random() < 0.3)
    elif op == "move" and sh.model.selected:
        sh.move_keys(r.choice([-3, -1, 1, 2, 5]) + (0 if sd.snap_btn.isChecked() else r.random()))
    elif op == "scale" and sh.model.selected:
        sh.scale(r.choice([0.5, 1.5, 2.0]))
    elif op == "snap":
        sd.snap_btn.toggle()
    elif op == "interp" and sd.interp_btn.isEnabled():
        r.choice(sd.interp_btn.menu().actions()).trigger()
    elif op == "only":
        sd.only_btn.toggle()
    elif op == "all":
        sh.model.select_all()
    elif op == "delete":
        sh.delete_selected()
    elif op == "open" and sh.model.channels:
        sh.model.open ^= {r.choice(sorted(sh.model.nodes()))}
        sh.resized()


def a_benches(r, w):
    """Stage with benches: rail groups, pinning a frame to an edge, its tabs, its ... menu, its grips, and a window
    resize across the 1600 px pinning width."""
    st = getattr(w, "stage", None)
    if st is None:
        return
    op = r.choice(["group", "pin", "float", "close", "tab", "share", "split", "verb", "resize", "map", "terrain",
                   "window", "jobs", "render", "view_render", "light", "flesh", "person"])
    if op == "window":  # the frame's "Send to a Window", its tabs, and back to the shot
        bw = getattr(w, "bench_window", None)
        if bw is None:
            w._send_to_window()
        elif r.random() < 0.5:
            r.choice(list(bw.tab_buttons.values()) or [bw.back_btn]).click()
        else:
            bw.back_btn.click()
    elif op == "jobs":  # the Jobs chip's list (hidden while idle)
        w._sync_jobs()
        if st.jobs_btn.isVisible():
            st.jobs_menu().close()
    elif op == "render":  # the Render page: a setting changes, or goes back to its default
        p = getattr(w, "render_panel", None)
        if p is not None and p.isVisible():
            row = {**p.form.rows, **p.output_form.rows}[r.choice(["spp", "film_exposure", "motion_blur", "width"])]
            roll = r.random()
            if roll < 0.1:
                p.free_camera()
            elif roll < 0.2:
                p._set_format(r.choice([".exr", ".png", ".mp4"]))
            elif roll < 0.3:
                own = r.choice([p.exposure, p.fps])
                own.setValue(r.choice([0.0, 1.0, 24.0]))
                own.editingFinished.emit()
            elif roll < 0.5:
                row.on_set(row.p.key, None)
            elif row.p.kind == "bool":
                row.editor.click()
            elif row.editor.isEnabled():
                row.editor.setValue(r.uniform(-2, 2) if row.p.kind == "float" else r.randint(16, 256))
                row.editor.editingFinished.emit()
    elif op == "view_render":  # the render window's look and zoom (its keys and layers: tests/app/test_render_view.py)
        v = getattr(w, "render_view", None)
        if v is not None:
            v.view_box.setCurrentIndex(r.randrange(v.view_box.count()))
            r.choice([v.reset_btn, v.one_btn, v.fit_btn]).click()
    elif op == "light" and r.random() < 0.3:  # a preset from the view that shows the light (the arm's Light button)
        from orrunfx.look import lighting as LT

        if st.light_btn.isVisible():
            assert w.light_menu().actions()
        w.light_preset(r.choice([LT.STUDIO, *LT.PRESETS]))
    elif op == "light":  # the Light verb's card: a preset, a new lamp, its power, fog, or Remove (one undo step each)
        w._stage_verb("Light")
        p = getattr(w, "lighting_panel", None)
        if p is not None and p.isVisible():
            k = r.random()
            if k < 0.4 and p.preset_buttons:
                p.preset_group.setCurrentIndex(r.randrange(p.preset_group.count()))
                if p.preset_buttons:  # the group of your own presets is empty until one is saved
                    p.preset_buttons[r.choice(list(p.preset_buttons))].click()
            elif k < 0.6:
                p.findChild(QPushButton, "lightingAdd").click()
            elif k < 0.65 and p.light_name:  # what is on the lamp, blockers, Solo
                x = p.extras
                p.tabs.setCurrentIndex(1)
                n = r.random()
                if n < 0.2:
                    p.solo.button.click()
                elif n < 0.4:
                    x.pattern.setCurrentIndex(r.randrange(x.pattern.count() - 1))
                    x.pattern.activated.emit(x.pattern.currentIndex())
                elif n < 0.5:
                    x.add_btn.click()
                elif n < 0.6 and x.remove_btn.isEnabled():
                    x.remove_btn.click()
                elif n < 0.65 and x.portals_btn.isEnabled():
                    x.portals_btn.click()
                else:
                    b = x.boxes[r.choice(list(x.boxes))]
                    if b.isEnabled():
                        b.setValue(r.uniform(max(b.minimum(), -5.0), min(b.maximum(), 5.0)))
            elif k < 0.67 and p.night_tab.boxes:  # the Night page: a moon more or less, its settings, the stars
                t = p.night_tab
                p.tabs.setCurrentWidget(t)
                n = r.random()
                if n < 0.2:
                    t.on_box.toggle()
                elif n < 0.45:
                    t.add_btn.click()
                elif n < 0.6 and t.remove_btn.isEnabled():
                    t.remove_btn.click()
                elif n < 0.8 and t.moon():
                    b = t.boxes[("moon", r.choice(["size", "phase", "azimuth", "elevation"]))]
                    b.setValue(r.uniform(b.minimum(), b.maximum()))
                elif n < 0.9:  # the real sky of some place and hour
                    t.lat.setValue(r.uniform(-90.0, 90.0))
                    t.lon.setValue(r.uniform(-180.0, 180.0))
                    t.place_btn.click()
                else:
                    t.stars_on.toggle()
            elif k < 0.75 and p.light_name:
                p.lamp_boxes["power"].setValue(r.uniform(0.0, 500.0))
            elif k < 0.85:  # fog on or off, or thicker / thinner
                if r.random() < 0.5 or not p.fog_box.isChecked():
                    p.fog_box.toggle()
                else:
                    p.fog_vis.setValue(r.uniform(0.5, 100.0))
            elif p.remove_btn.isEnabled():
                p.remove_btn.click()
    elif op == "flesh":  # the Flesh verb's card: layers, sliders, Draft/Final, and Switch off (set-up takes minutes)
        w._stage_verb("Muscles")
        p = w.flesh_panel
        if p.isVisible():
            k = r.random()
            if k < 0.4:
                r.choice(list(p.layers.values())).click()
            elif k < 0.8:
                p.sliders[r.choice(list(p.sliders))].setValue(r.randint(0, 100))
                if r.random() < 0.2:
                    p.floor_box.click()
            elif k < 0.85:
                r.choice([p.draft_btn, p.final_btn]).click()
            elif k < 0.95:  # one muscle or breast: pick it, move one of its sliders, or put it back
                p.pick(r.choice([None, "Left breast", "Left gluteus maximus"]))
                shown = [s for row in p.part_rows.values() for s in row[1:2] if s.isVisible()]
                if shown:
                    r.choice(shown).setValue(r.randint(0, 100))
                p.both.click()
                if p.usual_btn.isEnabled() and r.random() < 0.3:
                    p.usual_btn.click()
            else:
                p.remove_btn.click()
    elif op == "person":  # the Person page: its tabs, every kind of control, and a direction that waits for a click
        if r.random() < 0.2:
            w.act_add_person.trigger()
        else:
            w.show_person()
        p = w.person_panel
        if p.create_btn.isVisible() and r.random() < 0.1:
            p.create_btn.click()
        if r.random() < 0.5:
            p.pick(r.choice([None, *(c.name for c in w.engine.scene.characters)]))
        p.tabs.setCurrentIndex(r.randrange(p.tabs.count()))
        k = r.random()
        if k < 0.25:  # the body's form; the button itself makes a body, which takes a quarter of a minute
            r.choice([p.age, p.height_cm]).setValue(r.uniform(0, 100))
            r.choice([p.weight, p.tone, *p.faces.values()]).setValue(r.randint(0, 1000))
            p.new_name.setText(r.choice(["", "Bo", "Person 1", "é" * 40]))
        elif k < 0.4 and p.outfits.count():
            p.outfits.itemClicked.emit(p.outfits.item(r.randrange(p.outfits.count())))
        elif k < 0.47:  # a sewn outfit: cut, stopped, taken off (the sewing itself takes minutes without a graphics card)
            p.words.setText(r.choice(["", "a wool tunic", "zzz"]))
            r.choice([p.describe_btn, p.refit_btn, p.strip_btn]).click()
            p.stop_btn.click()
        elif k < 0.52 and p.armors.count():
            if r.random() < 0.5:
                p.armors.itemClicked.emit(p.armors.item(r.randrange(p.armors.count())))
            elif p.person() is not None and p.person().armor:
                p.armor_part.setCurrentIndex(r.randrange(p.armor_part.count()))
                p.armor_part.activated.emit(p.armor_part.currentIndex())
                box = r.choice([b for b in p.armor_pick.values() if b.isVisibleTo(p)])
                box.setCurrentIndex(r.randrange(box.count()))
                box.activated.emit(box.currentIndex())
        elif k < 0.55:
            r.choice(list(p.hair.values())).setValue(r.randint(0, 1000))
        elif k < 0.7:
            p.finder.setText(r.choice(["", "walk", "zzz"]))
            r.choice([p.do_btn, p.pose_btn, p.up_btn]).click()
        elif k < 0.9:
            r.choice(list(p.go.values())).click()
            if r.random() < 0.7:
                QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, w.viewport.rect().center())
            else:
                w.escape()
        else:
            p.head_btn.click()
    elif op == "group":
        st.tab_buttons[r.choice(list(st.tab_buttons))].click()
    elif op == "pin":
        st.pin_to(r.choice(["right", "bottom"]))
    elif op == "float":
        st.unpin()
    elif op == "close":
        st.close_pinned()
    elif op == "tab":
        tabs = st.pin_frame.tab_buttons()
        if tabs and st.pin_frame.isVisible():
            r.choice(tabs).click()
    elif op == "share":
        st.drag_share(None if r.random() < 0.2 else r.randint(-200, 4000))
        st.bench_changed()
    elif op == "split":
        st.drag_split(0, r.uniform(-900, 900), 600)
        st.bench_changed()
    elif op == "verb":
        w._stage_verb(r.choice(["Simulate", "Animate", "Terrain", "Layout", "Model", "Render"]))
    elif op == "resize" and not w.isMaximized():
        w.resize(r.choice([1366, 1599, 1600, 1920]), r.choice([768, 900, 1080]))
    elif op == "map":  # the Terrain bench's map card: its modes (HEIGHT and FLOW on once a terrain exists) and expand
        card = getattr(w, "map_card", None)
        if card is not None and card.isVisible():
            if r.random() < 0.2:
                card.expand_btn.click()
            else:
                card.set_mode(r.choice(["plan", "side", "height", "flow"]))
    elif op == "terrain":  # the Terrain board's Build panel: start from a preset, then build a small tile
        tp = w.terrain_panel
        tp.tile_box.setCurrentIndex(1)  # the smallest tile and the coarsest cell: the monkey stays quick
        tp.detail_box.setCurrentIndex(tp.detail_box.count() - 1)
        tp.fine_box.setCurrentIndex(r.choice([0, 1]))  # off or the coarsest
        tp.follow_box.setChecked(r.random() < 0.5)
        tp.fly_box.setChecked(r.random() < 0.3)
        step = "start" if w.terrain_watch.terrain is None or r.random() < 0.15 else r.choice(["build", "hand", "hand", "add", "row", "row", "cancel", "other", "away"])
        if step == "start":
            g = r.choice(list(tp.galleries.values()))
            g.itemClicked.emit(g.item(r.randrange(g.count())))
        elif step == "build":
            tp.build_btn.click()
        elif step == "hand":  # a brush or a line; the "land" op draws with what is in hand
            r.choice(list(tp.hand_btns.values())).click()
            for box in tp.brush.values():
                box.setValue(r.uniform(box.minimum(), min(box.maximum(), 500.0)))
            tp.erase_box.setChecked(r.random() < 0.2)
        elif step == "add":
            r.choice(tp.add_menu.actions()).trigger()
        elif step == "cancel":
            tp.cancel_btn.click()
        elif step == "other":
            tp.other_btn.click()
        elif step == "away":
            for b in tp.settings_box.findChildren(QToolButton):
                if b.text() == "\u2715" and not b.isHidden():
                    b.click()
                    break
        elif tp.rows:
            row = r.choice(list(tp.rows.values()))
            if hasattr(row, "slider"):
                row.slider.setValue(r.randrange(row.slider.maximum() + 1))


def a_panels(r, w):
    """Rearrange panels the way a user drags them around: float, move, re-dock, tab, split, close, reopen."""
    d = r.choice(docks(w))
    op = r.choice(["float", "move", "redock", "tabify", "split", "hide", "show", "size", "window", "minimize",
                   "state", "header"])  # fmt: skip
    if op == "header":  # the panel's own title-bar buttons: put back, close, or a double-click on the title
        pick = r.choice(["dock", "close", "dblclick"])
        if pick == "dock" and d.dock_btn.isVisible():
            d.dock_btn.click()
        elif pick == "close" and d.isVisible():
            d.close_btn.click()
        elif pick == "dblclick" and d.titleBarWidget() is not None and d.isVisible():
            QTest.mouseDClick(d.titleBarWidget(), Qt.LeftButton)
    elif op == "float":
        d.setFloating(not d.isFloating())
    elif op == "move":  # drag a floating panel somewhere, even half off screen
        if not d.isFloating():
            d.setFloating(True)
        d.move(r.randint(-300, 1600), r.randint(-200, 1000))
        d.resize(r.randint(60, 900), r.randint(40, 700))
    elif op == "redock":
        d.setFloating(False)
        w.addDockWidget(r.choice(AREAS), d)
        d.show()
    elif op == "tabify":
        other = r.choice([o for o in docks(w) if o is not d])
        w.tabifyDockWidget(other, d)
        r.choice([d, other]).raise_()
    elif op == "split":
        other = r.choice([o for o in docks(w) if o is not d])
        if not other.isFloating() and not d.isFloating():
            w.splitDockWidget(other, d, r.choice([Qt.Horizontal, Qt.Vertical]))
    elif op == "hide":
        if d.isVisible():
            d.toggleViewAction().trigger()  # the Window menu's checkbox
    elif op == "show":
        d.show()
        d.raise_()
    elif op == "size":  # drag the splitter between panels
        shown = [o for o in docks(w) if o.isVisible() and not o.isFloating()]
        if shown:
            w.resizeDocks(shown, [r.randint(0, 2000) for _ in shown], r.choice([Qt.Horizontal, Qt.Vertical]))
    elif op == "window":
        w.move(r.randint(-400, 1200), r.randint(-300, 800))
        w.resize(r.randint(320, 2400), r.randint(240, 1400))
    elif op == "minimize":
        w.showMinimized()
        pump(QApplication.instance(), 0.01)
        w.showNormal()
    else:  # save and restore the whole layout, as switching workspaces does
        w.restoreState(w.saveState())


def _trace_picture(r) -> str:
    """A small picture of one to three random blobs on paper, for the Trace button."""
    import tempfile

    from PySide6.QtGui import QColor, QImage, QPainter

    img = QImage(240, 160, QImage.Format_RGB32)
    img.fill(QColor(245, 242, 235))
    p = QPainter(img)
    for _ in range(r.randint(1, 3)):
        col = QColor(r.randrange(160), r.randrange(160), r.randrange(160))
        p.setPen(col)
        p.setBrush(col)
        x, y, a, b = r.randrange(200), r.randrange(120), r.randint(4, 90), r.randint(4, 70)
        (p.drawEllipse if r.random() < 0.5 else p.drawRect)(x, y, a, b)
    p.end()
    path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
    img.save(path)
    return path


def a_pattern(r, w):
    """The 2D pattern window: any tool, clicks, drags, double-clicks and keys, then the garments go again
    (a cloth sim on the CPU is too slow for the timeline steps of the rest of the run).

    It never waits for the worker: earlier actions can leave a dozen builds and steps of a cloth-and-smoke scene
    queued at ~10 s a frame on a shared CPU, and draining that here, several times a run, pushed seeds past
    the 600 s test limit (issue 132). Commands queue in order, so the deletes still come after the edits."""
    from orrunfx.app.pattern_editor import TOOLS

    if r.random() < 0.3:
        w.set_workspace("Cloth")
    # stop any cook and edit at the start, where a pattern maker works anyway: no edit re-cooks frames
    w.go_to(0)
    w.cancel_cook()
    ed = w.pattern
    for _ in range(r.randint(1, 6)):
        ed.set_tool(r.choice([t[0] for t in TOOLS]))
        op = r.choice(["click", "drag", "double", "key", "wheel", "fabric", "mirror", "place", "trims", "cloth3d", "size",
                       "autosew", "trace"])
        a = rand_point(r, ed)
        if op == "click":
            QTest.mouseClick(ed, Qt.LeftButton, Qt.NoModifier, a)
        elif op == "drag":
            b = rand_point(r, ed)
            QTest.mousePress(ed, Qt.LeftButton, Qt.NoModifier, a)
            QTest.mouseMove(ed, b)
            QTest.mouseRelease(ed, Qt.LeftButton, Qt.NoModifier, b)
        elif op == "double":
            QTest.mouseDClick(ed, Qt.LeftButton, Qt.NoModifier, a)
        elif op == "key":
            QTest.keyClick(ed, r.choice([Qt.Key_Delete, Qt.Key_Return, Qt.Key_Escape, Qt.Key_F, Qt.Key_Home,
                                         Qt.Key_W, Qt.Key_R, Qt.Key_S, Qt.Key_B]))
        elif op == "wheel":
            ed.auto_frame = False
            ed.scale = max(20.0, ed.scale * r.choice([0.5, 2.0]))
        elif op == "fabric" and w.pattern_fabric.isEnabled():
            w.pattern_fabric.setCurrentIndex(r.randrange(w.pattern_fabric.count()))
            w._set_pattern_fabric()
        elif op == "mirror":
            w._mirror_pattern_panel()
        elif op == "trims":  # stitch style of a picked seam, fastener style of a picked fastener or the tool
            w.pattern_stitch.setCurrentIndex(r.randrange(w.pattern_stitch.count()))
            w._set_pattern_stitch()
            w.pattern_fastener.setCurrentIndex(r.randrange(w.pattern_fastener.count()))
            w._set_pattern_fastener()
        elif op == "size" and w.pattern_size.isEnabled():  # grading: add a size up or down, or switch size
            w.pattern_size.setCurrentIndex(r.randrange(w.pattern_size.count()))
            w._set_pattern_size()
        elif op == "cloth3d":  # a 3D cloth tool from the shelf's Cloth tab, then clicks on the 3D view
            from orrunfx.cloth.tools import CLOTH_TOOLS

            t = r.choice([t for t in CLOTH_TOOLS if t.kind != "action"])
            w.set_cloth_tool(t.key)
            for _ in range(r.randint(1, 3)):
                if t.kind in ("drag", "stroke"):  # Drag and Pinch: press, move, release
                    a, b = rand_point(r, w.viewport), rand_point(r, w.viewport)
                    QTest.mousePress(w.viewport, Qt.LeftButton, Qt.NoModifier, a)
                    QTest.mouseMove(w.viewport, b)
                    QTest.mouseRelease(w.viewport, Qt.LeftButton, Qt.NoModifier, b)
                else:
                    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, rand_point(r, w.viewport))
            if r.random() < 0.2:
                w.escape()
            if r.random() < 0.5:
                w.set_tool("select")
        elif op == "autosew":  # C4: the Auto sew button, on whatever the pattern holds now
            w._auto_sew()
        elif op == "trace":  # C4: trace panels from a picture of blobs (no dialogs: the picture and width given)
            w._trace_pattern(path=_trace_picture(r), width=r.choice([0.3, 1.0, 2.5]))
        elif op == "place":  # place on body: from the menu, or by clicking the 3D view with points shown
            w.pattern_place.setChecked(r.random() < 0.7)
            w._fill_place_menu()
            acts = [a for m in w.pattern_place_menu.actions() if m.menu() for a in m.menu().actions()]
            if acts and r.random() < 0.5:
                r.choice(acts).trigger()
            else:
                QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, rand_point(r, w.viewport))
        pump(QApplication.instance(), 0.01)
    for g in list(w.engine.scene.garments):
        w.send("delete_object", name=g.name)


def a_scene(r, w):
    op = r.choice(["preset", "preset", "new"])
    if op == "new":
        w.new_scene()
    else:
        w.load_preset(r.choice(["fluid_tank_gate", "dam_break", "heavy_splash"]), **PRESET_OPTS)


def a_agent(r, w):
    """An agent's call arrives over the live link in the middle of whatever the artist is doing."""
    from concurrent.futures import Future

    names = w.engine.scene.object_names()
    obj = r.choice(names) if names else "ghost"
    op = r.choice(["set", "set", "step", "read", "undo", "pause", "panel_undo", "bad", "look", "script", "bad_script"])
    if op == "pause":
        w.agent_panel.allow.setChecked(not w.agent_panel.allow.isChecked())
    elif op == "panel_undo":
        w.agent_panel.undo_btn.click()
    else:
        call = {"set": ("translate_object", {"name": obj, "offset": [r.uniform(-0.05, 0.05), 0.0, 0.0]}),
                "step": ("step", {"frames": r.randint(1, 3)}), "read": ("describe_scene", {}),
                "undo": ("undo", {}), "look": ("scene_image", {"width": 160}), "bad": ("set_param", {"name": obj, "param": "density", "value": -1}),
                # code mode: a script is one undo step (panel_undo / undo take it back whole); a failing one changes nothing
                "script": ("run_script", {"label": "monkey", "code": f"for i in range(3):\n    translate_object(name={obj!r}, "
                                          f"offset=[{r.uniform(-0.02, 0.02):.4f}, 0.0, 0.0])\nlook(scene_image(width=160))"}),
                "bad_script": ("run_script", {"code": f"translate_object(name={obj!r}, offset=[0.01, 0, 0])\n"
                                              f"set_param(name={obj!r}, param='density', value=-1)"})}[op]
        w._agent_request(*call, Future())


def a_pyro(r, w):
    """Drop a smoke or fire preset, kept coarse so CPU cooks stay quick; a second one must be refused politely.
    Detail 0.25 gives each preset 8x fewer voxels than 0.5 (5k-85k): at 0.5 the Thruster cooked 5 s a frame here
    (1.7 s at 0.25), so a 117-frame cook ran past settle()'s hang detector on a busy runner (issue 259)."""
    from orrunfx.gas.presets import PYRO_PRESETS

    w.add_pyro(r.choice(list(PYRO_PRESETS)), scale=0.25, detail=0.25)


def a_mpm(r, w):
    """Drop sand, snow, mud or jelly (MPM); the first one adds a coarse MPM Domain. MPM runs on the sims' Vulkan kit
    (simkit), so the step is skipped where SlangPy is not installed (ui-stress installs only the app's core)."""
    import importlib.util

    if importlib.util.find_spec("slangpy") is None:
        return
    if r.random() < 0.3:
        w.add_mpm(r.choice([k for k, _word in w.POURS]), pour=True)
    else:
        w.add_mpm(r.choice(["sand", "powder_snow", "packed_snow", "mud", "jelly"]))


def a_water(r, w):
    """Add water (the FLIP liquid) in the tank or on the ground. Runs on the sims' Vulkan kit (simkit): skipped
    where SlangPy is not installed."""
    import importlib.util

    if importlib.util.find_spec("slangpy") is None:
        return
    w.add_water()


def a_weather(r, w):
    """Give the scene rain, snow or wet ground (the presets without simulated clouds, which need a real GPU to keep up)."""
    w.add_weather(r.choice(["rain", "downpour", "snowfall", "blizzard", "after_rain"]))


def a_force(r, w):
    """Add a wind, fan, whirlwind, whirlpool or magnet."""
    from orrunfx.coupling.force_presets import FORCE_PRESETS

    w.add_force(r.choice(list(FORCE_PRESETS)))


def a_tap(r, w):
    """Add a tap, hose, shower, burst, overflow, drain or pump to the full water."""
    import importlib.util

    from orrunfx.flip.tap_presets import TAP_PRESETS

    if importlib.util.find_spec("slangpy") is None:
        return
    w.add_tap(r.choice(list(TAP_PRESETS)))


def a_feathers(r, w):
    """Feathers on the picked shape or a wing of them; with some there, paint or clear a stroke on them."""
    nodes = w.engine.scene.graph["nodes"]
    if any(n["type"] == "feather_paint" for n in nodes.values()) and r.random() < 0.5:
        a = [r.uniform(-1, 1) for _ in range(3)]
        w._on_groom([a, [v + 0.05 for v in a]], invert=r.random() < 0.5, smooth=r.random() < 0.3)
    else:
        w.add_feathers(r.choice(["cover", "wing", "other_wing"]))


def a_effect(r, w):
    """Add a ready energy effect (a subnet of nodes): force field, portal, beam, lightning, shockwave, spell, black hole."""
    from orrunfx.core.effect_presets import EFFECTS

    w.add_effect(r.choice(list(EFFECTS)))


def a_cameras(r, w):
    """Cameras (docs/CAMERAS.md): add a ready shot, look through one, move it with the view, lock it, change what the view shows,
    open the panel, switch an object's display settings."""
    from orrunfx.camera.shots import SHOTS

    step = r.choice(["shot", "look", "look", "view", "lock", "panel", "options", "object"])
    names = list(w.camera_view.cameras())
    if step == "shot" and len(names) < 4:
        w.send("create_camera", shot=r.choice(list(SHOTS)))
    elif step == "look":
        w.act_look_through.trigger()
    elif step == "view":
        w.act_camera_to_view.trigger()
    elif step == "lock":
        w.act_camera_lock.trigger()
    elif step == "panel" and w.stage is not None:
        w.toggle_drawer("Cameras", r.random() < 0.6)
    elif step == "options":
        w.send("set_view_settings", settings=r.choice([{"thirds": True}, {"safe": True}, {"sharp": r.choice(["off", "highlight", "blur"])},
                                                       {"crop": "2.39"}]))
    elif step == "object":
        found = w.engine.scene.object_names()
        if found:
            w._graph_edit("set_object_props", name=r.choice(found), values=r.choice([
                {"show_name": True}, {"show_axes": True}, {"display_as": r.choice(["TEXTURED", "WIRE", "BOUNDS"])}, {"show_in_front": True},
                {"motion_path": True}, {"held_frames": r.choice([1, 2, 3])}, {"show_viewport": r.random() < 0.7}]))


def a_scene_window(r, w):
    """Add a ready window, or a part to one there is: move one, take one out, write in one of its boxes."""
    from PySide6.QtWidgets import QPushButton

    from orrunfx.app.widgets import LinesEdit
    from orrunfx.core.window_presets import WINDOWS
    from orrunfx.core.windows import LOOKS

    there = [b for b in w.findChildren(QPushButton) if b.objectName().startswith(("windowAdd_", "windowMove_", "windowRemove_")) and b.isEnabled()]
    boxes = w.findChildren(LinesEdit)
    if there and r.random() < 0.5:
        r.choice(there).click()
    elif boxes and r.random() < 0.5:
        box = r.choice(boxes)
        box.setPlainText(r.choice(["", "a | b\n# c", "[b]x[/] :heart:\n---", "{a}", "{", "12 -> 15"]))
        box.commit()
    else:
        w.add_window(r.choice(list(WINDOWS)), r.choice(["", *LOOKS]))


def a_ocean(r, w):
    """Add a piece of open sea (it says so and does nothing while the scene has a tank). Skipped as water is."""
    import importlib.util

    if importlib.util.find_spec("slangpy") is None:
        return
    w.add_ocean()


def a_river(r, w):
    """Add a river's spring (it says so and does nothing beside a tank or other water). Skipped as water is."""
    import importlib.util

    if importlib.util.find_spec("slangpy") is None:
        return
    w.add_river()


def a_flags(r, w):
    """Toggle display, bypass and template flags by strip, hotkey and command, then scrub, as a TD would."""
    nodes = list(w.engine.scene.graph["nodes"])
    if not nodes:
        return
    k = r.choice(nodes)
    flag = r.choice(["display", "bypass", "template"])
    op = r.choice(["toggle", "toggle", "hotkey", "scrub", "status"])
    if op == "toggle":
        w.toggle_flag(k, flag)
    elif op == "hotkey":
        w.node_view.select_node(k)
        w._on_graph_node(k)
        w.node_view.setFocus()
        QTest.keyClick(w.node_view, {"bypass": Qt.Key_Q, "template": Qt.Key_W, "display": Qt.Key_R}[flag])
    elif op == "scrub":
        w.go_to(r.randint(0, 48))
    else:
        w._refresh_flags()


def a_handles(r, w):
    """Select a node with handles, switch handles, and drag parts with the mouse, as an artist would."""
    from orrunfx.core import handles as H

    nodes = [k for k, n in w.engine.scene.graph["nodes"].items() if H.specs(n["type"])]
    if not nodes:
        w._graph_edit("create_node", type=r.choice(["grid", "sphere_mesh", "box_mesh", "line", "transform_geometry"]))
        return
    k = r.choice(nodes)
    w._on_graph_node(k)
    if w.handle_buttons and r.random() < 0.4:
        r.choice(w.handle_buttons).click()
    if not w.viewport.handles:
        return
    vp = w.viewport
    a = rand_point(r, vp)
    QTest.mousePress(vp, Qt.LeftButton, pos=a)
    for _ in range(r.randint(1, 6)):
        QTest.mouseMove(vp, rand_point(r, vp))
    QTest.mouseRelease(vp, Qt.LeftButton, pos=rand_point(r, vp))
    if r.random() < 0.3:  # straight at a part, so the drag code runs often
        g = vp.handles[0] if vp.handles else None
        if g is not None and "parts" in g.desc:  # (a lamp's or a moon's is dragged by the light tools)
            part = r.choice(g.desc["parts"])
            w._on_handle(g, part, {"by": [r.uniform(-0.3, 0.3) for _ in range(3)]} if g.desc["kind"] != "rotate"
                         else {"by": r.uniform(-90, 90)}, r.random() < 0.5)


def a_pose(r, w):
    """Pose a character on its body: Pose tool, drag a joint, key, rest, mirror (the A6 control rig)."""
    chars = [n for n in w.engine.scene.object_names() if w.engine.get_object(n).get("kind") == "character"]
    if not chars:
        return
    w.selected = w.viewport.selected = r.choice(chars)
    w._fill_props()
    w.rig.set_on(r.random() < 0.85)
    g = next((g for g in w.viewport.handles if getattr(g, "rig", False)), None)
    if g is None:
        return
    op = r.choice(["drag", "drag", "look", "key", "rest", "mirror", "flip", "cancel", "pin", "tween", "live", "bake",
                   "hold", "ghost", "accept", "switch", "turn", "page", "page", "page", "head", "hand", "breath", "drivers", "creature",
                   "lead", "lead", "joints", "weights"])
    parts = [p for p in w.rig.controls if p in w.rig.positions]
    if op in ("drag", "look") and parts:
        part = r.choice(parts if op == "drag" else [p for p in parts if p not in w.rig.ends] or parts)
        g.hot = part
        for i in range(r.randint(1, 4)):
            w._on_handle(g, part, {"by": [r.uniform(-0.4, 0.4) for _ in range(3)]}, i == 3)
        if w.rig.dragging:
            w._on_handle(g, part, {"by": [0.0, 0.0, 0.0]}, r.random() < 0.7) if r.random() < 0.5 else w._cancel_handle(g)
    elif op == "turn" and parts:  # the rings of a picked joint, about its axes, the view or freely
        w.rig.pick(r.choice(parts))
        rings = sorted({s.part for s in g.shapes(w.viewport.camera, w.viewport.height()) if s.part.startswith("turn:")})
        if rings:
            g.hot = part = r.choice(rings)
            for i in range(r.randint(1, 3)):
                w._on_handle(g, part, {"by": r.uniform(-90, 90)}, i == 2)
            if w.rig.dragging:
                w._cancel_handle(g)
    elif op == "page" and parts:  # anything on the Pose page, for a joint, a hand or a foot
        page = w.pose_page
        w.rig.pick(r.choice(parts))
        w.__dict__["_open_bone_made"] = r.random() < 0.5
        page.reload()
        if w.rig.curves and r.random() < 0.4:  # a point that bends a run of bones
            p = r.choice([p for ps in w.rig.curves.values() for p in ps])
            for final in (False, True):
                w.rig.on_drag(None, p, {"by": [r.uniform(-0.2, 0.2) for _ in range(3)]}, final)
            return
        if r.random() < 0.05:
            page.on_btn.click()
            return
        seen = [c for kind in (QPushButton, QSlider, QComboBox, QDoubleSpinBox) for c in page.findChildren(kind)
                if c.objectName().startswith(("rig_", "bone_made_", "bone_curve_")) and c.isEnabled() and c.objectName() != "rig_motion_pick"]  # (it opens a file box)
        c = r.choice(seen) if seen else None
        if isinstance(c, QPushButton) and c.menu() is not None:  # (a click would wait in the menu)
            page.fill_groups(c.menu())
            acts = [a for a in c.menu().actions() if a.isEnabled() and a.isCheckable()]
            acts += [a for s in c.menu().actions() if s.menu() is not None for a in s.menu().actions()]
            if acts:
                r.choice(acts).trigger()
            elif (joint := w.rig.joint_of(w.rig.part)) is not None:
                w.engine.rig_setup(w.rig.name, groups={"Mine": [joint]})
        elif isinstance(c, QPushButton):
            c.click()
        elif isinstance(c, QComboBox):
            c.setCurrentIndex(r.randrange(c.count()))
            c.activated.emit(c.currentIndex())
        elif isinstance(c, QSlider):
            c.setSliderDown(True)
            c.setValue(r.randint(c.minimum(), c.maximum()))
            c.setSliderDown(False)
        elif c is not None:
            c.setValue(r.uniform(-90, 90))
            c.editingFinished.emit()
    elif op == "lead":  # hands and feet (IK), their aims, and the ring on the ground
        limb = r.choice(sorted(w.rig.led) or [None])
        if limb is not None and r.random() < 0.5:
            w.rig.lead(limb, r.choice([0.0, 0.4, 1.0]), r.choice([None, *w.pose_page.followed(limb)]), r.random() < 0.3)
        elif w.rig.extra:
            part = r.choice(sorted(w.rig.extra))
            g.hot = part
            for i in range(r.randint(1, 3)):
                turn = part.endswith(":turn")
                w._on_handle(g, part, {"by": r.uniform(-90, 90) if turn else [r.uniform(-0.4, 0.4) for _ in range(3)]}, i == 2)
            if w.rig.dragging:
                w._cancel_handle(g)
    elif op == "joints":  # the list of joints: search it, pick in it, close a row
        w.pose_page.reload()
        for t in w.pose_page.findChildren(JointTree):
            t.find.setText(r.choice(["", "", "left", "thumb", "nothing like it"]))
            it = t.items[r.choice(list(t.items))]
            t.tree.setCurrentItem(it) if r.random() < 0.7 else it.setExpanded(not it.isExpanded())
    elif op == "weights":  # the brush for the skin weights: a few strokes, a setting, a tool, and mostly away again
        w.weights.toggle(True)
        p, v = w.weights, w.viewport
        for _ in range(r.randint(1, 3) if p.on else 0):
            x, y = r.uniform(0.3, 0.7) * v.width(), r.uniform(0.15, 0.85) * v.height()
            mods = r.choice([Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier])
            QTest.mousePress(v, Qt.MouseButton.LeftButton, mods, QPoint(int(x), int(y)))
            QTest.mouseMove(v, QPoint(int(x + r.uniform(-60, 60)), int(y + r.uniform(-60, 60))))
            if r.random() < 0.2:
                p.key(Qt.Key.Key_Escape, False)
            QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=QPoint(int(x), int(y)))
            p.key(r.choice([Qt.Key.Key_X, Qt.Key.Key_I, Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight]), False)
        if p.on:
            p.how = r.choice(["add", "subtract", "set", "smooth"])
            p.pick(r.choice(p.net.joints))
            if r.random() < 0.5:
                p._run(*r.choice([("smooth", {"amount": 0.3}), ("mirror", {"side": r.choice("lr")}), ("limit", {"amount": 4}), ("restore", {}),
                                  ("invert", {"joint": p.joint}), ("envelope", {"joint": p.joint})]))  # fmt: skip
            if r.random() < 0.8:
                p.toggle(False)
    elif op == "head":  # the face in its own window: a dot, a slider, a ready face, a mouth, blinks
        w.show_head()
        h = w.head_window
        if h.face is not None:
            k = r.random()
            if k < 0.35:
                d = h.pad.held = r.choice(list(h.pad.at))
                h.pad.go(d, r.uniform(-2, 2), r.uniform(-2, 2), False)
                h.pad.held = None
                h._keep() if r.random() < 0.8 else h.close()
            elif k < 0.6:
                h.both.setChecked(r.random() < 0.5)
                h.sliders[r.choice(list(h.sliders))].setValue(r.randint(0, 100))
            elif k < 0.85:
                h.how.setValue(r.randint(0, 100))
                h.tiles[r.choice(list(h.tiles))].click()
            else:
                h.crease_at.setCurrentIndex(r.randrange(h.crease_at.count()))
                r.choice([h.crease, h.crease_one, h.crease_curve]).setValue(r.randint(0, 200))
                r.choice([h.rest, h.blink, h.refresh, h.close, h.drop_btn.click])()
    elif op == "hand":
        w.show_hand(r.choice(["l", "r", None]))
        h = w.hand_window
        if h.lim is not None:
            h.both.setChecked(r.random() < 0.5)
            r.choice([*h.side_btns.values(), *h.face_btns.values()]).click()
            k = r.random()
            if k < 0.4 and h.pad.at and h.side in h.drawers:
                h._drag(r.choice(list(h.pad.at)), r.uniform(-90, 90), r.uniform(-90, 90))
                h._end()
            elif k < 0.7:
                h.sliders[r.choice(list(h.sliders))].setValue(r.randint(-100, 100))
            elif k < 0.9:
                h.tiles[r.choice(list(h.tiles))].click()
            else:
                h.close()
    elif op == "breath":
        w.show_breath()
        h = w.breath_window
        if h.got:
            buttons = [h.on, h.running, h.hands, h.hold_full, h.hold_empty, h.sigh, h.end, h.off, *h.words.values(), *h.keys.values()]
            k = r.random()
            if k < 0.45:
                s = h.sliders[r.choice(list(h.sliders))]
                s.setValue(r.randint(s.minimum(), s.maximum()))
            elif k < 0.9:
                b = r.choice(buttons)
                if b.isEnabled():
                    b.click()
            else:
                r.choice([h._usual, h.reload, h.close])()
    elif op == "creature":
        w.act_make_posable.trigger()
        h = w.creature_window
        k = r.random()
        if k < 0.25 and not w.busy:  # a tapered post, big enough for a tentacle
            path = Path(tempfile.gettempdir()) / "orrun-monkey-post.obj"
            ring = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 10, endpoint=False)]
            pts = [(x * (0.1 - 0.004 * i), y * (0.1 - 0.004 * i), 0.1 * i) for i in range(13) for x, y in ring]
            quads = [(i * 10 + j, i * 10 + (j + 1) % 10, i * 10 + 10 + (j + 1) % 10, i * 10 + 10 + j) for i in range(12) for j in range(10)]
            quads += [tuple(range(9, -1, -1)), tuple(range(120, 130))]
            path.write_text("".join("v {:.5f} {:.5f} {:.5f}\n".format(*x) for x in pts) + "".join("f " + " ".join(str(v + 1) for v in q) + "\n" for q in quads))
            h.choose(str(path))
            h.skeleton, h.muscles = r.choice(["tentacle", "tail", "wolf"]), False
            h.make()
        elif k < 0.4:
            h.set_moving(not h.moving)
        elif k < 0.6 and h.made and h.places:
            for final in (False, True):
                h.on_drag(r.choice(list(h.places)), {"by": [r.uniform(-0.1, 0.1) for _ in range(3)]}, final)
        elif k < 0.75 and (boxes := [b for b in h.scroll.findChildren(QComboBox) if b.isEnabled() and b.count()]):
            b = r.choice(boxes)
            b.setCurrentIndex(r.randrange(b.count()))
            b.activated.emit(b.currentIndex())
        elif k < 0.9 and (buttons := [b for b in h.scroll.findChildren(QPushButton) if b.isEnabled() and b.objectName() not in ("creature_file", "creature_make")]):
            r.choice(buttons).click()
        else:
            h.close()
    elif op == "drivers":
        w.show_drivers()
        h = w.driver_window
        if h.c is not None:
            k = r.random()
            if k < 0.15:
                h.add_bump()
            elif k < 0.3:
                h.add()
            elif k < 0.6 and (boxes := [b for b in h.scroll.findChildren(QComboBox) if b.isEnabled() and b.count()]):
                b = r.choice(boxes)
                b.setCurrentIndex(r.randrange(b.count()))
                b.activated.emit(b.currentIndex())
            elif k < 0.75 and (boxes := h.scroll.findChildren(QDoubleSpinBox)):
                b = r.choice(boxes)
                b.setValue(r.uniform(-5, 95))
                b.editingFinished.emit()
            elif k < 0.95 and (boxes := [b for b in h.scroll.findChildren(QPushButton) if b.isEnabled() and "file" not in b.objectName() and "save" not in b.objectName()]):
                r.choice(boxes).click()
            else:
                h.close()
    elif op == "cancel":
        w._cancel_handle(g)
    elif op == "pin" and parts:  # click a joint: pin it, or let it go
        w._on_handle(g, r.choice(parts), {"click": True}, True)
        if r.random() < 0.3:
            w.rig.clear_pins()
    elif op == "switch":  # whole body or one limb; keys that fill their in-betweens
        w.rig.whole, w.rig.live = r.random() < 0.7, r.random() < 0.5
    elif op == "tween":
        w.rig.show_tween(r.uniform(-0.2, 1.2))
        if r.random() < 0.6:
            w.rig.key_tween(r.uniform(0.0, 1.0))
    elif op == "live":
        w.rig.fill_all(r.random() < 0.7)
    elif op == "bake":
        w.rig.bake()
    elif op == "hold":
        w.rig.set_hold(r.choice(["auto", "hold", "free"]))
    elif op == "ghost":
        w.rig.set_ghost(not w.rig.ghost_on)
    elif op == "accept":
        w.rig.accept_ghost() if r.random() < 0.6 else w.rig.drop_ghost()
    elif op in ("key", "rest", "mirror", "flip"):
        {"key": w.rig.key, "rest": w.rig.reset, "mirror": w.rig.mirror, "flip": w.rig.flip}[op]()


def a_late_results(r, w):
    """Ask a worker for something, then make the answer stale before it lands (issue 388's pattern): pose with the
    live skin and at once turn the tool off, move the selection or switch the skin off; or toggle a flag and
    scrub at once so a geometry job is overtaken. A result must land on the GUI thread or be dropped, never
    reach what is gone (app/ui_results.py; ORRUNFX_CHECK_THREADS raises on a delivery off the GUI thread)."""
    from PySide6.QtWidgets import QApplication

    op = r.choice(["pose_off", "pose_deselect", "pose_flesh_off", "flags_scrub"])
    if op == "flags_scrub":
        nodes = list(w.engine.scene.graph["nodes"])
        if nodes:
            w.toggle_flag(r.choice(nodes), r.choice(["display", "template"]))
            w.go_to(r.randint(0, 48))
        QApplication.processEvents()
        return
    chars = [n for n in w.engine.scene.object_names() if w.engine.get_object(n).get("kind") == "character"]
    if not chars:
        return
    w.selected = w.viewport.selected = r.choice(chars)
    w._fill_props()
    w.rig.set_on(True)
    w.rig.set_flesh(True)
    g = next((g for g in w.viewport.handles if getattr(g, "rig", False)), None)
    parts = [p for p in w.rig.controls if p in w.rig.positions]
    if g is not None and parts:
        part = r.choice(parts)
        g.hot = part
        w._on_handle(g, part, {"by": [r.uniform(-0.3, 0.3) for _ in range(3)]}, True)
    if op == "pose_off":
        w.rig.set_on(False)
    elif op == "pose_deselect":
        w.selected = w.viewport.selected = None
        w._fill_props()
    else:
        w.rig.set_flesh(False)
    for _ in range(r.randint(0, 5)):  # sometimes the stale answer lands at once, sometimes later
        QApplication.processEvents()


def a_dope(r, w):
    """Animate a character (A7): Dope Sheet key moves, copies, mirrored pastes and deletes, several keys moved,
    stretched and deleted at once, onion skins, live skin, the pose library (blended, and other bodies'); a limb's
    keys on their own, muscle channels (Lens, Dope Sheet, effort from motion), skin ghosts and playblasts."""
    chars = [n for n in w.engine.scene.object_names() if w.engine.get_object(n).get("kind") == "character"]
    if not chars:
        return
    w.selected = w.viewport.selected = r.choice(chars)
    w._fill_props()
    w._refresh_dope()
    d, name = w.scene_dope.sheet, w.selected
    m = d.model
    top = ("node", name, "")

    def pick(row):  # select one of the row's keys
        ks = [k[0] for k in m.keys_in(row, -1e9, 1e9)]
        f = r.choice(ks) if ks else None
        if f is not None:
            m.select(row, f, False)
        return f

    op = r.choice(["move", "copy", "mirror", "delete", "many", "seek", "onion", "flesh", "save", "apply", "remove",
                   "limb", "muscle", "motion", "ghosts", "playblast", "mocap", "mark", "search", "bend"])
    limbs = m.bodies[name].limbs if name in m.bodies else []
    if op == "limb" and limbs:  # a limb's row: open it, and move or delete that limb's part of a key
        g = r.choice(limbs)
        row = ("joint", name, g["joints"][0]) if len(g["joints"]) == 1 else ("group", name, g["name"])
        d.toggle(row)
        f = pick(row)
        if f is not None:
            if r.random() < 0.3:
                d.delete_selected()
            else:
                w.slider.setValue(r.randint(0, w.slider.maximum()))
                d.to_playhead(f, copy=r.random() < 0.5)
        return
    if op == "mark":  # a key becomes a breakdown, or a key again
        if pick(top) is not None:
            d.mark(r.choice(["breakdown", None]))
        return
    if op == "search":
        w.scene_dope.search.setText(r.choice(["", "arm", "root", "zz"]))
        d.grab()
        return
    if op == "bend":  # pull a handle in the Curves editor
        from orrunfx.anim import curve as C

        w.rig.joint = r.choice([*w.rig.controls, None]) if w.rig.controls else None
        w._refresh_anim()
        chans = [c for c, x in w.curves.channels.items() if x["keys"] and not x.get("expression")]
        if chans and w.curves.node == name:
            c = r.choice(chans)
            ks = w.curves.channels[c]["keys"]
            i = r.randrange(len(ks))
            for side, (dx, dy) in C.handles_at(ks, i).items():
                w.curves.keysEdited.emit(name, c, C.with_handle(ks, i, side, dx, dy + r.uniform(-5, 5), r.random() < 0.7))
                break
        return
    if op == "muscle":  # key a muscle by hand (Lens), or edit its Dope Sheet row
        w.rig.joint = r.choice([*w.rig.controls, None]) if w.rig.controls else None
        ms = w.rig.muscles()[:8]
        keyed = [ch for n, ch in m.channels if n == name and ch.startswith("muscle:")]
        if ms and (r.random() < 0.6 or not keyed):
            w.rig.key_muscle(r.choice(ms), r.random())
        elif keyed:
            f = pick(("chan", name, r.choice(keyed)))
            d.delete_selected() if r.random() < 0.5 else d.to_playhead(f, copy=True)
        return
    if op == "motion":
        w.rig.set_from_motion(not w.rig.from_motion())
        return
    if op == "ghosts":
        w.rig.set_onion_count(r.randint(1, 3))
        return
    if op == "mocap":  # motion capture (A8): read a BVH or USD file, change a limb's mapping or the
        # follow-through, import every few frames
        name = w.selected
        if w.rig.motion_for(name) is None or r.random() < 0.3:
            clip = r.choice(["biped_walk.bvh", "biped_walk.usda"])
            w.rig.pick_motion(name, str(Path(__file__).parent.parent / "data" / "motion" / clip))
        m = w.rig.motion_for(name)
        if m is None:
            return
        if m["target"] and r.random() < 0.5:
            t = r.choice(m["target"])
            extra = ["follow"] if t["kind"] == "arm" else []
            w.rig.map_limb(t["key"], r.choice([None, *[s["key"] for s in m["source"] if s["kind"] == t["kind"]], *extra]), r.choice([0.0, 0.25, 0.5]))
        if r.random() < 0.3:
            w.rig.set_follow(r.choice([0.0, 0.3, 0.5, 1.0]))
        if r.random() < 0.2:
            w.rig.auto_map()
        w.slider.setValue(r.randint(0, w.slider.maximum()))
        w.rig.import_motion(r.choice([1, 2, 4]))
        return
    if op == "playblast":  # a short one, sometimes stopped part way
        import tempfile

        from orrunfx.app.playblast import Playblast

        f = r.randint(0, max(0, w.slider.maximum() - 2))
        pb = Playblast(w, f, f + 2, tempfile.mkdtemp(prefix="orrun-pb-"), r.choice(["pose", "cache"]))
        pb.run()
        if r.random() < 0.3:
            pb.cancel()
        return
    if op in ("move", "copy", "mirror", "delete"):
        f = pick(top)
        if f is None:
            return
        if op == "delete":
            d.delete_selected()
        else:
            w.slider.setValue(r.randint(0, w.slider.maximum()))
            if op == "mirror":
                d.on_mirror(name, f, float(w.slider.value()))
            else:
                d.to_playhead(f, copy=op == "copy")
    elif op == "many":
        d.select_all()
        if r.random() < 0.2:
            d.delete_selected()
        elif r.random() < 0.5:
            d.move_keys(r.choice([-1, 1]) * r.randint(1, 12))
        else:
            d.scale(r.uniform(0.3, 2.5))
    elif op == "seek":
        d.on_seek(r.randint(0, w.slider.maximum()))
    elif op == "onion":
        w.rig.set_onion(not w.rig.onion)
    elif op == "flesh":
        w.rig.set_flesh(not w.rig.flesh_on)
    elif w.rig.on and w.rig.name and "tests/data" not in str(w.rig.package).replace("\\", "/"):
        names = w.rig.poses()  # (a package in the repo's test data never gets a library file)
        if op == "save":
            w.rig.save_pose(r.choice(["a", "b", "reach"]))
        elif op == "apply" and (names or w.rig.other_poses()):
            label, source = r.choice([(n, None) for n in names] + w.rig.other_poses())
            w.rig.apply_pose(label, r.choice([1.0, r.random()]), source)
        elif names:
            w.rig.delete_pose(r.choice(names))


def a_metal_sheet(r, w):
    """Add a metal sheet (the "metal" solver), or select and delete one."""
    sheets = [m.name for m in w.engine.scene.metal_sheets]
    if sheets and r.random() < 0.5:
        w.node_view.select_node(None)
        w.select(r.choice(sheets))
        w.delete_selected()
    else:
        w.add_object("metal_sheet")


def a_assets(r, w):
    """Package a few nodes as an asset, add it, unpack it, as a TD tidying a network would."""
    from orrunfx.core import assets as AS

    nodes = w.engine.scene.graph["nodes"]
    packable = [k for k, n in nodes.items() if G.type_for(n).category in AS.INSIDE and not G.type_for(n).makes]
    op = r.choice(["package", "package", "unpack", "add", "menu"])
    if op == "package" and packable:
        sel = r.sample(packable, min(len(packable), r.randint(1, 3)))
        w.package_asset(sel, name=r.choice(["Rocks", "Lift", "Tidy", "Rocks"]))
    elif op == "unpack":
        assets = [k for k, n in nodes.items() if AS.is_asset(n["type"])]
        if assets:
            w.node_view.unpackRequested.emit(r.choice(assets))
    elif op == "add":
        types = [t for t in G.NODE_TYPES if AS.is_asset(t)]
        if types:
            w._graph_edit("create_node", type=r.choice(types))
    else:
        if packable:
            w.node_view.select_node(r.choice(packable))
        w.node_view.add_menu().deleteLater()


def a_edit_mode(r, w):
    """Edit mode on a field (M1, M2 cages): Tab in, pick elements, run a tool with typed numbers or cancel it,
    knife clicks, the pies, proportional editing, repair ops, Back to Parametric, Tab out. Refusals (an inset
    wider than its face, a bridge of one face) are expected and must not desync."""
    from orrunfx.fields.edit_commands import EDIT_COMMANDS  # noqa: F401 - the app imports it too

    em = w.edit_mode
    g = w.engine.scene.graph
    if em.mode != "edit":
        fields = [k for k, n in g["nodes"].items() if n["type"] in ("field_box", "field_cylinder", "field_edit")]
        if not fields:
            w._graph_edit("create_node", type="field_box", name="mk_hull")
            return
        if g.get("display") not in fields:
            w._graph_edit("set_node_flag", node=r.choice(fields), flag="display")
            return
        w.viewport.setFocus()
        QTest.keyClick(w.viewport, Qt.Key_Tab)
        return
    vp = w.viewport
    vp.setFocus()
    step = r.choice(["pick", "pick", "mode", "tool", "tool", "cage", "select", "repair", "panel", "menu", "out", "undo"])
    if step == "pick":
        feats = em.pickable()
        if feats:
            em.select([r.choice(feats).name], r.choice(["set", "add"]))
    elif step == "mode":
        QTest.keyClick(vp, r.choice([Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4]))
    elif step == "menu":  # a row of the Select, Mesh, Vertex, Edge or Face menu that fits what is picked
        w.edit_menus.fit()
        rows = [a for a, *_ in w.edit_menus.rows if a.isEnabled() and "…" not in a.text()]  # "…" opens a pie: the "cage" step does
        r.choice(rows).trigger()
        if em.modal is not None:
            QTest.keyClick(vp, r.choice([Qt.Key_Return, Qt.Key_Escape]))
    elif step == "tool":
        key, mod = r.choice([(Qt.Key_G, Qt.NoModifier), (Qt.Key_E, Qt.NoModifier), (Qt.Key_I, Qt.NoModifier),
                             (Qt.Key_B, Qt.ControlModifier), (Qt.Key_R, Qt.ControlModifier), (Qt.Key_S, Qt.NoModifier),
                             (Qt.Key_R, Qt.NoModifier), (Qt.Key_V, Qt.NoModifier), (Qt.Key_X, Qt.NoModifier),
                             (Qt.Key_X, Qt.ControlModifier), (Qt.Key_E, Qt.ShiftModifier), (Qt.Key_O, Qt.NoModifier),
                             (Qt.Key_O, Qt.ShiftModifier)])
        QTest.keyClick(vp, key, mod)
        if em.modal is not None:
            for ch in r.choice(["2", "0.5", "-1", "", "12"]):
                QTest.keyClick(vp, ch)
            QTest.keyClick(vp, r.choice([Qt.Key_Return, Qt.Key_Return, Qt.Key_Escape]))
    elif step == "cage":  # M2: the knife, the merge / edge / extrude pies
        what = r.choice(["knife", "pie", "pie"])
        if what == "knife":
            QTest.keyClick(vp, Qt.Key_K)
            for _ in range(r.randint(0, 3)):
                QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPoint(r.randrange(max(1, vp.width())),
                                                                        r.randrange(max(1, vp.height()))))  # fmt: skip
            QTest.keyClick(vp, r.choice([Qt.Key_Return, Qt.Key_Escape, Qt.Key_Backspace]))
            if em.modal is not None:
                QTest.keyClick(vp, Qt.Key_Escape)
        else:
            key, mod = r.choice([(Qt.Key_M, Qt.NoModifier), (Qt.Key_E, Qt.ControlModifier), (Qt.Key_E, Qt.AltModifier)])
            QTest.keyClick(vp, key, mod)
            pie = em.pie
            if pie is not None and pie.isVisible():
                QTest.keyClick(pie, r.choice([Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4, Qt.Key_Escape]))
            if em.modal is not None:
                for ch in r.choice(["0.5", "45", ""]):
                    QTest.keyClick(vp, ch)
                QTest.keyClick(vp, r.choice([Qt.Key_Return, Qt.Key_Escape]))
    elif step == "select":
        key, mod = r.choice([(Qt.Key_A, Qt.NoModifier), (Qt.Key_A, Qt.AltModifier), (Qt.Key_Equal, Qt.ControlModifier),
                             (Qt.Key_Minus, Qt.ControlModifier), (Qt.Key_L, Qt.ControlModifier),
                             (Qt.Key_H, Qt.NoModifier), (Qt.Key_H, Qt.AltModifier), (Qt.Key_Z, Qt.AltModifier)])
        QTest.keyClick(vp, key, mod)
    elif step == "repair":
        en = em.edit_node()
        box = getattr(w, "edit_panel", None)
        if en and box is not None and box._ops and box._ops["ops"]:
            i = r.randrange(len(box._ops["ops"]))
            acts = [a for a in box.repair_menu(i).actions() if not a.isSeparator()]
            r.choice(acts).trigger()
    elif step == "panel":  # the Edit panel's buttons: key the op, expand/collapse the chain, insert at the end
        box = getattr(w, "edit_panel", None)
        if box is not None:
            btns = [box.key_btn, box.expand_btn, box.collapse_btn, box.insert_btn, box.param_btn]
            shown = [b for b in btns if b.isVisible() and b.isEnabled()]
            if shown:
                r.choice(shown).click()
    elif step == "undo":
        QTest.keyClick(vp, Qt.Key_Z, Qt.ControlModifier)
    else:
        QTest.keyClick(vp, Qt.Key_Tab)


def a_sculpt_mode(r, w):
    """Sculpt mode (M3): show a Character Body, enter Sculpt, drag strokes across the view, the keys (tissues 1-5,
    N, X, M, F radius, Shift+Space pie), the panel's buttons (brushes, falloff, stamp, mirror, tissues, New Layer,
    Driver), joint handles, undo, Tab out. A stroke that misses the body orbits as usual."""
    sm = w.sculpt_mode
    em = w.edit_mode
    g = w.engine.scene.graph
    if not sm.active:
        bodies = [k for k, n in g["nodes"].items() if n["type"] in ("character_body", "sculpt_layer")]
        if not bodies:
            w._graph_edit("create_node", type="character_body", name="mk_arm")
            return
        if g.get("display") not in bodies:
            w._graph_edit("set_node_flag", node=r.choice(bodies), flag="display")
            return
        em.set_mode("sculpt")
        return
    vp = w.viewport
    vp.setFocus()
    step = r.choice(["stroke", "stroke", "key", "panel", "panel", "joint", "undo", "out"])
    if step == "stroke":
        pts = sm.joints()
        if pts and r.random() < 0.8:  # along a bone, where the body is
            _n, b, par = r.choice(pts)
            a = dict((n, p) for n, p, _ in pts).get(par, b)
            xy, _z = sm._project(np.array([a + (b - a) * t for t in np.linspace(0.2, 0.8, 5)]))
            path = [QPoint(int(x), int(y)) for x, y in xy]
        else:
            path = [QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height()))) for _ in range(4)]
        mod = r.choice([Qt.NoModifier, Qt.NoModifier, Qt.ControlModifier, Qt.ShiftModifier])
        QTest.mousePress(vp, Qt.LeftButton, mod, path[0])
        for q in path[1:]:
            QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q), QPointF(vp.mapToGlobal(q)),
                                                   Qt.NoButton, Qt.LeftButton, mod))  # fmt: skip
        QTest.mouseRelease(vp, Qt.LeftButton, mod, path[-1])
    elif step == "key":
        key, mod = r.choice([(Qt.Key_1, Qt.NoModifier), (Qt.Key_2, Qt.NoModifier), (Qt.Key_3, Qt.NoModifier),
                             (Qt.Key_4, Qt.NoModifier), (Qt.Key_5, Qt.NoModifier), (Qt.Key_N, Qt.NoModifier),
                             (Qt.Key_X, Qt.NoModifier), (Qt.Key_M, Qt.NoModifier), (Qt.Key_F, Qt.NoModifier),
                             (Qt.Key_F, Qt.ShiftModifier), (Qt.Key_Space, Qt.ShiftModifier),
                             (Qt.Key_Escape, Qt.NoModifier)])  # fmt: skip
        QTest.keyClick(vp, key, mod)
        if sm.pie is not None and sm.pie.isVisible():
            QTest.keyClick(sm.pie, r.choice([Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_Escape]))
        if sm.adjust is not None:
            QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPoint(r.randrange(max(1, vp.width())), 10))
    elif step == "panel":
        box = w.sculpt_panel
        if box is not None:
            btns = [*box.brush_buttons.values(), *box.sym_buttons.values(),
                    *box.tissue_buttons.values(), box.new_layer_btn, *box.group_buttons.values(),
                    box.health_btn]
            lists = [c for c in (box.falloff, box.stamp, box.radial_axis, box.driver) if c.isVisible() and c.isEnabled() and c.count()]
            shown = [b for b in btns if b.isVisible() and b.isEnabled()]
            menus = [box.mask_btn.menu(), box.gesture_btn.menu(), box.extract_btn.menu()]
            if box.onto_btn.isVisible():  # the Project brush's targets, filled as the menu opens
                box.onto_menu.aboutToShow.emit()
                menus.append(box.onto_btn.menu())
            if r.random() < 0.3:  # the Mask, Gesture and Extract menus
                acts = [a for a in r.choice(menus).actions() if not a.isSeparator()]
                if acts:
                    r.choice(acts).trigger()
            elif lists and r.random() < 0.2:
                c = r.choice(lists)
                c.setCurrentIndex(r.randrange(c.count()))
                c.activated.emit(c.currentIndex())
            elif r.random() < 0.15:  # the stroke fields
                f = r.choice([box.stabilize, box.jitter, box.tiles, box.radial])
                f.committed.emit(r.uniform(f.spec.min, min(f.spec.max, 4)))
            elif shown:
                r.choice(shown).click()
    elif step == "joint":
        pts = sm.joints()
        if pts:
            _n, b, _par = r.choice(pts)
            xy, _z = sm._project(b[None])
            q0 = QPoint(int(xy[0, 0]), int(xy[0, 1]))
            q1 = q0 + QPoint(r.randint(-40, 40), r.randint(-40, 40))
            QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, q0)
            QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q1), QPointF(vp.mapToGlobal(q1)),
                                                   Qt.NoButton, Qt.LeftButton, Qt.NoModifier))  # fmt: skip
            QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, q1)
    elif step == "undo":
        QTest.keyClick(vp, Qt.Key_Z, Qt.ControlModifier)
    else:
        QTest.keyClick(vp, Qt.Key_Tab)


def a_draw_modes(r, w):
    """Curve and Retopo mode: enter one on the shown field, click points on the view, the keys (E S X C V R T W A for
    curves and NURBS surfaces; R M O X U Backspace for retopo), the boxes' buttons, a drag of a point, undo, Tab out."""
    em = w.edit_mode
    g = w.engine.scene.graph
    mode = em.mode if em.mode in ("curve", "retopo") else None
    if mode is None:
        fields = [k for k, n in g["nodes"].items() if n["type"] in ("field_sphere", "field_box", "field_spline",
                                                                     "field_nurbs_surface")]
        if not fields:
            w._graph_edit("create_node", type="field_sphere", name="mk_ball", params={"radius": 0.2})
            return
        if "mk_leaf" not in g["nodes"]:
            w._graph_edit("create_node", type="field_nurbs_surface", name="mk_leaf", params={})
            return
        if g.get("display") not in fields:
            w._graph_edit("set_node_flag", node=r.choice(fields), flag="display")
            return
        em.set_mode(r.choice(["curve", "retopo"]))
        return
    m = w.curve_mode if mode == "curve" else w.retopo_mode
    vp = w.viewport
    vp.setFocus()
    step = r.choice(["click", "click", "click", "key", "panel", "drag", "undo", "out"])
    q = QPoint(r.randrange(vp.width() // 4, max(vp.width() // 4 + 1, 3 * vp.width() // 4)),
               r.randrange(vp.height() // 4, max(vp.height() // 4 + 1, 3 * vp.height() // 4)))  # fmt: skip
    if step == "click":
        QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, q)
    elif step == "key":
        keys = ([Qt.Key_E, Qt.Key_S, Qt.Key_X, Qt.Key_C, Qt.Key_V, Qt.Key_R, Qt.Key_T, Qt.Key_W, Qt.Key_A,
                 Qt.Key_Escape]
                if mode == "curve" else [Qt.Key_R, Qt.Key_M, Qt.Key_O, Qt.Key_X, Qt.Key_U, Qt.Key_Backspace,
                                           Qt.Key_Escape])
        QTest.mouseMove(vp, q)
        QTest.keyClick(vp, r.choice(keys), r.choice([Qt.NoModifier, Qt.NoModifier, Qt.ShiftModifier]))
    elif step == "panel" and m.panel is not None:
        shown = [b for b in m.panel.buttons.values() if b.isVisible() and b.isEnabled()]
        if shown:
            r.choice([b for b in shown if b.objectName() != "retopoBtn_export"] or shown).click()
    elif step == "drag":
        q1 = q + QPoint(r.randint(-40, 40), r.randint(-40, 40))
        QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, q)
        QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q1), QPointF(vp.mapToGlobal(q1)),
                                               Qt.NoButton, Qt.LeftButton, Qt.NoModifier))  # fmt: skip
        QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, q1)
    elif step == "undo":
        QTest.keyClick(vp, Qt.Key_Z, Qt.ControlModifier)
    else:
        QTest.keyClick(vp, Qt.Key_Tab)


def a_land_draw(r, w):
    """Your own maps and drawing on the land: add a map in the Build panel's settings, rename and join it, pick what to draw on,
    every tool with drags and clicks on the map card and in the shot, its keys, the numbers, End line / Delete / Clear all,
    undo, the Lens's Plant section, and Plant mode's strokes, keys and box."""
    pen, g = w.land_pen, w.engine.scene.graph
    maps = [k for k, n in g["nodes"].items() if n["type"] in ("own_map", "scatter_things")]
    if maps and "monkey_crates" not in g["nodes"] and r.random() < 0.2:  # something scattered, for the same tools
        w._graph_edit("create_node", type="box_mesh", name="monkey_crate")
        w._graph_edit("create_node", type="scatter_things", name="monkey_crates", params={"density": 0.02, "size": 40.0})
        w._graph_edit("connect", source="monkey_crate", output="geometry", target="monkey_crates", input="things")
        w._graph_edit("set_node_flag", node="monkey_crates", flag="display")
        return
    if not maps:
        w.terrain_panel.maps.add(r.choice(["Old roads", "Magic", "été"]))
        return
    step = r.choice(["on", "tool", "card", "card", "shot", "shot", "key", "numbers", "button", "settings", "undo", "plant"])
    if step == "on":
        pen.set_target(r.choice([*maps, *maps, None]))
        if pen.on() and r.random() < 0.5 and w.edit_mode.mode != "land":
            w.edit_mode.set_mode("land")
    elif step == "tool" and w.land_mode.panel is not None:
        r.choice(list(w.land_mode.panel.bar.tool_buttons.values())).click()
    elif step in ("card", "shot"):
        t = getattr(w, "map_card", None) if step == "card" else w.viewport
        t = t.canvas if step == "card" and t is not None else t
        if t is None or not t.isVisible() or (step == "shot" and w.edit_mode.mode != "land"):
            return
        q = QPoint(r.randrange(max(1, t.width())), r.randrange(max(1, t.height())))
        q1 = q + QPoint(r.randint(-60, 60), r.randint(-60, 60))
        QTest.mousePress(t, Qt.LeftButton, Qt.NoModifier, q)
        QApplication.sendEvent(t, QMouseEvent(QEvent.MouseMove, QPointF(q1), QPointF(t.mapToGlobal(q1)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))  # fmt: skip
        QTest.mouseRelease(t, Qt.LeftButton, Qt.NoModifier, q1)
        if r.random() < 0.2:
            QTest.mouseDClick(t, Qt.LeftButton, Qt.NoModifier, q1)
    elif step == "key" and w.edit_mode.mode == "land":
        w.viewport.setFocus()
        QTest.keyClick(w.viewport, r.choice([Qt.Key_A, Qt.Key_B, Qt.Key_L, Qt.Key_O, Qt.Key_V, Qt.Key_E, Qt.Key_X, Qt.Key_P, Qt.Key_Comma, Qt.Key_Period, Qt.Key_Return, Qt.Key_Escape, Qt.Key_BracketLeft, Qt.Key_BracketRight, Qt.Key_Tab]))
    elif step == "numbers" and w.land_mode.panel is not None:
        r.choice(list(w.land_mode.panel.bar.boxes.values())).setValue(r.choice([0.0, 0.3, 1.0, 40.0, 1e9]))
    elif step == "button" and w.land_mode.panel is not None:
        r.choice(list(w.land_mode.panel.bar.buttons.values())).click()
    elif step == "settings":
        r.choice([lambda: w._graph_edit("set_node_param", name=maps[0], param="join", value=r.choice(["add", "strongest"])),
                  lambda: w._graph_edit("set_node_param", name=maps[0], param="name", value=r.choice(["Paths", "x"])),
                  lambda: w._graph_edit("delete_node", name=maps[-1])])()
    elif step == "undo":
        w._graph_edit("undo")
    elif step == "plant":
        if "mk_plant" not in g["nodes"]:
            w._graph_edit("create_node", type="plant", name="mk_plant", params={"species": r.choice(["oak", "fern", "spruce"])})
            return
        if r.random() < 0.2:
            w.send("plants_wind", node="mk_plant") if r.random() < 0.7 else w._graph_edit("create_force", preset="wind", name="mk_gale")
            return
        if w.edit_mode.mode == "plant":  # shape it: strokes, keys, the box's buttons
            m, vp = w.plant_mode, w.viewport
            do = r.choice(["stroke", "stroke", "key", "clear", "numbers"])
            if do == "stroke":
                q = QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height())))
                q1 = q + QPoint(r.randint(-90, 90), r.randint(-90, 90))
                QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, q)
                QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q1), QPointF(vp.mapToGlobal(q1)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))  # fmt: skip
                QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, q1)
            elif do == "key":
                QTest.keyClick(vp, r.choice([Qt.Key_B, Qt.Key_T, Qt.Key_BracketLeft, Qt.Key_BracketRight, Qt.Key_Escape, Qt.Key_Tab]))
            elif m.panel is not None:
                m.panel.clear.click() if do == "clear" else r.choice(list(m.panel.boxes.values()))[1].setValue(r.choice([0.0, 0.3, 1.0, 1e9]))
            return
        if r.random() < 0.3:
            if "mk_grown" not in g["nodes"]:
                w._graph_edit("create_node", type="grow_plant", name="mk_grown", params={"level": "far"})
                w._graph_edit("connect", source="mk_plant", output="plant", target="mk_grown", input="plant")
                return
            w.plant_mode.node = "mk_plant"
            w.edit_mode.set_mode("plant")
            return
        w.pick_node("mk_plant")
        pp = getattr(w, "plant_panel", None)
        if pp is None:
            return
        try:
            if r.random() < 0.25:
                (pp.wind_btn if r.random() < 0.5 or not hasattr(pp, "shape_btn") else pp.shape_btn).click()
                return
            r.choice(list(pp.parts.values())).toggle.toggle()
            if pp.rows:
                row = r.choice(list(pp.rows.values()))
                row.back.click() if r.random() < 0.3 else row.boxes and hasattr(row.boxes[0], "setValue") and row.boxes[0].setValue(r.choice([0.0, 0.5, 1.0, -3.0]))
        except RuntimeError:  # the section was made again meanwhile
            return


def a_parts(r, w):
    """The Parts workspace: on a small hull, panels, cuts, bolts, ribs and hinges drawn anywhere, settings, every button, pulling
    apart, keys and undo, while the rest of the app goes on."""
    from orrunfx.app.parts_mode import TOOLS

    m, vp = w.parts_mode, w.viewport
    if not m.active:
        if "mk_hull" not in w.engine.scene.graph["nodes"]:
            w._graph_edit("create_node", type="field_box", name="mk_hull", params={"size": [1.0, 0.8, 0.4]})
            return
        w.pick_node("mk_hull")
        w._stage_verb("Parts")
        return
    step = r.choice(["tool", "drag", "drag", "drag", "click", "click", "key", "typed", "button", "button", "number", "apart", "undo", "leave"])
    q = QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height())))
    mods = r.choice([Qt.NoModifier, Qt.NoModifier, Qt.ShiftModifier])
    if step == "tool":
        m.choose(r.choice(list(TOOLS)))
    elif step in ("drag", "click"):
        q1 = q + (QPoint(r.randint(-160, 160), r.randint(-160, 160)) if step == "drag" else QPoint(0, 0))
        QTest.mousePress(vp, Qt.LeftButton, mods, q)
        QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q1), QPointF(vp.mapToGlobal(q1)), Qt.NoButton, Qt.LeftButton, mods))
        QTest.mouseRelease(vp, Qt.LeftButton, mods, q1)
    elif step == "key":
        QTest.keyClick(vp, r.choice([Qt.Key_X, Qt.Key_A, Qt.Key_R, Qt.Key_BracketLeft, Qt.Key_BracketRight, Qt.Key_Escape]))
    elif step == "typed":
        for k in r.choice([(Qt.Key_2, Qt.Key_0, Qt.Key_0, Qt.Key_Return), (Qt.Key_9, Qt.Key_X, Qt.Key_4, Qt.Key_Return), (Qt.Key_Period, Qt.Key_Backspace, Qt.Key_Return)]):
            QTest.keyClick(vp, k)
    elif step == "button":
        some = [b for b in m.panel.buttons.values() if b.isVisible() and b.isEnabled()]
        if some:
            r.choice(some).click()
    elif step == "number":
        m.change({r.choice({"panel": ["t", "corner", "edge", "slope", "lift"], "rib": ["w", "depth"]}.get(m.settings_for(), ["length"])): r.choice([0.0, 0.002, 0.01, 0.2])})
    elif step == "apart":
        m.pull_apart(r.choice([0.0, 0.4, 1.0])) if r.random() < 0.6 else m.toggle_only()
    elif step == "undo":
        w.act_undo.trigger()
    elif step == "leave" and r.random() < 0.5:
        w.edit_mode.set_mode("object")


def a_village(r, w):
    """Village mode: a small village, its buildings picked, dragged, turned, changed on the page and taken out, and undo."""
    g = w.engine.scene.graph
    m = w.village_mode
    if not m.layouts():
        for kind in ("people", "buildings", "layout"):  # where everything stands; its stones are too slow to build here
            if f"mk_{kind}" not in g["nodes"]:
                w._graph_edit("create_node", type=f"village_{kind}", name=f"mk_{kind}", params={"count": 40} if kind == "people" else {})
        w._graph_edit("connect", source="mk_people", output="people", target="mk_buildings", input="people")
        w._graph_edit("connect", source="mk_buildings", output="buildings", target="mk_layout", input="buildings")
        return
    if w.edit_mode.mode != "village":
        w.pick_node(r.choice([k for k, n in g["nodes"].items() if n["type"].startswith("village_")]))
        w.edit_mode.set_mode("village")
        return
    box, vp = m.panel, w.viewport
    step = r.choice(["name", "name", "drag", "drag", "key", "key", "numbers", "numbers", "cover", "back", "undo", "leave"])
    if step == "name" and m.places:
        m.pick(r.choice([*m.places, "nobody"]))
    elif step == "drag":
        q = QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height())))
        q1 = q + QPoint(r.randint(-90, 90), r.randint(-90, 90))
        QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, q)
        QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q1), QPointF(vp.mapToGlobal(q1)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))  # fmt: skip
        QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, q1)
    elif step == "key":
        QTest.keyClick(vp, r.choice([Qt.Key_BracketLeft, Qt.Key_BracketRight, Qt.Key_Delete, Qt.Key_Escape, Qt.Key_Tab]))
    elif step == "numbers" and box is not None:
        r.choice(list(box.boxes.values())).setValue(r.choice([0.0, 0.4, 1.0, 6.0, 1e9]))
    elif step == "cover" and box is not None:
        box.cover.textActivated.emit(r.choice([box.cover.itemText(i) for i in range(box.cover.count())]))
    elif step == "back" and box is not None:
        (box.back if r.random() < 0.7 else box.out).click()
    elif step == "undo":
        w._graph_edit("undo")
    elif step == "leave":
        w.edit_mode.set_mode("object")


def a_library(r, w):
    """The Library drawer: open and close it, kinds, words, the picture size, picking, favourites, Add, a drop in the
    shot, saving the selection, the item menu's Remove and its Undo. Nothing leaves the test's own library folder, and
    the free material sites are not asked (see ``_no_sites``)."""
    from orrunfx.app import library_panel as LP

    p = getattr(w, "library_panel", None)
    if p is None:
        return
    if not p.isVisible():
        r.choice([w.act_library.trigger, w.stage.library_btn.click])()
        return
    step = r.choice(["kind", "kind", "words", "size", "pick", "like", "add", "drop", "save", "menu", "remove", "close"])
    if step == "kind":
        p.rail.setCurrentRow(r.randrange(p.rail.count()))
    elif step == "words":
        p.words.setText(r.choice(["", "fire", "soft light", "zzz", "a"]))
        p.search()
    elif step == "size":
        p.size_slider.setValue(r.randint(*LP.SIZES))
    elif step == "close":
        w.stage.library_btn.click()
    elif step == "save":
        names = p.selection()
        if names:
            w.send("library_save", name=r.choice(["Monkey one", "Monkey two"]), objects=names, picture=p.view_picture())
    elif step == "menu":
        p.library_save_btn.menu().aboutToShow.emit()
        p.library_more_btn.menu().aboutToShow.emit()
        p.item_menu().deleteLater()
    elif p.rows.rows:
        p.grid.setCurrentIndex(p.rows.index(r.randrange(len(p.rows.rows))))
        row = p.current()
        if step == "like":
            p.library_like_btn.click()
        elif step == "remove" and row["saved"]:
            p.remove()
            if r.random() < 0.5:
                p.library_back_btn.click()
        elif step == "add" and row["ref"].startswith("prop:"):
            pass  # it would be downloaded: tests/library/test_props.py and tests/app/test_library_panel.py place them
        elif step == "add" and row["kind"] not in ("effect", "scene", "terrain"):  # those build sims: other steps do
            p.library_add_btn.click()
        elif step == "drop" and row["kind"] in ("object", "lighting"):
            vp = w.viewport
            q = QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height())))
            vp.on_library_drop(row["ref"], vp.surface_at(q))


def a_paint_mode(r, w):
    """Paint mode: the Paint button in the mode row on a shown field, then drags (strokes), the keys (E eraser,
    I pick colour, F radius, X mirror, N new layer, S smudge, C clone source, Enter and Backspace for a path), the
    Paint box (tools, channels, scrub fields, tip, mirror, layer
    rows, the Add, Layer, Detail and Export menus' first entries), undo and Tab out. Refusals (eraser with no
    paint layer, a pick on bare tiles) are expected."""
    pm = getattr(w, "paint_mode", None)
    stage = getattr(w, "stage", None)
    if pm is None or stage is None:
        return
    g = w.engine.scene.graph
    if not pm.active:
        fields = [k for k, n in g["nodes"].items() if n["type"] in ("field_sphere", "field_box", "field_paint")]
        if not fields:
            w._graph_edit("create_node", type="field_sphere", name="pt_ball", params={"radius": 0.2})
            return
        if g.get("display") not in fields:
            w._graph_edit("set_node_flag", node=r.choice(fields), flag="display")
            return
        stage.mode_actions["paint"].trigger()
        return
    vp = w.viewport
    vp.setFocus()
    box = pm.panel
    step = r.choice(["drag", "drag", "key", "box", "box", "menu", "undo", "out"])
    q = QPoint(r.randrange(vp.width() // 3, max(vp.width() // 3 + 1, 2 * vp.width() // 3)),
               r.randrange(vp.height() // 3, max(vp.height() // 3 + 1, 2 * vp.height() // 3)))  # fmt: skip
    if step == "drag":
        q1 = q + QPoint(r.randint(-60, 60), r.randint(-60, 60))
        QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, q)
        QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q1), QPointF(vp.mapToGlobal(q1)),
                                               Qt.NoButton, Qt.LeftButton, Qt.NoModifier))  # fmt: skip
        QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, q1)
    elif step == "key":
        QTest.mouseMove(vp, q)
        k = r.choice([Qt.Key_E, Qt.Key_I, Qt.Key_F, Qt.Key_X, Qt.Key_N, Qt.Key_Escape,
                      Qt.Key_S, Qt.Key_C, Qt.Key_Return, Qt.Key_Backspace])  # fmt: skip
        QTest.keyClick(vp, k)
        if k == Qt.Key_F:  # the radius drag: a move, then a click keeps it
            QTest.mouseMove(vp, q + QPoint(20, 0))
            QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, q + QPoint(20, 0))
    elif step == "box" and box is not None and box.isVisible():
        pick = r.random()
        if pick < 0.2:
            f = r.choice([*box.fields.values(), box.radius, box.opacity])
            f.committed.emit(r.uniform(f.spec.min, min(f.spec.max, 2)))
        else:
            btns = [*box.tool_buttons.values(), *box.chan_buttons.values(), *box.mirror_buttons.values(),
                    box.back_btn, box.see_btn,
                    *box.rows.findChildren(QToolButton)]
            shown = [b for b in btns if b.isVisible() and b.isEnabled()]
            if shown:
                r.choice(shown).click()
    elif step == "menu" and box is not None and box.isVisible():
        menu = r.choice([box.add_btn.menu(), box.layer_btn.menu()])
        subs = [a.menu() for a in menu.actions() if a.menu() is not None]  # smart materials, generators, filters
        if subs and r.random() < 0.6:
            menu = r.choice(subs)
        acts = [a for a in menu.actions() if a.isEnabled() and not a.isSeparator() and a.menu() is None
                and not a.text().endswith("…")]  # no file dialogs
        if acts:
            r.choice(acts).trigger()
        if pm.layer is not None:
            box._fill_layer_menu()
            la = [a for a in box.layer_btn.menu().actions() if not a.text().endswith("…") and a.text()]
            if la and r.random() < 0.5:
                r.choice(la).trigger()
    elif step == "undo":
        QTest.keyClick(vp, Qt.Key_Z, Qt.ControlModifier)
    else:
        QTest.keyClick(vp, Qt.Key_Tab)


def a_rig_mode(r, w):
    """Rig mode (R1, R2a, R2b): the Rig button in the mode row, then the Rig box buttons and keys (bind, joint
    placing, key, kinematic/physical, rocks, pose keys, the Build/Pose/Weights sub-tools, bones, chains, IK/FK,
    mirror, auto bind, soft weights: Shift+click soft, lock, smooth, mirror weights, dual quaternion, brush size,
    undo) and drags (bone strokes, bone turns, weight strokes with Ctrl and Alt). Refusals (nothing picked, no rig
    yet, no soft parts) are expected."""
    rm = getattr(w, "rig_mode", None)
    stage = getattr(w, "stage", None)
    if rm is None or stage is None:
        return
    g = w.engine.scene.graph
    if not rm.active:
        fields = [k for k, n in g["nodes"].items() if n["type"].startswith("field_") or n["type"] in ("rig", "rig_pose")]
        if not fields:
            w._graph_edit("create_node", type="field_box", name="rk_part")
            return
        if g.get("display") not in fields:
            w._graph_edit("set_node_flag", node=r.choice(fields), flag="display")
            return
        stage.mode_actions["rig"].trigger()
        return
    vp = w.viewport
    vp.setFocus()
    step = r.choice(["button", "button", "key", "key", "click", "drag", "undo", "out"])
    box = getattr(w, "rig_panel", None)
    if step == "button" and box is not None:
        btn = r.choice([box.bind_btn, box.parent_btn, box.joint_btn, box.key_btn, box.kinematic_btn, box.physical_btn, box.rocks_btn,
                        box.bone_btn, box.ik_btn, box.mirror_btn, box.ikfk_btn, box.autobind_btn, box.join_btn, box.parts_btn,
                        *box.tool_buttons.values(), *box.soft_buttons])  # R2a: bone sub-tools; R2b: soft weights
        # R2b's soft weight buttons, by name (the coverage check reads names): lock, smooth, mirror, dual quaternion
        assert set(box.soft_buttons) == {box.lock_btn, box.smooth_btn, box.wmirror_btn, box.dq_btn}
        if btn.isVisible() and btn.isEnabled():
            btn.click()
    elif step == "key":
        key, mod = r.choice([(Qt.Key_B, Qt.NoModifier), (Qt.Key_J, Qt.NoModifier), (Qt.Key_I, Qt.NoModifier),
                             (Qt.Key_P, Qt.NoModifier), (Qt.Key_R, Qt.AltModifier), (Qt.Key_G, Qt.AltModifier),
                             (Qt.Key_L, Qt.NoModifier), (Qt.Key_Escape, Qt.NoModifier), (Qt.Key_1, Qt.NoModifier),
                             (Qt.Key_2, Qt.NoModifier), (Qt.Key_3, Qt.NoModifier), (Qt.Key_E, Qt.NoModifier),
                             (Qt.Key_M, Qt.NoModifier), (Qt.Key_F, Qt.NoModifier), (Qt.Key_A, Qt.NoModifier),
                             (Qt.Key_I, Qt.ShiftModifier), (Qt.Key_K, Qt.NoModifier), (Qt.Key_S, Qt.NoModifier),
                             (Qt.Key_D, Qt.NoModifier), (Qt.Key_BracketLeft, Qt.NoModifier),
                             (Qt.Key_BracketRight, Qt.NoModifier)])
        QTest.keyClick(vp, key, mod)
    elif step == "click":  # Shift+click in Weights makes a part soft (R2b)
        QTest.mouseClick(vp.viewport() if hasattr(vp, "viewport") else vp, Qt.LeftButton,
                         r.choice([Qt.NoModifier, Qt.NoModifier, Qt.ShiftModifier]),
                         QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height()))))  # fmt: skip
    elif step == "drag":  # a bone stroke (Build, after E), a bone turned or an IK end moved (Pose), a weight stroke
        tgt = vp.viewport() if hasattr(vp, "viewport") else vp
        mod = r.choice([Qt.NoModifier, Qt.NoModifier, Qt.ControlModifier, Qt.AltModifier])  # R2b: paint, down, blur
        pts = [QPoint(r.randrange(max(1, vp.width())), r.randrange(max(1, vp.height()))) for _ in range(4)]
        QTest.mousePress(tgt, Qt.LeftButton, mod, pts[0])
        for q in pts[1:]:
            QTest.mouseMove(tgt, q)
        QTest.mouseRelease(tgt, Qt.LeftButton, mod, pts[-1])
    elif step == "undo":
        QTest.keyClick(vp, Qt.Key_Z, Qt.ControlModifier)
    else:
        stage.mode_actions[r.choice(["object", "rig"])].trigger()


# menu and toolbar actions without a dialog, pressed through the QAction (what a menu click or a toolbar button does)
MENU_ACTIONS = (
    "act_undo", "act_redo", "act_play", "act_next", "act_prev", "act_start", "act_end", "act_reset", "act_cancel",
    "act_stop_render", "act_marker", "act_remove_marker", "act_frame", "act_add_box", "act_add_camera", "act_add_cloth", "act_turn", "act_scale", "act_duplicate", "act_rename", "act_key", "act_travel", "act_add_water", "act_add_ocean", "act_add_river", "act_add_sheet", "act_add_wall", "act_fissure", "act_crack", "act_find_hits", "act_vehicle", "act_suspension", "act_join", "act_join_shapes",
    "act_move", "act_delete", "act_hide", "act_show_all", "act_select_tool", "act_select_next", "act_select_prev",
    "act_frame_selected", "act_local_view", "act_hide_others", "act_clear_location", "act_clear_rotation", "act_clear_scale", "act_add_armature", "act_search_add",
    "act_add_text", "act_let_go", "act_bind_camera", "act_dope",
    "act_view_render", "act_props", "act_handles", "act_handle_next", "act_handle_prev",
)


def a_node_look(r, w):
    """Node look (N1): zoom in and out, scrub a key setting on a node, hold I for the info
    card and press P for the preview, as someone reading a network would."""
    v = w.node_view
    items = list(v.items_by_id.values())
    op = r.choice(["zoom", "zoom", "scrub", "type", "info", "preview"])
    if op == "zoom":
        v.resetTransform()
        k = r.choice([0.15, 0.5, 1.0, 1.4, 2.0])
        v.scale(k, k)
    elif not items:
        return
    elif op in ("scrub", "type"):
        v.resetTransform()
        v.scale(1.5, 1.5)
        it = r.choice(items)
        it.setSelected(True)  # a selected node shows all its settings
        v._fit_all()
        if not it.lay.params:
            return
        name, _label, _row, fr = r.choice(it.lay.params)
        v.centerOn(it.mapToScene(fr.center()))
        at = v.mapFromScene(it.mapToScene(fr.center()))
        if op == "scrub":
            QTest.mousePress(v.viewport(), Qt.LeftButton, pos=at)
            QTest.mouseMove(v.viewport(), at + QPoint(r.randint(-120, 120), 0))
            QTest.mouseRelease(v.viewport(), Qt.LeftButton, pos=at + QPoint(r.randint(-120, 120), 0))
        else:
            QTest.mouseClick(v.viewport(), Qt.LeftButton, pos=at)
            if v._typing is not None:
                v._typing.setText(r.choice(["2", "-1e9", "abc", "0.5", ""]))
                v._end_typing(commit=r.random() < 0.8)
    elif op == "info":
        it = r.choice(items)
        v.show_info(it.node["id"])
        v.viewport().repaint()
        v.show_info(None)
    else:
        v.toggle_preview(r.choice(items).node["id"])


def a_networks(r, w):
    """Network layer (N3): make subnets from a few nodes, dive in and climb out, unpack, promote a setting, open
    help cards, look into assets, and flip the Graph's full view, as someone tidying a network would."""
    from orrunfx.core import nets as NETS

    v = w.node_view
    graph = w.engine.scene.graph or {"nodes": {}}
    subs = list(NETS.nets(graph))
    items = [k for k, it in v.items_by_id.items() if not it.node.get("rail")]
    op = r.choice(["collapse", "enter", "up", "up", "unpack", "promote", "help", "full", "asset", "rename", "add"])
    if op == "collapse" and items and v.asset_look is None:
        v.collapseRequested.emit(r.sample(items, min(len(items), r.randint(1, 3))))
    elif op == "enter" and subs:
        v.enter(r.choice(subs + [None]))
    elif op == "up":
        QTest.keyClick(v, Qt.Key_U)
    elif op == "unpack" and subs:
        v.unpackSubnetRequested.emit(r.choice(subs))
    elif op == "promote" and subs:
        net = r.choice(subs)
        inside = sorted(NETS.inside(graph, net))
        if inside:
            k = r.choice(inside)
            params = list(G.NODE_TYPES[graph["nodes"][k]["type"]].params)
            if params:
                v.promoteRequested.emit(net, f"{k}.{r.choice(params)}")
    elif op == "help" and items:
        v.show_help(r.choice(items))
        v.viewport().repaint()
        QTest.keyClick(v, Qt.Key_Escape)
    elif op == "full":
        if getattr(w, "graph_full_btn", None) is not None and r.random() < 0.5:
            w.graph_full_btn.click()
        else:
            w.toggle_graph_full()
    elif op == "asset" and items:
        k = r.choice(items)
        if v.dive(k):
            v.viewport().repaint()
            QTest.keyClick(v, Qt.Key_U)
    elif op == "rename" and subs:
        w._graph_edit("set_subnet", net=r.choice(subs), label=r.choice(["Wall", "Sea wall", "x" * 90, ""]))
    elif op == "add":
        w.add_node(r.choice(["grid", "__subnet__", "scatter"]), [r.randint(-200, 600), r.randint(-200, 400)])


def a_zones(r, w):
    """Zones and Bake (N4): add for-each, repeat and simulation zones from the Add menu, wire nodes through them,
    bake a Bake node's frames and delete the bake, as someone building a loop or a small sim would."""
    v = w.node_view
    graph = w.engine.scene.graph or {"nodes": {}}
    op = r.choice(["zone", "zone", "wire", "bake", "clear", "paint"])
    if op == "zone":
        w.add_node(r.choice(["__zone_foreach__", "__zone_repeat__", "__zone_simulation__", "bake", "particle_step"]),
                   [r.randint(-200, 600), r.randint(-200, 400)])
    elif op == "wire":
        starts = [k for k, n in graph["nodes"].items() if n["type"] in ("foreach_begin", "repeat_begin", "sim_begin")]
        geo = [k for k, n in graph["nodes"].items() if n["type"] in ("grid", "line", "scatter", "box_mesh")]
        if starts and geo:
            w.add_link(r.choice(geo), "geometry", r.choice(starts), "geometry")
    elif op in ("bake", "clear"):
        bakes = [k for k, n in graph["nodes"].items() if n["type"] == "bake"]
        if bakes:
            k = r.choice(bakes)
            w._graph_edit("set_node_param", name=k, param="end", value=r.choice([1, 3, 0]))
            v.select_node(k)
            w._on_graph_node(k)
            btn = getattr(w, "bake_node_btn" if op == "bake" else "clear_bake_btn", None)
            try:
                if btn is not None and btn.isEnabled():
                    btn.click()
            except RuntimeError:  # the Lens was rebuilt under it (a reply landed): nothing to press
                pass
    else:
        v.viewport().repaint()


N5_NODES = ["gas_volume", "gas_emit", "gas_advect", "gas_buoyancy", "gas_vorticity", "gas_diffuse", "gas_project",
            "gas_dissipate", "force_wind", "force_fan", "force_point", "force_vortex", "force_drag", "particle_source",
            "particle_attract", "particle_collide", "particle_kill", "particle_follow_gas"]


def a_sim_parts(r, w):
    """Simulation building blocks (N5): add forces, gas microsolvers and particle operators from the Add menu,
    chain them into a simulation zone's body, nudge their settings (some past their limits) and scrub, as
    someone building a spell from parts would."""
    graph = w.engine.scene.graph or {"nodes": {}}
    nodes = graph["nodes"]
    op = r.choice(["add", "add", "chain", "chain", "param", "scrub"])
    if op == "add":
        w.add_node(r.choice(N5_NODES + ["__zone_simulation__", "particle_step"]),
                   [r.randint(-200, 600), r.randint(-200, 400)])
    elif op == "chain":
        parts = [k for k, n in nodes.items() if n["type"] in N5_NODES or n["type"] == "particle_step"]
        ends = [k for k, n in nodes.items() if n["type"] in ("sim_begin", "sim_end", "gas_volume")]
        if parts and ends:
            a, b = r.choice(parts + ends), r.choice(parts + ends)
            if a != b:
                w.add_link(a, "geometry", b, "geometry")
    elif op == "param":
        parts = [k for k, n in nodes.items() if n["type"] in N5_NODES]
        if parts:
            k = r.choice(parts)
            name, value = r.choice([("rate", r.choice([0.0, 50.0, 1e9])), ("voxel", r.choice([0.02, 0.2, -1.0])),
                                    ("strength", r.choice([0.0, 3.0, -50.0])), ("channels", r.choice(["density", "", "x y"])),
                                    ("swirl", r.choice([1.0, 20.0])), ("response", r.choice(["bounce", "kill", "nope"]))])
            w._graph_edit("set_node_param", name=k, param=name, value=value)
    else:
        w.go_to(r.choice([1, 2, 5, 12]))
        w.node_view.viewport().repaint()


def a_network_edit(r, w):
    """Network editing (N2): copy, paste, duplicate, cut, box, note, swap, align, reroute dots and folding, by
    key and by menu, on whatever is selected, as someone tidying a network fast would."""
    v = w.node_view
    items = list(v.items_by_id.values())
    v.scene().clearSelection()
    for it in r.sample(items, min(len(items), r.randint(0, 3))):
        it.setSelected(True)
    v.setFocus()
    op = r.choice(["copy", "paste", "dup", "cut", "box", "note", "swap", "align", "dot", "fold", "delete"])
    keys = {"copy": (Qt.Key_C, Qt.ControlModifier), "paste": (Qt.Key_V, Qt.ControlModifier),
            "dup": (Qt.Key_D, Qt.ShiftModifier), "cut": (Qt.Key_X, Qt.ControlModifier),
            "box": (Qt.Key_O, Qt.ShiftModifier), "note": (Qt.Key_P, Qt.ShiftModifier)}
    if op in keys:
        QTest.keyClick(v, keys[op][0], keys[op][1])
        if op == "note":
            QApplication.processEvents()
            QTest.keyClicks(v, r.choice(["wave side +X", "", "keep < 400 pieces"]))
            QTest.keyClick(v, Qt.Key_Escape)
        if v._typing is not None:  # a new box's name
            v._typing.setText(r.choice(["Wall", "", "Sim"]))
            v._end_typing(commit=True)
    elif op == "swap" and items:
        m = v.swap_menu(r.choice(items).node["id"])
        subs = [a.menu() for a in m.actions() if a.menu()]
        acts = [a for s in subs for a in s.actions()]
        if acts:
            r.choice(acts).trigger()
    elif op == "align":
        v.align(r.choice(["row", "column"]))
    elif op == "dot" and v.edges:
        e = r.choice(v.edges)
        e.add_dot(e.path().pointAtPercent(r.random()) + QPointF(0, r.randint(-60, 60)))
    elif op == "fold" and v.boxes:
        b = r.choice(list(v.boxes.values()))
        v.request("set_network_box", {"box": b.id, "folded": not b.folded})
    elif op == "delete":
        for x in r.sample(list(v.boxes.values()) + list(v.notes.values()), min(2, len(v.boxes) + len(v.notes))):
            x.setSelected(True)
        w.delete_selected()


def a_scene_map(r, w):
    """The scene map (docs/plans/scene-map.md): open the Map drawer or the minimap, switch views, slice, filter,
    click, drag, wheel, fly, peek and fit, while the rest of the app goes on."""
    op = r.choice(["drawer", "minimap", "view", "slice", "find", "click", "drag", "wheel", "fly", "peek", "fit",
                   "keys", "mini_click", "mini_open", "mini_hide", "mini_mode", "arm", "agent"])
    mp = w.map_panel
    c = mp.canvas
    if op == "drawer":
        w.act_scene_map.trigger()
    elif op == "minimap":
        w.act_minimap.trigger()
    elif op == "view":
        r.choice(list(mp.map_view_buttons.values())).click()
    elif op == "slice":
        a, b = mp.slice.span
        mp.set_slice(r.uniform(a, b), r.uniform(a, b) if r.random() < 0.7 else None)
    elif op == "find":
        names = w.engine.scene.object_names()
        mp.find_edit.setText(r.choice(["", "type:rigid", "above:0.5", "zz", "near:" + (r.choice(names) if names else "x"),
                                       r.choice(names)[:3] if names else "a", "type:debris near:Pod", "above:x"]))
    elif op in ("click", "drag", "wheel") and c.isVisible():
        a = rand_point(r, c)
        if op == "click":
            QTest.mouseClick(c, Qt.LeftButton, pos=a)
        elif op == "drag":
            b = rand_point(r, c)
            button = r.choice([Qt.LeftButton, Qt.RightButton])
            QTest.mousePress(c, button, pos=a)
            for t in (0.3, 0.7, 1.0):
                QTest.mouseMove(c, a + (b - a) * t)
            QTest.mouseRelease(c, button, pos=b)
        else:
            ev = QWheelEvent(QPointF(a), c.mapToGlobal(QPointF(a)), QPoint(0, 0), QPoint(0, r.choice([-240, 120])),
                             Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
            QApplication.sendEvent(c, ev)
    elif op == "fly":
        mp.fly_btn.click()
    elif op == "peek":
        mp.peek_btn.click()
    elif op == "fit":
        mp.fit_btn.click()
    elif op == "keys" and c.isVisible():
        QTest.keyClick(c, r.choice([Qt.Key_F, Qt.Key_P, Qt.Key_Home]))
    elif op.startswith("mini") and w.minimap is not None and w.minimap.isVisible():
        mm = w.minimap
        if op == "mini_click":
            QTest.mouseClick(mm.canvas, Qt.LeftButton, pos=rand_point(r, mm.canvas))
        elif op == "mini_mode":
            for b in r.sample(list(getattr(mm, "mode_buttons", {}).values()), k=1) if hasattr(mm, "mode_buttons") else []:
                b.click()  # the Terrain bench's map card
        elif op == "mini_open":
            mm.minimap_open_btn.click()
        else:
            mm.minimap_hide_btn.click()
    elif op == "arm" and getattr(w, "stage", None) is not None:
        w.stage.map_btn.click()
    elif op == "agent":  # a script's map_select / map_fly_to arrive queued from the engine's thread
        names = w.engine.scene.object_names()
        if names:
            w._map_hook_from_engine(r.choice(["select", "fly_to"]), r.choice(names))
    mp.minimap_btn.isVisible() and r.random() < 0.1 and mp.minimap_btn.click()


_BODIES: list[tuple[str, str]] = []


def _test_bodies() -> tuple[str, str]:
    """Two small made-up torsos (orrunfx_match_bodies), written once per run."""
    if not _BODIES:
        import orrunfx_match_bodies as B

        d = Path(tempfile.mkdtemp(prefix="monkey-match-"))
        _BODIES.append((str(B.write(d / "keep.obj", *B.torso(0.03, **B.KEEP))),
                        str(B.write(d / "take.obj", *B.torso(0.025, **B.TAKE)))))
    return _BODIES[0]


_STORY: list[Path] = []


def _story_files() -> Path:
    """A folder with a picture and a sound, written once per run."""
    if not _STORY:
        from orrunfx.audio import wav
        from orrunfx.render import picture

        d = Path(tempfile.mkdtemp(prefix="monkey-story-"))
        picture.write_png(d / "a.png", np.full((36, 64, 3), 120, np.uint8))
        wav.write(d / "tone.wav", 0.2 * np.sin(np.arange(24_000) * 0.05))
        _STORY.append(d)
    return _STORY[0]


def a_story(r, w):
    """Render > Story: cards, texts and sounds by path (no dialogs), drags on the strip, settings, playing, undo, a film started and
    stopped, while the rest of the app goes on."""
    if w.story_window is None or not w.story_window.isVisible():
        w.act_story.trigger()
        w.story_window.sound.play = lambda *a: None
    s, d = w.story_window, _story_files()
    if s.editor.path is None:
        s.save_as(str(d / f"film{r.randrange(10**9)}"))
        s.do(s.editor.settings, width=64, height=36)
        return
    op = r.choice(["add", "title", "text", "subtitle", "sound", "drag", "drag", "drag", "pick", "wheel", "setting", "typed", "key", "play", "undo", "redo",
                   "cut", "copy", "remove", "scrub", "scene", "film", "shots", "new", "fit", "close"])  # fmt: skip
    if op in ("add", "title", "scene") and len(s.now.cards) > 12:
        op = "remove"
    if op == "add":
        s.add_files([str(d / "a.png")])
    elif op == "sound" and len(s.now.sounds) < 6:
        s.add_files([str(d / "tone.wav")])
    elif op in ("title", "text", "subtitle"):
        {"title": s.add_title, "text": s.add_text, "subtitle": s.add_subtitle}[op]()
    elif op == "scene":
        s.scene_btn.click()
    elif op == "drag":
        a, b = rand_point(r, s.strip), rand_point(r, s.strip)
        if s.strip.boxes and r.random() < 0.8:
            box = s.strip.box_rect(r.choice(s.strip.boxes))
            a = QPoint(int(r.choice([box.left() + 1, box.center().x(), box.right() - 1])), int(box.center().y()))
            b = QPoint(a.x() + r.randint(-300, 300), a.y())
        QTest.mousePress(s.strip, Qt.LeftButton, pos=a)
        QTest.mouseMove(s.strip, b)
        QTest.mouseRelease(s.strip, Qt.LeftButton, pos=b)
    elif op == "wheel":
        s.zoom(r.choice([0.5, 0.8, 1.25, 3.0]), r.random() * s.strip.width())
    elif op == "pick":
        s.pick(r.choice([b.id for b in s.strip.boxes] + [""]))
    elif op == "setting" and s.form is not None:
        k = r.choice([k for k, o in s.form.options.items() if k not in ("width", "height", "output", "video_codec")])
        o = s.form.options[k].spec
        v = r.choice(list(o.choices)) if o.choices else r.random() < 0.5 if o.toggle else r.choice(["", "x", "#ff8800"]) if o.text else r.uniform(o.soft_min, o.soft_max)
        s.form._set(k, int(v) if o.integer else v)
    elif op == "typed" and s.words is not None:
        s.words.setPlainText(r.choice(["", "Hello", "Two\nlines", "[b]x"]))
    elif op == "key":
        QTest.keyClick(s, r.choice([Qt.Key_Space, Qt.Key_Left, Qt.Key_Right, Qt.Key_S, Qt.Key_Delete, Qt.Key_Home, Qt.Key_Escape]))
    elif op == "play":
        s.story_play_btn.click()
    elif op in ("undo", "redo"):
        (s.story_undo_btn if op == "undo" else s.story_redo_btn).click()
    elif op in ("cut", "copy", "remove", "fit"):
        getattr(s, op)()
    elif op == "scrub":
        s.scrub(r.uniform(-1.0, s.lay.seconds + 1.0))
    elif op in ("film", "shots"):
        if s.job is not None:
            s.stop_btn.click()
        elif s.lay.seconds < 30.0:
            (s.film_btn if op == "film" else s.shots_btn).click()
    elif op == "new" and r.random() < 0.2:
        s.new()
    elif op == "close":
        s.close()


def a_match_points(r, w):
    """File > Match Points: start a match by path (no dialogs), then place, drag, remove and pick points, turn and
    zoom the bodies, undo, set a height, check, and close, while the rest of the app goes on."""
    if w.match_window is None or not w.match_window.isVisible():
        w.act_match_points.trigger()
    mw = w.match_window
    if mw.match() is None:
        mw.new_match(*_test_bodies())
        return
    v = mw.views[r.choice("ab")]
    op = r.choice(["click", "click", "drag", "remove", "wheel", "view", "pick", "undo", "redo", "colour", "height",
                   "all", "check", "move", "picker", "close"])
    if op in ("click", "drag", "wheel") and v.isVisible():
        a, b = rand_point(r, v), rand_point(r, v)
        if op == "click":
            QTest.mouseClick(v, r.choice([Qt.LeftButton, Qt.RightButton]), pos=a)
        elif op == "drag":
            if v.dots and r.random() < 0.5:
                a = QPoint(*(round(c) for c in v.pixel(r.choice(list(v.dots.values()))[2])))
            button = r.choice([Qt.LeftButton, Qt.RightButton])
            QTest.mousePress(v, button, pos=a)
            for t in (0.4, 1.0):
                QTest.mouseMove(v, a + (b - a) * t)
            QTest.mouseRelease(v, button, pos=b)
        else:
            QApplication.sendEvent(v, QWheelEvent(QPointF(a), v.mapToGlobal(QPointF(a)), QPoint(0, 0),
                                                  QPoint(0, r.choice([-240, 120])), Qt.NoButton, Qt.NoModifier,
                                                  Qt.NoScrollPhase, False))
    elif op == "remove" and v.dots:
        v.removed.emit(r.choice(list(v.dots)))
    elif op == "view":
        r.choice(list(mw.view_buttons.values())).click()
    elif op == "pick" and mw.spots.count():
        mw.spots.itemClicked.emit(mw.spots.item(r.randrange(mw.spots.count())))
    elif op in ("undo", "redo", "colour"):
        {"undo": mw.match_undo_btn, "redo": mw.match_redo_btn, "colour": mw.colour_btn}[op].click()
    elif op == "height":
        mw.heights[v.side].setValue(r.uniform(1.4, 2.0))
    elif op == "all":  # every point where it belongs, so Check can run
        import orrunfx_match_bodies as B

        for side, shape in (("a", B.KEEP), ("b", B.TAKE)):
            for k, p in B.places(**shape).items():
                w.send("match_set_point", match=mw.name, point=k, side=side, position=p.tolist())
    elif op == "check":
        mw.check_btn.click()
    elif op == "move" and mw.move_btn.isEnabled():  # the button opens a file dialog; the path is given here
        mw.part.setCurrentIndex(r.randrange(mw.part.count()))
        mw.nipple_size.setValue(r.randrange(40, 126))
        mw.smooth.setChecked(r.random() < 0.3)
        mw.move_shape(str(Path(_test_bodies()[0]).with_name(f"out{r.randrange(10**6)}.obj")))
    elif op == "picker" and mw.picker.count():
        mw.picker.activated.emit(mw.picker.currentIndex())
    elif op == "close":
        mw.close()


def a_several_objects(r, w):
    """Pick several, attach, detach and group them by the menus and the list, and move them together."""
    from PySide6.QtCore import QRectF
    from PySide6.QtWidgets import QMenu

    o = w.ops
    op = r.choice(["all", "some", "invert", "grouped", "box", "attach", "detach", "group", "row", "move", "copy", "empty", "pivot", "drop", "fold", "new_group"])
    keys = o.seen()
    if op == "all":
        w.act_select_all.trigger()
    elif op == "some" and keys:
        for k in r.sample(keys, min(3, len(keys))):
            o.toggle(k)
    elif op == "invert":
        w.act_select_invert.trigger()
    elif op == "box":
        w.act_select_box.trigger()
        o.box.end()
        x, y = r.randrange(max(1, w.viewport.width())), r.randrange(max(1, w.viewport.height()))
        o.box.take(QRectF(x, y, 300, 200), r.choice([Qt.NoModifier, Qt.ShiftModifier, Qt.ControlModifier]))
    elif op in ("grouped", "attach", "detach", "group", "pivot"):
        m = QMenu(w)
        {"grouped": o.fill_grouped, "attach": o.fill_attach, "detach": o.fill_detach, "group": o.fill_group, "pivot": o.fill_pivot}[op](m)
        acts, todo = [], [m]
        while todo:
            for a in todo.pop().actions():
                if a.menu():
                    todo.append(a.menu())
                elif a.isEnabled() and not a.isSeparator():
                    acts.append(a)
        if acts:
            r.choice(acts).trigger()
        m.deleteLater()
    elif op == "row":
        rows = [it for it in w._list_rows() if it.flags() & Qt.ItemIsSelectable]
        for it in r.sample(rows, min(2, len(rows))):
            it.setSelected(not it.isSelected())
    elif op == "drop":  # rows dragged into a group, out of every group, or a group into another
        lst, rows = w.outliner, w._list_rows()
        if rows:
            lst.setCurrentItem(r.choice(rows))
            load, to = lst.picked_up(), r.choice(["", *(lst.home(it) for it in rows)])
            if load is not None and lst.can_drop(load, to):
                lst.on_drop(load, to, r.random() < 0.3)
    elif op == "new_group":  # the object list's button
        w.group_btn.click()
    elif op == "fold":
        for it in w._list_rows():
            if r.random() < 0.3:
                it.setExpanded(not it.isExpanded())
    elif op == "move" and o.several():
        if o.start(r.choice(["move", "turn", "scale"])):
            r.choice([o.finish, o.cancel])()
    elif op == "copy" and 0 < len(o.several()) < 5 and len(keys) < 12:
        o.duplicate()
    elif op == "empty" and len(keys) < 12:
        w.act_add_empty.trigger()


def _menu_actions(menu):
    """Every action of a menu that can be pressed, those of its submenus too."""
    acts, todo = [], [menu]
    while todo:
        for a in todo.pop().actions():
            if a.menu():
                todo.append(a.menu())
            elif a.isEnabled() and not a.isSeparator():
                acts.append(a)
    return acts


def a_motion(r, w):
    """Many keys at once in Curves, the Clean Up tools, a curve's modifiers, constraints, sounds on the timeline, Sync, and Key All
    (docs/plans/motion-cleanup.md)."""
    from PySide6.QtWidgets import QMenu

    from orrunfx.app import clean_panel as CLEAN

    op = r.choice(["keys", "keys", "clean", "modifiers", "constrain", "sound", "sound_menu", "move_sound", "switch", "sync", "key_all",
                   "group"])
    nodes = [k for k, n in w.engine.scene.graph["nodes"].items() if n.get("type") == "rigid_box"]
    ed = w.curves
    if op in ("keys", "clean", "modifiers"):
        if not nodes:
            return
        k = r.choice(nodes)
        for comp in r.sample("xyz", 2):  # something to work on, positions a body can have
            w._graph_edit("set_keyframes", node=k, param="position", component=comp,
                          keys=[[f, r.uniform(0.2, 0.8), "bezier"] for f in range(0, 50, 7)])  # fmt: skip
        if k not in w.engine.scene.graph["nodes"]:
            return
        w._on_graph_node(k)
        w._refresh_anim()
    if op == "keys" and ed.channels:
        ed.select_all()
        if ed.rows() and r.random() < 0.5:
            ed.choose({c: r.sample(i, max(1, len(i) // 2)) for c, i in ed.rows().items() if i})
        do = r.choice(["grab", "scale", "copy", "duplicate", "delete", "menu"])
        if do in ("grab", "scale"):
            QTest.keyClick(ed, Qt.Key_G if do == "grab" else Qt.Key_S)
            QTest.keyClicks(ed, r.choice(["2", "-3", "0.5", "x4", "y0.1"]))
            QTest.keyClick(ed, r.choice([Qt.Key_Return, Qt.Key_Escape]))
        elif do == "copy":
            ed.copy()
            w.go_to(r.randint(0, 40))
            ed.paste()
        elif do == "duplicate":
            ed.duplicate()
            QTest.keyClick(ed, r.choice([Qt.Key_Return, Qt.Key_Escape]))
        elif do == "delete":
            ed.delete_chosen()
        elif rows := {c: i for c, i in ed.rows().items() if i}:
            c = r.choice(sorted(rows))
            m = ed.key_menu(c, r.choice(rows[c]))
            r.choice(_menu_actions(m)).trigger()
            m.deleteLater()
    elif op == "clean" and ed.channels:
        paths = [CLEAN.path_of(ed.node, c) for c in ed.channels]
        CLEAN.run(w, r.choice([n for n in CLEAN.TOOLS if n != "clean_up"]), paths, r.choice([None, (7.0, 35.0)]), ask=False)
    elif op == "modifiers":
        w.modifiers_btn.click()
        if ed.channels:
            ed.select_all()
        w.curve_modifiers.refresh()
        chan = w.curve_modifiers.channel()
        if chan:
            w.curve_modifiers._send(CLEAN.path_of(ed.node, chan), [{"type": t} for t in r.sample(["smooth", "lag", "spring", "noise", "stepped"], r.randint(0, 2))])
    elif op == "constrain":
        keys = w.ops.seen()
        if keys:
            m = QMenu(w)
            w.ops.fill_constraints(m, [r.choice(keys)])
            if acts := _menu_actions(m):
                r.choice(acts).trigger()
            m.deleteLater()
    elif op == "sound" and len(w.engine.scene.sounds) < 4:  # Add Sound opens a file dialog; the path is given here
        w._sound_edit("add_sound", file=_test_sound(), frame=float(r.randint(-5, 60)))
    elif op in ("sound_menu", "move_sound") and w.engine.scene.sounds:
        id_ = r.choice(list(w.engine.scene.sounds))["id"]
        if op == "move_sound":
            w.sound.move(id_, r.randint(-20, 20))
        else:
            m = w.sound.menu(id_)
            r.choice(_menu_actions(m)).trigger()
            m.deleteLater()
    elif op == "switch":
        r.choice([w.act_play_audio, w.act_audio_scrub]).trigger()
        w.go_to(r.randint(0, 48))
    elif op == "sync":
        r.choice(list(w.sync_actions.values())).trigger()
    elif op == "key_all" and w.rig.on and w.rig_panel is not None:
        w.rig_panel.key_all_btn.click()
    elif op == "group":
        w.group_btn.click()
    for d in w.findChildren(CLEAN.SettingsDialog):  # a tool that asks first: answered
        r.choice([d.accept, d.reject])()
        d.deleteLater()


def _test_sound():
    """A quarter second of a tone, made once."""
    from orrunfx.audio import wav

    p = Path(tempfile.gettempdir()) / f"orrunfx_monkey_{os.getpid()}.wav"
    if not p.exists():
        t = np.arange(12000) / 48000
        wav.write(p, np.repeat(0.2 * np.sin(2 * np.pi * 440 * t)[:, None], 2, 1), 48000, 24)
    return str(p)


def a_placing(r, w):
    """Ropes, cables and chains, things hung on them, small piles, and reference pictures, by the menus and their questions."""
    from PySide6.QtCore import QTimer

    from orrunfx.app import placing_ui as P

    o, ui = w.ops, w.placing
    keys = o.seen()
    if len(keys) > 14:
        return

    def answer(tries=40):
        d = ui.dialog
        if d is None:
            return QTimer.singleShot(5, lambda: answer(tries - 1)) if tries else None
        if "count" in d.form.options:
            d.form._set("count", r.randint(1, 3))
        if "seconds" in d.form.options:
            d.form._set("seconds", 0.3)
        d.accept() if r.random() < 0.8 else d.reject()

    op = r.choice(["cable", "hang", "settle", "drop", "picture", "background", "sides", "undo"])
    if op == "cable":
        r.choice([w.act_add_rope, w.act_add_cable, w.act_add_chain]).trigger()
    elif op == "undo":
        w.act_undo.trigger()
    elif op in ("hang", "settle", "drop"):
        if keys and r.random() < 0.7:
            o.set_picked(r.sample(keys, min(len(keys), r.randint(1, 3))))
        QTimer.singleShot(0, answer)
        {"hang": w.act_hang, "settle": w.act_settle, "drop": w.act_drop_copies}[op].trigger()
    else:
        path = _trace_picture(r)
        was = P.QFileDialog
        P.QFileDialog = type("Files", (), {"getOpenFileName": staticmethod(lambda *_a, **_k: (path if r.random() < 0.8 else "", "")),
                                           "getOpenFileNames": staticmethod(lambda *_a, **_k: ([path] * r.randint(0, 2), ""))})  # fmt: skip
        try:
            QTimer.singleShot(0, answer)
            {"picture": w.act_add_reference, "background": w.act_add_background, "sides": w.act_add_sides}[op].trigger()
        finally:
            P.QFileDialog = was


def a_menu_action(r, w):
    if r.random() < 0.15:  # Object > Apply, Set Origin or Snap
        m = QMenu()
        r.choice([w.ops.fill_apply, w.ops.fill_origin, w.ops.fill_snap])(m)
        r.choice([a for a in m.actions() if a.text()]).trigger()
        return
    getattr(w, r.choice(MENU_ACTIONS)).trigger()


ACTIONS = [
    (a_click_viewport, 6), (a_drag_viewport, 5), (a_wheel, 2), (a_key, 10), (a_undo_burst, 5), (a_select, 6),
    (a_edit_param, 6), (a_add_node, 5), (a_wire, 6), (a_delete_in_editor, 4), (a_drag_node, 3),
    (a_drag_socket, 4), (a_node_param, 5), (a_timeline, 8), (a_window, 4), (a_panels, 6), (a_scene, 1),
    (a_pattern, 3),
    (a_agent, 4), (a_spreadsheet, 4), (a_geometry_chain, 3), (a_animate, 5), (a_flags, 4), (a_handles, 4), (a_pose, 3), (a_dope, 2), (a_metal_sheet, 1), (a_assets, 3),
    (a_pyro, 1), (a_mpm, 1), (a_water, 1), (a_ocean, 1), (a_river, 1), (a_weather, 1), (a_force, 1), (a_tap, 1), (a_effect, 1), (a_feathers, 1), (a_scene_window, 2), (a_stage_bits, 3), (a_menu_action, 4), (a_node_look, 3), (a_network_edit, 3), (a_networks, 3), (a_zones, 2), (a_sim_parts, 2), (a_edit_mode, 4), (a_rig_mode, 3),
    (a_sculpt_mode, 3), (a_draw_modes, 3), (a_land_draw, 3), (a_scene_map, 3), (a_benches, 3), (a_scene_dope, 2), (a_lens_trays, 2),
]  # fmt: skip
ACTIONS.append((a_match_points, 3))
ACTIONS.append((a_story, 4))
ACTIONS.append((a_late_results, 2))  # issue 388's pattern (own line: the list above changes often)
ACTIONS.append((a_cameras, 4))  # Film cameras (docs/plans/film-camera.md)
ACTIONS.append((a_library, 3))  # the Library (docs/plans/asset-browser.md)
ACTIONS.append((a_parts, 3))  # the Parts workspace (docs/PARTS.md)
ACTIONS.append((a_village, 2))  # Village mode (docs/VILLAGES.md)
ACTIONS.append((a_several_objects, 4))  # Attach, group, select several (docs/ATTACH.md)
ACTIONS.append((a_motion, 4))  # docs/plans/motion-cleanup.md
ACTIONS.append((a_placing, 3))  # Piles, reference pictures, cables (docs/PLACING.md)
ACTIONS.append((a_paint_mode, 3))  # Paint mode (docs/plans/field-painter.md)


_PHOTO: list[str] = []


def _test_photo() -> str:
    """A small picture with a sky, a hill and a bright patch, written once per run."""
    if not _PHOTO:
        from orrunfx.terrain.images import write_png

        img = np.zeros((120, 160, 3), np.uint8)
        img[:50], img[50:], img[70:90, 40:90] = (90, 150, 230), (70, 110, 60), (240, 240, 240)
        _PHOTO.append(str(write_png(Path(tempfile.mkdtemp(prefix="monkey-photo-")) / "photo.png", img)))
    return _PHOTO[0]


def a_import_pattern(r, w):
    """File > Import Pattern: a picture by path (no dialog), clicks and drags with every tool, reading and stopping, a ready pattern grown on whoever is
    there, undo, and the Person panel's Hide page, while the rest of the app goes on."""
    if w.pattern_window is None or not w.pattern_window.isVisible():
        w.act_import_pattern.trigger()
    pw = w.pattern_window
    op = r.choice(["open", "ready", "tool", "click", "drag", "wheel", "button", "numbers", "hide", "close"])
    if op == "open":
        pw.open_picture(_test_photo())
    elif op == "ready":
        pw.show_pattern(r.choice(["pebbles", "nothing by that name"]))
    elif op == "tool":
        r.choice(list(pw.tools.values())).click()
    elif op in ("click", "drag"):
        a, b = rand_point(r, pw.sheet), rand_point(r, pw.sheet)
        QTest.mousePress(pw.sheet, r.choice([Qt.LeftButton, Qt.LeftButton, Qt.RightButton]), pos=a)
        for t in (0.3, 0.6, 1.0) if op == "drag" else ():
            QTest.mouseMove(pw.sheet, a + (b - a) * t + QPoint(0, int(40 * t * (1 - t))))
        QTest.mouseRelease(pw.sheet, Qt.LeftButton, pos=b if op == "drag" else a)
    elif op == "wheel":
        QApplication.sendEvent(pw.sheet, QWheelEvent(QPointF(5, 5), pw.sheet.mapToGlobal(QPointF(5, 5)), QPoint(0, 0), QPoint(0, r.choice([-240, 120])),
                                                     Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))
    elif op == "button":
        r.choice([pw.fit_btn, pw.undo_btn, pw.redo_btn, pw.read_btn, pw.stop_btn, pw.keep_btn, pw.clear_btn, pw.grow_btn, pw.copy_btn, pw.pins_btn]).click()
    elif op == "numbers":
        pw.name_.setText(r.choice(["Scales", "pebbles", "", "a/b"]))
        pw.about_px.setValue(r.uniform(0, 90))
        pw.across.setValue(r.uniform(8, 60))
        pw.gap.setValue(r.uniform(0, 40))
    elif op == "hide":
        w.show_person_tab(6)
        pp = w.person_panel
        for box in (pp.hide_area, pp.hide_side, pp.hide_pattern):
            box.setCurrentIndex(r.randrange(max(box.count(), 1)))
            box.activated.emit(box.currentIndex())
        s = r.choice([*pp.hide_num.values(), *pp.hide_whole.values(), *pp.hide_marble.values()])
        s.setValue(r.randrange(s.maximum() + 1))
        pp.hide_on.click()
    else:
        pw.close()


ACTIONS.append((a_import_pattern, 2))  # Import Pattern and the Hide page (docs/PATTERNS.md)


def a_match_photo(r, w):
    """File > Camera Match: open a photo by path (no dialog), then click, drag and zoom both pictures with every tool, trace, lay on the land,
    solve with any settings, undo, and close, while the rest of the app goes on."""
    if w.photo_window is None or not w.photo_window.isVisible():
        w.act_match_photo.trigger()
    pw = w.photo_window
    if pw.node() is None:
        pw.open_photo(_test_photo())
        return
    s = r.choice([pw.sheet, pw.sheet, pw.land])
    op = r.choice(["click", "click", "click", "drag", "drag", "wheel", "tool", "way", "tab", "name", "settings", "solve", "paint", "list", "button", "close"])
    if op in ("click", "drag", "wheel"):
        a, b = rand_point(r, s), rand_point(r, s)
        if op == "click":
            QTest.mouseClick(s, r.choice([Qt.LeftButton, Qt.LeftButton, Qt.RightButton]), r.choice([Qt.NoModifier, Qt.ShiftModifier]), a)
        elif op == "drag":
            button = r.choice([Qt.LeftButton, Qt.MiddleButton])
            QTest.mousePress(s, button, pos=a)
            for t in (0.4, 1.0):
                QTest.mouseMove(s, a + (b - a) * t)
            QTest.mouseRelease(s, button, pos=b)
        else:
            QApplication.sendEvent(s, QWheelEvent(QPointF(a), s.mapToGlobal(QPointF(a)), QPoint(0, 0), QPoint(0, r.choice([-240, 120])),
                                                  Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False))
    elif op == "tool":
        r.choice([*pw.tools.values(), pw.view_btn]).click()
    elif op == "way":
        r.choice(list(pw.ways.values())).click()
    elif op == "tab":
        pw.tabs.setCurrentIndex(r.randrange(2))
    elif op == "name":
        pw.outline_name.setText(r.choice(["Snow", "Shore", "Sky", ""]))
    elif op == "settings":
        r.choice([*pw.refine.values(), pw.skyline, pw.around, pw.may_move, pw.front]).click()
        pw.near.setValue(r.uniform(1, 100))
        pw.metres.setValue(r.uniform(0.1, 9))
        pw.weight.setValue(r.uniform(0, 3))
        pw.soft.setValue(r.uniform(0, 4))
        pw.close_gaps.setValue(r.uniform(0, 4))
        pw.reach.setValue(r.uniform(0.02, 0.5))
        pw.smallest.setValue(r.randrange(200))
        for box in (pw.along, pw.shore, pw.part, pw.shows, pw.picker):
            if box.count():
                box.setCurrentIndex(r.randrange(box.count()))
                box.activated.emit(box.currentIndex())
    elif op == "solve":
        pw.solve_btn.click()
    elif op == "paint":
        pw.map_name.setText(r.choice(["", "Snow"]))
        pw.paint_btn.click()
    elif op == "list":
        if pw.cut_btn.menu().actions() and r.random() < 0.5:
            r.choice(pw.cut_btn.menu().actions()).trigger()
        if pw.outlines.count():
            pw.outlines.itemClicked.emit(pw.outlines.item(r.randrange(pw.outlines.count())))
        if pw.known.count():
            pw.known.setCurrentRow(r.randrange(pw.known.count()))
    elif op == "button":
        names = ["photoForget", "photoClear", "photoNewOutline", "photoRemoveOutline", "photoClicksOver", "photoFit"]
        r.choice([*(pw.findChild(QPushButton, n) for n in names), pw.photo_undo_btn, pw.photo_redo_btn]).click()
    elif op == "close":
        pw.close()


ACTIONS.append((a_match_photo, 3))  # Match Photo (docs/PHOTO.md)


# -- invariants -------------------------------------------------------------------------------------
def check_consistent(w):
    from orrunfx.core import nets as NETS

    scene, graph = w.engine.scene, w.engine.scene.graph
    v = w.node_view
    bw, st = getattr(w, "bench_window", None), getattr(w, "stage", None)
    if bw is not None and st is not None:  # a panel lives in the bench's window or its drawer, never both
        for n, body in bw.bodies.items():
            assert st.drawers[n].body is None and body.window() is bw, f"{n} is in the window and its drawer"
    if v.asset_look is None:  # the editor shows one level of the graph (N3): compare with that level
        level = NETS.view(G.Graph(graph).describe(), graph, v.current_net) if NETS.nets(graph) else {
            "nodes": [{"id": k} for k in graph["nodes"]], "edges": graph["links"]}
        assert set(v.items_by_id) == {n["id"] for n in level["nodes"]}, "node editor out of step with the graph"
        edges = {(e.edge["from"], e.edge["out"], e.edge["to"], e.edge["in"]) for e in v.edges}
        # a zone's pairing wire is drawn as the zone region, not as a wire (N4), also where it crosses a subnet
        from orrunfx.app import node_zones as NZ

        shown_nodes = {n["id"]: n for n in level["nodes"]}
        want = {(e["from"], e["out"], e["to"], e["in"]) for e in level["edges"]
                if not NZ.is_zone_wire(e, {**shown_nodes, **{k: n for k, n in graph["nodes"].items()}})}
        assert edges == want, "wires out of step"
    astray = {n["net"] for n in graph["nodes"].values() if n.get("net")} - set(graph.get("nets") or {})
    assert not astray, f"nodes in subnets that are gone: {astray}"  # (validate doesn't look when no subnet is left)
    G.Graph(graph).validate()
    names = scene.object_names()
    assert len(names) == len(set(names)), f"duplicate object names {names}"
    shown = [w.outliner.topLevelItem(i).child(k).data(0, Qt.UserRole)
             for i in range(w.outliner.topLevelItemCount()) for k in range(w.outliner.topLevelItem(i).childCount())]
    assert sorted(n for n in shown if n) == sorted(names), "outliner out of step with the scene"
    assert w.selected is None or w.selected in names, f"selection {w.selected!r} points at nothing"
    assert w.viewport.hidden <= set(names)
    st = w.stage  # the frame stays whole: the two Ls never meet, and the sidebar shows the page its tab says
    if st is not None and st.host.width() > 600:
        assert st.main_l.geometry().right() < st.view_l.x() + st.view_l.width() - st.view_l.leg_w or not st.side_on()
        assert not st.side_on() or w.outliner.isVisibleTo(st.sidebar), "the object list left the sidebar"
    for d in docks(w):  # every panel still belongs to the window, whatever was done to it
        owner = d.parent()
        while owner is not None and owner is not w:  # floating tab groups sit in a Qt group window
            owner = owner.parent()
        body = d.widget() if d.widget() is not None else getattr(d, "stage_body", None)  # Stage: in a drawer
        assert owner is w and body is not None, f"panel {d.objectName()} came loose from the window"
        in_drawer = getattr(d, "stage_body", None) is not None  # Activity has no drawer: it may float in Stage
        assert w.stage is None or not in_drawer or body.window() in (w, bw), f"panel {d.objectName()} left the Stage drawers"
    # the cooked scene matches a fresh cook of the graph; an edit the app kept broken (keep_broken_edits, N2)
    # leaves the last good cook in place and the graph says so: then a fresh cook fails the same way
    if w.engine.graph_status().get("broken"):
        with pytest.raises(G.GraphError):
            G.Graph(graph).cook()
        return
    fresh = G.Graph(graph).cook()
    assert [b.name for b in fresh.rigid_boxes] == [b.name for b in scene.rigid_boxes]
    assert [f.name for f in fresh.liquid_bodies] == [f.name for f in scene.liquid_bodies]
    assert [b.name for b in fresh.breakables] == [b.name for b in scene.breakables if b.shape == "box"]
    assert [g.name for g in fresh.gas_sources] == [g.name for g in scene.gas_sources]


# GitHub's Windows machines have no Vulkan driver, which every PC the app runs on has: a sim added there can only say so.
# (ui-stress installs the app's lavapipe on them, which sets this variable, and runs 30 seeds a night with sims)
NO_VULKAN = sys.platform == "win32" and "GITHUB_ACTIONS" in os.environ and not os.environ.get("ORRUNFX_LAVAPIPE_ICD")


def a_everyday(r, w):
    """Reset, copy, paste and presets on a field, saved views, find and arrange nodes (docs/plans/everyday-interface.md)."""
    sf = w.setting_fields
    op = r.choice(["menu", "menu", "ladder", "preset", "view", "view", "find", "tidy", "buttons"])
    fields = [x for x in sf.fields if x.isVisible()]
    if op == "menu" and fields:
        rows = [a for a in sf.menu(r.choice(fields)).actions() if a.isEnabled() and not a.isSeparator()]
        r.choice(rows).trigger()
    elif op == "ladder":
        spins = [x for x in fields if hasattr(x, "ladder")]
        if spins:
            s = r.choice(spins)
            at = s.mapToGlobal(s.rect().center())
            s.ladder.press(at)
            s.ladder.open()
            s.ladder.move(at + QPoint(0, r.randrange(-60, 60)))
            s.ladder.move(at + QPoint(r.randrange(40, 200), 0))
            s.ladder.end(keep=r.random() < 0.5)
    elif op == "preset":
        nodes = [k for k, n in w.engine.scene.graph["nodes"].items() if n["params"]]
        if nodes:
            k = r.choice(nodes)
            kind = w.engine.scene.graph["nodes"][k]["type"]
            sf.save_preset(k, kind, f"monkey {r.randrange(10**9)}")
            m = QMenu()
            sf.fill_presets(m, k)
            r.choice([a for a in m.actions() if a.menu() is None and a.text() and not a.text().endswith("…")]).trigger()
    elif op == "view":
        if r.random() < 0.5:
            w.saved_views.save(f"View {r.randrange(4)}")
        else:
            r.choice(w.act_views).trigger()
    elif op == "find":
        w.node_view.findRequested.emit()
        w.palette.input.setText(r.choice(["box", "s", "zz"]))
        QTest.keyClick(w.palette.input, r.choice([Qt.Key.Key_Return, Qt.Key.Key_Escape]))
        w.palette.hide()
    elif op == "tidy":
        w.node_view.tidy()
    elif op == "buttons" and getattr(w, "stage", None) is not None:
        r.choice([w.graph_add_btn, w.graph_group_btn, w.group_btn]).click()
        if (menu := QApplication.activePopupWidget()) is not None:
            menu.close()


ACTIONS.append((a_everyday, 4))


def run_monkey(app, w, errors, seed, steps):
    r = random.Random(seed)
    funcs, weights = zip(*ACTIONS, strict=True)
    log = []
    began = time.monotonic()
    for i in range(steps):
        if time.monotonic() - began > SESSION_S:  # everything below still checks what it did
            warnings.warn(f"seed {seed} did {i} of {steps} steps in {SESSION_S / 60:.0f} minutes", stacklevel=1)
            break
        f = r.choices(funcs, weights)[0]
        log.append(f.__name__)
        try:
            f(r, w)
        except Exception:  # a direct call raising is a bug too
            errors.items.append(f"step {i} {f.__name__}:\n{traceback.format_exc()}")
        pump(app, r.choice([0.0, 0.0, 0.01, 0.03]))
        if errors.items:
            break
    w.stop()
    try:
        settle(app, w)
    except pytest.fail.Exception as e:  # name the seed and the last steps, so a hang can be replayed
        pytest.fail(f"seed {seed}, after {' → '.join(log[-20:])}: {e}")
    trail = " → ".join(log[-12:])
    assert not errors.items, f"seed {seed}: exception after {trail}\n\n" + "\n".join(errors.items)
    # worker failures from commands the engine refused are fine (they are messages to the user);
    # anything that is not a CommandError is a crash in the engine
    crashes = [m for m in w.failures if "Traceback" in m or "Error:" in m and "CommandError" not in m]
    if NO_VULKAN:
        crashes = [m for m in crashes if "no Vulkan device for the sims" not in m]
    assert not crashes, f"seed {seed}: worker crashed after {trail}\n" + "\n".join(crashes)
    try:
        check_consistent(w)
    except AssertionError as e:
        activity = [w.log.item(i).text() for i in range(max(0, w.log.count() - 15), w.log.count())]
        raise AssertionError(f"seed {seed}, after {' → '.join(log[-20:])}: {e}\nactivity: {activity}") from None


# settle finds hangs (nothing done for 600 s). This is for a whole session: SESSION_S, then the queue it left. On GitHub's
# machines without a graphics card one in 48 passed 70 minutes while every step still got on (2026-12-27), before
# ``cancel_cooks``.
@pytest.mark.timeout(4200)
@pytest.mark.parametrize("seed", SEEDS)
def test_monkey(app, window, errors, seed):
    run_monkey(app, window, errors, seed, STEPS)


# -- targeted bursts ----------------------------------------------------------------------------------
def test_rapid_undo_redo_does_not_desync(app, window, errors):
    w = window
    for i in range(6):
        w.add_node("array", [100.0 * i, 300.0])
    w.add_link("heavy", "objects", "array1", "objects")
    w.add_link("array1", "objects", "rigid_solver", "objects")
    settle(app, w)
    for _ in range(40):
        w.undo()
    for _ in range(40):
        w.redo()
    for _ in range(25):
        w.undo()
        w.redo()
        w.undo()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    check_consistent(w)


@pytest.mark.parametrize("seed", [1, 2])
def test_split_areas_mixed_with_everyday_steps(app, window, errors, seed):
    from orrunfx.app.stage.window import VERBS

    r = random.Random(seed)
    w = window
    w.set_shading("solid")  # quick to draw
    for i in range(50):
        k = r.random()
        if k < 0.55:
            _areas(w, r)
        elif k < 0.7:
            w._stage_verb(r.choice([v.name for v in VERBS if v.workspace]))
        elif k < 0.8:
            _right_click(w, r)
        elif k < 0.9:
            w.toggle_drawer(r.choice(["Lens", "Timeline", "Graph", "Library", "Curves"]))
        else:
            w.resize(r.randint(900, 2200), r.randint(600, 1200))
        app.processEvents()
        c, v = w.stage.split, w.viewport
        shown = [n.id for n in c.areas.views() if n.id in c.shown()]
        assert not shown or [x.id for x in v.view_list] == shown, f"step {i}: the views drawn are the views there are"
        assert v.view_now in v.view_list and c.areas.views(), i
        assert set(c.areas.editors()) <= set(w.stage_open), i
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)


@pytest.mark.parametrize("seed", [1, 2])
def test_cameras_mixed_with_everyday_steps(app, window, errors, seed):
    r = random.Random(seed)
    for i in range(60):
        f = r.choices([a_cameras, a_undo_burst, a_timeline, a_click_viewport, a_drag_viewport, a_wheel, a_select], [8, 1, 2, 2, 2, 1, 1])[0]
        try:
            f(r, window)
        except Exception:
            errors.items.append(f"step {i} {f.__name__}:\n{traceback.format_exc()}")
        pump(app, 0.0)
        assert not errors.items, errors.items[0]
    window.stop()
    settle(app, window)
    assert not errors.items, errors.items[0]


@pytest.mark.parametrize("seed", [1, 2])
def test_parts_mixed_with_everyday_steps(app, window, errors, seed):
    r = random.Random(seed)
    for i in range(25):
        f = r.choices([a_parts, a_undo_burst, a_click_viewport, a_drag_viewport, a_wheel, a_select], [14, 1, 1, 1, 1, 1])[0]
        try:
            f(r, window)
            if f is a_parts and r.random() < 0.6:
                settle(app, window)
                window.parts_mode.wait()
        except Exception:
            errors.items.append(f"step {i} {f.__name__}:\n{traceback.format_exc()}")
        pump(app, 0.0)
        assert not errors.items, errors.items[0]
    window.stop()
    settle(app, window)
    assert not errors.items, errors.items[0]


@pytest.mark.parametrize("seed", [1, 2])
def test_village_mode_mixed_with_everyday_steps(app, window, errors, seed):
    r = random.Random(seed)
    for i in range(30):
        f = r.choices([a_village, a_undo_burst, a_click_viewport, a_drag_viewport, a_wheel, a_select], [10, 1, 1, 1, 1, 1])[0]
        try:
            f(r, window)
            if f is a_village and window.village_mode.active and r.random() < 0.5:
                settle(app, window)
                window.village_mode.wait()
        except Exception:
            errors.items.append(f"step {i} {f.__name__}:\n{traceback.format_exc()}")
        pump(app, 0.0)
        assert not errors.items, errors.items[0]
    window.stop()
    settle(app, window)
    assert not errors.items, errors.items[0]


def test_every_effect_added_scrubbed_and_undone(app, window, errors):
    from orrunfx.core.effect_presets import EFFECTS

    w = window  # the scrubbed frames are simulated here: no cook is cancelled
    for kind in EFFECTS:
        w.add_effect(kind)
        settle(app, w, cancel_cooks=False)
        for f in (6, 2, 10):
            w.slider.setValue(f)
        w.undo()
        settle(app, w, cancel_cooks=False)  # (Redo looks at what is undone already)
        w.redo()
        settle(app, w, cancel_cooks=False)
    assert len(w.engine.effect_outputs()) == len(EFFECTS)
    check_consistent(w)
    for _ in EFFECTS:
        w.undo()
        settle(app, w, cancel_cooks=False)
    assert not w.engine.effect_outputs()
    check_consistent(w)


def test_every_window_added_filled_in_and_undone(app, window, errors):
    from PySide6.QtWidgets import QPushButton

    from orrunfx.app.widgets import LinesEdit
    from orrunfx.core.window_presets import WINDOWS
    from orrunfx.core.windows import LOOKS

    w = window
    for i, kind in enumerate(WINDOWS):
        w.add_window(kind, list(LOOKS)[i % len(LOOKS)])
        settle(app, w)
        net = w.selected_node
        assert net in w.engine.scene.graph["nets"]  # what was added is picked, and its Lens shows
        w.findChild(QPushButton, "windowAdd_list").click()
        settle(app, w)
        box = w.findChildren(LinesEdit)[-1]
        box.setPlainText("One | 1\nTwo | 2")
        box.commit()
        settle(app, w)
        rows = [n["params"].get("rows") for n in w.engine.scene.graph["nodes"].values() if n["type"] == "window_list"]
        assert "One | 1\\nTwo | 2" in rows
    assert len(w.engine.effect_outputs()) == len(WINDOWS)
    check_consistent(w)
    for _ in range(3 * len(WINDOWS)):
        w.undo()
        settle(app, w)
    assert not w.engine.effect_outputs()
    check_consistent(w)


def test_late_worker_results_never_reach_what_is_gone(app, window, errors):
    """Issue 388's pattern as a burst: live skin and geometry jobs overtaken by the tool turning off, the selection
    moving and scrubbing, again and again, with the character imported (a_late_results)."""
    if not HAVE_USD:
        pytest.skip("the test character is a USD package")
    w = window
    w.import_character(str(TEST_BODY))
    settle(app, w)
    r = random.Random(388)
    for _ in range(30):
        a_late_results(r, w)
    settle(app, w)
    pump(app, 0.5)
    assert not errors.items, "\n".join(errors.items)
    assert w.rig.results.parent() is w  # dropped with the window, whatever is still queued
    check_consistent(w)


def test_many_nodes(app, window, errors):
    w = window
    w.add_node("merge", [400.0, 400.0])
    settle(app, w)
    for i in range(60):
        w.add_node("rigid_box", None)
    settle(app, w)
    assert len(w.engine.scene.rigid_boxes) == 63
    for i in range(20):
        w.node_view.select_node(f"box{i + 1}")
        w._on_graph_node(f"box{i + 1}")
        w.select(f"box{i + 1}")
        w.delete_selected()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    assert len(w.engine.scene.rigid_boxes) == 43
    check_consistent(w)


def test_scan_skin_import_and_adjust_in_the_window(app, window, errors):
    """File > Import Scanned Skin (path given) and then Skin Adjust on it, through the window's own queue."""
    w = window
    w.import_scan_skin(str(_test_scan()))
    settle(app, w)
    w.send("field_skin_adjust", node="scan", tan=0.5, age=0.4)
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    nodes = w.engine.scene.graph["nodes"]
    assert nodes["scan"]["type"] == "scan_skin_import"
    assert any(n["type"] == "skin_adjust" for n in nodes.values())
    check_consistent(w)


def test_settling_cancels_the_cook_an_edit_left(app, window):
    w = window
    w.cook_to(2)
    settle(app, w, cancel_cooks=False)
    assert w.last_cooked == 2
    w.slider.blockSignals(True)
    w.slider.setValue(w.end_frame)
    w.slider.blockSignals(False)
    w._scene_changed(w.end_frame)  # as every edit does: with auto-cook on, all frames up to the playhead again
    settle(app, w)
    assert 0 < w.last_cooked < w.end_frame and w.cooking is None


def test_hammering_keys_while_cooking(app, window, errors):
    w = window
    w.cook_to(20)
    for i in range(80):
        QTest.keyClick(w, [Qt.Key_Right, Qt.Key_Left, Qt.Key_Space, Qt.Key_Z, Qt.Key_X][i % 5],
                       Qt.ControlModifier if i % 5 == 3 else Qt.NoModifier)
        names = w.engine.scene.object_names()
        if i % 10 == 0 and names:  # X may have deleted everything; that is fine
            w.select(names[0])
            if w.selected is None:
                continue
            # both kinds have a density; the test must not read the engine itself, the worker may be mid-undo
            w._edit(w.selected, "density", None, 500.0 + i)
        pump(app, 0.005)
    w.stop()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    check_consistent(w)


def test_rearranging_panels_while_playing_and_cooking(app, window, errors):
    """Drag panels around, float, re-dock and resize the window while the sim plays and the graph cooks."""
    w = window
    r = random.Random(7)
    w.cook_to(12)
    w.toggle_play()
    for i in range(150):
        a_panels(r, w)
        if i % 3 == 0:  # keep clicking and editing in between
            r.choice([a_click_viewport, a_key, a_node_param, a_drag_node, a_edit_param, a_wire])(r, w)
        if i % 25 == 0:
            w.cook_to(r.randint(0, 20))
            if not w.play_timer.isActive():  # keep it playing the whole time
                w.toggle_play()
        pump(app, r.choice([0.0, 0.005, 0.02]))
        assert not errors.items, f"step {i}:\n" + "\n".join(errors.items)
    w.stop()
    settle(app, w)
    assert not errors.items, "\n".join(errors.items)
    crashes = [m for m in w.failures if "Traceback" in m or "Error:" in m and "CommandError" not in m]
    assert not crashes, "\n".join(crashes)
    check_consistent(w)
    # every panel can be brought back and used after all that
    for d in docks(w):
        d.setFloating(False)
        d.show()
    w.set_workspace("Layout")
    pump(app, 0.05)
    w.add_node("rigid_box", None)
    settle(app, w)
    check_consistent(w)
