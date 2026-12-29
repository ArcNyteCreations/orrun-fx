import time, tempfile, os
from PySide6.QtCore import QPoint, QPointF, Qt, QEvent
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
class Ctx:
    limit = float(os.environ.get("FZ_LIMIT", "120"))
    def __init__(s, w, app): s.w, s.app = w, app; s.tmp = tempfile.mkdtemp()
    def idle(s):
        w = s.w
        return not w.pending and not w.busy and w.geo_jobs.idle and (w.brick_jobs is None or w.brick_jobs.idle)
    def quiet(s, t):
        e = time.time() + t
        while time.time() < e and not s.idle(): yield None
    def fresh(s):
        s.w.edit_mode.set_mode("object") if s.w.edit_mode.mode != "object" else None
        s.w.set_shading("solid"); s.w.send("new_scene"); e = time.time() + 1
        while time.time() < e: yield None
        yield from s.quiet(120)
    def drag(s, a, b, btn=Qt.LeftButton, mod=Qt.NoModifier, n=10):
        vp = s.w.viewport; W, H = vp.width(), vp.height()
        p = [QPoint(int(W * (a[0] + (b[0] - a[0]) * i / n)), int(H * (a[1] + (b[1] - a[1]) * i / n))) for i in range(n + 1)]
        QTest.mousePress(vp, btn, mod, p[0])
        for q in p[1:]:
            QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(q), QPointF(vp.mapToGlobal(q)), Qt.NoButton, btn, mod))
        QTest.mouseRelease(vp, btn, mod, p[-1])
def P(m, n): return next(iter(getattr(__import__(m, fromlist=["x"]), n)))
def node(S, t, name, params=None, show=True):
    S.w._graph_edit("create_node", type=t, name=name, params=params or {})
    if show: S.w._graph_edit("set_node_flag", node=name, flag="display")
def wire(S, a, o, b, i): S.w._graph_edit("connect", source=a, output=o, target=b, input=i)

def s_shapes(S):
    w = S.w
    for k in ("field_box", "field_sphere", "field_torus"):
        yield f"add {k}", lambda k=k: w.add_shape(k), None
    yield "orbit", lambda: S.drag((.3, .5), (.7, .5), Qt.MiddleButton), None
    yield "undo", w.undo, None
    yield "redo", w.redo, None
    yield "save", lambda: w.send("save_scene", path=S.tmp + "/a.orrun"), None
    for m in ("wire", "xray", "heatmap", "color", "lit", "solid"):
        yield f"shading {m}", lambda m=m: w.set_shading(m), None
def s_places(S):
    for p in ("mountain_morning", "cottage_interior", "old_ruin", "night_lake", "cave"):
        yield f"open place {p}", lambda p=p: S.w.load_preset(p), None
        yield f"look around {p}", lambda: S.drag((.3, .5), (.7, .5), Qt.MiddleButton), 3
        yield f"save {p}", lambda: S.w.send("save_scene", path=S.tmp + "/p.orrun"), None
def s_presets(S):
    for p in ("fluid_tank_gate", "dam_break", "heavy_splash", "cloth_gate", "destruction_gate"):
        yield f"open {p}", lambda p=p: S.w.load_preset(p), None
        yield f"play {p}", lambda: S.w.toggle_play(), 12
        yield f"stop {p}", lambda: S.w.stop(), None
def s_person(S):
    w = S.w
    yield "new person", lambda: w.send("new_character", name="Ann"), None
    yield "person page", lambda: w.show_person(), None
    yield "select", lambda: w.select("Ann"), None
    yield "slider", lambda: w.send("set_character_sliders", name="Ann", values={"height": .8}), None
    yield "head window", lambda: w.show_head("Ann"), None
    yield "head window settle", lambda: None, 8
    yield "rig mode", lambda: w.edit_mode.set_mode("rig"), None
    yield "object mode", lambda: w.edit_mode.set_mode("object"), None
    yield "second person", lambda: w.send("new_character", name="Bob"), None
    yield "undo", w.undo, None
    yield "save", lambda: w.send("save_scene", path=S.tmp + "/b.orrun"), None
def s_modes(S):
    w = S.w
    yield "sphere", lambda: node(S, "field_sphere", "ball", {"radius": .3}), None
    yield "edit mode on", lambda: w.edit_mode.set_mode("edit"), None
    yield "edit mode off", lambda: w.edit_mode.set_mode("object"), None
    yield "paint mode on", lambda: w.stage.mode_actions["paint"].trigger(), None
    yield "paint stroke 1", lambda: S.drag((.45, .45), (.55, .5)), None
    yield "paint stroke 2", lambda: S.drag((.45, .5), (.55, .55)), None
    yield "paint off", lambda: w.edit_mode.set_mode("object"), None
    yield "body", lambda: node(S, "character_body", "arm"), None
    yield "sculpt on", lambda: w.edit_mode.set_mode("sculpt"), None
    yield "sculpt stroke 1", lambda: S.drag((.45, .5), (.55, .5)), None
    yield "sculpt stroke 2", lambda: S.drag((.45, .52), (.55, .52)), None
    yield "sculpt off", lambda: w.edit_mode.set_mode("object"), None
def s_sculpt(S):
    w = S.w
    yield "sphere", lambda: node(S, "field_sphere", "ball", {"radius": .3}), None
    yield "sculpt on", lambda: print("  entered:", w.edit_mode.set_mode("sculpt"), w.edit_mode.mode), None
    for k in (1, 2, 3): yield f"sculpt stroke {k}", lambda k=k: S.drag((.45, .45 + .03 * k), (.55, .5)), None
    yield "undo stroke", lambda: w.act_undo.trigger(), None
    yield "sculpt off", lambda: w.edit_mode.set_mode("object"), None
def s_files(S):
    """A big model file (FZ_BIG, an .obj): as a prop, as a scene file, saved, opened again."""
    w = S.w; p = os.environ["FZ_BIG"]
    yield "import prop", lambda: w.import_prop(p), None
    yield "save", lambda: w.send("save_scene", path=S.tmp + "/f.orrun"), None
    yield "new", lambda: w.send("new_scene"), None
    yield "import scene file", lambda: w.import_scene_file(p), None
    yield "new again", lambda: w.send("new_scene"), None
    yield "open it again", lambda: w.send("load_scene", path=S.tmp + "/f.orrun"), None
def s_places2(S):
    for p in ("cottage_interior", "old_ruin", "night_lake", "cave"):
        yield f"open place {p}", lambda p=p: S.w.load_preset(p), None
        yield f"look around {p}", lambda: S.drag((.3, .5), (.7, .5), Qt.MiddleButton), 3
def s_terrain(S):
    w = S.w
    yield "new land", lambda: w.send("terrain_start", preset=__import__("orrunfx.terrain.presets",fromlist=["x"]).PRESETS.__iter__().__next__()) , None
    yield "look", lambda: S.drag((.3, .5), (.7, .5), Qt.MiddleButton), 3
    yield "village", lambda: w.send("village_add"), None
def s_sims(S):
    w = S.w
    for a in ("act_add_water", "act_add_cloth", "act_add_ocean", "act_add_river"):
        yield a, lambda a=a: getattr(w, a).trigger(), None
        yield "play " + a, lambda: w.toggle_play(), 8
        yield "stop " + a, lambda: w.stop(), None
        yield "new scene", lambda: w.send("new_scene"), None
    for c, k in (("create_pyro", dict(preset=P("orrunfx.gas.presets","PYRO_PRESETS"), name="fire")), ("create_weather", dict(preset=P("orrunfx.weather.presets","WEATHER_PRESETS"))), ("create_tap", dict(preset=P("orrunfx.flip.tap_presets","TAP_PRESETS")))):
        yield c, lambda c=c, k=k: w.send(c, **k), None
        yield "play " + c, lambda: w.toggle_play(), 8
        yield "stop " + c, lambda: w.stop(), None
        yield "new scene", lambda: w.send("new_scene"), None
def s_rendered(S):
    w = S.w
    def drew(n=5):
        r = getattr(w.viewport, "_rendered", None)
        return r is not None and (r.failed is not None or (r.sv is not None and r.info is not None and r.info.still_n >= n))
    yield "box", lambda: w.add_shape("field_box"), None
    yield "rendered on", lambda: w.stage.view_buttons["rendered"].click(), drew
    yield "rendered orbit", lambda: S.drag((.3, .5), (.7, .5), Qt.MiddleButton), 4
    yield "rendered add sphere", lambda: w.add_shape("field_sphere"), 12
    yield "rendered light", lambda: w.light_preset("portrait"), 10
    yield "rendered new person", lambda: w.send("new_character", name="Cid"), 60
    yield "rendered orbit person", lambda: S.drag((.3, .5), (.7, .5), Qt.MiddleButton), 6
    yield "back to solid", lambda: w.set_shading("solid"), None
def s_windows(S):
    w = S.w
    yield "box", lambda: w.add_shape("field_box"), None
    for n, f in [("preferences", w.show_preferences), ("palette", w.open_palette), ("library", lambda: w.act_library.trigger()),
                 ("render window", w.show_render), ("story", w.show_story), ("match photo", w.show_match_photo),
                 ("match points", w.show_match_points), ("import pattern", w.show_import_pattern), ("start screen", w.show_start_screen),
                 ("components", w.show_components), ("person", w.show_person), ("hand", w.show_hand), ("drivers", w.show_drivers),
                 ("creature", w.show_creature), ("breath", w.show_breath)]:
        yield "open " + n, f, 3
        yield "again " + n, f, 1.5
def s_bignodes(S):
    w = S.w
    for i in range(10):
        yield f"30 nodes #{i}", lambda i=i: [w._graph_edit("create_node", type="field_sphere", name=f"n{i}_{j}", pos=[j * 180, i * 200]) for j in range(30)], None
    yield "one edit in 300", lambda: w._graph_edit("set_node_param", name="n0_0", param="radius", value=.4), None
    yield "undo in 300", w.undo, None
def s_manyobjects(S):
    w = S.w
    n = 3 if os.environ.get("FZ_SMALL") == "1" else 20  # (software drawing takes a minute a step with 40 of them)
    for i in range(2 if n == 3 else 6):
        yield f"{n} shapes #{i}", lambda i=i: [w.add_shape("field_box") for j in range(n)], None
    yield "one more", lambda: w.add_shape("field_sphere"), None
    yield "select", lambda: w.select(w.engine.scene.object_names()[0]) if w.engine.scene.object_names() else None, 1.5
    yield "undo", w.undo, None
def s_menus(S):
    w = S.w
    yield "box", lambda: w.add_shape("field_box"), None
    skip = ("quit", "exit", "close", "render final", "update", "install")
    for k in sorted(k for k in vars(w) if k.startswith("act_")):
        a = getattr(w, k)
        if not hasattr(a, "trigger") or any(x in a.text().lower() for x in skip): continue
        yield "menu " + k, a.trigger, None

def s_import(S):
    """FZ_BODY: an imported character (Kestrel on Obelisk), first in Lit, then again with Rendered on."""
    w = S.w; p = os.environ["FZ_BODY"]; S.limit = 900
    def drew(n=5):
        r = getattr(w.viewport, "_rendered", None)
        return r is not None and (r.failed is not None or (r.sv is not None and r.info is not None and r.info.still_n >= n))
    yield "lit", lambda: w.set_shading("lit"), None
    yield "import body in Lit", lambda: w.send("import_body", path=p, name="Kes"), None
    yield "settle", lambda: None, 5
    yield "select her", lambda: w.select("Kes"), None
    yield "orbit", lambda: S.drag((.3, .5), (.7, .5), Qt.MiddleButton), 3
    yield "pose page", lambda: w.pose_character("Kes"), None
    yield "head window", lambda: w.show_head("Kes"), 6
    yield "rendered on", lambda: w.stage.view_buttons["rendered"].click(), drew
    yield "rendered orbit", lambda: S.drag((.3, .5), (.7, .5), Qt.MiddleButton), 5
    yield "rendered light", lambda: w.light_preset("portrait"), 15
    yield "save", lambda: w.send("save_scene", path=S.tmp + "/k.orrun"), None
    yield "undo", w.undo, None
    yield "redo", w.redo, None
    yield "open it again", lambda: w.send("load_scene", path=S.tmp + "/k.orrun"), None
    yield "new scene", lambda: w.send("new_scene"), None
    yield "import body in Rendered", lambda: w.send("import_body", path=p, name="Kes2"), None
    yield "until drawn", lambda: None, drew
def s_looks(S):
    """Every view mode over scenes that together draw with all of the view's programs (vk/programs.py)."""
    w = S.w
    def modes(what):
        for m in ("wire", "xray", "heatmap", "color", "lit", "solid"):
            yield f"{what} in {m}", lambda m=m: w.set_shading(m), 1.5
    yield "sphere", lambda: w.add_shape("field_sphere"), None
    yield "person", lambda: w.send("new_character", name="Ann"), None
    yield "pick it", lambda: w.select("Ann"), None
    yield from modes("person")
    for p in ("fluid_tank_gate", "destruction_gate", "cloth_gate", "night_lake", "mountain_morning"):
        yield f"open {p}", lambda p=p: w.load_preset(p), None
        yield f"play {p}", lambda: w.toggle_play(), 4
        yield f"stop {p}", lambda: w.stop(), None
        yield from modes(p)
def s_scene(S):
    """A scene file of your own: FZ_SCENE=path. In Lit, as it is while its objects are still being worked out."""
    w = S.w
    yield "open the scene", lambda: (w.set_shading("lit"), w.send("load_scene", path=os.environ["FZ_SCENE"])), float(os.environ.get("FZ_WAIT", "60"))
    yield "look around", lambda: S.drag((.3, .5), (.7, .5), Qt.MiddleButton), 10
