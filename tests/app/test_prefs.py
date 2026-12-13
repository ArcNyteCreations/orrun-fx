# SPDX-License-Identifier: GPL-3.0-or-later
"""Preferences (app/prefs.py, prefs_apply.py): the store, its versions, search, and that every setting is wired."""

import json
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import prefs as P  # noqa: E402
from orrunfx.app import prefs_apply as PA  # noqa: E402
from orrunfx.app import prefs_names as N  # noqa: E402
from orrunfx.app import theme as T  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _factory_tokens():
    yield
    T.set_tokens(T.FACTORY)  # a theme test must not repaint the tests after it


def wait(app, cond, timeout=60):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def window(app, prefs=None, **kw):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(end_frame=24, prefs=prefs, **kw)
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    return w


# -- the model ---------------------------------------------------------------------------------------------------
def test_every_setting_has_a_section_name_and_help():
    for s in P.SETTINGS:
        assert s.section in P.SECTIONS and s.kind in P.KINDS, s.key
        assert N.setting(s.key) != f"setting.{s.key}", f"{s.key} has no name in prefs_names.py"
        assert N.tip(s.key), f"{s.key} has no help line"
        if s.group:
            assert N.group(s.section, s.group) != f"group.{s.section}.{s.group}", s.key
        if s.kind == "choice" and s.choices_fn is None:
            for o in s.choices:
                assert N.choice(s.key, o) != f"choice.{s.key}.{o}", f"{s.key} choice {o!r} has no name"
        assert s.check(s.default) == s.default, f"{s.key}'s default fails its own check"
    for sec in P.SECTIONS:
        assert N.section(sec) != f"section.{sec}"


def test_checks_clamp_and_refuse():
    p = P.Preferences()
    p.set("interface.scale", 9)
    assert p.get("interface.scale") == 3.0  # clamped to the top
    p.set("viewport.msaa", "4")  # a choice read back from text (JSON, QSettings)
    assert p.get("viewport.msaa") == 4
    for key, bad in (("viewport.msaa", 3), ("interface.tooltips", "yes"), ("theme.colours", {"accent": 1}),
                     ("interface.scale", float("nan")), ("paths.logs", 5)):
        with pytest.raises(ValueError):
            p.set(key, bad)
    with pytest.raises(KeyError):
        p.get("no.such")


def test_store_keeps_only_changes_and_a_version(tmp_path):
    f = tmp_path / "prefs.json"
    p = P.Preferences(f)
    p.set("viewport.fov", 50)
    doc = json.loads(f.read_text())  # auto-saved on change
    assert doc["orrunfx_prefs"] == 1 and doc["version"] == P.PREFS_VERSION
    assert doc["values"] == {"viewport.fov": 50.0}
    p.set("viewport.fov", 40)  # back to the default: dropped from the file
    assert json.loads(f.read_text())["values"] == {}
    assert (tmp_path / "prefs.json.bak").exists()
    q = P.Preferences(f)
    p.set("nav.invert_zoom", True)
    q.load()
    assert q.get("nav.invert_zoom") is True and not q.dirty


def test_auto_save_off_waits_for_save(tmp_path):
    f = tmp_path / "prefs.json"
    p = P.Preferences(f)
    p.set("save.auto_save_prefs", False)
    saved = f.read_text()  # turning it off is itself saved
    p.set("viewport.grid", False)
    assert f.read_text() == saved and p.dirty
    p.save()
    assert json.loads(f.read_text())["values"]["viewport.grid"] is False and not p.dirty


def test_bad_newer_and_older_files(tmp_path, monkeypatch):
    f = tmp_path / "prefs.json"
    f.write_text("{not json")
    p = P.Preferences(f)
    assert p.load().skipped and p.get("viewport.fov") == 40.0  # broken file: defaults, never a crash
    f.write_text(json.dumps({"orrunfx_prefs": 1, "version": 99, "values": {
        "viewport.fov": 60, "future.thing": 1, "viewport.msaa": 5}}))
    rep = p.load()
    assert p.get("viewport.fov") == 60.0 and rep.taken == ["viewport.fov"]
    assert any("newer" in s for s in rep.skipped) and any("future.thing" in s for s in rep.skipped)
    assert any("viewport.msaa" in s for s in rep.skipped)
    # an old file goes through the migrations (a release that renamed a setting adds a step)
    monkeypatch.setattr(P, "PREFS_VERSION", 2)
    monkeypatch.setitem(P.MIGRATIONS, 1, lambda v: {("viewport.fov" if k == "view.lens" else k): x
                                                    for k, x in v.items()})
    f.write_text(json.dumps({"orrunfx_prefs": 1, "version": 1, "values": {"view.lens": 70}}))
    rep = p.load()
    assert rep.migrated_from == 1 and p.get("viewport.fov") == 70.0


def test_export_import_reset_and_watch(tmp_path):
    p = P.Preferences()
    seen = []
    unwatch = p.watch(lambda k, v: seen.append((k, v)), "nav.")
    p.set("nav.zoom_speed", 2.0)
    p.set("viewport.grid", False)
    assert seen == [("nav.zoom_speed", 2.0)]
    out = p.export(tmp_path / "mine.json")
    q = P.Preferences()
    q.set("anim.loop", False)
    rep = q.import_file(out)  # merge: keeps what the file doesn't say
    assert q.get("nav.zoom_speed") == 2.0 and q.get("viewport.grid") is False and q.get("anim.loop") is False
    assert set(rep.taken) == {"nav.zoom_speed", "viewport.grid"}
    p.reset("nav.zoom_speed")
    assert p.get("nav.zoom_speed") == 1.0 and seen[-1] == ("nav.zoom_speed", 1.0)
    assert p.reset_all("viewport") == ["viewport.grid"] and p.values == {}
    unwatch()
    p.set("nav.pan_speed", 2.0)
    assert seen[-1][0] == "nav.zoom_speed"


def test_search_matches_names_help_and_sections():
    p = P.Preferences()
    keys = lambda text: [s.key for s in p.search(text)]  # noqa: E731
    assert "viewport.msaa" in keys("anti aliasing")
    assert set(keys("undo")) == {"system.undo_steps", "system.undo_memory_mb"}
    assert "viewport.matcap" in keys("matcap")
    assert "nav.zoom_to_mouse" in keys("ZOOM mouse")
    assert "save.versions" in keys("orrun1")  # help text counts
    assert keys("") == [] and keys("zzzz") == []


def test_import_old_qsettings(tmp_path):
    qs = QSettings(str(tmp_path / "old.ini"), QSettings.IniFormat)
    qs.setValue("viewport/solid_light", "matcap")
    qs.setValue("viewport/solid_matcap", "Red Wax")
    qs.setValue("viewport/solid_cavity", "true")
    qs.setValue("start/show", "false")
    p = P.Preferences(tmp_path / "prefs.json")
    taken = p.import_qsettings(qs)
    assert set(taken) == {"viewport.solid_light", "viewport.matcap", "viewport.cavity", "interface.start_screen"}
    assert json.loads((tmp_path / "prefs.json").read_text())["values"]["viewport.matcap"] == "Red Wax"


def test_evict_keeps_the_playhead_and_frame_zero():
    sizes = {f: 10 for f in range(10)}
    drop = P.evict(sizes, 50, keep=5)
    assert len(drop) == 5 and 0 not in drop and 5 not in drop
    assert drop[0] == 9 or drop[0] == 1  # the furthest from the playhead go first
    assert P.evict(sizes, 0, keep=5) == []  # 0 = no limit


# -- themes --------------------------------------------------------------------------------------------------------
def test_theme_presets_pass_contrast_and_scale():
    for name in T.THEMES:
        assert T.contrast_failures(T.build_tokens(name)) == [], name
    t = T.build_tokens("classic", scale=2.0)
    assert t["size.sm"] == 2 * T.FACTORY["size.sm"] and t["space.2"] == 2 * T.FACTORY["space.2"]
    t = T.build_tokens("classic", {"accent": "#ff00ff", "size.sm": "#000000", "nope": "#123456"})
    assert t["accent"] == "#ff00ff" and t["size.sm"] == T.FACTORY["size.sm"] and "nope" not in t
    assert T.contrast_failures({**T.FACTORY, "text.dim": "#333333"})


# -- wired into the window ------------------------------------------------------------------------------------------
def test_every_setting_has_an_applier(app):
    w = window(app)
    try:
        missing = [k for k in w.prefs.settings if k not in w.prefs_link.appliers]
        assert not missing, f"wire these in prefs_apply.Link: {missing}"
    finally:
        w.close()


def test_settings_apply_live(app):
    from orrunfx.app import errors
    from orrunfx.app import handles_view as HV
    from orrunfx.app import viewport as VP

    w = window(app)
    p = w.prefs
    try:
        p.set("viewport.fov", 60)
        assert abs(w.viewport.camera.fov - 1.0472) < 1e-3
        p.set("viewport.grid", False)
        assert w.viewport.show_grid is False
        from orrunfx.app.gl_film import LOOK

        p.set("viewport.supersample", False)
        p.set("viewport.msaa", 4)
        p.set("viewport.shadow_size", 2048)
        assert (LOOK["supersample"], LOOK["msaa"], LOOK["shadow_size"]) == (False, 4, 2048) or \
            not hasattr(w.viewport, "set_film_quality")
        p.reset_all("viewport")
        p.set("viewport.solid_light", "matcap")
        p.set("viewport.matcap", "Chrome")
        assert w.viewport.shading == "solid" and w.viewport.matcap == "Chrome"
        w.set_solid(cavity=True)  # the shading menu writes back to the preferences
        assert p.get("viewport.cavity") is True
        p.set("edit.snap_angle", 15)
        p.set("edit.precision", 0.25)
        assert HV.SNAP_ANGLE == 15 and VP.HANDLE_FINE == 0.25
        p.set("anim.end_frame", 500)
        assert w.end_frame == 500 and w.slider.maximum() == 500
        p.set("anim.loop", False)
        p.set("anim.realtime", True)
        p.set("anim.auto_cook", False)
        assert not w.loop_btn.isChecked() and w.realtime_btn.isChecked() and not w.auto_cook
        p.set("interface.mouse_hints", False)
        assert w.hint_label.isHidden()
        p.set("interface.error_seconds", 30)
        assert errors.TOAST_MS == 30000
        p.set("interface.scale", 1.5)
        assert T.TOKENS["size.sm"] == round(T.build_tokens(T.THEME["name"])["size.sm"] * 1.5)
        assert f"font-size: {T.TOKENS['size.sm']}px" in w.styleSheet()
        p.set("theme.preset", "high_contrast")
        assert T.TOKENS["bg.app"] == "#000000" and "#000000" in w.styleSheet()
        p.set("theme.colours", {"accent": "#ff00aa"})
        assert T.TOKENS["accent"] == "#ff00aa"
        p.set("interface.tooltips", False)
        target = w.undo_btn
        assert w.prefs_link._tooltip_filter.eventFilter(target, QEvent(QEvent.ToolTip))
        p.set("interface.tooltips", True)
        assert w.prefs_link._tooltip_filter is None
        p.set("save.versions", 3)
        p.set("save.sim_interval", 20)
        assert w.engine.save_versions == 3 and w.engine.autosave_seconds == 20.0
        p.set("system.undo_steps", 7)
        p.set("system.undo_memory_mb", 256)
        wait(app, lambda: not w.busy)
        assert w.engine.undo_limit == 7 and w.engine.undo_memory == 256 * 2**20
    finally:
        w.close()
        HV.SNAP_ANGLE, VP.HANDLE_FINE, errors.TOAST_MS = 5.0, 0.1, 12000


def test_navigation_preferences(app):
    w = window(app)
    v, p = w.viewport, w.prefs
    try:
        def wheel(dy):
            pos = QPointF(v.width() / 3, v.height() / 3)
            v.wheelEvent(QWheelEvent(pos, v.mapToGlobal(pos), QPoint(), QPoint(0, dy), Qt.NoButton, Qt.NoModifier,
                                     Qt.NoScrollPhase, False))

        d0 = v.camera.distance
        wheel(120)
        assert v.camera.distance < d0  # wheel up zooms in
        p.set("nav.invert_zoom", True)
        d1 = v.camera.distance
        wheel(120)
        assert v.camera.distance > d1
        p.set("nav.zoom_speed", 3.0)
        d2 = v.camera.distance
        wheel(120)
        assert v.camera.distance / d2 == pytest.approx((1 / 0.9) ** 3)
        t0 = v.camera.target.copy()
        p.set("nav.zoom_to_mouse", True)
        wheel(-120)
        assert (v.camera.target != t0).any()  # moved towards the point under the mouse
        p.set("nav.orbit_speed", 2.0)
        p.set("nav.alt_orbit", False)
        assert v.nav["orbit"] == 2.0 and v.nav["alt_orbit"] is False
    finally:
        w.close()


def test_key_interpolation_and_node_editor_preferences(app):
    from orrunfx.app import node_editor as NE

    w = window(app)
    p = w.prefs
    sent = []
    w.send, keep = (lambda cmd, **a: sent.append((cmd, a))), w.send
    try:
        p.set("anim.interpolation", "linear")
        w._anim_edit("set_keyframe", "n1", "radius", frame=3.0, value=1.0)
        keys = [a for c, a in sent if c == "set_keyframe"]
        assert keys[-1] == {"node": "n1", "param": "radius", "component": None, "frame": 3.0, "value": 1.0,
                             "interpolation": "linear"}
        w._anim_edit("set_keyframe", "n1", "radius", frame=4.0, value=1.0, interpolation="constant")
        assert [a for c, a in sent if c == "set_keyframe"][-1]["interpolation"] == "constant"  # an explicit choice wins
        a, b = QPointF(0, 0), QPointF(200, 80)
        for style, n in (("straight", 2), ("angled", 4)):
            p.set("edit.node_wires", style)
            path = NE.wire(a, b)
            assert path.elementCount() == n and path.currentPosition() == b
        p.set("edit.node_wires", "curved")
        assert NE.wire(a, b).elementCount() == 4 and NE.wire(a, b).elementAt(1).isCurveTo()
        assert NE.WIRE_STYLE == "curved"
        p.set("edit.node_snap", True)
        assert w.node_view.grid_snap is True
    finally:
        w.send = keep
        p.reset_all()
        w.close()


def test_frame_cache_limit_drops_far_frames(app):
    from orrunfx.app.worker import Snapshot
    import numpy as np

    w = window(app)
    try:
        w.prefs.set("sim.frame_cache_gb", 0.001)  # ~1 MB
        for f in range(12):
            w._on_frame(Snapshot(f, f / 24, points=np.zeros((10_000, 3), np.float32)))  # 120 kB each
        assert len(w.frames) <= 9 and 0 in w.frames and 11 in w.frames
        assert w.prefs_link.evicted > 0 and "Frame cache full" in w.notice_label.text()
    finally:
        w.close()


def test_paths_default_folders(tmp_path):
    p = P.Preferences()
    assert PA.folder(p, "paths.logs") == P.default_folder("paths.logs")
    p.set("paths.renders", str(tmp_path))
    assert PA.folder(p, "paths.renders") == tmp_path


def test_before_app_sets_threads_device_and_vsync(monkeypatch):
    from PySide6.QtGui import QSurfaceFormat

    for var in PA.THREAD_VARS + ("ORRUNFX_DEVICE",):
        monkeypatch.delenv(var, raising=False)
    old = QSurfaceFormat.defaultFormat()
    p = P.Preferences()
    p.set("system.threads", 4)
    p.set("viewport.vsync", False)
    p.settings["system.device"] = P.Setting("system.device", "system", "choice", "auto", choices=("auto", "cpu"))
    p.set("system.device", "cpu")
    try:
        PA.before_app(p)
        assert os.environ["OMP_NUM_THREADS"] == "4" and os.environ["ORRUNFX_DEVICE"] == "cpu"
        assert QSurfaceFormat.defaultFormat().swapInterval() == 0
    finally:
        QSurfaceFormat.setDefaultFormat(old)


def test_auto_save_preferences_drive_recovery(app, tmp_path, monkeypatch):
    """Save & Load and File Paths drive recovery.py (one autosave implementation, PR 180)."""
    from orrunfx.app import recovery as R

    for var in ("ORRUNFX_AUTOSAVE", "ORRUNFX_AUTOSAVE_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(PA, "_set_dir", False)
    w = window(app)
    p = w.prefs
    try:
        first = w.start_autosave(tmp_path / "a")  # what __main__ does at start
        wait(app, lambda: first.exists())
        p.set("paths.autosave", str(tmp_path / "b"))  # live move: the old copy goes, a new one starts there
        assert not first.exists() and w.autosave_path == R.session_file(tmp_path / "b")
        assert R.autosave_dir() == tmp_path / "b" and PA.folder(p, "paths.autosave") == tmp_path / "b"
        wait(app, lambda: w.autosave_path.exists())
        moved = w.autosave_path
        p.set("save.auto_save", False)  # live off: deleted, so it is never offered as a crash
        assert not moved.exists() and w.autosave_path is None and not R.enabled()
        p.set("save.auto_save", True)
        assert R.enabled() and w.autosave_path == moved
        p.set("paths.autosave", "")  # emptied: the default folder again
        assert "ORRUNFX_AUTOSAVE_DIR" not in os.environ
    finally:
        w.close()
