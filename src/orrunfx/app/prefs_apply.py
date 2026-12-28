# SPDX-License-Identifier: GPL-3.0-or-later
"""What each preference does: one applier per key, run at start and again whenever the value changes.

``before_app(prefs)`` sets what must be in place before Qt or the maths libraries start (threads, the
components folder, the compute device); ``attach(window, prefs)`` wires the rest to a MainWindow and applies every
value at once. tests/app/test_prefs.py checks that every setting in prefs.SETTINGS has an applier here, so no
setting is ever a placeholder.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from . import prefs as P
from .own_keys import OwnKeys

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS")  # fmt: skip


def folder(prefs: P.Preferences, key: str) -> Path:
    """A path setting, or its default folder while it is empty."""
    v = prefs.get(key)
    return Path(v).expanduser() if v else P.default_folder(key)


# -- before the app exists ---------------------------------------------------------------------------------------
def before_app(prefs: P.Preferences) -> None:
    """Settings read once at start: call before QApplication and before numpy loads."""
    n = prefs.get("system.threads")
    for var in THREAD_VARS:  # also reaches the tools the app starts (Blender inherits them)
        if n > 0:
            os.environ[var] = str(n)
    if prefs.get("components.home"):
        os.environ["ORRUNFX_COMPONENTS_HOME"] = str(folder(prefs, "components.home"))
    _device(prefs.get("system.device"))
    _autosave_env(prefs)


_set_dir = False


def _autosave_env(prefs: P.Preferences) -> None:
    """recovery.enabled() and autosave_dir() read these (an ORRUNFX_AUTOSAVE_DIR set outside the app still wins
    while the folder preference is empty)."""
    if prefs.get("save.auto_save"):
        os.environ.pop("ORRUNFX_AUTOSAVE", None)
    else:
        os.environ["ORRUNFX_AUTOSAVE"] = "0"
    global _set_dir
    if prefs.get("paths.autosave"):
        os.environ["ORRUNFX_AUTOSAVE_DIR"] = str(Path(prefs.get("paths.autosave")).expanduser())
        _set_dir = True
    elif _set_dir:  # emptied: back to the default folder (only undo what we set)
        os.environ.pop("ORRUNFX_AUTOSAVE_DIR", None)
        _set_dir = False


def _device(value: str) -> None:
    if value == "auto":
        os.environ.pop("ORRUNFX_DEVICE", None)
    else:
        os.environ["ORRUNFX_DEVICE"] = value


# -- the window ------------------------------------------------------------------------------------------------
def snapshot_bytes(obj: Any, _depth: int = 0) -> int:
    """Memory a cached frame holds (its numpy arrays, inside dicts, lists and dataclass fields)."""
    if _depth > 6:
        return 0
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, int):
        return nb
    if isinstance(obj, dict):
        return sum(snapshot_bytes(v, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(snapshot_bytes(v, _depth + 1) for v in obj)
    if hasattr(obj, "packed"):  # a frame's sand or water, packed for the graphics card (field_store.LiveField)
        return snapshot_bytes(obj.packed, _depth + 1)
    if hasattr(obj, "__dataclass_fields__"):
        return sum(snapshot_bytes(getattr(obj, f), _depth + 1) for f in obj.__dataclass_fields__)
    return 0


class Link:
    """A MainWindow's preferences: applies each value and keeps the window's own state in step."""

    _own_temp = False  # the temporary folder is one the user chose

    def __init__(self, window, prefs: P.Preferences):
        self.w, self.prefs = window, prefs
        self.frame_bytes: dict[int, int] = {}
        self.evicted = 0
        self._tooltip_filter = None
        # each live window shortcut's QAction, by its keymap row (found once, from the factory keys)
        self.key_actions = _key_actions(window)
        self.appliers = {
            "interface.scale": self._theme, "theme.preset": self._theme, "theme.colours": self._theme,
            "theme.appearance": self._theme,
            "interface.tooltips": self._tooltips, "interface.mouse_hints": self._mouse_hints,
            "interface.view_name": self._view_text, "interface.object_info": self._view_text,
            "interface.nav_gizmo": self._view_text, "interface.nav_size": self._view_text,
            "interface.animate_panels": self._animate_panels, "interface.start_screen": lambda v: None,  # read at start
            "interface.error_seconds": self._error_seconds,
            "viewport.msaa": lambda v: self._film(msaa=v), "viewport.shadow_size": lambda v: self._film(shadow=v),
            "viewport.supersample": self._supersample,
            "viewport.textures": self._textures, "viewport.texture_budget": self._textures,
            "viewport.film_preview": self._film_preview,
            "viewport.start_shading": self._start_shading, "viewport.fov": self._fov,
            "viewport.grid": lambda v: window.viewport.set_display("grid", v),
            "viewport.solid_light": self._solid, "viewport.matcap": self._solid, "viewport.matcap_tint": self._solid,
            "viewport.cavity": self._solid, "viewport.outline": self._solid,
            "edit.precision": self._handles, "edit.snap_step": self._handles, "edit.snap_angle": self._handles,
            "edit.snap_scale": self._handles, "edit.handle_size": self._handles, "edit.drag_threshold": self._handles,
            "edit.enter_edit": lambda v: None, "anim.key_channels": lambda v: None,  # read when a shape is added, and by I
            "edit.node_snap": lambda v: setattr(window.node_view, "grid_snap", bool(v)),
            "edit.node_wires": lambda v: window.node_view.set_wire_style(v),
            "anim.interpolation": lambda v: setattr(window, "key_interpolation", v),
            "anim.end_frame": self._end_frame, "anim.loop": lambda v: window.loop_btn.setChecked(v),
            "anim.realtime": lambda v: window.realtime_btn.setChecked(v),
            "anim.sync": lambda v: window.set_sync(v),
            "anim.play_audio": lambda v: window.act_play_audio.setChecked(v),
            "anim.audio_scrub": lambda v: window.act_audio_scrub.setChecked(v),
            "anim.auto_cook": lambda v: window.autocook_btn.setChecked(v),
            "keymap.overrides": self._keymap,
            "nav.orbit_speed": self._nav, "nav.pan_speed": self._nav, "nav.zoom_speed": self._nav,
            "nav.invert_zoom": self._nav, "nav.zoom_to_mouse": self._nav, "nav.auto_depth": self._nav, "nav.auto_perspective": self._nav, "nav.alt_orbit": self._nav,
            "nav.orbit_selection": self._nav, "nav.smooth_view": self._nav, "nav.zoom_axis": self._nav,
            "nav.emulate_numpad": lambda v: None,  # read on each key press
            "components.home": lambda v: None,  # before_app: the components are found at start
            "updates.channel": lambda v: None,  # read by Help > Check for Updates when it runs
            "updates.check_on_start": lambda v: None,  # read once in MainWindow.__init__ (installed app only)
            "sim.frame_cache_gb": lambda v: self.trim_frames(),
            "paths.scenes": lambda v: None, "paths.renders": lambda v: None,  # read when a dialog opens
            "paths.autosave": self._autosave, "paths.logs": self._logs, "paths.temp": self._temp,
            "save.auto_save": self._autosave, "save.sim_interval": self._sim_interval,
            "save.recover_prompt": lambda v: None,  # read at start
            "save.prompt": lambda v: None,  # read when a scene is about to close
            "save.versions": self._versions, "save.recent_count": self._recent,
            "save.auto_save_prefs": lambda v: None,  # the store reads it on each change
            "system.device": self._system_device, "system.threads": lambda v: None,  # before_app
            "system.undo_steps": self._undo, "system.undo_memory_mb": self._undo,
        }  # fmt: skip
        self.own_keys = OwnKeys(window, window.key_context)  # an editor's keys, as the user set them
        self.unwatch = prefs.watch(self._on_change)
        self._scheme_hook = None  # Follow system: Qt tells us when the computer switches dark/light
        try:
            from PySide6.QtGui import QGuiApplication

            hints = QGuiApplication.styleHints() if QGuiApplication.instance() is not None else None
            if hints is not None and hasattr(hints, "colorSchemeChanged"):
                hints.colorSchemeChanged.connect(self._system_scheme)
                self._scheme_hook = hints
                window.destroyed.connect(self._unhook_scheme)  # a window deleted without closing lets go too
        except ImportError:
            pass
        self._starting = True
        for key in prefs.settings:
            self._apply(key, prefs.get(key))
        self._starting = False

    # -- plumbing ---------------------------------------------------------------------------------------------
    def _on_change(self, key: str, value: Any) -> None:
        self._apply(key, value)

    def _apply(self, key: str, value: Any) -> None:
        fn = self.appliers.get(key)
        if fn is not None:
            fn(value)

    def closing(self) -> None:
        """The window closes cleanly: the recovery copy is not needed (Blender keeps quit.blend; the scene
        file is the user's own save)."""
        self.unwatch()
        self.own_keys.set({})
        self._unhook_scheme()
        from . import theme as T

        T.set_tokens(T.FACTORY)  # the theme is per window here; the next window applies its own preferences
        T.THEME["name"], T.THEME["appearance"] = "classic", "dark"
        if self._tooltip_filter is not None:
            from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self._tooltip_filter)
            self._tooltip_filter = None

    # -- interface and themes -----------------------------------------------------------------------------------
    def _theme(self, _v=None) -> None:
        from . import theme as T

        preset = self.prefs.get("theme.preset")
        if preset == "classic" and getattr(self.w, "layout_mode", "classic") == "stage":
            preset = "stage"  # the Stage layout wears its own token set unless another preset is picked
        appearance = T.resolve_appearance(self.prefs.get("theme.appearance"))
        t = T.build_tokens(preset, self.prefs.get("theme.colours"), self.prefs.get("interface.scale"), appearance)
        T.THEME["name"], T.THEME["appearance"] = preset, appearance
        if T.set_tokens(t) or not self._starting:
            T.refresh_app_theme()
            if self.w.styleSheet() != T.stylesheet():  # setting the same one again restyles every widget again
                self.w.setStyleSheet(T.stylesheet())
            self.w.show_mouse_hints(getattr(self.w, "hint_area", "viewport"))
            self.w.viewport.update()
            if not self._starting:  # the list and the settings hold icons and words in the old theme's colors
                self.w._refresh_scene()

    def _unhook_scheme(self, *_):
        if self._scheme_hook is not None:
            try:
                self._scheme_hook.colorSchemeChanged.disconnect(self._system_scheme)
            except (RuntimeError, TypeError):  # already gone with the application
                pass
            self._scheme_hook = None

    def _system_scheme(self, _scheme=None) -> None:
        """The computer switched dark/light: only Follow system follows it."""
        if self.prefs.get("theme.appearance") == "system":
            self._theme()

    def _tooltips(self, on: bool) -> None:
        from PySide6.QtCore import QEvent, QObject
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is None:
            return
        if on and self._tooltip_filter is not None:
            app.removeEventFilter(self._tooltip_filter)
            self._tooltip_filter = None
        elif not on and self._tooltip_filter is None:
            class NoTips(QObject):
                def eventFilter(self, obj, e):  # noqa: N802 - Qt's name
                    return e.type() == QEvent.ToolTip

            self._tooltip_filter = NoTips(self.w)
            app.installEventFilter(self._tooltip_filter)

    def _mouse_hints(self, on: bool) -> None:
        self.w.hint_label.setVisible(on)

    def _view_text(self, _v=None) -> None:
        if (stage := self.w.stage) is not None:
            g = self.prefs.get
            stage.set_view_extras(g("interface.view_name"), g("interface.object_info"), g("interface.nav_gizmo"), g("interface.nav_size"))

    def _animate_panels(self, on: bool) -> None:
        from PySide6.QtWidgets import QMainWindow

        opts = self.w.dockOptions()
        self.w.setDockOptions(opts | QMainWindow.AnimatedDocks if on else opts & ~QMainWindow.AnimatedDocks)

    def _error_seconds(self, s: int) -> None:
        from . import errors

        errors.TOAST_MS = int(s) * 1000

    # -- viewport -----------------------------------------------------------------------------------------------
    def _film(self, msaa=None, shadow=None) -> None:
        set_q = getattr(self.w.viewport, "set_film_quality", None)
        if set_q is not None:  # the software viewport has neither
            set_q(msaa=msaa, shadow=shadow)

    def _textures(self, _v=None) -> None:
        set_t = getattr(self.w.viewport, "set_textures", None)
        if set_t is not None:  # the Vulkan view's Rendered mode (Orrastra Render's surface tiles)
            set_t(self.prefs.get("viewport.textures"), int(self.prefs.get("viewport.texture_budget")) << 20)

    def _film_preview(self, on: bool) -> None:
        set_f = getattr(self.w.viewport, "set_film_preview", None)
        if set_f is not None:  # the Vulkan view's Rendered mode
            set_f(bool(on))

    def _supersample(self, on: bool) -> None:
        look = getattr(self.w.viewport, "film_look", None)  # the Vulkan view keeps its own
        if look is None:
            return
        look["supersample"] = bool(on)  # read each frame (the Lit pass's render scale)
        self.w.viewport.update()

    def _start_shading(self, mode: str) -> None:
        if mode != "last" and self._starting:
            self.w.set_shading(mode)

    def _fov(self, deg: float) -> None:
        import math

        self.w.viewport.camera.fov = math.radians(deg)
        self.w.viewport.update()

    def _solid(self, _v=None) -> None:
        g = self.prefs.get
        v = self.w.viewport
        v.set_solid(light=g("viewport.solid_light"), matcap=g("viewport.matcap"), tint=g("viewport.matcap_tint"),
                    cavity=g("viewport.cavity"), outline=g("viewport.outline"))
        if not self._starting and v.shading != "solid":
            self.w.set_shading("solid")  # Solid options only show in Solid, as from the shading menu

    def _handles(self, _v=None) -> None:
        from . import handles_view as HV
        from . import viewport as VP

        VP.HANDLE_FINE = self.prefs.get("edit.precision")
        HV.SNAP_STEP = self.prefs.get("edit.snap_step")
        HV.SNAP_ANGLE = self.prefs.get("edit.snap_angle")
        HV.SNAP_SCALE = self.prefs.get("edit.snap_scale")
        HV.SIZE = float(self.prefs.get("edit.handle_size"))
        VP.DRAG_START = self.prefs.get("edit.drag_threshold")
        self.w.viewport.update()

    def _keymap(self, overrides: dict) -> None:
        """The user's keys, the window's and each editor's; a set that clashes is refused (the old keys stay) and the window says why."""
        from PySide6.QtGui import QKeySequence

        from . import keymap as KM
        from . import quick_menus as QM

        problems = KM.override_problems(overrides)
        if problems:
            self.w.notice(f"Keymap not changed: {problems[0]}", 8000)
            return
        for k in KM.KEYMAP:
            a = self.key_actions.get(KM.row_id(k))
            if a is not None:
                a.setShortcut(QKeySequence(overrides.get(KM.row_id(k), k.keys)))
        self.own_keys.set(overrides)
        QM.OWN_KEYS = {k.keys: overrides[KM.row_id(k)] for k in KM.KEYMAP
                       if KM.row_id(k) in overrides and k.context.startswith("viewport")}

    def _nav(self, _v=None) -> None:
        g = self.prefs.get
        self.w.viewport.nav.update(orbit=g("nav.orbit_speed"), pan=g("nav.pan_speed"), zoom=g("nav.zoom_speed"),
                                   invert_zoom=g("nav.invert_zoom"), zoom_to_mouse=g("nav.zoom_to_mouse"),
                                   auto_depth=g("nav.auto_depth"), auto_perspective=g("nav.auto_perspective"), alt_orbit=g("nav.alt_orbit"),
                                   orbit_selection=g("nav.orbit_selection"), zoom_axis=g("nav.zoom_axis"))
        self.w.viewport.glide_ms = 0 if os.environ.get("QT_QPA_PLATFORM") == "offscreen" else g("nav.smooth_view")

    # -- animation ----------------------------------------------------------------------------------------------
    def _end_frame(self, n: int) -> None:
        w = self.w
        w.end_frame = int(n)
        w.slider.setRange(0, w.end_frame)
        lo, hi = w.slider.range_in, w.slider.range_out
        w.set_play_range(min(lo, w.end_frame), min(max(hi, lo), w.end_frame) if not self._starting else w.end_frame)

    # -- frame cache --------------------------------------------------------------------------------------------
    def frame_added(self, frame: int, snap) -> None:
        self.frame_bytes[frame] = snapshot_bytes(snap)
        self.trim_frames()

    def trim_frames(self) -> None:
        w = self.w
        self.frame_bytes = {f: b for f, b in self.frame_bytes.items() if f in w.frames}
        budget = int(self.prefs.get("sim.frame_cache_gb") * 2**30)
        drop = P.evict(self.frame_bytes, budget, w.slider.value())
        for f in drop:
            w.frames.pop(f, None)
            self.frame_bytes.pop(f, None)
        if drop:
            self.evicted += len(drop)
            w.notice(f"Frame cache full: dropped {len(drop)} frames far from the playhead "
                     "(Preferences > Simulation & GPU > Frame Cache Limit)", 6000)

    # -- saving -------------------------------------------------------------------------------------------------
    def _autosave(self, _v=None) -> None:
        """Auto Save and its folder drive recovery.py (PR 180): at start through ORRUNFX_AUTOSAVE(_DIR), which
        __main__'s start_autosave() reads; live by moving or stopping this window's session file."""
        _autosave_env(self.prefs)
        if self._starting:
            return  # the app starts autosave itself (start_autosave); test windows never do
        w = self.w
        if w.autosave_path is not None:  # off, or moving: the old copy goes, so it is never offered as a crash
            w.engine.disable_autosave(delete=True)
            w.autosave_path = None
        if self.prefs.get("save.auto_save"):
            w.start_autosave(folder(self.prefs, "paths.autosave"))

    def _sim_interval(self, s: float) -> None:
        self.w.engine.autosave_seconds = float(s)

    def _versions(self, n: int) -> None:
        self.w.engine.save_versions = int(n)

    def _recent(self, n: int) -> None:
        from . import start_screen as SS

        SS.MAX_RECENT = int(n)

    def _logs(self, _v=None) -> None:
        from . import errors

        if errors._installed is not None:  # only once the app installed the hook (tests leave it alone)
            errors.install(self.w, folder(self.prefs, "paths.logs"))

    def _temp(self, _v=None) -> None:
        import tempfile

        v = self.prefs.get("paths.temp")
        at = Path(v).expanduser() if v else None
        if at is not None and not (at.is_dir() and os.access(at, os.W_OK)):
            self.w.notice(f"Temporary files stay where they were: {at} is not a folder the app can write to", 8000)
            return
        if at is not None or self._own_temp:
            tempfile.tempdir = str(at) if at is not None else None
        self._own_temp = at is not None

    # -- system -------------------------------------------------------------------------------------------------
    def _system_device(self, value: str) -> None:
        _device(value)
        if not self._starting:
            self.w.notice("Compute device changes when the simulation next resets (Shift+Home)", 5000)

    def _undo(self, _v=None) -> None:
        steps, mb = self.prefs.get("system.undo_steps"), self.prefs.get("system.undo_memory_mb")
        e = self.w.engine
        if (steps, int(mb * 2**20)) != (e.undo_limit, e.undo_memory):
            self.w.send("set_undo_limits", steps=steps, memory_mb=mb)


def _key_actions(window) -> dict:
    """keymap row id -> the QAction that carries that shortcut (matched by action text and factory key)."""
    from PySide6.QtGui import QKeySequence

    from . import keymap as KM

    by = {}
    for a in window.actions():
        for seq in a.shortcuts():
            by[(a.text(), seq.toString())] = a
    out = {}
    for k in KM.KEYMAP:
        if k.context == "window" and KM.rebindable(k):
            a = by.get((k.action, QKeySequence(k.keys).toString()))
            if a is not None:
                out[KM.row_id(k)] = a
    return out


def attach(window, prefs: P.Preferences) -> Link:
    return Link(window, prefs)
