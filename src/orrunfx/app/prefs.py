# SPDX-License-Identifier: GPL-3.0-or-later
"""Preferences: every user setting of the app, its default, its limits and where it is stored.

Plain data and a JSON store, no Qt, so tests, docs and the search read it without a display. What a setting
*does* lives in app/prefs_apply.py (each key has one applier there); what it is *called* lives in the name list
(``prefs_names.py`` until app/names.py lands, see docs/PREFERENCES.md), never here.

The store is one JSON file (``prefs.json``) holding only the values that differ from the defaults, so a new
release's better default reaches everyone who never touched it. The file carries ``version``: when a release
renames or re-scales a setting it adds a step to MIGRATIONS, and old files load through it (Blender keeps a
userpref.blend per release for the same reason). A broken or newer file never stops the app: what can't be read
is reported and left at its default.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..folders import app_dir

PREFS_VERSION = 1
MARK = "orrunfx_prefs"  # the key that says a JSON file is ours

# Sections in the order the Preferences page lists them (Blender's order where it has the same section).
SECTIONS = ("interface", "themes", "viewport", "lights", "editing", "animation", "keymap", "navigation",
            "components", "sim", "paths", "save", "system")  # fmt: skip

KINDS = ("bool", "int", "float", "choice", "text", "path", "colour", "map")
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


@dataclass(frozen=True)
class Setting:
    key: str  # "viewport.msaa": the id names.py labels and the store saves under
    section: str
    kind: str
    default: Any
    lo: float | None = None
    hi: float | None = None
    step: float | None = None  # what one arrow press or wheel notch changes (numbers)
    unit: str = ""  # shown after numbers: "px", "s", "MB", "°", "m", "×"
    choices: tuple = ()  # allowed values of a "choice" (their labels are in the name list)
    choices_fn: Callable[[], tuple] | None = None  # choices found at run time (GPUs on this PC)
    restart: bool = False  # takes effect at the next start (the page says so beside it)
    group: str = ""  # sub-heading inside the section (an id in the name list too)
    advanced: bool = False

    def options(self) -> tuple:
        if self.choices_fn is not None:
            try:
                return tuple(self.choices_fn())
            except Exception:  # noqa: BLE001 - a probe that fails still leaves the fixed choices
                return self.choices
        return self.choices

    def check(self, value: Any) -> Any:
        """The value made right for this setting, or ValueError saying why it can't be."""
        k = self.kind
        if k == "bool":
            if isinstance(value, bool):
                return value
            if value in ("true", "false"):  # QSettings on some platforms
                return value == "true"
            raise ValueError(f"{self.key} must be true or false, got {value!r}")
        if k in ("int", "float"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"{self.key} must be a number, got {value!r}") from None
            if not math.isfinite(value):
                raise ValueError(f"{self.key} must be a finite number")
            if self.lo is not None:
                value = max(self.lo, value)
            if self.hi is not None:
                value = min(self.hi, value)
            return int(round(value)) if k == "int" else float(value)
        if k == "choice":
            opts = self.options()
            if value in opts:
                return value
            # JSON has no int/str difference for choices like "8": match by text
            for o in opts:
                if str(o) == str(value):
                    return o
            raise ValueError(f"{self.key} must be one of {', '.join(map(str, opts))}, got {value!r}")
        if k in ("text", "path"):
            if not isinstance(value, str):
                raise ValueError(f"{self.key} must be text, got {value!r}")
            if "\0" in value or len(value) > 4096:
                raise ValueError(f"{self.key} is not a usable {k}")
            return value.strip() if k == "path" else value
        if k == "colour":
            if not isinstance(value, str) or not _HEX.match(value):
                raise ValueError(f"{self.key} must be a colour like #rrggbb, got {value!r}")
            return value.lower()
        if k == "map":
            if not isinstance(value, dict) or not all(isinstance(a, str) and isinstance(b, str)
                                                      for a, b in value.items()):
                raise ValueError(f"{self.key} must map text to text")
            return dict(value)
        raise ValueError(f"unknown kind {k!r}")


def _devices() -> tuple:
    """auto, cpu and every CUDA device Warp sees (Warp is imported only when asked)."""
    out = ["auto", "cpu"]
    try:
        import warp as wp

        wp.config.quiet = True
        wp.init()
        out += [str(d) for d in wp.get_cuda_devices()]
    except Exception:  # noqa: BLE001 - no Warp or no driver: CPU only
        pass
    return tuple(out)


def _matcaps() -> tuple:
    from . import matcap as MC

    return tuple(MC.NAMES)


S = Setting
SETTINGS: tuple[Setting, ...] = (
    # -- interface ---------------------------------------------------------------------------------------------
    S("interface.scale", "interface", "float", 1.0, 0.5, 3.0, 0.05, "×", group="display"),
    S("interface.tooltips", "interface", "bool", True, group="display"),
    S("interface.mouse_hints", "interface", "bool", True, group="display"),
    S("interface.animate_panels", "interface", "bool", True, group="display"),
    S("interface.view_name", "interface", "bool", True, group="view_text"),
    S("interface.object_info", "interface", "bool", True, group="view_text"),
    S("interface.nav_gizmo", "interface", "bool", True, group="view_text"),
    S("interface.nav_size", "interface", "int", 96, 64, 200, 4, "px", group="view_text"),
    S("interface.start_screen", "interface", "bool", True, group="startup"),
    S("interface.error_seconds", "interface", "int", 12, 3, 120, 1, "s", group="messages"),
    # -- themes ------------------------------------------------------------------------------------------------
    S("theme.preset", "themes", "choice", "classic", choices=("classic", "stage", "high_contrast")),  # classic = the layout's own
    S("theme.appearance", "themes", "choice", "dark", choices=("dark", "light", "system")),  # Light: mid stage + pale blue glass
    S("theme.colours", "themes", "map", {}),  # token -> #rrggbb, over the preset
    # -- viewport ----------------------------------------------------------------------------------------------
    S("viewport.msaa", "viewport", "choice", 8, choices=(0, 2, 4, 8, 16), group="quality"),
    S("viewport.supersample", "viewport", "bool", True, group="quality"),
    S("viewport.shadow_size", "viewport", "choice", 4096, choices=(1024, 2048, 4096, 8192), group="quality"),
    S("viewport.textures", "viewport", "choice", "auto", choices=("auto", "full", "neural"), group="quality"),
    S("viewport.texture_budget", "viewport", "int", 2048, 64, 65536, 64, "MB", group="quality"),
    S("viewport.film_preview", "viewport", "bool", True, group="quality"),
    S("viewport.start_shading", "viewport", "choice", "last", choices=("last", "solid", "lit", "debug"),
      group="defaults"),
    S("viewport.fov", "viewport", "float", 40.0, 10.0, 120.0, 1.0, "°", group="defaults"),
    S("viewport.grid", "viewport", "bool", True, group="defaults"),
    # -- lights and matcaps (Solid shading) --------------------------------------------------------------------
    S("viewport.solid_light", "lights", "choice", "studio", choices=("studio", "matcap", "flat")),
    S("viewport.matcap", "lights", "choice", "Clay", choices_fn=_matcaps),
    S("viewport.matcap_tint", "lights", "bool", False),
    S("viewport.cavity", "lights", "bool", False),
    S("viewport.outline", "lights", "bool", False),
    # -- editing -----------------------------------------------------------------------------------------------
    S("edit.precision", "editing", "float", 0.1, 0.01, 1.0, 0.01, "×", group="handles"),
    S("edit.handle_size", "editing", "int", 90, 40, 240, 5, "px", group="handles"),
    S("edit.drag_threshold", "editing", "int", 5, 1, 50, 1, "px", group="handles"),
    S("edit.enter_edit", "editing", "bool", False, group="new_objects"),
    S("edit.snap_step", "editing", "float", 0.1, 0.001, 10.0, 0.01, "m", group="snapping"),
    S("edit.snap_angle", "editing", "float", 5.0, 0.1, 90.0, 0.5, "°", group="snapping"),
    S("edit.snap_scale", "editing", "float", 0.1, 0.01, 1.0, 0.01, "×", group="snapping"),
    S("edit.node_snap", "editing", "bool", False, group="nodes"),
    S("edit.node_wires", "editing", "choice", "curved", choices=("curved", "straight", "angled"), group="nodes"),
    # -- animation ---------------------------------------------------------------------------------------------
    S("anim.end_frame", "animation", "int", 240, 1, 1_000_000, 1, group="timeline"),
    S("anim.loop", "animation", "bool", True, group="playback"),
    S("anim.realtime", "animation", "bool", False, group="playback"),
    S("anim.sync", "animation", "choice", "audio", choices=("every_frame", "drop", "audio"), group="playback"),
    S("anim.play_audio", "animation", "bool", True, group="playback"),
    S("anim.audio_scrub", "animation", "bool", True, group="playback"),
    S("anim.auto_cook", "animation", "bool", True, group="playback"),
    S("anim.interpolation", "animation", "choice", "smooth", choices=("constant", "linear", "smooth", "ease"),
      group="keys"),
    S("anim.key_channels", "animation", "choice", "all", choices=("all", "location", "rotation", "scale"), group="keys"),
    # -- keymap: "context|action|factory keys" -> keys ("" = unbound), over app/keymap.py ------------------------
    S("keymap.overrides", "keymap", "map", {}),
    # -- navigation --------------------------------------------------------------------------------------------
    S("nav.orbit_speed", "navigation", "float", 1.0, 0.1, 5.0, 0.05, "×", group="orbit"),
    S("nav.pan_speed", "navigation", "float", 1.0, 0.1, 5.0, 0.05, "×", group="orbit"),
    S("nav.auto_perspective", "navigation", "bool", True, group="orbit"),
    S("nav.auto_depth", "navigation", "bool", True, group="orbit"),
    S("nav.orbit_selection", "navigation", "bool", False, group="orbit"),
    S("nav.smooth_view", "navigation", "int", 200, 0, 1000, 10, "ms", group="orbit"),
    S("nav.zoom_speed", "navigation", "float", 1.0, 0.1, 5.0, 0.05, "×", group="zoom"),
    S("nav.invert_zoom", "navigation", "bool", False, group="zoom"),
    S("nav.zoom_axis", "navigation", "choice", "vertical", choices=("vertical", "horizontal"), group="zoom"),
    S("nav.zoom_to_mouse", "navigation", "bool", True, group="zoom"),
    S("nav.alt_orbit", "navigation", "bool", True, group="mouse"),
    S("nav.emulate_numpad", "navigation", "bool", False, group="mouse"),
    # -- components (outside tools and models, components.toml) -----------------------------------------------
    S("components.home", "components", "path", "", restart=True),
    # -- updates (docs/RELEASES.md): auto = the channel this build came from (a pre-release follows preview) --
    S("updates.channel", "components", "choice", "auto", choices=("auto", "preview", "stable", "off"),
      group="updates"),
    S("updates.check_on_start", "components", "bool", True, group="updates"),
    # -- simulation and GPU ------------------------------------------------------------------------------------
    S("sim.frame_cache_gb", "sim", "float", 0.0, 0.0, 4096.0, 0.5, "GB", group="memory"),
    # -- file paths ("" = the default folder, shown greyed in the field) ---------------------------------------
    S("paths.scenes", "paths", "path", ""),
    S("paths.renders", "paths", "path", ""),
    S("paths.autosave", "paths", "path", ""),
    S("paths.logs", "paths", "path", ""),
    S("paths.temp", "paths", "path", ""),
    # -- save and load -----------------------------------------------------------------------------------------
    S("save.auto_save", "save", "bool", True, group="autosave"),
    S("save.sim_interval", "save", "float", 5.0, 1.0, 600.0, 1.0, "s", group="autosave"),
    S("save.recover_prompt", "save", "bool", True, group="autosave"),
    S("save.versions", "save", "int", 1, 0, 32, 1, group="files"),
    S("save.prompt", "save", "bool", True, group="files"),
    S("save.recent_count", "save", "int", 6, 1, 50, 1, group="files"),
    S("save.auto_save_prefs", "save", "bool", True, group="preferences"),
    # -- system ------------------------------------------------------------------------------------------------
    S("system.device", "system", "choice", "auto", choices=("auto", "cpu"), choices_fn=_devices, group="compute"),
    S("system.threads", "system", "int", 0, 0, 1024, 1, restart=True, group="compute"),
    S("system.undo_steps", "system", "int", 200, 1, 10_000, 1, group="memory"),
    S("system.undo_memory_mb", "system", "int", 0, 0, 1_048_576, 64, "MB", group="memory"),
)  # fmt: skip

# One step per old file version: values dict of version N -> values dict of version N + 1.
MIGRATIONS: dict[int, Callable[[dict], dict]] = {}


def default_path() -> Path:
    """ORRUNFX_PREFS, else %APPDATA%\\Orrastra\\prefs.json on Windows, else $XDG_CONFIG_HOME/orrastra/prefs.json."""
    if os.environ.get("ORRUNFX_PREFS"):
        return Path(os.environ["ORRUNFX_PREFS"])
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return app_dir(os.environ["APPDATA"]) / "prefs.json"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return app_dir(base) / "prefs.json"


def default_folder(key: str) -> Path:
    """Where a path setting points while it is empty."""
    from . import errors

    if key == "paths.logs":
        return errors.log_dir()
    if key == "paths.autosave":
        from .recovery import autosave_dir

        return autosave_dir()
    if key == "paths.temp":
        import tempfile

        own, tempfile.tempdir = tempfile.tempdir, None
        try:
            return Path(tempfile.gettempdir())
        finally:
            tempfile.tempdir = own
    if key == "components.home":
        from ..components.store import components_home

        return components_home()
    return Path.home()  # scenes and renders: the user's home, as the file dialogs did before


@dataclass
class Report:
    """What load or import found: the values taken, and why any were not."""

    taken: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # "key: reason"
    migrated_from: int | None = None

    def __bool__(self) -> bool:
        return bool(self.taken)


class Preferences:
    """The values, the store and who to tell when one changes.

    ``path=None`` keeps everything in memory (tests, and windows that must not touch the user's file).
    """

    def __init__(self, path: Path | str | None = None, settings: Iterable[Setting] = SETTINGS):
        self.path = Path(path) if path is not None else None
        self.settings: dict[str, Setting] = {s.key: s for s in settings}
        self.values: dict[str, Any] = {}  # only the ones that differ from the default
        self._watchers: list[tuple[str, Callable[[str, Any], None]]] = []
        self.dirty = False  # changed since the last save
        self.saved_at: float | None = None
        self._hold = 0  # > 0 while loading or importing: one save at the end, not one per value

    # -- values -------------------------------------------------------------------------------------------------
    def setting(self, key: str) -> Setting:
        try:
            return self.settings[key]
        except KeyError:
            raise KeyError(f"no setting {key!r}") from None

    def get(self, key: str) -> Any:
        s = self.setting(key)
        v = self.values.get(key, s.default)
        return dict(v) if isinstance(v, dict) else v

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    def set(self, key: str, value: Any) -> bool:
        """Change a setting (checked and clamped); True when it changed. Watchers run, then the store saves if
        auto-save is on."""
        s = self.setting(key)
        value = s.check(value)
        if value == self.get(key):
            return False
        if value == s.default:
            self.values.pop(key, None)
        else:
            self.values[key] = value
        self._changed([key])
        return True

    def reset(self, key: str) -> bool:
        """Back to the factory default."""
        self.setting(key)
        if key not in self.values:
            return False
        del self.values[key]
        self._changed([key])
        return True

    def reset_all(self, section: str | None = None) -> list[str]:
        """Factory defaults for everything (or one section); the keys that changed."""
        keys = [k for k in list(self.values) if section is None or self.settings[k].section == section]
        for k in keys:
            del self.values[k]
        if keys:
            self._changed(keys)
        return keys

    def section(self, name: str) -> list[Setting]:
        return [s for s in self.settings.values() if s.section == name]

    # -- watchers ---------------------------------------------------------------------------------------------
    def watch(self, fn: Callable[[str, Any], None], prefix: str = "") -> Callable[[], None]:
        """Call fn(key, value) after each change to a key starting with prefix; returns the unwatch."""
        item = (prefix, fn)
        self._watchers.append(item)
        return lambda: self._watchers.remove(item) if item in self._watchers else None

    def _changed(self, keys: list[str]) -> None:
        self.dirty = True
        for k in keys:
            v = self.get(k)
            for prefix, fn in list(self._watchers):
                if k.startswith(prefix):
                    fn(k, v)
        if not self._hold and (self.get("save.auto_save_prefs") or "save.auto_save_prefs" in keys):
            self.save()  # turning auto-save off is itself saved

    # -- store ------------------------------------------------------------------------------------------------
    def document(self) -> dict:
        from .. import __version__

        return {MARK: 1, "version": PREFS_VERSION, "app": __version__, "saved_at": time.time(),
                "values": dict(sorted(self.values.items()))}

    def save(self, path: Path | str | None = None) -> Path | None:
        """Write the store (atomically; the previous file stays as prefs.json.bak). Never raises for a full disk
        or a read-only folder: the app keeps working on the values in memory."""
        target = Path(path) if path is not None else self.path
        if target is None:
            self.dirty = False
            return None
        from ..scene.scene import atomic_write_text

        try:
            if path is None and target.exists():
                bak = target.with_name(target.name + ".bak")
                bak.write_bytes(target.read_bytes())
            atomic_write_text(target, json.dumps(self.document(), indent=1, allow_nan=False))
        except OSError:
            return None
        if path is None:
            self.dirty = False
            self.saved_at = time.time()
        return target

    def load(self, path: Path | str | None = None, merge: bool = False) -> Report:
        """Read a store or an exported file. Unknown keys and bad values are skipped and reported; with
        ``merge`` only the file's values change, otherwise everything else goes back to its default."""
        src = Path(path) if path is not None else self.path
        rep = Report()
        if src is None or not src.exists():
            return rep
        try:
            doc = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as e:
            rep.skipped.append(f"{src.name}: cannot be read ({str(e)[:120]})")
            return rep
        if not isinstance(doc, dict) or doc.get(MARK) != 1 or not isinstance(doc.get("values"), dict):
            rep.skipped.append(f"{src.name}: not an Orrastra preferences file")
            return rep
        values = doc["values"]
        version = doc.get("version")
        if not isinstance(version, int) or version < 1:
            version = 1
        if version > PREFS_VERSION:
            rep.skipped.append(f"{src.name} is from a newer Orrastra (preferences version {version}); "
                               "settings this version knows are taken")
        while version < PREFS_VERSION:
            rep.migrated_from = rep.migrated_from or version
            values = MIGRATIONS[version](dict(values))
            version += 1
        new: dict[str, Any] = {} if not merge else dict(self.values)
        for key, raw in values.items():
            s = self.settings.get(key)
            if s is None:
                rep.skipped.append(f"{key}: no such setting in this version")
                continue
            try:
                v = s.check(raw)
            except ValueError as e:
                rep.skipped.append(str(e))
                continue
            if v == s.default:
                new.pop(key, None)
            else:
                new[key] = v
            rep.taken.append(key)
        changed = sorted(k for k in set(new) | set(self.values) if new.get(k) != self.values.get(k))
        self.values = new
        if changed:
            self._hold += 1
            try:
                self._changed(changed)
            finally:
                self._hold -= 1
            if path is None:
                self.dirty = False  # read from our own store: nothing new to write back
            elif self.get("save.auto_save_prefs"):
                self.save()
        return rep

    def export(self, path: Path | str) -> Path:
        """Write the changed values to a file to share or keep (the same format as the store)."""
        out = self.save(path)
        if out is None:
            raise OSError(f"could not write {path}")
        return out

    def import_file(self, path: Path | str, merge: bool = True) -> Report:
        return self.load(path, merge=merge)

    def import_qsettings(self, qs) -> list[str]:
        """Take the values older versions kept in QSettings (shading, Solid options, start screen), once."""
        pairs = {"viewport/solid_light": "viewport.solid_light", "viewport/solid_matcap": "viewport.matcap",
                 "viewport/solid_tint": "viewport.matcap_tint", "viewport/solid_cavity": "viewport.cavity",
                 "viewport/solid_outline": "viewport.outline", "start/show": "interface.start_screen"}
        taken = []
        self._hold += 1
        try:
            for old, key in pairs.items():
                raw = qs.value(old)
                if raw is None:
                    continue
                try:
                    if self.set(key, raw):
                        taken.append(key)
                except ValueError:
                    pass
        finally:
            self._hold -= 1
        if taken and self.get("save.auto_save_prefs"):
            self.save()
        return taken

    # -- search -------------------------------------------------------------------------------------------------
    def search(self, text: str, label: Callable[[str], str] | None = None) -> list[Setting]:
        """Settings whose name, help, section, group or id hold every word typed as the start of a word (any order,
        any case: "undo" finds Undo Steps, not "undock")."""
        from . import prefs_names as N

        label = label or N.label
        words = [w for w in re.split(r"\s+", text.lower().strip()) if w]
        if not words:
            return []
        out = []
        for s in self.settings.values():
            hay = " ".join([s.key, label(f"setting.{s.key}"), N.tip(s.key), N.section(s.section),
                            N.group(s.section, s.group) if s.group else "",
                            " ".join(N.choice(s.key, o) for o in s.options())]).lower()
            if all(re.search(r"\b" + re.escape(w), hay) for w in words):
                out.append(s)
        return out


def evict(sizes: dict[int, int], budget: int, keep: int) -> list[int]:
    """Frames to drop from a cache of ``sizes`` (frame -> bytes) to fit ``budget`` bytes: the ones furthest from
    ``keep`` (the playhead) go first, and frame 0 and ``keep`` are never dropped."""
    if budget <= 0:
        return []
    total = sum(sizes.values())
    out = []
    for f in sorted(sizes, key=lambda f: -abs(f - keep)):
        if total <= budget:
            break
        if f in (0, keep):
            continue
        total -= sizes[f]
        out.append(f)
    return out
