# SPDX-License-Identifier: GPL-3.0-or-later
"""A setting's default, and presets of the user's own (docs/plans/everyday-interface.md, B1 to B3).

``default_of`` says what a node's, an object's or the scene's setting starts as; ``reset_params`` puts some or all of
them back in one undo step. A preset is a small JSON file in the user's library (``presets_dir``): the settings of one
kind of node, or the whole lighting of a shot, under a name, to use again in any scene. Where a thing is and what it is
joined to stays its own (``PLACE``)."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import MISSING, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..scene import fileformat, upgrade
from . import nodegraph as G

SETTING_COMMANDS = ("reset_params", "list_setting_presets", "save_setting_preset", "apply_setting_preset", "delete_setting_preset")
PRESET_FORMAT = 1
LIGHTING = "lighting"  # the kind of a preset that holds a shot's lights, world and exposure
# where a thing is and what it is joined to: a preset keeps the ones of the thing it is put on
PLACE = frozenset({"position", "center", "rotation", "translate", "lo", "hi", "attach_to", "target", "surface", "start", "end", "edits", "points",
                   "keys", "strokes", "marks", "baked", "file", "path", "package", "source", "asset", "item", "object", "objects",
                   "to_object", "follow", "bone", "driver", "character"})  # fmt: skip
MADE_LEN = 16000  # a text that may be longer than this holds what the user made (a cage, a net, plants set by hand), not a setting
NAME = re.compile(r"^[^\W_][\w .()+&'-]{0,63}$")


def presets_dir() -> Path:
    """Where the user's presets live: beside the asset library, never in a scene."""
    from .assets import library_dir

    return library_dir() / "presets"


def plain(v: Any) -> Any:
    """A value as a scene file holds it (tuples are lists)."""
    if isinstance(v, tuple | list):
        return [plain(x) for x in v]
    return {k: plain(x) for k, x in v.items()} if isinstance(v, dict) else v


def stays(t: G.NodeType, key: str) -> bool:
    """Whether Reset All and presets leave setting ``key`` of node type ``t`` alone: its place, its joins and the user's work."""
    spec = t.params.get(key)
    return key in PLACE or (key != "settings" and spec is not None and spec.text and spec.max_len >= MADE_LEN)


def field_default(cls, key: str) -> Any:
    """What dataclass ``cls`` starts ``key`` with, or MISSING where it must be given."""
    f = next((f for f in fields(cls) if f.name == key), None)
    if f is None:
        return MISSING
    if f.default is not MISSING:
        return plain(f.default)
    return MISSING if f.default_factory is MISSING else plain(f.default_factory())


def default_of(engine, name: str, param: str) -> Any:
    """What setting ``param`` of node or object ``name`` ("" for the scene's settings) starts as, or MISSING: it has none."""
    if not name:
        return field_default(type(engine.scene.settings), param)
    node = engine.scene.graph["nodes"].get(name)
    if node is not None:
        d = G.type_for(node).defaults
        return plain(d[param]) if param in d else MISSING
    try:
        return field_default(type(engine.scene.find(name)), param)
    except KeyError:
        return MISSING


def same(a: Any, b: Any) -> bool:
    """Whether two values are the same setting (0.1 typed and 0.1 worked out are)."""
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _of_this_build(settings: dict, kind: str, was: int) -> dict:
    """A preset's settings, saved in scene format ``was``, as this build has them."""
    now = fileformat.FORMAT_VERSION
    if kind == LIGHTING:
        return upgrade.piece("lighting", settings, was, now)
    return upgrade.piece("preset", {upgrade.type_at(kind, was, now): settings}, was, now)[kind]


def _slug(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip()


class SettingCommands:
    """Mixed into Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any

        def _edit(self, label: str, change, verify=None) -> Any: ...
        def _source_node(self, name: str) -> str: ...
        def _set_look(self, look, label: str, view: str | None = None) -> dict: ...
        def get_lighting(self) -> dict: ...
        def get_node(self, name: str) -> dict: ...

    def _node_named(self, name: str) -> str:
        """The node that holds ``name``'s settings: that node, or the one that makes the object."""
        from .commands import CommandError

        if name in self.scene.graph["nodes"]:
            return name
        try:
            return self._source_node(name)
        except CommandError:
            if name not in self.scene.object_names():
                raise CommandError(f"no node or object {name!r}") from None
            raise CommandError(f"{name!r} has no node with settings of its own: set them one by one (set_param)") from None

    def reset_params(self, name: str, params: list[str] | None = None) -> dict:
        """Put settings of node or object ``name`` back to their defaults in one undo step: those in ``params``, or
        (none given) every one except where it is, what it is joined to and what was made in it by hand. Keys and expressions on them go too."""
        from .commands import CommandError

        node = self._node_named(name)
        t = G.type_for(self.scene.graph["nodes"][node])
        unknown = [k for k in params or () if k not in t.defaults]
        if unknown:
            raise CommandError(f"{t.label} has no setting {unknown[0]!r}; it has {sorted(t.defaults)}")
        keys = list(params) if params is not None else [k for k in t.defaults if not stays(t, k)]

        def change(g):
            n = g.edit_node(node)
            done = []
            for k in keys:
                mine = [c for part in ("anim", "expr", "curves") for c in n.get(part, {}) if c.split(".")[0] == k]
                if mine or not same(n["params"].get(k), plain(t.defaults[k])):
                    done.append(k)
                    n["params"][k] = plain(copy.deepcopy(t.defaults[k]))
                    for part in ("anim", "expr", "curves"):
                        if n.get(part):
                            n[part] = {c: v for c, v in n[part].items() if c not in mine}
                            if not n[part]:
                                del n[part]
            return done

        done = self._edit(f"reset {name}" + (f".{keys[0]}" if len(keys) == 1 else ""), change)
        return {"node": node, "reset": done}

    # -- presets ------------------------------------------------------------------------------------------------
    def list_setting_presets(self, kind: str = "") -> dict:
        """The user's saved presets: name and kind ("lighting", or a node type such as "field_box"). ``kind``: only those."""
        rows = []
        now = {old: k for k in list(G.NODE_TYPES) for old in upgrade.names_of(k)[1:]}  # a folder from before a node type got a new name
        for d in sorted(presets_dir().glob("*")) if presets_dir().is_dir() else ():
            called = now.get(d.name, d.name)
            if d.is_dir() and (not kind or called == kind.replace(":", "-")):
                rows += [r for f in sorted(d.glob("*.json"), key=lambda f: f.stem.lower()) if (r := {"name": f.stem, "kind": called}) not in rows]
        return {"presets": rows}

    @staticmethod
    def _preset_file(name: str, kind: str) -> Path:
        from .commands import CommandError

        name = _slug(name)
        if not NAME.match(name) or name.endswith("."):
            raise CommandError("a preset's name is letters, digits, spaces and - . ( ) ' & +, 64 at most, starting with a letter or digit")
        if not re.fullmatch(r"[A-Za-z][\w.:-]{0,99}", kind):
            raise CommandError(f"{kind!r} is not a kind of preset")
        files = [presets_dir() / k.replace(":", "-") / f"{name}.json" for k in upgrade.names_of(kind)]
        return next((f for f in files if f.exists()), files[0])

    def save_setting_preset(self, name: str, source: str = LIGHTING, overwrite: bool = False) -> dict:
        """Keep settings under ``name`` for use in any scene: those of node or object ``source``, or the shot's whole
        lighting ("lighting"). A name that is taken is refused unless ``overwrite``."""
        from .commands import CommandError

        if source == LIGHTING and source not in self.scene.graph["nodes"]:
            kind, body = LIGHTING, {k: v for k, v in self.get_lighting().items() if k != "stored"}
            body["view"] = self.scene.render.view
        else:
            node = self.scene.graph["nodes"][self._node_named(source)]
            t = G.type_for(node)
            kind = t.name
            body = {k: plain(v) for k, v in node["params"].items() if k in t.defaults and not stays(t, k)}
            if not body:
                raise CommandError(f"{t.label} has no settings a preset can hold")
        f = self._preset_file(name, kind)
        if f.exists() and not overwrite:
            raise CommandError(f"there is a preset {f.stem!r} already: use overwrite to replace it")
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(".part")
        part.write_text(json.dumps({"format": PRESET_FORMAT, "scene_format": fileformat.FORMAT_VERSION, "kind": kind, "name": f.stem, "settings": body}, indent=1), encoding="utf-8")
        part.replace(f)  # a full disk or a crash never leaves half a preset
        return {"name": f.stem, "kind": kind, "settings": len(body)}

    def _read_preset(self, name: str, kind: str) -> dict:
        from .commands import CommandError

        f = self._preset_file(name, kind)
        if not f.exists():
            raise CommandError(f"no preset {name!r} for {kind}; list_setting_presets shows them")
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            if d["format"] > PRESET_FORMAT:
                raise CommandError(f"preset {name!r} was saved by a newer Orrastra: update to use it")
            if not isinstance(d["settings"], dict):
                raise TypeError("settings")
            return _of_this_build(d["settings"], kind, fileformat.check_piece(d.get("scene_format", upgrade.OLDEST)))
        except CommandError:
            raise
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise CommandError(f"preset {name!r} can't be read: its file is damaged ({f})") from e

    def apply_setting_preset(self, name: str, to: str = LIGHTING) -> dict:
        """Put a saved preset on node or object ``to``, or on the shot's lighting ("lighting"), in one undo step. Settings
        the preset doesn't know stay; one that no longer fits the node is refused and nothing changes."""
        from .commands import CommandError

        if to == LIGHTING and to not in self.scene.graph["nodes"]:
            from ..look import look_from_dict

            body = self._read_preset(name, LIGHTING)
            try:
                look = look_from_dict({k: v for k, v in body.items() if k != "materials"})
            except (TypeError, ValueError, KeyError) as e:
                raise CommandError(f"preset {name!r} doesn't fit this version's lighting: {e}") from None
            self._set_look(look, f"lighting preset {name}", body.get("view"))
            return {"to": LIGHTING, "set": sorted(body)}
        node = self._node_named(to)
        t = G.type_for(self.scene.graph["nodes"][node])
        body = {k: v for k, v in self._read_preset(name, t.name).items() if k in t.params and not stays(t, k)}

        def change(g):
            for k, v in body.items():
                g.set_param(node, k, v)

        self._edit(f"preset {name} on {to}", change)
        return {"to": node, "set": sorted(body)}

    def delete_setting_preset(self, name: str, kind: str = LIGHTING) -> dict:
        """Delete one of the user's saved presets (a file; scenes that used it keep their settings)."""
        from .commands import CommandError

        f = self._preset_file(name, kind)
        if not f.exists():
            raise CommandError(f"no preset {name!r} for {kind}")
        f.unlink()
        return {"deleted": f.stem, "kind": kind}
