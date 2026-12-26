# SPDX-License-Identifier: GPL-3.0-or-later
"""Library commands (MCP group ``library``, docs/LIBRARY.md): find anything reusable and put it in the scene, and save,
version and share your own. Only ``library_place`` changes the scene; it is one undo step."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import files as F
from . import objects as O
from . import props as P
from . import sources as SRC
from . import store as S

LIBRARY_COMMANDS = ("library_search", "library_info", "library_place", "library_save", "library_edit", "library_remove",
                    "library_restore", "library_export", "library_import", "library_folders", "library_uses", "library_fetch")
LIBRARY_CHANGES = ("library_place",)  # the scene; the others leave it as it is
READY = ".ready"  # scenes with their files' real paths, made when one is opened (a cache: safe to delete)
MODELS = (".gltf", ".glb")
SKIES = (".hdr", ".exr")
LIGHT_PRESET = "library:"


def _err(msg) -> Exception:
    from ..core.commands import CommandError

    return CommandError(str(msg))


def _refuse(fn, *args, **kwargs) -> Any:
    try:
        return fn(*args, **kwargs)
    except (S.LibraryError, F.FilesError, P.PropError) as e:
        raise _err(e) from None
    except OSError as e:
        raise _err(f"the library could not be read or written: {e.strerror or e}") from None


def _saved_id(ref: str) -> tuple[str, int | None]:
    """(asset id, version or None) of a ``saved:`` ref."""
    prefix, _, key = str(ref).partition(":")
    aid, at, v = key.partition("@")
    if prefix != "saved" or (at and not v.isdigit()):
        raise S.LibraryError(f"{ref!r} is not one of your saved assets (their refs begin with saved:)")
    return aid, int(v) if at else None


def _point(p) -> list[float] | None:
    from ..core import validate as V

    if p is None:
        return None
    if not isinstance(p, list | tuple) or len(p) != 3 or not all(V.is_number(x) for x in p):
        raise _err("position is three numbers [x, y, z] in metres")
    return [float(x) for x in p]


def _no_look_only(text: str) -> str:
    """Refuse a file that belongs to a look-only asset: saved again inside another one, it could be passed on."""
    m = re.search(r"-([0-9a-f]{12})[/\\]v\d+[/\\]files[/\\]", text)
    a = next((x for x in S.index().rows() if x["id"] == m[1]), None) if m else None
    if a is not None and a["look_only"]:
        raise S.LibraryError(f"this uses {a['name']}, which is for looking at only; take it out of the scene first")
    return text


def ready_scene(a: dict, v: int) -> Path:
    """A saved scene's file with real paths in it, beside its brick stores. Made once for each version."""
    home = S.user_root() / READY / f"{a['id']}-v{v}"
    out, came = home / "scene.orrun", home / "from.txt"
    src = S.version_dir(a, v)
    try:
        if out.is_file() and came.read_text(encoding="utf-8") == str(src):
            return out
    except (OSError, ValueError):
        pass  # made again (the library was moved: the paths in it are old)
    held = src / "files" / "scene.orrun.bricks"
    home.mkdir(parents=True, exist_ok=True)
    if held.is_dir():
        shutil.copytree(held, home / held.name, dirs_exist_ok=True)
    S._write(out, S.payload(a, v)["scene"])
    came.write_text(str(src), encoding="utf-8")
    return out


def uses_in(graph: dict | None, lighting: dict | None, compose: dict | None) -> list[dict]:
    """Which saved assets a scene's data uses: [{"id", "version", "as"}]."""
    out = [{"id": str(u.get("id", "")), "version": u.get("version"), "as": k}
           for k, u in ((graph or {}).get("library") or {}).items() if isinstance(u, dict)]
    preset = str((lighting or {}).get("preset") or "")
    if preset.startswith(LIGHT_PRESET):
        aid, _, v = preset[len(LIGHT_PRESET):].partition("@")
        out.append({"id": aid, "version": int(v) if v.isdigit() else None, "as": "lighting"})
    sky = re.search(r"-([0-9a-f]{12})/v(\d+)/files/", str(((lighting or {}).get("world") or {}).get("hdri") or "")
                    .replace("\\", "/"))
    if sky:
        out.append({"id": sky[1], "version": int(sky[2]), "as": "sky"})
    for r in (compose or {}).get("references") or ():
        folder = Path(str(r.get("asset", "")).replace("\\", "/")).parent
        aid, _, v = folder.name.rpartition("-v")
        if folder.parent.name == READY and S.ID.fullmatch(aid) and v.isdigit():
            out.append({"id": aid, "version": int(v), "as": r.get("name", "")})
    return out


def note_use(graph: dict, names: list[str], a: dict, v: int) -> None:
    graph["library"] = {**(graph.get("library") or {}),
                        **{n: {"id": a["id"], "name": a["name"], "version": v} for n in names}}


def _plain_ground() -> dict:
    """What to say when the scanned surfaces are not on this computer."""
    from ..fields.ground import scanned

    return {} if scanned() else {"notes": ["its scanned surfaces are not installed, so it has plain colours "
                                           "(Preferences > Tools: Ground and rock surfaces)"]}


class LibraryCommands:
    """Mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any
        actor: str
        _undo: list
        _redo: list
        _before: Any

        def _edit(self, *a: Any, **k: Any) -> Any: ...
        def _checkpoint(self, label: str) -> None: ...
        def _trim_undo(self) -> None: ...
        def _set_look(self, *a: Any, **k: Any) -> Any: ...
        def __getattr__(self, name: str) -> Any: ...

    # -- finding ---------------------------------------------------------------------------------------------------
    def library_search(self, words: str = "", kind: str = "", tags: list | None = None, mine: bool = False,
                       favourites: bool = False, recent: bool = False, online: bool = False, limit: int = 60) -> dict:
        """Find reusable things by words in their name, tags or description: saved objects, models, materials,
        lighting, skies, smoke and fire, terrains, scenes and node assets. ``kind`` (object, model, material,
        lighting, sky, effect, terrain, scene, node), ``tags`` (all of them), ``mine`` (only what was saved here),
        ``favourites`` and ``recent`` narrow it. ``online`` also searches the free (CC0) materials of Poly Haven and
        ambientCG. Returns {found, items: [{ref, kind, name, about, tags, ...}]}; library_place(ref) adds one."""
        if kind and kind not in SRC.KINDS:
            raise _err(f"kind is one of {', '.join(SRC.KINDS)}")
        if not 1 <= limit <= 20000:
            raise _err("limit is 1 to 20000")
        tags = _refuse(S.clean_tags, tags or [])
        rows = _refuse(SRC.find, words, kind, tags, favourites, recent, mine)
        found, away = len(rows), {}
        if online and kind in ("", "material") and not (mine or favourites or recent or tags):
            from ..paint.library import LibraryError

            try:
                more, away = SRC.web(words, max(1, limit - min(len(rows), limit)))
                found += more[0]["found"] if more else 0
                rows = rows + more
            except LibraryError as e:
                away = {"online": str(e)}
        out = {"found": found, "items": [{k: v for k, v in r.items() if k != "found"} for r in rows[:limit]]}
        return {**out, "offline": away} if away else out

    def library_info(self, ref: str) -> dict:
        """Everything about one library item: what library_search gives, and for a saved asset its versions, files that
        were missing when it was saved, size, and where the open scene uses it."""
        from ..paint.library import LibraryError

        try:
            r = _refuse(SRC.lookup, ref)
        except LibraryError as e:
            raise _err(e) from None
        r = {**r, "favourite": ref in S.favourites()}
        if not r["saved"]:
            return r
        aid, v = _refuse(_saved_id, ref)
        a = _refuse(S.get, aid)
        x = _refuse(S.version_of, a, v)
        return {**r, "ref": f"saved:{aid}", "version": x["v"], "newest": a["versions"][-1]["v"], "bytes": x["bytes"],
                "missing": x["missing"], "created": a["created"],
                "versions": [{"v": y["v"], "saved": y["saved"], "note": y["note"], "bytes": y["bytes"]}
                             for y in reversed(a["versions"])],
                "uses": [u for u in self._library_uses_here() if u["id"] == aid]}

    def _library_uses_here(self) -> list[dict]:
        return uses_in(self.scene.graph, self.scene.lighting, self.scene.compose)

    def library_uses(self, ref: str = "", folder: str = "") -> dict:
        """Where saved assets are used: in the open scene, and in every .orrun file under ``folder``. ``ref`` narrows
        it to one asset. Each use says which version it has and whether a newer one is saved."""
        aid = _refuse(_saved_id, ref)[0] if ref else ""
        newest = {a["id"]: (a["name"], a["versions"][-1]["v"]) for a in _refuse(S.index().refresh)}
        out = [{"scene": "", **u} for u in self._library_uses_here()]
        skipped = []
        if folder:
            top = Path(folder).expanduser()
            if not top.is_dir():
                raise _err(f"no folder at {top}")
            for f in sorted(top.rglob("*.orrun"))[:5000]:
                try:
                    d = S._read(f)
                    out += [{"scene": str(f), **u} for u in uses_in(d.get("graph"), d.get("lighting"), d.get("compose"))]
                except (OSError, ValueError, AttributeError, TypeError, RecursionError):
                    skipped.append(str(f))
        rows = []
        for u in out:
            if aid and u["id"] != aid:
                continue
            name, last = newest.get(u["id"], ("", None))
            rows.append({**u, "name": name, "newest": last,
                         "newer": last is not None and u["version"] is not None and last > u["version"]})
        return {"uses": rows, "skipped": skipped} if skipped else {"uses": rows}

    # -- placing ---------------------------------------------------------------------------------------------------
    def library_place(self, ref: str, position: list | None = None, target: str = "", resolution: str = "2k") -> dict:
        """Add a library item to the scene, as one undo step. An object, model, effect or terrain stands with the
        middle of its underside at ``position`` [x, y, z] (default: where it was saved, or the origin). A material
        paints the field node ``target`` (default: the shown one); a free one downloads its maps at ``resolution``,
        and so does a ready-made model (prop:...: furniture, tools, animals) the first time.
        Lighting and skies light the shot. A scene opens in place of the open one, or with ``position`` joins it as
        a reference. A rig part is fitted to ``target``. ``ref`` may name a version (saved:<id>@2). A placed copy never changes when a newer version is
        saved. Returns what was made."""
        pos = _point(position)
        prefix, _, key = str(ref).partition(":")
        make = getattr(self, f"_place_{prefix}", None) if prefix.isalpha() else None
        if make is None or not key:
            raise _err(f"{ref!r} is not a library item (library_search lists them)")
        prev, before = list(self._undo), self._before
        name, out = _refuse(make, key, pos, target, resolution)
        if len(self._undo) != len(prev) or any(x is not y for x, y in zip(self._undo, prev, strict=True)):
            label = f"add {name} from the library"  # what it took to make it becomes one step
            self._undo[:] = [*prev, (f"{self.actor}: {label}" if self.actor else label, before)]
            self._redo.clear()
            self._trim_undo()
        S.used(ref.partition("@")[0])
        return {"placed": name, **out}

    def _library_name(self, base: str) -> str:
        from ..core.network_edit import _fresh

        taken = {*self.scene.object_names(), *(b["name"] for b in self.scene.bricks), *self.scene.graph["nodes"]}
        return _fresh(taken, base)

    def _place_light(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        self.apply_light_preset(key, subject=target)
        return SRC.lookup(f"light:{key}")["name"], {"lighting": key}

    def _place_hdri(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        r = SRC.lookup(f"hdri:{key}")
        if not r["here"]:
            raise _err(f"the sky {r['name']} is not on this computer yet: install the HDRIs in Preferences > Tools")
        self.set_lighting(world={"kind": "hdri", "hdri": key})
        return r["name"], {"sky": key}

    def _place_effect(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        r = SRC.lookup(f"effect:{key}")
        name = self._library_name(key)
        self.create_pyro(key, name, position=pos, attach_to=target)
        if self.scene.rigid_boxes and not any(c["target"] == "gas" for c in self.scene.coupling):
            self.set_coupling("rigid", "gas")  # the bodies push the smoke, as when it is added from the Add menu
        return r["name"], {"objects": [name]}

    def _place_weather(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        """Rain, snow and wet ground lie on ``target``, else on the shown field, else on flat ground."""
        r = SRC.lookup(f"weather:{key}")
        name, surface = self._library_name("weather"), target or self.scene.graph.get("display") or ""
        if surface and not target and self.field(surface) is None:
            surface = ""
        self.create_weather(key, name, surface=surface)
        return r["name"], {"objects": [name]}

    def _place_force(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        """Where it is dropped; the preset's own height when that is nowhere."""
        r, name = SRC.lookup(f"force:{key}"), self._library_name(key)
        self.create_force(key, name, position=pos)
        return r["name"], {"objects": [name]}

    def _place_cover(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        r = SRC.lookup(f"cover:{key}")
        self.set_sky_cover(key, self._library_name("weather"))
        return r["name"], {"objects": [self.scene.weathers[0].name]}

    def _place_rock(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        r = SRC.lookup(f"rock:{key}")
        from ..rocks.presets import preset

        half = preset(key)[0].size[2] / 2  # it stands on the spot
        made: list[str] = []

        def change(g):
            n = g.add_node("rock_preset", g.unique_id(key), {"preset": key})
            x, y = g.nodes[n]["pos"]
            at = [float(v) for v in (pos if pos is not None else (0.0, 0.0, 0.0))]
            m = g.add_node("field_transform", g.unique_id(f"{key}_place"), {"translate": [at[0], at[1], at[2] + 0.9 * half]},
                           pos=[x + 220.0, y])
            g.connect(n, "field", m, "field")
            made.extend((n, m))
            g.data["display"] = m

        self._edit(f"add {key}", change)
        return r["name"], {"nodes": made, **_plain_ground()}

    def _place_terrain(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        r = SRC.lookup(f"terrain:{key}")
        from ..terrain import presets as TP

        made: list[str] = []

        def change(g):
            t = g.add_node("terrain_preset", g.unique_id(key), {"preset": key})
            x, y = g.nodes[t]["pos"]
            f = g.add_node("terrain_to_field", g.unique_id(f"{key}_field"), {"near": 0.0625, "radius": 5.0},
                           pos=[x + 220.0, y])  # quick to stand there; Build and the node make it finer
            g.connect(t, "terrain", f, "terrain")
            made.extend((t, f))
            last = f
            kind = TP.rocks_of(key)
            if kind:  # the preset scatters rocks: a few different ones of its own stone
                k = g.add_node("rock_preset", g.unique_id(f"{key}_rocks"), {"preset": kind, "count": 4, "variants": 4, "detail": 1.0},
                               pos=[x, y + 160.0])
                g.connect(k, "field", f, "rocks")
                made.append(k)
            if pos is not None and any(pos):
                m = g.add_node("field_transform", g.unique_id(f"{key}_place"), {"translate": pos}, pos=[x + 440.0, y])
                g.connect(f, "field", m, "field")
                made.append(m)
                last = m
            g.data["display"] = last

        self._edit(f"add {key}", change)
        return r["name"], {"nodes": made, **_plain_ground()}

    def _place_plant(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        """One plant, standing at ``pos``."""
        r = SRC.lookup(f"plant:{key}")
        return r["name"], self.plants_add("one " + key.replace("_", " "), center=pos)

    def _place_growth(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        """A whole landscape's plants, on ``target`` or the terrain or surface shown."""
        r = SRC.lookup(f"growth:{key}")
        return r["name"], self.plants_add(key.replace("_", " "), on=target or None)

    def _place_life(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        r = SRC.lookup(f"life:{key}")
        return r["name"], self.life_add(key.replace("_", " "), on=target or None, center=pos)

    def _place_place(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        """A village, town or ruined place, on ``target`` or the terrain or surface shown."""
        from ..village.sets import PLACES

        p = PLACES[key]
        return p.label, self.village_add(p.people, p.count, p.size, p.work, p.settings, target or None, list(pos[:2]) if pos is not None and any(pos) else None, p.age, p.cause, p.style, name=key)

    def _place_house(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        """One building, standing at ``pos``."""
        from ..village.people import whose

        r = SRC.lookup(f"house:{key}")
        kind = key.replace("_", " ")
        return r["name"], self.building_add(kind, whose(kind), at=pos, ground=True)

    def _place_ruin(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        from ..village.sets import RUINS

        r = RUINS[key]
        return r.label, self.building_add(r.kind, r.people, pos, 0.0, r.age, r.cause, r.style, settings=r.settings, name=key, ground=True)

    def _place_start(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        r = SRC.lookup(f"start:{key}")
        self.new_scene(key)
        return r["name"], {"scene": key}

    def _paint_target(self, target: str) -> str:
        node = target or self.scene.graph.get("display") or ""
        if not node:
            raise _err("choose a field to paint: a material needs an object made of a field (target)")
        return node

    def _place_prop(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        """A ready-made model at its real size, as an object beside whatever is shown."""
        from ..core import scene_objects as SO

        it = P.prop(key)
        P.fetch(key, res)
        made: list[str] = []

        def change(g):
            made.append(g.add_node("library_model", g.unique_id(S._slug(it["name"])), {"item": key, "detail": P.fetched_as(key, res), "position": pos or [0.0, 0.0, 0.0]}))
            SO.adopt(g, g.data.get("display"))  # what was shown alone stays in the scene
            SO.put(g.data, SO.fresh(g.data, made[0]), node=made[0], label=SO.fresh_label(g.data, it["name"], self.scene.object_names()))
            g.data["display"] = made[0]

        self._edit(f"add {it['name']}", change)
        return it["name"], {"nodes": made, "size": it["size"], **({"motions": it["clips"]} if it.get("clips") else {})}

    def library_fetch(self, ref: str = "", resolution: str = "2k") -> dict:
        """Download a ready-made model (``prop:...``) without placing it, at ``resolution`` (1k, 2k or 4k). Without ``ref``: every
        model the open scene uses and this computer lacks, at the detail the scene asks for. Returns {fetched: names, unknown: the
        names in the scene that the Library does not list, if any}."""
        if ref:
            prefix, _, key = str(ref).partition(":")
            if prefix != "prop":
                raise _err("only ready-made models (their refs begin with prop:) are fetched")
            want, unknown = [(key, resolution)] if _refuse(P.path, key, resolution) is None else [], []
        else:
            used = {str(n["params"].get("item", "")).strip() for n in (self.scene.graph or {}).get("nodes", {}).values() if n["type"] == "library_model"}
            want, unknown = P.missing(self.scene.graph), sorted(used - {""} - set(P.props()))
        out = []
        for key, res in want:
            _refuse(P.fetch, key, res)
            out.append(P.prop(key)["name"])
        return {"fetched": out, **({"unknown": unknown} if unknown else {})}

    def _place_smart(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        r = SRC.lookup(f"smart:{key}")
        node = self._paint_target(target)
        self.paint_smart_material(node, key, folder=True)
        return r["name"], {"painted": node}

    def _place_shelf(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        r = SRC.lookup(f"shelf:{key}")
        node = self._paint_target(target)
        self.paint_smart_material(node, key, folder=True)
        return r["name"], {"painted": node}

    def _place_web(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        site, _, name = key.partition("/")
        node = self._paint_target(target)
        out = self.paint_library_add(node, site, name, resolution=res)
        return str(out.get("name") or name), {"painted": node}

    def _place_node(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        from ..core import assets as AS

        r = SRC.lookup(f"node:{key}")
        path = AS.library_dir() / key
        self.install_asset(str(path))
        made = self.create_node(AS.load_file(path)["type"])
        return r["name"], {"nodes": [made["id"]]}

    def _place_saved(self, key: str, pos, target: str, res: str) -> tuple[str, dict]:
        aid, v = _saved_id(f"saved:{key}")
        a = S.get(aid)
        if a["look_only"]:
            raise S.LibraryError(f"{a['name']} is for looking at only (its licence does not allow use in a scene)")
        v = S.version_of(a, v)["v"]
        data = S.payload(a, v)
        files = S.version_dir(a, v) / "files"
        kind = a["kind"]
        if data.get("kind") != kind:
            raise S.LibraryError(f"{a['name']} is damaged")
        if kind == "object":
            out = O.put(self, data, O.offset(data, pos), files, lambda g, names: note_use(g.data, names, a, v))
            names = out["names"]
            return a["name"], {"objects": [names.get(r, r) for r in data.get("roots", [])], "notes": out["notes"]}
        if kind == "lighting":
            from ..look import look_from_dict

            look = look_from_dict({**data["lighting"], "preset": f"{LIGHT_PRESET}{aid}@{v}"})
            self._set_look(look, f"lighting {a['name']}", data.get("view"))
            return a["name"], {"lighting": a["name"]}
        if kind == "rig":
            node = target or self.scene.graph.get("display") or ""
            if self.field(node) is None:
                raise S.LibraryError("a rig part goes on a field model: select it first")
            made = self.rig_part_add(node, f"saved:{aid}@{v}")
            return a["name"], {"nodes": [made["rig"]], "joints": made["joints"]}
        if kind == "sky":
            self.set_lighting(world={"kind": "hdri", "hdri": data["file"]})
            return a["name"], {"sky": a["name"]}
        if kind == "model":
            made = self.field_import(data["file"], name=self._library_name(S._slug(a["name"])),
                                     scale=float(data.get("scale", 1.0)))
            node = made["node"]
            self._library_stand(node, pos, a, v)
            return a["name"], {"nodes": [node]}
        path = ready_scene(a, v)
        if pos is None:
            self.load_scene(str(path))
            self.scene_path = None  # a copy to work on: Save asks for a name, the asset stays as it is
            return a["name"], {"scene": a["name"]}
        name = S._slug(a["name"])
        have = {r["name"] for r in (self.scene.compose or {}).get("references", [])}
        n = 2
        while name in have:
            name, n = f"{S._slug(a['name'])}{n}", n + 1
        self.add_reference(name, str(path), translate=pos)
        return a["name"], {"reference": name}

    def _library_stand(self, node: str, pos: list[float] | None, a: dict, v: int) -> None:
        """Put an imported model's underside at ``pos`` and note where it came from."""
        by = [0.0, 0.0, 0.0]
        if pos is not None:
            f = self.field(node)
            lo, hi = f.bounds() if f is not None else ((0, 0, 0), (0, 0, 0))
            by = O.offset({"bounds": [list(map(float, lo)), list(map(float, hi))]}, pos)

        def change(g):
            if any(abs(x) > 1e-9 for x in by):
                x, y = g.nodes[node]["pos"]
                m = g.add_node("field_transform", g.unique_id(f"{node}_place"), {"translate": by}, pos=[x + 220.0, y])
                g.connect(node, "field", m, "field")
                g.data["display"] = m
            note_use(g.data, [node], a, v)

        self._edit("place", change)

    # -- saving ----------------------------------------------------------------------------------------------------
    def library_save(self, name: str, kind: str = "object", objects: list | None = None, file: str = "",
                     tags: list | None = None, about: str = "", licence: str = "", source: str = "",
                     look_only: bool = False, note: str = "", picture: str = "", scale: float = 1.0) -> dict:
        """Save something to the library so any scene can use it. ``kind``: object (``objects``: names of objects,
        nodes, subnets or brick objects; what feeds them and the files they read are saved too), lighting (the
        shot's), scene (the whole open scene), model (``file``: .glb or .gltf, ``scale`` to metres) or sky (``file``:
        .hdr or .exr). A name already used for that kind gets a new version; older versions stay. ``look_only`` marks
        a reference whose licence does not allow use. ``picture``: a PNG or JPEG for it. The scene is not changed.
        Returns {ref, version, bytes, missing: files that were not here, notes}."""
        notes: list[str] = []
        if objects is not None and (not all(isinstance(o, str) for o in objects)):
            raise _err("objects is a list of names")

        def fill(to: Path) -> tuple[dict, list[str]]:
            c = F.Collector(to / "files")
            (to / "files").mkdir()
            if kind == "object":
                if not objects:
                    raise S.LibraryError("say which objects to save (objects: a list of names)")
                data, more = O.capture(self, objects, to / "files")
                notes.extend(more)
            elif kind == "lighting":
                look = self.get_lighting()
                look.pop("stored")
                data = {"kind": kind, "lighting": look, "view": self.scene.render.view}
            elif kind == "scene":
                data = self._library_scene(to / "files")
            elif kind == "rig":
                raise S.LibraryError("save rig parts with rig_part_save (Rig mode)")
            else:
                exts = MODELS if kind == "model" else SKIES
                p = Path(file).expanduser()
                if p.suffix.lower() not in exts or not p.is_file():
                    raise S.LibraryError(f"file is the {' or '.join(exts)} to save as a {kind}")
                data = {"kind": kind, "file": str(p.absolute())}
                if kind == "model":
                    data["scale"] = float(scale)
            data = json.loads(json.dumps(data))
            F.walk(data, _no_look_only)
            data = F.walk(data, c)
            return data, c.missing

        a, v = _refuse(S.save, name, kind, fill, tags=tags or [], about=about, licence=licence, source=source,
                       look_only=look_only or None, note=note, picture=picture or None)
        x = S.version_of(a, v)
        return {"ref": f"saved:{a['id']}", "name": a["name"], "kind": kind, "version": v, "bytes": x["bytes"],
                "missing": x["missing"], "notes": notes}

    def _library_scene(self, to: Path) -> dict:
        """The whole scene as data, its brick stores written beside where its file will be."""
        import tempfile

        with tempfile.TemporaryDirectory(prefix="orrun-library-") as tmp:
            p = Path(tmp) / "scene.orrun"
            was, keep = self.scene_path, self.save_versions
            try:
                self.save_versions = 0
                self.save_scene(str(p))
            finally:
                self.scene_path, self.save_versions = was, keep
            data = S._read(p)
            if data.get("compose"):
                raise S.LibraryError("this scene is built from other scene files (layers or references); save the "
                                     "objects you need instead")
            held = Path(tmp) / "scene.orrun.bricks"
            if held.is_dir():
                shutil.copytree(held, to / held.name)
        return {"kind": "scene", "scene": data}

    def library_edit(self, ref: str, name: str = "", about: str | None = None, tags: list | None = None,
                     licence: str | None = None, source: str | None = None, look_only: bool | None = None,
                     picture: str = "", favourite: bool | None = None) -> dict:
        """Change a saved asset's name, description, tags, licence, source, look-only mark or picture (what is not
        given stays), or mark any library item as a favourite. Versions never change. Returns library_info(ref)."""
        if favourite is not None:
            _refuse(SRC.lookup, ref)
            _refuse(S.set_favourite, ref.partition("@")[0], favourite)
        given = {"name": name or None, "about": about, "tags": tags, "licence": licence, "source": source,
                 "look_only": look_only}
        values = {k: v for k, v in given.items() if v is not None}
        if values or picture:
            aid, _v = _refuse(_saved_id, ref)
            if values:
                _refuse(S.edit, aid, **values)
            if picture:
                _refuse(S.set_picture, aid, picture)
        return self.library_info(ref)

    def library_remove(self, ref: str) -> dict:
        """Move a saved asset to the library's trash (library_restore brings it back). Copies in scenes stay; a scene
        that reads the asset's files (a model or sky) misses them until it is restored."""
        aid, _v = _refuse(_saved_id, ref)
        a = _refuse(S.get, aid)
        _refuse(S.remove, aid)
        return {"removed": a["name"], "ref": f"saved:{aid}"}

    def library_restore(self, ref: str = "") -> dict:
        """Bring a removed asset back from the library's trash. Without ``ref``: lists what is in the trash."""
        if not ref:
            return {"trash": [{"ref": f"saved:{a['id']}", "name": a["name"], "kind": a["kind"]} for a in _refuse(S.trash)]}
        a = _refuse(S.restore, _refuse(_saved_id, ref)[0])
        return {"restored": a["name"], "ref": f"saved:{a['id']}"}

    # -- sharing ---------------------------------------------------------------------------------------------------
    def library_export(self, refs: list, path: str, all_versions: bool = False) -> dict:
        """Write saved assets with all their files into one .orrunlib file to give to someone. Look-only assets
        are refused: their licence does not allow passing them on. Returns {path, assets, bytes}."""
        ids = [_refuse(_saved_id, str(r))[0] for r in refs]
        kept = [a["name"] for a in (_refuse(S.get, i) for i in ids) if a["look_only"]]
        if kept:
            raise _err(f"{', '.join(kept)} is for looking at only and can't be shared")
        return _refuse(S.export, ids, Path(path).expanduser(), all_versions)

    def library_import(self, path: str) -> dict:
        """Add the assets of an .orrunlib file to the library. Every file is checked first; a changed one is refused
        and nothing is added. Assets that are here already gain the versions they lack."""
        got = _refuse(S.bring_in, Path(path).expanduser())
        return {"assets": [{"ref": f"saved:{a['id']}", "name": a["name"], "kind": a["kind"]} for a in got]}

    def library_folders(self, add: str = "", remove: str = "", writable: bool = False) -> dict:
        """The folders the library shows (your own first). ``add`` shows another one, such as a shared drive's
        (read-only unless ``writable``); ``remove`` stops showing one and deletes nothing."""
        if add:
            _refuse(S.add_folder, add, writable)
        if remove:
            _refuse(S.remove_folder, remove)
        if add or remove:
            _refuse(S.index().refresh)
        return {"folders": S.folders(), "damaged": S.index().damaged()}
