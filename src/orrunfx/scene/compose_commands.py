# SPDX-License-Identifier: GPL-3.0-or-later
"""Composition commands (MCP group ``compose``, docs/COMPOSITION.md): stack layers, reference other scene files,
load and unload payloads, and give brick objects a store per frame. Each change is one undo step; the scene the
app works on stays flat, and saving writes only this file's own opinions over its arcs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

COMPOSE_COMMANDS = ("describe_composition", "add_sublayer", "remove_sublayer", "add_reference", "set_reference",
                    "remove_reference", "set_brick_frames", "bake_brick_frames", "export_usd_layers")
COMPOSE_READS = ("describe_composition", "export_usd_layers")
MAX_BAKE_FRAMES = 2000


def _key(block: dict) -> str:
    return json.dumps({k: v for k, v in block.items() if k not in ("orphans", "flat")}, sort_keys=True)


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class ComposeCommands:
    """Mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any
        _gens: dict
        scene_path: Path | None

        def _checkpoint(self, label: str) -> None: ...
        def _adopt(self, scene, check: bool = True) -> None: ...
        def _invalidate(self) -> None: ...
        def _trim_undo(self) -> None: ...
        def _brick(self, name: str) -> dict: ...
        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...

    # -- the composition of the live scene ----------------------------------------------------------------
    def _composition(self):
        """The live scene's composition: the one its flat scene was made from (at load or at the last change of
        its arcs), so saving diffs against what the layers said then, not what they say on disk now (a layer
        someone changed since comes through on the next open instead of being written back as an override). Read
        from disk only when there is none (a recovered scene)."""
        from . import compose as C

        block = self.scene.compose
        if not block:
            return None
        key = _key(block)
        cache = self.__dict__.setdefault("_comps", {})
        if key in cache:
            return cache[key]
        try:
            comp = C.compose({"compose": {**block, "flat": True}}, self.scene_path)
        except C.ComposeError as e:
            raise _err(str(e)) from None
        self._remember_comp(block, comp)
        return comp

    def _remember_comp(self, block: dict | None, comp) -> None:
        """Keep ``comp`` for scenes with ``block`` (a few, so undo and redo across arc changes find theirs)."""
        cache = self.__dict__.setdefault("_comps", {})
        if block is None:
            return
        cache.pop(_key(block), None)
        cache[_key(block)] = comp
        while len(cache) > 16:
            cache.pop(next(iter(cache)))

    def _forget_comps(self) -> None:
        self.__dict__["_comps"] = {}

    def _recompose(self, block: dict | None, label: str) -> dict:
        """Change the scene's arcs to ``block`` (absolute paths) as one undo step: the scene's own opinions are
        kept and put over what the new arcs say."""
        from ..core.commands import scene_from_data
        from . import compose as C

        old = self._composition()
        try:
            new_block = C.check_block({**(block or {}), "flat": True})
            new_block.pop("orphans", None)
            new = C.compose({"compose": new_block}, self.scene_path)
        except C.ComposeError as e:
            raise _err(str(e)) from None
        d = self.scene.to_dict()
        flat = C.rebase(d, old, new)
        if new.orphans:
            new_block["orphans"] = new.orphans
        elif not new_block["sublayers"] and not new_block["references"]:
            new_block = None  # no arcs and nothing waiting for one: a plain scene again
        data = {**{k: v for k, v in d.items() if k not in C.COMPOSED}, **flat, "compose": new_block}
        try:
            scene = scene_from_data(data)
        except ValueError as e:
            raise _err(f"{label}: {e}") from None
        gens = self._layer_gens(scene, new.store_folders)
        self._adopt(scene)
        self._checkpoint(label)
        self.scene = scene
        self._gens.update(gens)
        self._remember_comp(new_block, new)
        self._invalidate()
        self._trim_undo()
        return self.describe_composition()

    def _layer_gens(self, scene, folders: dict) -> dict:
        """The brick generations ``scene`` uses that are not loaded yet, read from the layer that holds each."""
        from ..core.commands import _store_refs
        from ..unified import genstore
        from ..unified.gen import remember

        out = {}
        for h, who, required in _store_refs(scene.bricks, scene.graph):
            if h in self._gens or h in out or h not in folders:
                continue
            try:
                out[h] = genstore.load(folders[h], h)
            except ValueError as e:
                if required:
                    raise _err(f"{who}: {e}") from None
                continue
            remember(out[h])
        return out

    def _block(self) -> dict:
        return json.loads(json.dumps(self.scene.compose or {"sublayers": [], "references": []}))

    def _abs(self, path: str) -> str:
        from . import compose as C

        try:
            return str(C._resolve(path, self.scene_path.parent if self.scene_path else None))
        except C.ComposeError as e:
            raise _err(str(e)) from None

    # -- reading ------------------------------------------------------------------------------------------
    def describe_composition(self) -> dict:
        """The scene's arcs: its sublayers (strongest first), references and payloads (loaded or not), every file
        read to compose it, and how many of its own changes have nothing under them any more (orphans)."""
        comp = self._composition()
        block = self.scene.compose or {}
        orphans = block.get("orphans") or {}
        return {"sublayers": list(block.get("sublayers", [])),
                "references": [dict(r) for r in block.get("references", [])],
                "layers": list(comp.layers) if comp else [],
                "orphans": {"nodes": sorted((orphans.get("graph") or {}).get("nodes", {})),
                            "links": len((orphans.get("graph") or {}).get("links", [])),
                            "bricks": [b.get("name") for b in orphans.get("bricks", [])]}}

    # -- changing -----------------------------------------------------------------------------------------
    def add_sublayer(self, path: str, index: int = -1) -> dict:
        """Stack the scene file ``path`` under this scene as a weaker layer. ``index`` 0 makes it the strongest
        sublayer, -1 (the default) the weakest. This scene's own changes stay on top."""
        block = self._block()
        p = self._abs(path)
        if p in block["sublayers"]:
            raise _err(f"{path} is already a sublayer")
        subs = block["sublayers"]
        if not isinstance(index, int) or isinstance(index, bool) or not -1 <= index <= len(subs):
            raise _err(f"index must be from -1 to {len(subs)}")
        subs.insert(len(subs) if index == -1 else index, p)
        return self._recompose(block, f"add layer {Path(p).name}")

    def remove_sublayer(self, path: str) -> dict:
        """Take the sublayer ``path`` off the stack. What it said goes; this scene's own changes to it are kept as
        orphans and come back if it is added again."""
        block = self._block()
        p = self._abs(path)
        if p not in block["sublayers"]:
            raise _err(f"{path} is not a sublayer of this scene")
        block["sublayers"].remove(p)
        return self._recompose(block, f"remove layer {Path(p).name}")

    def add_reference(self, name: str, asset: str, payload: bool = False, translate: Any = None,
                      scale: Any = None) -> dict:
        """Bring the scene file ``asset`` in as ``name``: its nodes, subnets and brick objects are named
        ``name:<their name>`` and its objects join this scene's solvers. ``translate`` [x, y, z] and ``scale``
        move it as one (each may be time samples [[frame, value], ...]). A ``payload`` is a reference that can be
        unloaded (set_reference(loaded=False)) to keep a big scene light."""
        block = self._block()
        r = {"name": name, "asset": self._abs(asset), "payload": bool(payload)}
        if translate is not None:
            r["translate"] = translate
        if scale is not None:
            r["scale"] = scale
        if any(x["name"] == name for x in block["references"]):
            raise _err(f"a reference is already called {name!r}")
        block["references"].append(r)
        return self._recompose(block, f"reference {name}")

    def set_reference(self, name: str, translate: Any = None, scale: Any = None, loaded: bool | None = None) -> dict:
        """Move or scale reference ``name`` (values or time samples), or load / unload a payload."""
        block = self._block()
        for r in block["references"]:
            if r["name"] == name:
                break
        else:
            raise _err(f"no reference named {name!r} (describe_composition lists them)")
        if translate is not None:
            r["translate"] = translate
        if scale is not None:
            r["scale"] = scale
        if loaded is not None:
            if not r.get("payload"):
                raise _err(f"{name!r} is a reference, not a payload: it is always loaded")
            r["loaded"] = bool(loaded)
        return self._recompose(block, f"set reference {name}")

    def remove_reference(self, name: str) -> dict:
        """Remove reference ``name`` and everything it brought in. This scene's own changes to those things are
        kept as orphans."""
        block = self._block()
        refs = [r for r in block["references"] if r["name"] != name]
        if len(refs) == len(block["references"]):
            raise _err(f"no reference named {name!r}")
        block["references"] = refs
        return self._recompose(block, f"remove reference {name}")

    def export_usd_layers(self, folder: str) -> dict:
        """Write this scene and every layer and reference under it as a USD layer stack (one .usda per file, the
        same arcs) into ``folder``. Save the scene first: its own layer is named after its file."""
        from . import compose as C
        from .usd_layers import export_stack

        if self.scene_path is None:
            raise _err("save the scene first: its USD layer is named after its file")
        comp = self._composition()
        if comp is not None:
            own = C.sparse(self.scene.to_dict(), comp, self.scene_path)
            block = own.pop("compose")
        else:
            d = self.scene.to_dict()
            own, block = {k: d[k] for k in C.COMPOSED}, None
        try:
            files = export_stack(own, block, self.scene_path, folder, fps=float(self.scene.settings.fps))
        except (C.ComposeError, OSError) as e:
            raise _err(f"USD export: {e}") from None
        return {"files": files}

    # -- time ---------------------------------------------------------------------------------------------
    def set_brick_frames(self, name: str, frames: list) -> dict:
        """Give brick object ``name`` a store per frame: ``frames`` = [[frame, "sha256:<hex>"], ...] of loaded
        stores (each held until the next frame), or [] to show its one store at every frame. The first frame's
        store becomes the object's store (the one edits change). Frames share the chunks they have in common on
        disk."""
        self._brick(name)  # refuses an unknown name
        if frames:
            for s in frames:
                if not isinstance(s, (list, tuple)) or len(s) != 2 or s[1] not in self._gens:
                    raise _err(f"{name}: each frame is [frame, a loaded store's hash], got {s!r}")
            frames = sorted([[float(f), h] for f, h in frames], key=lambda s: s[0])
        self._checkpoint(f"frames of {name}")
        self.scene.bricks = [({**{k: v for k, v in x.items() if k != "frames"},
                               **({"frames": frames, "store": frames[0][1]} if frames else {})})
                             if x["name"] == name else dict(x) for x in self.scene.bricks]
        self._trim_undo()
        return {"name": name, "frames": len(frames)}

    def bake_brick_frames(self, node: str, name: str, start: int, end: int, step: int = 1,
                          resolution: int = 256) -> dict:
        """Bake field node ``node`` at frames ``start``..``end`` (every ``step``) into brick object ``name``'s
        frames (made if missing): an animated field as a store sequence. Unchanged frames share one store, and
        all frames share their unchanged chunks."""
        from ..core import validate as V
        from ..unified import gen as GN
        from ..unified.bricks import BrickStore

        try:
            V.check_name(name)
            V.check_int(start, "start", 0, 10**6)
            V.check_int(end, "end", start, 10**6)
            V.check_int(step, "step", 1, 10**6)
            V.check_int(resolution, "resolution", 16, 2048)
        except ValueError as e:
            raise _err(str(e)) from None
        frames_at = list(range(start, end + 1, step))
        if len(frames_at) > MAX_BAKE_FRAMES:
            raise _err(f"at most {MAX_BAKE_FRAMES} frames per bake")
        cell = None
        frames, made = [], {}
        for f in frames_at:
            fld = self.field(node, frame=float(f))
            if fld is None:
                raise _err(f"node {node!r} does not output a field at frame {f}")
            if cell is None:
                import numpy as np

                lo, hi = fld.bounds()
                ext = float(np.max(np.asarray(hi) - np.asarray(lo)))
                if not ext > 0:
                    raise _err(f"node {node!r}: the field is empty at frame {f}")
                cell = ext / resolution
            g = GN.new_gen(BrickStore.from_field(fld, cell, name=name))
            h = g.hash()
            made.setdefault(h, g)
            if not frames or frames[-1][1] != h:
                frames.append([float(f), h])
        self._checkpoint(f"bake frames of {name}")
        for h, g in made.items():
            self._gens.setdefault(h, g)
        if any(b["name"] == name for b in self.scene.bricks):
            self.scene.bricks = [{**b, "store": frames[0][1], "frames": frames} if b["name"] == name else dict(b)
                                 for b in self.scene.bricks]
        else:
            self.scene.bricks = [*self.scene.bricks, {"name": name, "store": frames[0][1], "frames": frames}]
        self._trim_undo()
        return {"name": name, "frames": len(frames_at), "stores": len(made)}

    def brick_gen_at(self, name: str, frame: float):
        """The generation brick object ``name`` shows at ``frame`` (its store sequence, else its store). Not a
        tool: the viewport and renderer call it."""
        from . import compose as C

        b = self._brick(name)
        h = C.held(b["frames"], float(frame)) if b.get("frames") else b["store"]
        g = self._gens.get(h)
        if g is None:
            raise _err(f"brick object {name!r}: its store for frame {frame:g} is not loaded")
        return g
