# SPDX-License-Identifier: GPL-3.0-or-later
"""Field damage commands of the command API (MCP group ``fields``): shoot, cut, dent and scorch a part, list
and remove what was done (docs/FIELD_MODELING.md, FS1).

Edits live on a Field Damage node as data, so damage stays editable, is saved with the scene and plays back
by frame; each command is one undo step. The viewport tools and the simulations write the same edits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

FIELD_COMMANDS = ("field_shoot", "field_cut", "field_dent", "field_scorch", "field_damage_list",
                  "field_damage_remove", "field_damage_from_sim",
                  "field_pull", "field_bevel", "field_slot", "field_loopcut", "field_shapes",
                  "field_reorder", "field_draw_cut", "field_cut_open", "field_cut_edit", "field_cut_live", "field_plug", "field_plugs", "field_repeat",
                  "field_bevel_edge", "field_bevel_at", "field_bevel_edit", "field_bevel_all", "field_panel_line", "field_torch", "field_melt_report", "field_jet",
                  "field_acid", "field_pour", "field_heat_from_sim", "field_harden_from_sim", "field_collider",
                  "field_grow")  # fmt: skip
FIELD_READS = ("field_bevel_at", "field_cut_open", "field_damage_list", "field_shapes", "field_plugs", "field_melt_report")  # the rest are undo steps
HARDEN_TEXT_MAX = 5_000_000  # the Field From Liquid node's Frozen liquid text limit
HEAT_TEXT_MAX = 1_000_000  # the Field Melt node's Heat text limit
GESTURES = ("field_pull", "field_bevel", "field_slot", "field_loopcut")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _frame(frame) -> float | None:
    if frame is None:
        return None
    if isinstance(frame, bool) or not isinstance(frame, (int, float)) or not np.isfinite(frame):
        raise _err("frame must be a number (or left out: from the start)")
    return float(frame)


class FieldCommands:
    if TYPE_CHECKING:  # the Engine these are mixed into
        scene: Any
        _edit: Any
        field: Any

    def _damage_node(self, node: str) -> list[dict]:
        from . import damage as D
        from .model import FieldError

        g = self.scene.graph or {"nodes": {}}
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] != "field_damage":
            raise _err(f"{node!r} is not a Field Damage node; add one after the part (create_node "
                       f"field_damage) and wire the part's field into it")
        try:
            return D.parse(g["nodes"][node]["params"].get("edits", "[]"))
        except FieldError as e:
            raise _err(f"{node!r}: {e}") from None

    def _damaged_field(self, node: str, frame: float | None):
        """The node's field as it is at ``frame`` (with its damage so far)."""
        from ..core import nodegraph as G
        from .model import FieldModel

        try:
            f = G.Graph(self.scene.graph).evaluate(node, frame=-1e12 if frame is None else frame,
                                                   fps=self.scene.settings.fps).get("field")
        except G.GraphError as e:
            raise _err(str(e)) from None
        if not isinstance(f, FieldModel):
            raise _err(f"node {node!r} does not output a field")
        return f

    def _add_edit(self, node: str, edits: list[dict], edit: dict) -> dict:
        from . import damage as D
        from .model import FieldError

        if len(edits) >= D.MAX_EDITS:
            raise _err(f"{node!r} already holds {D.MAX_EDITS} edits; remove some first")
        try:
            clean = D.check_edit(edit, len(edits))
        except FieldError as e:
            raise _err(str(e)) from None
        edits = [*edits, clean]
        self.set_node_param(node, "edits", D.dump(edits))
        return {"node": node, "index": len(edits) - 1, "edits": len(edits), "what": D.summary(clean)}

    def field_shoot(self, node: str, origin: list, direction: list, calibre: float = 0.009, through: bool = True,
                    depth: float = 0.0, frame: float | None = None) -> dict:
        """Shoot a bullet at a part: a round hole ``calibre`` wide (m) where the ray from ``origin`` along
        ``direction`` meets the Field Damage node's field, straight through the first wall it meets
        (``through``) or ``depth`` deep (default 4 calibres) with a round bottom. It appears from ``frame`` on
        (left out: from the start). Answers the entry and exit points; refuses a miss."""
        from . import damage as D
        from .model import FieldError

        edits = self._damage_node(node)
        if isinstance(calibre, bool) or not isinstance(calibre, (int, float)) or not 1e-4 <= calibre <= 1.0:
            raise _err("calibre must be from 0.0001 to 1 m")
        fr = _frame(frame)
        try:
            e = D.bullet(self._damaged_field(node, fr), D._vec(origin, "origin"), D._vec(direction, "direction"),
                         float(calibre), through=bool(through), depth=float(depth))
        except FieldError as err:
            raise _err(str(err)) from None
        entry, exit_ = e.pop("entry"), e.pop("exit")
        if fr is not None:
            e["frame"] = fr
        return {**self._add_edit(node, edits, e), "entry": entry, "exit": exit_}

    def field_cut(self, node: str, points: list, width: float = 0.004, tool: str = "blade",
                  frame: float | None = None) -> dict:
        """Cut a stroke into a part: material within ``width`` / 2 of the line through ``points`` ([[x, y, z],
        ...], at least 2) is taken away with round ends: a blade slash, a chisel or gouge cut, carving.
        ``tool`` names it (blade, chisel, gouge, carve). One undo step."""
        edits = self._damage_node(node)
        if tool not in ("blade", "chisel", "gouge", "carve"):
            raise _err("tool must be blade, chisel, gouge or carve")
        if isinstance(width, bool) or not isinstance(width, (int, float)) or not 1e-4 <= width <= 2.0:
            raise _err("width must be from 0.0001 to 2 m")
        e = {"kind": "cut", "tool": tool, "points": points, "radius": 0.5 * float(width)}
        fr = _frame(frame)
        if fr is not None:
            e["frame"] = fr
        return self._add_edit(node, edits, e)

    def field_dent(self, node: str, at: list, direction: list, radius: float = 0.05, depth: float = 0.01,
                   snap: bool = True, frame: float | None = None) -> dict:
        """Dent a part: push its surface in along ``direction`` (the blow's direction, into the part) by
        ``depth`` over ``radius``, with a small raised lip, as a hammer, a crash or a hit leaves on metal.
        ``snap`` moves ``at`` onto the surface along ``direction`` first. Depth is at most half the radius."""
        from . import damage as D
        from .model import FieldError

        edits = self._damage_node(node)
        fr = _frame(frame)
        try:
            at_, d = np.asarray(D._vec(at, "at")), np.asarray(D._vec(direction, "direction"))
            if np.linalg.norm(d) <= 0:
                raise FieldError("direction must not be zero")
            if snap:
                at_ = D.surface_point(self._damaged_field(node, fr), at_, d, 2.0 * float(radius))
        except (FieldError, TypeError, ValueError) as err:
            raise _err(str(err)) from None
        e = {"kind": "dent", "tool": "impact", "at": at_.tolist(), "direction": d.tolist(), "radius": radius,
             "depth": depth}
        if fr is not None:
            e["frame"] = fr
        return self._add_edit(node, edits, e)

    def field_scorch(self, node: str, at: list, radius: float = 0.05, strength: float = 1.0, tool: str = "torch",
                     frame: float | None = None) -> dict:
        """Burn or soot a patch of a part's surface (no change of shape): meshes made from it carry the
        ``scorch`` face attribute, 0 to 1. ``tool`` is torch or soot."""
        edits = self._damage_node(node)
        if tool not in ("torch", "soot"):
            raise _err("tool must be torch or soot")
        e = {"kind": "scorch", "tool": tool, "at": at, "radius": radius, "strength": strength}
        fr = _frame(frame)
        if fr is not None:
            e["frame"] = fr
        return self._add_edit(node, edits, e)

    def field_damage_list(self, node: str) -> dict:
        """The damage on a Field Damage node, in the order it was done: index, kind, tool, frame and a summary."""
        from . import damage as D

        edits = self._damage_node(node)
        return {"node": node, "edits": [{"index": i, "kind": e["kind"], "tool": e.get("tool", ""),
                                         "frame": e.get("frame"), "what": D.summary(e)} for i, e in enumerate(edits)]}

    def field_damage_remove(self, node: str, index: int | list | None = None) -> dict:
        """Remove damage from a Field Damage node: one index, a list of them, or (left out) all of it. One undo
        step."""
        from . import damage as D

        edits = self._damage_node(node)
        if index is None:
            drop = set(range(len(edits)))
        else:
            idx = index if isinstance(index, list) else [index]
            if not all(isinstance(i, int) and not isinstance(i, bool) for i in idx):
                raise _err("index must be a whole number or a list of them")
            bad = [i for i in idx if not -len(edits) <= i < len(edits)]
            if bad:
                raise _err(f"no edit {bad[0]}; {node!r} holds {len(edits)}")
            drop = {i % len(edits) for i in idx}
        keep = [e for i, e in enumerate(edits) if i not in drop]
        self.set_node_param(node, "edits", D.dump(keep))
        return {"node": node, "removed": len(edits) - len(keep), "edits": len(keep)}

    def _melt_node(self, node: str) -> list:
        import json

        g = self.scene.graph or {"nodes": {}}
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] != "field_melt":
            raise _err(f"{node!r} is not a Field Melt node; add one after the part (create_node field_melt) and "
                       "wire the part's field into it")
        try:
            return json.loads(g["nodes"][node]["params"].get("heat", "[]") or "[]")
        except json.JSONDecodeError as e:
            raise _err(f"{node!r}: heat is not valid JSON: {e}") from None

    def field_torch(self, node: str, at: list, direction: list, power: float = 3000.0, radius: float = 0.006,
                    start: float = 0.0, end: float | None = None) -> dict:
        """Point a torch at a part on a Field Melt node: ``power`` watts reach the surface in a spot of ``radius``
        (m) along the line from ``at`` along ``direction``, from ``start`` to ``end`` seconds (left out: to the
        end of the shot). The part melts at the speed its material allows and the metal leaves as liquid drops of
        the same mass. One undo step."""
        import json

        from . import melt as M
        from .model import FieldError

        heat = self._melt_node(node)
        h = {"kind": "torch", "at": at, "direction": direction, "power": power, "radius": radius, "start": start}
        if end is not None:
            h["end"] = end
        try:
            M.parse_heat(json.dumps([h]))
        except (FieldError, TypeError) as e:
            raise _err(str(e)) from None
        heat = [*heat, h]
        self.set_node_param(node, "heat", json.dumps(heat))
        return {"node": node, "index": len(heat) - 1, "sources": len(heat)}

    def field_jet(self, node: str, at: list, direction: list, speed: float = 20.0, radius: float = 0.006,
                  start: float = 0.0, end: float | None = None, at_end: list | None = None) -> dict:
        """Aim a water jet at a part on a Field Erode node: ``speed`` m/s from a nozzle at ``at`` along
        ``direction``, a spot of ``radius`` (m), from ``start`` to ``end`` seconds; with ``at_end`` the nozzle
        sweeps in a line from at to at_end over that time and cuts a groove that follows it. One undo step."""
        import json

        from . import melt as M
        from .model import FieldError

        g = self.scene.graph or {"nodes": {}}
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] != "field_erode":
            raise _err(f"{node!r} is not a Field Erode node; add one after the part (create_node field_erode) "
                       "and wire the part's field into it")
        jets = json.loads(g["nodes"][node]["params"].get("jets", "[]") or "[]")
        j = {"at": at, "direction": direction, "speed": speed, "radius": radius, "start": start}
        if end is not None:
            j["end"] = end
        if at_end is not None:
            if end is None:
                raise _err("a sweeping jet (at_end) needs an end time")
            j["at_end"] = at_end
        try:
            M.parse_jets(json.dumps([j]))
        except (FieldError, TypeError) as e:
            raise _err(str(e)) from None
        jets = [*jets, j]
        self.set_node_param(node, "jets", json.dumps(jets))
        return {"node": node, "index": len(jets) - 1, "jets": len(jets)}

    def field_acid(self, node: str, at: list | None = None, direction: list | None = None, radius: float = 0.01,
                   strength: float = 1.0, start: float = 0.0, end: float | None = None, at_end: list | None = None,
                   level: float | None = None, lo: list | None = None, hi: list | None = None) -> dict:
        """Put acid on a part on a Field Erode node. Sprayed: from ``at`` along ``direction`` in a spot of
        ``radius`` (m), sweeping to ``at_end`` by ``end`` if given. A bath: give ``level`` (z, m) instead, and
        everything below it (inside ``lo``..``hi`` if given) dissolves. ``strength`` 0..1 (1 = strong acid), from
        ``start`` to ``end`` seconds. The part's material sets the speed (aluminium and steel fast, concrete
        slower, granite and titanium barely, glass and wood not at all). One undo step."""
        import json

        from . import melt as M
        from .model import FieldError

        jets = self._erode_node(node)
        if level is not None:
            if at is not None or at_end is not None:
                raise _err("give either level (a bath) or at and direction (a spray), not both")
            j = {"kind": "acid_bath", "level": level, "strength": strength, "start": start}
            if lo is not None:
                j["lo"] = lo
            if hi is not None:
                j["hi"] = hi
        else:
            if at is None or direction is None:
                raise _err("a spray needs at and direction (or give level for a bath)")
            j = {"kind": "acid", "at": at, "direction": direction, "radius": radius, "strength": strength,
                 "start": start}
            if at_end is not None:
                if end is None:
                    raise _err("a sweeping spray (at_end) needs an end time")
                j["at_end"] = at_end
        if end is not None:
            j["end"] = end
        try:
            M.parse_jets(json.dumps([j]))
        except (FieldError, TypeError) as e:
            raise _err(str(e)) from None
        jets = [*jets, j]
        self.set_node_param(node, "jets", json.dumps(jets))
        return {"node": node, "index": len(jets) - 1, "sources": len(jets)}

    def _erode_node(self, node: str) -> list:
        import json

        g = self.scene.graph or {"nodes": {}}
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] != "field_erode":
            raise _err(f"{node!r} is not a Field Erode node; add one after the part (create_node field_erode) "
                       "and wire the part's field into it")
        try:
            return json.loads(g["nodes"][node]["params"].get("jets", "[]") or "[]")
        except json.JSONDecodeError as e:
            raise _err(f"{node!r}: jets is not valid JSON: {e}") from None

    def field_pour(self, node: str, seconds: float = 5.0, spacing: float = 0.004, density: float = 7000.0,
                   viscosity: float = 0.05, name: str | None = None) -> dict:
        """Pour what a Field Melt node melts into the liquid solver: its drops up to ``seconds`` become a Liquid
        From Points node (particles ``spacing`` m apart, liquid ``density`` kg/m^3), each entering at the time it
        melted with the same mass. The scene needs a tank (the liquid's floor and walls) and no other water.
        One undo step."""
        from ..core import nodegraph as G

        self._melt_node(node)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= 600:
            raise _err("seconds must be above 0 and at most 600")
        if self.scene.tank is None:
            raise _err("the liquid needs a tank to land in (set_tank first)")
        if self.scene.liquid_bodies:
            raise _err(f"the scene already has a liquid ({self.scene.liquid_bodies[0].name!r}); melted metal does not mix with it")

        def change(g: G.Graph):
            g.set_param(node, "liquid_until", float(seconds))
            out = name or g.unique_id(f"{node}_liquid")
            g.add_node("liquid_points", out, {"cell": 2 * spacing, "density": density, "viscosity": viscosity})
            g.connect(node, "drops", out, "geometry")
            g.connect(out, "objects", self._ensure_solver(g, "liquid"), "objects")
            return out

        made = self._edit(f"pour {node}", change)
        f = next((x for x in self.scene.liquid_bodies if x.name == made), None)
        rows = len(f.drops) if f is not None else 0
        kg = float(sum(r[4] for r in f.drops)) if f is not None else 0.0
        return {"node": made, "drops": rows, "liquid_kg": kg}

    def field_heat_from_sim(self, node: str, seconds: float = 2.0, every: float = 0.5, write: bool = True) -> dict:
        """Simulate the shot (a private copy; the scene does not move) for ``seconds`` and use the gas solver's
        heat (fire, hot smoke) next to a Field Melt node's part as its heat: the gas temperature around the part,
        averaged over each ``every`` seconds, heats every surface it touches by convection and the flame's
        radiation, and the part melts where that is enough. ``write`` adds the heat to the node (one undo step);
        off, it only reports it."""
        import json

        from ..core import nodegraph as G
        from ..core.simulation import Simulation
        from . import melt as M

        heat = self._melt_node(node)
        for v, what, top in ((seconds, "seconds", 60), (every, "every", 60)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= top:
                raise _err(f"{what} must be above 0 and at most {top}")
        if not self.scene.gas_domains:
            raise _err("the scene has no gas domain (fire or smoke) to take heat from")
        try:
            f = G.Graph(self.scene.graph).evaluate(node, fps=self.scene.settings.fps)["field"]
        except G.GraphError as e:
            raise _err(str(e)) from None
        scene = type(self.scene).from_dict(self.scene.to_dict())
        sim = Simulation(scene)
        gas = sim.solvers["gas"]
        fps = float(scene.settings.fps)
        frames = max(1, int(round(seconds * fps)))
        per = max(1, int(round(every * fps)))
        lo, hi = (np.asarray(b, np.float64) for b in f.bounds())
        entries, hottest = [], 0.0
        acc: dict = {}
        for fr in range(1, frames + 1):
            sim.step()
            g = getattr(gas.gas, "cg", gas.gas.grid)
            if g.n_active and "temperature" in gas.gas.channels:
                dx = float(g.dx)
                ijk = g.voxel_coords()
                c = g.origin + (ijk + 0.5) * dx
                near = np.all((c > lo - 2 * dx) & (c < hi + 2 * dx), axis=1)
                t = g.values("temperature")
                keep = near & (t > 1.0)
                for key, val in zip(map(tuple, ijk[keep].tolist()), t[keep].tolist(), strict=True):
                    acc[key] = acc.get(key, 0.0) + val
                origin = tuple(float(v) for v in g.origin)
            if fr % per == 0 or fr == frames:
                n = fr - (len(entries) * per)
                if acc:
                    keys = np.asarray(list(acc), np.int64)
                    temp = np.asarray(list(acc.values())) / n
                    hottest = max(hottest, float(temp.max()))
                    amb = float(gas.gas.s.ambient)
                    gh = M.GasHeat(origin, dx, keys, temp, amb)
                    entries.append(M.gas_heat_entry(gh, (fr - n) / fps, fr / fps))
                else:
                    entries.append(None)
                acc = {}
        entries = [e for e in entries if e is not None]
        size = len(json.dumps([*heat, *entries]))
        if write and entries and size > HEAT_TEXT_MAX:
            raise _err(f"the fire's heat is {size:,} characters, over the Heat parameter's {HEAT_TEXT_MAX:,}: use a "
                       "longer every (fewer windows), fewer seconds or a coarser gas domain")
        if write and entries:
            self.set_node_param(node, "heat", json.dumps([*heat, *entries]))
        return {"node": node, "windows": len(entries), "hottest_k": hottest + float(gas.gas.s.ambient) if entries else 0.0,
                "voxels": int(sum(len(e["temperature"]) for e in entries)), "written": bool(write and entries)}

    def field_grow(self, node: str, kind: str, start: float = 0.0, end: float | None = None,
                   time_scale: float = 1.0, rate: float | None = None, wind: list | None = None,
                   water: float | None = None, material: str | None = None, seeds: list | None = None,
                   count: int | None = None, seed: int = 0, corrosivity: str | None = None) -> dict:
        """Grow something on a part through a Field Grow node: ``kind`` rust (steel and iron only), ice (below
        freezing, carried by ``wind`` m/s with ``water`` kg/m^3 of spray or rain), frost (a part colder than the
        air's frost point), moss (damp wood and stone) or crystals (``material`` salt or quartz, from ``seeds``
        points, ``count`` scattered with ``seed``, or else the points wired into the node's seeds input). Rust:
        ``corrosivity`` C1 to CX overrides the node's. From ``start`` to ``end`` seconds; ``time_scale`` world
        seconds pass per second of the shot (3.15e7 = a year a second, for rust and moss); ``rate`` m/s sets the
        speed by hand. One undo step."""
        import json

        from . import grow as G
        from .model import FieldError

        g = self.scene.graph or {"nodes": {}}
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] != "field_grow":
            raise _err(f"{node!r} is not a Field Grow node; add one after the part (create_node field_grow) and "
                       "wire the part's field into it")
        try:
            have = json.loads(g["nodes"][node]["params"].get("growth", "[]") or "[]")
        except json.JSONDecodeError as e:
            raise _err(f"{node!r}: growth is not valid JSON: {e}") from None
        e = {"kind": kind, "start": start, "time_scale": time_scale}
        for k, v in (("end", end), ("rate", rate), ("wind", wind), ("water", water), ("material", material),
                     ("seeds", seeds), ("count", count), ("corrosivity", corrosivity)):
            if v is not None:
                e[k] = v
        if kind == "crystals":
            e["seed"] = seed
        e["name"] = f"{kind}{len(have)}"
        try:  # crystals with no seeds of their own take the node's wired points (checked when it cooks)
            G.parse_growth(json.dumps([*have, e]), seeds=np.zeros((1, 3)))
        except (FieldError, TypeError, ValueError) as x:
            raise _err(str(x)) from None
        have = [*have, e]
        self.set_node_param(node, "growth", json.dumps(have))
        return {"node": node, "index": len(have) - 1, "growths": len(have)}

    def field_melt_report(self, node: str, frame: float = 0.0) -> dict:
        """How much a Field Melt node has melted by ``frame``: liquid mass (kg), drops, band tiles and memory."""
        from ..core import nodegraph as G

        self._melt_node(node)
        try:
            out = G.Graph(self.scene.graph).evaluate(node, frame=float(frame), fps=self.scene.settings.fps)
        except G.GraphError as e:
            raise _err(str(e)) from None
        drops = out["drops"]
        m = drops.attrib("point", "mass") if drops.count("point") else np.zeros(0)
        from .core.band import STORES

        f = out["field"]
        sid = f.recipe().nodes[f.root].get("band") if f.recipe().nodes[f.root]["kind"] == "band" else None
        st = STORES.get(sid) if sid else None
        return {"node": node, "frame": float(frame), "melted_kg": float(m.sum()), "drops": len(m),
                "band_tiles": len(st.tiles) if st else 0, "band_bytes": st.nbytes() if st else 0}

    def field_damage_from_sim(self, node: str, seconds: float = 2.0, write: bool = True) -> dict:
        """Simulate the shot (a private copy; the scene does not move) for ``seconds`` and keep what it did to the
        parts of a Field Damage node's field that went to simulation with field_to_physical (a breakable named
        after each part, with or without a prefix): dents where they were hit (metals, and wood crushed), holes
        where a bullet (a body under 3 cm, over 80 m/s) hit, scorch where a piece burned, each from the frame
        it happened. ``write`` adds them to the node (one undo step); off, it only reports them."""
        from . import damage as D
        from .sim_damage import damage_from_sim

        edits = self._damage_node(node)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= 60:
            raise _err("seconds must be above 0 and at most 60")
        base = self._damaged_field(node, None)
        names = [b.name for b in self.scene.breakables]
        parts, missing = {}, []
        for part in sorted(base.tags):
            hit = [n for n in names if n == part or n.endswith("_" + part)]
            if len(hit) == 1:
                parts[hit[0]] = part
            else:
                missing.append(part)
        if not parts:
            raise _err(f"no breakable in the scene comes from {node!r}'s parts ({', '.join(sorted(base.tags)) or 'none'})"
                       "; run field_to_physical on the part first")
        try:
            got = damage_from_sim(self.scene, parts, float(seconds), field_of=lambda _p: base)
        except (ValueError, KeyError) as e:
            raise _err(str(e)) from None
        new = []
        for part in sorted(got.edits):
            for e in got.edits[part]:
                try:
                    new.append(D.check_edit(e, len(edits) + len(new)))
                except Exception as err:  # noqa: BLE001 - a degenerate hit is reported, not fatal
                    got.skipped.append(f"{part}: {err}")
        if len(edits) + len(new) > D.MAX_EDITS:
            raise _err(f"{len(new)} new edits would pass {D.MAX_EDITS} on {node!r}; remove some first")
        if write and new:
            self.set_node_param(node, "edits", D.dump([*edits, *new]))
        kinds = {k: sum(1 for e in new if e["kind"] == k) for k in D.KINDS}
        return {"node": node, "written": bool(write and new), "parts": sorted(set(parts.values())),
                "not_simulated": missing, "hits": got.hits, "dents": kinds["dent"], "holes": kinds["cut"],
                "scorch": kinds["scorch"], "edits": len(edits) + (len(new) if write else 0),
                "notes": got.skipped[:20]}


    def field_harden_from_sim(self, node: str | None = None, seconds: float = 5.0, write: bool = True) -> dict:
        """Simulate the shot (a private copy; the scene does not move) for ``seconds`` and keep the liquid that
        froze: the liquid must harden (a Liquid or Liquid From Points with Hardens as set and a Temperature).
        Every particle that set, with its mass and the time it set, goes into a Field From Liquid node (``node``,
        made after the liquid when left out), which turns them into a solid part frame by frame. One undo step."""
        import json

        from ..core import nodegraph as G
        from ..core.simulation import Simulation

        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= 600:
            raise _err("seconds must be above 0 and at most 600")
        liquid = next((b for b in self.scene.liquid_bodies if b.hot), None)
        if liquid is None:
            raise _err("no liquid in the scene hardens: set Hardens as and a Temperature on the liquid first")
        if node is not None:
            g = self.scene.graph
            if node not in g["nodes"] or g["nodes"][node]["type"] != "field_harden":
                raise _err(f"{node!r} is not a Field From Liquid node (create_node field_harden)")
        scene = type(self.scene).from_dict(self.scene.to_dict())
        sim = Simulation(scene)
        fps = float(scene.settings.fps)
        for _ in range(max(1, int(round(seconds * fps)))):
            sim.step()
        h = sim.solvers["liquid"].hardening()
        done = np.isfinite(h.set)
        rows = [[*(round(float(v), 6) for v in p), float(h.mass), round(float(t), 4)]
                for p, t in zip(h.x[done], h.set[done], strict=True)]
        text = json.dumps(rows)
        stats = {"frozen": int(done.sum()), "liquid": int((~done).sum()), "frozen_kg": float(done.sum() * h.mass),
                 "liquid_kg": float((~done).sum() * h.mass),
                 "mean_temperature_k": float(h.temperature.mean()) if len(h.x) else 0.0}
        if not write or not rows:
            return {"node": node, "written": False, **stats}
        if len(text) > HARDEN_TEXT_MAX:
            raise _err(f"the frozen liquid is {len(text):,} characters, over {HARDEN_TEXT_MAX:,}: use a bigger "
                       "cell or fewer seconds")
        material = liquid.material

        def change(g: G.Graph):
            out = node or g.unique_id(f"{liquid.name}_solid")
            if node is None:
                g.add_node("field_harden", out, {"material": material})
            g.set_param(out, "points", text)
            return out

        made = self._edit(f"harden {liquid.name}", change)
        return {"node": made, "written": True, **stats}


    def field_collider(self, node: str, name: str = "", part: str = "", cell: float = 0.0, thickness: float = 0.002,
                       friction: float = 0.5, temperature: float = 0.0, position=(0.0, 0.0, 0.0)) -> dict:
        """Make a field part a collider for liquid, smoke and cloth (docs/FIELD_MODELING.md, FS4): they read its
        distance field directly, with no mesh in between, and see its damage and melting on the next frame.
        ``part`` picks one Field Material part (empty: the whole field); ``cell`` the sampling cell in metres (0:
        the longest side / 256); ``thickness`` a contact skin; ``temperature`` (K, 0 = off) makes it a mould that
        takes heat from liquid touching it. ``position`` moves the field's own frame. Adds a Field Collider object
        named ``name`` (default: the node's name and "_collider"). One undo step."""
        from ..scene.scene import FieldCollider
        from .model import FieldError
        from .physical import part_field

        g = self.scene.graph or {"nodes": {}}
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        for k, v, lo, hi in (("cell", cell, 0.0, 1.0), ("thickness", thickness, 0.0, 0.5), ("friction", friction, 0.0, 2.0),
                             ("temperature", temperature, 0.0, 6000.0)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise _err(f"{k} must be a number from {lo:g} to {hi:g}")
        try:
            pos = tuple(float(x) for x in position)
        except (TypeError, ValueError):
            raise _err("position must be [x, y, z]") from None
        if len(pos) != 3 or not np.all(np.isfinite(pos)):
            raise _err("position must be [x, y, z]")
        f = self._damaged_field(node, 0.0)
        if part:
            try:
                f = part_field(f, part)
            except FieldError as e:
                raise _err(str(e)) from None
        lo, hi = f.bounds()
        size = float(np.max(hi - lo))
        if not np.isfinite(size) or size <= 0:
            raise _err(f"node {node!r} has an empty or endless field: nothing to collide with")
        from ..solvers.field_collider import MAX_VOXELS, RESOLUTION
        from ..unified.bricks import BRICK

        c = float(cell) or size / RESOLUTION
        a, b, d = (hi - lo) / c
        if 2 * (a * b + b * d + d * a) * 2 * BRICK > MAX_VOXELS:  # two bricks deep all over a box as large as the part
            raise _err(f"cell {c:.4g} m is too fine for a part {size:.3g} m across; give a coarser cell")
        name = name or f"{node}_collider"
        if name in self.scene.object_names():
            raise _err(f"an object is already called {name!r}; give another name")
        self._checkpoint(f"field collider {name}")
        self.scene.add(FieldCollider(name, node, part=part, cell=float(cell), thickness=float(thickness),
                                     friction=float(friction), temperature=float(temperature), position=pos))
        self._invalidate()
        return {"name": name, "node": node, "part": part, "cell": c,
                "bounds": [lo.tolist(), hi.tolist()]}


class FieldGestureCommands:
    """Modeling gestures (F4): the viewport's Pull, Bevel, Slot and Loop Cut tools, and agents, aim a ray at
    the field ``node`` shows (the displayed node, usually) and change ordinary graph nodes. One undo step each."""

    def _gesture_field(self, node: str, frame: float):
        f = self.field(node, frame=float(frame))
        if f is None:
            raise _err(f"node {node!r} does not output a field (or cannot cook)")
        return f

    def _ray(self, origin, direction):
        from . import damage as D
        from .model import FieldError

        try:
            o, d = np.asarray(D._vec(origin, "origin")), np.asarray(D._vec(direction, "direction"))
        except (FieldError, TypeError, ValueError) as e:
            raise _err(str(e)) from None
        if not np.linalg.norm(d) > 0:
            raise _err("direction must not be zero")
        return o, d

    def _set_params(self, label: str, node: str, values: dict) -> None:
        def change(g):
            for k, v in values.items():
                g.set_param(node, k, v)

        self._edit(label, change)

    def field_pull(self, node: str, origin: list, direction: list, distance: float, frame: float = 0.0) -> dict:
        """Pull the face where the ray from ``origin`` along ``direction`` meets ``node``'s field out by
        ``distance`` metres (negative pushes it in). The shape node that made that face is resized and its
        opposite face stays put; on a cutter the cut gets smaller. Answers the shape node, the face and its new
        parameters."""
        from . import gestures as GS
        from .model import FieldError

        if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not abs(distance) <= 100:
            raise _err("distance must be a number of meters, at most 100 either way")
        try:
            shape, values, face = GS.pull(self._gesture_field(node, frame), self.scene.graph,
                                          *self._ray(origin, direction), float(distance))
        except FieldError as e:
            raise _err(str(e)) from None
        self._set_params(f"pull {shape} {face}", shape, values)
        return {"node": shape, "face": face, "params": values}

    def field_bevel(self, node: str, origin: list, direction: list, radius: float, mode: str = "round",
                    frame: float = 0.0) -> dict:
        """Round (``mode`` round), chamfer or smooth the edge where the ray meets ``node``'s field, ``radius``
        metres. A seam between two shapes sets the Field Boolean that joins them; an edge of one box or
        cylinder sets its corner or rim radius, or with ``mode`` chamfer chamfers just that edge (a Field Edge
        Bevel, as field_bevel_edge: a box's own corners only round). Answers the node changed and what was
        bevelled."""
        from . import gestures as GS
        from .model import FieldError

        if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not 0 < radius <= 1.0:
            raise _err("radius must be from 0 to 1 m")
        try:
            target, values, what = GS.bevel(self._gesture_field(node, frame), self.scene.graph,
                                            *self._ray(origin, direction), float(radius), mode)
        except GS.EdgeOnly:
            out = self.field_bevel_edge(node, origin, direction, float(radius), mode, frame)
            return {"node": out["node"], "bevelled": "one edge (chamfer)", "params": {}, "index": out["index"]}
        except FieldError as e:
            raise _err(str(e)) from None
        self._set_params(f"bevel {what}", target, values)
        return {"node": target, "bevelled": what, "params": values}

    def field_slot(self, node: str, start_origin: list, start_direction: list, end_origin: list,
                   end_direction: list, width: float = 0.01, depth: float = 0.01, frame: float = 0.0) -> dict:
        """Cut a slot ``width`` wide and ``depth`` deep along the surface of ``node``'s field, from where the
        start ray meets it to where the end ray does, round-ended and round-bottomed: a new Field Box cutter, taken away by ``node`` itself
        if it is a subtracting Field Boolean, otherwise by a new one placed after ``node`` (wires and the
        display flag move to it). Answers the cutter and the boolean."""
        from . import gestures as GS
        from .model import FieldError

        for v, name in ((width, "width"), (depth, "depth")):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 2.0:
                raise _err(f"{name} must be from 0 to 2 m")
        try:
            cap = GS.slot(self._gesture_field(node, frame), self._ray(start_origin, start_direction),
                          self._ray(end_origin, end_direction), float(width), float(depth))
        except FieldError as e:
            raise _err(str(e)) from None
        got: dict = {}

        def change(g):
            cutter = g.add_node("field_box", g.unique_id(f"{node}_slot", numbered=True), cap)
            n = g.nodes[node]
            if n["type"] == "field_boolean" and n["params"].get("mode") == "subtract":
                g.connect(cutter, "field", node, "b")
                got.update(cutter=cutter, boolean=node)
                return
            b = g.add_node("field_boolean", g.unique_id(f"{node}_cut", numbered=True), {"mode": "subtract"})
            _insert_after(g, node, b, "a")
            g.connect(cutter, "field", b, "b")
            got.update(cutter=cutter, boolean=b)

        self._edit(f"slot in {node}", change)
        return {**got, "params": cap}

    def field_loopcut(self, node: str, origin: list, direction: list, stroke: list, frame: float = 0.0) -> dict:
        """Split the Field Box under the ray in two where the ray meets it, square to the box along
        ``stroke`` (the direction [x, y, z] the cut line is drawn along the face), so each half can be pulled on its own: the box
        keeps one half, a new box beside it takes the other, joined by a new union. Needs a sharp box."""
        from . import gestures as GS
        from .model import FieldError

        try:
            sd = self._ray(origin, stroke)[1]
            shape, one, two = GS.loopcut(self._gesture_field(node, frame), self.scene.graph,
                                         *self._ray(origin, direction), sd)
        except FieldError as e:
            raise _err(str(e)) from None
        got: dict = {}

        def change(g):
            other = g.add_node("field_box", g.unique_id(f"{shape}_part", numbered=True), two)
            for k, v in one.items():
                g.set_param(shape, k, v)
            u = g.add_node("field_boolean", g.unique_id(f"{shape}_join", numbered=True), {"mode": "union"})
            _insert_after(g, shape, u, "a")
            g.connect(other, "field", u, "b")
            got.update(node=shape, new=other, union=u)

        self._edit(f"loop cut {shape}", change)
        return got


    def field_shapes(self, node: str, frame: float = 0.0) -> dict:
        """The Shapes list of a field node: every shape node that went into it, in order, each with its node
        type, whether it adds material or cuts it, and the Field Boolean (and input) it is wired into."""
        from . import shapes as SH

        return {"node": node, "shapes": SH.rows(self._gesture_field(node, frame), self.scene.graph)}

    def field_reorder(self, boolean: str, order: list) -> dict:
        """Put the fields wired into a Field Boolean's B input in ``order`` (their node names, each once): each
        is combined in turn, so the order decides which cutter owns a face where two overlap. One undo step."""
        from . import shapes as SH
        from .model import FieldError

        try:
            SH.reorder(self.scene.graph, boolean, list(order))
        except FieldError as e:
            raise _err(str(e)) from None

        def change(g):
            g.data["links"][:] = SH.reorder(g.data, boolean, list(order))

        self._edit(f"reorder {boolean}", change)
        return {"boolean": boolean, "order": list(order)}


    def field_draw_cut(self, node: str, origin: list, direction: list, shape: str, points: list, depth: float,
                       mode: str = "cut", sides: int = 6, grid: float = 0.0, corner_radius: float = 0.0,
                       inset_width: float = 0.0015, frame: float = 0.0, style: dict | None = None,
                       through: bool = False) -> dict:
        """Draw a shape on a face of ``node``'s field and use it, as BoxCutter does. The ray from ``origin``
        along ``direction`` picks the face (the drawing plane, lined up with the shape that made it); ``points``
        are world points on it (box: two corners; circle, ngon: centre then rim; lasso: the path), snapped to
        ``grid`` metres. ``mode``: cut (a pocket ``depth`` deep), join (a boss ``depth`` high), slice (cut, and
        keep the cut piece as its own node), inset (a panel line ``inset_width`` wide along the outline),
        make (a new part standing ``depth`` on the face, wired to nothing). ``style`` finishes the cutter, in
        metres and degrees: corner and corner_style (round or flat), cap and cap_style (a bevel round the floor),
        wall (keep only a wall that thick), copies (line with step, ring with ring_at) and count, mirror (x, y, xy)
        with mirror_at, turn. ``through`` cuts right through the part. One undo step. Answers the new nodes and the
        outline's size on the face."""
        from . import gestures as GS
        from . import live_cut as LC
        from .model import FieldError

        for v, name, zero_ok, hi in ((depth, "depth", False, 100.0), (grid, "grid", True, 10.0),
                                     (corner_radius, "corner_radius", True, 1.0),
                                     (inset_width, "inset_width", False, 1.0)):
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and (0 <= v if zero_ok else 0 < v) and v <= hi
            if not ok:
                raise _err(f"{name} must be a number of meters, {'0' if zero_ok else 'above 0'} to {hi}")
        if not isinstance(points, list):
            raise _err("points must be a list of [x, y, z] world points")
        try:
            f = self._gesture_field(node, frame)
            o, d = self._ray(origin, direction)
            got = GS.draw_cut(f, self.scene.graph, o, d, shape, points, float(depth), mode,
                              int(sides), float(grid), float(corner_radius))
            style = style or {}
            bad = sorted(set(style) - set(LC.STYLE))
            if bad:
                raise FieldError(f"unknown style {', '.join(bad)}; one of {', '.join(LC.STYLE)}")
            cut = LC.LiveCut.drawn(node, got, None, float(inset_width))
            cut.p.update({k: v for k, v in style.items() if k != "turn"})
            cut.p["turn"] += float(style.get("turn", 0.0))
            if through:
                cut.through(f)
        except (FieldError, TypeError, ValueError) as e:
            raise _err(str(e)) from None
        out: dict = {}
        self._edit(f"{mode} {got['params']['shape']} on {node}", lambda g: out.update(cut.put(g)))
        return {**out, "face": got["face"], "width": got["width"], "height": got["height"], "depth": cut.depth}

    def field_cut_open(self, cutter: str = "") -> dict:
        """What a drawn cutter is now: its mode, depth, outline and style (see field_draw_cut), in the numbers
        field_cut_edit takes. Empty: the last cutter put into the shown part."""
        from .model import FieldError

        try:
            cut = self._live_cut(cutter)
        except FieldError as e:
            raise _err(str(e)) from None
        return {"cutter": cut.cutter, "node": cut.node, "mode": cut.mode, "depth": cut.depth,
                "width": cut.p["size"][0], "height": cut.p["size"][1], "params": cut.p}

    def field_cut_edit(self, cutter: str, depth: float | None = None, mode: str | None = None,
                       style: dict | None = None, move: list | None = None, top: float | None = None) -> dict:
        """Change a drawn cutter in place: its ``depth``, ``mode`` (cut and join swap), ``style`` (as field_draw_cut)
        and ``move`` [x, y] metres over the face, or [x, y, z] to raise it off the face too. ``top``: how far a cut
        reaches above the face, to take away what stands there. One undo step."""
        from . import live_cut as LC
        from .model import FieldError

        out: dict = {}
        try:
            cut = self._live_cut(cutter)
            bad = sorted(set(style or {}) - set(LC.STYLE) - {"size", *LC.OUTLINE})
            if bad:
                raise FieldError(f"unknown style {', '.join(bad)}; one of {', '.join(LC.STYLE)}")
            if mode is not None:
                cut._mode(mode)
            if depth is not None:
                if not 0 < float(depth) <= 100:
                    raise FieldError("depth must be from 0 to 100 m")
                cut.depth = float(depth)
            if move is not None:
                cut.grab("move")
                cut.drag(0.0, (float(move[0]), float(move[1])))
                if len(move) > 2:
                    cut.grab("raise")
                    cut.drag(float(move[2]), (0.0, 0.0))
            if top is not None:
                if not 0 <= float(top) <= 100:
                    raise FieldError("top must be from 0 to 100 m")
                cut.lift = max(float(top), cut.low)
            cut.p.update(style or {})
            self._edit(f"edit the cutter {cut.cutter}", lambda g: out.update(cut.put(g)))
        except (FieldError, TypeError, ValueError, IndexError) as e:
            raise _err(str(e)) from None
        return {**out, "depth": cut.depth, "mode": cut.mode}

    def field_cut_live(self, node: str, params: dict, mode: str, depth: float, inset_width: float = 0.0015) -> dict:
        """Put a finished live cutter into ``node``: ``params`` are its Field Outline's (what the live cutter in the
        view shows). field_draw_cut is the one to call by hand. One undo step."""
        from . import live_cut as LC

        if mode not in LC.MODES:
            raise _err(f"mode must be one of {', '.join(LC.MODES)}")
        if node not in (self.scene.graph or {"nodes": {}})["nodes"]:
            raise _err(f"no node {node!r}: the part this cutter was drawn on is gone")
        out: dict = {}
        self._edit(f"{mode} on {node}", lambda g: out.update(LC.insert(g, node, dict(params), mode, float(depth),
                                                                       float(inset_width))))
        return out

    def _live_cut(self, cutter: str = ""):
        """The LiveCut of an existing cutter (empty: the last one in the shown part)."""
        from . import live_cut as LC
        from .model import FieldError

        g = self.scene.graph or {"nodes": {}, "links": []}
        name = cutter or LC.last_cutter(g)
        if not name:
            raise FieldError("no drawn cutter in the shown part")
        extent = 0.0
        user = LC._use(g, name)[0] if name in g["nodes"] else name
        part = next((lk["from"] for lk in g["links"] if lk["to"] == user and lk["in"] in ("a", "field")), None)
        if part is not None:
            lo, hi = self._gesture_field(part, 0.0).bounds()
            extent = float(np.max(np.asarray(hi) - np.asarray(lo)))
        return LC.LiveCut.opened(g, name, extent)


    def field_plugs(self) -> dict:
        """The plug library: detail parts (vents, panels, handles) for field_plug. Bolts and their holes: parts_bolt."""
        from .gestures import PLUGS

        return {"plugs": {k: v["help"] for k, v in PLUGS.items()}}

    def field_plug(self, node: str, origin: list, direction: list, plug: str, size: float = 0.05, spin: float = 0.0,
                   grid: float = 0.0, frame: float = 0.0) -> dict:
        """Drop a plug (see field_plugs) on the face of ``node``'s field under the ray: ``size`` metres across,
        turned ``spin`` degrees about the face normal, snapped to ``grid``. Its parts become ordinary field nodes
        joined to or cut from the part after ``node`` (wires and display move along). One undo step."""
        from . import gestures as GS
        from .model import FieldError

        for v, name in ((size, "size"), (spin, "spin"), (grid, "grid")):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise _err(f"{name} must be a number")
        try:
            got = GS.plug_parts(self._gesture_field(node, frame), self.scene.graph, *self._ray(origin, direction),
                                plug, float(size), float(spin), float(max(grid, 0.0)))
        except FieldError as e:
            raise _err(str(e)) from None
        out: dict = {"parts": []}

        def change(g):
            adds = [(t, p) for t, op, p in got["parts"] if op == "add"]
            cuts = [(t, p) for t, op, p in got["parts"] if op == "cut"]
            last = node
            for ops, mode in ((adds, "union"), (cuts, "subtract")):
                if not ops:
                    continue
                b = g.add_node("field_boolean", g.unique_id(f"{node}_{plug}", numbered=True), {"mode": mode})
                _insert_after(g, last, b, "a")
                for t, p in ops:
                    part = g.add_node(t, g.unique_id(f"{node}_{plug}_part", numbered=True), p)
                    g.connect(part, "field", b, "b")
                    out["parts"].append(part)
                out.setdefault("booleans", []).append(b)
                last = b

        self._edit(f"plug {plug} on {node}", change)
        return {**out, "face": got["face"], "at": [float(v) for v in got["at"]]}

    def field_repeat(self, node: str, kind: str, axis: str = "x", count: int = 4, step: list | None = None) -> dict:
        """Mirror, array or radially repeat what ``node`` makes, as the viewport tools do: inserts a Field
        Mirror (``axis``), Field Array (``count`` copies ``step`` apart) or Field Radial Array (``count`` round
        ``axis``) right after it; wires and display move along. One undo step."""
        types = {"mirror": "field_mirror", "array": "field_array", "radial": "field_radial"}
        if kind not in types:
            raise _err("kind must be mirror, array or radial")
        params = {"mirror": {"axis": axis}, "radial": {"axis": axis, "count": count},
                  "array": {"count": count, **({"step": step} if step is not None else {})}}[kind]
        out = {}

        def change(g):
            n = g.add_node(types[kind], g.unique_id(f"{node}_{kind}", numbered=True), params)
            _insert_after(g, node, n, "field")
            out["node"] = n

        self._edit(f"{kind} {node}", change)
        return {**out, "kind": kind}


    def field_bevel_edge(self, node: str, origin: list, direction: list, radius: float, mode: str = "round",
                         frame: float = 0.0) -> dict:
        """Round or chamfer just the one straight edge where the ray meets ``node``'s field (every other edge
        stays sharp), ``radius`` metres. Added to ``node`` if it is a Field Edge Bevel node, otherwise to a new
        one placed after ``node`` (wires and display move along). An edge between box faces or cylinder caps
        follows them when the shapes change later. One undo step."""
        import json

        from . import gestures as GS
        from .model import FieldError

        if isinstance(radius, bool) or not isinstance(radius, (int, float)):
            raise _err("radius must be a number of meters")
        try:
            ed = GS.edge_bevel(self._gesture_field(node, frame), *self._ray(origin, direction), float(radius), mode)
        except FieldError as e:
            raise _err(str(e)) from None
        info = {"length": ed.pop("length"), "follows": ed.pop("follows")}
        out = {}

        def change(g):
            n = g.nodes[node]
            if n["type"] == "field_edge_bevel":
                target = node
            else:
                target = g.add_node("field_edge_bevel", g.unique_id(f"{node}_bevels", numbered=True), {})
                _insert_after(g, node, target, "field")
            edits = json.loads(g.nodes[target]["params"].get("edits") or "[]")
            edits.append(ed)
            g.set_param(target, "edits", json.dumps(edits))
            out.update(node=target, index=len(edits) - 1)

        self._edit(f"bevel one edge of {node}", change)
        return {**out, "length": info["length"], "follows_edits": info["follows"]}


    def field_bevel_at(self, node: str, origin: list, direction: list, frame: float = 0.0) -> dict:
        """Which bevel or fillet made the surface where the ray meets ``node``'s field: the node that holds it, what
        it is (a seam, a shape's own edges, one edge, a cutter's corners or floor, every edge), its width in metres
        and whether it is round or flat."""
        b, _ = self._bevel_at(node, origin, direction, frame)
        return {"node": b.node, "what": b.what, "width": b.width, "style": b.style}

    def field_bevel_edit(self, node: str, origin: list, direction: list, width: float | None = None,
                         style: str | None = None, frame: float = 0.0) -> dict:
        """Change the bevel or fillet under the ray: its ``width`` in metres (0 takes it away, back to the sharp edge)
        and ``style`` (round, flat, or switch for the other one). Everything after it follows. One undo step."""
        from . import bevel_edit as BE
        from .model import FieldError

        if width is not None and (isinstance(width, bool) or not isinstance(width, (int, float)) or not 0 <= width <= 1):
            raise _err("width must be from 0 to 1 m")
        b, graph = self._bevel_at(node, origin, direction, frame)
        if style == "switch":
            style = "round" if b.style == "flat" else "flat"
        try:
            new = BE.values(graph, b, width, style)
        except FieldError as e:
            raise _err(str(e)) from None

        self._edit(f"{'remove' if width == 0 else 'change'} the bevel on {b.node}",
                   lambda g: BE.write(g, b.node, new, float(frame), self.scene.settings.fps))
        return {"node": b.node, "what": b.what, "width": b.width if width is None else float(width),
                "style": style or b.style}

    def _bevel_at(self, node, origin, direction, frame):
        from . import bevel_edit as BE
        from . import gestures as GS
        from .model import FieldError

        graph = BE.at_frame(self.scene.graph, node, float(frame), self.scene.settings.fps)
        try:
            at, _ = GS.hit(self._gesture_field(node, frame), *self._ray(origin, direction))
            return BE.find(graph, node, lambda g: self.field(node, frame=float(frame), graph=g), at), graph
        except FieldError as e:
            raise _err(str(e)) from None

    def field_bevel_all(self, node: str, width: float, kind: str = "chamfer", angle: float = 0.0) -> dict:
        """Bevel every edge of ``node``'s field at once: ``kind`` chamfer or round for the outside edges, chamfer_inside
        or fillet for the inside corners, chamfer_corners for the points where edges meet alone, ``width`` metres. Flat bevels
        leave edges that turn by less than ``angle`` degrees as they are. A Field Filter after ``node`` (wires and display move
        along). One undo step."""
        if kind not in ("chamfer", "round", "chamfer_inside", "fillet", "chamfer_corners"):
            raise _err("kind must be chamfer, round, chamfer_inside, fillet or chamfer_corners")
        if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not 0 <= angle <= 180:
            raise _err("angle must be from 0 to 180 degrees")
        if isinstance(width, bool) or not isinstance(width, (int, float)) or not 0 < width <= 1:
            raise _err("width must be above 0 and at most 1 m")
        out: dict = {}

        def change(g):
            f = g.add_node("field_filter", g.unique_id(f"{node}_bevel", numbered=True), {"filter": kind, "radius": float(width), "angle": float(angle)})
            _insert_after(g, node, f, "field")
            out["node"] = f

        self._edit(f"bevel every edge of {node}", change)
        return out

    def field_panel_line(self, node: str, points: list, width: float = 0.002, depth: float = 0.002,
                         loop: bool = False, frame: float = 0.0) -> dict:
        """Cut a panel line into ``node``'s field along a stroke: ``points`` are rays [[origin, direction], ...]
        aimed at the surface (two or more). The line follows the stroke from point to point, or with ``loop``
        runs right round the part, square to the stroke. ``width`` and ``depth`` in metres. A Field Groove
        after ``node`` (wires and display move along) cuts it. One undo step."""
        from . import gestures as GS
        from .model import FieldError

        for v, name in ((width, "width"), (depth, "depth")):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 0.5:
                raise _err(f"{name} must be from 0 to 0.5 m")
        if not isinstance(points, list) or len(points) > 1000:
            raise _err("points must be a list of up to 1,000 rays [[origin], [direction]]")
        try:
            rays = [self._ray(o, d) for o, d in points]
        except (TypeError, ValueError):
            raise _err("each point is a ray: [[x, y, z] origin, [x, y, z] direction]") from None
        try:
            guides = GS.panel_guides(self._gesture_field(node, frame), rays, bool(loop))
        except FieldError as e:
            raise _err(str(e)) from None
        out: dict = {}

        def change(g):
            gr = g.add_node("field_groove", g.unique_id(f"{node}_panel_line", numbered=True),
                            {"depth": float(depth), "width": 0.5 * float(width)})
            _insert_after(g, node, gr, "field")
            names = [g.add_node(t, g.unique_id(f"{node}_panel_guide", numbered=True), p) for t, p in guides]
            if len(names) == 1:
                g.connect(names[0], "field", gr, "guide")
            else:
                u = g.add_node("field_boolean", g.unique_id(f"{node}_panel_path", numbered=True), {"mode": "union"})
                g.connect(names[0], "field", u, "a")
                for nm in names[1:]:
                    g.connect(nm, "field", u, "b")
                g.connect(u, "field", gr, "guide")
            out.update(groove=gr, guides=names)

        self._edit(f"panel line on {node}", change)
        return out


def _insert_after(g, node: str, new: str, inp: str) -> None:
    """Put ``new`` after ``node``: every wire out of node's field now leaves ``new``, node feeds ``new``'s
    ``inp``, and the display flag moves with it."""
    outs = [lk for lk in g.links if lk["from"] == node and lk["out"] == "field"]
    for lk in outs:
        g.disconnect(node, "field", lk["to"], lk["in"])
    g.connect(node, "field", new, inp)
    for lk in outs:
        g.connect(new, "field", lk["to"], lk["in"])
    if g.data.get("display") == node:
        g.data["display"] = new
