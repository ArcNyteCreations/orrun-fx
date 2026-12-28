# SPDX-License-Identifier: GPL-3.0-or-later
"""Villages, towns, single buildings and ruins for agents, scripts and the app (docs/VILLAGES.md).

``village_lists`` says which peoples, kinds of building, styles and settings there are; ``village_add`` puts a place on the ground from
a description of who lives there; ``building_add`` puts one building. ``village_read`` tells what stands where and why, and
``building_change`` changes one building of a village: its place, size, roof, wealth or age. Every change is one undo step."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np

from .plant_commands import _free, _ground_in, _refuse, _show, _wire
from .terrain_commands import BUILD_NODE

VILLAGE_COMMANDS = ("village_lists", "village_add", "village_set", "village_read", "building_add", "building_change")
VILLAGE_READS = ("village_lists", "village_read")


def _params(kind: str, given: dict, what: str) -> dict:
    """Settings of a node by name, with a wrong name told in plain words."""
    from . import nodegraph as G

    known = G.NODE_TYPES[kind].params
    if bad := [k for k in given if k not in known]:
        raise _refuse(f"{what} has no setting {bad[0]!r}: {', '.join(known)}")
    return {k: json.dumps(v) if isinstance(v, dict | list) and k in ("rules", "extra", "changes", "settings") else v for k, v in given.items()}


def _land(g) -> tuple[str, str] | None:
    """The terrain things stand on in this scene: (node, its output)."""
    if not any(n["type"].startswith("terrain") for n in g.nodes.values()):
        return None
    from .commands import CommandError

    try:
        src, out, into = _ground_in(g, None)
    except CommandError:  # what is shown is no ground
        return None
    return (src, out) if into == "terrain" else None


class VillageCommands:
    """Mixed into Engine."""

    if TYPE_CHECKING:
        scene: Any

        def _edit(self, label: str, change, verify=None) -> Any: ...

        def _geo_evaluate(self, g, node: str, frame: float, graph: dict) -> dict: ...

    def village_lists(self) -> dict:
        """Which peoples, sizes, kinds of work, leaders, faiths, building styles and kinds of building there are, the table of who builds
        what and why, and what can be changed on a style and on a single building."""
        from ..village.age import CAUSES, KEEP, STAGES
        from ..village.design import KINDS
        from ..village.people import FAITHS, LEADERS, PEOPLES, RULES, SIZES, WORK
        from ..village.style import STYLES
        from .village_nodes import HAND, STYLE_SETTINGS

        return {
            "peoples": {k: {"height": p.height, "household": p.household, "style": p.style} for k, p in PEOPLES.items()}, "sizes": {k: list(v) for k, v in SIZES.items()}, "work": list(WORK), "leaders": list(LEADERS), "faiths": list(FAITHS),
            "styles": {k: {"walls": s.ground, "above": s.upper, "roof": s.cover} for k, s in STYLES.items()}, "style_settings": STYLE_SETTINGS, "buildings": list(KINDS),
            "rules": [{"kind": r.kind, "why": r.why, "per": r.per, "least": r.least, "when": r.when, "near": [list(x) for x in r.near]} for r in RULES],
            "building_settings": [*HAND, "pinned", "kind", "wealth", "style", "seed"], "ages": STAGES, "causes": list(CAUSES), "keep": list(KEEP),
        }  # fmt: skip

    def village_add(self, people: str = "human", count: int = 120, size: str | None = None, work: dict | None = None, settings: dict | None = None, on: str | None = None, middle: list | None = None,
                    age: float = 0.0, cause: str = "time", style: str | None = None, seed: int = 1, name: str | None = None) -> dict:  # fmt: skip
        """Build a village, town or city on the ground, as nodes you can go on editing. ``people``, ``count`` and ``work`` ({"farming": 1,
        "mining": 0.5}) say who lives there; ``settings``: more of Village Population (wealth, evenness, leader, threat, faith). ``size``: follows
        from the count when left out. ``on``: the node with the terrain or surface; with neither in the scene it stands on flat ground.
        ``middle``: [x, y], or a good spot is found. ``age``: 0 new to 1 a ruin, by ``cause`` (time, fire, attack). ``style``: one of
        village_lists' styles instead of the people's own. Returns the nodes, and what was built and why."""
        from ..village.people import SIZES, WORK
        from ..village.style import STYLES
        from .village_nodes import WORK as SETTING

        count = int(count)
        size = size or next((k for k, (_lo, hi) in SIZES.items() if count <= hi), "capital")
        if work is not None and (bad := [w for w in work if w not in WORK]):
            raise _refuse(f"no work called {bad[0]!r}: {', '.join(WORK)}")
        if style is not None and style not in STYLES:
            raise _refuse(f"there is no style called {style!r}: {', '.join(STYLES)}")
        who = {"people": people, "count": count, "size": size, "seed": int(seed), **({k: float((work or {}).get(w, 0.0)) for w, k in SETTING.items()} if work else {}), **(settings or {})}
        who = _params("village_people", who, "Village Population")
        made: dict = {}
        beside = None if on is not None or middle else self._beside(count)

        def change(g):
            def add(type_, base, params, row=0):
                nid = _free(g, base)
                g.add_node(type_, nid, params, pos=[x + 230.0 * sum(1 for k in made if k != "style"), y + 130.0 * row])
                return nid

            src = None
            if on is not None or any(n["type"].startswith("terrain") for n in g.nodes.values()):
                src, out, into = _ground_in(g, on)
                if into != "terrain":
                    raise _refuse(f"a village levels the land it stands on, so it needs a terrain, and {src!r} is a surface. Name a terrain in 'on', or leave 'on' out for flat ground")
                while (nxt := next((ln["to"] for ln in g.links if ln["from"] == src and ln["out"] == out and g.nodes[ln["to"]]["type"] == "village_layout"), None)) is not None:
                    src, out = nxt, "land"  # another village stands on it: go on from the land as that one left it
                pos = g.nodes[src].get("pos") or [0.0, 0.0]
                x, y = float(pos[0]) + 220.0, float(pos[1]) + 200.0
            else:
                x, y = 0.0, 60.0 * len(g.nodes)
            base = name or size
            made["people"] = add("village_people", base + "_people", who)
            if style is not None:
                made["style"] = add("building_style", base + "_style", {"base": style}, 1)
                _wire(g, made["style"], "style", made["people"], "style")
            made["buildings"] = add("village_buildings", base + "_buildings", {})
            _wire(g, made["people"], "people", made["buildings"], "people")
            spot = [float(middle[0]), float(middle[1])] if middle else beside if src is None else None
            at = {"find": False, "middle": [*spot, 0.0]} if spot else {"find": True}
            made["layout"] = add("village_layout", base + "_layout", at)
            _wire(g, made["buildings"], "buildings", made["layout"], "buildings")
            if src is not None:
                goes = [ln for ln in g.links if ln["from"] == src and ln["out"] == out and ln["to"] != made["layout"]] if into == "terrain" else []
                _wire(g, src, out, made["layout"], into)
                for ln in list(goes):  # what stood on the land stands on the levelled land now
                    g.disconnect(src, out, ln["to"], ln["in"])
                    _wire(g, made["layout"], "land", ln["to"], ln["in"])
                for k, n in list(g.nodes.items()):  # and plants and scatters keep off the houses
                    if n["type"] in ("grow_plants", "plant_community", "scatter_things") and any(ln["to"] == k and ln["from"] == made["layout"] for ln in g.links):
                        if "clear" not in made:  # one for them all
                            made["clear"] = add("scatter_where", "off_the_village", {"use_low": False, "use_high": True, "high": 0.12, "what": "village"}, 1)
                            _wire(g, made["layout"], "built", made["clear"], "map")
                        _wire(g, made["clear"], "rule", k, "rules")
            last = made["village"] = add("village_build", base, {"age": float(age), "cause": cause, "ground": "patch" if src is not None else "whole"})
            _wire(g, made["layout"], "village", last, "village")
            if src is not None and not any(n["type"] == "terrain_to_field" for n in g.nodes.values()):
                made["land"] = self._land_shown(g, src, made["layout"], add)
            show = _show(g, last)
            if show != last:
                made["shown"] = show

        self._edit(f"build a {size}", change)
        return {"nodes": made, **self.village_read(made["village"])}

    def _land_shown(self, g, src: str, layout: str, add) -> str:
        """A terrain nobody has built yet is only a map: build it, so that the village stands on something."""
        x0, y0, x1, y1 = self._cooked_value(src, "terrain").extent()
        size = min(max(x1 - x0, y1 - y0), 2048.0)
        # (even ground: the village's own trodden earth lies a few centimetres over it)
        nid = add("terrain_to_field", BUILD_NODE, {"size": size, "cell": max(1.0, size / 1024.0), "hero": False, "relief": 0.0}, 1)
        _wire(g, layout, "land", nid, "terrain")
        g.set_flag(nid, "display", True)
        return nid

    def _beside(self, count: int) -> list[float] | None:
        """On flat ground: a middle that is clear of the villages that stand there already."""
        g = self.scene.graph
        links = {(ln["to"], ln["in"]) for ln in g["links"]}
        right = None
        for k, n in g["nodes"].items():
            if n["type"] == "village_layout" and (k, "terrain") not in links and (k, "buildings") in links:
                o = self._cooked_value(k, "village")
                right = max(o.box[2], o.box[2] if right is None else right[0]), o.centre[1]
        return None if right is None else [right[0] + 12.0 * float(count) ** 0.5 + 140.0, right[1]]

    def _village_of(self, node: str) -> tuple[str, str, str]:
        """(people, buildings, layout) behind any node of a village."""
        g = self.scene.graph
        nodes = g["nodes"]
        if node not in nodes:
            raise _refuse(f"no node {node!r}")
        up = lambda n, i: next((ln["from"] for ln in g["links"] if ln["to"] == n and ln["in"] == i), None)  # noqa: E731
        down = lambda n, o: next((ln["to"] for ln in g["links"] if ln["from"] == n and ln["out"] == o), None)  # noqa: E731
        t = nodes[node]["type"]
        layout = node if t == "village_layout" else up(node, "village") if t == "village_build" else down(node if t == "village_buildings" else down(node, "people") or "", "buildings")
        if layout is None or nodes[layout]["type"] != "village_layout":
            raise _refuse(f"{node!r} is not part of a village: name its Build Village, Village Layout, Village Buildings or Village Population node")
        b = up(layout, "buildings")
        if b is None or nodes[b]["type"] != "village_buildings":
            raise _refuse("the layout has no Village Buildings node wired in")
        return str(up(b, "people") or ""), str(b), str(layout)

    def village_read(self, node: str) -> dict:
        """What stands in a village: every building with its kind, the reason it is there, its place and the way it faces, what found no
        room, the wall, the steepest path. ``node``: any node of the village."""
        from .village_nodes import describe

        _who, _what, layout = self._village_of(node)
        return describe(self._cooked_value(layout, "village"))

    def _cooked_value(self, node: str, output: str) -> Any:
        from . import nodegraph as G

        graph = self.scene.graph
        try:
            return self._geo_evaluate(G.Graph(graph), node, 0.0, graph)[output]
        except G.GraphError as e:
            raise _refuse(str(e)) from None

    def _openings_of(self, node: str, building: str = "") -> list[tuple]:
        """The windows and open gateways of a building in the scene: (middle, the way in, wide, high) (add_portals)."""
        import math

        import numpy as np

        from .village_nodes import designed, openings

        nodes = (self.scene.graph or {}).get("nodes") or {}
        if node not in nodes:
            raise _refuse(f"no node {node!r}")
        if nodes[node]["type"] == "building":
            from . import nodegraph as G

            spec = G.node_type("building")
            q = {**spec.defaults, **nodes[node]["params"]}
            made_by = next((ln for ln in self.scene.graph["links"] if ln["to"] == node and ln["in"] == "style"), None)
            d, turn = designed(q, self._cooked_value(made_by["from"], made_by["out"]) if made_by else None), math.radians(q["turn"])
            floor = self._cooked_value(node, "plan")  # it stands on its terrain, wherever that is
            at = np.array([*q["at"][:2], float(np.asarray(floor.P)[0, 2]) - d.parts[0].storeys[0].z if d.parts else q["at"][2]])
        else:
            _who, _what, layout = self._village_of(node)
            places = {p.need.name: p for p in self._cooked_value(layout, "village").places}
            if building not in places:
                raise _refuse(f"no building named {building!r} in this village: {', '.join(list(places)[:20])}")
            p = places[building]
            d, at, turn = p.design, np.array([p.x, p.y, p.z]), p.turn
        c, s = math.cos(turn), math.sin(turn)
        go = lambda v: (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])  # noqa: E731
        return [(tuple(float(a + b) for a, b in zip(go(m), at, strict=True)), tuple(float(a) for a in go(w)), float(wide), float(high))
                for m, w, wide, high in openings(d)]

    def village_set(self, node: str, settings: dict) -> dict:
        """Change who lives in a village and see it built anew: any setting of Village Population by name, such as {"count": 300, "threat":
        0.8, "mining": 1}. Buildings you pinned or changed stay as you made them. ``node``: any node of the village."""
        who, _what, _layout = self._village_of(node)
        if not who or self.scene.graph["nodes"][who]["type"] != "village_people":
            raise _refuse("this village has no Village Population node")
        if not isinstance(settings, dict) or not settings:
            raise _refuse("settings is a dict: {name: value}")
        new = _params("village_people", settings, "Village Population")

        def change(g):
            for k, v in new.items():
                g.set_param(who, k, v)

        self._edit("change who lives there", change)
        now = self.village_read(node)
        names = {b["name"] for b in now["buildings"]}
        inside = [x.strip() for n in self.scene.graph["nodes"].values() if n["type"] == "village_build" for x in str(n["params"].get("inside") or "").split(",") if x.strip()]
        return {**now, **({"no_longer_inside": gone} if (gone := [x for x in inside if x not in names]) else {})}

    def building_change(self, node: str, building: str, settings: dict | None = None, at: list | None = None, turn: float | None = None, remove: bool = False) -> dict:
        """Change one building of a village by its name (village_read lists them). ``settings``: wide, deep, storeys, roof, cover, pitch,
        wing, shed, loft, chimney, age, kind, wealth, style, seed; a value of None takes your change back. ``at``: [x, y] pins it there,
        facing ``turn`` degrees. ``remove`` takes it out. What you change here stays when the village around it changes."""
        from .village_nodes import HAND

        _who, what, layout = self._village_of(node)
        now = self.village_read(layout)
        place = next((b for b in now["buildings"] if b["name"] == building), None)
        params = self.scene.graph["nodes"][what]["params"]
        text = str(params.get("changes") or "").strip()
        ch = json.loads(text) if text else {}
        if place is None and building not in now["no_room_for"] and building not in ch:
            raise _refuse(f"no building is called {building!r}; village_read lists them")
        if remove:
            out = [x for x in (s.strip() for s in str(params.get("without") or "").split(",")) if x]
            ch.pop(building, None)

            def take(g):
                g.set_param(what, "without", ", ".join([*out, building]))
                g.set_param(what, "changes", json.dumps(ch) if ch else "")

            self._edit(f"take out {building}", take)
            return {"removed": building}
        mine = dict(ch.get(building, {}))
        for k, v in (settings or {}).items():
            if k not in (*HAND, "kind", "wealth", "style", "seed", "room", "pinned"):
                raise _refuse(f"a building has no setting {k!r}: {', '.join((*HAND, 'kind', 'wealth', 'style', 'seed'))}")
            if v is None:
                mine.pop(k, None)
            else:
                mine[k] = v
        if at is not None or turn is not None:
            if place is None and at is None:
                raise _refuse(f"{building} has no place yet: give 'at' too")
            xy = [float(v) for v in (at or (place or {})["at"])[:2]]
            t = float(turn if turn is not None else place["turn"] if place else 0.0)
            if not np.isfinite([*xy, t]).all():
                raise _refuse("at is [x, y] in meters and turn is degrees")
            mine["pinned"] = [*xy, t]
        from ..village.design import KINDS, design, unmet
        from ..village.people import Need
        from .village_nodes import _with

        kind = str(mine.get("kind") or (place or {}).get("kind") or building.rstrip("0123456789").strip())
        try:  # what can't be built is refused now, not when the village is drawn
            n = _with(Need(kind, "", building, 0.5), mine) if kind in KINDS else None
            if n is not None:
                design(n.kind, "human", n.style or "", n.wealth, 1, **{k: v for k, v in n.changes.items() if k != "age"})
        except (ValueError, TypeError) as e:
            raise _refuse(str(e)) from None
        ch[building] = mine
        if not mine:
            ch.pop(building)
        self._edit(f"change {building}", lambda g: g.set_param(what, "changes", json.dumps(ch) if ch else ""))
        stands = next((p for p in self._cooked_value(layout, "village").places if p.need.name == building), None)
        none = unmet(stands.design, stands.need.changes) if stands is not None else []
        return {"building": building, "changes": mine, **({"no_room_for": none} if none else {}), "now": next((b for b in self.village_read(layout)["buildings"] if b["name"] == building), None)}

    def building_add(self, kind: str = "cottage", people: str = "human", at: list | None = None, turn: float = 0.0, age: float = 0.0, cause: str = "time", style: str | None = None, seed: int = 1, detail: str = "village",
                     settings: dict | None = None, name: str | None = None, ground: bool | None = None) -> dict:  # fmt: skip
        """Put one building in the scene, as nodes you can go on editing. ``kind``: one of village_lists' buildings. ``at``: [x, y, z].
        ``ground``: stand on the scene's terrain, whatever z says (without it: when ``at`` has no z).
        ``detail``: hero makes the rooms and furniture too. ``settings``: more of the Building node (wealth, wide, deep, storeys, roof, cover,
        pitch, wing, shed, loft, chimney, open, keep). Returns the nodes' names."""
        from ..village.style import STYLES

        if style is not None and style not in STYLES:
            raise _refuse(f"there is no style called {style!r}: {', '.join(STYLES)}")
        q = [float(v) for v in (at or (0.0, 0.0, 0.0))]
        q += [0.0] * (3 - len(q))
        p = _params("building", {"kind": kind, "people": people, "age": float(age), "cause": cause, "seed": int(seed), "detail": detail, "at": q[:3], "turn": float(turn), **(settings or {})}, "a building")
        p = {k: ("yes" if v else "no") if k in ("wing", "shed", "loft", "chimney") and isinstance(v, bool) else v for k, v in p.items()}
        made: dict = {}
        stand = (at is None or len(at) < 3) if ground is None else ground

        def change(g):
            y = 60.0 * len(g.nodes)
            land = _land(g) if stand else None
            last = made["building"] = _free(g, name or kind)
            g.add_node("building", last, {**p, "at": [*q[:2], 0.0]} if land else p, pos=[0.0, y])
            if style is not None:
                made["style"] = _free(g, kind + "_style")
                g.add_node("building_style", made["style"], {"base": style}, pos=[-230.0, y])
                _wire(g, made["style"], "style", last, "style")
            if land:
                _wire(g, *land, last, "terrain")
            show = _show(g, last)
            if show != last:
                made["shown"] = show

        self._edit(f"build a {kind}", change)
        return {"nodes": made}

