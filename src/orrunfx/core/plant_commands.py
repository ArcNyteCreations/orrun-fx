# SPDX-License-Identifier: GPL-3.0-or-later
"""Plants, scattered things and the user's own maps for agents, scripts and the app (docs/PLANTS.md).

``plants_list`` says which plants, communities, climates and settings there are; ``plants_add`` puts a plant, a community or a
scatter of any species on the ground, as nodes; ``plant_set`` changes settings of a Plant node by name. ``own_map_add`` makes a
map under a name of the user's own (a scene has none before that); ``land_draw`` paints and draws on one, on a terrain's
painted mask or on a terrain's spline; ``own_map_picture`` writes it as a picture. Every change is one undo step."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np

PLANT_COMMANDS = ("plants_list", "plants_add", "plant_set", "own_map_add", "own_maps", "land_draw", "own_map_picture")
PLANT_READS = ("plants_list", "own_maps", "own_map_picture")
DRAWN_ON = ("own_map", "terrain_mask", "terrain_spline")


def _refuse(msg: str) -> Exception:
    from .commands import CommandError

    return CommandError(msg)


def _free(g, base: str) -> str:
    base = "".join(c if c.isalnum() and c.isascii() else "_" for c in base.lower()).strip("_") or "node"
    name, k = base, 2
    while name in g.nodes:
        name, k = f"{base}_{k}", k + 1
    return name


def _source(g, node: str, name: str) -> str | None:
    return next((ln["from"] for ln in g.links if ln["to"] == node and ln["in"] == name), None)


def _ground_in(g, on: str | None) -> tuple[str, str, str]:
    """(node, its output, the input of a scatter it fits)."""
    from ..terrain.watch import shown_node
    from . import nodegraph as G

    nid = on or shown_node(g.data) or g.data.get("display")
    if nid is None:
        raise _refuse("nothing to grow on: add a terrain, or name a node with a surface in 'on'")
    if nid not in g.nodes:
        raise _refuse(f"no node {nid!r}")
    for s in G.Graph(g.data).type_of(nid).outputs:
        if s.type in ("terrain", "geometry"):
            return nid, s.name, "terrain" if s.type == "terrain" else "surface"
    if (src := _source(g, nid, "terrain")) is not None:  # a terrain's field model: grow on the terrain it is made of
        return src, "terrain", "terrain"
    raise _refuse(f"node {nid!r} has no terrain and no geometry to grow on")


def _wire(g, a: str, out: str, b: str, name: str) -> None:
    g.connect(a, out, b, name)


def marks_of(node: dict) -> list:
    text = str(node["params"].get("marks", "")).strip()
    try:
        return json.loads(text) if text else []
    except json.JSONDecodeError:
        return []


def dabs(points, size: float, value: float) -> list[str]:
    """A brush stroke as a painted terrain mask keeps it: round dabs close enough to join."""
    P = np.asarray(points, float)[:, :2]
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:], strict=True):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / max(size * 0.4, 1e-6))))
        out += [a + (b - a) * (k + 1) / n for k in range(n)]
    return [f"{x:.2f} {y:.2f} {size:g} {value:g}" for x, y in out]


class PlantCommands:
    """Mixed into Engine."""

    if TYPE_CHECKING:
        scene: Any

        def _edit(self, label: str, change, verify=None) -> Any: ...

    def plants_list(self, settings: str = "") -> dict:
        """Which plants, communities and climates there are. ``settings``: also every setting of a plant whose name holds this
        text ("leaf", "crown", "rules", "." for all), with its start value and what it does; plant_set changes them."""
        from ..climate import KINDS
        from ..plants.communities import COMMUNITIES, community
        from ..plants.presets import preset, presets
        from ..plants.sets import SIGNS
        from .plant_nodes import SETTINGS

        kinds = {}
        for k in presets():
            s = preset(k)
            kinds[k] = {"name": s.name, "latin": s.latin, "form": s.form, "grown_at": s.age, "height": round(s.tall(s.age), 2)}
        out = {"plants": kinds, "communities": {k: [m.name for m in community(k)] for k in COMMUNITIES}, "signs of life": {k: v.help for k, v in SIGNS.items()}, "climates": list(KINDS)}
        if settings:
            out["settings"] = {k: {"value": v.default, "help": v.help, **({"choices": list(v.choices)} if v.choices else {})} for k, v in SETTINGS.items() if settings in k}
        return out

    def plants_add(self, what: str, on: str | None = None, climate: str | None = None, density: float = 1.0, size: float = 0.0,
                   center: list | None = None, seed: int = 1, name: str | None = None) -> dict:
        """Grow plants on the ground, as nodes you can go on editing. ``what``: a community ("broadleaf forest"), a plant ("oak":
        many of them, scattered) or "one oak" for a single plant standing at ``center``. ``on``: the node with the terrain or
        surface (the scene's terrain when left out). ``climate``: one of plants_list's climates; the scene's Climate node is used
        when there is one. ``density`` times the usual number. ``size``: width of the square they grow in on a terrain, metres (0:
        all of it). Drawn beside whatever node is displayed. Returns the nodes' names."""
        from ..climate import KINDS
        from ..plants.communities import COMMUNITIES
        from ..plants.presets import preset, presets

        what = str(what).strip().lower()
        single = what.startswith("one ")
        kind = what[4:].strip() if single else what
        if kind not in presets() and (single or kind not in COMMUNITIES):
            raise _refuse(f"no plant or community {kind!r}; plants_list names them all: {', '.join([*COMMUNITIES, *presets()])}")
        if climate is not None and climate not in KINDS:
            raise _refuse(f"climate is one of {', '.join(KINDS)}")
        if not 0.0 <= float(density) <= 100.0 or not np.isfinite(float(size)) or float(size) < 0:
            raise _refuse("density is 0..100 and size 0 m or more")
        at = [float(v) for v in (center or (0.0, 0.0, 0.0))]
        at += [0.0] * (3 - len(at))
        made: dict = {}

        def change(g):
            def add(type_, base, params):
                nid = _free(g, base)
                g.add_node(type_, nid, params, pos=[x + 220.0 * len(made), y])
                return nid

            if single:
                x, y = 0.0, 0.0
                made["plant"] = add("plant", kind, {"species": kind, "seed": int(seed)})
                made["grown"] = last = add("grow_plant", kind + "_grown", {"trunk": False})
                _wire(g, made["plant"], "plant", last, "plant")
                if any(at):
                    made["moved"] = add("transform_geometry", kind + "_placed", {"translate": at[:3]})
                    _wire(g, last, "geometry", made["moved"], "geometry")
                    last = made["moved"]
            else:
                src, out, into = _ground_in(g, on)
                pos = g.nodes[src].get("pos") or [0.0, 0.0]
                x, y = float(pos[0]) + 220.0, float(pos[1]) + 160.0
                c = next((k for k, n in g.nodes.items() if n["type"] == "climate"), None)
                if c is None or (climate is not None and g.nodes[c]["params"].get("kind") != climate):
                    c = made["climate"] = add("climate", "climate", {"kind": climate or "temperate"})
                box = {"size": float(size), "center": at[:3], "seed": int(seed)} if into == "terrain" else {"seed": int(seed)}
                if kind in COMMUNITIES:
                    last = made["plants"] = add("plant_community", name or kind, {"kind": kind, "density": float(density), **box})
                else:
                    s = preset(kind)
                    made["plant"] = add("plant", kind, {"species": kind})
                    low = s.tall(s.age) < 1.5
                    own = {"patch": 1.0, "per_ha": 10_000.0, "tufts": 22.0 * float(density), "seen_to": 140.0} if low and s.form == "grass" else {"per_ha": min(0.55 / max(s.reach(s.age), 0.05) ** 2 * 1e4 * float(density) / np.pi, 1e8)}
                    last = made["plants"] = add("grow_plants", name or kind + "_layer", {"name": kind, **own, **box})
                    _wire(g, made["plant"], "plant", last, "plants")
                _wire(g, src, out, last, into)
                _wire(g, c, "climate", last, "climate")
            show = _show(g, last)
            if show != last:
                made["shown"] = show

        self._edit(f"grow {what}", change)
        return {"nodes": made}

    def life_add(self, what: str, on: str | None = None, density: float = 1.0, size: float = 0.0, center: list | None = None, seed: int = 1,
                 name: str | None = None) -> dict:
        """Signs of life and age on the ground, as nodes you can go on editing: "fresh windfall", "old logs", "felled trees", "old
        stumps", "standing dead trees", "broken branches", "leaf litter", "burrows", "ground nests", "browsed bushes", "burnt patch" or
        "animal trail" (plants_list names them). ``on``, ``density``, ``size``, ``center``, ``seed``: as in plants_add. A trail runs through
        ``center``, ``size`` metres long (0: 60), and presses down the plants that grow on that ground. Returns the nodes' names."""
        from ..plants.sets import SIGNS

        what = str(what).strip().lower()
        if what not in SIGNS:
            raise _refuse(f"no signs called {what!r}; there are {', '.join(SIGNS)}")
        if not 0.0 <= float(density) <= 100.0 or not np.isfinite(float(size)) or float(size) < 0:
            raise _refuse("density is 0..100 and size 0 m or more")
        sign, at = SIGNS[what], [float(v) for v in (center or (0.0, 0.0, 0.0))]
        at += [0.0] * (3 - len(at))
        made: list[str] = []

        def change(g):
            src, out, into = _ground_in(g, on)
            pos = g.nodes[src].get("pos") or [0.0, 0.0]
            x, y = float(pos[0]) + 220.0, float(pos[1]) + 160.0 + 40.0 * len(g.nodes)

            def add(type_, base, params, col=0, row=0):
                nid = _free(g, base)
                g.add_node(type_, nid, params, pos=[x + 220.0 * col, y + 110.0 * row])
                made.append(nid)
                return nid

            if sign.trail:
                last = self._trail_in(g, add, src, out, into, name or what, at, float(size) or 60.0, int(seed))
            else:
                last = self._signs_in(g, add, sign, src, out, into, name or what, at, float(density), float(size), int(seed))
            show = _show(g, last)
            if show != last:
                made.append(show)

        self._edit(f"add {what}", change)
        return {"nodes": made}

    @staticmethod
    def _signs_in(g, add, sign, src, out, into, name, at, density, size, seed) -> str:
        params = {**sign.scatter, "name": name, "density": sign.scatter["density"] * density, "seed": seed}
        if into == "terrain":
            params |= {"size": size, "center": at}
        last = add("scatter_things", name, params, col=3)
        _wire(g, src, out, last, into)
        for row, part in enumerate(sign.parts):
            plant = None
            if part.species:
                plant = add("plant", part.species, {"species": part.species, "seed": seed + row, **({"age": part.age} if part.age else {})}, 0, row)
            if part.kind == "browsed":
                cut = add("plant_trim", part.species + "_browsed", dict(part.params), 1, row)
                _wire(g, plant, "plant", cut, "plant")
                thing = add("grow_plant", part.species + "_grown", {"trunk": False}, 2, row)
                _wire(g, cut, "plant", thing, "plant")
            else:
                thing = add(part.kind, part.params["kind"], dict(part.params), 2, row)
                if plant is not None:
                    _wire(g, plant, "plant", thing, "plant")
            _wire(g, thing, "geometry", last, "things")
        for k, rule in enumerate(sign.rules):
            if into == "terrain" or rule["what"] != "under_water":  # (only a terrain knows its water)
                _wire(g, add("scatter_where", rule["what"], dict(rule), 2, len(sign.parts) + k), "rule", last, "rules")
        if sign.burnt:
            m = add("own_map", "burnt", {"name": "burnt"}, 0, len(sign.parts))
            spot = add("own_map_spot", "burnt_place", {"at": at, "size": sign.burnt}, 1, len(sign.parts))
            _wire(g, m, "map", spot, "map")
            if into == "terrain":
                _wire(g, src, out, m, "terrain")
            here = add("scatter_where", "in_burnt", {"use_low": False, "use_high": False}, 2, len(sign.parts) + len(sign.rules))
            _wire(g, spot, "map", here, "map")
            _wire(g, here, "rule", last, "rules")
        return last

    @staticmethod
    def _trail_in(g, add, src, out, into, name, at, long, seed) -> str:
        a, b = at[0] - long / 2, at[0] + long / 2
        path = add("trail", name, {"places": f"{a:g} {at[1]:g}; {b:g} {at[1]:g}", "seed": seed})
        _wire(g, src, out, path, into)
        foot = add("life_sign", "hoofprint", {"kind": "footprint", "animal": "hoof"}, 0, 1)
        last = add("footprints", "tracks", {"seed": seed, "times": 3}, 1)
        _wire(g, path, "line", last, "line")
        _wire(g, foot, "geometry", last, "print")
        _wire(g, src, out, last, into)
        for k in [k for k, n in g.nodes.items() if n["type"] in ("grow_plants", "plant_community")]:  # what grows there is trodden down
            if _source(g, k, into) != src:
                continue
            goes = [ln for ln in g.links if ln["from"] == k and ln["out"] == "geometry"]
            press = add("press_down", k + "_trodden", {}, 2)
            shown = g.data.get("display") == k
            for ln in list(goes):
                g.disconnect(k, "geometry", ln["to"], ln["in"])
                _wire(g, press, "geometry", ln["to"], ln["in"])
            _wire(g, k, "geometry", press, "geometry")
            _wire(g, path, "map", press, "map")
            if shown:
                g.set_flag(press, "display", True)
        return last

    def plant_set(self, node: str, settings: dict) -> dict:
        """Change settings of a Plant node by name, such as {"leaf.length": 0.2, "crown.height": 30, "leaf.outline": "heart"}. A
        value of None goes back to the species' own. plants_list(settings="leaf") names them."""
        from ..plants.presets import preset
        from .plant_nodes import SETTINGS, read_setting, write_setting

        n = self.scene.graph["nodes"].get(node)
        if n is None or n["type"] != "plant":
            raise _refuse(f"{node!r} is not a Plant node")
        if not isinstance(settings, dict) or not settings:
            raise _refuse("settings is a dict: {name: value}")
        base = preset(n["params"].get("species", "oak"))
        text = str(n["params"].get("settings", "")).strip()
        now = json.loads(text) if text else {}
        for k, v in settings.items():
            if k not in SETTINGS:
                near = [x for x in SETTINGS if k.split(".")[-1] in x][:6]
                raise _refuse(f"a plant has no setting {k!r}" + (f"; did you mean {', '.join(near)}?" if near else ""))
            if v is None:
                now.pop(k, None)
                continue
            old, c = read_setting(base, k), SETTINGS[k].choices
            if isinstance(old, str):
                if c and v not in c:
                    raise _refuse(f"{k} is one of {', '.join(c)}")
            elif isinstance(old, tuple):
                if not isinstance(v, list | tuple) or len(v) != len(old) or not np.all(np.isfinite(np.asarray(v, float))):
                    raise _refuse(f"{k} is {len(old)} numbers")
                v = [float(x) for x in v]
            elif isinstance(v, bool) != isinstance(old, bool) or isinstance(v, str) or not np.isfinite(float(v)):
                raise _refuse(f"{k} is a {'yes or no (true, false)' if isinstance(old, bool) else 'number'}")
            now[k] = v
        try:
            s = base
            for k, v in now.items():
                s = write_setting(s, k, tuple(v) if isinstance(v, list) else v)
        except ValueError as e:
            raise _refuse(str(e)) from None
        self._edit(f"change {node}", lambda g: g.set_param(node, "settings", json.dumps(now) if now else ""))
        return {"node": node, "settings": now}

    # -- the user's own maps ------------------------------------------------------------------------------------------
    def own_map_add(self, name: str, join: str = "add") -> dict:
        """Add a map of your own under any name: a value at every place of the land, to paint, draw or fill and then use in rules,
        looks and other nodes. ``join``: whether crossing marks "add" up or the "strongest" counts. Returns its node."""
        from .. import usermaps as M

        try:
            m = M.new(str(name), join)
        except M.MapError as e:
            raise _refuse(str(e)) from None
        if any(k["name"].lower() == m["name"].lower() for k in self.own_maps()["maps"]):
            raise _refuse(f"there is already a map called {m['name']!r}")
        made = {}

        def change(g):
            nid = made["node"] = _free(g, m["name"])
            g.add_node("own_map", nid, {"name": m["name"], "join": join})
            try:
                src, out, into = _ground_in(g, None)
            except Exception:  # noqa: BLE001 - no ground yet: the map works without it
                return
            if into == "terrain":
                _wire(g, src, out, nid, "terrain")

        self._edit(f"add map {m['name']}", change)
        return {"node": made["node"], "name": m["name"]}

    def own_maps(self) -> dict:
        """The maps you have added, and the terrain's painted masks and splines: everything land_draw can draw on."""
        out, land = [], []
        for k, n in self.scene.graph["nodes"].items():
            if n["type"] == "own_map":
                out.append({"node": k, "name": n["params"].get("name", "My map"), "join": n["params"].get("join", "add"), "marks": marks_of(n)})
            elif n["type"] == "terrain_spline" or (n["type"] == "terrain_mask" and n["params"].get("source") == "paint"):
                land.append({"node": k, "kind": "spline" if n["type"] == "terrain_spline" else "painted mask"})
        return {"maps": out, "terrain": land}

    def land_draw(self, on: str, mark: dict | None = None, at: int | None = None) -> dict:
        """Draw on the land. ``on``: a map's name or node, a Terrain Mask node (it becomes painted) or a Terrain Spline node.
        ``mark``, places in metres: {"kind": "brush", "points": [[x, y], ...], "size": radius, "strength": 1, "soft": 0.5,
        "erase": false}; {"kind": "line", "points": [[x, y, width, strength, soft], ...]} (the last three can be left out, or given
        once as "width", "strength", "soft"; "closed" joins the ends); {"kind": "spot", "at": [x, y], "size": radius}; {"kind":
        "fill", "of": "hollow" or "flow", "height", "slope", "water", "low": .., "high": ..}. ``at``: replace the map's mark of this number, counted
        from 0; with no mark, take that one away (or, with neither, clear it all). A spline takes one line."""
        from .. import usermaps as M

        nodes = self.scene.graph["nodes"]
        nid = on if on in nodes else next((k["node"] for k in self.own_maps()["maps"] if k["name"].lower() == str(on).lower()), None)
        if nid is None or nodes[nid]["type"] not in DRAWN_ON:
            raise _refuse(f"{on!r} is not a map, a terrain mask or a terrain spline; own_maps lists them")
        n = nodes[nid]
        if mark is not None:
            if not isinstance(mark, dict):
                raise _refuse("mark is a dict with a kind")
            try:
                M.check({"name": "x", "marks": [mark]})
                M.value({"name": "x", "join": "add", "most": 1.0, "marks": [mark]}, np.zeros(1), np.zeros(1), _Nothing()) if mark["kind"] != "fill" else None
            except (M.MapError, TypeError, ValueError, KeyError) as e:
                raise _refuse(f"this mark can't be drawn: {e}") from None
        if n["type"] == "own_map":
            marks = marks_of(n)
            if at is not None and not 0 <= int(at) < len(marks):
                raise _refuse(f"the map has {len(marks)} marks, counted from 0")
            if mark is None:
                marks = [] if at is None else [k for i, k in enumerate(marks) if i != int(at)]
            elif at is None:
                marks = [*marks, mark]
            else:
                marks[int(at)] = mark
            params = {"marks": json.dumps(marks, separators=(",", ":")) if marks else ""}
        elif n["type"] == "terrain_mask":
            if mark is not None and mark["kind"] not in ("brush", "spot"):
                raise _refuse("a painted terrain mask takes brush strokes and spots")
            old = str(n["params"].get("strokes", "")).strip().strip(";") if n["params"].get("source") == "paint" else ""
            more = [] if mark is None else dabs(mark["points"] if mark["kind"] == "brush" else [mark["at"]], float(mark.get("size", 5.0)), 0.0 if mark.get("erase") else float(mark.get("strength", 1.0)))
            params = {"source": "paint", "strokes": "; ".join([*([old] if old and mark is not None else []), *more])}
            if len(params["strokes"]) > 262_144:
                raise _refuse("this mask holds as many strokes as it can; use a map of your own with Map to Terrain Mask")
        else:
            if mark is None or mark["kind"] != "line":
                raise _refuse("a terrain spline takes one line of two points or more")
            params = {"points": "; ".join(f"{p[0]:.2f} {p[1]:.2f}" for p in mark["points"])}
            if "width" in mark:
                params["width"] = float(mark["width"])

        def change(g):
            for k, v in params.items():
                g.set_param(nid, k, v)

        self._edit(f"draw on {n['params'].get('name') or nid}", change)
        return {"node": nid, "marks": len(marks_of({"params": params}))} if n["type"] == "own_map" else {"node": nid}

    def own_map_picture(self, map: str, path: str, size: int = 513, frame: float = 1.0) -> dict:
        """Write one of your maps as a greyscale PNG over the scene's terrain (or round what is drawn on it); white is its
        strongest. North is up. Says where the picture lies in metres and the map's range."""
        from ..terrain.images import write_png

        if not 16 <= int(size) <= 4097:
            raise _refuse("size must be 16..4097 pixels")
        nid = next((k["node"] for k in self.own_maps()["maps"] if map in (k["node"], k["name"])), None)
        if nid is None:
            raise _refuse(f"no map {map!r}; own_maps lists them")
        v, box = map_picture(self.scene.graph, nid, int(size), float(frame))
        top = max(float(v.max()), 1e-9)
        p = write_png(path, np.repeat((np.clip(v / top, 0, 1) * 255).astype(np.uint8)[::-1, :, None], 3, 2))
        return {"node": nid, "path": str(p), "extent": list(box), "range": [float(v.min()), float(v.max())]}


class _Nothing:
    def knows(self, name, x, y):
        return np.zeros(len(x))


def map_picture(graph: dict, node: str, size: int = 257, frame: float = 1.0, box=None) -> tuple[np.ndarray, tuple]:
    """A map's values on a square of ``size`` x ``size`` places (row 0 the south), and the square in metres. The map as its last
    node leaves it: lines, spots and fills wired after it count too."""
    from . import nodegraph as G

    end = last_of(graph, node)
    m = G.Graph(graph).evaluate(end, frame=frame)["map"]
    if box is None:
        land = getattr(m.land, "terrain", None)
        if land is not None:
            box = land.extent()
        else:
            P = [np.asarray(q, float)[:2] for k in m.data["marks"] for q in (k.get("points") or ([k["at"]] if "at" in k else []))]
            P = np.array(P) if P else np.array([[-50.0, -50.0], [50.0, 50.0]])
            mid, h = (P.min(0) + P.max(0)) / 2, max(float(np.ptp(P, axis=0).max()) * 0.6, 20.0)
            box = (*(mid - h), *(mid + h))
    x, y = np.meshgrid(np.linspace(box[0], box[2], size), np.linspace(box[1], box[3], size))
    return np.asarray(m.at(x.ravel(), y.ravel()), float).reshape(size, size), tuple(float(v) for v in box)


def last_of(graph: dict, node: str) -> str:
    """The end of the chain of map nodes that starts at ``node``."""
    kinds, seen = graph["nodes"], {node}
    while True:
        after = [ln["to"] for ln in graph.get("links", []) if ln["from"] == node and ln["in"] == "map" and kinds.get(ln["to"], {}).get("type") in ("own_map_line", "own_map_spot", "own_map_fill")]
        if len(after) != 1 or after[0] in seen:
            return node
        node = after[0]
        seen.add(node)


def _show(g, node: str) -> str:
    """Have ``node`` drawn: displayed when nothing else is, else beside it through an Effect Output of its own."""
    if g.data.get("display") is None:
        g.set_flag(node, "display", True)
        return node
    out, pos = _free(g, node + "_shown"), g.nodes[node].get("pos") or [0.0, 0.0]
    g.add_node("effect_output", out, {}, pos=[float(pos[0]) + 220.0, float(pos[1])])
    _wire(g, node, "geometry", out, "geometry")
    return out
