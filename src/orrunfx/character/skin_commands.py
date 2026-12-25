# SPDX-License-Identifier: GPL-3.0-or-later
"""The character creator's skin commands (docs/characters/SKIN.md). They read and set ordinary skin nodes: a panel's slider,
a wire in the graph and an agent change the same thing."""

from __future__ import annotations

import copy
import re
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from . import peoples as PE

SKIN_READS = ("character_skin", "list_peoples")
SKIN_EDITS = ("set_character_skin", "apply_people", "save_people")

# the sliders: name -> (node type, its setting, the panel's group)
SLIDERS = {
    **{k: ("skin_tone", k, "Skin") for k in ("tone", "undertone", "redness", "tan", "age", "unevenness", "veins")},
    "definition": ("skin_surface", "definition", "Skin"), "pores": ("skin_surface", "pores", "Skin"), "wrinkles": ("skin_surface", "wrinkles", "Skin"),
    "freckles": ("skin_freckles", "density", "Marks"), "freckle_size": ("skin_freckles", "size", "Marks"),
    "freckle_strength": ("skin_freckles", "darkness", "Marks"), "freckle_seed": ("skin_freckles", "seed", "Marks"),
    "moles": ("skin_moles", "count", "Marks"), "mole_size": ("skin_moles", "size", "Marks"),
    "mole_strength": ("skin_moles", "darkness", "Marks"), "mole_seed": ("skin_moles", "seed", "Marks"),
    "age_spots": ("skin_spots", "count", "Marks"), "age_spot_size": ("skin_spots", "size", "Marks"),
    "age_spot_strength": ("skin_spots", "darkness", "Marks"), "age_spot_seed": ("skin_spots", "seed", "Marks"),
    "eye_colour": ("skin_eyes", "colour", "Hair and eyes"), "eye_white": ("skin_eyes", "white", "Hair and eyes"),
    "pupil": ("skin_eyes", "pupil_mm", "Hair and eyes"),
    "hair_melanin": ("skin_hair", "melanin", "Hair and eyes"), "hair_redness": ("skin_hair", "redness", "Hair and eyes"),
    "hair_curl": ("skin_hair", "curl", "Hair and eyes"),
    "pigment_colour": ("skin_pigment", "colour", "Pigment"), "pigment": ("skin_pigment", "strength", "Pigment"),
    **{k: ("skin_surface", k, "Advanced") for k in (
        "roughness", "oiliness", "ior", "specular", "specular_tint", "anisotropic", "scatter", "coat", "coat_roughness", "coat_ior",
        "coat_tint", "sheen", "sheen_roughness", "sheen_tint", "film", "film_ior")}}  # fmt: skip
CHAIN = ("skin_tone", "skin_freckles", "skin_moles", "skin_spots", "skin_pigment", "skin_details", "skin_surface", "skin_eyes", "skin_hair")
KIND = {"skin_tone": "tone", "skin_freckles": "freckles", "skin_moles": "moles", "skin_spots": "age spots", "skin_pigment": "pigment"}
ON_NET = (("tone", "Tone"), ("undertone", "Undertone"), ("freckles", "Freckles"), ("moles", "Moles"), ("age_spots", "Age spots"),
          ("pigment", "Pigment"), ("hair_melanin", "Hair melanin"), ("eye_colour", "Eye color"))  # fmt: skip


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def settings_of(skin, type_: str) -> dict:
    """What a node of this type has to be set to, to say again what ``skin`` already says of the whole body."""
    from ..core.nodegraph import NODE_TYPES
    from . import skin_recipe as R

    params = NODE_TYPES[type_].params
    if type_ in KIND:
        y = skin.base(KIND[type_])
        if y is None:
            return {"skin_freckles": {"density": 0.0}, "skin_moles": {"count": 0}, "skin_spots": {"count": 0},
                    "skin_pigment": {"strength": 0.0}}.get(type_, {})  # fmt: skip
        got = dict(y.p)
    elif type_ == "skin_details":
        mix = [(n, w) for n, w in skin.who.get("mix", ()) if PE.path_of(n) is not None]  # another computer may lack a people
        got = {"weight_1": 0.0, "people_2": "", "weight_2": 0.0, "people_3": "", "weight_3": 0.0, "seed": skin.who.get("seed", 0)}
        for i, (n, w) in enumerate(mix, 1):
            got |= {f"people_{i}": n, f"weight_{i}": w}
    else:
        got = {"skin_surface": {**R.SURFACE, **skin.surface}, "skin_eyes": {**R.EYES, **skin.eyes}, "skin_hair": dict(skin.hair)}[type_]
    return {k: list(v) if isinstance(v, tuple) else v for k, v in got.items() if k in params}


def _count(params: dict, k: str, v):
    """A setting's value as its node takes it."""
    s = params[k]
    if s.integer and isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(round(v))
    if isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    return list(v) if isinstance(v, (list, tuple)) else v


def node_name(name: str) -> str:
    """A character's name as the start of a node's id, which takes no dots."""
    return re.sub(r"[^\w-]+", "_", name).strip("_") or "character"


def whole(nodes: dict, links, k: str, type_: str) -> bool:
    """Whether node ``k`` sets the whole body: of this type, on, for every part, in full and with no mask."""
    n = nodes[k]
    p = n["params"]
    return (n["type"] == type_ and not n.get("flags", {}).get("bypass") and p.get("part", "whole body") == "whole body"
            and p.get("amount", 1.0) >= 1.0 and not any(e["to"] == k and e["in"] in ("mask", "amount") for e in links))  # fmt: skip


def _drop_nodes(g, gone) -> None:
    """Takes nodes out, with their sliders on a subnet and the subnets that are then empty."""
    from ..core import nets as N

    held = {g.nodes[k][N.KEY] for k in gone if N.KEY in g.nodes[k]}
    for k in gone:
        g.remove_node(k)
    if not held:
        return
    rec = N.editable(g)
    for i in held & set(rec):
        rec[i]["params"] = [q for q in rec[i].get("params", ()) if str(q["target"]).partition(".")[0] not in gone]
        if not any(n.get(N.KEY) == i for n in g.nodes.values()) and not any(r.get(N.KEY) == i for r in rec.values()):
            del rec[i]


class SkinCommands:
    """Mixed into CreatorCommands."""

    if TYPE_CHECKING:
        scene: Any
        sim: Any
        _undo: list
        _edit: Any
        _creator_obj: Any
        _creator_label: Any
        _genome: Any
        _creator_publish: Any
        frame_now: Any

    _skin_at: float | None = None

    # -- helpers --------------------------------------------------------------------------------------------------
    def _one_step(self, before: Any, label: str) -> None:
        """Everything since ``before`` (the newest undo step then, or None) as one undo step. The history has a limit, so its
        length can't tell what is new."""
        at = next((i for i in range(len(self._undo) - 1, -1, -1) if self._undo[i] is before), -1) + 1
        if len(self._undo) > at:
            del self._undo[at + 1 :]
            self._creator_label(label)

    def _skin_frame(self) -> float:
        """The frame a keyed setting is read and keyed at: the one a command was given, else where the simulation is."""
        return self._skin_at if self._skin_at is not None else float(self.frame_now())

    @contextmanager
    def _at_frame(self, frame: float):
        self._skin_at = float(frame) if frame >= 0 else None
        try:
            yield
        finally:
            self._skin_at = None

    def _takes_skin(self, name: str) -> None:
        """Refuses a body that skin nodes can't dress."""
        from .skin_look import NOT_OURS, wearable

        package = getattr(self._creator_obj(name), "package", "")
        try:
            ok = not package or wearable(package)
        except (OSError, ValueError, KeyError):
            return  # the look says what is wrong with it
        if not ok:
            raise _err(f"{name}: {NOT_OURS}")

    def _drop_left(self, names: list[str]) -> None:
        """Skins still set out for characters that are gone, before new ones take their names."""
        from .skin_nodes import KINDS, OUTPUT

        def change(g) -> None:
            for k in [k for k, n in g.nodes.items() if n["type"] == OUTPUT]:
                text = g.nodes[k]["params"].get("character", "")
                asked = [text] if text in names else [a.strip() for a in text.split(",") if a.strip()]
                left = [a for a in asked if a not in names]
                if len(left) == len(asked):
                    continue
                if left:
                    g.set_param(k, "character", ", ".join(left))
                    continue
                gone = {k}
                while more := {n for n, v in g.nodes.items() if v["type"] in KINDS and n not in gone
                               and (to := [e["to"] for e in g.links if e["from"] == n]) and set(to) <= gone}:  # fmt: skip
                    gone |= more
                _drop_nodes(g, gone)

        at = [n["params"].get("character", "") for n in (self.scene.graph or {}).get("nodes", {}).values() if n["type"] == OUTPUT]
        if any(t in names or {a.strip() for a in t.split(",")} & set(names) for t in at):
            self._edit("clear old skins", change)

    def _worn(self, name: str):
        """(the Character Skin node a character has, who else has it, what it wears): "" and None when it has none."""
        from .skin_nodes import outputs, wearers, worn

        names = [c.name for c in self.scene.characters]
        on = worn(self.scene.graph, names, self._skin_frame(), float(self.scene.settings.fps)).get(name)
        if isinstance(on, Exception):
            raise _err(str(on))
        if on is None:
            return "", [], None
        return on.node, [n for n in wearers(outputs(self.scene.graph)[on.node], names) if n != name], on

    def _add_skin(self, name: str, skin) -> None:
        """A chain of nodes that says what ``skin`` says, worn by ``name``."""
        from ..core.effect_commands import add_recipe

        nodes = [(t.removeprefix("skin_"), t, settings_of(skin, t), {}) for t in CHAIN]
        nodes.append(("worn", "skin_output", {"character": name}, {}))
        keys = [n[0] for n in nodes]
        links = [(a, "skin", b, "skin") for a, b in zip(keys, keys[1:], strict=False)]
        sliders = [(f"{SLIDERS[k][0].removeprefix('skin_')}.{SLIDERS[k][1]}", label) for k, label in ON_NET]
        add_recipe(self, SimpleNamespace(nodes=nodes, links=links, sliders=sliders), f"{node_name(name)}_skin", f"Skin of {name}")

    def _own_skin(self, name: str) -> str:
        """The Character Skin node only this character wears; one it shares is copied for it, looking the same."""
        from ..core.nets import KEY
        from ..core.nodegraph import NODE_TYPES, node_type
        from . import skin_recipe as R
        from .skin_nodes import KINDS, OUTPUT, own_seed

        node, others, on = self._worn(name)
        if not node:
            self._add_skin(name, on.skin if on is not None else self._package_skin(name) or R.Skin())
            return self._worn(name)[0]
        own = self.scene.graph["nodes"][node]["params"]
        each, only = bool(own.get("each")), own.get("character") == name
        if not others and not each:
            return node

        def change(g) -> str:
            up: dict[str, list] = {}
            for e in g.links:
                up.setdefault(e["to"], []).append(dict(e))
            ids, todo = [node], [node]
            while todo:
                for e in up.get(todo.pop(), ()):
                    if e["from"] not in ids and g.nodes[e["from"]]["type"] in KINDS:
                        ids.append(e["from"])
                        todo.append(e["from"])
            if only and all(e["to"] in ids for e in g.links if e["from"] in ids and e["from"] != node):  # nobody else's: as it is
                for k in ids:
                    if "seed" in g.nodes[k]["params"]:
                        g.set_param(k, "seed", own_seed(g.nodes[k]["params"]["seed"], name))
                g.set_param(node, "each", False)
                return node
            new = {}
            for k in reversed(ids):
                n = g.nodes[k]
                p = dict(n["params"])
                if each and "seed" in p:
                    p["seed"] = own_seed(p["seed"], name)
                if n["type"] == OUTPUT:
                    p |= {"character": name, "each": False}
                for v in range(n.get("version", 1) + 1, NODE_TYPES[n["type"]].version + 1):  # the copy is of the newest version
                    p = (node_type(n["type"], v).upgrade or dict)(p)
                x, y = n["pos"]
                new[k] = g.add_node(n["type"], g.unique_id(f"{node_name(name)}_{n['type']}"), p, [x + 40.0, y + 90.0])
                for f in ("anim", "expr", "curves", "flags", KEY):
                    if f in n:
                        g.edit_node(new[k])[f] = copy.deepcopy(n[f])
            for k in ids:
                for e in up.get(k, ()):
                    g.connect(new.get(e["from"], e["from"]), e["out"], new[k], e["in"])
            if only:
                _drop_nodes(g, {node})
            return new[node]

        return self._edit(f"own skin for {name}", change)

    def _package_skin(self, name: str):
        from .skin_look import kept

        return kept(self._creator_obj(name).package)

    def _set_skin(self, name: str, values: dict[str, dict]) -> None:
        """Settings by node type, on the last node of each type that sets the whole body in the character's chain; a type it
        lacks is put in. A setting that moves is keyed at the current frame."""
        from ..core.camera_commands import put
        from ..core.nets import KEY
        from ..core.nodegraph import NODE_TYPES, GraphError

        out = self._own_skin(name)
        _n, _o, on = self._worn(name)
        frame = self._skin_frame()

        def change(g) -> None:
            chain = [out]
            while True:
                e = next((e for e in g.links if e["to"] == chain[-1] and e["in"] == "skin"), None)
                if e is None or e["from"] in chain:
                    break
                chain.append(e["from"])
            for type_, params in values.items():
                spec = NODE_TYPES[type_].params
                node = next((k for k in chain[1:] if whole(g.nodes, g.links, k, type_)), None)
                if node is None:  # it goes in at the end, saying first what was already so
                    p = settings_of(on.skin, type_)
                    if "instead" in spec:
                        p["instead"] = True
                    x, y = g.nodes[out]["pos"]
                    node = g.add_node(type_, g.unique_id(f"{node_name(name)}_{type_}"), p, [x - 60.0, y + 80.0])
                    if KEY in g.nodes[out]:
                        g.edit_node(node)[KEY] = g.nodes[out][KEY]
                    e = next(e for e in g.links if e["to"] == out and e["in"] == "skin")
                    g.connect(e["from"], e["out"], node, "skin")
                    g.connect(node, "skin", out, "skin")
                    chain.insert(1, node)
                if set(params) - set(g.nodes[node]["params"]):  # a setting that came with a later version
                    g.upgrade_node(node)
                for k, v in params.items():
                    by = "an expression" if any(c.partition(".")[0] == k for c in g.nodes[node].get("expr") or {}) else (
                        "a wire" if any(e["to"] == node and e["in"] == k for e in g.links) else "")  # fmt: skip
                    if by:
                        raise GraphError(f"{by} sets {spec[k].label} of the node {node!r}; change it there, or take it off")
                    put(g, node, k, _count(spec, k, v), frame)

        self._edit(f"skin of {name}", change)

    def _dress(self, name: str, people: Any, seed: int, variation: float, age: float) -> dict:
        """Draws a person and sets the character's skin nodes to it; what was drawn."""
        who = PE.draw_mix(mix_of(people), seed, variation)
        skin = PE.skin_of(who, seed, age)
        if self._worn(name)[0]:
            from ..core.nodegraph import NODE_TYPES

            self._set_skin(name, {t: settings_of(skin, t) | ({"instead": True} if "instead" in NODE_TYPES[t].params else {})
                                  for t in CHAIN if t != "skin_surface"})  # fmt: skip
        else:
            self._add_skin(name, replace(skin, surface={**skin.surface, "definition": 1.0}))
        return who

    def _draw(self, people: Any, seed: int, age: float) -> dict | None:
        """The person new_character is about to make; None for no skin. Refuses before anything is made."""
        if people in ("", None):
            return None
        if not 1 <= float(age) <= 110:
            raise _err("age must be 1 to 110")
        try:
            return PE.draw_mix(mix_of(people), max(seed, 0), 1.0 if seed >= 0 else 0.0)
        except ValueError as e:
            raise _err(str(e)) from None

    def _crowd_skin(self, names: list[str], mix: list[tuple[str, float]], seed: int, base: str) -> None:
        """One People node for many characters, each another person."""
        from ..core.effect_commands import add_recipe

        p: dict[str, Any] = {"seed": seed, "weight_1": 0.0}
        for i, (k, w) in enumerate(mix, 1):
            p |= {f"people_{i}": k, f"weight_{i}": w / max(sum(x for _k, x in mix), 1e-9)}
        r = SimpleNamespace(nodes=[("people", "skin_people", p, {}), ("surface", "skin_surface", {"definition": 1.0}, {}),
                                   ("worn", "skin_output", {"character": ", ".join(names), "each": True}, {})],
                            links=[("people", "skin", "surface", "skin"), ("surface", "skin", "worn", "skin")],
                            sliders=[("people.people_1", "People"), ("people.seed", "Person"), ("people.variation", "Variation")])  # fmt: skip
        add_recipe(self, r, f"{node_name(base)}_skin", f"Skin of {base}")

    # -- reads ----------------------------------------------------------------------------------------------------
    def character_skin(self, name: str, frame: float = -1) -> dict[str, Any]:
        """A character's skin sliders: {node, shared_with, sliders: [{id, group, label, value, min, max, help, node, param}],
        colour (its skin's, sRGB 0..1)}. A slider's node and param say which node setting it is ("" when set_character_skin
        would put that node in). A character without skin nodes shows what they would start at. frame: where to read settings
        that have keyframes (-1: where the simulation is)."""
        with self._at_frame(frame):
            return self._read_skin(name)

    def _read_skin(self, name: str) -> dict[str, Any]:
        from ..core.nodegraph import NODE_TYPES
        from . import skin_recipe as R
        from .skin_optics import lab, lab_to_srgb

        self._creator_obj(name)
        out, others, on = self._worn(name)
        skin = on.skin if on is not None else self._package_skin(name) or R.Skin()
        g = self.scene.graph
        chain, k = [], out
        while k:
            k = next((e["from"] for e in g["links"] if e["to"] == k and e["in"] == "skin"), "")
            if k in chain:
                break
            chain.append(k)
        rows = []
        for sid, (type_, param, group) in SLIDERS.items():
            spec = NODE_TYPES[type_].params[param]
            node = next((k for k in chain if k and whole(g["nodes"], g["links"], k, type_)), "")
            now = settings_of(skin, type_).get(param, NODE_TYPES[type_].defaults[param])
            if not spec.vector:
                now = int(now) if spec.integer else float(now)
            rows.append({"id": sid, "group": group, "label": spec.label, "value": list(now) if isinstance(now, tuple) else now, "unit": spec.unit,
                         "min": spec.soft_min, "max": spec.soft_max, "help": spec.help, "colour": spec.vector, "whole": bool(spec.integer), "node": node, "param": param})  # fmt: skip
        tone = skin.base("tone")
        sk = R.layer_skin(tone) if tone is not None else R.SO.Skin()
        return {"name": name, "node": out, "shared_with": others, "sliders": rows,
                "colour": [round(float(c), 4) for c in np.asarray(lab_to_srgb(lab(sk))).reshape(3)]}  # fmt: skip

    def list_peoples(self) -> dict[str, Any]:
        """The peoples a character can be drawn from: {id: {label, note, own, shape, file}}. ``own``: from your folder, where a file
        of yours (a copy of one of ours, changed) is a people too."""
        out, bad = {}, {}
        for n in PE.names():
            try:
                d, f = PE.load(n), PE.path_of(n)
            except ValueError as e:
                bad[n] = str(e)
                continue
            out[n] = {"label": d["label"] or n, "note": d["note"], "own": f is not None and f.parent != PE.HERE, "shape": sorted(d["shape"]), "file": str(f)}
        return {"peoples": out, "folder": str(PE.peoples_dir()), **({"errors": bad} if bad else {})}

    # -- edits ----------------------------------------------------------------------------------------------------
    def set_character_skin(self, name: str, values: dict, frame: float = -1) -> dict[str, Any]:
        """Set a character's skin sliders ({id: value}, see character_skin): tone, freckles, moles, eye_colour, hair_melanin and so on.
        They set its skin nodes, which are made when it has none; a skin it shares with others becomes its own first. To
        change one part of the body only, put a skin node with that Part in the chain. A setting that has keyframes is keyed at
        ``frame`` (-1: where the simulation is). One undo step."""
        from ..core.nodegraph import NODE_TYPES

        self._takes_skin(name)
        if not isinstance(values, dict) or not values:
            raise _err("values must be a non-empty {slider: value} map")
        by: dict[str, dict] = {}
        for k, v in values.items():
            if k not in SLIDERS:
                raise _err(f"no skin slider {k!r}; they are {', '.join(SLIDERS)}")
            type_, param, _g = SLIDERS[k]
            spec = NODE_TYPES[type_].params[param]
            try:
                spec.check(k, _count(NODE_TYPES[type_].params, param, v))
            except (ValueError, TypeError) as e:
                raise _err(str(e)) from None
            by.setdefault(type_, {})[param] = v
        if any(k in values for k in ("tone", "undertone", "redness")):
            by["skin_tone"]["by"] = "tone"
        before = self._undo[-1] if self._undo else None
        with self._at_frame(frame):
            self._set_skin(name, by)
            self._one_step(before, f"skin of {name}")
            return self._read_skin(name)

    def apply_people(self, name: str, people: Any = "human", seed: int = 0, variation: float = 1.0, age: float = 30.0,
                     shape: bool = True, frame: float = -1) -> dict[str, Any]:  # fmt: skip
        """Draw a character's skin, marks, eyes and hair from a people, or from up to three blended ({"elf": 1, "european": 2}); see
        list_peoples. The same seed draws the same person; variation 0 gives the average. shape also moves the body sliders
        a people has (an orc's shoulders). Every value lands on the character's sliders, to change further. Settings that have
        keyframes are keyed at ``frame`` (-1: where the simulation is). One undo step."""
        self._takes_skin(name)
        if not 0 <= float(variation) <= 2 or not 1 <= float(age) <= 110:
            raise _err("variation is 0 to 2 and age 1 to 110")
        before = self._undo[-1] if self._undo else None
        try:
            with self._at_frame(frame):
                who = self._dress(name, people, int(seed), float(variation), float(age))
        except ValueError as e:
            raise _err(str(e)) from None
        if shape and who["shape"]:
            from splatchar.grown.creator import solve

            self._creator_publish(name, solve(self._genome(name), who["shape"])["genome"], f"shape {name}")
        self._one_step(before, f"people of {name}")
        return {**self.character_skin(name, frame), "drawn": who}

    def save_people(self, people: str, data: dict) -> dict[str, Any]:
        """Write a people of your own to your peoples folder (the scene is unchanged): ``people`` is its id, ``data`` what a people file
        holds (copy one of the files list_peoples names). A file with one of our ids is used in place of ours."""
        try:
            f = PE.save(people, data)
        except (ValueError, OSError) as e:
            raise _err(str(e)) from None
        return {"people": people, "file": str(f)}


def mix_of(people: Any) -> list[tuple[str, float]]:
    """A people's id, or {id: weight}, as a mix."""
    if isinstance(people, str) and people:
        return [(people, 1.0)]
    if not isinstance(people, dict) or not 1 <= len(people) <= 3:
        raise ValueError("people is an id, or one to three of them with weights: {\"elf\": 1, \"european\": 2}")
    out = []
    for k, w in people.items():
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not np.isfinite(w) or w < 0:
            raise ValueError(f"the weight of {k!r} must be a number of 0 or more")
        out.append((str(k), float(w)))
    return out
