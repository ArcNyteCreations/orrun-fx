# SPDX-License-Identifier: GPL-3.0-or-later
"""The skin nodes (docs/characters/SKIN.md). A ``skin`` wire carries a :class:`skin_recipe.Skin`: the layers of every node so
far. Character Skin at the end of the chain names the characters that wear it; ``worn`` finds each one's. Skin is only looks:
no skin node ever changes a simulation."""

from __future__ import annotations

import fnmatch
import threading
import zlib
from dataclasses import dataclass, replace

import numpy as np

from ..camera.nodes import LOOKS, _number
from ..core import nodegraph as G  # (first: loading it loads the node modules in their right order)
from ..core.nodegraph import GraphError, Socket, node
from ..core.params import ParamSpec
from . import peoples as PE
from . import skin_recipe as R
from .skin_optics import RANGES

SKIN_IN, SKIN_OUT = Socket("skin", "skin"), Socket("skin", "skin")
OUTPUT = "skin_output"
_SEED = 2**31 - 1


def _n(label, lo, hi, soft=None, step=0.01, dec=2, unit="", help="") -> ParamSpec:
    a, b = soft or (lo, hi)
    return ParamSpec(label, unit, lo, hi, a, b, step, dec, help=help)


def _whole(label, lo, hi, soft=None, help="") -> ParamSpec:
    a, b = soft or (lo, hi)
    return ParamSpec(label, "", lo, hi, a, b, 1, 0, integer=True, help=help)


def _pick(label, options, help="") -> ParamSpec:
    return ParamSpec(label, choices=tuple(options), help=help)


def _yes(label, help="") -> ParamSpec:
    return ParamSpec(label, toggle=True, help=help)


def _words(label, help="", most=400) -> ParamSpec:
    return ParamSpec(label, text=True, max_len=most, help=help)


def _colour(label, help="") -> ParamSpec:
    return ParamSpec(label, "", 0.0, 1.0, 0.0, 1.0, 0.01, 3, vector=True, help=help or "Red, green, blue")


PART = {"part": (_pick("Part", R.PARTS, "Where on the body; wire a value into Mask for any other place"), "whole body"),
        "amount": (_n("Amount", 0.0, 1.0, help="Fades the whole node in and out"), 1.0)}  # fmt: skip


def skin_node(name: str, label: str, settings: dict, wired=(), layer: str = "", first=False, summary="", version=1, upgrade=None):
    """Register a skin node. ``settings``: name -> (spec, default). ``wired``: numbers a value wire may give. ``layer``: the
    kind of layer it adds (it then has a part, an amount and a mask); otherwise the function gives back the changed skin."""
    settings = {**(PART if layer else {}), **settings}
    wired = (("amount", *wired) if layer else tuple(wired))  # fmt: skip
    sockets = ([] if first else [SKIN_IN]) + ([Socket("mask", "value")] if layer else []) + [Socket(k, "value") for k in wired]

    def register(fn):
        def cook(ctx, inputs, p):
            p = dict(p)
            for k in wired:
                if inputs.get(k) is not None:
                    p[k] = _number(ctx, k, inputs[k], settings[k][0])
            skin = inputs.get("skin") or R.Skin()
            if not layer:
                return {"skin": fn(ctx, skin, p)}
            fn(ctx, skin, p)
            over = not p.pop("instead", False)
            part, amount = p.pop("part"), float(p.pop("amount"))
            return {"skin": skin.with_layer(R.Layer(layer, p, part, amount, inputs.get("mask")), over)}

        cook.__doc__ = fn.__doc__
        node(name, label, "skin", "geometry", inputs=sockets, outputs=[SKIN_OUT], params={k: s for k, (s, _d) in settings.items()},
             defaults={k: d for k, (_s, d) in settings.items()}, summary=summary, version=version, upgrade=upgrade)(cook)  # fmt: skip
        return fn

    return register


@skin_node("skin_people", "People", {
    "people_1": (_words("People", "african, east_asian, european, middle_eastern, south_asian, southeast_asian, human, elf, orc, or a "
                        "file of your own (list_peoples)", 64), "human"),
    "weight_1": (_n("Share", 0.0, 1.0), 1.0),
    "people_2": (_words("Mixed with", most=64), ""), "weight_2": (_n("Share of the second", 0.0, 1.0), 0.0),
    "people_3": (_words("And with", most=64), ""), "weight_3": (_n("Share of the third", 0.0, 1.0), 0.0),
    "seed": (_whole("Person", 0, _SEED, (0, 100), "Another number draws another person"), 0),
    "variation": (_n("Variation", 0.0, 2.0, help="0 gives the average, 1 how much people differ"), 1.0),
    "age": (_n("Age", 1.0, 110.0, (18.0, 90.0), 1.0, 0, "years", "Age spots come with it from about 40"), 30.0),
}, wired=("weight_1", "weight_2", "weight_3", "variation", "age"), first=True,
    summary="{people_1}[ + {people_2}|people_2][ + {people_3}|people_3], person {seed}")  # fmt: skip
def _people(ctx, skin, p):
    """Draws a person from a people, or from two or three blended: skin tone, freckles, moles, eyes and hair. Nodes after it
    change what they set and leave the rest. Skin color does not tell peoples apart, so take these as starting points."""
    mix = [(p[f"people_{i}"].strip(), p[f"weight_{i}"]) for i in (1, 2, 3)]
    try:
        got = PE.skin_of(PE.draw_mix(mix, p["seed"], p["variation"]), p["seed"], p["age"])
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    return got


def _r(k: str, label: str, dec=3, help="") -> tuple:
    lo, hi = RANGES[k]
    return _n(label, lo, hi, (lo, hi), 0.001 if hi <= 0.5 else 0.01, dec, "mm" if k == "epidermis_mm" else "", help), R.TONE[k]


@skin_node("skin_tone", "Skin Tone", {
    "by": (_pick("Set by", ("tone", "pigments"), "Tone is one slider from the lightest to the darkest skin; Pigments sets what "
                 "skin is made of"), "tone"),
    "tone": (_n("Tone", 0.0, 1.0, help="0 lightest, 1 darkest, in even steps of lightness"), R.TONE["tone"]),
    "undertone": (_n("Undertone", -1.0, 1.0, help="Below 0 olive and cool, above 0 golden and warm"), 0.0),
    "redness": (_n("Redness", 0.0, 3.0, (0.3, 2.0), help="How much blood shows"), 1.0),
    "tan": (_n("Tan", 0.0, 1.0, help="Darkens the skin the sun reaches"), R.TONE["tan"]),
    "age": (_n("Age", 1.0, 110.0, (18.0, 90.0), 1.0, 0, "years", "Past 40 skin turns thinner and more uneven"), R.TONE["age"]),
    "unevenness": (_n("Unevenness", 0.0, 4.0, (0.0, 2.0), help="0 is perfectly even skin, 1 real skin"), 1.0),
    "veins": (_n("Veins", 0.0, 4.0, (0.0, 2.0)), 1.0),
    "melanin": _r("melanin", "Melanin", help="Set by pigments: the share of the epidermis that is pigment"),
    "eumelanin": _r("eumelanin", "Brown-black share", 2, "The rest is red-yellow pigment"),
    "blood": _r("blood", "Blood", 4),
    "oxygenation": _r("oxygenation", "Oxygen in the blood", 2, "Low looks blue"),
    "epidermis_mm": _r("epidermis_mm", "Epidermis"),
    "scatter": _r("scatter", "Scattering", 2),
}, wired=("tone", "undertone", "redness", "tan", "age", "unevenness", "veins"), layer="tone", summary="{part}: tone {tone}")  # fmt: skip
def _tone(ctx, skin, p):
    """The colour skin is born with, of the whole body or of one part. Several can follow each other: a tone for the body, a
    redder nose, darker elbows. Palms and soles stay light on dark skin by themselves."""


def _mark(kind: str, amount: tuple, size: tuple) -> dict:
    d = R.MARK[kind]
    k, spec = amount
    return {
        k: (spec, d[k]),
        "size": (_n("Size", 0.2, 60.0, size, 0.1, 2, "mm", "Across, of a middling one"), d["size"]),
        "variation": (_n("Variation", 0.0, 2.0, (0.0, 1.5), help="How much they differ in size and strength"), d["variation"]),
        "darkness": (_n("Strength", 0.0, 4.0, (0.0, 2.0)), d["darkness"]),
        "clumping": (_n("Clumping", 0.0, 1.0), d["clumping"]),
        "sun": (_n("Follows the sun", 0.0, 1.0, help="1 keeps them to skin the sun reaches, 0 spreads them evenly"), d["sun"]),
        "irregular": (_n("Ragged edges", 0.0, 1.0), d["irregular"]),
        "seed": (_whole("Seed", 0, _SEED, (0, 100), "Another number puts them elsewhere"), 0),
        "instead": (_yes(f"Instead of the {kind} so far", "Off adds to them"), False)}  # fmt: skip


_MARK_WIRES = ("size", "variation", "darkness", "clumping", "sun")


@skin_node("skin_freckles", "Freckles", _mark("freckles", ("density", _n("Density", 0.0, 60.0, (0.0, 15.0), 0.1, 2, "/cm²", "Where they are densest")), (0.5, 5.0)),
           wired=("density", *_MARK_WIRES), layer="freckles", summary="{part}: {density}/cm²")  # fmt: skip
def _freckles(ctx, skin, p):
    """Freckles, on any tone. By themselves they gather on the nose, the cheeks and the shoulders."""


@skin_node("skin_moles", "Moles", _mark("moles", ("count", _whole("How many", 0, 5000, (0, 150), "On the chosen part; a grown body has about 30")), (1.0, 8.0)),
           wired=("count", *_MARK_WIRES), layer="moles", summary="{part}: {count}")  # fmt: skip
def _moles(ctx, skin, p):
    """Moles, counted one by one. More of them keep the ones that are there."""


@skin_node("skin_spots", "Age Spots", _mark("age spots", ("count", _whole("How many", 0, 5000, (0, 300), "On the chosen part")), (2.0, 15.0)),
           wired=("count", *_MARK_WIRES), layer="age spots", summary="{part}: {count}")  # fmt: skip
def _spots(ctx, skin, p):
    """Flat brown spots that sun and years leave, on the backs of the hands and the face first."""


@skin_node("skin_pigment", "Skin Pigment", {
    "colour": (_colour("Color", "What the pigment lets through; the skin under it still shows"), R.PIGMENT["colour"]),
    "strength": (_n("Strength", 0.0, 1.0), 1.0),
    "patches": (_n("Patches", 0.0, 1.0, help="0 is even, 1 leaves it in blotches"), 0.0),
    "patch_mm": (_n("Patch size", 1.0, 500.0, (3.0, 150.0), 1.0, 1, "mm"), R.PIGMENT["patch_mm"]),
    "seed": (_whole("Seed", 0, _SEED, (0, 100), "Another number puts the patches elsewhere"), 0),
    "instead": (_yes("Instead of the pigment so far", "Off goes over it"), False)}, wired=("colour", "strength"), layer="pigment", summary="{part}: {strength}")  # fmt: skip
def _pigment(ctx, skin, p):
    """A pigment people don't have, in the outer skin: green, blue, violet. Tone, blood and marks show through it."""


@skin_node("skin_details", "People's Details", {
    "people_1": (_words("People", "A people, or a file of your own (list_peoples)", 64), "orc"), "weight_1": (_n("Share", 0.0, 1.0), 1.0),
    "people_2": (_words("Mixed with", most=64), ""), "weight_2": (_n("Share of the second", 0.0, 1.0), 0.0),
    "people_3": (_words("And with", most=64), ""), "weight_3": (_n("Share of the third", 0.0, 1.0), 0.0),
    "amount": (_n("Amount", 0.0, 1.0), 1.0), "seed": (_whole("Seed", 0, _SEED, (0, 100)), 0),
    "instead": (_yes("Instead of the details so far", "Off adds to them"), False),
}, wired=("weight_1", "weight_2", "weight_3", "amount"), summary="{people_1}[ + {people_2}|people_2][ + {people_3}|people_3]")  # fmt: skip
def _details(ctx, skin, p):
    """What a people has here or there beyond its tone and marks: an orc's dark blotches, pale palms and dark lips. The People node
    brings them by itself; this adds them to a skin made of separate nodes."""
    mix = [(p[f"people_{i}"].strip(), p[f"weight_{i}"]) for i in (1, 2, 3)]
    try:
        who = PE.blend([(PE.load(n), w) for n, w in mix if n and w > 0]) if any(n and w > 0 for n, w in mix) else {"details": []}
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    old = [y for y in skin.layers if not (p["instead"] and y.p.get("detail"))]
    return replace(skin, layers=(*old, *PE.details(who, p["seed"], p["amount"])))


@skin_node("skin_shine", "Skin Shine", {"roughness": (_n("Roughness", 0.05, 1.0, help="Lower is oilier"), 0.4)},
           wired=("roughness",), layer="shine", summary="{part}: roughness {roughness}")  # fmt: skip
def _shine(ctx, skin, p):
    """How shiny one part of the skin is: an oily nose, dry elbows, wet lips."""


def _files(run, node_id: str) -> str:
    """The peoples' files as they are now: saving one again draws its people anew."""
    p, out = run.params_of(node_id), []
    for i in (1, 2, 3):
        f = PE.path_of(str(p[f"people_{i}"]).strip())
        try:
            s = f.stat() if f is not None else None
        except OSError:
            s = None
        out.append(f"{f}:{s.st_mtime_ns}:{s.st_size}" if s else "")
    return "|".join(out)


G.KEY_EXTRA["skin_people"] = G.KEY_EXTRA["skin_details"] = _files
_S = R.SURFACE


_SURFACE = {
    "pores": (_n("Pores", 0.0, 2.0, help="How large they are: 0 none, 1 as measured"), _S["pores"]),
    "wrinkles": (_n("Fine wrinkles", 0.0, 3.0, (0.0, 2.0), help="The skin's fine lines and the creases of the hands: 0 none, 1 as measured. "
                    "Age deepens them"), _S["wrinkles"]),
    "roughness": (_n("Roughness", 0.05, 1.0), _S["roughness"]),
    "oiliness": (_n("Natural differences", 0.0, 3.0, (0.0, 2.0), help="How much the oily and the dry parts of a body differ; 0 is the same shine "
                    "everywhere"), _S["oiliness"]),
    "ior": (_n("IOR", 1.0, 3.0, (1.3, 1.6)), _S["ior"]),
    "specular": (_n("Specular level", 0.0, 1.0), _S["specular"]), "specular_tint": (_colour("Specular tint"), _S["specular_tint"]),
    "anisotropic": (_n("Anisotropy", 0.0, 1.0), _S["anisotropic"]),
    "scatter": (_n("Scatter distance", 0.25, 4.0, (0.5, 2.0), help="How far light travels under the skin: 1 as measured, more is waxier"), _S["scatter"]),
    "coat": (_n("Coat", 0.0, 1.0, help="The film of oil, or sweat"), _S["coat"]), "coat_roughness": (_n("Coat roughness", 0.0, 1.0), _S["coat_roughness"]),
    "coat_ior": (_n("Coat IOR", 1.0, 4.0, (1.3, 1.6)), _S["coat_ior"]), "coat_tint": (_colour("Coat tint"), _S["coat_tint"]),
    "sheen": (_n("Sheen", 0.0, 1.0, help="Peach fuzz seen from far away"), _S["sheen"]), "sheen_roughness": (_n("Sheen roughness", 0.0, 1.0), _S["sheen_roughness"]),
    "sheen_tint": (_colour("Sheen tint"), _S["sheen_tint"]),
    "film": (_n("Thin film", 0.0, 100000.0, (0.0, 1000.0), 1.0, 0, "nm", "Rainbow colors, as on oil or fish skin"), _S["film"]),
    "film_ior": (_n("Thin film IOR", 1.0, 3.0, (1.0, 2.0)), _S["film_ior"]),
}  # fmt: skip
_SURFACE_WIRED = ("pores", "wrinkles", "roughness", "oiliness", "scatter", "coat", "sheen", "film")
_DEFINITION = _n("Definition", 0.0, 3.0, (0.0, 2.0), help="How much close-up detail shows: deeper fine lines everywhere and, on the face, wider pores and the small "
                 "differences in color measured on scanned heads (1 is their middle). 0 leaves faint lines and an even face")


@skin_node("skin_surface", "Skin Surface", {"definition": (_DEFINITION, 1.0), **_SURFACE}, wired=("definition", *_SURFACE_WIRED),
           summary="Definition {definition}, roughness {roughness}", version=2,
           upgrade=lambda p: {**p, "definition": 0.0})  # fmt: skip
@skin_node("skin_surface", "Skin Surface", _SURFACE, wired=_SURFACE_WIRED, summary="Roughness {roughness}")
def _surface(ctx, skin, p):
    """The surface of the whole skin, with the settings Blender's Principled BSDF has for it."""
    return replace(skin, surface={**skin.surface, **p})


_E = R.EYES
_CURL = "0 straight, 0.3 wavy, 0.6 curly, 1 tight coils"


@skin_node("skin_eyes", "Eyes", {
    "colour": (_colour("Color", "The iris"), _E["colour"]), "white": (_colour("White"), _E["white"]),
    "pupil_mm": (_n("Pupil", 1.5, 8.0, (2.0, 7.0), 0.1, 1, "mm", "Wide in the dark"), _E["pupil_mm"]),
}, wired=("colour", "white", "pupil_mm"), summary="Pupil {pupil_mm} mm")  # fmt: skip
def _eyes(ctx, skin, p):
    """The colour of the eyes and how wide the pupils are."""
    return replace(skin, eyes={**skin.eyes, **p})


@skin_node("skin_hair", "Natural Hair", {
    "melanin": (_n("Melanin", 0.0, 1.0, help="0 white, 0.2 blond, 0.5 brown, 0.9 black"), 0.82),
    "redness": (_n("Redness", 0.0, 1.0, help="0 ash, 1 ginger"), 0.2),
    "curl": (_n("Curl", 0.0, 1.0, help=_CURL), 0.0)}, wired=("melanin", "redness", "curl"), summary="Melanin {melanin}, redness {redness}, curl {curl}")  # fmt: skip
def _hair(ctx, skin, p):
    """The hair that goes with this skin. Wire the skin into Hair Color and Curl to give it to a groom."""
    return replace(skin, hair={**skin.hair, **p})


@node(OUTPUT, "Character Skin", "skin", "output", inputs=[SKIN_IN], outputs=[SKIN_OUT],
      params={"character": _words("Characters", "Who wears it: names with commas between; crowd* is every name that starts with crowd", 8000),
              "each": _yes("Everyone different", "Each character is another person from the same nodes"),
              "detail_mm": _n("Detail", 0.5, 4.0, (0.7, 2.0), 0.1, 2, "mm", "The skin's smallest feature in renders; finer needs more memory"),
              "seed": _whole("Seed", 0, _SEED, (0, 100), "Where the skin's natural unevenness falls")},
      defaults={"character": "", "each": False, "detail_mm": 1.0, "seed": 0}, summary="The skin[ of {character}]")  # fmt: skip
def _output(ctx, inputs, p):
    """Puts a skin on characters made in the creator. One can dress a whole crowd."""
    if inputs.get("skin") is None:
        raise GraphError(f"node {ctx.node_id!r}: wire a skin into it (start with People or Skin Tone)")
    return {"skin": inputs["skin"]}


# -- hair --------------------------------------------------------------------------------------------------------------
HAIR = {"melanin": (_n("Melanin", 0.0, 1.0, help="0 white, 0.2 blond, 0.5 brown, 0.9 black. A wired skin sets it"), 0.5),
        "redness": (_n("Redness", 0.0, 1.0, help="0 ash, 1 ginger. A wired skin sets it"), 0.2),
        "grey": (_n("Gray hairs", 0.0, 1.0, help="The share of hairs that have lost their pigment"), 0.0),
        "random_colour": (_n("Random color", 0.0, 1.0, help="How much one hair differs from the next"), 0.1),
        "roughness": (_n("Roughness", 0.0, 1.0), 0.3), "radial_roughness": (_n("Radial roughness", 0.0, 1.0), 0.3),
        "random_roughness": (_n("Random roughness", 0.0, 1.0), 0.0),
        "offset": (_n("Offset", -45.0, 45.0, (0.0, 10.0), 0.1, 1, "°", "How the scales on a hair tilt"), 2.0),
        "curl": (_n("Curl", 0.0, 1.0, help=_CURL + ". A wired skin sets it. The hair keeps its length, so it reaches less far"), 0.0),
        "seed": (_whole("Seed", 0, _SEED, (0, 100)), 0)}  # fmt: skip


HAIR_ATTRS = ("melanin", "melanin_redness", "hair_roughness", "hair_radial_roughness", "hair_tilt")  # as the renderer takes them


@node("hair_colour", "Hair Color and Curl", "hair", "geometry", inputs=[Socket("fibres", "geometry"), SKIN_IN], outputs=[Socket("fibres", "geometry")],
      params={k: s for k, (s, _d) in HAIR.items()}, defaults={k: d for k, (_s, d) in HAIR.items()},
      summary="Melanin {melanin}, redness {redness}")  # fmt: skip
def _hair_colour(ctx, inputs, p):
    """Colours grown fibres by their pigment, as Blender's Principled Hair does, sets how they shine and curls them. It goes after
    a simulation."""
    from ..hair.curl import curl
    from ..hair.pigment import preview_colour
    from ..hair.strands import Strands

    g = inputs.get("fibres")
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: wire fibres into it (Groom Fibres makes them)")
    g = g.copy()
    n = g.count("prim")
    if not n:
        return {"fibres": g}
    skin = inputs.get("skin")
    own = {**p, **(skin.hair if skin is not None else {})}
    if own["curl"] > 0:
        try:
            g = curl(Strands.from_geometry(g), own["curl"], int(p["seed"])).to_geometry()
        except ValueError as e:
            raise GraphError(f"node {ctx.node_id!r}: {e}") from None
        n = g.count("prim")
    u = np.random.default_rng([int(p["seed"]), 0x4A1]).random((n, 4))
    mel = np.clip(own["melanin"] * (1 + p["random_colour"] * (2 * u[:, 0] - 1)), 0, 1)
    mel = np.where(u[:, 1] < p["grey"], 0.03 * mel, mel)
    red = np.clip(own["redness"] * (1 + p["random_colour"] * (2 * u[:, 2] - 1)), 0, 1)
    vary = 1 + p["random_roughness"] * (2 * u[:, 3] - 1)
    for k, v in (("melanin", mel), ("melanin_redness", red), ("hair_roughness", np.clip(p["roughness"] * vary, 0, 1)),
                 ("hair_radial_roughness", np.clip(p["radial_roughness"] * vary, 0, 1)), ("hair_tilt", np.full(n, float(p["offset"])))):  # fmt: skip
        g.set_attrib("prim", k, v)
    count = np.diff(g.prim_start)
    of = np.repeat(np.arange(n), count)
    along = (np.arange(len(of)) - g.prim_start[:-1][of]) / np.maximum(count[of] - 1, 1)
    # preview_colour takes one pigment, so a few steps of it
    steps = np.linspace(0, 1, 33)
    table = np.stack([preview_colour(float(m), float(np.median(red)), np.zeros(1))[0] for m in steps])
    cd = np.stack([np.interp(mel[of], steps, table[:, k]) for k in range(3)], 1) * (1 + 0.25 * along[:, None])
    out = np.zeros((g.count("point"), 3))
    out[g.vertex_point] = np.clip(cd, 0, 1)
    g.set_attrib("point", "Cd", out)
    return {"fibres": g}


KINDS = ("skin_people", "skin_tone", "skin_freckles", "skin_moles", "skin_spots", "skin_pigment", "skin_details", "skin_shine",
         "skin_surface",          "skin_eyes", "skin_hair", OUTPUT)  # fmt: skip
LOOKS.update(KINDS)


# -- who wears what ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Worn:
    """A character's skin at one frame. ``extra`` tells masks apart, which have no other name."""

    skin: R.Skin
    node: str = ""
    seed: int = 0
    extra: str = ""
    detail_mm: float = 1.0


def outputs(graph: dict | None) -> dict[str, dict]:
    """The Character Skin nodes that have a skin wired in: id -> settings."""
    if not graph:
        return {}
    found = {k: v["params"] for k, v in graph.get("nodes", {}).items() if v.get("type") == OUTPUT and not v.get("flags", {}).get("bypass")}
    if not found:
        return {}
    wired = {e["to"] for e in graph.get("links", ())}
    return {k: found[k] for k in sorted(found) if k in wired}


def wearers(params: dict, names) -> list[str]:
    text = str(params.get("character", "")).strip()
    if text in names:  # one character, whatever is in its name
        return [text]
    asked = [a.strip() for a in text.split(",") if a.strip()]
    return [n for n in names if f", {n}, " in f", {text}, " or any(fnmatch.fnmatchcase(n, a) for a in asked)]


def own_seed(seed: int, name: str) -> int:
    """A seed that is this character's own, where a skin says everyone is different."""
    return (int(seed) + zlib.crc32(name.encode()) % 1_000_003) % _SEED


_cache: dict = {}
_lock = threading.Lock()


def _evaluate(part: dict, node: str, frame: float, fps: float) -> tuple[R.Skin, str]:
    from ..core.nodegraph import Cooked, _Run

    g = G.Graph(part)
    with _lock:
        if len(_cache) > 512:
            _cache.clear()
        cache = dict(_cache)
    skin = g.evaluate(node, cache, frame, fps, workers=1)["skin"]
    with _lock:
        _cache.update(cache)
    return skin, _Run(g, cache, Cooked(), frame, fps).key(node) if skin.masked else ""


def worn(graph: dict | None, names, frame: float = 0.0, fps: float = 24.0) -> dict[str, Worn | GraphError]:
    """What each of the characters ``names`` wears at a frame, by its Character Skin node (of several, the one that dresses
    the fewest); the error where a node can't work. A character no node names is not in it."""
    from ..camera.solve import _upstream

    out: dict[str, Worn | GraphError] = {}
    found = [(k, p, wearers(p, names)) for k, p in outputs(graph).items()]
    for k, p, all_ in sorted(found, key=lambda f: len(f[2])):
        who = [n for n in all_ if n not in out]
        if not who:
            continue
        part = _upstream(graph, k)  # ty: ignore[invalid-argument-type]
        for n in who:
            seed = int(p.get("seed", 0))
            mine = part
            if p.get("each"):
                seed = own_seed(seed, n)
                mine = {**part, "nodes": {i: {**v, "params": {**v["params"], "seed": own_seed(v["params"]["seed"], n)}}
                                          if v["type"] in KINDS and "seed" in v["params"] else v
                                          for i, v in part["nodes"].items()}}  # fmt: skip
            try:
                skin, extra = _evaluate(mine, k, frame, fps)
            except GraphError as e:
                out[n] = e
                continue
            out[n] = Worn(skin, k, seed, extra, float(p.get("detail_mm", 1.0)))
    return out
