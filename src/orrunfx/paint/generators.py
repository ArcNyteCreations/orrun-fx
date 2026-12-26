# SPDX-License-Identifier: GPL-3.0-or-later
"""Generators: mask recipes with settings a person turns (Substance's generators, made from the field's own
bakes, so they follow every sculpt or edit with no bake step).

A generator mask is ``{"kind": "generator", "params": {"type": ..., settings}, "op", "invert", "opacity"}``. It is
kept as written in the stack (so its settings stay editable) and expanded into P1's mask kinds at compile time
(``expand``): one mask takes the generator's op, opacity and invert itself; several are a group (between two marker
masks, paint.slang ops 8 and 9), worked out on their own and then put on the layer's mask by those settings, once.
"""

from __future__ import annotations

import copy

GENERATORS: dict[str, tuple[str, dict]] = {
    "edge_wear": ("Worn edges: convex edges, broken up by noise", {
        "amount": 0.5, "sharpness": 0.5, "breakup": 0.6, "scale": 0.02, "seed": 0}),
    "dirt": ("Dirt in occluded corners and creases, broken up by noise", {
        "amount": 0.5, "spread": 0.5, "breakup": 0.5, "scale": 0.05, "seed": 1}),
    "dust": ("Dust settled on surfaces facing up, less in the open", {
        "amount": 0.5, "direction": [0.0, 0.0, 1.0], "spread": 0.5, "breakup": 0.4, "scale": 0.03, "seed": 2}),
    "cavity_grime": ("Grime in fine cracks and panel gaps", {"amount": 0.6, "contrast": 0.5}),
    "position": ("A gradient along an axis (bottom to top by default)", {
        "axis": [0.0, 0.0, 1.0], "start": None, "end": None, "contrast": 0.0}),
    "world_normal": ("Surfaces facing a direction", {"direction": [0.0, 0.0, 1.0], "spread": 0.5}),
    "id": ("A named face, edge, corner or part (Edit mode's names)", {"name": "", "width": 0.002}),
    "drips": ("Runs of rust, rain or paint down the sides", {
        "amount": 0.5, "length": 0.05, "width": 0.004, "direction": [0.0, 0.0, -1.0], "wander": 0.3, "seed": 3}),
    "thickness": ("Thin parts (light shows through, edges of ears and fins)", {"amount": 0.5}),
}


def _num(p: dict, k: str, lo: float, hi: float) -> float:
    try:
        v = float(p[k])
    except (TypeError, ValueError):
        raise ValueError(f"generator setting {k} must be a number") from None
    if not lo <= v <= hi:
        raise ValueError(f"generator setting {k} must be {lo:g} to {hi:g}")
    return v


def settings(gen: dict) -> dict:
    """A generator's settings with its defaults filled in; ValueError says what is wrong."""
    t = gen.get("type")
    if t not in GENERATORS:
        raise ValueError(f"generator type {t!r}: use one of {', '.join(GENERATORS)}")
    p = {**copy.deepcopy(GENERATORS[t][1]), **{k: v for k, v in gen.items() if k != "type"}}
    for k in ("amount", "sharpness", "breakup", "spread", "contrast", "wander"):
        if k in p:
            _num(p, k, 0.0, 1.0)
    if "scale" in p:
        _num(p, "scale", 1e-5, 100.0)
    for k in ("length", "width"):
        if k in p and t == "drips":
            _num(p, k, 1e-5, 100.0)
    return p


def expand(mask: dict) -> list[dict]:
    """A generator mask dict -> P1 mask dicts (the paint core's ``Mask`` fields)."""
    gen = mask.get("params", {})
    t = gen.get("type")
    p = settings(gen)
    head = {k: mask[k] for k in ("op", "invert", "opacity", "enabled") if k in mask}

    def noise(breakup):
        lo = 0.5 - 0.5 * breakup
        return {"kind": "noise", "params": {"scale": p["scale"], "octaves": 4, "roughness": 0.55, "seed": int(p["seed"])},
                "lo": lo, "hi": min(lo + 0.35 + 0.3 * (1 - breakup), 1.0), "contrast": 0.6 * breakup}

    if t == "edge_wear":
        a, sh = p["amount"], p["sharpness"]
        lo = 0.05 + 0.5 * (1.0 - a)
        out = [{"kind": "curvature", "params": {"side": "convex"}, "lo": lo, "hi": min(lo + 0.05 + 0.4 * (1 - sh), 1.0),
                "contrast": sh}]
        if p["breakup"] > 0:
            out.append(noise(p["breakup"]))
    elif t == "dirt":
        a, sp = p["amount"], p["spread"]
        out = [{"kind": "ao", "params": {"occluded": True}, "lo": 0.05 + 0.5 * (1 - sp) * (1 - a),
                "hi": 0.35 + 0.6 * (1 - a), "contrast": 0.3},
               {"kind": "cavity", "params": {}, "op": "max", "lo": 0.0, "hi": 1.0 - 0.6 * a}]
        if p["breakup"] > 0:
            out.append(noise(p["breakup"]))
    elif t == "dust":
        a, sp = p["amount"], p["spread"]
        out = [{"kind": "facing", "params": {"direction": list(p["direction"]), "power": 0.5 + 6.0 * (1 - sp)},
                "lo": 0.2 * (1 - a), "hi": 1.0 - 0.5 * a},
               {"kind": "ao", "params": {"occluded": False}, "lo": 0.2, "hi": 0.9}]
        if p["breakup"] > 0:
            out.append(noise(p["breakup"]))
    elif t == "cavity_grime":
        out = [{"kind": "cavity", "params": {}, "lo": 0.0, "hi": max(1.0 - p["amount"], 0.02),
                "contrast": p["contrast"]}]
    elif t == "position":
        q = {"axis": list(p["axis"])}
        if p.get("start") is not None:
            q["start"] = float(p["start"])
        if p.get("end") is not None:
            q["end"] = float(p["end"])
        out = [{"kind": "height", "params": q, "contrast": p["contrast"]}]
    elif t == "world_normal":
        out = [{"kind": "facing", "params": {"direction": list(p["direction"]), "power": 0.5 + 8.0 * (1 - p["spread"])}}]
    elif t == "drips":
        run = {k: p[k] for k in ("amount", "length", "width", "wander", "seed")}
        d = [float(x) for x in p["direction"]]
        out = [{"kind": "texture", "params": {"source": {"tex": {"op": "drips", "direction": d, **run}}}}]
    elif t == "id":
        if not p.get("name"):
            raise ValueError("an id generator needs the feature or part name (field_features lists them)")
        out = [{"kind": "feature", "params": {"name": str(p["name"]), "width": float(p["width"])}}]
    else:  # thickness
        out = [{"kind": "thickness", "params": {}, "invert": True, "lo": 0.5 * (1 - p["amount"]), "hi": 1.0}]
    if len(out) > 1:
        return [{"kind": "constant", "params": {"group": "start"}}, *out,
                {**head, "kind": "constant", "params": {"group": "end"}}]
    first = {**out[0], **head}
    if head.get("invert"):
        first["invert"] = not out[0].get("invert", False)
    return [first]


def expand_masks(masks: list) -> list:
    """A layer's mask dicts with every generator expanded (other masks as they are)."""
    out = []
    for m in masks or []:
        if isinstance(m, dict) and m.get("kind") == "generator":
            exp = expand(m)  # raises on bad settings, switched off or not
            out += exp if m.get("enabled", True) else []
        else:
            out.append(m)
    return out
