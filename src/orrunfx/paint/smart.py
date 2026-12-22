# SPDX-License-Identifier: GPL-3.0-or-later
"""Smart materials and the shelf.

Built-ins: splatchar's ten (brushed and machined metals, worn paint, rust, dust, dirt, skin) plus ten made for
fields here, built from fills and generators (paint.generators), so their wear follows the shape. All are our own
recipes (no Substance assets). The **shelf** is a folder of the person's own smart materials and smart masks
(``~/.orrunfx/paint/shelf``, or ``ORRUNFX_PAINT_SHELF``), saved from any layers or masks with ``paint_save_smart``;
a shelf item is JSON ``{"format": "orrunfx-paint-shelf", "kind": "material" | "mask", "description", "layers" |
"masks"}``.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

SHELF_FORMAT = "orrunfx-paint-shelf"


def _c(*srgb) -> list:
    from splatchar.paint.colors import srgb_to_acescg

    return [round(float(v), 5) for v in srgb_to_acescg([list(srgb)])[0]]


def _gen(t: str, **kw) -> dict:
    return {"kind": "generator", "params": {"type": t, **kw}}


def _noise(scale, lo, hi, seed=0, octaves=4) -> dict:
    return {"noise": {"scale": scale, "octaves": octaves, "roughness": 0.55, "seed": seed}, "lo": lo, "hi": hi}


def _builtins() -> dict[str, tuple[str, list]]:
    return {
        "gold": ("Polished gold with faint wear in the cavities", [
            {"name": "Gold", "channels": {"albedo": {"value": _c(1.0, 0.77, 0.34)}, "metal": {"value": 1.0},
                                          "roughness": _noise(0.03, 0.12, 0.22)}},
            {"name": "Tarnish", "opacity": 0.6, "channels": {"albedo": {"value": _c(0.45, 0.33, 0.15)},
                                                               "roughness": {"value": 0.45}},
             "masks": [_gen("dirt", amount=0.35, breakup=0.6, scale=0.02)]}]),
        "copper_patina": ("Copper with green patina gathering in the hollows", [
            {"name": "Copper", "channels": {"albedo": {"value": _c(0.95, 0.64, 0.54)}, "metal": {"value": 1.0},
                                            "roughness": _noise(0.04, 0.2, 0.35)}},
            {"name": "Patina", "channels": {"albedo": _noise(0.05, 0.0, 1.0, 3) | {"lo": _c(0.25, 0.55, 0.45),
                                                                                    "hi": _c(0.45, 0.7, 0.6)},
                                            "metal": {"value": 0.0}, "roughness": {"value": 0.8}},
             "masks": [_gen("dirt", amount=0.6, breakup=0.5, scale=0.04)]}]),
        "chrome": ("Mirror chrome", [
            {"name": "Chrome", "channels": {"albedo": {"value": _c(0.96, 0.96, 0.97)}, "metal": {"value": 1.0},
                                            "roughness": {"value": 0.04}}}]),
        "painted_plastic": ("Glossy painted plastic with soft scuffs on the edges", [
            {"name": "Plastic", "channels": {"albedo": {"value": _c(0.75, 0.12, 0.1)}, "metal": {"value": 0.0},
                                             "roughness": _noise(0.05, 0.25, 0.35)}},
            {"name": "Scuffs", "channels": {"roughness": {"value": 0.6}},
             "masks": [_gen("edge_wear", amount=0.4, breakup=0.7, scale=0.01)]}]),
        "rubber": ("Matte black rubber, dusty on top", [
            {"name": "Rubber", "channels": {"albedo": {"value": _c(0.05, 0.05, 0.05)}, "metal": {"value": 0.0},
                                            "roughness": _noise(0.01, 0.75, 0.9),
                                            "normal": {"bump": {"scale": 0.002, "octaves": 2, "strength": 0.15}}}},
            {"name": "Dust", "opacity": 0.5, "channels": {"albedo": {"value": _c(0.45, 0.42, 0.38)},
                                                           "roughness": {"value": 0.95}},
             "masks": [_gen("dust", amount=0.4)]}]),
        "leather": ("Dyed leather: grain, darker creases, worn lighter edges", [
            {"name": "Leather", "channels": {"albedo": {"value": _c(0.36, 0.2, 0.11)}, "metal": {"value": 0.0},
                                             "roughness": _noise(0.004, 0.45, 0.65),
                                             "normal": {"bump": {"scale": 0.0025, "octaves": 3, "strength": 0.35}}}},
            {"name": "Creases", "channels": {"albedo": {"value": _c(0.18, 0.1, 0.05)}},
             "masks": [_gen("cavity_grime", amount=0.6)]},
            {"name": "Worn edges", "channels": {"albedo": {"value": _c(0.55, 0.36, 0.22)}, "roughness": {"value": 0.4}},
             "masks": [_gen("edge_wear", amount=0.45, breakup=0.5, scale=0.01)]}]),
        "varnished_wood": ("Varnished wood: warm grain under a clear coat", [
            {"name": "Wood", "channels": {
                "albedo": _noise(0.08, 0.0, 1.0, 5, 5) | {"lo": _c(0.42, 0.24, 0.12), "hi": _c(0.62, 0.4, 0.22)},
                "metal": {"value": 0.0}, "roughness": {"value": 0.35}, "coat": {"value": 1.0},
                "normal": {"bump": {"scale": 0.01, "octaves": 3, "strength": 0.08}}}}]),
        "concrete": ("Cast concrete with pores, stains running down and dirty corners", [
            {"name": "Concrete", "channels": {
                "albedo": _noise(0.2, 0.0, 1.0, 7) | {"lo": _c(0.52, 0.51, 0.49), "hi": _c(0.66, 0.65, 0.62)},
                "metal": {"value": 0.0}, "roughness": {"value": 0.9},
                "normal": {"bump": {"scale": 0.003, "octaves": 3, "strength": 0.3}}}},
            {"name": "Grime", "opacity": 0.8, "channels": {"albedo": {"value": _c(0.3, 0.29, 0.27)}},
             "masks": [_gen("dirt", amount=0.55, breakup=0.6, scale=0.1)]}]),
        "chipped_paint": ("Painted steel chipped back to bare metal on the edges", [
            {"name": "Steel", "channels": {"albedo": {"value": _c(0.56, 0.57, 0.58)}, "metal": {"value": 1.0},
                                           "roughness": _noise(0.01, 0.3, 0.45)}},
            {"name": "Paint", "channels": {"albedo": {"value": _c(0.16, 0.3, 0.2)}, "metal": {"value": 0.0},
                                           "roughness": {"value": 0.5}},
             "masks": [_gen("edge_wear", amount=0.55, sharpness=0.8, breakup=0.8, scale=0.015, invert=True)]}]),
        "glazed_ceramic": ("Glazed ceramic: glossy coat, glaze pooling darker in the hollows", [
            {"name": "Ceramic", "channels": {"albedo": {"value": _c(0.85, 0.86, 0.82)}, "metal": {"value": 0.0},
                                             "roughness": {"value": 0.08}, "coat": {"value": 1.0}}},
            {"name": "Pooled glaze", "opacity": 0.7, "channels": {"albedo": {"value": _c(0.35, 0.45, 0.55)}},
             "masks": [_gen("cavity_grime", amount=0.5, contrast=0.3)]}]),
    }


# a generator's "invert" belongs to its mask dict, not its settings
def _fix(layers: list) -> list:
    out = copy.deepcopy(layers)
    for ly in out:
        for m in ly.get("masks", []):
            if m.get("kind") == "generator" and "invert" in m["params"]:
                m["invert"] = bool(m["params"].pop("invert"))
    return out


def builtin_names() -> dict[str, str]:
    """Every built-in smart material and its one line (splatchar's and ours)."""
    from splatchar.paint.smart import SMART_MATERIALS

    out = {k: v[0] for k, v in SMART_MATERIALS.items()}
    out.update({k: v[0] for k, v in _builtins().items()})
    return out


def shelf_dir() -> Path:
    return Path(os.environ.get("ORRUNFX_PAINT_SHELF") or Path.home() / ".orrunfx" / "paint" / "shelf")


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_")
    if not s or len(s) > 64:
        raise ValueError("a shelf name is 1 to 64 letters, digits, - or _")
    return s


def shelf_items() -> dict[str, dict]:
    """The person's shelf: name -> {"kind", "description"}."""
    d = shelf_dir()
    out = {}
    if d.is_dir():
        for f in sorted(d.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("format") == SHELF_FORMAT:
                out[f.stem] = {"kind": data.get("kind", "material"), "description": str(data.get("description", ""))}
    return out


def save(name: str, kind: str, items: list, description: str = "") -> Path:
    if kind not in ("material", "mask"):
        raise ValueError("kind is material or mask")
    d = shelf_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{_slug(name)}.json"
    body = {"format": SHELF_FORMAT, "kind": kind, "description": str(description)[:300],
            ("layers" if kind == "material" else "masks"): items}
    path.write_text(json.dumps(body, indent=1), encoding="utf-8")
    return path


def shelf_masks(name: str) -> list:
    path = shelf_dir() / f"{_slug(name)}.json"
    if not path.is_file():
        raise ValueError(f"no smart mask {name!r} on the shelf")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("kind") != "mask":
        raise ValueError(f"{name!r} on the shelf is a smart material, not a mask")
    return list(data.get("masks", []))


def material_layers(name: str) -> list[dict]:
    """A smart material's layers as stack dicts: one of ours, a shelf item, or splatchar's built-ins."""
    ours = _builtins()
    if name in ours:
        return _fix(ours[name][1])
    try:
        path = shelf_dir() / f"{_slug(name)}.json"
    except ValueError:
        path = None
    if path is not None and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("kind") != "material":
            raise ValueError(f"{name!r} on the shelf is a smart mask: add it with paint_add_mask")
        return list(data.get("layers", []))
    from splatchar.paint.layers import layers_to_json
    from splatchar.paint.smart import smart_material_layers

    stack, arrays = layers_to_json(smart_material_layers(str(name)))
    if arrays:
        raise ValueError(f"smart material {name!r} carries images; it can't go on bricks yet")
    return stack
