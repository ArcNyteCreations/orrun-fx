# SPDX-License-Identifier: GPL-3.0-or-later
"""Rock presets: named shapes and looks to start from. Each is a RockSpec and a RockLook as plain values, with the
detail cell that suits its size."""

from __future__ import annotations

from .bricks import RockLook
from .shape import RockSpec
from .types import TYPES

# name: (label, group, {shape settings}, {look settings}, detail cell in metres)
_P: dict[str, tuple] = {}


def _add(name, label, group, form, kind, size, cell, look=None, **kw):
    if form in ("boulder", "slab", "pile"):
        kw.setdefault("cuts", 1.8)
    if group in ("Boulders", "Slabs"):  # seen from close by: chips and hollows of a hand's width, and cells that hold them
        kw.setdefault("rough", 1.7)
        look, cell = {"depth": 1.6, **(look or {})}, round(cell / 1.5, 4)
    _P[name] = (label, group, {"form": form, "kind": kind, "size": size, **kw}, look or {}, cell)


# boulders
_add("granite_boulder", "Granite boulder", "Boulders", "boulder", "granite", (2.0, 1.5, 1.2), 0.016)
_add("granite_tor_block", "Rounded granite block", "Boulders", "boulder", "granite", (2.6, 2.1, 1.7), 0.02, {"lichen": 0.35}, round=1.7)
_add("mossy_boulder", "Mossy forest boulder", "Boulders", "boulder", "granite", (1.8, 1.4, 1.0), 0.015, {"moss": 0.65, "dirt": 0.4}, round=1.3)
_add("snowy_boulder", "Snow-capped boulder", "Boulders", "boulder", "gneiss", (2.0, 1.6, 1.2), 0.016, {"snow": 0.55})
_add("basalt_boulder", "Sharp basalt boulder", "Boulders", "boulder", "basalt", (1.6, 1.2, 0.9), 0.014, seed=4)
_add("sandstone_boulder", "Layered sandstone boulder", "Boulders", "boulder", "sandstone", (2.2, 1.7, 1.2), 0.018, {"dirt": 0.35, "fill": "sand"})
_add("limestone_boulder", "Pitted limestone boulder", "Boulders", "boulder", "limestone", (1.8, 1.4, 1.1), 0.015, pits=1.4)
_add("marble_block", "Broken marble block", "Boulders", "boulder", "marble", (1.6, 1.1, 0.9), 0.014, {"dirt": 0.1, "lichen": 0.0}, cuts=1.0)
_add("gneiss_boulder", "Banded gneiss boulder", "Boulders", "boulder", "gneiss", (2.0, 1.4, 1.1), 0.016)
_add("tuff_boulder", "Crumbling tuff boulder", "Boulders", "boulder", "tuff", (1.8, 1.5, 1.2), 0.016)
_add("slate_boulder", "Split slate boulder", "Boulders", "boulder", "slate", (1.8, 1.3, 0.7), 0.014, dip=20.0)
_add("lichen_boulder", "Lichen-covered boulder", "Boulders", "boulder", "gneiss", (1.7, 1.3, 1.0), 0.015, {"lichen": 0.75}, seed=9)
_add("giant_erratic", "Giant glacial erratic", "Boulders", "boulder", "granite", (7.0, 5.0, 4.5), 0.05, {"lichen": 0.3, "moss": 0.25}, round=1.2)
_add("frost_shattered", "Frost-shattered block", "Boulders", "boulder", "gneiss", (1.8, 1.2, 1.0), 0.015, {"snow": 0.2}, cuts=2.0, round=0.2, rough=1.3)
# small stones
_add("river_pebble", "River pebble", "Small stones", "pebble", "granite", (0.12, 0.09, 0.06), 0.0012, {"dirt": 0.0, "lichen": 0.0}, rough=0.25)
_add("river_cobble", "River cobble", "Small stones", "pebble", "gneiss", (0.28, 0.2, 0.14), 0.0025, {"dirt": 0.05, "lichen": 0.0}, rough=0.35)
_add("beach_cobble", "Basalt beach cobble", "Small stones", "pebble", "basalt", (0.25, 0.2, 0.12), 0.0025, {"dirt": 0.0, "lichen": 0.0}, rough=0.3)
_add("marble_pebble", "Marble pebble", "Small stones", "pebble", "marble", (0.1, 0.07, 0.05), 0.001, {"dirt": 0.0, "lichen": 0.0}, rough=0.2)
_add("gravel_shard", "Sharp gravel shard", "Small stones", "boulder", "basalt", (0.09, 0.06, 0.04), 0.0009, {"dirt": 0.1, "lichen": 0.0}, cuts=1.5, round=0.2)
_add("scree_stone", "Scree stone", "Small stones", "boulder", "slate", (0.4, 0.28, 0.12), 0.0035, {"lichen": 0.05}, round=0.5)
# slabs
_add("granite_slab", "Granite slab", "Slabs", "slab", "granite", (3.0, 2.0, 0.5), 0.022)
_add("slate_slab", "Slate slab", "Slabs", "slab", "slate", (2.0, 1.3, 0.22), 0.014)
_add("sandstone_flag", "Sandstone flagstone", "Slabs", "slab", "sandstone", (2.0, 1.5, 0.3), 0.014, {"fill": "sand"})
_add("limestone_ledge", "Limestone ledge", "Slabs", "slab", "limestone", (4.0, 2.4, 0.8), 0.03)
_add("standing_stone", "Standing stone", "Slabs", "slab", "gneiss", (1.2, 0.6, 3.6), 0.024, {"lichen": 0.45, "moss": 0.2})
# spires and stacks
_add("granite_spire", "Granite needle", "Spires and stacks", "spire", "granite", (5.0, 4.5, 14.0), 0.08, joints=2.2)
_add("slate_spire", "Slate pinnacle", "Spires and stacks", "spire", "slate", (3.5, 3.0, 9.0), 0.055, joints=1.6, dip=60.0)
_add("limestone_pinnacle", "Limestone pinnacle", "Spires and stacks", "spire", "limestone", (4.0, 4.0, 11.0), 0.065, joints=1.8, pits=1.5)
_add("sandstone_hoodoo", "Sandstone hoodoo", "Spires and stacks", "stack", "sandstone", (3.2, 3.0, 8.0), 0.05, {"fill": "sand"}, joints=0.0, layering=2.2, bed_size=0.6)
_add("tuff_tower", "Tuff fairy chimney", "Spires and stacks", "spire", "tuff", (4.0, 4.0, 9.0), 0.055, {"fill": "sand"}, joints=0.0, round=1.3)
_add("sea_stack", "Sea stack", "Spires and stacks", "stack", "sandstone", (7.0, 6.0, 16.0), 0.09, {"lichen": 0.25}, joints=2.0)
_add("basalt_stack", "Basalt sea stack", "Spires and stacks", "stack", "basalt", (7.0, 6.5, 12.0), 0.08, joints=1.2)
_add("balanced_tor", "Granite tor", "Spires and stacks", "stack", "granite", (5.0, 4.5, 6.0), 0.045, {"lichen": 0.3}, joints=2.0, round=1.6, crack=2.0)
# arches
_add("sandstone_arch", "Sandstone arch", "Arches", "arch", "sandstone", (14.0, 4.0, 9.0), 0.08, {"fill": "sand"}, joints=2.5, missing=0.15)
_add("limestone_arch", "Limestone sea arch", "Arches", "arch", "limestone", (16.0, 6.0, 10.0), 0.09, {"lichen": 0.2}, joints=2.0, missing=0.2)
_add("granite_arch", "Granite arch", "Arches", "arch", "granite", (10.0, 3.5, 6.0), 0.06, joints=2.2, missing=0.15, round=1.4)
# outcrops
_add("granite_outcrop", "Granite outcrop", "Outcrops", "outcrop", "granite", (7.0, 5.0, 3.0), 0.045, {"lichen": 0.25, "moss": 0.2}, joints=1.5)
_add("sandstone_outcrop", "Sandstone outcrop", "Outcrops", "outcrop", "sandstone", (8.0, 6.0, 2.6), 0.05, {"fill": "sand"}, joints=1.6)
_add("limestone_pavement", "Limestone pavement", "Outcrops", "outcrop", "limestone", (9.0, 7.0, 1.6), 0.05, {"moss": 0.35}, joints=1.3, crack=2.2)
_add("slate_outcrop", "Tilted slate outcrop", "Outcrops", "outcrop", "slate", (6.0, 5.0, 2.4), 0.04, {"lichen": 0.2}, joints=1.4, dip=50.0)
_add("gneiss_outcrop", "Gneiss outcrop", "Outcrops", "outcrop", "gneiss", (7.0, 5.0, 2.6), 0.045, {"moss": 0.3}, joints=1.5, dip=15.0)
_add("snowy_outcrop", "Alpine outcrop in snow", "Outcrops", "outcrop", "gneiss", (7.0, 5.0, 3.2), 0.045, {"snow": 0.55, "dirt": 0.1}, joints=1.5)
# cliffs
_add("granite_cliff", "Granite cliff", "Cliffs", "cliff", "granite", (18.0, 6.0, 14.0), 0.1, {"lichen": 0.2}, joints=3.0)
_add("sandstone_cliff", "Sandstone cliff", "Cliffs", "cliff", "sandstone", (18.0, 6.0, 12.0), 0.1, {"fill": "sand"}, joints=2.6)
_add("limestone_cliff", "Limestone cliff", "Cliffs", "cliff", "limestone", (18.0, 6.0, 14.0), 0.1, {"moss": 0.15}, joints=2.2)
_add("basalt_cliff", "Basalt column cliff", "Cliffs", "cliff", "basalt", (16.0, 5.0, 12.0), 0.09, joints=1.5)
_add("slate_cliff", "Slate cliff", "Cliffs", "cliff", "slate", (14.0, 5.0, 10.0), 0.08, joints=2.0, dip=25.0)
_add("mossy_cliff", "Wet mossy cliff", "Cliffs", "cliff", "gneiss", (12.0, 4.5, 8.0), 0.07, {"moss": 0.6, "dirt": 0.4}, joints=2.0)
_add("frozen_cliff", "Snowy cliff", "Cliffs", "cliff", "granite", (16.0, 5.0, 12.0), 0.09, {"snow": 0.55}, joints=2.6)
# columns and piles
_add("basalt_columns", "Basalt columns", "Columns and piles", "columns", "basalt", (5.0, 5.0, 4.0), 0.035, joints=0.9, missing=0.6)
_add("giants_causeway", "Stepped column field", "Columns and piles", "columns", "basalt", (9.0, 9.0, 1.8), 0.05, {"moss": 0.2}, joints=0.9, missing=0.9)
_add("granite_pile", "Granite boulder pile", "Columns and piles", "pile", "granite", (4.0, 4.0, 1.8), 0.028, {"dirt": 0.35})
_add("slate_scree", "Slate scree pile", "Columns and piles", "pile", "slate", (3.0, 3.0, 1.0), 0.02)
_add("basalt_rubble", "Basalt rubble", "Columns and piles", "pile", "basalt", (3.0, 3.0, 1.2), 0.02)


def names() -> tuple[str, ...]:
    return tuple(_P)


def label(name: str) -> str:
    return _P[name][0]


def about(name: str) -> str:
    s = _P[name][2]
    w, d, h = s["size"]
    t = TYPES[s["kind"]]
    size = f"{max(w, d, h) * 100:.0f} cm" if max(w, d, h) < 1 else f"{max(w, d, h):g} m"
    return f"{size} of {t.label.lower()}. {t.help}"


def group(name: str) -> str:
    return _P[name][1]


def preset(name: str, seed: int | None = None) -> tuple[RockSpec, RockLook, float]:
    """(shape, look, detail cell). ``seed`` moves to another rock of the same kind."""
    if name not in _P:
        raise KeyError(f"unknown rock preset {name!r} (one of {', '.join(_P)})")
    _l, _g, s, k, cell = _P[name]
    s = dict(s)
    if seed is not None:
        s["seed"] = s.get("seed", 1) + int(seed) - 1
    return RockSpec(**s), RockLook(**k), cell
