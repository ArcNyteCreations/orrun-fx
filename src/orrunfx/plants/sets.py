# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made signs of life and age (docs/PLANTS.md): what lies about in a wood that is lived in. Each is a few nodes that
``life_add`` and the Library put down, and every number in them can be changed afterwards."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Part:
    """One thing that is scattered: a node of ``kind`` and its settings, made from plant ``species`` when it needs one."""

    kind: str
    params: dict = field(default_factory=dict)
    species: str = ""
    age: float = 0.0


@dataclass(frozen=True)
class Set:
    label: str
    help: str
    parts: tuple[Part, ...] = ()
    scatter: dict = field(default_factory=dict)  # settings of Scatter Things; density is a square metre
    rules: tuple[dict, ...] = ()  # settings of Where It Grows
    burnt: float = 0.0  # radius (m) of a patch of your own map called "burnt" that holds it together
    trail: bool = False


def _dead(kind, stage=1, species="oak", age=90.0, **k) -> Part:
    return Part("dead_wood", {"kind": kind, "stage": stage, **k}, species, age)


LEVEL = {"what": "slope", "use_low": False, "high": 25.0, "soft": 8.0}
DRY = {"what": "under_water", "use_low": False, "high": 0.0, "soft": 0.0}
LYING = {"scale_low": 0.8, "scale_high": 1.15, "align": 1.0, "room": 0.5}

SIGNS: dict[str, Set] = {
    "fresh windfall": Set("Fresh windfall", "Trees a storm has just brought down: some torn out with their roots, some snapped", (
        _dead("fallen tree", 1, "oak", 80.0, how="uprooted"), _dead("fallen tree", 1, "beech", 90.0, how="snapped"), _dead("fallen tree", 1, "spruce", 60.0, how="uprooted")),
        {"density": 0.0012, **LYING}, (LEVEL, DRY)),
    "old logs": Set("Old logs", "Fallen trees long on the ground: bark gone, soft and mossy, sinking into the soil", (
        _dead("fallen tree", 3, "oak", 100.0, how="uprooted"), _dead("fallen tree", 4, "beech", 90.0, how="snapped"), _dead("fallen tree", 5, "spruce", 70.0, how="snapped")),
        {"density": 0.003, **LYING}, (LEVEL, DRY)),
    "felled trees": Set("Felled trees", "Cut trunks beside their stumps: people work here", (
        _dead("fallen tree", 1, "spruce", 60.0, how="cut"), _dead("stump", 1, "spruce", 60.0, how="cut"), _dead("stump", 2, "oak", 90.0, how="cut")),
        {"density": 0.006, **LYING}, (LEVEL, DRY)),
    "old stumps": Set("Old stumps", "What is left of trees that went long ago", (
        _dead("stump", 3, "oak", 90.0, how="cut"), _dead("stump", 4, "spruce", 70.0, how="snapped"), _dead("stump", 3, "beech", 80.0, how="snapped")),
        {"density": 0.006, "scale_low": 0.7, "scale_high": 1.2}, (DRY,)),
    "standing dead trees": Set("Standing dead trees", "Bare trees with broken tops, full of holes and homes", (
        _dead("standing dead tree", 2, "oak", 90.0, top=0.15), _dead("standing dead tree", 3, "spruce", 70.0, top=0.4), _dead("standing dead tree", 4, "beech", 80.0, top=0.55)),
        {"density": 0.0015, "scale_low": 0.8, "scale_high": 1.1, "lean": 4.0}, (DRY,)),
    "broken branches": Set("Broken branches", "Limbs and sticks under the trees, new and old", (
        _dead("broken branch", 1, "oak", 80.0, branch=0.03), _dead("broken branch", 3, "beech", 80.0, branch=0.04), _dead("broken branch", 2, "birch", 40.0, branch=0.015)),
        {"density": 0.04, "scale_low": 0.6, "scale_high": 1.3, "align": 1.0}, (DRY,)),
    "leaf litter": Set("Leaf litter", "Last year's leaves on the ground", (
        Part("life_sign", {"kind": "leaf litter", "seed": 1}, "oak"), Part("life_sign", {"kind": "leaf litter", "seed": 2}, "beech"), Part("life_sign", {"kind": "leaf litter", "seed": 3, "cover": 0.5}, "birch")),
        {"density": 0.9, "scale_low": 0.8, "scale_high": 1.3, "align": 1.0, "patches": 6.0}, ({"what": "slope", "use_low": False, "high": 40.0, "soft": 10.0}, DRY)),
    "burrows": Set("Burrows", "Holes with dug earth in front, on banks where the soil drains", (
        Part("life_sign", {"kind": "burrow", "seed": 1}), Part("life_sign", {"kind": "burrow", "seed": 2, "size": 0.45})),
        {"density": 0.004, "clump": 0.7, "clump_size": 6.0, "align": 1.0, "apart": 1.0}, ({"what": "slope", "low": 8.0, "high": 40.0, "soft": 5.0}, DRY)),
    "ground nests": Set("Ground nests", "Woven nests hidden in the growth", (Part("life_sign", {"kind": "nest"}),),
        {"density": 0.002, "apart": 4.0, "align": 1.0}, ({"what": "slope", "use_low": False, "high": 15.0, "soft": 5.0}, DRY)),
    "browsed bushes": Set("Browsed bushes", "Bushes and young trees eaten bare as high as deer can reach", (
        Part("browsed", {"below": 1.5}, "hazel", 14.0), Part("browsed", {"below": 1.3}, "hawthorn", 25.0), Part("browsed", {"below": 1.7}, "oak", 14.0)),
        {"density": 0.02, "scale_low": 0.8, "scale_high": 1.15, "room": 0.4}, (DRY,)),
    "burnt patch": Set("Burnt patch", "Charred trunks and stumps where fire went through. Your own map called burnt marks the place, for the ground's look and for what may grow", (
        _dead("standing dead tree", 2, "pine", 60.0, charred=0.9, top=0.2), _dead("standing dead tree", 3, "spruce", 50.0, charred=1.0, top=0.5), _dead("stump", 2, "oak", 80.0, charred=0.8, how="snapped"), _dead("fallen tree", 2, "pine", 60.0, charred=0.9, how="snapped")),
        {"density": 0.02, "scale_low": 0.7, "scale_high": 1.1, "room": 0.3}, (DRY,), burnt=20.0),
    "animal trail": Set("Animal trail", "A path worn by animals that finds its own easiest way, with tracks on it. Growth on it is trodden down", trail=True),
}
