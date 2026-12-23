# SPDX-License-Identifier: GPL-3.0-or-later
"""Plant communities to start from: which species grow together, how densely, and in what layers.

Densities are stems a hectare as foresters count them (a grown broadleaf wood holds 200 to 400, a boreal one 600 to
1,200). What does not live in the climate it is put in stays away by itself."""

from __future__ import annotations

from ..scatter import Layer
from .presets import preset
from .stand import Mix

HA = 1e-4  # a stem a hectare, as stems a square metre
NOT_WET = {"what": "under_water", "high": 0.02}


def _mix(name, species: dict, a_ha=0.0, slope=40.0, **k) -> Mix:
    layer = {x: k.pop(x) for x in list(k) if x in Layer.__dataclass_fields__}
    layer.setdefault("where", ())
    layer["where"] = (*layer["where"], NOT_WET, {"what": "slope", "high": slope, "soft": 8.0})
    return Mix(name, tuple(preset(n) for n in species), Layer(name=name, density=a_ha * HA, weights=tuple(species.values()), **layer), **k)


def _trees(species, a_ha, **k):
    return _mix("trees", species, a_ha, **{"room": 0.55, "patches": 35.0, "lean": 2.0, "seeds": 2, "ages": 3, **k})


def _young(species, a_ha, **k):
    return _mix("young trees", species, a_ha, **{"room": 0.2, "size": (0.1, 0.4), "ages": 2, "seeds": 2, "lean": 4.0, "clump": 0.6, "clump_size": 22.0, **k})


def _shrubs(species, a_ha, **k):
    return _mix("shrubs", species, a_ha, **{"room": 0.5, "clump": 0.5, "clump_size": 14.0, "size": (0.35, 1.0), "ages": 3, "seeds": 2, "open_": 0.6, "slope": 50.0, **k})



SHADY = {"what": "shade", "low": 0.35, "soft": 0.3}
SUNNY = {"what": "shade", "high": 0.55, "soft": 0.35}


def _forest(trees, a_ha, young, shrubs, shrubs_ha, floor, meadow=("meadow grass",), **k) -> list[Mix]:
    out = [_trees(trees, a_ha, **k), _young(young, a_ha * 1.2)]
    if shrubs:
        out.append(_shrubs(shrubs, shrubs_ha))
    if floor:
        out.append(_mix("floor", floor, 9000, room=0.3, clump=0.7, clump_size=6.0, size=(0.4, 1.0), ages=2, seeds=3, where=(SHADY,), slope=50.0))
    out.append(_mix("grass", dict.fromkeys(meadow, 1.0), 0.0, patch=1.0, seen_to=140.0, tufts=22.0, seeds=4, patches=3.0, where=(SUNNY,), slope=48.0))
    return out


HOME = {"boreal forest": "boreal", "savanna": "savanna", "tropical shore": "tropical", "desert": "desert"}  # the rest: temperate

COMMUNITIES = {
    "broadleaf forest": lambda: _forest({"oak": 3, "beech": 3, "maple": 1, "birch": 1}, 330, {"beech": 3, "oak": 1, "maple": 1}, {"hazel": 3, "hawthorn": 1}, 260,
                                        {"fern": 3, "bluebell": 4}),  # fmt: skip
    "mixed forest": lambda: _forest({"beech": 2, "spruce": 2, "fir": 1, "pine": 1}, 480, {"spruce": 2, "beech": 2}, {"hazel": 1, "juniper": 1}, 160, {"fern": 3, "moss": 2}),
    "boreal forest": lambda: _forest({"spruce": 5, "pine": 3, "birch": 1}, 900, {"spruce": 3, "birch": 1}, {"juniper": 1}, 120, {"moss": 4, "fern": 1}),
    "birch wood": lambda: _forest({"birch": 6, "pine": 1}, 620, {"birch": 3, "spruce": 1}, {"heather": 3, "juniper": 1}, 900, {"fern": 1}),
    "riverside": lambda: _forest({"willow": 2, "poplar": 2}, 160, {"willow": 1, "poplar": 1}, {"hawthorn": 1}, 90, {"fern": 1}, ("tall grass",),
                                 where=({"what": "to_water", "high": 60.0, "soft": 40.0},)),  # fmt: skip
    "savanna": lambda: [_trees({"acacia": 1}, 22, open_=1.0, clump=0.35, clump_size=70.0), _mix("grass", {"savanna grass": 1}, 0.0, patch=1.0, seen_to=140.0, tufts=9.0, seeds=4)],
    "tropical shore": lambda: _forest({"coconut palm": 1}, 190, {"coconut palm": 1}, {}, 0, {}, ("tall grass",)),
    "meadow": lambda: [_mix("grass", {"meadow grass": 5, "tall grass": 1}, 0.0, patch=1.0, seen_to=140.0, tufts=26.0, seeds=5, patches=5.0),
                       _mix("flowers", {"daisy": 5, "poppy": 2}, 22000, clump=0.7, clump_size=5.0, size=(0.6, 1.0), ages=1, seeds=5, patches=4.0)],
    "heath": lambda: [_shrubs({"heather": 5, "juniper": 1}, 5200, clump=0.4), _mix("grass", {"meadow grass": 1}, 0.0, patch=1.0, seen_to=140.0, tufts=14.0, seeds=4)],
    "desert": lambda: [_shrubs({"sage": 1}, 260, open_=1.0), _mix("succulents", {"agave": 1}, 90, room=0.5, size=(0.4, 1.0), clump=0.5)],
    "reeds": lambda: [_mix("reeds", {"reed": 1}, 0.0, patch=1.0, seen_to=140.0, tufts=30.0, seeds=4)],
}  # fmt: skip


def community(name: str) -> list[Mix]:
    if name not in COMMUNITIES:
        raise ValueError(f"no plant community called {name!r}: choose from {', '.join(COMMUNITIES)}")
    return COMMUNITIES[name]()
