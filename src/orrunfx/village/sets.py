# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready places and ruins for the Library: descriptions of people, not finished layouts, so each lands on any ground."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Place:
    label: str
    help: str
    people: str = "human"
    count: int = 120
    work: dict = field(default_factory=lambda: {"farming": 1.0})
    settings: dict = field(default_factory=dict)
    style: str | None = None
    age: float = 0.0
    cause: str = "time"
    size: str | None = None
    group: str = "Villages"


@dataclass(frozen=True)
class One:
    label: str
    help: str
    kind: str
    age: float = 1.0
    cause: str = "time"
    people: str = "human"
    style: str | None = None
    settings: dict = field(default_factory=dict)


PLACES: dict[str, Place] = {
    "farming_hamlet": Place("Farming hamlet", "A dozen houses, barns and strips of field", count=45),
    "farming_village": Place("Farming village", "Farms, a mill, a smithy and a tavern round a well", count=140, settings={"wealth": 0.45}),
    "fishing_village": Place("Fishing village", "Plank houses and smokehouses near the water", count=90, work={"fishing": 1.0}, style="log"),
    "mining_camp": Place("Mining village", "A timbered mine mouth in the rock, shafts, spoil heaps, ore washing and smelters among plank houses", count=110, work={"mining": 1.0, "crafts": 0.1}, settings={"wealth": 0.25, "variety": 0.6}, style="shanty"),
    "palisade_village": Place("Village behind a palisade", "People who are raided: watchtowers, barracks and a wall of logs", count=130, settings={"threat": 0.75, "leader": "lord"}),
    "desert_village": Place("Mud brick village", "Flat roofs and thick earth walls", count=120, work={"farming": 0.5, "trade": 0.5}, style="mud brick"),
    "elven_village": Place("Elven village", "Homes high in great silver trees, with winding stairs and bridges; halls of leaves and living wood below", people="elf", count=90, work={"crafts": 1.0}, settings={"wealth": 0.7, "evenness": 0.9}),
    "dwarven_village": Place("Dwarven village", "Round doors in green mounds, a carved gate in the rock, mines and forges", people="dwarf", count=120, work={"mining": 1.0, "crafts": 0.6}, settings={"wealth": 0.6}),
    "orc_camp": Place("Orc war camp", "Hide tents round the chief's great tent of bones, trophies on pikes, behind a wall of sharpened stakes", people="orc", count=120, work={"herding": 0.4, "war": 0.8}, settings={"threat": 0.8, "leader": "lord"}),
    "market_town": Place("Walled market town", "Streets of narrow houses round a square, with a wall and gates", count=1200, work={"trade": 0.6, "crafts": 0.6}, settings={"wealth": 0.5, "threat": 0.5, "leader": "council", "faith": "temple", "variety": 0.8}, style="half timber", size="town"),
    "colony": Place("Colony", "Panel houses with metal roofs, set out by people from far away", count=100, work={"crafts": 0.6, "farming": 0.4}, settings={"wealth": 0.6, "evenness": 1.0, "leader": "council", "faith": "none"}, style="colony"),
    "abandoned_hamlet": Place("Abandoned hamlet", "Left for a generation: roofs open, walls standing, yards gone to grass", count=60, age=0.72, group="Ruined places"),
    "ruined_village": Place("Ruined village", "Centuries later: stumps of walls and mounds of stone", count=110, age=1.0, style="stone and slate", group="Ruined places"),
    "burnt_village": Place("Burnt village", "Fire took the roofs and floors and left the walls", count=90, settings={"threat": 0.6}, age=0.7, cause="fire", group="Ruined places"),
    "sacked_town": Place("Sacked town", "Breached walls and broken houses after an attack", count=700, work={"trade": 0.6, "crafts": 0.6}, settings={"threat": 0.8, "leader": "lord"}, style="stone and slate", age=0.75, cause="attack", size="town", group="Ruined places"),
}  # fmt: skip

RUINS: dict[str, One] = {
    "ruined_house": One("Ruined house", "Broken walls round a floor of rubble", "house", 1.0, style="stone and slate"),
    "ruined_keep": One("Ruined keep", "A lord's tower after centuries without a roof", "keep", 0.95, settings={"wealth": 0.8}),
    "ruined_temple": One("Ruined temple", "A great house of faith open to the sky", "temple", 0.92, settings={"wealth": 0.8}),
    "burnt_farmhouse": One("Burnt farmhouse", "Bare walls and charred beams", "farmhouse", 0.8, "fire"),
    "breached_watchtower": One("Breached watchtower", "A tower with a hole knocked through it", "watchtower", 0.7, "attack"),
    "abandoned_cottage": One("Abandoned cottage", "Its thatch is going and its door hangs open", "cottage", 0.6),
}  # fmt: skip
