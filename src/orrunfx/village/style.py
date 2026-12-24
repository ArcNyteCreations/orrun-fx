# SPDX-License-Identifier: GPL-3.0-or-later
"""How a people build, as plain numbers and names. A user's own style is a changed copy of one of these (docs/VILLAGES.md "Styles")."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

WALLS = ("rubble", "ashlar", "brick", "frame", "plank", "log", "mud", "panel")
COVERS = ("thatch", "slate", "stone", "shingle", "tile", "board", "metal", "turf")
ROOFS = ("gable", "hip", "leanto", "flat")
PATTERNS = ("square", "close", "braced", "arched")
WINDOWS = ("bars", "leaded", "casement", "slit", "open")
DOORS = ("plank", "half", "open")
FLOORS = ("flags", "boards", "earth", "tiles", "panels")


@dataclass(frozen=True)
class Style:
    name: str = "own"
    ground: str = "rubble"  # walls of the lowest storey
    upper: str = "frame"  # walls of the storeys above
    gable: str = "frame"  # the wall under a gable
    inner: str = "frame"  # walls between rooms
    pattern: str = "arched"  # of the timber frame
    cover: str = "thatch"
    roof: str = "gable"
    pitch: float = 50.0  # degrees; 0: what suits the cover
    eave: float = 0.54
    verge: float = 0.32
    jetty: float = 0.0  # how far upper storeys reach out over the street
    window: str = "bars"
    shutters: str = "both"  # none, left, right, both
    arches: float = 0.0  # 0 straight heads, 1 half circles
    door: str = "plank"
    floor: str = "flags"
    chimney: str = "stack"  # stack, hood, vent, none
    high: float = 1.0  # storeys against what its people need
    windows: float = 1.0  # how many, against the usual
    gutter: bool = False
    fence: str = "wattle"  # wattle, rail, wall, mud, none
    path: str = "earth"  # earth, cobbles, slabs
    stone: tuple = (1.0, 1.0, 1.0)  # times the stone's own colours
    oak: tuple = (0.150, 0.125, 0.096)
    wash: tuple = (0.62, 0.55, 0.42)  # plaster outside
    plaster: tuple = (0.60, 0.53, 0.41)  # and inside
    mortar: tuple = (0.50, 0.435, 0.32)
    tint: tuple = (1.0, 1.0, 1.0)  # times the roof's own colours
    paint: tuple = (0.62, 0.60, 0.55)
    moss: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)


def own(base: Style | str, **changes) -> Style:
    """A changed copy. Unknown names and values out of their lists are refused in plain words."""
    s = STYLES[base] if isinstance(base, str) else base
    known = {f.name for f in fields(Style)}
    for k, v in changes.items():
        if k not in known:
            raise ValueError(f"a style has no {k!r}; it has {', '.join(sorted(known))}")
        lists = {"ground": WALLS, "upper": WALLS, "gable": WALLS, "inner": ("frame", "plank", "brick", "mud", "panel"), "pattern": PATTERNS, "cover": COVERS, "roof": ROOFS, "window": WINDOWS, "door": DOORS,
                 "floor": FLOORS, "shutters": ("none", "left", "right", "both"), "chimney": ("stack", "hood", "vent", "none"), "fence": ("wattle", "rail", "wall", "mud", "none"), "path": ("earth", "cobbles", "slabs")}
        if k in lists and v not in lists[k]:
            raise ValueError(f"{k} is one of {', '.join(lists[k])}, not {v!r}")
        if isinstance(getattr(s, k), tuple):
            changes[k] = tuple(float(x) for x in v)
    return replace(s, **changes)


STYLES = {s.name: s for s in (
    Style("timber and stone"),
    Style("half timber", ground="brick", upper="frame", gable="frame", pattern="braced", cover="tile", pitch=48.0, eave=0.35, verge=0.25, jetty=0.38, window="leaded", floor="boards", wash=(0.70, 0.64, 0.52), oak=(0.075, 0.058, 0.043),
          fence="rail", path="cobbles", moss=0.3),
    Style("stone and slate", upper="rubble", gable="rubble", cover="slate", pitch=43.0, eave=0.25, verge=0.12, window="casement", shutters="none", stone=(0.80, 0.86, 0.98), mortar=(0.40, 0.39, 0.36), fence="wall", path="cobbles"),
    Style("log", ground="log", upper="log", gable="plank", inner="plank", cover="shingle", pitch=38.0, eave=0.65, verge=0.6, window="casement", floor="boards", oak=(0.165, 0.112, 0.066), fence="rail"),
    Style("mud brick", ground="mud", upper="mud", gable="mud", inner="mud", cover="board", roof="flat", pitch=0.0, eave=0.0, verge=0.0, window="bars", shutters="none", floor="earth", chimney="vent", windows=0.6, wash=(0.46, 0.315, 0.185),
          plaster=(0.56, 0.44, 0.30), oak=(0.20, 0.145, 0.095), fence="mud", moss=0.0),
    Style("elven", ground="ashlar", upper="frame", gable="frame", pattern="arched", cover="shingle", pitch=56.0, eave=0.6, verge=0.55, window="leaded", shutters="none", arches=1.0, floor="boards", high=1.12, windows=1.5, stone=(0.95, 1.08, 1.30),
          wash=(0.72, 0.71, 0.62), oak=(0.21, 0.165, 0.115), tint=(0.85, 1.0, 0.85), fence="none", path="slabs", moss=0.7),
    Style("dwarven", ground="ashlar", upper="ashlar", gable="ashlar", inner="brick", cover="stone", pitch=33.0, eave=0.2, verge=0.05, window="slit", shutters="none", arches=0.7, windows=0.7, stone=(0.62, 0.68, 0.76), mortar=(0.33, 0.32, 0.30),
          tint=(0.7, 0.75, 0.8), oak=(0.095, 0.065, 0.040), fence="wall", path="slabs", moss=0.25),
    Style("orcish", ground="log", upper="plank", gable="plank", inner="plank", cover="thatch", roof="hip", pitch=46.0, eave=0.8, verge=0.4, window="open", floor="earth", chimney="vent", windows=0.6, oak=(0.085, 0.062, 0.045), tint=(0.72, 0.62, 0.5),
          fence="rail", moss=0.35),
    Style("colony", ground="panel", upper="panel", gable="panel", inner="panel", cover="metal", roof="gable", pitch=14.0, eave=0.15, verge=0.1, window="casement", shutters="none", floor="panels", chimney="none", fence="rail", path="slabs",
          plaster=(0.66, 0.65, 0.62), moss=0.0),
)}  # fmt: skip
