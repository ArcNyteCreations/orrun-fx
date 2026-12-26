# SPDX-License-Identifier: GPL-3.0-or-later
"""The choices of plate armor, as plain numbers (docs/plans/plate-armor.md; ``armory.py`` cuts the plates).

An armor is a ready one's name, settings over all of its pieces, and settings of single pieces, one side's included:
``{"armor": "knight", "all": {"metal": "bronze"}, "pieces": {"left pauldron": {"size": 1.5}}, "without": ["helm"]}``.
``settings_of`` checks one and works out every piece's full settings."""

from __future__ import annotations

import math

from .plates import EDGES

# metal: (sRGB 0..1 as picked, roughness when polished)
METALS: dict[str, tuple[tuple[float, float, float], float]] = {
    "steel": ((0.66, 0.67, 0.69), 0.16), "dark steel": ((0.24, 0.25, 0.28), 0.26), "blackened": ((0.09, 0.09, 0.10), 0.34),
    "iron": ((0.42, 0.41, 0.40), 0.36), "bronze": ((0.72, 0.50, 0.30), 0.22), "brass": ((0.91, 0.78, 0.42), 0.20),
    "copper": ((0.95, 0.64, 0.54), 0.20), "gold": ((1.0, 0.78, 0.34), 0.14), "rose gold": ((0.96, 0.70, 0.60), 0.15),
    "silver": ((0.95, 0.93, 0.90), 0.12), "blued steel": ((0.20, 0.27, 0.42), 0.18), "crimson": ((0.46, 0.06, 0.07), 0.24),
    "emerald": ((0.06, 0.34, 0.20), 0.24), "violet": ((0.28, 0.14, 0.44), 0.24),
}  # fmt: skip
# finish: (added to the roughness, how strong the hammer marks are, how worn it is)
FINISHES = {"polished": (0.0, 0.0, 0.10), "satin": (0.16, 0.0, 0.15), "hammered": (0.10, 1.0, 0.25), "worn": (0.30, 0.0, 1.0)}
LEATHERS = {"brown": (0.30, 0.18, 0.11), "dark brown": (0.17, 0.10, 0.07), "black": (0.07, 0.065, 0.06), "tan": (0.52, 0.34, 0.20),
            "red": (0.36, 0.08, 0.07), "white": (0.78, 0.74, 0.66)}  # fmt: skip
EMBLEMS = ("none", "star", "cross", "diamond")
HELMS = ("great helm", "cross helm", "close helm", "barbute", "sallet", "open", "circlet")
SIDES = ("left", "right")

# settings every piece has
ALL: dict = {"metal": "steel", "finish": "satin", "trim": "none", "trim_width": 0.010, "leather": "brown", "edge": "rolled", "edge_size": 0.0026,
             "thickness": 0.002, "clearance": 0.006, "rivets": 1.0, "keel": 0.0, "flutes": 0, "points": 0.0}  # fmt: skip
# each piece's own ones, from the head down
PIECES: dict[str, dict] = {
    "helm": {"style": "close helm", "visor": 0.0, "crest": 0.0, "horns": 0.0, "wings": 0.0, "tail": 0.3, "beak": 0.4, "spikes": 0},
    "gorget": {"height": 0.6, "mantle": 0.6, "lames": 3},
    "cuirass": {"length": 1.0, "waist": 0.5, "belly": 0.35, "emblem": "none", "emblem_size": 1.0},
    "fauld": {"lames": 4, "length": 0.6, "flare": 0.35},
    "tassets": {"length": 0.55, "lames": 4, "flare": 0.3},
    "pauldrons": {"size": 1.0, "lames": 4, "wing": 0.4, "dome": 0.5, "guard": 0.0, "spikes": 0},
    "rerebraces": {},
    "couters": {"size": 1.0, "lames": 5, "wing": 0.5, "spikes": 0},
    "vambraces": {"flare": 0.2},
    "gauntlets": {"cuff": 0.6, "flare": 0.5, "fingers": 1, "spikes": 0},
    "cuisses": {"wrap": 0.7},
    "poleyns": {"size": 1.0, "lames": 5, "wing": 0.5, "spikes": 0},
    "greaves": {"wrap": 1.0, "flare": 0.2},
    "sabatons": {"toe": 0.3, "lames": 3},
}
SINGLE = ("helm", "gorget", "cuirass", "fauld")
LIMITS = {"trim_width": (0.003, 0.03), "edge_size": (0.0012, 0.006), "thickness": (0.001, 0.006), "clearance": (0.003, 0.03), "rivets": (0.0, 3.0),
          "keel": (0.0, 1.0), "flutes": (0, 12), "points": (0.0, 1.0), "visor": (0.0, 1.0), "crest": (0.0, 1.0), "horns": (0.0, 1.0), "wings": (0.0, 1.0),
          "tail": (0.0, 1.0), "beak": (0.0, 1.0), "spikes": (0, 5), "height": (0.0, 1.0), "mantle": (0.2, 1.0), "waist": (0.0, 1.0), "belly": (0.0, 1.0),
          "length": (0.1, 1.0), "flare": (0.0, 1.0), "size": (0.7, 2.0), "wing": (0.0, 1.0), "guard": (0.0, 1.0), "cuff": (0.0, 1.0), "fingers": (0, 1),
          "wrap": (0.4, 1.0), "toe": (0.0, 1.0), "emblem_size": (0.5, 1.6), "dome": (0.0, 1.0)}  # fmt: skip
LAMES = {"gorget": (1, 4), "fauld": (1, 6), "tassets": (1, 6), "pauldrons": (3, 6), "couters": (5, 7), "poleyns": (5, 7), "sabatons": (3, 5)}
WHOLE = ("flutes", "spikes", "fingers", "lames")
SETTINGS = ("armor", "all", "pieces", "without", "over", "detail", "arms_out")
OVER = 0.010  # metres of padding and mail plates leave room for, when nothing that was simulated says better
DETAIL = 0.005


# the ready ones: "all" goes over every piece, "pieces" over single ones
ARMORS: dict[str, dict] = {
    "knight": {"about": "plain polished steel, close helm", "all": {"finish": "polished"}, "pieces": {"cuirass": {"keel": 0.25}, "helm": {"beak": 0.55}}},
    "footman": {"about": "open helm, breast and shoulders in satin steel", "all": {"finish": "satin", "metal": "iron"},
                "pieces": {"helm": {"style": "open", "tail": 0.5}, "pauldrons": {"wing": 0.1}},
                "without": ["gauntlets", "cuisses", "sabatons", "rerebraces", "greaves", "poleyns", "couters", "vambraces"]},
    "fluted knight": {"about": "flutes, points and brass borders", "all": {"finish": "polished", "flutes": 7, "points": 0.7, "trim": "brass", "trim_width": 0.007, "keel": 0.3},
                      "pieces": {"helm": {"style": "sallet", "tail": 0.9}, "sabatons": {"toe": 0.8}, "couters": {"wing": 0.9}, "poleyns": {"wing": 0.8}}},
    "paladin": {"about": "bright silver with wide gold borders, large shoulders, winged helm",
                "all": {"metal": "silver", "finish": "polished", "trim": "gold", "trim_width": 0.015, "keel": 0.35, "leather": "white"},
                "pieces": {"helm": {"style": "barbute", "wings": 0.8, "crest": 0.35}, "pauldrons": {"size": 1.45, "wing": 0.7, "guard": 0.5},
                           "cuirass": {"belly": 0.45, "keel": 0.5}, "gauntlets": {"cuff": 0.8, "flare": 0.8}}},
    "dark lord": {"about": "blackened plates with points, spikes and a horned helm",
                  "all": {"metal": "blackened", "finish": "satin", "trim": "dark steel", "trim_width": 0.008, "points": 1.0, "keel": 0.8, "leather": "black"},
                  "pieces": {"helm": {"style": "close helm", "horns": 0.9, "beak": 0.8, "crest": 0.3}, "pauldrons": {"size": 1.5, "spikes": 3, "guard": 0.3, "wing": 0.6},
                             "couters": {"spikes": 1, "wing": 0.8}, "poleyns": {"spikes": 1, "wing": 0.7}, "gauntlets": {"spikes": 1, "flare": 0.9},
                             "sabatons": {"toe": 0.9}}},
    "elven": {"about": "slim, pointed, pale green steel and gold", "all": {"metal": [0.62, 0.72, 0.66], "finish": "polished", "trim": "gold", "trim_width": 0.006, "points": 0.8,
                                                                         "thickness": 0.0015, "flutes": 5, "leather": "tan"},
              "pieces": {"helm": {"style": "open", "tail": 0.7, "crest": 0.7}, "pauldrons": {"size": 0.95, "wing": 0.2}, "cuirass": {"belly": 0.0, "waist": 0.8, "keel": 0.4},
                         "sabatons": {"toe": 0.6}}},
    "dwarven": {"about": "thick bronze and iron, square and heavy, roped edges",
                "all": {"metal": "iron", "finish": "hammered", "trim": "bronze", "trim_width": 0.018, "edge": "roped", "edge_size": 0.0042, "thickness": 0.0035},
                "pieces": {"helm": {"style": "barbute", "crest": 0.5}, "pauldrons": {"size": 1.35, "wing": 0.8}, "cuirass": {"belly": 0.8, "waist": 0.1},
                           "gauntlets": {"cuff": 0.9, "flare": 0.7}}},
    "crusader": {"about": "great helm and plain iron, worn", "all": {"metal": "iron", "finish": "worn", "leather": "dark brown"},
                 "pieces": {"helm": {"style": "great helm"}, "cuirass": {"belly": 0.1}}},
    "royal guard": {"about": "gold with crimson borders and a tall crest", "all": {"metal": "gold", "finish": "polished", "trim": "crimson", "trim_width": 0.012, "keel": 0.3, "leather": "red"},
                    "pieces": {"helm": {"style": "barbute", "crest": 1.0}, "pauldrons": {"size": 1.2, "wing": 0.6}}},
    "wandering knight": {"about": "worn steel over cloth or mail: closed helm with a cross, breastplate with a star, leather borders and bracers",
                         "all": {"metal": "steel", "finish": "worn", "trim": "leather", "trim_width": 0.013, "leather": "black"},
                         "pieces": {"helm": {"style": "cross helm", "trim": "none", "keel": 0.3},
                                    "cuirass": {"length": 0.1, "waist": 0.9, "belly": 0.0, "keel": 0.35, "emblem": "star", "emblem_size": 1.2},
                                    "pauldrons": {"size": 1.6, "wing": 1.0, "dome": 0.1, "lames": 4, "trim_width": 0.022, "points": 0.3},
                                    "vambraces": {"metal": "leather", "trim": "none", "leather": "brown", "thickness": 0.003, "flare": 0.0},
                                    "gauntlets": {"leather": "dark brown", "fingers": 0, "cuff": 0.0}},
                         "without": ["gorget", "fauld", "tassets", "rerebraces", "couters", "cuisses", "poleyns", "greaves", "sabatons"]},
    "shoulder guard": {"about": "one large pauldron and its arm, for a light fighter", "all": {"metal": "dark steel", "trim": "brass", "trim_width": 0.009, "finish": "worn"},
                       "pieces": {"left pauldron": {"size": 1.3, "guard": 0.6, "wing": 0.5}},
                       "without": ["helm", "gorget", "cuirass", "fauld", "tassets", "right pauldron", "right rerebrace", "right couter", "right vambrace",
                                   "right gauntlet", "cuisses", "poleyns", "greaves", "sabatons"]},
}  # fmt: skip


def one_of(piece: str) -> str:
    """"pauldron" of "pauldrons"."""
    return {"cuisses": "cuisse"}.get(piece, piece[:-1] if piece not in SINGLE else piece)


def names() -> list[str]:
    """Every single piece: "helm", "left pauldron", "right pauldron"..."""
    return [n for p in PIECES for n in ([p] if p in SINGLE else [f"{s} {one_of(p)}" for s in SIDES])]


KIND = {n: p for p in PIECES for n in ([p] if p in SINGLE else [f"{s} {one_of(p)}" for s in SIDES])}


def _spread(piece: str) -> list[str]:
    """The single pieces a name stands for: "pauldrons" both, "left pauldron" one."""
    if piece in KIND:
        return [piece]
    if piece in PIECES:
        return [f"{s} {one_of(piece)}" for s in SIDES]
    raise ValueError(f"no piece {piece!r}; there is {', '.join(PIECES)}, and one side of a pair such as 'left pauldron'")


def metal_of(v) -> tuple[tuple[float, float, float], float]:
    """(sRGB, polished roughness) of a metal's name or of a colour of one's own."""
    if isinstance(v, str):
        if v not in METALS:
            raise ValueError(f"no metal {v!r}; there is {', '.join(METALS)}, or give three numbers from 0 to 1")
        return METALS[v]
    return _rgb(v), 0.18


def leather_of(v) -> tuple[float, float, float]:
    if isinstance(v, str):
        if v not in LEATHERS:
            raise ValueError(f"no leather {v!r}; there is {', '.join(LEATHERS)}, or give three numbers from 0 to 1")
        return LEATHERS[v]
    return _rgb(v)


def _rgb(v) -> tuple[float, float, float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1 for x in v):
        raise ValueError("a colour is a name or three numbers from 0 to 1")
    r, g, b = (float(x) for x in v)
    return r, g, b


def _number(where: str, k: str, v, lo: float, hi: float):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{where}: {k} must be a number")
    if not lo <= v <= hi:
        raise ValueError(f"{where}: {k} must be {lo:g} to {hi:g}")
    if k in WHOLE and v != int(v):
        raise ValueError(f"{where}: {k} must be a whole number")
    return int(v) if k in WHOLE else float(v)


def check(where: str, kind: str, full: dict) -> dict:
    """One piece's settings, each looked at."""
    out = dict(full)
    for k, v in full.items():
        if k in ("metal", "trim", "leather"):
            if v == "leather" and k != "leather" or k == "trim" and v == "none":
                continue
            leather_of(v) if k == "leather" else metal_of(v)
            if not isinstance(v, str):
                out[k] = list(_rgb(v))
        elif k in ("finish", "edge", "style", "emblem"):
            what = {"finish": FINISHES, "edge": EDGES, "style": HELMS, "emblem": EMBLEMS}[k]
            if v not in what:
                raise ValueError(f"{where}: {k} must be one of {', '.join(what)}")
        else:
            lo, hi = LAMES[kind] if k == "lames" else LIMITS[k]
            out[k] = _number(where, k, v, lo, hi)
    return out


def settings_of(raw: dict) -> dict:
    """``raw`` (``Character.armor``) checked, with every worn piece's full settings; {} for no armor."""
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("an armor is a set of choices by name")
    odd = sorted(set(raw) - set(SETTINGS))
    if odd:
        raise ValueError(f"an armor has no setting {odd}; there is {', '.join(SETTINGS)}")
    name = raw.get("armor")
    if name not in ARMORS:
        raise ValueError(f"no armor {name!r}; there is {', '.join(ARMORS)}")
    ready = ARMORS[name]
    known = set(ALL) | {k for p in PIECES.values() for k in p}
    levels = [ready.get("all", {}), ready.get("pieces", {}), raw.get("all") or {}, raw.get("pieces") or {}]
    for level in levels:
        if not isinstance(level, dict):
            raise ValueError("settings are given by name")
    bad = sorted(set(levels[2]) - known)
    if bad:
        raise ValueError(f"no setting {bad}; there is {', '.join(sorted(known))}")
    full = {n: {**ALL, **PIECES[k]} for n, k in KIND.items()}
    for j, level in enumerate(levels):
        if j % 2 == 0:
            for n, k in KIND.items():
                full[n] |= {s: v for s, v in level.items() if s in full[n] and not (s == "lames" and not LAMES[k][0] <= v <= LAMES[k][1])}
            continue
        for part in sorted(level, key=lambda p: p in KIND and KIND[p] not in SINGLE):  # one side's own settings come last
            given = level[part]
            for n in _spread(part):
                wrong = sorted(set(given) - set(full[n]))
                if wrong:
                    raise ValueError(f"{part}: there is no setting {wrong}; there is {', '.join(full[n])}")
                full[n] |= given
    left = {n for p in without_of(raw) for n in _spread(p)}
    over = _number("armor", "over", raw.get("over", OVER), 0.0, 0.04)
    detail = _number("armor", "detail", raw.get("detail", DETAIL), 0.002, 0.012)
    if not isinstance(raw.get("arms_out", True), bool):
        raise ValueError("armor: arms_out must be true or false")
    return {"armor": name, "over": over, "detail": detail, "pieces": {n: check(n, k, full[n]) for n, k in KIND.items() if n not in left}}


def without_of(raw: dict) -> list[str]:
    """What an armor leaves out: its own list, or its ready one's."""
    got = raw.get("without")
    return list(ARMORS[raw["armor"]].get("without", []) if got is None else got)
