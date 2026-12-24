# SPDX-License-Identifier: GPL-3.0-or-later
"""Peoples: spreads of skin, marks, eyes, hair and body shape that a character is drawn from (docs/characters/SKIN.md).

A people is a JSON file: for each trait a mean, a spread (one standard deviation) and limits; for eyes and hair a list of
colours with how common each is. Ours are in ``data/peoples``; a file of the same name in the user's folder
(``peoples_dir``) comes first, and any other file there is a people too. Up to three blend by weight. A seed draws one person,
always the same one; variation 0 gives the average.

Skin color does not tell peoples apart (Lu et al. 2026: nine in ten have a match in another group), so a people
only sets starting values, and every one of them can be changed afterwards.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from . import skin_recipe as R

HERE = Path(__file__).parent / "data" / "peoples"
SPREADS = ("tone", "undertone", "redness", "freckles", "moles", "curl")
STRAIGHT = {"mean": 0, "spread": 0, "low": 0, "high": 0}  # the curl of a file that doesn't say
NODE_OF = {"pigment": "skin_pigment", "shine": "skin_shine", "freckles": "skin_freckles", "moles": "skin_moles",
           "age spots": "skin_spots"}  # what a detail can be, and the node with its settings
_ID = re.compile(r"[a-z0-9][a-z0-9_\-]{0,63}")


def peoples_dir() -> Path:
    """The user's own peoples: ORRUNFX_PEOPLES_DIR, else beside their characters."""
    from .creator_commands import characters_dir

    env = os.environ.get("ORRUNFX_PEOPLES_DIR")
    return Path(env) if env else characters_dir().parent / "peoples"


def _number(d: dict, k: str, what: str) -> float:
    v = d.get(k)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        raise ValueError(f"{what}: {k} must be a number")
    return float(v)


def _colour(v, what: str) -> tuple:
    if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(
            isinstance(c, (int, float)) and not isinstance(c, bool) and 0 <= c <= 1 for c in v):  # fmt: skip
        raise ValueError(f"{what} must be three numbers from 0 to 1")
    return tuple(float(c) for c in v)


def _detail(y) -> dict:
    """A detail: a layer of skin on one part, with the settings of the node of its kind."""
    from ..core.nodegraph import NODE_TYPES

    if not isinstance(y, dict) or y.get("kind") not in NODE_OF or y.get("part", "whole body") not in R.PARTS:
        raise ValueError(f"a detail has a kind ({', '.join(NODE_OF)}) and a part ({', '.join(R.PARTS)})")
    known, spec = R.SETTINGS[y["kind"]], NODE_TYPES[NODE_OF[y["kind"]]].params
    p = {k: v for k, v in y.items() if k not in ("kind", "part")}
    for k, v in p.items():
        if k not in known:
            raise ValueError(f"details: {y['kind']} has no {k!r}; it has {', '.join(known)}")
        spec[k].check(f"details: {k}", v)
    return {"kind": y["kind"], "part": y.get("part", "whole body"), **p}


def check(d) -> dict:
    """A people's data, or ValueError saying what is wrong with it."""
    from splatchar.grown.creator import SLIDERS

    if not isinstance(d, dict) or d.get("version") != 1:
        raise ValueError("not a people file (version 1)")
    out: dict[str, Any] = {"version": 1, "label": str(d.get("label", ""))[:64], "note": str(d.get("note", ""))[:1000]}
    for k in SPREADS:
        s = d.get(k, STRAIGHT if k == "curl" else None)
        if not isinstance(s, dict):
            raise ValueError(f"{k} is missing")
        out[k] = {n: _number(s, n, k) for n in ("mean", "spread", "low", "high", *(("share",) if k == "freckles" else ()))}
        if out[k]["low"] > out[k]["high"] or out[k]["spread"] < 0:
            raise ValueError(f"{k}: low must not be over high, nor the spread under 0")
    for k, parts in (("eyes", ("colour",)), ("hair", ("melanin", "redness"))):
        rows = d.get(k)
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            raise ValueError(f"{k} is a list of colours, each with its share")
        out[k] = [{"share": max(_number(r, "share", k), 0.0),
                   **{p: _colour(r.get(p), k) if p == "colour" else float(np.clip(_number(r, p, k), 0, 1)) for p in parts}}
                  for r in rows]  # fmt: skip
        if not sum(r["share"] for r in out[k]):
            raise ValueError(f"{k}: one share must be over 0")
    p = d.get("pigment") or {"colour": [1, 1, 1], "mean": 0, "spread": 0}
    if not isinstance(p, dict):
        raise ValueError("pigment has a colour, a mean and a spread")
    if not isinstance(d.get("details") or [], list):
        raise ValueError("details is a list")
    out["pigment"] = {"colour": _colour(p.get("colour"), "pigment"), "mean": _number(p, "mean", "pigment"),
                      "spread": _number(p, "spread", "pigment")}  # fmt: skip
    out["details"] = [_detail(y) for y in d.get("details") or []]
    shape = d.get("shape") or {}
    known = {s[0] for s in SLIDERS}
    if not isinstance(shape, dict) or set(shape) - known:
        raise ValueError(f"shape: sliders are {', '.join(sorted(known))}")
    out["shape"] = {}
    for k, v in shape.items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"shape: {k} is [mean, spread]")
        out["shape"][k] = [_number({"mean": v[0]}, "mean", k), _number({"spread": v[1]}, "spread", k)]
    return out


def names() -> list[str]:
    found = {f.stem for f in HERE.glob("*.json")}
    try:
        found |= {f.stem for f in peoples_dir().glob("*.json") if _ID.fullmatch(f.stem)}
    except OSError:
        pass
    return sorted(found)


def path_of(name: str) -> Path | None:
    if isinstance(name, str) and _ID.fullmatch(name):
        for d in (peoples_dir(), HERE):
            if (d / f"{name}.json").is_file():
                return d / f"{name}.json"
    return None


def load(name: str) -> dict:
    f = path_of(name)
    if f is None:
        raise ValueError(f"no people named {name!r}; there are {', '.join(names())}")
    try:
        return check(json.loads(f.read_text(encoding="utf-8")))
    except (OSError, ValueError) as e:
        raise ValueError(f"people {name!r}: {e}") from None


def save(name: str, data: dict) -> Path:
    """Writes a people into the user's folder."""
    if not isinstance(name, str) or not _ID.fullmatch(name):
        raise ValueError("a people's name is lower case letters, digits, _ and -")
    d = check(data)
    folder = peoples_dir()
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    os.replace(tmp, folder / f"{name}.json")
    return folder / f"{name}.json"


# -- blending and drawing -----------------------------------------------------------------------------------------------
def blend(mix: list[tuple[dict, float]]) -> dict:
    """One people between several, by weight."""
    mix = [(d, float(w)) for d, w in mix if w > 0]
    if not mix:
        raise ValueError("a blend needs a people with a weight over 0")
    total = sum(w for _d, w in mix)
    mix = [(d, w / total) for d, w in mix]
    out: dict[str, Any] = {k: {n: sum(w * d[k][n] for d, w in mix) for n in mix[0][0][k]} for k in SPREADS}
    for k in ("eyes", "hair"):
        out[k] = [{**r, "share": w * r["share"] / sum(q["share"] for q in d[k])} for d, w in mix for r in d[k]]
    strong = [(d["pigment"], w * max(d["pigment"]["mean"], 0.0)) for d, w in mix]
    much = sum(s for _p, s in strong)
    colour = np.exp(sum(s * np.log(np.maximum(p["colour"], 0.004)) for p, s in strong) / much) if much else np.ones(3)
    out["pigment"] = {"colour": tuple(float(c) for c in colour), "mean": much,
                      "spread": sum(w * d["pigment"]["spread"] for d, w in mix)}  # fmt: skip
    shape: dict[str, list[float]] = {}
    for d, w in mix:
        for k, (m, s) in d["shape"].items():
            a = shape.setdefault(k, [0.0, 0.0])
            a[0], a[1] = a[0] + w * m, a[1] + w * s
    out["shape"] = shape
    out["details"] = [{**y, "amount": y.get("amount", 1.0) * w} for d, w in mix for y in d["details"]]
    return out


def details(people: dict, seed: int = 0, amount: float = 1.0) -> tuple[R.Layer, ...]:
    """A people's details as layers. ``detail`` in their settings tells them from the skin they go over."""
    out = []
    for i, y in enumerate(people.get("details", ())):
        p = {**R.SETTINGS[y["kind"]], **{k: v for k, v in y.items() if k not in ("kind", "part", "amount")}, "detail": True}
        if "seed" in p:
            p["seed"] = (int(p["seed"]) + int(seed) + 101 * i) & 0x7FFFFFFF
        out.append(R.Layer(y["kind"], {k: tuple(v) if isinstance(v, list) else v for k, v in p.items()}, y["part"], amount * y.get("amount", 1.0)))
    return tuple(out)


def draw(people: dict, seed: int = 0, variation: float = 1.0) -> dict:
    """One person's values: tone, undertone, redness, freckles (a square centimetre), moles, eye colour, hair, pigment
    and body sliders. Each trait has its own numbers from the seed, so changing one spread moves no other trait."""
    z = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x5EED]).standard_normal(8)
    u = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x5EEE]).random(4)

    def one(k: str, z: float) -> float:
        s = people[k]
        return float(np.clip(s["mean"] + variation * s["spread"] * z, s["low"], s["high"]))

    def pick(rows, u: float):
        if variation <= 0:
            return max(rows, key=lambda r: r["share"])
        c = np.cumsum([r["share"] for r in rows])
        return rows[int(np.searchsorted(c, u * c[-1], side="right").clip(0, len(rows) - 1))]

    fr = people["freckles"]
    has = fr["share"] >= 0.5 if variation <= 0 else u[0] < fr["share"]
    pig = people["pigment"]
    eye, hair = pick(people["eyes"], u[1]), pick(people["hair"], u[2])
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x5EEF])
    shape = {k: float(np.clip(m + variation * s * rng.standard_normal(), -3, 3)) for k, (m, s) in sorted(people["shape"].items())}
    return {"tone": one("tone", z[0]), "undertone": one("undertone", z[1]), "redness": one("redness", z[2]),
            "freckles": one("freckles", z[3]) if has else 0.0, "moles": int(round(one("moles", z[4]))),
            "eyes": tuple(eye["colour"]), "hair": {**{k: float(hair[k]) for k in ("melanin", "redness")}, "curl": one("curl", z[6])},
            "pigment": {"colour": tuple(pig["colour"]),
                        "strength": float(np.clip(pig["mean"] + variation * pig["spread"] * z[5], 0, 1)) if pig["mean"] > 0 else 0.0},
            "shape": shape, "details": people.get("details", [])}  # fmt: skip


def draw_mix(mix: list[tuple[str, float]], seed: int = 0, variation: float = 1.0) -> dict:
    mix = [(n, float(w)) for n, w in mix if n and w > 0]
    return {**draw(blend([(load(n), w) for n, w in mix]), seed, variation), "mix": [[n, w / sum(x for _n, x in mix)] for n, w in mix], "seed": int(seed)}


def age_spots(age: float) -> int:
    """How many age spots a body has at an age: none to the late thirties, then more each year (judged)."""
    return int(round(0.035 * max(age - 38.0, 0.0) ** 1.9))


def skin_of(who: dict, seed: int = 0, age: float = 30.0) -> R.Skin:
    """A drawn person's skin."""
    lay = [R.Layer("tone", {**R.TONE, "tone": who["tone"], "undertone": who["undertone"], "redness": who["redness"], "age": age})]
    for kind, key, n in (("freckles", "density", who["freckles"]), ("moles", "count", who["moles"]), ("age spots", "count", age_spots(age))):
        if n > 0:
            lay.append(R.Layer(kind, {**R.MARK[kind], key: n, "seed": int(seed)}))
    if who["pigment"]["strength"] > 0:
        lay.append(R.Layer("pigment", {**R.PIGMENT, **who["pigment"]}))
    lay += details(who, seed)
    return R.Skin(tuple(lay), {}, {"colour": who["eyes"]}, dict(who["hair"]), dict(who))
