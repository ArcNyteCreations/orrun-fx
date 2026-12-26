# SPDX-License-Identifier: GPL-3.0-or-later
"""Everything the Library lists. Each part of the app keeps its own store; it joins here with one listing function.

A row: ``ref`` (what ``library_place`` takes), ``kind`` (one of KINDS), ``name``, ``about``, ``tags``, ``licence``,
``source`` (where it comes from), ``group`` (a heading inside its kind), ``picture`` (a file, or ""), ``here`` (its
files are on this computer), ``saved`` (the person's own) and ``look_only``. To add a store: write a function that
returns rows, give it a ref prefix, add it to SOURCES, and place that prefix in ``commands.LibraryCommands``.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from . import store as S

# kind: (label, the kind a saved asset of it is stored as, or None when it can't be saved here)
KINDS: dict[str, tuple[str, str | None]] = {
    "object": ("Objects", "object"), "model": ("Models", "model"), "material": ("Materials", None),
    "lighting": ("Lighting", "lighting"), "sky": ("Skies", "sky"), "effect": ("Smoke, fire and weather", None),
    "terrain": ("Terrains", None), "plant": ("Plants", None), "building": ("Buildings", None), "scene": ("Scenes", "scene"), "rig": ("Rig parts", "rig"), "node": ("Node assets", None),
}
PICTURES = Path(__file__).with_name("pictures")
BUILT_IN = "Orrun FX"
INCLUDED = "Free to use in anything you make"  # the presets the app ships
POLY = "Poly Haven"
SITES = {"polyhaven": POLY, "ambientcg": "ambientCG"}


def row(ref: str, kind: str, name: str, about: str = "", *, tags=(), licence: str = "", source: str = BUILT_IN,
        group: str = "", picture: str | Path | None = None, here: bool = True, saved: bool = False, **more) -> dict:
    if picture is None:
        prefix, _, key = ref.partition(":")
        f = PICTURES / prefix / f"{key}.jpg"
        picture = f if f.is_file() else ""
    licence = licence or (INCLUDED if source == BUILT_IN else "")
    return {"ref": ref, "kind": kind, "name": name, "about": about, "tags": list(tags), "licence": licence,
            "source": source, "group": group, "picture": str(picture), "here": here, "saved": saved,
            "look_only": False, **more}


def title(key: str) -> str:
    return key.replace("_", " ").strip().capitalize()


def _lighting() -> list[dict]:
    from ..look import lighting as LT

    return [row(f"light:{p.name}", "lighting", p.label, p.about, tags=[p.group.lower()], group=p.group)
            for p in LT.presets()]


def _effects() -> list[dict]:
    from ..gas.presets import describe

    return [row(f"effect:{d['name']}", "effect", d["label"], d["help"], tags=["smoke", "fire"]) for d in describe()]


def _weather() -> list[dict]:
    from ..weather.presets import describe

    return [row(f"weather:{d['name']}", "effect", d["label"], d["help"], tags=["weather"], group="Weather")
            for d in describe()]


def _forces() -> list[dict]:
    from ..coupling.force_presets import describe

    return [row(f"force:{d['name']}", "effect", d["label"], d["help"], tags=["force"], group="Forces") for d in describe()]


def _covers() -> list[dict]:
    from ..weather.cover import describe

    return [row(f"cover:{d['name']}", "sky", d["label"], d["help"], tags=["clouds", "weather"], group="Moving clouds")
            for d in describe()]


def _terrains() -> list[dict]:
    from ..terrain.presets import PRESETS

    return [row(f"terrain:{k}", "terrain", p["label"], p["help"], tags=["landscape"]) for k, p in PRESETS.items()]


def _rocks() -> list[dict]:
    from ..rocks import presets as RP

    return [row(f"rock:{k}", "object", RP.label(k), RP.about(k), tags=["rock", RP.group(k).lower()], group=f"Rocks: {RP.group(k).lower()}")
            for k in RP.names()]


PLANT_GROUPS = {"palm": "Trees", "grass": "Grass", "stem": "Flowers and low plants", "rosette": "Flowers and low plants", "vine": "Climbers", "mushroom": "Fungi and moss", "moss": "Fungi and moss"}


def _plants() -> list[dict]:
    from ..plants.communities import COMMUNITIES, community
    from ..plants.presets import preset, presets
    from ..plants.sets import SIGNS

    out = [row(f"growth:{k.replace(' ', '_')}", "plant", title(k), "Grows on the terrain or surface shown: " + ", ".join(dict.fromkeys(m.name for m in community(k))),
               tags=["forest", "scatter"], group="Whole landscapes") for k in COMMUNITIES]
    for k in presets():
        s = preset(k)
        about = f"{s.latin}. " if s.latin else ""
        out.append(row(f"plant:{k.replace(' ', '_')}", "plant", title(k), f"{about}{s.tall(s.age):.3g} m tall; every part can be changed", tags=[s.form],
                       group="Not of this Earth" if not s.latin and s.form != "vine" else PLANT_GROUPS.get(s.form, "Trees" if s.tall(s.age) > 6 else "Bushes")))
    return out + [row(f"life:{k.replace(' ', '_')}", "plant", v.label, v.help, tags=["scatter", "age"], group="Signs of life and age") for k, v in SIGNS.items()]


def _buildings() -> list[dict]:
    from ..village.design import KINDS as MADE
    from ..village.folk import FREE
    from ..village.sets import PLACES, RUINS

    out = [row(f"place:{k}", "building", p.label, p.help + ". Every house can be changed", tags=["village", p.people], group=p.group) for k, p in PLACES.items()]
    out += [row(f"house:{k.replace(' ', '_')}", "building", title(k), FREE[k][3] if k in FREE else "Built of single stones, beams and straw; its size, style, people and age can be changed", tags=["building"], group="Buildings") for k in MADE]
    return out + [row(f"ruin:{k}", "building", r.label, r.help, tags=["ruin", "age"], group="Ruins") for k, r in RUINS.items()]


def _starts() -> list[dict]:
    from ..core.places import GROUP, PLACES
    from ..scene.presets import PRESETS

    return [row(f"start:{k}", "scene", p.label, p.description, tags=["start", *(["place"] if p.group == GROUP else [])],
                group=GROUP if p.group == GROUP else "Start scenes") for k, p in {**PLACES, **PRESETS}.items()]


def _smart() -> list[dict]:
    from ..paint.smart import builtin_names

    return [row(f"smart:{k}", "material", title(k), about, tags=["smart"], group="Smart materials")
            for k, about in builtin_names().items()]


@lru_cache(maxsize=1)
def _built_in() -> tuple[dict, ...]:
    return tuple(r for make in (_lighting, _effects, _weather, _forces, _covers, _terrains, _rocks, _plants, _buildings, _starts, _smart) for r in make())


def _shelf() -> list[dict]:
    from ..paint.smart import shelf_items

    return [row(f"shelf:{k}", "material", title(k), d["description"], tags=["smart"], group="My smart materials",
                source="Paint shelf", picture="") for k, d in shelf_items().items() if d["kind"] == "material"]


def _node_assets() -> list[dict]:
    from ..core.assets import library

    out: dict[str, dict] = {}
    for a in library():
        if "type" in a:  # newest version first: older ones of the same asset stay behind it
            out.setdefault(a["type"], row(f"node:{Path(a['path']).name}", "node", a["label"], a["help"],
                                          source="Node assets", picture="", version=a["version"]))
    return list(out.values())


def _skies() -> list[dict]:
    from ..look.lighting import HDRIS, hdri_path

    return [row(f"hdri:{k}", "sky", title(k), "A photographed sky that lights the shot", tags=["hdri"], licence="CC0",
                source=POLY, group="HDRIs", here=hdri_path(k) is not None) for k in HDRIS]


@lru_cache(maxsize=1)
def _prop_rows() -> tuple[tuple[tuple[str, ...], dict], ...]:
    from . import props as P

    out = []
    for k, p in P.props().items():
        about = " × ".join(f"{v:.2g}" if v < 1 else f"{v:.3g}" for v in p["size"]) + f" m. By {', '.join(p['by'])}"
        if p.get("clips"):
            about = f"Moves: {', '.join(p['clips'])}. {about}"
        if p.get("note"):
            about += f". {p['note']}"
        homes = tuple(f"{p['files']}_{r}" for r in P.RESOLUTIONS)
        out.append((homes, row(f"prop:{k}", "model", p["name"], about, tags=[p["what"], *p["tags"]], licence=p["licence"], source=P.site_of(k),
                               group=p["group"], page=p["page"], size=p["size"], clips=p.get("clips", []))))
    return tuple(out)


def _props() -> list[dict]:
    from . import props as P

    disk = P.on_disk()
    return [{**r, "here": any(h in disk for h in homes)} for homes, r in _prop_rows()]


def _saved_row(a: dict) -> dict:
    last = a["versions"][-1]
    pic = os.path.join(a["home"], f"v{last['v']}", last["picture"]) if last["picture"] else ""
    return {**row(f"saved:{a['id']}", a["kind"], a["name"], a["about"], tags=a["tags"], licence=a["licence"],
                  source=a["source"] or "My library", group="Saved", picture=pic, saved=True),
            "look_only": a["look_only"], "version": last["v"], "when": last["saved"], "writable": a["writable"],
            "here": not last["missing"]}


SOURCES: tuple[Callable[[], list[dict]], ...] = (lambda: list(_built_in()), _shelf, _node_assets, _skies, _props)
_LOCK = threading.Lock()
_saved: tuple[object, list[tuple[str, dict]]] = (None, [])


def saved() -> list[tuple[str, dict]]:
    """(words to search, row) of the saved assets, made again only when the index changed."""
    global _saved
    ix = S.index()
    if not ix.loaded:
        ix.refresh()
    stamp = (id(ix), ix.changes, tuple((f["path"], f["writable"]) for f in S.folders()))
    with _LOCK:
        if _saved[0] != stamp:
            _saved = (stamp, [(_hay(r), r) for r in map(_saved_row, ix.rows())])
        return _saved[1]


def _hay(r: dict) -> str:
    return " ".join((r["name"], r["ref"].partition(":")[2], *r["tags"], r["group"], r["about"], r["source"],
                     KINDS[r["kind"]][0])).lower().replace("_", " ")


def web(words: str, limit: int) -> tuple[list[dict], dict]:
    """Free materials from Poly Haven and ambientCG (their lists are kept a week): (rows, sites not reached)."""
    from ..paint import library as L

    got = L.search(words, "", limit)
    return [row(f"web:{m['source']}/{m['id']}", "material", m["name"], "", tags=m["tags"], licence="CC0",
                source=SITES[m["source"]], group="Free materials", picture="", here=bool(m["here"]),
                size_m=m["size_m"], found=got["found"]) for m in got["materials"]], got["offline"]


def _web_row(ref: str) -> dict | None:
    """A free material from the list kept on this computer; None for any other ref."""
    prefix, _, key = ref.partition(":")
    site, _, name = key.partition("/")
    if prefix != "web" or site not in SITES or not name:
        return None
    from ..paint import library as L

    m = L.kept(site).get(name) or {"name": title(name), "tags": [], "size_m": 1.0}
    return row(ref, "material", m["name"], "", tags=m["tags"][:12], licence="CC0", source=SITES[site],
               group="Free materials", picture="", here=bool(L.here(site, name)), size_m=m["size_m"])


def find(words: str = "", kind: str = "", tags=(), favourites: bool = False, recent: bool = False,
         mine: bool = False) -> list[dict]:
    """The rows that match, without the free materials (``web``): every word in the name, tags, about or source."""
    want = words.lower().replace("_", " ").split()
    tags = {t.lower() for t in tags}
    pairs = list(saved())
    if not mine:
        pairs += [(_hay(r), r) for make in SOURCES for r in make()]
    liked = S.favourites()
    if not mine and (favourites or recent):  # the free materials among them (their sites are not asked)
        pairs += [(_hay(r), r) for r in map(_web_row, {*liked, *S.recent()}) if r is not None]
    out = [r for hay, r in pairs if (not kind or r["kind"] == kind) and all(w in hay for w in want)
           and (not tags or tags <= set(r["tags"]))]
    if favourites:
        out = [r for r in out if r["ref"] in set(liked)]
    if recent:
        place = {r: i for i, r in enumerate(S.recent())}
        return sorted((r for r in out if r["ref"] in place), key=lambda r: place[r["ref"]])
    if want:  # words in the name first
        return sorted(out, key=lambda r: (-sum(w in r["name"].lower() for w in want), not r["saved"]))
    return out


def lookup(ref: str) -> dict:
    """One row by its ref (a saved asset's ref may name a version: ``saved:<id>@2``)."""
    prefix, _, key = str(ref).partition(":")
    if prefix == "saved":
        return _saved_row(S.get(key.partition("@")[0]))
    if prefix == "web":
        site, _, name = key.partition("/")
        if site not in SITES or not name:
            raise S.LibraryError(f"no free material {ref!r}")
        from ..paint import library as L

        m = next((a for a in L._list(site) if a["id"] == name), None)
        if m is None:
            raise S.LibraryError(f"{SITES[site]} has no material {name!r}")
        return row(ref, "material", m["name"], "", tags=m["tags"][:12], licence="CC0", source=SITES[site],
                   group="Free materials", picture="", here=bool(L.here(site, name)), size_m=m["size_m"])
    for make in SOURCES:
        for r in make():
            if r["ref"] == ref:
                return r
    raise S.LibraryError(f"nothing in the library is called {ref!r} (library_search lists what there is)")
