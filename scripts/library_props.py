# SPDX-License-Identifier: GPL-3.0-or-later
"""Write ``src/orrunfx/library/props.json``, the list of ready-made models (docs/LIBRARY.md "Models").

    python scripts/library_props.py --cache /tmp/props [--hashes sha256.json]

``MODELS`` below says which of Poly Haven's CC0 models are in and ``RIGGED`` which of Grab3D's animals and monsters, under which heading and what each one is. The script asks the site
for their files, downloads the 1k ones into ``--cache`` to measure them, and records every file's address, size and sha256
(``--hashes`` keeps the sums between runs: working them out reads every file, 5 GB). Look at a new model before adding it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.polyhaven.com/"
SITE = "https://dl.polyhaven.org/file/ph-assets/Models/"
OUT = Path(__file__).resolve().parents[1] / "src" / "orrunfx" / "library" / "props.json"

# heading: (what its things are, "id  id=Another name  id#part,part=Name  id:what ...")
MODELS: dict[str, tuple[str, str]] = {
    "Seating": ("seat", """painted_wooden_bench; painted_wooden_chair_01; painted_wooden_chair_02; WoodenChair_01=Gothic high chair; Rockingchair_01=Rocking chair;
        dining_chair_02; gallinera_chair=Farmhouse chair; painted_wooden_stool; wooden_stool_01=Three-legged stool; wooden_stool_02=Small milking stool; folding_wooden_stool;
        ArmChair_01=Armchair; GreenChair_01=Green chair; painted_wooden_sofa; Sofa_01; chinese_armchair; Ottoman_01"""),
    "Tables": ("table", """wooden_table_02; painted_wooden_table; WoodenTable_01=Plank table; WoodenTable_02=Round wooden stand; WoodenTable_03=Table with drawers;
        round_wooden_table_01; round_wooden_table_02; small_wooden_table_01; side_table_01; side_table_tall_01=Tall side table;
        dining_table=Dining table with a cloth; gothic_coffee_table; wooden_picnic_table; gallinera_table=Farmhouse table; SchoolDesk_01=School desk"""),
    "Beds": ("bed", "GothicBed_01=Gothic bed; old_bed_frame; vintage_day_bed; throw_pillows_01=Throw pillows:decoration"),
    "Cupboards and shelves": ("storage", """painted_wooden_cabinet; painted_wooden_cabinet_02; painted_wooden_shelves; wooden_bookshelf_worn=Worn bookshelf;
        wooden_display_shelves_01; Shelf_01=White bookshelf; vintage_wooden_drawer_01=Chest of small drawers; GothicCabinet_01=Gothic cabinet;
        GothicCommode_01=Gothic commode; painted_wooden_nightstand; vintage_cabinet_01=Vintage glass cabinet; chinese_cabinet; drawer_cabinet"""),
    "Barrels, crates and chests": ("container", """wine_barrel_01; wooden_barrels_01#wooden_barrels_01_barrel01=Old barrel;
        wooden_barrels_01#wooden_barrels_01_barrel02=Broken barrel; wooden_crate_01=Crate with a latch; wooden_crate_02; treasure_chest;
        wooden_bucket_01; wooden_bucket_02; wicker_basket_01; wicker_basket_02=Wicker basket with a lid; CheeseBox_01=Cheese box;
        old_military_crate#*_a=Old army crate; old_military_crate#*_b=Old army crate, open"""),
    "Kitchen and table": ("kitchen", """brass_pan_01; brass_pot_01; brass_pot_02; ceramic_pot; jug_01; metal_jug; brass_goblets#brass_goblet_01=Brass goblet;
        brass_goblets#brass_goblet_02=Brass goblet 2; brass_goblets#brass_goblet_03=Brass goblet 3; wooden_bowl_01; wooden_bowl_02; carved_wooden_plate;
        wooden_cutting_board; wooden_spoon; tea_set_01=Tea set; tea_set_01#tea_set_01_teapot_*=Teapot; tea_set_01#tea_set_01_cup_small_01=Tea cup;
        tea_set_01#tea_set_01_plate_large_circular_03=Plate; wine_bottles_01=Wine bottles; wine_bottles_01#wine_bottles_01_bordeaux=Bordeaux bottle;
        wine_bottles_01#wine_bottles_01_alsace=Alsace bottle; wine_bottles_01#wine_bottles_01_burgundy=Burgundy bottle;
        wine_bottles_01#wine_bottles_01_champagne=Champagne bottle; fish_knife; pot_enamel_01=Enamel pot"""),
    "Food": ("food", """food_apple_01=Apple; food_pears_asian_01=Asian pears; food_pears_asian_01#food_pears_asian_01_a=Asian pear; food_pomegranate_01=Pomegranate;
        lemon; yellow_onion; food_ginger_01=Ginger; croissant; bananas#bananas_bunch=Bunch of bananas; bananas#bananas_a=Banana"""),
    "Light and fire": ("light", """Lantern_01; wooden_lantern_01; vintage_oil_lamp; brass_diya_lantern; wooden_candlestick;
        brass_candleholders#brass_candleholder_01=Brass candleholder; brass_candleholders#brass_candleholder_02=Brass candleholder 2;
        brass_candleholders#brass_candleholder_03=Brass candleholder 3; lantern_chandelier_01; Chandelier_01; stone_fire_pit:fire; street_lamp_01;
        street_lamp_02; barrel_stove:fire; scandinavian_masonry_heater:fire"""),
    "Tools": ("tool", """wooden_axe; wooden_axe_02; wooden_axe_03; hatchet; wooden_hammer_01=Wooden mallet; cross_pein_hammer; sledgehammer_01; handsaw_wood=Handsaw;
        hand_plane_no4=Hand plane; picke_dirty_01=Pickaxe; rusted_spade_01; trowel_01; wooden_broom; wooden_ladder; wooden_ladder_02;
        watering_can_metal_01=Metal watering can; spinning_wheel_01; bench_vice_01"""),
    "Weapons and shields": ("weapon", """antique_estoc; ornate_medieval_dagger; ornate_medieval_mace; ornate_war_hammer; kite_shield; antique_katana_01;
        katana_stand_01; wooden_handle_saber; cannon_01"""),
    "Castle and pier": ("building", """large_castle_door; large_iron_gate; modular_fort_01#modular_fort_01_tower_round=Fort, round tower;
        modular_fort_01#modular_fort_01_wall_thick_straight_01=Fort, thick wall; modular_fort_01#modular_fort_01_wall_thick_straight_02=Fort, thick wall 2;
        modular_fort_01#modular_fort_01_wall_thick_corner_01=Fort, thick corner; modular_fort_01#modular_fort_01_wall_thick_corner_02=Fort, thick corner 2;
        modular_fort_01#modular_fort_01_wall_thick_end_01=Fort, end of a thick wall; modular_fort_01#modular_fort_01_wall_thick_thin_transition_01=Fort, thick to thin wall;
        modular_fort_01#modular_fort_01_wall_thin_straight_01=Fort, thin wall; modular_fort_01#modular_fort_01_wall_thin_straight_02=Fort, thin wall 2;
        modular_fort_01#modular_fort_01_wall_thin_corner_01=Fort, thin corner; modular_fort_01#modular_fort_01_wall_thin_gate_01=Fort, gate;
        modular_fort_01#modular_fort_01_wall_walkway_straight_01=Fort, wall walk; modular_fort_01#modular_fort_01_wall_walkway_corner_01=Fort, wall walk corner;
        modular_fort_01#modular_fort_01_wall_stairs_straight_01=Fort, stairs; modular_wooden_pier#modular_wooden_pier_section_01=Wooden pier;
        modular_wooden_pier#modular_wooden_pier_section_02=Wooden pier 2; modular_wooden_pier#modular_wooden_pier_section_03=Wooden pier 3;
        modular_wooden_pier#modular_wooden_pier_section_04=Wooden pier 4; modular_wooden_pier#modular_wooden_pier_section_05=Wooden pier 5"""),
    "Books and decoration": ("decoration", """book_encyclopedia_set_01=Row of old books:book; chess_set; ceramic_vase_01; ceramic_vase_02; ceramic_vase_03;
        antique_ceramic_vase_01; brass_vase_01; planter_pot_clay=Clay plant pot; planter_box_01; ornate_mirror_01; fancy_picture_frame_01; marble_bust_01;
        gothic_statue; lion_head=Stone lion head; horse_statue_01; carved_wooden_elephant; mantel_clock_01; vintage_grandfather_clock_01=Grandfather clock;
        seadogs_compass=Ship's compass; round_spectacles; standing_chalkboard_01"""),
    "Boats": ("boat", "ship_pinnace=Pinnace, a small sailing ship; dutch_ship_medium=Dutch sailing ship"),
    "Animals": ("animal", "street_rat=Rat"),
}  # fmt: skip
GRAB = "https://grab3d.com/"  # rigged animals and monsters, CC0 (https://grab3d.com/license/)
GRAB_NOTE = "Began as an AI-made mesh, reworked by hand"  # as the maker says of these
# left out as too cartoon-like: krampus, yeti, stylized-zombie, orc, goblin, skeleton-warrior
RIGGED: dict[str, tuple[str, str]] = {  # heading: (what, "page/id=Name ...")
    "Animals": ("animal", """animals/alpaca; animals/arabian-horse; animals/arctic-wolf; animals/crested-porcupine; animals/dachshund; animals/dromedary-camel;
        animals/european-badger; animals/golden-hamster; animals/golden-retriever; animals/grizzly-bear; animals/jaguar; animals/labrador-retriever;
        animals/maine-coon-cat; animals/north-american-beaver=Beaver; animals/red-deer-stag; animals/river-otter; animals/snow-leopard;
        animals/striped-hyena; animals/wild-boar"""),
    "Monsters": ("monster", """creatures/mummy; creatures/stone-golem; creatures/werewolf; characters/troll; characters/dragonkin"""),
}  # fmt: skip
SCALE = {"food_ginger_01": 0.28, "street_rat": 2.0}  # the two that are not the size of the real thing
LIES = ("tool", "weapon", "kitchen")  # what falls over when it is taller than it is wide: these lie on their flat side


def entries():
    """(heading, what, site id, parts, name or "") of every line of MODELS."""
    for group, (what, text) in MODELS.items():
        for line in text.split(";"):
            m = re.fullmatch(r"([\w]+)(?:#([\w*,]+))?(?:=([^:]+))?(?::(\w+))?", " ".join(line.split()))
            if m is None:
                raise SystemExit(f"{group}: can't read {line!r}")
            yield group, m[4] or what, m[1], m[2] or "", m[3] or ""


def get(url: str) -> bytes:
    if not url.startswith((API, SITE, GRAB)):
        raise SystemExit(f"{url}: not one of the sites' addresses")
    ask = urllib.request.Request(url, headers={"User-Agent": "library-list"})  # noqa: S310 (https, the host is checked above)
    with urllib.request.urlopen(ask, timeout=60) as r:  # noqa: S310
        return r.read()


def files_of(key: str) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    """({detail: files}, the model's own first; what its glTF does not say of its see-through materials). The site's glTF names JPEG
    colour pictures, which have no alpha, for glass, sails, labels and flames; their opacity is a picture of its own beside them."""
    out, extra, listed = {}, {}, json.loads(get(f"{API}files/{key}"))
    for res, kinds in listed.get("gltf", {}).items():
        f = kinds["gltf"]
        if res in ("1k", "2k", "4k"):
            out[res] = [{"path": Path(f["url"]).name, **f}, *({"path": p, **x} for p, x in f["include"].items())]
    out = dict(sorted(out.items()))
    g = json.loads(get(next(iter(out.values()))[0]["url"]))
    for m in g.get("materials", ()):
        flat = m.get("pbrMetallicRoughness", {})
        if m.get("alphaMode") not in ("MASK", "BLEND") or flat.get("baseColorFactor", [1, 1, 1, 1])[3] < 1:
            continue
        pic = g["images"][g["textures"][flat["baseColorTexture"]["index"]]["source"]]["uri"] if "baseColorTexture" in flat else ""
        kind = re.sub(r"_?diff_\dk\.\w+$", "", Path(pic).name).removeprefix(key).strip("_")
        of = next((k for w in ("alpha", "opacity") if (k := f"{kind}_{w}".strip("_")) in listed), "")
        flame = m["name"].endswith("_flame")
        e = {"alpha": of or "bright"} if of or flame else {"opacity": 0.12} if m["name"].endswith("_glass") and "KHR_materials_transmission" not in m.get("extensions", {}) else {}
        if flame:
            e["glow"] = 6.0
        if e:
            extra[m["name"]] = e
        for res, files in out.items() if of else ():
            if all(f["path"] != f"{of}.jpg" for f in files):
                files.append({"path": f"{of}.jpg", **listed[of][res]["jpg"]})
    return out, extra


def summed(f: dict, known: dict) -> str:
    if not known.get(f["url"]):
        data = get(f["url"])
        if hashlib.md5(data).hexdigest() != f["md5"]:  # noqa: S324 (the site's own sum)
            raise SystemExit(f"{f['url']}: not what the site says it is")
        known[f["url"]] = hashlib.sha256(data).hexdigest()
    return known[f["url"]]


def rigged(row: tuple[str, str, str, str]) -> tuple[str, dict, dict]:
    """(id, item, files) of one of Grab3D's rigged models; its page must say CC0."""
    group, what, page, name = row
    slug = page.split("/")[1]
    if "License CC0 1.0" not in re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", get(f"{GRAB}models/{page}/").decode())):
        raise SystemExit(f"{page}: its page does not say CC0")
    tail = f"{slug}-rigged/{slug}-rigged.glb"
    data = get(f"{GRAB}dl/{tail}")
    head = json.loads(data[20 : 20 + int.from_bytes(data[12:16], "little")])
    clips = sorted((a["name"] for a in head["animations"]), key=lambda c: (c != "idle", c != "walk", c))
    item = {"name": name or plain(slug.replace("-", " ")), "group": group, "what": what, "files": slug.replace("-", "_"), "tags": [what, "rigged", *slug.split("-")],
            "by": ["Grab3D"], "page": f"{GRAB}models/{page}/", "licence": "CC0", "note": GRAB_NOTE, "clips": clips if "idle" in clips else ["idle", *clips]}  # fmt: skip
    if "idle" not in clips:
        item["stand"] = "walk"  # it has none: standing is made from its walk (core/model_nodes.py)
    return item["files"], item, {"site": "grab3d", "res": {"2k": [[f"{slug}.glb", tail, len(data), hashlib.sha256(data).hexdigest()]]}}


def plain(name: str) -> str:
    """The site's name without its number: "Wine Barrel 01" is "Wine barrel"."""
    return re.sub(r"\s+\d+$", "", name.replace("_", " ")).strip().capitalize()


def size_of(g) -> list[float]:
    used = g.P[sorted(set(g.vertex_point.tolist()))]
    return (used.max(0) - used.min(0)).tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--hashes", type=Path)
    a = ap.parse_args()
    os.environ["ORRUNFX_PROPS_DIR"] = str(a.cache)
    from orrunfx.core import nodegraph  # noqa: F401  (first: it loads the node library)
    from orrunfx.core import model_nodes as MN
    from orrunfx.library import props as P

    known = json.loads(a.hashes.read_text()) if a.hashes and a.hashes.exists() else {}
    listed = json.loads(get(API + "assets?type=models"))
    rows, sets = list(entries()), {}
    with ThreadPoolExecutor(8) as ex:
        ids = list(dict.fromkeys(r[2] for r in rows))
        for key, (found, extra) in zip(ids, ex.map(files_of, ids), strict=True):
            sums = list(ex.map(lambda f: summed(f, known), [f for fs in found.values() for f in fs]))
            s = iter(sums)
            sets[key] = {"site": "polyhaven", "res": {r: [[f["path"], f["url"].removeprefix(SITE), f["size"], next(s)] for f in fs] for r, fs in found.items()},
                         **({"looks": extra} if extra else {})}
    if a.hashes:
        a.hashes.write_text(json.dumps(known))
    beasts = [(g, w, *(x.strip() for x in f"{ln}=".split("=")[:2])) for g, (w, t) in RIGGED.items() for ln in t.split(";")]
    with ThreadPoolExecutor(6) as ex:
        beasts = list(ex.map(rigged, beasts))
    items, names = {}, set()
    for group, what, key, parts, name in rows:
        d = listed[key]
        base = name or plain(d["name"])
        name, k = base, 2
        while name in names:
            name, k = f"{base} {k}", k + 1
        names.add(name)
        ref = key if not parts else parts if "*" not in parts else f"{key}_{re.sub(r'[^a-z]', '', parts.split('_')[-1]) or parts.split('_')[-2]}"
        items[ref] = {"name": name, "group": group, "what": what, "files": key, **({"parts": parts} if parts else {}),
                      "tags": sorted({t.lower() for t in d["tags"]})[:12], "by": sorted(d["authors"]), "page": f"https://polyhaven.com/a/{key}", "licence": "CC0"}
    items |= {ref: it for ref, it, _f in beasts}
    whole = {"items": items, "files": {**sets, **{ref: f for ref, _it, f in beasts}}}
    P._catalogue.cache_clear()
    P._catalogue = lambda: whole
    for ref, it in items.items():
        if it["files"] in SCALE:
            it["scale"] = SCALE[it["files"]]
        w, d, h = size_of(MN.model(P.fetch(ref, "1k"), it, it.get("clips", [""])[0]).at(0.0))
        if it["what"] in LIES and h > 2.0 * max(w, d) and not ref.startswith(("wine_bottles", "wooden_ladder")):
            it["rest"] = [0.0, 90.0, 90.0] if w < d else [-90.0, 0.0, 0.0]
        g = MN.model(P.fetch(ref, "1k"), it, it.get("clips", [""])[0]).at(0.0)
        it["size"], it["faces"] = [round(v, 4) for v in size_of(g)], len(g.prim_start) - 1
    text = json.dumps(whole, ensure_ascii=False, separators=(",", ":"))
    OUT.write_text(text.replace('},"', '},\n"').replace(']],"', ']],\n "') + "\n", encoding="utf-8")
    print(f"{len(whole['items'])} models from {len(whole['files'])} downloads")


if __name__ == "__main__":
    main()
