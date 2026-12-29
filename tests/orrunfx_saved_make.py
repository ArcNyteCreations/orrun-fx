# SPDX-License-Identifier: GPL-3.0-or-later
"""Scenes saved by this build, for later builds to open (tests/scene/test_saved_scenes.py).

    python tests/orrunfx_saved_make.py [FOLDER]     writes FOLDER/<scene format>.zip (default tests/data/scenes/saved)
    python tests/orrunfx_saved_make.py people [FOLDER]     writes FOLDER/<scene format>-people.zip: characters and their packages

67.zip and 67-people.zip were made by the build of 2026-12-29, the first one whose scenes are kept. Never make them again with a later build;
a later format gets a zip of its own when it brings something these scenes don't have."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path


def scenes():
    """(name, a function that builds it in an engine)."""
    import numpy as np

    from orrunfx.core.commands import PRESETS
    from orrunfx.core.effect_presets import EFFECTS

    for p in PRESETS:
        yield p, lambda e, p=p: e.new_scene(p)

    def effects(e):
        for k in EFFECTS:
            e.create_effect(k)

    def parts(e):
        def on(x, deg):
            a = np.radians(deg)
            return [float(x), float(-np.cos(a)), float(np.sin(a))]

        e.create_node("field_cylinder", "hull", {"radius": 1.0, "height": 2.6, "rotation": [0, 90, 0]})
        n = e.parts_add("hull")["node"]
        a = e.parts_panel(n, on(-0.6, -40), on(0.0, 0))["part"]
        hatch = e.parts_panel(n, on(-0.59, 1), on(0.59, 40), settings={"name": "Hatch"})["part"]
        e.parts_ribs_behind(n)
        e.parts_bolt_ring(n, a)
        e.parts_hinge(n, hatch, at=on(0.0, 39))

    def sculpted(e):
        e.create_node("field_sphere", "ball", {"radius": 0.1})
        e.sculpt_stroke("ball", {"brush": "draw", "radius": 0.03, "strength": 0.8, "dabs": [[0.0, 0.0, 0.1], [0.01, 0.0, 0.1]]})
        e.create_node("field_box", "box")
        e.bricks_from_field("box", "rock", resolution=24)
        e.brick_edit("rock", {"kind": "sphere", "centre": [0.5, 0.5, 0.5], "radius": 0.3}, "subtract", blend=0.05)

    def machine(e):
        from orrunfx.rig.examples import excavator

        excavator(e)

    def clothes(e):
        e.dress(outfit={"name": "kit", "resolution": 0.08, "pieces": [{"kind": "skirt", "length": "knee"}]})

    def keyed(e):  # keys, an expression that reads another node, a node asset, a subnet, a parent, lights, an option
        e.create_node("field_box", "post")
        e.create_node("field_sphere", "ball", {"radius": 0.2})
        e.set_keyframe("ball", "radius", 0, 0.2)
        e.set_keyframe("ball", "radius", 24, 0.4)
        e.set_expression("post", "size.x", 'ch("ball.radius") * 2')
        e.create_node("grid", "floor_grid")
        e.create_node("transform_geometry", "lift", {"translate": [0.0, 0.0, 0.5]})
        e.connect("floor_grid", "geometry", "lift", "geometry")
        e.create_asset(["floor_grid", "lift"], "Lifted floor", save=False)
        e.attach_object("ball", "post")
        e.set_lighting(world={"kind": "sky"})
        e.set_render_settings(spp=64, min_bounces=2)

    def vehicle(e):
        e.vehicle_sample()

    def village(e):
        e.village_add(count=12, seed=4)

    def land(e):
        e.terrain_start("hills", build=False)

    for f in (effects, parts, sculpted, machine, clothes, keyed, vehicle, village, land):
        yield f.__name__, f


def people():
    """Scenes with characters. The packages (their bodies) are in the zip once, and each scene names them as ``PEOPLE``/..."""
    made: dict[str, str] = {}

    def body(e, name):
        if "person" not in made:
            made["person"] = e.new_person("Man", age=40, sex="male", look=False)["package"]
            e.delete_object("Man")
        e.create_object("character", name, package=made["person"], tier="far")
        return name

    def acting(e):  # keys, a pinned foot, locks, breathing, a layer, the face, where they look
        n = body(e, "Actor")
        e.character_motion(n, "wave")
        e.pose_joint(n, "l_lowarm", {"flexion": 40.0}, frame=60)
        e.pose_pin(n, "l_foot", 0, 24)
        e.rig_setup(n, locks={"l_lowarm": ["pronation"]}, limits="stop")
        e.character_breathing(n, True)
        e.anim_layer(n, "extra", weight=0.5)
        e.face_expression(n, "smile", frame=12)
        e.face_blink(n, end=96)
        e.character_look_at(n, [1.0, -2.0, 1.6], frame=6)

    def dressed(e):
        n = body(e, "Dressed")
        outfits = e.list_outfits()["outfits"]
        e.character_outfit(n, next(iter(outfits)) if isinstance(outfits, dict) else outfits[0]["name"], colours={"top": "red"}, fit="loose")
        e.character_hair(n, "bob", settings={"length": 1.0})
        e.character_facial_hair(n, beard="short", brows="bushy")

    def armored(e):
        n = body(e, "Knight")
        armors = e.list_armors()["armors"]
        e.character_armor(n, next(iter(armors)) if isinstance(armors, dict) else armors[0]["name"], {"metal": "bronze"}, pieces={"pauldrons": {"size": 1.2}})

    def stone(e):
        n = body(e, "Stone")
        patterns = e.list_patterns()["patterns"]
        e.character_hide(n, next(iter(patterns)) if isinstance(patterns, dict) else patterns[0]["name"], areas={"forearms": {"width": 160}})

    def flesh(e):
        from orrunfx.flesh.commands import QUALITY

        e._flesh_put(body(e, "Flesh"), "tissue", {**QUALITY["draft"], "before": {"tier": "far", "activation": "keys"}})  # (without its set up, a big file)

    def sewn(e):
        n = body(e, "Tailored")
        e.dress(outfit={"name": "kit", "resolution": 0.08, "pieces": [{"kind": "skirt", "length": "knee"}]}, character=n)

    def grown(e):
        e.new_character("Grown", tier="far", seed=3)

    for f in (acting, dressed, armored, stone, flesh, sewn, grown):
        yield f.__name__, f


PEOPLE = "@people"  # in a scene of the zip: the folder its characters' packages are in


def main(folder: Path, some: str = "") -> int:
    from orrunfx.core.commands import Engine
    from orrunfx.scene.fileformat import FORMAT_VERSION

    bad = 0
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["ORRUNFX_ASSET_DIR"] = os.environ["ORRUNFX_LIBRARY_DIR"] = tmp + "/own"
        os.environ["ORRUNFX_CHARACTER_DIR"] = tmp + "/scenes/people"
        home = Path(tmp) / "scenes"
        home.mkdir()
        for name, build in people() if some else scenes():
            e = Engine()
            e.new_scene()
            try:
                print(name, flush=True)
                build(e)
                e.save_scene(str(home / f"{name}.orrun"))
            except Exception as err:  # noqa: BLE001 - say it and go on: the rest is still worth having
                bad += 1
                print(f"{name}: {type(err).__name__}: {str(err)[:300]}")
                (home / f"{name}.orrun").unlink(missing_ok=True)
        if not some:
            shot = Engine()  # a layer over another scene, that changes a setting of it and nothing else
            shot.new_scene()
            shot.add_reference("set", str(home / "keyed.orrun"))
            shot.save_scene(str(home / "layer.orrun"))
            shot.load_scene(str(home / "layer.orrun"))
            shot.set_node_param("set:ball", "center", [1.0, 0.0, 0.0])
            shot.save_scene(str(home / "layer.orrun"))
        out = folder / f"{FORMAT_VERSION}{some and '-'}{some}.zip"
        packed = zipfile.ZIP_LZMA if some else zipfile.ZIP_DEFLATED
        with zipfile.ZipFile(out, "w", packed, compresslevel=9) as z:
            for p in sorted(home.rglob("*")):
                if p.is_file() and p.relative_to(home).parts[0] != "hides":  # (stones laid on a skin are laid again)
                    text = p.read_bytes()
                    if p.suffix == ".orrun":
                        text = text.replace((tmp + "/scenes/people").encode(), PEOPLE.encode())
                        assert tmp.encode() not in text, f"{p.name} names a file of this machine"
                        text = json.dumps(json.loads(text), separators=(",", ":"), ensure_ascii=False).encode()
                    z.writestr(zipfile.ZipInfo(str(p.relative_to(home).as_posix())), text, packed)
        print(f"{out}: {out.stat().st_size:,} bytes")
    return bad


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
    args = sys.argv[1:]
    some = args.pop(0) if args and args[0] == "people" else ""
    sys.exit(main(Path(args[0]) if args else Path(__file__).parent / "data" / "scenes" / "saved", some))
