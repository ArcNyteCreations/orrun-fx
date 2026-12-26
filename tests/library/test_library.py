# SPDX-License-Identifier: GPL-3.0-or-later
"""The Library (docs/LIBRARY.md): saving, versions, placing, sharing and finding, without a window."""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.library import sources as SRC
from orrunfx.library import store as S


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "library"))
    monkeypatch.setenv("ORRUNFX_PAINT_SHELF", str(tmp_path / "shelf"))
    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path / "nodes"))
    return tmp_path / "library"


def crate(e: Engine, name="crate", at=(0.0, 0.0, 1.0)) -> None:
    e.create_object("rigid_box", name, position=list(at), half_extents=[0.2, 0.2, 0.2])


def state(e: Engine) -> str:
    return json.dumps(e.scene.to_dict(), sort_keys=True)


def one_step(e: Engine, *args, **kwargs) -> dict:
    """Place something; check that it is one undo step and that undo restores the scene exactly."""
    before, n = state(e), len(e.get_history()["undo"])
    out = e.library_place(*args, **kwargs)
    after = state(e)
    assert after != before
    assert len(e.get_history()["undo"]) == n + 1
    e.undo()
    assert state(e) == before
    e.redo()
    assert state(e) == after
    return out


# -- saving and versions ----------------------------------------------------------------------------------------------
def test_save_reopen_and_rebuild_the_index_give_the_same_listing(folder):
    e = Engine()
    crate(e)
    before = state(e)
    r = e.library_save("Wooden crate", objects=["crate"], tags=["Prop", "wood"], about="A crate", licence="CC0")
    assert state(e) == before and r["version"] == 1
    assert e.library_save("wooden CRATE", objects=["crate"], note="heavier")["ref"] == r["ref"]
    want = e.library_search("crate", mine=True)["items"]
    assert [(x["name"], x["version"], x["tags"]) for x in want] == [("Wooden crate", 2, ["prop", "wood"])]
    S._INDEXES.clear()  # a new start of the app
    assert Engine().library_search("crate", mine=True)["items"] == want
    assert S.index().reads == 0  # from the index
    S._INDEXES.clear()
    (folder / "index.json").unlink()
    assert Engine().library_search("crate", mine=True)["items"] == want


def test_a_scene_keeps_its_version_and_says_when_a_newer_one_is_saved(tmp_path):
    e = Engine()
    crate(e)
    ref = e.library_save("Crate", objects=["crate"])["ref"]
    e.library_place(ref, [3.0, 0.0, 0.0])
    (tmp_path / "shots").mkdir()
    e.save_scene(str(tmp_path / "shots" / "a.orrun"))
    e.set_param("crate", "half_extents", [0.5, 0.5, 0.5])
    e.library_save("Crate", objects=["crate"])
    assert e.get_object("crate1")["half_extents"] == [0.2, 0.2, 0.2]  # a placed copy never changes by itself
    uses = Engine().library_uses(ref, folder=str(tmp_path / "shots"))["uses"]
    assert [(u["as"], u["version"], u["newest"], u["newer"]) for u in uses] == [("crate1", 1, 2, True)]
    old, new = e.library_place(f"{ref}@1"), e.library_place(ref)
    assert e.get_object(old["objects"][0])["half_extents"] == [0.2, 0.2, 0.2]
    assert e.get_object(new["objects"][0])["half_extents"] == [0.5, 0.5, 0.5]
    assert [v["v"] for v in e.library_info(ref)["versions"]] == [2, 1]
    e.delete_object("crate1")
    e.delete_nodes(old["objects"])
    assert set(e.scene.graph["library"]) == set(new["objects"])  # a deleted copy is no longer a use


def test_remove_and_restore():
    e = Engine()
    crate(e)
    ref = e.library_save("Crate", objects=["crate"])["ref"]
    e.library_remove(ref)
    assert e.library_search(mine=True)["found"] == 0
    with pytest.raises(CommandError, match="no saved asset"):
        e.library_place(ref)
    assert e.library_restore()["trash"][0]["ref"] == ref
    e.library_restore(ref)
    one_step(e, ref)


def test_edit_favourite_and_recent():
    e = Engine()
    crate(e)
    ref = e.library_save("Crate", objects=["crate"])["ref"]
    e.library_edit(ref, name="Box", tags=["a", "b"], about="x", favourite=True)
    assert e.library_search(favourites=True)["items"][0]["name"] == "Box"
    e.library_edit("light:portrait", favourite=True)
    assert e.library_search(favourites=True)["found"] == 2
    e.library_edit("light:portrait", favourite=False)
    e.library_place("light:portrait")
    e.library_place(ref)
    assert [r["ref"] for r in e.library_search(recent=True)["items"]] == [ref, "light:portrait"]
    with pytest.raises(CommandError, match="not one of your saved"):
        e.library_edit("light:portrait", name="Mine")


def test_a_look_only_asset_is_never_placed_or_passed_on(tmp_path):
    e = Engine()
    crate(e)
    ref = e.library_save("Paid scan", objects=["crate"], look_only=True, licence="Look reference only")["ref"]
    with pytest.raises(CommandError, match="looking at only"):
        e.library_place(ref)
    with pytest.raises(CommandError, match="can't be shared"):
        e.library_export([ref], str(tmp_path / "x"))


# -- placing ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ref", ["light:portrait", "effect:campfire", "terrain:hills", "start:dam_break",
                                 "weather:rain", "cover:broken"])
def test_every_built_in_kind_places_in_one_step(ref):
    e = Engine()
    crate(e)
    one_step(e, ref)


def test_every_built_in_item_can_be_looked_up_and_has_its_words():
    e = Engine()
    items = e.library_search(limit=1000)["items"]
    assert {i["kind"] for i in items} >= {"material", "lighting", "sky", "effect", "terrain", "scene"}
    for i in items:
        assert SRC.lookup(i["ref"]) == i
        assert i["name"] and i["about"]


@pytest.mark.usefixtures("vulkan")
def test_an_object_stands_at_the_point_with_its_solver_keys_and_modifiers():
    e = Engine()
    crate(e)
    e.set_keyframe("crate", "position.x", 0, 0.0)
    e.set_keyframe("crate", "position.x", 24, 2.0)
    ref = e.library_save("Crate", objects=["crate"])["ref"]
    other = Engine()
    out = one_step(other, ref, [5.0, 1.0, 0.0])
    name = out["objects"][0]
    assert np.allclose(other.get_object(name)["position"], [5.0, 1.0, 0.2])
    keys = other.get_animation(name)
    assert "position.x" in json.dumps(keys)
    assert other.evaluate_param(name, "position", 24)[0] == pytest.approx(7.0)
    other.step(1)  # wired into a solver: it simulates


def test_a_painted_field_with_its_picture_works_after_the_picture_is_gone(tmp_path):
    from orrunfx.terrain.images import write_png

    pic = tmp_path / "art" / "label.png"
    pic.parent.mkdir()
    write_png(pic, np.full((8, 8, 3), 200, np.uint8))
    e = Engine()
    e.create_node("field_box", "tin")
    e.set_node_flag("tin", "display", True)
    e.paint_smart_material("tin", "painted_metal_worn")
    e.paint_fill_image("tin", str(pic))
    show = e.scene.graph["display"]
    r = e.library_save("Tin", objects=[show])
    assert not r["missing"]
    shutil.rmtree(pic.parent)
    other = Engine()
    out = one_step(other, r["ref"], [2.0, 0.0, 0.0])
    text = json.dumps(other.scene.graph)
    assert "label.png" in text and str(pic) not in text.replace("\\\\", "\\")
    assert len(other.paint_layers(out["objects"][0])) == len(e.paint_layers(show))
    try:
        from orrunfx.paint.gpu import gpu

        gpu()
    except Exception:  # noqa: BLE001 - no Vulkan device: paint cooks on one, so there is no field to measure
        return
    lo, hi = other.field(other.scene.graph["display"]).bounds()
    assert (lo[0] + hi[0]) / 2 == pytest.approx(2.0, abs=0.05) and lo[2] == pytest.approx(0.0, abs=0.05)


def test_an_effect_that_rides_on_a_box_brings_the_box():
    e = Engine()
    crate(e, "torch")
    e.create_pyro("campfire", "flame", attach_to="torch")
    ref = e.library_save("Torch", objects=["flame"])["ref"]
    other = Engine()
    crate(other, "torch", (9.0, 9.0, 9.0))
    out = one_step(other, ref, [1.0, 0.0, 0.0])
    ride = other.scene.graph["nodes"][out["objects"][0]]["params"]["attach_to"]
    assert ride != "torch" and ride in other.scene.object_names()


def test_cloth_and_its_pins_come_along():
    e = Engine()
    e.new_scene("cloth_gate")
    names = [n for n in e.scene.object_names() if e._in_scene(e.scene.find(n))]
    r = e.library_save("Outfit", objects=names)
    other = Engine()
    other.new_scene("cloth_gate")
    pins = len(other.scene.attachments)
    out = one_step(other, r["ref"], [4.0, 0.0, 0.0])
    assert len(out["objects"]) == len(names) and not set(out["objects"]) & set(names)
    assert len(other.scene.attachments) == 2 * pins
    lo = min(p.lo[0] for p in other._map_proxies() if p.name in out["objects"])
    assert lo > 2.0


def test_brick_objects_travel_with_their_stores(folder):
    e = Engine()
    e.create_node("field_sphere", "ball")
    e.bricks_from_field("ball", "rock", resolution=24)
    ref = e.library_save("Rock", objects=["rock"])["ref"]
    other = Engine()
    out = one_step(other, ref, [3.0, 0.0, 0.0])
    p = next(p for p in other._map_proxies() if p.name == out["objects"][0])
    assert (p.lo[0] + p.hi[0]) / 2 == pytest.approx(3.0, abs=0.1)
    other.save_scene(str(folder.parent / "rock.orrun"))
    assert Engine().load_scene(str(folder.parent / "rock.orrun"))


def test_lighting_and_sky(tmp_path):
    e = Engine()
    e.apply_light_preset("portrait")
    e.set_lighting(exposure=1.5)
    ref = e.library_save("My light", kind="lighting")["ref"]
    other = Engine()
    one_step(other, ref)
    assert other.get_lighting()["exposure"] == 1.5
    assert other.library_uses(ref)["uses"][0]["as"] == "lighting"
    sky = tmp_path / "field.hdr"
    sky.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n" + bytes([128, 128, 128, 129] * 2))
    ref = other.library_save("Field sky", kind="sky", file=str(sky), licence="CC0")["ref"]
    sky.unlink()
    one_step(other, ref)
    assert other.get_lighting()["world"]["kind"] == "hdri"
    assert other.library_uses(ref)["uses"][0]["as"] == "sky"


def test_a_whole_scene_opens_or_joins(tmp_path):
    e = Engine()
    crate(e)
    e.create_node("field_sphere", "ball")
    e.bricks_from_field("ball", "rock", resolution=24)
    ref = e.library_save("Set", kind="scene")["ref"]
    assert e.scene_path is None
    other = Engine()
    other.library_place(ref)
    assert set(other.scene.object_names()) == {"crate"} and other.scene.bricks and other.scene_path is None
    third = Engine()
    crate(third, "mine")
    third.save_scene(str(tmp_path / "shot.orrun"))
    out = one_step(third, ref, [2.0, 0.0, 0.0])
    assert f"{out['reference']}:crate" in third.scene.object_names()
    assert third.library_uses(ref)["uses"][0]["version"] == 1


def test_what_cannot_be_saved_is_said():
    e = Engine()
    crate(e)
    for names, why in ((["nope"], "nothing in the scene"), (["rigid_solver"], "not an object"), ([], "which objects")):
        with pytest.raises(CommandError, match=why):
            e.library_save("X", objects=names)
    with pytest.raises(CommandError, match="kind is one of"):
        e.library_save("X", kind="shoe")
    with pytest.raises(CommandError, match="not a library item"):
        e.library_place("__class__:x")
    assert e.library_search(mine=True)["found"] == 0


def test_a_model_brings_its_textures(tmp_path, monkeypatch):
    from orrunfx_gltf import write_prop

    monkeypatch.setenv("ORRUNFX_IMPORT_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "prop").mkdir()
    file = write_prop(tmp_path / "prop")
    e = Engine()
    r = e.library_save("Prop", kind="model", file=str(file))
    shutil.rmtree(tmp_path / "prop")
    assert len(list((S.version_dir(S.get(r["ref"][6:])) / "files").rglob("*.*"))) > 1
    out = one_step(e, r["ref"], [1.0, 0.0, 0.0])
    lo, hi = e.field(e.scene.graph["display"]).bounds()
    assert (lo[0] + hi[0]) / 2 == pytest.approx(1.0, abs=0.05) and lo[2] == pytest.approx(0.0, abs=0.05)
    assert e.library_uses(r["ref"])["uses"][0]["as"] == out["nodes"][0]


# -- sharing ----------------------------------------------------------------------------------------------------------
def bundle(e: Engine, tmp_path):
    crate(e)
    ref = e.library_save("Crate", objects=["crate"], tags=["prop"])["ref"]
    return ref, e.library_export([ref], str(tmp_path / "give"))["path"]


def test_a_bundle_round_trip(tmp_path, monkeypatch):
    e = Engine()
    ref, path = bundle(e, tmp_path)
    mine = S.payload(S.get(ref[6:]))
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "theirs"))
    assert e.library_import(path)["assets"][0]["ref"] == ref
    a = S.get(ref[6:])
    assert S.payload(a) == mine and S.verify(a) == [] and a["tags"] == ["prop"]
    e.library_import(path)  # again: nothing new, nothing lost
    assert len(S.get(ref[6:])["versions"]) == 1


@pytest.mark.parametrize("harm", ["byte", "outside", "extra", "bomb", "not"])
def test_a_harmful_bundle_adds_nothing(tmp_path, monkeypatch, harm):
    e = Engine()
    _ref, path = bundle(e, tmp_path)
    with zipfile.ZipFile(path) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    head = json.loads(parts["bundle.json"])
    key = next(k for k in parts if k.endswith("payload.json"))
    if harm == "byte":
        parts[key] = parts[key].replace(b"rigid", b"rigit", 1)
    elif harm == "outside":
        parts["../evil.txt"] = b"x"
        head["files"]["../evil.txt"] = [1, "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"]
    elif harm == "extra":
        parts["more.txt"] = b"x"
    elif harm == "bomb":
        parts[key] += b" " * 5_000_000
    parts["bundle.json"] = json.dumps(head).encode()
    bad = tmp_path / "bad.orrunlib"
    if harm == "not":
        bad.write_bytes(b"hello")
    else:
        with zipfile.ZipFile(bad, "w", zipfile.ZIP_DEFLATED) as z:
            for n, b in parts.items():
                z.writestr(n, b)
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "theirs"))
    with pytest.raises(CommandError):
        e.library_import(str(bad))
    assert e.library_search(mine=True)["found"] == 0
    assert not (tmp_path / "evil.txt").exists() and not list((tmp_path / "theirs").glob(".new-*"))


def test_a_payload_cannot_name_a_file_outside_its_asset():
    e = Engine()
    crate(e)
    ref = e.library_save("Crate", objects=["crate"])["ref"]
    f = S.version_dir(S.get(ref[6:])) / "payload.json"
    d = json.loads(f.read_text("utf-8"))
    d["roots"] = ["{files}/../../../../etc/passwd"]
    f.write_text(json.dumps(d), "utf-8")
    with pytest.raises(CommandError, match="outside itself"):
        e.library_place(ref)
    with pytest.raises(CommandError, match="changed or missing"):
        e.library_export([ref], str(f.parent / "x"))


def test_another_folder_is_read_only_unless_allowed(tmp_path, monkeypatch):
    e = Engine()
    crate(e)
    ref = e.library_save("Crate", objects=["crate"])["ref"]
    shared = tmp_path / "library"
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "mine"))
    assert e.library_search(mine=True)["found"] == 0
    e.library_folders(add=str(shared))
    assert e.library_search(mine=True)["found"] == 1
    one_step(e, ref)
    with pytest.raises(CommandError, match="read-only"):
        e.library_remove(ref)
    e.library_folders(add=str(shared), writable=True)
    e.library_edit(ref, name="Ours")
    e.library_folders(remove=str(shared))
    assert e.library_search(mine=True)["found"] == 0 and (shared / "index.json").exists()


# -- found in review --------------------------------------------------------------------------------------------------
def pasted(e, kind):
    return [n["params"] for n in e.scene.graph["nodes"].values() if n["type"] == kind][-1]


def test_objects_behind_a_scale_land_where_they_are_put():
    e = Engine()
    crate(e, at=(1.0, 0.0, 1.0))
    src = e._report["makers"]["crate"]

    def scaled(g):
        t = g.add_node("transform", "big", {"scale": 2.0})
        for x in [x for x in g.links if x["from"] == src]:
            g.disconnect(x["from"], x["out"], x["to"], x["in"])
            g.connect(t, "objects", x["to"], x["in"])
        g.connect(src, "objects", t, "objects")

    e._edit("scale", scaled)
    ref = e.library_save("Big", objects=["crate"])["ref"]
    one_step(e, ref, [7.0, 0.0, 0.0])
    new = next(b for b in e.scene.rigid_boxes if b.name != "crate")
    assert np.allclose(new.position, [7.0, 0.0, 0.4]) and np.allclose(new.half_extents, 0.4)


def test_smoke_that_rides_on_a_box_stays_on_it_and_an_impact_moves_with_its_wall():
    e = Engine()
    crate(e)
    e.create_object("gas_domain", "air", lo=[-1, -1, 0], hi=[1, 1, 3], voxel_size=0.1)
    e.create_object("gas_source", "smoke", center=[0.0, 0.0, 0.3], attach_to="crate")
    ref = e.library_save("Smoking crate", objects=["crate", "smoke"])["ref"]
    e.library_place(ref, [5.0, 0.0, 0.0])
    assert np.allclose(pasted(e, "gas_source")["center"], [0.0, 0.0, 0.3])
    assert pasted(e, "gas_source")["attach_to"] != "crate"
    e.create_object("breakable", "wall", position=[0, 0, 0.5], half_extents=[0.5, 0.1, 0.5], impact=[0, 0, 0.5],
                    impact_focus=1.0)
    ref = e.library_save("Wall", objects=["wall"])["ref"]
    e.library_place(ref, [10.0, 0.0, 0.0])
    assert np.allclose(pasted(e, "breakable")["impact"], [10.0, 0.0, 0.5])


def test_undo_gives_back_where_a_deleted_strap_came_from():
    e = Engine()
    e.create_object("strap", "belt", start=[0.0, 0.0, 1.0], end=[1.0, 0.0, 1.0])
    ref = e.library_save("Belt", objects=["belt"])["ref"]
    name = e.library_place(ref, [3.0, 0.0, 0.0])["objects"][0]
    before = state(e)
    e.delete_object(name)
    assert name not in (e.scene.graph.get("library") or {})
    e.undo()
    assert state(e) == before and name in e.scene.graph["library"]


def test_a_renamed_asset_is_restored_to_the_folder_scenes_know():
    e = Engine()
    crate(e)
    ref = e.library_save("Crate", objects=["crate"])["ref"]
    home = S.get(ref[6:])["home"]
    e.library_edit(ref, name="Something else")
    e.library_remove(ref)
    e.library_restore(ref)
    assert S.get(ref[6:])["home"] == home


def test_a_bundle_that_clashes_adds_nothing(tmp_path, monkeypatch):
    e = Engine()
    crate(e)
    a, b = (e.library_save(n, objects=["crate"])["ref"] for n in ("A", "B"))
    out = e.library_export([a, b], str(tmp_path / "two"))["path"]
    first, second = sorted((a, b))
    e.library_remove(first)
    shutil.rmtree(S.user_root() / ".trash")
    d = S.version_dir(S.get(second[6:]))
    v = json.loads((d / "version.json").read_text("utf-8"))
    v["files"]["payload.json"][1] = "0" * 64
    (d / "version.json").write_text(json.dumps(v), "utf-8")
    with pytest.raises(CommandError, match="other contents"):
        e.library_import(out)
    assert [x["ref"] for x in e.library_search(mine=True)["items"]] == [second]


@pytest.mark.parametrize("bad", [{"missing": 5}, {"bytes": [1]}, {"bytes": "x"}])
def test_one_damaged_asset_never_stops_the_library(folder, bad):
    e = Engine()
    crate(e)
    ref = e.library_save("Crate", objects=["crate"])["ref"]
    f = folder / "broken" / "asset.json"
    f.parent.mkdir()
    d = json.loads((folder / S.get(ref[6:])["home"] / "asset.json").read_text("utf-8"))
    d["versions"][0].update(bad)
    f.write_text(json.dumps(d), "utf-8")
    S.index().refresh()
    assert len(S.index().damaged()) == 1
    assert e.library_save("Another", objects=["crate"])["version"] == 1


def test_a_new_picture_does_not_hide_a_damaged_file(tmp_path):
    from orrunfx.terrain.images import write_png

    e = Engine()
    crate(e)
    ref = e.library_save("Crate", objects=["crate"])["ref"]
    pic = tmp_path / "p.png"
    write_png(pic, np.zeros((8, 8, 3), np.uint8))
    e.library_edit(ref, picture=str(pic))
    assert S.verify(S.get(ref[6:])) == []
    (S.version_dir(S.get(ref[6:])) / "payload.json").write_text("{}", "utf-8")
    e.library_edit(ref, picture=str(pic))
    assert S.verify(S.get(ref[6:])) == ["payload.json"]


def test_favourite_free_materials_are_listed_without_asking_their_site(monkeypatch):
    from orrunfx.paint import library as L

    monkeypatch.setattr(L, "_list", lambda *_a, **_k: pytest.fail("asked the site"))
    S.set_favourite("web:polyhaven/rusty_metal_02", True)
    S.used("web:ambientcg/Wood001")
    assert [r["ref"] for r in SRC.find(favourites=True)] == ["web:polyhaven/rusty_metal_02"]
    assert [r["ref"] for r in SRC.find(recent=True)] == ["web:ambientcg/Wood001"]


def test_files_a_model_reads_but_are_gone_are_named(tmp_path):
    from orrunfx.library.files import closure

    (tmp_path / "a.obj").write_text("mtllib my mats.mtl\n", "utf-8")
    (tmp_path / "my mats.mtl").write_text("map_Kd skin colour.png\nmap_Bump -bm 0.5 -o 0 0 0 bump map.png\n", "utf-8")
    (tmp_path / "skin colour.png").write_bytes(b"x")
    have, gone = closure(tmp_path / "a.obj")
    assert [f.name for f in have] == ["a.obj", "my mats.mtl", "skin colour.png"]
    assert gone == [str(tmp_path / "bump map.png")]


def test_a_moved_library_still_opens_its_scenes(tmp_path, monkeypatch):
    e = Engine()
    crate(e)
    ref = e.library_save("Set", kind="scene")["ref"]
    e.library_place(ref)
    shutil.move(tmp_path / "library", tmp_path / "moved")
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "moved"))
    S._INDEXES.clear()
    e.library_place(ref)
    ready = next((tmp_path / "moved").rglob("from.txt"))
    assert ready.read_text("utf-8").startswith(str(tmp_path / "moved"))


def test_a_look_only_file_cannot_leave_inside_another_asset(tmp_path):
    sky = tmp_path / "sky.hdr"
    sky.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x80\x80\x80\x80")
    e = Engine()
    ref = e.library_save("Sky", kind="sky", file=str(sky))["ref"]
    e.library_place(ref)
    e.library_edit(ref, look_only=True)
    with pytest.raises(CommandError, match="looking at only"):
        e.library_save("My light", kind="lighting")


def test_a_rename_cannot_take_a_used_name_and_a_version_is_not_a_favourite():
    e = Engine()
    crate(e)
    a, b = (e.library_save(n, objects=["crate"])["ref"] for n in ("A", "B"))
    with pytest.raises(CommandError, match="already the name"):
        e.library_edit(b, name="a")
    e.library_edit(a, name="A ", favourite=True)
    e.library_edit(f"{b}@1", favourite=True)
    assert set(S.favourites()) == {a, b}


@pytest.mark.parametrize("raw", [b"{nope", b"[]", b'{"format": "x"}'])
def test_a_bundle_with_a_broken_description_is_refused_plainly(tmp_path, raw):
    import hashlib

    f = tmp_path / "x.orrunlib"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("0123456789ab/asset.json", raw)
        z.writestr("bundle.json", json.dumps({"format": S.BUNDLE, "format_version": 1, "files": {
            "0123456789ab/asset.json": [len(raw), hashlib.sha256(raw).hexdigest()]}}))
    with pytest.raises(S.LibraryError):
        S.bring_in(f)


# -- pictures ---------------------------------------------------------------------------------------------------------
def test_every_preset_the_app_ships_has_its_picture():
    """A new preset needs one too: scripts/library_pictures.py makes what is missing."""
    rows = [*SRC._built_in(), *SRC._skies(), *SRC._props()]
    assert [r["ref"] for r in rows if not r["picture"]] == []
    shown = {Path(r["picture"]) for r in rows}
    assert {f for f in SRC.PICTURES.rglob("*") if f.is_file()} == shown  # and none is left of a preset that went away
    for f in shown:
        data = f.read_bytes()
        assert data[:2] == b"\xff\xd8" and 1500 < len(data) < 100_000, f


# -- size -------------------------------------------------------------------------------------------------------------
def test_ten_thousand_assets_search_quickly(folder):
    from orrunfx_testing import assert_fast

    folder.mkdir()
    row = {"v": 1, "saved": "2026-12-22T00:00:00+00:00", "note": "", "bytes": 1, "picture": "", "missing": []}
    ix = S.index()
    for i in range(10_000):
        aid = f"{i:012x}"
        meta = S.check({"format": S.FORMAT, "format_version": 1, "id": aid, "name": f"Part {i}", "kind": "object",
                        "about": "A part", "tags": [f"set{i % 50}"], "versions": [row]})
        ix._rows[str(folder / f"part-{aid}")] = {"stamp": [0, 0], "meta": meta}
    ix.loaded, ix.changes = True, 1
    assert len(SRC.find("part 77")) > 0  # rows are made once
    t0 = time.perf_counter()
    SRC.find("part 9999")
    assert_fast(time.perf_counter() - t0, 0.05, "searching 10,000 assets")
    assert [r["name"] for r in SRC.find("part 9999")] == ["Part 9999"]
    assert len(SRC.find("", tags=["set7"])) == 200
