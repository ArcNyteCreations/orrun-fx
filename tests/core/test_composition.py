# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene composition (format 13, docs/COMPOSITION.md): layers, references, payloads, sparse overrides, time
samples, brick store frames, the USD mapping and the brick manifest's out-of-core summaries."""

from __future__ import annotations

import json
import random

import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene import compose as C
from orrunfx.scene.fileformat import FORMAT_VERSION


def _prop(tmp_path, name="prop.orrun", density=800.0):
    e = Engine()
    e.new_scene()
    e.create_object("rigid_box", name="crate", position=[0.3, 0.3, 0.5], density=density)
    e.save_scene(str(tmp_path / name))
    return tmp_path / name


def _boxes(e):
    return {o.name: o for o in e.scene.rigid_boxes}


# -- merge and diff ---------------------------------------------------------------------------------------------
def _rand(rng, depth=0):
    if depth > 2 or rng.random() < 0.3:
        return rng.choice([rng.random(), rng.randint(0, 9), "a", [1, 2, 3], None, True])
    return {rng.choice("abcdef"): _rand(rng, depth + 1) for _ in range(rng.randint(0, 4))}


def test_merge_of_diff_gives_back_the_flat_dict():
    rng = random.Random(3)
    for _ in range(400):
        weak, flat = _rand(rng), _rand(rng)
        if not isinstance(weak, dict) or not isinstance(flat, dict):
            continue
        assert C.merge(weak, C.diff(flat, weak) or {}) == flat


def test_keyed_lists_merge_by_identity_and_delete():
    weak = {"bricks": [{"name": "a", "store": "x"}, {"name": "b", "store": "y"}],
            "graph": {"nodes": {}, "links": [{"from": "p", "out": "o", "to": "q", "in": "i"}]}}
    flat = {"bricks": [{"name": "b", "store": "z"}, {"name": "c", "store": "w"}],
            "graph": {"nodes": {}, "links": []}}
    d = C.diff(flat, weak)
    assert {"name": "a", C.DELETE: True} in d["bricks"]
    assert {"name": "b", "store": "z"} in d["bricks"]
    assert d["graph"]["links"] == [{"from": "p", "out": "o", "to": "q", "in": "i", C.DELETE: True}]
    back = C.merge(weak, d)
    assert sorted(b["name"] for b in back["bricks"]) == ["b", "c"] and back["graph"]["links"] == []


# -- layers -----------------------------------------------------------------------------------------------------
def test_sublayer_override_is_sparse_and_follows_the_layer(tmp_path):
    base = Engine()
    base.new_scene("fluid_tank_gate")
    base.save_scene(str(tmp_path / "base.orrun"))
    shot = Engine()
    shot.new_scene()
    shot.save_scene(str(tmp_path / "shot.orrun"))
    shot.add_sublayer("base.orrun")
    assert "heavy" in shot.scene.graph["nodes"]
    shot.set_node_param("heavy", "density", 2500.0)
    shot.delete_node("light")
    shot.save_scene(str(tmp_path / "shot.orrun"))
    d = json.loads((tmp_path / "shot.orrun").read_text())
    assert d["compose"] == {"sublayers": ["base.orrun"], "references": []}
    assert d["graph"]["nodes"]["heavy"] == {"params": {"density": 2500.0}}  # only what differs
    assert d["graph"]["nodes"]["light"] == {C.DELETE: True}
    assert "water" not in d["graph"]["nodes"] and "rigid_boxes" not in d
    # the layer changes underneath: the shot sees it and keeps its own opinions
    base.set_node_param("neutral", "density", 1111.0)
    base.save_scene(str(tmp_path / "base.orrun"))
    again = Engine()
    out = again.load_scene(str(tmp_path / "shot.orrun"))
    assert out["layers"] == [str(tmp_path / "base.orrun")]
    b = _boxes(again)
    assert b["heavy"].density == 2500.0 and b["neutral"].density == 1111.0 and "light" not in b
    assert again.scene.liquid_bodies  # the layer's water came through


def test_a_layer_loop_and_a_missing_layer_are_refused(tmp_path):
    (tmp_path / "a.orrun").write_text(json.dumps({"format": {"name": "orrun-scene", "version": FORMAT_VERSION},
                                                  "compose": {"sublayers": ["b.orrun"]}}))
    (tmp_path / "b.orrun").write_text(json.dumps({"format": {"name": "orrun-scene", "version": FORMAT_VERSION},
                                                  "compose": {"sublayers": ["a.orrun"]}}))
    with pytest.raises(CommandError, match="loop"):
        Engine().load_scene(str(tmp_path / "a.orrun"))
    (tmp_path / "c.orrun").write_text(json.dumps({"format": {"name": "orrun-scene", "version": FORMAT_VERSION},
                                                  "compose": {"sublayers": ["gone.orrun"]}}))
    with pytest.raises(CommandError, match="gone.orrun is missing"):
        Engine().load_scene(str(tmp_path / "c.orrun"))


# -- references and payloads -------------------------------------------------------------------------------------
def test_references_are_named_placed_and_overridden(tmp_path):
    _prop(tmp_path)
    shot = Engine()
    shot.new_scene()
    shot.save_scene(str(tmp_path / "shot.orrun"))
    shot.add_reference("c1", "prop.orrun", translate=[1.0, 0.0, 0.0])
    shot.add_reference("c2", "prop.orrun", translate=[[0, [0.0, 2.0, 0.0]], [24, [0.0, 3.0, 0.0]]], scale=2.0)
    b = _boxes(shot)
    assert b["c1:crate"].position == pytest.approx((1.3, 0.3, 0.5))
    assert b["c2:crate"].position == pytest.approx((0.6, 2.6, 1.0))
    assert b["c2:crate"].half_extents == pytest.approx(tuple(2 * h for h in b["c1:crate"].half_extents))
    keys = shot.scene.graph["nodes"]["c2::place0"]["anim"]["translate.y"]
    assert keys == [[0.0, 2.0, "linear"], [24.0, 3.0, "linear"]]
    assert list(shot.scene.graph["nodes"]).count("rigid_solver") == 1  # the references join the scene's solver
    shot.set_node_param("c1:crate", "density", 900.0)
    shot.save_scene(str(tmp_path / "shot.orrun"))
    d = json.loads((tmp_path / "shot.orrun").read_text())
    assert d["graph"] == {"nodes": {"c1:crate": {"params": {"density": 900.0}}}}
    again = Engine()
    again.load_scene(str(tmp_path / "shot.orrun"))
    b = _boxes(again)
    assert b["c1:crate"].density == 900.0 and b["c2:crate"].density == 800.0


def test_unloaded_payload_keeps_its_overrides_as_orphans(tmp_path):
    _prop(tmp_path)
    shot = Engine()
    shot.new_scene()
    shot.save_scene(str(tmp_path / "shot.orrun"))
    shot.add_reference("big", "prop.orrun", payload=True)
    shot.set_node_param("big:crate", "density", 450.0)
    shot.set_reference("big", loaded=False)
    assert "big:crate" not in _boxes(shot)
    assert shot.describe_composition()["orphans"]["nodes"] == ["big:crate"]
    shot.save_scene(str(tmp_path / "shot.orrun"))
    again = Engine()
    again.load_scene(str(tmp_path / "shot.orrun"))
    assert "big:crate" not in _boxes(again)
    again.set_reference("big", loaded=True)
    assert _boxes(again)["big:crate"].density == 450.0
    again.undo()
    assert "big:crate" not in _boxes(again)
    again.redo()
    assert _boxes(again)["big:crate"].density == 450.0


def test_undo_of_a_reference_and_bad_arcs(tmp_path):
    _prop(tmp_path)
    shot = Engine()
    shot.new_scene()
    shot.save_scene(str(tmp_path / "shot.orrun"))
    shot.add_reference("c1", "prop.orrun")
    assert "c1:crate" in _boxes(shot)
    shot.undo()
    assert not shot.scene.compose and "c1:crate" not in _boxes(shot)
    with pytest.raises(CommandError, match="cannot contain"):
        shot.add_reference("a:b", "prop.orrun")
    with pytest.raises(CommandError, match="missing"):
        shot.add_reference("x", "nowhere.orrun")
    with pytest.raises(CommandError, match="not a payload"):
        shot.add_reference("c1", "prop.orrun")
        shot.set_reference("c1", loaded=False)


def test_flat_copy_round_trips_through_the_autosave_shape(tmp_path):
    """Undo steps and the autosave hold the flat scene (compose marked flat, paths absolute): loading that dict
    gives the same scene, and saving it again from anywhere writes the same opinions."""
    _prop(tmp_path)
    shot = Engine()
    shot.new_scene()
    shot.save_scene(str(tmp_path / "shot.orrun"))
    shot.add_reference("c1", "prop.orrun")
    shot.delete_node("c1:crate")
    d = shot.scene.to_dict()
    assert d["compose"]["flat"] is True and d["compose"]["references"][0]["asset"] == str(tmp_path / "prop.orrun")
    (tmp_path / "sub").mkdir()
    rec = tmp_path / "sub" / "recovered.orrun"
    rec.write_text(json.dumps({"format": {"name": "orrun-scene", "version": FORMAT_VERSION}, **d}))
    e = Engine()
    e.load_scene(str(rec))
    assert "c1:crate" not in _boxes(e)
    e.save_scene(str(rec))
    saved = json.loads(rec.read_text())
    assert saved["compose"]["references"][0]["asset"] == "../prop.orrun"
    assert saved["graph"]["nodes"] == {"c1:crate": {C.DELETE: True}}


def test_settings_of_a_plain_scene_do_not_shadow_its_first_layer(tmp_path):
    base = Engine()
    base.new_scene()
    base.set_settings(fps=30.0)
    base.save_scene(str(tmp_path / "base.orrun"))
    shot = Engine()
    shot.new_scene()
    shot.save_scene(str(tmp_path / "shot.orrun"))
    shot.add_sublayer("base.orrun")
    assert shot.scene.settings.fps == 30.0


# -- time: brick store frames ---------------------------------------------------------------------------------------
def test_brick_frames_hold_save_and_share_chunks(tmp_path):
    e = Engine()
    e.new_scene()
    e.create_node("field_sphere", "ball", {"radius": 0.3})
    e.set_keyframes("ball", "radius", [[0, 0.3, "constant"], [2, 0.3, "linear"], [4, 0.45, "linear"]])
    out = e.bake_brick_frames("ball", "ball_b", 0, 4, step=1, resolution=32)
    b = e.scene.bricks[0]
    assert out["frames"] == 5 and out["stores"] == len(b["frames"]) >= 2
    assert b["frames"][0][0] == 0.0 and b["store"] == b["frames"][0][1]
    first, last = e.brick_gen_at("ball_b", 0), e.brick_gen_at("ball_b", 10)
    assert first.hash() == b["frames"][0][1] and last.hash() == b["frames"][-1][1]
    assert e.brick_gen_at("ball_b", 1).hash() == first.hash()  # held until the next sample
    e.save_scene(str(tmp_path / "anim.orrun"))
    again = Engine()
    again.load_scene(str(tmp_path / "anim.orrun"))
    assert again.brick_gen_at("ball_b", 4).hash() == b["frames"][-1][1]
    with pytest.raises(CommandError, match="frame"):
        again.set_brick_frames("ball_b", [[0, "sha256:" + "0" * 64]])


# -- out-of-core hooks in the brick manifest ------------------------------------------------------------------------
def test_manifest_v2_index_reads_no_chunks(tmp_path):
    from orrunfx.unified import gen as GN
    from orrunfx.unified import genstore as S
    from orrunfx.unified.bricks import BrickStore

    e = Engine()
    e.new_scene()
    e.create_node("field_sphere", "ball", {"radius": 0.3})
    f = e.field("ball")
    g = GN.new_gen(BrickStore.from_field(f, 0.6 / 64))
    S.save(g, tmp_path)
    import shutil

    shutil.copytree(tmp_path / "chunks", tmp_path / "kept")
    shutil.rmtree(tmp_path / "chunks")  # the index needs the manifest alone
    idx = S.open_index(tmp_path, g.hash())
    (tmp_path / "kept").rename(tmp_path / "chunks")
    assert idx.levels == g.levels
    for lv in range(g.levels):
        assert sum(c[2] for c in idx.chunks[lv]) == g.count(lv)
        coords = GN.unmorton(g.keys(lv))
        lo = [min(c[4][a] for c in idx.chunks[lv]) for a in range(3)]
        hi = [max(c[5][a] for c in idx.chunks[lv]) for a in range(3)]
        assert lo == coords.min(0).tolist() and hi == (coords.max(0) + 1).tolist()
    assert any(c[6] == 0 for c in idx.chunks[0])  # the surface is in some level-0 chunk
    blo, bhi = idx.box(0, 0)
    assert all(a < b for a, b in zip(blo, bhi, strict=True))
    assert idx.read_chunk(0, 0) == g.chunk_bytes(0, 0)
    # a version-1 manifest still opens, and its index is worked out from its chunks
    mp = tmp_path / f"{g.hash().split(':')[1]}.json"
    man = json.loads(mp.read_text())
    man["version"] = 1
    man["levels"] = [[e[:2] for e in lv] for lv in man["levels"]]
    mp.write_text(json.dumps(man))
    assert S.load(tmp_path, g.hash()).hash() == g.hash()
    assert S.open_index(tmp_path, g.hash()).chunks == idx.chunks


# -- USD mapping ----------------------------------------------------------------------------------------------------
def test_usd_layer_stack_composes_like_the_scene(tmp_path):
    from pxr import Usd

    _prop(tmp_path)
    base = Engine()
    base.new_scene("fluid_tank_gate")
    base.save_scene(str(tmp_path / "base.orrun"))
    shot = Engine()
    shot.new_scene()
    shot.save_scene(str(tmp_path / "shot.orrun"))
    shot.add_sublayer("base.orrun")
    shot.add_reference("c1", "prop.orrun", translate=[[0, [1.0, 0.0, 0.0]], [10, [2.0, 0.0, 0.0]]])
    shot.add_reference("far", "prop.orrun", payload=True)
    shot.set_node_param("c1:crate", "density", 900.0)
    shot.set_node_param("heavy", "density", 2500.0)
    shot.delete_node("light")
    shot.save_scene(str(tmp_path / "shot.orrun"))
    files = shot.export_usd_layers(str(tmp_path / "usd"))["files"]
    from pathlib import Path

    assert [Path(p).name for p in files] == ["shot.usda", "base.usda", "prop.usda"]
    stage = Usd.Stage.Open(files[0])
    dens = stage.GetPrimAtPath("/World/c1/crate").GetAttribute("orrun:params:density")
    assert dens.Get() == 900.0  # the shot's over wins over the referenced def
    assert stage.GetPrimAtPath("/World/heavy").GetAttribute("orrun:params:density").Get() == 2500.0
    assert not stage.GetPrimAtPath("/World/light").IsActive()
    assert stage.GetPrimAtPath("/World/water").IsValid()  # from the sublayer
    t = stage.GetPrimAtPath("/World/c1").GetAttribute("xformOp:translate")
    assert list(t.GetTimeSamples()) == [0.0, 10.0] and t.Get(5.0)[0] == pytest.approx(1.5)
    assert stage.GetPrimAtPath("/World/far/crate").IsValid()
    light = Usd.Stage.Open(files[0], Usd.Stage.LoadNone)
    assert not light.GetPrimAtPath("/World/far/crate").IsValid()  # a payload: not read until loaded


# -- review findings ------------------------------------------------------------------------------------------------
def test_a_layer_changed_after_load_is_not_written_back(tmp_path):
    base = Engine()
    base.new_scene("fluid_tank_gate")
    base.save_scene(str(tmp_path / "base.orrun"))
    shot = Engine()
    shot.new_scene()
    shot.save_scene(str(tmp_path / "shot.orrun"))
    shot.add_sublayer("base.orrun")
    shot.save_scene(str(tmp_path / "shot.orrun"))
    lighter = Engine()
    lighter.load_scene(str(tmp_path / "shot.orrun"))
    base.set_node_param("neutral", "density", 1234.0)  # the layout artist changes the layer meanwhile
    base.save_scene(str(tmp_path / "base.orrun"))
    lighter.set_node_param("heavy", "density", 2600.0)
    lighter.save_scene(str(tmp_path / "shot.orrun"))
    d = json.loads((tmp_path / "shot.orrun").read_text())
    assert set(d["graph"]["nodes"]) == {"heavy"}
    again = Engine()
    again.load_scene(str(tmp_path / "shot.orrun"))
    assert _boxes(again)["neutral"].density == 1234.0
    # the layer goes missing: the open work still saves, and the layer can be taken off
    (tmp_path / "base.orrun").rename(tmp_path / "moved.orrun")
    again.save_scene(str(tmp_path / "shot2.orrun"))
    again.remove_sublayer(str(tmp_path / "base.orrun"))
    assert again.describe_composition()["sublayers"] == []


def test_scene_held_parts_survive_a_layer_save(tmp_path):
    base = Engine()
    base.new_scene("fluid_tank_gate")
    base.save_scene(str(tmp_path / "base.orrun"))
    shot = Engine()
    shot.new_scene("cloth_gate")
    shot.save_scene(str(tmp_path / "shot.orrun"))
    before = {k: v for k, v in shot.scene.to_dict().items() if k in ("garments", "straps", "hardware", "attachments")}
    shot.add_sublayer("base.orrun")
    coupling = list(shot.scene.coupling)
    shot.save_scene(str(tmp_path / "shot.orrun"))
    again = Engine()
    again.load_scene(str(tmp_path / "shot.orrun"))
    after = {k: v for k, v in again.scene.to_dict().items() if k in before}
    assert after == before and again.scene.coupling == coupling and again.scene.liquid_bodies


def test_deletes_wait_for_their_target_and_placement_ids_are_reserved(tmp_path):
    p = Engine()
    p.new_scene()
    p.create_object("rigid_box", name="crate", position=[0.3, 0.3, 0.5])
    p.create_object("rigid_box", name="place0", position=[0.6, 0.3, 0.5])
    p.save_scene(str(tmp_path / "prop.orrun"))
    shot = Engine()
    shot.new_scene()
    shot.save_scene(str(tmp_path / "shot.orrun"))
    shot.add_reference("town", "prop.orrun", payload=True, translate=[1.0, 0.0, 0.0])
    assert {"town:crate", "town:place0"} <= set(_boxes(shot))  # the prop's own node is not replaced
    assert _boxes(shot)["town:place0"].position == pytest.approx((1.6, 0.3, 0.5))
    shot.delete_node("town:crate")
    shot.set_reference("town", loaded=False)
    shot.save_scene(str(tmp_path / "shot.orrun"))
    assert json.loads((tmp_path / "shot.orrun").read_text())["graph"]["nodes"]["town:crate"] == {C.DELETE: True}
    again = Engine()
    again.load_scene(str(tmp_path / "shot.orrun"))
    again.set_reference("town", loaded=True)
    assert "town:crate" not in _boxes(again) and "town:place0" in _boxes(again)


def test_new_scene_forgets_the_old_path_and_edits_reach_the_first_frame(tmp_path):
    _prop(tmp_path)
    e = Engine()
    e.load_scene(str(tmp_path / "prop.orrun"))
    e.new_scene()
    with pytest.raises(CommandError, match="not been saved"):
        e.add_reference("c", "prop.orrun")
    e.create_node("field_sphere", "ball", {"radius": 0.3})
    e.bake_brick_frames("ball", "rock", 0, 2, resolution=24)
    before = e.brick_gen_at("rock", 0).hash()
    e.brick_edit("rock", {"kind": "sphere", "centre": [0.3, 0.0, 0.0], "radius": 0.1}, op="union")
    after = e.brick_gen_at("rock", 0).hash()
    assert after != before and after == e.scene.bricks[0]["store"] == e.scene.bricks[0]["frames"][0][1]


def test_a_reference_brings_its_subnets_and_node_assets(tmp_path):
    from orrunfx.core import nodegraph as G

    prop = Engine()
    prop.new_scene()
    prop.create_effect("portal")
    prop.create_node("grid", "floor")
    made = prop.create_asset(["floor"], "Referenced floor", save=False)["node"]
    prop.save_scene(str(tmp_path / "prop.orrun"))
    shot = Engine()
    shot.new_scene()
    shot.add_reference("p", str(tmp_path / "prop.orrun"))
    shot.save_scene(str(tmp_path / "shot.orrun"))
    kind = prop.scene.graph["nodes"][made]["type"]
    del G.NODE_TYPES[kind], G.NODE_VERSIONS[kind]  # as after a restart
    e = Engine()
    e.load_scene(str(tmp_path / "shot.orrun"))
    g = e.scene.graph
    assert g["nodes"][f"p:{made}"]["type"] == kind and kind in g["assets"]
    for k, net in prop.scene.graph["nets"].items():
        assert [p["target"] for p in g["nets"][f"p:{k}"]["params"]] == [f"p:{p['target']}" for p in net["params"]] != []


def test_a_subnet_keeps_what_it_shows_of_a_shared_solver():
    node = {"type": "rigid_solver", "net": "g"}
    ball = {"type": "field_sphere", "net": "g"}
    net = {"params": [{"name": "a", "target": "rigid.gravity"}, {"name": "b", "target": "rigid2.radius"}]}
    g = C._namespace({"graph": {"nodes": {"rigid": node, "rigid2": ball}, "links": [], "nets": {"g": net}}}, "p")["graph"]
    assert set(g["nodes"]) == {"rigid", "p:rigid2"}
    assert [p["target"] for p in g["nets"]["p:g"]["params"]] == ["rigid.gravity", "p:rigid2.radius"]
