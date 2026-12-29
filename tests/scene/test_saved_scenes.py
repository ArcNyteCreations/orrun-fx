# SPDX-License-Identifier: GPL-3.0-or-later
"""Scenes saved since the build of 2026-12-29 open in this one (docs/SCENE_FORMAT.md "Scenes keep opening")."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import orrunfx_saved as SV
import pytest

from orrunfx.core import assets as AS
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene import compose as C
from orrunfx.scene import fileformat as F
from orrunfx.scene import upgrade as U
from orrunfx.solvers.character import posed_skin

FROM = {p.stem: p for p in sorted(SV.SAVED.glob("*.zip"))}
NAMES = [(v, n.removesuffix(".orrun")) for v, p in FROM.items() for n in zipfile.ZipFile(p).namelist() if n.endswith(".orrun")]


@pytest.fixture(scope="session")
def saved(tmp_path_factory):
    out = {}
    for v, p in FROM.items():
        out[v] = tmp_path_factory.mktemp(f"format{v}")
        zipfile.ZipFile(p).extractall(out[v])
        for f in out[v].glob("*.orrun"):  # a scene names its characters' packages by their full path
            f.write_text(f.read_text("utf-8").replace("@people", (out[v] / "people").as_posix()), "utf-8")
    return out


def _missing(had, has, at="") -> list[str]:
    """What the file holds that the opened scene does not (it may hold more: settings added since)."""
    if isinstance(had, dict) and isinstance(has, dict):
        return [x for k, v in had.items() for x in (_missing(v, has[k], f"{at}.{k}") if k in has else [f"{at}.{k}"])]
    if isinstance(had, list | tuple) and isinstance(has, list | tuple) and len(had) == len(has):
        return [x for i, (a, b) in enumerate(zip(had, has, strict=True)) for x in _missing(a, b, f"{at}[{i}]")]
    return [] if had == has else [f"{at}: {str(had)[:60]} is {str(has)[:60]}"]


@pytest.mark.parametrize(("version", "name"), NAMES)
def test_a_saved_scene_opens_with_all_it_holds(saved, version, name):
    path = saved[version] / f"{name}.orrun"
    e = Engine()
    out = e.load_scene(str(path))
    assert not out.get("broken") and not out["outdated_nodes"]
    for c in e.scene.characters:  # its body is read too
        assert np.ptp(posed_skin(c, {})[0][:, 2]) > 1.2
    data = json.loads(path.read_text("utf-8"))
    if data.get("compose"):
        assert e.scene.graph["nodes"]["set:ball"]["params"]["center"] == [1.0, 0.0, 0.0]
        return
    data = F.check(data)
    data.pop("format")
    assert _missing(data, json.loads(json.dumps(e.scene.to_dict()))) == []


def test_what_scenes_can_hold_only_grows_within_a_format():
    was, had = SV.recorded()
    now = SV.shape()
    gone = [x for k, v in had.items() for x in (SV.lost(v, now[k], k[1]) if k in now else [f"{k[1]} is gone"])]
    if was == F.FORMAT_VERSION:
        assert not gone, ("saved scenes hold these, and this build would refuse them or drop them. Raise FORMAT_VERSION (scene/fileformat.py), add the "
                          "step that converts them (scene/upgrade.py), then run: python tests/orrunfx_saved.py")  # fmt: skip
    assert was == F.FORMAT_VERSION and had == now, "what a scene can hold has changed. Write it down with: python tests/orrunfx_saved.py"


def test_every_format_has_its_step():
    assert sorted(U.STEPS) == list(range(U.OLDEST, F.FORMAT_VERSION))


def test_what_was_taken_away_is_converted():
    left = {}
    for row in SV.read(SV.GONE):
        for d in SV.holders(row):
            if bad := SV.unknown(U.run(d, row["format"], F.FORMAT_VERSION)):
                left.setdefault((row["format"], row["name"]), bad)
    assert not left, "scene/upgrade.py doesn't convert these"


def test_the_check_sees_each_kind_of_loss():
    a = SV.setting(G.NODE_TYPES["field_box"].params["size"])
    assert SV.lost({"settings": {"size": a}}, {"settings": {"size": a, "new": a}}) == []
    assert SV.lost({"settings": {"size": a}}, {"settings": {}}) == ["settings size is gone"]
    assert SV.lost({"is": "choice", "choices": ["a", "b"]}, {"is": "choice", "choices": ["b", "c"]}, "x") == ["x a is gone"]
    assert SV.lost({"is": "number", "most": 2.0}, {"is": "number", "most": 1.0}, "x") == ["x went up to 2, now 1"]
    assert SV.lost({"is": "number"}, {"is": "number", "least": 0.0}, "x") == ["x went down to -inf, now 0"]
    assert SV.lost({"in": {"field": "field"}}, {"in": {"field": "geometry"}}) == ["in field was field, is geometry"]
    row = {"format": 67, "part": "node", "name": "field_box", "had": {"in": {}, "out": {"was": "field"}, "settings": {"old": {"is": "number"}}}}
    assert {x for d in SV.holders(row) for x in SV.unknown(d)} == {"field_box.old", "field_box output was"}
    row = {"format": 67, "part": "class", "name": "Panel", "had": {"fields": ["name", "old"]}}
    assert [x for d in SV.holders(row) for x in SV.unknown(d)] == ["Panel.old"]


# -- the steps, with made-up changes over two formats ------------------------------------------------------------------
@pytest.fixture
def later(monkeypatch):
    """A build two formats on: ``field_box``'s ``size`` was called ``extent``, ``field_sphere`` was ``field_ball`` with a ``shine``."""
    n = F.FORMAT_VERSION

    def views(d):
        for v in d.get("views") or ():
            v["name"] = v["name"].upper()

    monkeypatch.setattr(U, "STEPS", {**U.STEPS, n: U.Step(settings={"field_ball": {"shine": None, "rad": "radius"}}, change=views),
                                     n + 1: U.Step(types={"field_ball": "field_sphere"}, settings={"field_box": {"extent": "size"}},
                                                   sockets={"field_box": {"shape": "field"}})})  # fmt: skip
    monkeypatch.setattr(F, "FORMAT_VERSION", n + 2)
    return n


def _old(version: int) -> dict:
    """A scene as the build before ``later`` would have saved it."""
    e = Engine()
    e.new_scene()
    e.create_node("field_box", "box")
    e.create_node("field_sphere", "ball")
    e.create_node("field_transform", "move")
    e.connect("box", "field", "move", "field")
    e.set_keyframe("ball", "radius", 0, 0.2)
    e.set_expression("box", "size.x", 'ch("ball.radius") + 1')
    e.set_expression("ball", "center.x", "ch('box.size.y')")
    d = json.loads(json.dumps(e.scene.to_dict()))
    ns = d["graph"]["nodes"]
    ns["ball"].update(type="field_ball", params={"rad": 0.3, "shine": 1.0, "center": [0, 0, 0]}, anim={"rad": ns["ball"]["anim"]["radius"], "shine": [[0, 1, "linear"]]})
    ns["box"]["params"]["extent"] = ns["box"]["params"].pop("size")
    ns["box"]["expr"] = {"extent.x": 'ch("ball.rad") + 1'}
    ns["ball"]["expr"] = {"center.x": "ch('box.extent.y')"}
    next(x for x in d["graph"]["links"] if x["from"] == "box")["out"] = "shape"
    ns["box"]["net"] = ns["ball"]["net"] = "group"
    d["graph"]["nets"] = {"group": {"label": "Group", "pos": [0, 0], "params": [
        {"name": "wide", "target": "box.extent", "label": "Wide"}, {"name": "gloss", "target": "ball.shine", "label": "Gloss"}]}}  # fmt: skip
    d["views"] = [{"name": "front", "target": [0, 0, 0], "distance": 1.0, "yaw": 0.0, "pitch": 0.0, "fov": 0.7}]
    return {"format": {"name": F.FORMAT_NAME, "version": version, "app": "then"}, **d}


def test_names_change_everywhere_they_are_used(later, tmp_path):
    old = _old(later)
    p = tmp_path / "shot.orrun"
    p.write_text(json.dumps(old))
    e = Engine()
    e.load_scene(str(p))
    g = e.scene.graph
    ball, box = g["nodes"]["ball"], g["nodes"]["box"]
    assert ball["type"] == "field_sphere" and ball["params"]["radius"] == 0.3 and set(ball["anim"]) == {"radius"}
    assert set(ball["params"]) == set(G.NODE_TYPES["field_sphere"].params)
    assert box["expr"] == {"size.x": 'ch("ball.radius") + 1'} and ball["expr"] == {"center.x": "ch('box.size.y')"}
    assert [x["out"] for x in g["links"] if x["from"] == "box"] == ["field"]
    assert [x["target"] for x in g["nets"]["group"]["params"]] == ["box.size"]
    assert e.scene.views[0]["name"] == "FRONT"
    assert json.loads(p.read_text()) == old  # opening changes nothing on disk

    e.save_scene(str(p))  # the first save keeps the file as it was
    kept = tmp_path / f"shot.orrun{later}"
    assert json.loads(kept.read_text()) == old and json.loads(p.read_text())["format"]["version"] == F.FORMAT_VERSION
    kept.write_text("mine")
    e.save_scene(str(p))
    assert kept.read_text() == "mine"


def test_the_kept_file_still_finds_its_brick_stores(saved, monkeypatch, tmp_path):
    import shutil

    home = tmp_path / "s"
    shutil.copytree(saved["67"], home)
    e = Engine()
    e.load_scene(str(home / "sculpted.orrun"))
    e.remove_bricks("rock")
    (home / "sculpted.orrun66").write_text('{"compose": {}}')  # a kept layer without bricks of its own stops no cleaning up
    e.save_scene(str(home / "sculpted.orrun"))
    assert e._save_bricks(home / "sculpted.orrun") is not None
    old = home / "sculpted.orrun67"
    assert old.exists()
    e = Engine()
    e.load_scene(str(old))
    assert e.brick_gen("rock").hash()


def test_a_layer_and_what_it_lies_on_change_together(later, tmp_path):
    (tmp_path / "set.orrun").write_text(json.dumps(_old(later)))
    head = {"name": F.FORMAT_NAME, "version": later, "app": "then"}
    own = {"nodes": {"set:ball": {"params": {"rad": 0.7}}, "set:box": {"params": {"extent": [3.0, 1.0, 1.0]}}}}
    p = tmp_path / "shot.orrun"
    p.write_text(json.dumps({"format": head, "graph": own, "views": _old(later)["views"], "compose": {"references": [{"name": "set", "asset": "set.orrun"}]}}))
    e = Engine()
    e.load_scene(str(p))
    ns = e.scene.graph["nodes"]
    assert ns["set:ball"]["type"] == "field_sphere" and ns["set:ball"]["params"]["radius"] == 0.7
    assert ns["set:box"]["params"]["size"] == [3.0, 1.0, 1.0] and e.scene.views[0]["name"] == "FRONT"
    parts, _ = C.layer(json.loads(p.read_text()), p)
    assert parts["graph"]["nodes"]["set:ball"] == {"params": {"radius": 0.7}}
    (tmp_path / "top.orrun").write_text(json.dumps({"format": head, "compose": {"sublayers": ["shot.orrun"]}}))
    e.load_scene(str(tmp_path / "top.orrun"))
    assert e.scene.graph["nodes"]["set:ball"]["params"]["radius"] == 0.7


@pytest.mark.parametrize("flat", [False, True])
def test_changes_to_what_is_gone_wait_for_it(later, tmp_path, flat):
    """The old build saved ``shot`` with its payload ``set`` switched off, and with changes to ``prop``, a reference it had taken out."""
    (tmp_path / "set.orrun").write_text(json.dumps(_old(later)))
    wire = {"from": "set:box", "out": "shape", "to": "set:move", "in": "field"}
    over = {"nodes": {f"{r}:ball": {"params": {"rad": 0.7, "shine": 2.0}} for r in ("set", "prop")}, "links": [{**wire, "$delete": True}]}
    block: dict = {"references": [{"name": "set", "asset": "set.orrun", "payload": True, "loaded": False}]}
    d = {"graph": over, "compose": block} if not flat else {"graph": {"nodes": {}, "links": []}, "compose": {**block, "flat": True, "orphans": {"graph": over}}}
    p = tmp_path / "shot.orrun"
    p.write_text(json.dumps({"format": {"name": F.FORMAT_NAME, "version": later, "app": "then"}, **d}))
    e = Engine()
    e.load_scene(str(p))
    e.save_scene(str(p))
    kept = json.loads(p.read_text())["graph"]["nodes"]
    assert kept["prop:ball"] == {"$format": later, "params": {"rad": 0.7, "shine": 2.0}}
    e = Engine()
    e.load_scene(str(p))
    e.set_reference("set", loaded=True)
    g = e.scene.graph
    assert g["nodes"]["set:ball"]["params"]["radius"] == 0.7 and "$format" not in g["nodes"]["set:ball"]
    assert set(g["nodes"]["set:ball"]["params"]) == set(G.NODE_TYPES["field_sphere"].params)
    assert not [x for x in g["links"] if x["from"] == "set:box"]
    e.add_reference("prop", str(tmp_path / "set.orrun"))
    assert e.scene.graph["nodes"]["prop:ball"]["params"]["radius"] == 0.7
    assert [x["out"] for x in e.scene.graph["links"] if x["from"] == "prop:box"] == ["field"]
    e.save_scene(str(p))
    assert "$format" not in p.read_text()


def test_a_dropped_setting_leaves_the_node_assets_that_show_it(later):
    now = F.FORMAT_VERSION

    def asset(t, v, nodes, **shows):
        return {"type": t, "version": v, "graph": {"nodes": nodes, "links": []}, "params": [{"name": k, "target": x} for k, x in shows.items()]}

    ball = {"b": {"type": "field_ball", "params": {"rad": 1.0, "shine": 1.0}}}
    x1, x2 = asset("asset.x", 1, ball, gloss="b.shine"), asset("asset.x", 2, ball, gloss="b.rad")
    y = asset("asset.y", 1, {"in": {"type": "asset.x", "version": 1, "params": {"gloss": 3.0}}}, polish="in.gloss")
    use = {"one": {"type": "asset.x", "version": 1, "params": {"gloss": 5.0}}, "two": {"type": "asset.x", "version": 2, "params": {"gloss": 7.0}},
           "y": {"type": "asset.y", "version": 1, "params": {"polish": 9.0}}}  # fmt: skip
    d = U.run({"graph": {"nodes": use, "links": [], "assets": {"asset.x": {"1": x1, "2": x2}, "asset.y": {"1": y}}}}, later, now)
    assert {k: n["params"] for k, n in d["graph"]["nodes"].items()} == {"one": {}, "two": {"gloss": 7.0}, "y": {}}
    made = d["graph"]["assets"]["asset.y"]["1"]
    assert made["params"] == [] and made["graph"]["nodes"]["in"]["params"] == {}
    layer = {"graph": {"nodes": {k: {"params": n["params"]} for k, n in use.items()}}}  # the definitions are in the file under it
    assert U.run(layer, later, now, d)["graph"]["nodes"] == {"one": {"params": {}}, "two": {"params": {"gloss": 7.0}}, "y": {"params": {}}}
    alone = U.piece("asset", y, later, now, {("asset.x", 1): set()})  # a file of its own: what it uses is another file
    assert alone["params"] == [] and alone["graph"]["nodes"]["in"]["params"] == {}


def test_pieces_saved_outside_a_scene_change_too(later):
    now = F.FORMAT_VERSION
    old = _old(later)["graph"]
    assert U.piece("preset", {"field_ball": {"rad": 1.0, "shine": 0.5}}, later, now) == {"field_sphere": {"radius": 1.0}}
    d = {"type": "asset.x", "version": 2, "graph": {"nodes": old["nodes"], "links": old["links"]}, "outputs": [{"name": "o", "node": "box", "socket": "shape"}],
         "params": [{"name": "wide", "target": "box.extent"}, {"name": "gloss", "target": "ball.shine"}]}  # fmt: skip
    a = U.piece("asset", d, later, now)
    assert a["outputs"][0]["socket"] == "field" and a["params"] == [{"name": "wide", "target": "box.size"}] and a["version"] == 2
    use = {"type": "asset.x", "version": 2, "params": {"wide": [1, 1, 1], "gloss": 1.0}}
    data = {"kind": "object", "roots": ["ball"], "clip": {"kind": "nodes", "nodes": {**old["nodes"], "use": use}, "links": old["links"]}, "assets": [d],
            "solvers": [["box", "shape", "rigid", "objects"]], "scene": {"views": [{"name": "front"}]}, "props": {"ball": {"selectable": False}}}  # fmt: skip
    before = json.dumps(data)
    o = U.piece("object", data, later, now)
    assert json.dumps(data) == before and set(o) == set(data) and set(o["clip"]) == set(data["clip"]) and set(o["clip"]["nodes"]) == set(data["clip"]["nodes"])
    assert o["clip"]["nodes"]["ball"]["type"] == "field_sphere" and o["clip"]["nodes"]["use"]["params"] == {"wide": [1, 1, 1]}
    assert o["solvers"] == [["box", "field", "rigid", "objects"]] and o["assets"][0]["params"] == a["params"]
    assert o["scene"] == {"views": [{"name": "FRONT"}]} and o["props"] == data["props"]


def test_files_of_the_persons_own_say_their_format(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path))
    e = Engine()
    e.new_scene()
    e.create_node("grid", "g")
    path = next(p for p in [e.create_asset(["g"], "Kept floor")] and tmp_path.glob("*.orrunasset"))
    d = json.loads(path.read_text())
    assert d["scene_format"] == F.FORMAT_VERSION and "scene_format" not in AS.load_file(path)
    path.write_text(json.dumps({**d, "scene_format": F.FORMAT_VERSION + 1}))
    with pytest.raises(AS.AssetError, match="another build"):
        AS.load_file(path)
    del d["scene_format"]  # saved by the build of 2026-12-29
    path.write_text(json.dumps(d))
    assert AS.load_file(path)["label"] == "Kept floor"
    e.create_node("field_box", "box")
    e.save_setting_preset("mine", "box")
    f = next(tmp_path.glob("presets/field_box/*.json"))
    assert json.loads(f.read_text())["scene_format"] == F.FORMAT_VERSION
    e.apply_setting_preset("mine", "box")
    f.write_text(json.dumps({**json.loads(f.read_text()), "scene_format": F.FORMAT_VERSION + 1}))
    with pytest.raises(CommandError):
        e.apply_setting_preset("mine", "box")


def test_presets_outfits_and_baked_frames_change_too(later, tmp_path, monkeypatch):
    from orrunfx.cloth import outfit_file as OF
    from orrunfx.core import zones as Z
    from orrunfx.scene.scene import RigidBox

    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path))
    old = tmp_path / "presets" / "field_ball" / "mine.json"  # its node type had another name
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({"format": 1, "scene_format": later, "kind": "field_ball", "name": "mine", "settings": {"rad": 0.6, "shine": 2.0}}))
    e = Engine()
    e.new_scene()
    e.create_node("field_sphere", "ball")
    assert e.list_setting_presets("field_sphere")["presets"] == [{"name": "mine", "kind": "field_sphere"}]
    e.apply_setting_preset("mine", "ball")
    assert e.scene.graph["nodes"]["ball"]["params"]["radius"] == 0.6

    def renamed(d):
        for x in (*d.get("rigid_boxes", ()), *d.get("garments", ())):
            x["name"] = x.pop("called")

    monkeypatch.setitem(U.STEPS, later, U.Step(change=renamed))
    Z.write_frame(str(tmp_path), "b", 1, {"objects": G.Bundle(rigid_boxes=(RigidBox("crate", (0.0, 0.0, 0.0), (0.1, 0.1, 0.1)),))})
    js = Z.frame_paths(str(tmp_path), "b", 1)[1]
    d = json.loads(js.read_text())
    d["rigid_boxes"][0]["called"] = d["rigid_boxes"][0].pop("name")
    js.write_text(json.dumps({**d, "scene_format": later}))
    assert Z.read_frame(str(tmp_path), "b", 1)["objects"].rigid_boxes[0].name == "crate"
    f = tmp_path / "suit.outfit.json"
    f.write_text(json.dumps({"format": OF.FORMAT, "version": 1, "scene_format": later, "outfit": {}, "garments": {"coat": {"called": "a_coat"}}}))
    assert OF.read(f)["garments"] == {"coat": {"name": "a_coat"}}


def test_an_autosave_an_earlier_build_left_after_a_crash_opens(later, tmp_path):
    p = tmp_path / "session.json"
    p.write_text(json.dumps({"orrunfx_autosave": 1, "scene": _old(later)}))
    g = Engine.recover(str(p)).scene.graph
    assert g["nodes"]["ball"]["type"] == "field_sphere" and g["nodes"]["ball"]["params"]["radius"] == 0.3
