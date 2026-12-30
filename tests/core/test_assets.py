# SPDX-License-Identifier: GPL-3.0-or-later
"""Assets: package nodes as one reusable node, version it, share it as a file (docs/ASSETS.md)."""

import json

import numpy as np
import pytest

from orrunfx.core import assets as AS
from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch):
    """Assets go to a temporary library, never the user's real one; registered test assets are removed."""
    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path / "lib"))
    before = set(G.NODE_VERSIONS)
    yield tmp_path / "lib"
    for t in set(G.NODE_VERSIONS) - before:
        G.NODE_VERSIONS.pop(t, None)
        G.NODE_TYPES.pop(t, None)


def scene():
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 3, "columns": 3})
    e.create_node("scatter", "sc", {"count": 50, "seed": 3})
    e.connect("g", "geometry", "sc", "geometry")
    e.create_node("transform_geometry", "lift", {"translate": [0, 0, 0.5]})
    e.connect("sc", "geometry", "lift", "geometry")
    e.create_node("blast", "after", {"element": "point", "group": "0-9"})
    e.connect("lift", "geometry", "after", "geometry")
    e.set_node_flag("lift", "display")
    return e


def test_commands_are_tools():
    for c in ("create_asset", "explode_asset", "list_assets", "describe_asset", "install_asset", "save_asset"):
        assert c in COMMANDS


def test_collapse_keeps_the_result_and_the_wiring(library):
    e = scene()
    before = e.geometry("after").P.copy()
    out = e.create_asset(["sc", "lift"], "Lifted scatter", help="Scatter points and lift them")
    assert out["type"] == "asset.lifted_scatter" and out["version"] == 1
    assert out["inputs"] == ["geometry"] and out["outputs"] == ["geometry"]
    assert set(out["params"]) == {"count", "seed", "translate"}  # changed from their defaults
    nodes = e.scene.graph["nodes"]
    assert "sc" not in nodes and "lift" not in nodes and nodes[out["node"]]["type"] == out["type"]
    assert np.allclose(e.geometry("after").P, before)
    assert e.get_node_status()["display"] == out["node"]  # the display flag moves to the asset
    assert (library / "lifted_scatter-v1.orrunasset").is_file()
    e.set_node_param(out["node"], "translate", [0, 0, 2])
    assert e.geometry("after").P[:, 2].max() == pytest.approx(2)
    e.undo()
    e.undo()
    assert "sc" in e.scene.graph["nodes"]


def test_scene_with_an_asset_opens_on_its_own(tmp_path):
    e = scene()
    node = e.create_asset(["sc", "lift"], "Lifted scatter", save=False)["node"]
    e.save_scene(str(tmp_path / "s.orrun"))
    want = e.geometry("after").P.copy()
    G.NODE_VERSIONS.pop("asset.lifted_scatter")
    G.NODE_TYPES.pop("asset.lifted_scatter")
    e2 = Engine()
    e2.load_scene(str(tmp_path / "s.orrun"))  # the definition travels inside the scene
    assert np.allclose(e2.geometry("after").P, want)
    assert e2.get_node(node)["type"] == "asset.lifted_scatter"


def test_new_version_and_upgrade(library):
    e = scene()
    a = e.create_asset(["sc", "lift"], "Lifted scatter")["node"]
    e.explode_asset(a)
    names = set(e.scene.graph["nodes"])
    assert {"sc", "lift"} <= names and np.isfinite(e.geometry("after").P).all()
    e.set_node_param("lift", "translate", [0, 0, 1])
    out = e.create_asset(["sc", "lift"], "Lifted scatter", promote=["lift.translate", {"param": "sc.count",
                                                                                       "name": "amount"}])
    assert out["version"] == 2 and out["params"] == ["translate", "amount"]
    e.create_node("asset.lifted_scatter", "old", {})
    assert e.get_node("old")["version"] == 2
    lib = e.list_assets()["library"]
    assert [x["version"] for x in lib] == [2, 1]


def test_install_from_a_file_into_another_scene(library, tmp_path):
    e = scene()
    e.create_asset(["sc", "lift"], "Lifted scatter")
    path = library / "lifted_scatter-v1.orrunasset"
    G.NODE_VERSIONS.pop("asset.lifted_scatter")
    G.NODE_TYPES.pop("asset.lifted_scatter")
    e2 = Engine()
    got = e2.install_asset(str(path))
    assert got["type"] == "asset.lifted_scatter"
    e2.create_node("grid", "g", {})
    n = e2.create_node("asset.lifted_scatter", "rocks", {"count": 7})
    e2.connect("g", "geometry", "rocks", "geometry")
    assert e2.geometry("rocks").count("point") == 7
    d = e2.describe_asset("asset.lifted_scatter")
    assert d["label"] == "Lifted scatter" and "graph" in d
    e2.save_asset("asset.lifted_scatter", str(tmp_path / "copy.orrunasset"))
    assert json.loads((tmp_path / "copy.orrunasset").read_text())["type"] == "asset.lifted_scatter"
    del n


def test_animation_inside_an_asset_recooks_per_frame():
    e = scene()
    e.set_expression("lift", "translate", "F * 0.1", component="z")
    a = e.create_asset(["lift"], "Rise", promote=["lift.rotate"])["node"]
    assert e.get_node_status(5)["nodes"][a]["time_dependent"]
    assert e.geometry(a, frame=10).P[:, 2].max() == pytest.approx(1.0)
    assert e.geometry(a, frame=20).P[:, 2].max() == pytest.approx(2.0)


def test_promoted_keys_move_to_the_asset_node():
    e = scene()
    e.set_keyframe("lift", "translate", 0, 0.0, component="z")
    e.set_keyframe("lift", "translate", 10, 1.0, component="z")
    a = e.create_asset(["lift"], "Rise", promote=["lift.translate"])["node"]
    assert e.get_animation(a)["channels"]["translate.z"]["keys"][1][1] == 1.0
    assert e.geometry(a, frame=10).P[:, 2].max() == pytest.approx(1.0)
    e.explode_asset(a)
    assert e.get_animation("lift")["channels"]["translate.z"]["keys"][1][1] == 1.0


def test_refusals():
    e = scene()
    e.set_tank([-1, -1, 0], [1, 1, 1])
    solver = next(k for k, n in e.scene.graph["nodes"].items() if G.NODE_TYPES[n["type"]].category == "solver")
    with pytest.raises(CommandError, match="cannot go in an asset"):
        e.create_asset([solver], "Bad")
    with pytest.raises(CommandError, match="at least one"):
        e.create_asset([], "Bad")
    with pytest.raises(CommandError, match="letters"):
        e.create_asset(["lift"], "1 bad!")
    with pytest.raises(CommandError, match="not an asset"):
        e.explode_asset("lift")
    with pytest.raises(CommandError, match="promote"):
        e.create_asset(["lift"], "Ok", promote=["g.size"])


def test_definitions_are_checked(tmp_path):
    for bad in ({}, {"format": "orrun-asset", "format_version": 99}, {"format": "orrun-asset", "format_version": 1,
                                                                      "type": "nope"}):
        with pytest.raises(AS.AssetError):
            AS.check(bad)
    (tmp_path / "x.orrunasset").write_text("{not json")
    with pytest.raises(CommandError, match="not an asset file"):
        Engine().install_asset(str(tmp_path / "x.orrunasset"))


def test_same_version_different_contents_is_refused():
    e = scene()
    e.create_asset(["lift"], "Rise", save=False)
    defn = json.loads(json.dumps(e.scene.graph["assets"]["asset.rise"]["1"]))
    defn["help"] = "changed"
    with pytest.raises(AS.AssetError, match="new version"):
        AS.register(defn)


def test_the_window_can_list_node_types_while_an_asset_loads(monkeypatch):
    """The window's thread lists them while a scene that brings an asset opens on another (ui-stress seed 49409, 2026-12-30)."""
    listed = G.NodeType.to_dict
    monkeypatch.setattr(G, "NODE_TYPES", dict(G.NODE_TYPES))

    def to_dict(self):
        G.NODE_TYPES.setdefault("asset_loading_now", self)
        return listed(self)

    monkeypatch.setattr(G.NodeType, "to_dict", to_dict)
    e = Engine()
    known = set(G.NODE_TYPES)
    assert set(e.describe_node_types()) == known
    assert "asset_loading_now" in e.describe_node_types()
