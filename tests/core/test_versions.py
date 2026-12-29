# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene format versions (docs/SCENE_FORMAT.md): a file says which version wrote it (scenes of earlier
formats: tests/scene/test_saved_scenes.py).
Versions of the nodes a person makes (assets): one keeps the behaviour it was made with until it is upgraded."""

import json

import pytest

from orrunfx.core import nodegraph as G
from orrunfx.core.commands import COMMANDS, CommandError, Engine
from orrunfx.core.params import ParamSpec
from orrunfx.scene import fileformat as F
from orrunfx.scene import upgrade as U


# -- the scene file format ---------------------------------------------------------------------------
def test_saved_scenes_carry_the_format_version(tmp_path):
    e = Engine()
    e.new_scene("dam_break")
    e.save_scene(str(tmp_path / "a.orrun"))
    data = json.loads((tmp_path / "a.orrun").read_text())
    assert data["format"]["name"] == "orrun-scene" and data["format"]["version"] == F.FORMAT_VERSION
    assert all(n["version"] >= 1 for n in data["graph"]["nodes"].values())
    assert e.describe_scene()["format_version"] == F.FORMAT_VERSION


def test_files_of_other_builds_and_foreign_ones_are_refused_clearly(tmp_path):
    e = Engine()
    newer = {"format": {"name": "orrun-scene", "version": F.FORMAT_VERSION + 1, "app": "9.0"}}
    (tmp_path / "n.orrun").write_text(json.dumps(newer))
    with pytest.raises(CommandError, match="Update Orrastra"):
        e.load_scene(str(tmp_path / "n.orrun"))
    (tmp_path / "o.orrun").write_text(json.dumps({"format": {"name": "orrun-scene", "version": U.OLDEST - 1}}))
    with pytest.raises(CommandError, match="earlier build"):
        e.load_scene(str(tmp_path / "o.orrun"))
    (tmp_path / "x.orrun").write_text(json.dumps({"format": {"name": "something-else", "version": 1}}))
    with pytest.raises(CommandError, match="not an Orrastra scene"):
        e.load_scene(str(tmp_path / "x.orrun"))
    (tmp_path / "b.orrun").write_text(json.dumps({"format": {"name": "orrun-scene", "version": "1"}}))
    with pytest.raises(CommandError, match="whole number"):
        e.load_scene(str(tmp_path / "b.orrun"))


# -- node type versions ------------------------------------------------------------------------------
@pytest.fixture
def scale_v2():
    """A test node: version 1 scales by `amount`, version 2 renames it to `factor` and doubles it."""
    name = "test_versioned_scale"
    spec = ParamSpec("Amount", "", 0.0, 100.0, 0.0, 10.0)

    @G.node(name, "Versioned Scale", "attribute", "attribute", inputs=[G.Socket("geometry", "geometry")],
            outputs=[G.Socket("geometry", "geometry")], params={"amount": spec}, defaults={"amount": 1.0})
    def _v1(ctx, inputs, p):
        g = inputs["geometry"].copy()
        g.attribs["point"]["P"] = g.P * p["amount"]
        return {"geometry": g}

    yield name, _v1
    G.NODE_TYPES.pop(name, None)
    G.NODE_VERSIONS.pop(name, None)


def _add_v2(name):
    @G.node(name, "Versioned Scale", "attribute", "attribute", inputs=[G.Socket("geometry", "geometry")],
            outputs=[G.Socket("geometry", "geometry")],
            params={"factor": ParamSpec("Factor", "", 0.0, 100.0, 0.0, 10.0)}, defaults={"factor": 1.0},
            version=2, upgrade=lambda p: {"factor": p["amount"] * 2})
    def _v2(ctx, inputs, p):
        g = inputs["geometry"].copy()
        g.attribs["point"]["P"] = g.P * p["factor"] * 0.5  # same result as v1 for upgraded params
        return {"geometry": g}


def test_old_nodes_keep_their_version_until_upgraded(scale_v2, tmp_path):
    name, _ = scale_v2
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 2, "columns": 2})
    e.create_node(name, "s", {"amount": 3.0})
    e.connect("g", "geometry", "s", "geometry")
    e.save_scene(str(tmp_path / "old.orrun"))
    _add_v2(name)
    assert G.NODE_TYPES[name].version == 2
    e2 = Engine()
    out = e2.load_scene(str(tmp_path / "old.orrun"))
    assert out["outdated_nodes"] == ["s"]
    n = e2.get_node("s")
    assert (n["version"], n["latest_version"]) == (1, 2) and n["params"] == {"amount": 3.0}
    assert e2.geometry("s").P[:, 0].max() == pytest.approx(3.0)  # still cooks with version 1
    up = e2.upgrade_node("s")
    assert (up["from_version"], up["version"]) == (1, 2) and up["params"] == {"factor": 6.0}
    assert e2.geometry("s").P[:, 0].max() == pytest.approx(3.0)
    e2.undo()
    assert e2.get_node("s")["version"] == 1
    e2.create_node(name, "fresh", {})
    assert e2.get_node("fresh")["version"] == 2
    assert e2.upgrade_node("fresh")["from_version"] == 2  # already newest: nothing to do


def test_a_node_from_a_newer_build_is_refused(scale_v2, tmp_path):
    name, _ = scale_v2
    data = {"graph": {"nodes": {"s": {"type": name, "version": 7, "params": {"amount": 1.0}, "pos": [0, 0]}},
                      "links": []}}
    (tmp_path / "s.orrun").write_text(json.dumps(data))
    with pytest.raises(CommandError, match="another version of Orrastra"):
        Engine().load_scene(str(tmp_path / "s.orrun"))


def test_registering_versions_is_checked(scale_v2):
    name, fn = scale_v2
    with pytest.raises(ValueError, match="twice"):
        G.node(name, "X", "attribute", "attribute")(fn)
    with pytest.raises(ValueError, match="upgrade"):
        G.node(name, "X", "attribute", "attribute", version=2)(fn)
    with pytest.raises(ValueError, match="needs version 3"):
        G.node(name, "X", "attribute", "attribute", version=4, upgrade=lambda p: p)(fn)


def test_upgrade_is_an_mcp_tool():
    assert "upgrade_node" in COMMANDS
