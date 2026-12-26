# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase M2 gate: an agent builds, poses and caches a character through Orrun FX's MCP server alone."""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest

pytest.importorskip("pxr")

from orrunfx_stub_arm import stub_arm_package  # noqa: E402

from orrunfx.agent import GROUPS, reference  # noqa: E402
from orrunfx.core.commands import COMMANDS, CommandError, Engine  # noqa: E402
from orrunfx.mcp.server import create_server  # noqa: E402

ELBOW = "lowerarm01.L"


async def _agent_session(tmp_path):
    from mcp import Client

    out = {}
    async with Client(create_server(Engine())) as client:
        tools = {t.name for t in (await client.list_tools()).tools}
        out["tools"] = tools

        async def call(tool, **args):
            r = await client.call_tool(tool, args)
            assert not r.is_error, (tool, r.content[0].text if r.content else r)
            sc = r.structured_content
            if sc is None:
                sc = json.loads(r.content[0].text)
            return sc["result"] if isinstance(sc, dict) and set(sc) == {"result"} else sc

        arm = stub_arm_package(tmp_path / "chars")
        await call("new_scene")
        await call("set_settings", params={"fps": 24.0, "device": "cpu"})
        keys = [{"time": 0.0, "pose": {}}, {"time": 0.5, "pose": {ELBOW: [0.0, 0.0, 70.0]}}]
        await call("create_object", kind="character", name="hero", params={"package": arm, "keys": keys})
        await call("build")
        await call("start_recording")
        out["rest"] = await call("char_skin", name="hero", points=True)
        await call("step", frames=12)
        out["posed"] = await call("char_skin", name="hero", points=True)
        out["cache"] = await call("export_cache", path=str(tmp_path / "cache.usda"))
        bad = await client.call_tool("create_object", {"kind": "character", "name": "ghost",
                                                       "params": {"package": arm, "keys": [
                                                           {"time": 0.0, "pose": {"no_such_joint": [1, 2, 3]}}]}})
        out["bad"] = (bad.is_error, bad.content[0].text)
    return out


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    return asyncio.run(_agent_session(tmp_path_factory.mktemp("m2")))


def test_char_tools_are_on_the_one_server(session):
    char = {t for t in session["tools"] if t.startswith("char_")}
    assert {"char_skin", "char_rig_pose", "char_rig_key"} <= char
    # the Create area's commands (new_character, ...) share the char_body group but keep their own names
    assert char == {n for n in GROUPS["char_body"] if n.startswith("char_")}
    assert all(n in COMMANDS for n in char)


def test_agent_builds_poses_and_caches_a_character(session):
    rest, posed = np.array(session["rest"]["points"]), np.array(session["posed"]["points"])
    assert session["posed"]["frame"] == 12 and len(rest) == len(posed) > 100
    moved = np.linalg.norm(posed - rest, axis=1)
    assert moved.max() > 0.05  # the forearm swung up by 70 degrees half way through its 0.5 s key
    assert np.isfinite(posed).all()
    cache = session["cache"]
    assert cache["frames"] == 13 and cache["start"] == 0 and cache["end"] == 12


def test_cache_holds_the_skin_as_an_animated_mesh(session):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(session["cache"]["path"])
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/hero_skin"))
    assert mesh and mesh.GetPrim().GetCustomDataByKey("orrunfx") == "character"
    p12 = np.array(mesh.GetPointsAttr().Get(12))
    assert np.allclose(p12, session["posed"]["points"], atol=1e-5)
    assert len(mesh.GetFaceVertexCountsAttr().Get()) > 0


def test_a_wrong_joint_is_refused_with_its_name(session):
    is_error, text = session["bad"]
    assert is_error and "no_such_joint" in text


def test_skill_reference_lists_the_char_group():
    ref = reference()
    assert "### char_body" in ref
    assert "`char_skin(" in ref


def test_character_scene_round_trips_and_undoes(tmp_path):
    e = Engine()
    arm = stub_arm_package(tmp_path)
    e.new_scene()
    e.create_object("character", "a", package=arm, keys=[{"time": 0.0, "pose": {ELBOW: [0, 0, 30]}}],
                    tier="background")
    e.save_scene(path=str(tmp_path / "s.json"))
    e2 = Engine()
    e2.load_scene(path=str(tmp_path / "s.json"))
    c = e2.scene.find("a")
    assert c.tier == "background" and c.keys[0].pose[ELBOW] == (0, 0, 30)
    e.undo()
    assert "a" not in e.scene.object_names()
    with pytest.raises(CommandError, match="tier"):
        e.create_object("character", "b", package=arm, tier="cinematic")
    with pytest.raises(CommandError, match="no package"):
        e.create_object("character", "c", package=str(tmp_path / "missing.usda"))


def test_character_alone_steps_and_resets(tmp_path):
    e = Engine()
    arm = stub_arm_package(tmp_path)
    e.new_scene()
    e.set_settings(device="cpu")
    e.create_object("character", "a", package=arm)
    e.build()
    e.step(3)
    s = e.char_skin("a")
    assert s["frame"] == 3 and s["max_slide_m"] < 1e-4  # standing at rest: nothing slides
    e.reset()
    assert e.char_skin("a")["frame"] == 0


def test_the_skin_follows_the_pose_and_the_place(tmp_path):
    e = Engine()
    arm = stub_arm_package(tmp_path)
    e.new_scene()
    e.set_settings(device="cpu")
    e.create_object("character", "a", package=arm, position=[1.0, 0.0, 0.0],
                    keys=[{"time": 0.0, "pose": {}}, {"time": 0.25, "pose": {ELBOW: [0, 0, 60]}}])
    e.build()
    solver = e.sim.solvers["character"]
    rest = solver.skin("a")[0].copy()
    assert rest[:, 0].min() > 0.9  # position moved the whole character 1 m along x
    e.step(8)
    moved = np.linalg.norm(solver.skin("a")[0] - rest, axis=1)
    assert moved.max() > 0.05 and np.median(moved) < moved.max()  # the forearm moved, the upper arm less
    assert solver.stats()["characters"]["a"]["triangles"] > 0


def test_a_skin_sheet_character_still_gives_a_mesh(tmp_path):
    """Meshless skin (sheet particles): skin_mesh carries the body mesh with the sheet, so the cache and
    colliders always get triangles on the body's own topology."""
    from orrunfx.character.core.package import publish
    from orrunfx.character.core.sheet import seed_sheet
    from orrunfx.character.core.stub import stub_arm

    from orrunfx.scene.usd_character import triangulate

    ch = stub_arm("SheetArm")
    tris = triangulate(ch.body.face_counts, ch.body.face_indices)
    ch.sheet = seed_sheet(ch.body.points, tris, 0.01, ch.body.joint_indices, ch.body.joint_weights)
    path = str(publish(ch, str(tmp_path)).path)
    e = Engine()
    e.new_scene()
    e.set_settings(device="cpu")
    e.create_object("character", "s", package=path,
                    keys=[{"time": 0.0, "pose": {}}, {"time": 0.25, "pose": {ELBOW: [0, 0, 60]}}])
    e.build()
    solver = e.sim.solvers["character"]
    rest, t = solver.skin_mesh("s")
    assert len(rest) == len(ch.body.points) and t.shape[1] == 3
    assert np.abs(rest - ch.body.points).max() < 2e-3  # at rest the carried mesh sits on the body
    e.start_recording()
    e.step(8)
    posed, _ = solver.skin_mesh("s")
    assert np.linalg.norm(posed - rest, axis=1).max() > 0.05
    info = e.char_skin("s")
    assert info["particles"] == len(ch.sheet) and info["points"] == len(ch.body.points)
    assert e.export_cache(path=str(tmp_path / "c.usda"))["frames"] == 9
