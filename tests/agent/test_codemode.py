# SPDX-License-Identifier: GPL-3.0-or-later
"""Code mode (docs/plans/ai-code-mode.md): search_api, api_docs and run_script, checks 1-7 of the plan."""

from __future__ import annotations

import ast
import asyncio
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("pydantic_monty")

from orrunfx.agent import codemode  # noqa: E402
from orrunfx.core.commands import COMMANDS, CommandError, Engine  # noqa: E402

GUIDE = Path(codemode.__file__).with_name("code_mode.md")


@pytest.fixture
def engine():
    e = Engine()
    e.set_settings(device="cpu")
    return e


def _state(e: Engine):
    """Everything a failed script must leave as it found it: the frozen scene, the graph and the history."""
    snap = e._snap()
    return snap.rest, json.dumps(e.scene.graph, sort_keys=True), e.get_history()


# -- 1. the code-mode tool list is small -----------------------------------------------------------------------
def test_code_mode_tool_list_is_under_2000_tokens():
    from mcp import Client

    from orrunfx.mcp.server import CODE_TOOLS, create_server

    async def run():
        async with Client(create_server(Engine(), code_mode=True)) as c:
            return (await c.list_tools()).tools

    tools = asyncio.run(run())
    assert {t.name for t in tools} == set(CODE_TOOLS)
    tokens = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools])) / 4
    assert tokens <= 2000, f"code-mode tools take {tokens:.0f} tokens"


# -- 2. the index and the stub cover every command and never drift ----------------------------------------------
def test_index_covers_every_command_and_search_finds_them():
    names = [e["name"] for e in codemode.index()]
    assert names == list(COMMANDS)
    for q, want in [("wire nodes together", "connect"), ("sculpt a stroke on bricks", "brick_stroke"),
                    ("render a final picture", "render_final"), ("cut a slot in a field model", "field_slot"),
                    ("make smoke", "create_pyro"), ("undo", "undo"), ("look at the scene", "scene_image")]:
        top = codemode.search(q, "names", limit=6)["matches"]
        assert want in top, f"{q!r} -> {top}"
    assert codemode.search("", "names", group="history", limit=50)["matches"] == ["undo", "redo", "get_history"]
    assert codemode.search("zzqqxx")["total"] == 0


def test_checked_in_stub_matches_the_commands():
    """orrunfx/api.pyi is generated from COMMANDS; regenerate it with `python -m orrunfx.agent.codemode --write`
    whenever a command's signature or docstring changes."""
    text = codemode.stub_text()
    ast.parse(text)
    assert codemode.stub_path().read_text(encoding="utf-8") == text, (
        "src/orrunfx/api.pyi is out of date: run python -m orrunfx.agent.codemode --write")
    defined = re.findall(r"^def (\w+)\(", text, re.M)
    assert set(defined) == set(COMMANDS) | {"use", "engine"}


def test_api_docs_and_search_commands(engine):
    d = engine.api_docs(["create_node", "creat_nod"])
    assert d["docs"].startswith("def create_node(") and "changes the scene" in d["docs"]
    assert "create_node" in d["unknown"]["creat_nod"]
    r = engine.search_api("keyframe animation", detail="summary", limit=3)
    assert r["shown"] == 3 and all("(" in m for m in r["matches"])
    with pytest.raises(CommandError):
        engine.search_api("x", detail="everything")


# -- 3. the sandbox ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("code", [
    'open("/etc/passwd").read()',
    'from pathlib import Path\nPath("x.txt").write_text("a")',
    "import os\nos.listdir('/')",
    "import os\nos.environ['HOME']",
    "import os\nos.getenv('PATH')",
    "import subprocess",
    "import socket",
    "import urllib.request",
    "import numpy",
    "__import__('os')",
])
def test_scripts_cannot_reach_files_env_network_or_imports(engine, code):
    before = _state(engine)
    with pytest.raises(CommandError, match="run_script failed"):
        engine.run_script(code)
    assert _state(engine) == before


def test_limits_give_a_clean_error_and_leave_the_scene(engine):
    engine.new_scene("fluid_tank_gate", spacing=0.1)
    before = _state(engine)
    for code, kw, why in [
        ("translate_object(name='heavy', offset=[0.01, 0, 0])\nwhile True:\n    pass", {"max_seconds": 0.5}, "time"),
        ("translate_object(name='heavy', offset=[0.01, 0, 0])\nx = [0] * 10**9", {}, "memory"),
        ("for i in range(50):\n    translate_object(name='heavy', offset=[0.001, 0, 0])", {"max_calls": 10}, "call limit"),
    ]:
        with pytest.raises(CommandError, match=f"(?i){why}"):
            engine.run_script(code, **kw)
        assert _state(engine) == before, why
    r = engine.run_script("for i in range(5000):\n    print('line', i, 'x' * 40)\n'done'")
    assert len(r["log"]) < 21_000 and "cut" in r["log"] and r["result"] == "done"
    r = engine.run_script("[i for i in range(20000)]")
    assert r["result"]["truncated"] and any("filter" in n.lower() for n in r["notes"])


# -- 4. one undo step, all-or-nothing ----------------------------------------------------------------------------
def test_forty_edits_are_one_undo_step(engine):
    engine.new_scene("fluid_tank_gate", spacing=0.1)
    hist = engine.get_history()["undo"]
    start = engine.get_object(name="heavy")["position"]
    r = engine.run_script("for i in range(40):\n    translate_object(name='heavy', offset=[0.001, 0, 0])",
                          label="nudge heavy")
    assert r["calls"] == 40 and r["undo_step"] == "Agent script: nudge heavy"
    assert engine.get_history()["undo"] == [*hist, "Agent script: nudge heavy"]
    assert engine.get_object(name="heavy")["position"][0] == pytest.approx(start[0] + 0.04)
    engine.undo()
    assert engine.get_object(name="heavy")["position"] == start and engine.get_history()["undo"] == hist
    engine.redo()
    assert engine.get_object(name="heavy")["position"][0] == pytest.approx(start[0] + 0.04)


def test_a_script_that_fails_at_call_39_changes_nothing(engine):
    engine.new_scene("fluid_tank_gate", spacing=0.1)
    engine.translate_object(name="light", offset=[0.01, 0, 0])
    engine.undo()  # a redo step exists too: a failed script must keep it
    before = _state(engine)
    code = ("for i in range(38):\n    translate_object(name='heavy', offset=[0.001, 0, 0])\n"
            "set_param(name='heavy', param='density', value=-1)\nprint('never')")
    with pytest.raises(CommandError) as e:
        engine.run_script(code)
    msg = str(e.value)
    assert "39 commands" in msg and "set_param" in msg and "line 3" in msg
    assert _state(engine) == before
    # a script that catches the failure is still rolled back
    with pytest.raises(CommandError):
        engine.run_script("translate_object(name='heavy', offset=[0.01, 0, 0])\ntry:\n"
                          "    set_param(name='heavy', param='density', value=-1)\nexcept Exception:\n    pass\n1")
    assert _state(engine) == before


def test_a_failing_read_can_be_caught(engine):
    engine.new_scene("fluid_tank_gate", spacing=0.1)
    r = engine.run_script("try:\n    get_object(name='nobody')\nexcept Exception as e:\n    print('no:', e)\n"
                          "translate_object(name='heavy', offset=[0.01, 0, 0])\n'ok'")
    assert r["result"] == "ok" and "no:" in r["log"] and r["undo_step"]


def test_undo_redo_and_nested_scripts_are_refused_in_scripts(engine):
    for name in ("undo()", "redo()", "run_script('1')"):
        with pytest.raises(CommandError, match="cannot be called inside a script"):
            engine.run_script(name)


def test_script_calls_get_the_type_check_nested_calls_skip(engine):
    engine.new_scene("fluid_tank_gate", spacing=0.1)
    with pytest.raises(CommandError, match="offset must be"):
        engine.run_script("translate_object(name='heavy', offset='far')")


# -- 5. the path guard -------------------------------------------------------------------------------------------
def test_hidden_paths_are_refused_inside_scripts(engine, tmp_path):
    with pytest.raises(CommandError, match="agents may not use the path"):
        engine.run_script("save_scene(path='~/.ssh/x.orrun')")
    with pytest.raises(CommandError, match="agents may not use the path"):
        engine.run_script(f"save_scene({str(tmp_path / '.hidden' / 'x.orrun')!r})")  # positional
    ok = tmp_path / "fine.orrun"
    engine.run_script(f"save_scene(path={str(ok)!r})")
    assert ok.exists()


# -- 6. live: one Agent panel entry, one undo, pause refuses it ---------------------------------------------------
def test_live_script_is_one_call_and_one_agent_undo(tmp_path):
    from orrunfx.mcp import live

    engine = Engine()
    engine.set_settings(device="cpu")
    engine.new_scene("fluid_tank_gate", spacing=0.1)
    calls, paused = [], [False]

    def dispatch(name, args):
        if paused[0]:
            raise CommandError("paused")
        calls.append(name)
        engine.actor = "Agent"
        try:
            return getattr(engine, name)(**args)
        finally:
            engine.actor = ""

    s = live.LiveServer(dispatch, path=tmp_path / "live.json").start()
    try:
        c = live.find_live(tmp_path / "live.json")
        r = c.call("run_script", {"code": "x = 1/2\nfor i in range(10):\n    translate_object(name='heavy', "
                                           "offset=[0.001, 0, 0])\nx", "label": "ten nudges"})
        assert r["result"] == 0.5 and calls == ["run_script"]
        assert engine.get_history()["undo"][-1] == "Agent: script: ten nudges"
        paused[0] = True
        with pytest.raises(CommandError, match="paused"):
            c.call("run_script", {"code": "1"})
    finally:
        s.stop()


def test_cancel_stops_a_script_and_rolls_it_back(engine):
    engine.new_scene("fluid_tank_gate", spacing=0.1)
    before = _state(engine)
    seen = []
    real = Engine.describe_scene

    def describe(self):  # the artist pauses agents while the script runs
        seen.append(1)
        if len(seen) == 3:
            self.cancel_script()
        return real(self)

    Engine.describe_scene = describe
    try:
        with pytest.raises(CommandError, match="cancelled"):
            engine.run_script("for i in range(10):\n    translate_object(name='heavy', offset=[0.001, 0, 0])\n"
                              "    describe_scene()")
    finally:
        Engine.describe_scene = real
    assert _state(engine) == before


# -- 7. look -----------------------------------------------------------------------------------------------------
@pytest.mark.usefixtures("vulkan")
def test_look_returns_pictures_and_drops_a_fifth(engine):
    from orrunfx.render.preview import ensure_qt

    ensure_qt()
    engine.new_scene("fluid_tank_gate", spacing=0.1)
    r = engine.run_script("for v in ['persp', 'front', 'side', 'top', 'persp']:\n"
                          "    look(scene_image(view=v, width=200, labels=False), v)\n'ok'")
    assert [p["caption"] for p in r["pictures"]] == ["persp", "front", "side", "top"]
    assert any("dropped" in n for n in r["notes"])
    r = engine.run_script("scene_image(width=200)")  # ending with a vision result looks at it too
    assert len(r["pictures"]) == 1


@pytest.mark.usefixtures("vulkan")
def test_mcp_run_script_carries_the_pictures_scaled_to_1568(tmp_path):
    from mcp import Client

    from orrunfx.mcp.server import create_server
    from orrunfx.render.preview import ensure_qt

    ensure_qt()

    async def run():
        async with Client(create_server(Engine(), code_mode=True)) as c:
            return await c.call_tool("run_script", {"code": "new_scene('fluid_tank_gate', spacing=0.1)\n"
                                                    "look(scene_image(width=1568), 'big')\n"
                                                    "look(scene_image(view='top', width=300), 'small')\n1"})

    r = asyncio.run(run())
    assert not r.is_error
    images = [c for c in r.content if c.type == "image"]
    texts = [c.text for c in r.content if c.type == "text"]
    assert len(images) == 2 and "picture 1: big" in texts and "picture 2: small" in texts


# -- the guide's recipes run as written --------------------------------------------------------------------------
def _recipes() -> list[tuple[str, str]]:
    text = GUIDE.read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r"^### (.+?)\n(.*?)```python\n(.*?)```", text, re.S | re.M):
        out.append((m.group(1), m.group(3)))
    return out


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("title,code", _recipes(), ids=[t for t, _ in _recipes()])
def test_every_recipe_in_the_code_mode_guide_runs(engine, title, code):
    from orrunfx.render.preview import ensure_qt

    ensure_qt()
    r = engine.run_script(code, label=title)
    assert r["undo_step"], title
    assert r.get("pictures"), f"{title}: a recipe should look at its work"


def test_code_mode_guide_names_only_real_commands():
    text = GUIDE.read_text(encoding="utf-8")
    known = set(COMMANDS) | {"look", "print", "range", "enumerate", "str", "len", "dict", "list", "live_status",
                             "attach_live", "Exception"}
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        for call in re.findall(r"(?<![\w.\"'])([a-z_]+)\(", block):
            assert call in known, f"the code-mode guide calls {call}(), which is not a command"


def test_scene_image_shows_field_models_and_brick_objects(engine):
    """Agents model with fields and bricks; headless pictures must show them (before: "scene is empty")."""
    from orrunfx.render.preview import ensure_qt

    ensure_qt()
    with pytest.raises(CommandError, match="nothing to look at"):
        engine.scene_image(width=200)
    engine.create_node("field_box", name="hull", params={"size": [0.6, 0.4, 0.3]})
    engine.set_node_flag(node="hull", flag="display")
    r = engine.scene_image(width=300, labels=False)
    assert "1 model (hull)" in r["caption"] and not r.get("warnings")
    engine.bricks_from_field(node="hull", name="part", resolution=48)
    assert "2 models (part, hull)" in engine.scene_image(width=300)["caption"]
    from PySide6.QtGui import QImage

    img = QImage(r["image"])
    centre = img.pixelColor(img.width() // 2, img.height() // 2)
    assert centre.lightness() > 120, "the model should cover the middle of the picture in clay grey"


def test_a_returned_image_goes_through_the_path_guard(engine, tmp_path):
    """Ending a script with {"image": ...} must not read a secret file out as a picture."""
    secret = tmp_path / ".ssh" / "id_rsa.png"
    secret.parent.mkdir()
    secret.write_bytes(b"not a picture")
    r = engine.run_script(f"{{'image': {str(secret)!r}}}")
    assert "pictures" not in r and any("not shown" in n for n in r["notes"])
    plain = tmp_path / "notes.txt"
    plain.write_text("x")
    assert "pictures" not in engine.run_script(f"{{'image': {str(plain)!r}}}")
    from orrunfx.mcp.server import _png_bytes

    assert _png_bytes(str(secret)) is None and _png_bytes(str(plain)) is None


# -- making things appear (owner's Hermes + Qwen test, 2026-12-19: a sphere wired into the Output, rolled back) ------
def test_a_query_about_making_something_starts_with_how_things_appear():
    r = codemode.search("make a sphere", limit=5)
    assert list(r)[0] == "start_here" and "display" in r["start_here"] and "only solvers" in r["start_here"]
    assert r["nodes"][0].startswith('create_node("field_sphere"')
    assert "start_here" not in codemode.search("wire nodes") and "nodes" not in codemode.search("render picture")
    assert codemode.docs(["make_things_appear", "set_node_flag"])["docs"].startswith("## Make things appear")


def test_wiring_a_shape_into_the_output_says_to_use_the_display_flag(engine):
    from orrunfx.render.preview import ensure_qt

    ensure_qt()
    script = ('create_node("sphere_mesh", name="ball")\ncreate_node("output", name="out")\n'
              'connect(source="ball", output="geometry", target="out", input="solvers")')
    with pytest.raises(CommandError, match=r"takes only solvers.*set_node_flag\(node='ball', flag=\"display\"\)"):
        engine.run_script(script, label="sphere")
    assert "ball" not in (engine.scene.graph or {}).get("nodes", {})  # rolled back
    r = engine.run_script('create_node("sphere_mesh", name="ball")\nset_node_flag(node="ball", flag="display")\n'
                          'look(scene_image(view="persp", width=300))', label="sphere")
    assert "1 model (ball)" in r["pictures"][0]["caption"]
