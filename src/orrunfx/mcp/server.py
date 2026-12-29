# SPDX-License-Identifier: GPL-3.0-or-later
"""MCP server: every command of the command API becomes an MCP tool.

Run with ``python -m orrunfx.mcp`` (stdio transport), then add it to an MCP
client such as Claude Desktop. When the Orrastra app is open, the tools run inside it,
on the scene the artist is looking at (see :mod:`orrunfx.mcp.live`); otherwise they run
on a private headless scene.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import inspect
import threading

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .. import __version__
from ..agent import GROUPS, code_skill_md, playbook_md, reference, skill_md
from ..core import progress
from ..agent import paths as agent_paths
from ..core.api import deprecation_note
from ..core.commands import COMMANDS, CommandError, Engine
from .live import AutoEngine

LIVE_TOOLS = ("live_status", "attach_live")
# code mode (docs/plans/ai-code-mode.md): the agent finds commands with search_api and runs them in scripts
CODE_TOOLS = ("search_api", "api_docs", "run_script", "undo")

CODE_INSTRUCTIONS = (
    "Orrastra 3D/simulation app, code mode. Its 360 commands are Python functions you call inside run_script "
    "(a sandboxed script; one undo step for the artist; all-or-nothing). Find commands with search_api(query) and "
    "read their stubs with api_docs(names) before using them. Look at your work: look(scene_image()) in a script "
    "returns the picture. To make something visible: create a node (field_sphere, field_box...) and set its display "
    "flag; the Output node takes only solvers (api_docs(['make_things_appear'])). Units meters/kg/s, Z up. Read the "
    "resource orrunfx://skill for recipes, and orrunfx://playbook before modeling a set, a prop or a machine."
)

INSTRUCTIONS = (
    "Orrastra simulation engine. Build a scene (new_scene with a preset, or set_tank + "
    "create_object + set_coupling), then step frames and read get_scene_stats. "
    "The scene is cooked from a node graph: describe_node_types lists the nodes, describe_graph shows the graph, "
    "and create_node / connect / set_node_param build procedural setups (for example rigid_box -> array -> "
    "rigid_solver makes a row of boxes). Wire a new node's input before its output. "
    "Units are meters, kilograms and seconds; Z is up. "
    "Read the resource orrunfx://skill first: it explains the node graph, the rules and ready recipes; and orrunfx://playbook "
    "before modeling a set, a prop or a machine. "
    "live_status says whether you share the artist's open app (they see each change and can undo it) "
    "or work headless; attach_live moves you onto the app's scene. "
    "api_info gives the app, command API and scene format versions; a tool marked DEPRECATED still works but "
    "names its replacement."
)


def create_server(engine: Engine | None = None, groups: list[str] | None = None, code_mode: bool = False) -> MCPServer:
    """The MCP server. Every command is a tool unless ``groups`` names a subset (see agent.GROUPS);
    loading fewer tools is only for small context windows, never a cap on the API. ``code_mode`` serves only
    search_api, api_docs, run_script and undo (plus the live tools): every command is still reachable from a script."""
    engine = engine or Engine()
    if code_mode and groups:
        raise ValueError("code mode serves its own small tool set; leave out groups")
    if code_mode:
        names = list(CODE_TOOLS)
    elif groups:
        unknown = sorted(set(groups) - set(GROUPS))
        if unknown:
            raise ValueError(f"unknown tool groups {unknown}; choose from {sorted(GROUPS)}")
        allowed = {n for g in groups for n in GROUPS[g]}
        names = [n for n in COMMANDS if n in allowed]
    else:
        names = list(COMMANDS)
    server = MCPServer(name="orrastra", instructions=CODE_INSTRUCTIONS if code_mode else INSTRUCTIONS,
                       version=__version__)
    lock = threading.Lock()  # the SDK runs tools on worker threads; the engine takes one command at a time
    for name in names:
        method = getattr(engine, name)
        server.add_tool(_wrap(method, lock), name=name,
                        description=deprecation_note(name) + (inspect.getdoc(method) or name))
    for name in LIVE_TOOLS:  # only an engine that can move between the app and headless has these
        method = getattr(type(engine), name, None) and getattr(engine, name)
        if method is not None:
            server.add_tool(_wrap(method, lock), name=name, description=inspect.getdoc(method) or name)

    @server.resource("orrunfx://skill", name="Orrastra skill", mime_type="text/markdown",
                     description="How to drive Orrastra well: units, the node graph, rules, recipes, and a full "
                                 "reference of every tool and node. Read this first.")
    def skill() -> str:
        return code_skill_md() if code_mode else skill_md()

    @server.resource("orrunfx://reference", name="Orrastra reference", mime_type="text/markdown",
                     description="Every tool and node type with parameters, limits and defaults.")
    def ref() -> str:
        return reference()

    @server.resource("orrunfx://playbook", name="Field playbook", mime_type="text/markdown",
                     description="How to model with Unified Fields for film: six rules, the traps, and an alcove built "
                                 "step by step from first curve to damage, as scripts that run. Read it before modeling.")
    def playbook() -> str:
        return playbook_md()

    @server.prompt(name="orrastra_guide", description="Start a session with the Orrastra agent guide loaded.")
    def guide_prompt() -> str:
        return code_skill_md() if code_mode else skill_md()

    server.engine = engine  # type: ignore[attr-defined]
    return server


def _wrap(method, lock: threading.Lock | None = None):
    """Expose a bound method as a plain function with the same signature.

    ``**kwargs`` parameters (create_object's object parameters, new_scene's
    options, set_settings' values) become an explicit ``params`` dict, since
    MCP tools take named arguments only.
    """
    sig = inspect.signature(method)
    params = [p for p in sig.parameters.values() if p.kind is not p.VAR_KEYWORD]
    has_var_kw = len(params) != len(sig.parameters)

    @functools.wraps(method)
    def tool(**kwargs):
        ctx = kwargs.pop("ctx", None)
        # only commands with **options take their extras as a params dict; create_node has a real params argument
        extra = (kwargs.pop("params", None) or {}) if has_var_kw else {}
        try:
            agent_paths.check_args(method.__name__, kwargs)  # no ~/.ssh or system folders for agents (SEC-11)
            with lock or contextlib.nullcontext(), progress.reporting(_progress_to(ctx)):
                return _with_picture(method(**kwargs, **extra))
        except (CommandError, agent_paths.AgentPathError) as e:
            raise ToolError(str(e)) from None  # the agent sees why, and can fix that one thing
        except TypeError as e:  # unknown or missing keyword in "params"
            raise ToolError(f"bad arguments: {e}") from None

    if has_var_kw:
        params.append(inspect.Parameter("params", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=dict | None))
    # the SDK fills a Context-typed parameter with the request's context (for progress notifications)
    params.append(inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Context | None))
    tool.__signature__ = sig.replace(parameters=[p.replace(kind=inspect.Parameter.KEYWORD_ONLY) for p in params])
    tool.__annotations__ = {**getattr(method, "__annotations__", {}), "ctx": Context | None}
    del tool.__wrapped__
    return tool


def _progress_to(ctx):
    """A progress reporter that sends MCP progress notifications (at most four a second, and the last one)."""
    if ctx is None:
        return None
    import time

    import anyio.from_thread

    last = [0.0]

    def tell(done: int, total: int, message: str) -> None:
        now = time.monotonic()
        if done < total and now - last[0] < 0.25:
            return
        last[0] = now
        try:
            anyio.from_thread.run(ctx.report_progress, float(done), float(total), message or None)
        except Exception:  # noqa: BLE001 - no progress token, client gone, or not on an anyio worker thread
            pass

    return tell


MAX_EDGE = 1568  # pixels on a picture's long edge that vision models use; bigger ones are scaled down first


def _png_bytes(path: str) -> bytes | None:
    """A PNG's bytes, scaled so its long edge is at most MAX_EDGE (None when it cannot be read)."""
    from pathlib import Path

    if not str(path).lower().endswith(".png") or agent_paths.refusal(path):
        return None
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if data[:8] != b"\x89PNG\r\n\x1a\n":  # only real pictures go to the model
        return None
    if len(data) > 24:
        w, h = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        if max(w, h) > MAX_EDGE:
            from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
            from PySide6.QtGui import QImage

            img = QImage.fromData(data)
            if not img.isNull():
                img = img.scaled(MAX_EDGE, MAX_EDGE, Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
                buf = QByteArray()
                dev = QBuffer(buf)
                dev.open(QIODevice.OpenModeFlag.WriteOnly)
                img.save(dev, "PNG")  # ty: ignore[no-matching-overload]
                data = bytes(buf.data())
    return data


def _with_picture(result):
    """A result that names a PNG (the image convention) carries the picture too, so the agent sees it. A script's
    result (run_script) carries every picture it looked at, each after its caption for text-only models."""
    if not isinstance(result, dict):
        return result
    if isinstance(result.get("pictures"), list) and result["pictures"]:
        return _with_pictures(result)
    if not (isinstance(result.get("image"), str) and result["image"].lower().endswith(".png")):
        # some tools name their PNG differently
        found = next((v for k, v in result.items() if isinstance(v, str) and v.lower().endswith(".png")
                      and k in ("out_png", "png", "path", "render", "preview", "output", "file")), None)  # fmt: skip
        if found is None:
            return result
        result = {**result, "image": found}
    import base64
    import json
    from pathlib import Path

    from mcp.types import CallToolResult, ImageContent, TextContent

    try:
        data = Path(result["image"]).read_bytes()
    except OSError:
        return result  # the dict still says where it should have been and why the agent sees no picture
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(result, indent=2, default=str)),
                 ImageContent(type="image", data=base64.b64encode(data).decode(), mime_type="image/png")],
        structured_content={"result": result},
    )


def _with_pictures(result: dict):
    import base64
    import json

    from mcp.types import CallToolResult, ImageContent, TextContent

    content = [TextContent(type="text", text=json.dumps(result, indent=2, default=str))]
    for i, p in enumerate(result["pictures"], 1):
        data = _png_bytes(p.get("image", "")) if isinstance(p, dict) else None
        if data is None:
            continue
        content.append(TextContent(type="text", text=f"picture {i}: {p.get('caption') or p.get('image')}"))
        content.append(ImageContent(type="image", data=base64.b64encode(data).decode(), mime_type="image/png"))
    return CallToolResult(content=content, structured_content={"result": result})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="orrunfx-mcp", description="Orrastra MCP server (stdio)")
    p.add_argument("--groups", help=f"comma-separated tool groups to load, from {', '.join(GROUPS)}; default all")
    p.add_argument("--code-mode", action="store_true",
                   help="serve only search_api, api_docs, run_script and undo: the agent drives the app by scripts")
    how = p.add_mutually_exclusive_group()
    how.add_argument("--live", action="store_true", help="only work on the open app's scene; fail if it is not open")
    how.add_argument("--headless", action="store_true", help="always use a private scene, even when the app is open")
    a = p.parse_args(argv)
    from ..render.preview import ensure_qt

    ensure_qt()  # pictures draw with Qt off-screen; its application must start on this (the main) thread
    try:
        engine = AutoEngine("live" if a.live else "headless" if a.headless else "auto")
    except CommandError as e:
        p.exit(2, f"orrunfx-mcp: {e}\n")
    import sys

    print(f"orrunfx-mcp: {'live: sharing the open Orrastra app' if engine.live else 'headless scene'}",
          file=sys.stderr)  # stdout is the MCP channel
    if a.code_mode:
        from ..core.script_commands import monty_available

        ok, why = monty_available()
        if not ok:
            p.exit(2, f"orrunfx-mcp: {why}\n")
    create_server(engine, groups=a.groups.split(",") if a.groups else None, code_mode=a.code_mode).run("stdio")
