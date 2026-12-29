# SPDX-License-Identifier: GPL-3.0-or-later
"""Code mode: an agent drives the app with short Python scripts instead of one tool call per command.

``run_script`` runs the script in Monty (pydantic-monty), a Python sandbox written in Rust: the script has no
files, environment, network or imports beyond a few pure modules (json, math, re...). The only way out is the
command API, passed in as plain functions, plus ``look()`` to hand a picture back. Every host call goes through
the checks a direct agent call gets (the path guard, argument types), and the whole script is **one undo step**
and all-or-nothing: if it fails, the scene and the history are put back exactly as they were.

``search_api`` and ``api_docs`` let the agent find the few commands it needs without loading every tool schema
(see :mod:`orrunfx.agent.codemode`). Plan and acceptance checks: docs/plans/ai-code-mode.md.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import TYPE_CHECKING, Any

SCRIPT_COMMANDS = ("search_api", "api_docs", "run_script")
SCRIPT_READS = ("search_api", "api_docs")

MAX_CODE = 200_000  # characters of script
MAX_LOG = 20_000  # characters of printed output handed back (the rest is cut, with a note)
MAX_RESULT = 20_000  # characters of the script's return value as JSON
MAX_PICTURES = 4
MAX_MEMORY = 512 * 1024 * 1024  # bytes the sandbox's own values may use (commands' own memory is not counted)
_POOL: Any = None
_POOL_LOCK = threading.Lock()


def _monty_binary() -> str | None:
    """The frozen app ships Monty's worker (monty.exe) beside orrunfx.exe; elsewhere pydantic-monty finds its own."""
    import sys
    from pathlib import Path

    if getattr(sys, "frozen", False):  # PyInstaller 6 puts binaries in _internal (sys._MEIPASS); look both places
        name = "monty.exe" if os.name == "nt" else "monty"
        for folder in (getattr(sys, "_MEIPASS", None), Path(sys.executable).parent):
            if folder and (Path(folder) / name).is_file():
                return str(Path(folder) / name)
    return None


def monty_available() -> tuple[bool, str]:
    """Whether scripts can run here, and why not."""
    try:
        from pydantic_monty._binary import find_monty_binary
    except ImportError as e:
        return False, f"code mode needs the Monty sandbox: pip install pydantic-monty ({e})"
    try:
        find_monty_binary(_monty_binary())
    except (FileNotFoundError, OSError) as e:
        return False, f"code mode needs the Monty sandbox's worker program: {e}"
    return True, "ok"


def _pool():
    """One pool of Monty workers per process, started on first use (workers start in about a millisecond)."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            import atexit

            import pydantic_monty

            _POOL = pydantic_monty.Monty(binary_path=_monty_binary()).__enter__()
            atexit.register(_close_pool)
        return _POOL


def _close_pool() -> None:
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            try:
                _POOL.__exit__(None, None, None)
            except Exception:  # noqa: BLE001 - shutting down anyway
                pass
            _POOL = None


def _plain(x: Any) -> Any:
    """A command result as plain JSON values (numpy arrays, paths, tuples, sets), which the sandbox can hold."""
    def default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if isinstance(o, os.PathLike):
            return os.fspath(o)
        if isinstance(o, set | frozenset):
            return sorted(o, key=str)
        return str(o)

    return json.loads(json.dumps(x, default=default, allow_nan=True))


def _cut(text: str, limit: int, what: str) -> str:
    if len(text) <= limit:
        return text
    return text[:limit // 4] + f"\n... [{len(text) - limit} characters of {what} cut] ...\n" + text[-(limit * 3 // 4):]


class ScriptAbort(Exception):
    """A changing command failed (or a limit was hit) inside a script: the script stops and is rolled back."""


class ScriptCommands:
    """Mixed into Engine: search_api, api_docs and run_script."""

    _script_cancel: threading.Event | None = None

    if TYPE_CHECKING:
        _undo: list
        _redo: list
        _before: Any
        actor: str

        def _trim_undo(self) -> None: ...

    def cancel_script(self) -> None:
        """Stop the running script at its next command (the app's pause switch calls this). Not a command."""
        if self._script_cancel is not None:
            self._script_cancel.set()

    def search_api(self, query: str = "", detail: str = "summary", group: str | None = None, limit: int = 15) -> dict:
        """Find commands for a job without loading every tool: words from what you want to do ("wire nodes",
        "sculpt stroke", "render picture"), best matches first. detail: names, summary (signature + one line) or
        full (whole docstring). group narrows to one tool group; an empty query lists that group. Use the names as
        plain functions inside run_script. ``nodes`` lists node types that match (create_node lines), and a query about
        making or showing something also returns ``start_here``: how things become visible (display flag; the Output
        node takes only solvers)."""
        from ..agent import codemode
        from . import validate as V
        from .commands import CommandError

        try:
            V.check_int(limit, "limit", 1, 200)
            return codemode.search(query, detail, group, limit)
        except ValueError as e:
            raise CommandError(str(e)) from None

    def api_docs(self, names: list[str]) -> dict:
        """Full Python stubs (signature, types, docstring, whether it changes the scene) for the named commands,
        to read before calling them in run_script. Unknown names come back with the closest real ones. The name
        "make_things_appear" returns the guide to making things visible (shapes, meshes, display flag), first;
        "playbook" the one to read before modeling a set, a prop or a machine: six rules, the traps, and an alcove built
        in six scripts from first curve to damage."""
        from ..agent import codemode
        from .commands import CommandError

        if len(names) > 50:
            raise CommandError("api_docs: at most 50 names at a time")
        return codemode.docs(names)

    def run_script(self, code: str, label: str = "", max_seconds: float = 300.0, max_calls: int = 2000) -> dict:
        """Run a Python script that calls commands as plain functions, in a sandbox, as ONE undo step.

        Every command is a function: `new_scene("fluid_tank_gate")`, `n = create_node("rigid_box", params={...})`,
        loops and ifs are fine. `look(result, caption)` hands back a picture (a vision command's result or a PNG
        path; at most 4 per script). print() output comes back in `log`. The value of the script's last line
        comes back as `result` (end with a dict of what you want to report).
        The sandbox is a Python subset: no files, network or environment, no imports except json, math, re,
        datetime, typing and similar pure modules; classes and third-party modules are not available.
        All-or-nothing: if a command that changes the scene fails, or the script raises, every change the script
        made is undone and you get the error with its line. A failing read-only command raises an exception the
        script may catch. undo, redo and run_script cannot be called from a script.
        label names the undo step ("Agent script: <label>"). Limits: max_seconds of wall time, max_calls commands,
        512 MB of script memory, 20k characters of log and of result."""
        from ..agent import codemode
        from ..agent import paths as agent_paths
        from . import validate as V
        from .commands import COMMANDS, CommandError, Engine, _check_types

        ok, why = monty_available()
        if not ok:
            raise CommandError(why)
        if not code.strip():
            raise CommandError("run_script: the script is empty")
        if len(code) > MAX_CODE:
            raise CommandError(f"run_script: the script is {len(code)} characters; at most {MAX_CODE}")
        try:
            V.check_number(max_seconds, "max_seconds", 0.1, 6 * 3600.0)
            V.check_int(max_calls, "max_calls", 1, 100_000)
        except ValueError as e:
            raise CommandError(str(e)) from None
        import inspect

        import pydantic_monty as pm

        cancel = self._script_cancel = threading.Event()
        t0 = time.monotonic()
        prev_undo = list(self._undo)
        before = self._before  # the snapshot run_script's own guard took: the one undo step the script becomes
        story = self.story
        story_was = story.state() if story is not None else None
        calls: list[str] = []
        pictures: list[dict] = []
        notes: list[str] = []
        failed: list[str] = []  # the first changing command that failed (the script is then rolled back)
        printed: list[str] = []

        def host(name: str):
            method = getattr(Engine, name)
            raw = inspect.unwrap(method)
            sig = inspect.signature(method)
            mutates = bool(getattr(method, "mutates", True))

            def call(*args, **kwargs):
                if failed:
                    raise ScriptAbort(f"the script already failed ({failed[0]}); nothing more runs")
                if cancel.is_set():
                    failed.append("cancelled by the artist")
                    raise ScriptAbort("cancelled by the artist; every change is undone")
                if time.monotonic() - t0 > max_seconds:
                    failed.append(f"time limit {max_seconds:g} s")
                    raise ScriptAbort(f"time limit of {max_seconds:g} s reached; every change is undone")
                if len(calls) >= max_calls:
                    failed.append(f"call limit {max_calls}")
                    raise ScriptAbort(f"call limit of {max_calls} commands reached; every change is undone")
                calls.append(name)
                try:
                    try:
                        bound = sig.bind(None, *args, **kwargs).arguments
                    except TypeError as e:
                        raise CommandError(f"bad arguments for {name}: {e}") from None
                    flat = {k: v for k, v in bound.items() if k != "self" and sig.parameters[k].kind
                            is not inspect.Parameter.VAR_KEYWORD}
                    for k, p in sig.parameters.items():
                        if p.kind is inspect.Parameter.VAR_KEYWORD:
                            flat.update(bound.get(k) or {})
                    agent_paths.check_args(name, flat)  # the same path guard a direct agent call gets (SEC-11)
                    _check_types(raw, args, kwargs)  # nested calls skip it in _guarded; scripts are not trusted
                    return _plain(getattr(self, name)(*args, **kwargs))
                except (CommandError, agent_paths.AgentPathError) as e:
                    if mutates:
                        failed.append(f"{name}: {e}")
                        raise ScriptAbort(f"{name} failed: {e}; the script stops and every change is undone") from None
                    raise CommandError(str(e)) from None  # a read: the script may catch it and carry on
                except Exception as e:  # noqa: BLE001 - a bug in a command: same as a failed change
                    failed.append(f"{name}: {type(e).__name__}: {e}")
                    raise ScriptAbort(f"{name} failed: {type(e).__name__}: {e}; every change is undone") from None

            call.__name__ = name
            return call

        def look(what: Any = None, caption: str = "") -> str:
            """Hand a picture back with the result: a vision command's result dict or a PNG path."""
            path = what.get("image") if isinstance(what, dict) else what
            if not isinstance(path, str) or not path.lower().endswith(".png"):
                raise CommandError("look() takes a result with an 'image' PNG (scene_image, contact_sheet, "
                                   "render_final...) or a PNG path")
            agent_paths.check_args("look", {"image": path})
            if not os.path.isfile(path):
                raise CommandError(f"look(): no picture at {path!r}")
            cap = caption or (what.get("caption", "") if isinstance(what, dict) else "")
            if any(p["image"] == path for p in pictures):
                return "already in the reply"
            if len(pictures) >= MAX_PICTURES:
                notes.append(f"look({os.path.basename(path)!r}) dropped: at most {MAX_PICTURES} pictures a script")
                return "dropped: picture limit reached"
            pictures.append({"image": path, "caption": str(cap)[:500]})
            return f"picture {len(pictures)} added"

        lookup: dict[str, Any] = {n: host(n) for n in COMMANDS if n not in codemode.NOT_IN_SCRIPTS}
        lookup["look"] = look
        for n in codemode.NOT_IN_SCRIPTS:
            def refuse(*a, _n=n, **k):
                raise CommandError(f"{_n} cannot be called inside a script (the script is one undo step itself); "
                                   "call it as its own tool")
            lookup[n] = refuse

        def on_print(_stream: str, text: str) -> None:
            if sum(map(len, printed)) < MAX_LOG * 2:
                printed.append(text)

        limits = {"max_feed_duration_secs": float(max_seconds), "max_memory": MAX_MEMORY, "max_recursion_depth": 200}
        error = None
        value = None
        try:
            with _pool().checkout(script_name="script.py", limits=limits) as session:
                value = session.feed_run(code, external_lookup=lookup, print_callback=on_print)
        except pm.MontyError as e:
            shown = str(e.display()) if isinstance(e, pm.MontyRuntimeError | pm.MontySyntaxError) else str(e)
            error = _cut(shown.replace("ScriptAbort: ", ""), 4000, "traceback")
        finally:
            self._script_cancel = None
        log = _cut("".join(printed), MAX_LOG, "printed output")
        if failed or error:
            why = error or f"{failed[0]} (the script caught it, but a failed change still undoes the script)"
            if failed and error and "the script stops" not in error and "every change is undone" not in error:
                why = f"{failed[0]}\n{error}"  # the script caught the failure, then failed otherwise
            self.story = story  # a story is no part of the scene, but it is undone with it
            if story is not None:
                story.back_to(story_was)
            raise CommandError(f"run_script failed after {len(calls)} commands; every change it made is undone.\n"
                               f"{why}" + (f"\n--- log ---\n{log[-3000:]}" if log else ""))
        changed = len(self._undo) != len(prev_undo) or any(a is not b for a, b in zip(self._undo, prev_undo))
        step = None
        if changed and before is not None:  # its changes become one step, made from the snapshot before the script
            name = (label or code.strip().splitlines()[0])[:80]
            step = f"{self.actor}: script: {name}" if self.actor else f"Agent script: {name}"
            self._undo[:] = prev_undo + [(step, before)]
            self._redo.clear()
            self._trim_undo()
        if story is not None and self.story is story:
            story.one_step(story_was, f"script: {(label or code.strip().splitlines()[0])[:80]}")
        try:
            value = _plain(value)
        except (TypeError, ValueError):
            value = repr(value)
        if isinstance(value, dict) and isinstance(value.get("image"), str):  # ending with a vision result: look at it
            try:
                look(value)  # the same checks as look(): a PNG, through the path guard, that exists
            except (CommandError, agent_paths.AgentPathError):
                notes.append("the result's 'image' was not shown: not a PNG agents may read")
        text = json.dumps(value, default=str)
        if len(text) > MAX_RESULT:
            notes.append(f"result was {len(text)} characters as JSON; cut to a preview. Filter or summarise it in "
                         "the script and return only what you need")
            value = {"preview": text[:2000], "truncated": True}
        from collections import Counter

        out = {"result": value, "log": log, "calls": len(calls),
               "commands": dict(Counter(calls).most_common(30)), "undo_step": step,
               "seconds": round(time.monotonic() - t0, 3)}
        if pictures:
            out["pictures"] = pictures
        if notes:
            out["notes"] = notes
        return out
