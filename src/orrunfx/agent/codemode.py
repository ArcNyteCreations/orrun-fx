# SPDX-License-Identifier: GPL-3.0-or-later
"""Code mode's view of the command API: a searchable index and Python stubs, generated from ``COMMANDS``.

An agent in code mode (docs/plans/ai-code-mode.md) does not load 300+ tool schemas. It asks ``search_api`` for
the few commands a job needs, reads their stubs with ``api_docs``, and calls them as plain functions inside a
``run_script`` script. Everything here is built from the engine's own signatures and docstrings, so it can never
name a command that does not exist or miss one that does (``tests/agent/test_codemode.py`` holds the checked-in
stub ``orrunfx/api.pyi`` to the same source).
"""

from __future__ import annotations

import functools
import inspect
import re

from . import GROUPS

DETAILS = ("names", "summary", "full")
# commands a script may not call: they act on the history the script itself becomes one step of, or nest scripts
NOT_IN_SCRIPTS = frozenset({"run_script", "undo", "redo"})
_WORD = re.compile(r"[a-z0-9]+")


def _ann(a) -> str:
    if a is inspect.Parameter.empty:
        return ""
    return a if isinstance(a, str) else inspect.formatannotation(a)


def signature(name: str) -> str:
    """``name(arg: type = default, ...) -> type`` from the engine method, as a Python stub line."""
    from ..core.commands import Engine

    sig = inspect.signature(getattr(Engine, name))
    parts = []
    for p in list(sig.parameters.values())[1:]:  # drop self
        ann = _ann(p.annotation)
        if p.kind is p.VAR_KEYWORD:
            parts.append(f"**{p.name}" + (f": {ann}" if ann else ""))
            continue
        if p.kind is p.VAR_POSITIONAL:
            parts.append(f"*{p.name}" + (f": {ann}" if ann else ""))
            continue
        s = p.name + (f": {ann}" if ann else "")
        if p.default is not p.empty:
            s += f" = {p.default!r}" if ann else f"={p.default!r}"
        parts.append(s)
    ret = _ann(sig.return_annotation)
    return f"{name}({', '.join(parts)})" + (f" -> {ret}" if ret else "")


def _summary(doc: str) -> str:
    one = " ".join(doc.split())
    m = re.search(r"(?<=[.!?])\s", one)
    one = one[:m.start()] if m else one
    return one if len(one) <= 200 else one[:197] + "..."


@functools.cache
def index() -> tuple[dict, ...]:
    """One entry per command: name, group, Python signature, one-line summary, full docstring, whether it changes
    the scene (one undo step) and whether scripts may call it."""
    from ..core.api import deprecation_note
    from ..core.commands import COMMANDS, Engine

    group_of = {n: g for g, names in GROUPS.items() for n in names}
    out = []
    for n in COMMANDS:
        m = getattr(Engine, n)
        doc = deprecation_note(n) + (inspect.getdoc(m) or "")
        out.append({"name": n, "group": group_of.get(n, "other"), "signature": signature(n),
                    "summary": _summary(doc) or n, "doc": doc, "changes_scene": bool(getattr(m, "mutates", False)),
                    "in_scripts": n not in NOT_IN_SCRIPTS})
    return tuple(out)


_STOP = frozenset("a an and are as at be by can do for from how i in into is it its make me my of on or so that "
                  "the then this to up use want what when with you".split())
# words agents use for things the API names otherwise (the search adds these; it never removes the word itself)
_ALSO = {"box": ("rigid", "object"), "float": ("coupling", "water", "density"), "sink": ("coupling", "density"),
         "fix": ("health",), "broken": ("health",), "wrong": ("health",), "problem": ("health",),
         "water": ("liquid", "tank", "tap"), "liquid": ("water", "tap"),
         "hose": ("tap",), "drain": ("tap",), "pump": ("tap",), "faucet": ("tap",), "pour": ("tap",), "inflow": ("tap",), "outflow": ("tap",),
         "wire": ("connect",), "link": ("connect",), "picture": ("image", "render"), "screenshot": ("image", "capture"),
         "photo": ("render",), "look": ("image",), "see": ("image",), "cloth": ("garment", "pattern"),
         "clothe": ("dress", "garment"), "smoke": ("pyro", "gas"), "fire": ("pyro",), "cloud": ("weather",),
         "rain": ("weather",), "snow": ("weather",), "storm": ("weather",), "puddle": ("weather",), "wind": ("force",), "tornado": ("force",), "magnet": ("force",), "brush": ("stroke",),
         "move": ("translate",), "remove": ("delete",), "play": ("step",), "simulate": ("step", "build"),
         "keyframe": ("key",), "animate": ("keyframe",), "material": ("paint", "openpbr")}


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith(("xes", "shes", "ches", "sses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w


def _words(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower())]


@functools.cache
def _bags() -> tuple[list[tuple[set, set, set, str]], dict[str, float]]:
    """Per command: words of its name, summary and whole doc; and each word's rarity (idf)."""
    import math

    bags = [(set(_words(e["name"].replace("_", " "))), set(_words(e["summary"])), set(_words(e["doc"])), e["group"])
            for e in index()]
    df: dict[str, int] = {}
    for name, summ, doc, _ in bags:
        for w in name | summ | doc:
            df[w] = df.get(w, 0) + 1
    n = len(bags)
    return bags, {w: math.log(1 + n / c) for w, c in df.items()}


def _query_words(query: str) -> list[tuple[str, float]]:
    out: dict[str, float] = {}
    for w in _words(query or ""):
        if w in _STOP:
            continue
        out[w] = max(out.get(w, 0), 1.0)
        for x in _ALSO.get(w, ()):
            out[x] = max(out.get(x, 0), 0.8)
    return list(out.items())


def _score(i: int, words: list[tuple[str, float]]) -> float:
    bags, idf = _bags()
    name, summ, doc, group = bags[i]
    s = 0.0
    for w, weight in words:
        rare = idf.get(w, 0.0)
        hit = 4.0 * (w in name) + 2.0 * (w in summ) + 1.0 * (w in doc) + 1.5 * (w == group)
        s += weight * rare * hit
    return s


GUIDE_TOPIC = "make_things_appear"
PLAYBOOK_TOPIC = "playbook"  # the field playbook, for clients whose agents can't open MCP resources
# a query with one of these is about making or showing something: the guide comes back with it
_MAKE = frozenset("make create add build model show see appear display visible shape primitive mesh solid draw "
                  "sphere ball box cube cylinder cone torus capsule".split())


@functools.cache
def appear_guide() -> str:
    """The skill's "Make things appear" section: how a node becomes visible (display flag; the Output is for solvers)."""
    from . import code_skill_md

    text = code_skill_md()
    start = text.index("## Make things appear")
    return text[start:text.index("\n## ", start + 3)].strip()


@functools.cache
def _node_bags() -> list[tuple[str, set, set, str]]:
    """Per node type a user can make: its name, words of name and label, words of its help, and one usage line."""
    from ..core import commands as _commands  # noqa: F401 - registers every node type
    from ..core import nodegraph as G

    out = []
    for name, t in sorted(G.NODE_TYPES.items()):
        if t.category in ("output", "solver"):
            continue
        outs = ", ".join(o.name for o in t.outputs) or "-"
        ins = ", ".join(i.name for i in t.inputs) or "-"
        line = (f'create_node("{name}", name=..., params={{...}})  # {t.label} ({t.category}; inputs {ins}; '
                f"outputs {outs}): {_summary(t.help or '')}")
        out.append((name, set(_words(name.replace("_", " ") + " " + t.label)), set(_words(t.help or "")), line))
    return out


def node_matches(query: str, limit: int = 4) -> list[str]:
    """Node types whose name or label match the query's words (help words break ties), best first, as create_node
    lines. Shape and mesh nodes come first when the query is about making something."""
    qw = set(_words(query or ""))
    words = qw - _STOP - {"node", "wire", "connect", "render"}  # the user's own words: no synonyms here
    making = bool(qw & _MAKE)
    scored = []
    for name, head, helpw, line in _node_bags():
        hits = len(words & head)
        if not hits:
            continue
        kind = line.split("(", 2)[2].split(";")[0]  # the category in the usage line
        s = 3.0 * hits + 0.5 * len(words & helpw) + ({"field": 1.0, "geometry": 0.5}.get(kind, 0.0) if making else 0.0)
        scored.append((-s, name, line))
    return [line for *_x, line in sorted(scored)[:limit]]


def search(query: str, detail: str = "summary", group: str | None = None, limit: int = 15) -> dict:
    """The commands that best match ``query`` (words from names, groups and docs), best first."""
    if detail not in DETAILS:
        raise ValueError(f"detail must be one of {', '.join(DETAILS)}, not {detail!r}")
    if group is not None and group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; groups: {', '.join(GROUPS)}")
    entries = [(i, e) for i, e in enumerate(index()) if group is None or e["group"] == group]
    words = _query_words(query)
    if words:
        exact = (query or "").strip().lower()
        scored = sorted(((s + 100 * (e["name"] == exact), e) for i, e in entries if (s := _score(i, words)) > 0), key=lambda x: (-x[0], x[1]["name"]))
        found = [e for _, e in scored]
    else:
        found = [e for _, e in entries]  # no words: list the group (or everything) in display order
    shown = found[:max(1, limit)]
    out = {"query": query, "total": len(found), "shown": len(shown), "matches": [_render(e, detail) for e in shown]}
    if not found:
        out["hint"] = ("nothing matched; try other words (search_api(query='', group=...) lists a group). Groups: "
                       + ", ".join(GROUPS))
    elif len(found) > len(shown):
        out["hint"] = f"{len(found) - len(shown)} more; raise limit or add words"
    if group is None:
        nodes = node_matches(query)
        if nodes:
            out["nodes"] = nodes
        if set(_words(query or "")) & _MAKE:  # making or showing something: how it becomes visible, first
            out = {"start_here": appear_guide(), **out}
    return out


def _render(e: dict, detail: str):
    if detail == "names":
        return e["name"]
    if detail == "summary":
        return f"{e['signature']}  # {e['summary']}" + ("" if e["in_scripts"] else " (not in scripts)")
    return stub_entry(e)


def stub_entry(e: dict) -> str:
    doc = e["doc"].replace("\\", "\\\\").replace('"""', "'''")
    body = "\n".join(("    " + ln) if ln else "" for ln in doc.splitlines()) or "    ..."
    tags = [f"group: {e['group']}", "changes the scene (undoable)" if e["changes_scene"] else "never changes the scene" if e["group"] == "story" else "reads only"]
    if not e["in_scripts"]:
        tags.append("not callable from run_script")
    return f'def {e["signature"]}:\n    """\n{body}\n\n    [{"; ".join(tags)}]\n    """'


def docs(names: list[str]) -> dict:
    """Full stubs for the named commands; unknown names come back with the closest real ones."""
    by = {e["name"]: e for e in index()}
    out, unknown = [], {}
    if GUIDE_TOPIC in names:  # the guide, first
        out.append(appear_guide())
    if PLAYBOOK_TOPIC in names:
        from .playbook import markdown

        out.append(markdown())
    for n in names:
        if n in (GUIDE_TOPIC, PLAYBOOK_TOPIC):
            continue
        if n in by:
            out.append(stub_entry(by[n]))
        else:
            import difflib

            unknown[n] = difflib.get_close_matches(n, list(by), n=3, cutoff=0.5)
    res: dict = {"docs": "\n\n".join(out)}
    if unknown:
        res["unknown"] = unknown
    return res


def stub_text() -> str:
    """The whole API as one Python stub file (orrunfx/api.pyi), grouped like the tool groups."""
    from ..core.api import API_VERSION

    head = ('"""Orrastra command API ' + API_VERSION + ' as Python functions (generated by orrunfx.agent.codemode;\n'
            "regenerate with `python -m orrunfx.agent.codemode --write`). Inside run_script these are plain functions;\n"
            'in the app\'s own Python, `from orrunfx import api` calls them on a private or the live scene."""\n\n'
            "from typing import Any\n\n"
            "def use(engine: Any = None, mode: str = 'auto') -> Any: ...\n"
            "def engine() -> Any: ...\n")
    parts = [head]
    by_group: dict[str, list[dict]] = {}
    for e in index():
        by_group.setdefault(e["group"], []).append(e)
    for g, es in by_group.items():
        parts.append(f"\n# --- {g} " + "-" * max(0, 100 - len(g)) + "\n")
        parts += [stub_entry(e) + "\n" for e in es]
    return "\n".join(parts)


def stub_path():
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / "api.pyi"


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m orrunfx.agent.codemode", description="regenerate orrunfx/api.pyi")
    p.add_argument("--write", action="store_true", help="write the stub file (else print it)")
    a = p.parse_args(argv)
    text = stub_text()
    if a.write:
        stub_path().write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {stub_path()} ({len(index())} commands)")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
