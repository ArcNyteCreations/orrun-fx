# SPDX-License-Identifier: GPL-3.0-or-later
"""Groups of objects, Blender's collections (docs/ATTACH.md "Groups").

Which groups an object is in is one of its small settings (scene/object_props.py ``sets``: names with commas, as many as you
like). ``graph["sets"] = {name: {"parent", "view", "render", "pick", "colour"}}`` holds what a group has itself, only what differs
from the default; it also keeps an empty group. An object is hidden when every group it is in is hidden, and a group is when
the one it lies in is."""

from __future__ import annotations

KEY = "sets"
FLAGS = ("view", "render", "pick")
FIELDS = {"parent", "colour", *FLAGS}
MAX_NAME = 64


def split(text: str) -> list[str]:
    return list(dict.fromkeys(x.strip() for x in (text or "").split(",") if x.strip()))


def of(data: dict | None, name: str) -> list[str]:
    """The groups an object is in."""
    return split((((data or {}).get("props") or {}).get(name) or {}).get("sets", ""))


def records(data: dict | None) -> dict[str, dict]:
    return (data or {}).get(KEY) or {}


def names(data: dict | None) -> list[str]:
    """Every group: those written down, then those that only a member names."""
    out = dict.fromkeys(records(data))
    for p in ((data or {}).get("props") or {}).values():
        out.update(dict.fromkeys(split(p.get("sets", ""))))
    return list(out)


def members(data: dict | None, name: str, deep: bool = False) -> list[str]:
    """The objects in a group (``deep``: and in the groups inside it)."""
    want = {name, *(inside(data, name) if deep else ())}
    return [k for k, p in ((data or {}).get("props") or {}).items() if want & set(split(p.get("sets", "")))]


def inside(data: dict | None, name: str) -> list[str]:
    """The groups that lie in ``name``, at any depth."""
    rec, out, todo = records(data), [], [name]
    while todo:
        now = todo.pop(0)
        for k, r in rec.items():
            if r.get("parent") == now and k not in out and k != name:
                out.append(k)
                todo.append(k)
    return out


def on(data: dict | None, name: str, what: str) -> bool:
    """Whether a group is shown in the ``view`` or a ``render``, or can be picked, with the groups it lies in."""
    rec, seen = records(data), set()
    while name and name not in seen:
        seen.add(name)
        r = rec.get(name, {})
        if not r.get(what, True):
            return False
        name = r.get("parent", "")
    return True


def lets(data: dict | None, obj: str, what: str) -> bool:
    """Whether an object's groups let it be seen or picked: one that does is enough, and so is being in none."""
    if not records(data):
        return True
    mine = of(data, obj)
    return not mine or any(on(data, g, what) for g in mine)


def off(data: dict | None, what: str) -> set[str]:
    """The objects that their groups hide."""
    if not any(not r.get(what, True) for r in records(data).values()):
        return set()
    return {k for k in (data or {}).get("props") or {} if not lets(data, k, what)}


def put(data: dict, name: str, **values) -> None:
    """Set some of what a group has (None or the default takes one out); the group stays when nothing is left."""
    rec = dict(records(data))
    now = {**rec.get(name, {}), **values}
    rec[name] = {k: v for k, v in now.items() if v is not None and v != "" and not (k in FLAGS and v is True)}
    data[KEY] = rec


def write(data: dict, rec: dict[str, dict]) -> None:
    if rec:
        data[KEY] = rec
    else:
        data.pop(KEY, None)


def join(data: dict, obj: str, groups: list[str]) -> None:
    """Make ``groups`` the ones an object is in."""
    from ..scene.object_props import apply

    apply(data, obj, "shape", {"sets": ", ".join(dict.fromkeys(groups)) or None})


def check_name(text) -> str:
    if not isinstance(text, str) or not text.strip() or len(text.strip()) > MAX_NAME or "," in text:
        raise ValueError(f"a group's name is a text of 1 to {MAX_NAME} letters without commas")
    return text.strip()


def check(data: dict) -> None:
    """Refuse a file whose groups are not groups."""
    from .nodegraph import GraphError

    if KEY not in data:
        return
    rec = data[KEY]
    if not isinstance(rec, dict) or not all(isinstance(r, dict) for r in rec.values()):
        raise GraphError("the graph's sets are {name: {parent, view, render, pick, colour}}")
    for k, r in rec.items():
        try:
            check_name(k)
            if r.get("parent"):
                check_name(r["parent"])
        except ValueError as e:
            raise GraphError(f"group {k!r}: {e}") from None
        if set(r) - FIELDS:
            raise GraphError(f"group {k!r} has unknown settings {sorted(set(r) - FIELDS)}")
        if not all(isinstance(r.get(f, True), bool) for f in FLAGS):
            raise GraphError(f"group {k!r}: view, render and pick are true or false")
        c = r.get("colour", [0.0] * 3)
        if not isinstance(c, (list, tuple)) or len(c) != 3 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= x <= 1.0 for x in c):
            raise GraphError(f"group {k!r}: colour is [red, green, blue], each 0 to 1")
        up, seen = r.get("parent", ""), {k}
        while up:
            if up in seen:
                raise GraphError(f"group {k!r} lies in itself")
            seen.add(up)
            up = rec.get(up, {}).get("parent", "")


__all__ = ["FLAGS", "KEY", "MAX_NAME", "check", "check_name", "inside", "join", "lets", "members", "names", "of", "off", "on", "put", "records", "split", "write"]
