# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig part commands (MCP group ``rig_parts``): save joints to the Library as a part, list the parts, fit one to another model."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from . import part as PT
from . import spec as S

RIG_PART_COMMANDS = ("rig_part_save", "rig_part_list", "rig_part_add")
RIG_PART_READS = ("rig_part_save", "rig_part_list")
WHEELS = "wheel_set"


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class RigPartCommands:
    """Mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def _rig(self, rig_node: str) -> dict: ...
        def _rig_nodes(self, node: str) -> tuple[str, str | None]: ...
        def _set_rig(self, rig_node: str, rig: dict, label: str) -> None: ...
        def rig_add(self, node: str) -> dict: ...

    def _part_field(self, r: str) -> Any:
        f = self.field(r)
        if f is None:
            raise _err(f"node {r!r} does not cook: check its rig with rig_report")
        return f

    def rig_part_save(self, node: str, name: str, bodies: list | None = None, about: str = "", tags: list | None = None) -> dict:
        """Save joints of the rig on ``node`` as a part in the Library, to fit to other models (rig_part_add). ``bodies``: the
        bodies to take, with every joint that needs only them (none: the whole rig); a joint that hung on something else hangs
        on what the part is fitted to. Limits, springs, motors and breaking points are kept, the shapes are not. The scene
        is not changed. Returns {ref, version, bodies, joints}."""
        from ..library import store as LS

        r, _ = self._rig_nodes(node)
        try:
            part = PT.save(self._part_field(r), self._rig(r), bodies)
        except S.RigError as e:
            raise _err(str(e)) from None
        data = json.loads(json.dumps({"kind": "rig", "part": part}))
        try:
            a, v = LS.save(name, "rig", lambda _to: (data, []), tags=tags or [], about=about)
        except LS.LibraryError as e:
            raise _err(str(e)) from None
        return {"ref": f"saved:{a['id']}", "name": a["name"], "version": v, "bodies": list(part["bodies"]),
                "joints": [j["id"] for j in part["joints"]]}  # fmt: skip

    def rig_part_list(self) -> dict:
        """The rig parts rig_part_add can fit: the ready wheel set and the saved ones, each with its bodies and joints."""
        from ..library import store as LS

        out = [{"part": WHEELS, "name": "Wheel set", "about": "Every wheel of a model, any number: each rolls, hangs on a "
                "spring, and the front ones steer"}]  # fmt: skip
        for a in LS.index().refresh():
            if a["kind"] == "rig":
                try:
                    p = PT.check(LS.payload(a).get("part"))
                except (S.RigError, LS.LibraryError) as e:
                    out.append({"part": f"saved:{a['id']}", "name": a["name"], "problem": str(e)})
                    continue
                out.append({"part": f"saved:{a['id']}", "name": a["name"], "about": a["about"], "bodies": list(p["bodies"]),
                            "joints": {j["id"]: j["kind"] for j in p["joints"]}})  # fmt: skip
        return {"parts": out}

    def rig_part_add(self, node: str, part: str = WHEELS, shapes: dict | None = None, onto: str = "world", mirror: str = "",
                     forward: str = "auto", steering: str = "front") -> dict:
        """Fit a rig part to the model ``node`` (a field node, or its Rig or Pose node; a rig is made if there is none).
        ``part``: "wheel_set", or a saved part's ref or name (rig_part_list). ``shapes``: {body: [part names]}, the shapes of this
        model each body of the part gets; left out, they are found by name, else by where they stand. ``onto``: the body
        the part hangs on. ``mirror``: "x", "y" or "z" turns a left part into a right one. The joints land on the same spot of the
        new shapes at their size. ``forward`` and ``steering`` (front, rear, all, none) are the wheel set's. One undo step."""
        from . import deform as DF

        if shapes is not None and not (isinstance(shapes, dict) and all(isinstance(v, list) and v for v in shapes.values())):
            raise _err('shapes is {body: ["part name", ...]}')
        if steering not in ("front", "rear", "all", "none"):
            raise _err("steering is front, rear, all or none")
        saved = None if part == WHEELS else self._saved_part(part)
        r = self.rig_add(node)["rig"]
        rig = self._rig(r)
        if onto != S.WORLD and onto not in rig["bodies"]:
            raise _err(f"no body {onto!r} to hang it on")
        f = self._part_field(r)
        more: dict = {}
        try:
            if saved is None:
                got = PT.wheel_set(f, forward, steering)
                new = got.pop("rig")
                held = {p for b in rig["bodies"].values() for p in b["parts"]} & {p for b in new["bodies"].values() for p in b["parts"]}
                if held:
                    raise S.RigError(f"{sorted(held)[0]} is in a body already: take it out first (rig_body)")
                for j in new["joints"]:
                    if j["parent"] == S.WORLD:
                        j["parent"] = onto
                more = got
            else:
                free = [p for p in f.shapes() if not any(p in b["parts"] for b in rig["bodies"].values())]
                if shapes is None:
                    at = PT.boxes(f, {"bodies": {p: {"parts": [p]} for p in free}})
                    shapes = PT.match(saved, at, mirror)
                odd = [b for b in shapes if b not in saved["bodies"]]
                if odd:
                    raise S.RigError(f"the part has no body {odd[0]!r}: it has {', '.join(saved['bodies'])}")
                want = {"bodies": {b: {"parts": list(v)} for b, v in shapes.items()}, "joints": []}
                DF.check_parts(f, want)
                new = PT.fit(saved, PT.boxes(f, want), onto, mirror)
                for b, v in shapes.items():
                    new["bodies"][b]["parts"] = list(v)
            names = PT.join(rig, new)
        except S.RigError as e:
            raise _err(str(e)) from None
        self._set_rig(r, rig, f"add rig part {part}")
        self._part_field(r)
        return {"rig": r, "bodies": list(new["bodies"]) if saved is None else [names[b] for b in saved["bodies"]],
                "joints": [j["id"] for j in new["joints"]], "shapes": shapes or {b: s["parts"] for b, s in new["bodies"].items() if s["parts"]},
                **{k: [names[x] for x in v] for k, v in more.items()}}  # fmt: skip

    def _saved_part(self, part: str) -> dict:
        from ..library import store as LS

        rows = [a for a in LS.index().refresh() if a["kind"] == "rig"]
        key, _, v = part.removeprefix("saved:").partition("@")
        a = next((a for a in rows if a["id"] == key), None) or next((a for a in rows if a["name"].lower() == part.lower()), None)
        if a is None:
            raise _err(f"no rig part {part!r} (rig_part_list names them)")
        try:
            return PT.check(LS.payload(a, int(v) if v.isdigit() and a["id"] == key else None).get("part"))
        except (S.RigError, LS.LibraryError) as e:
            raise _err(f"{a['name']}: {e}") from None
