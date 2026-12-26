# SPDX-License-Identifier: GPL-3.0-or-later
"""Plate armor by name: the engine commands of docs/plans/plate-armor.md (guide: docs/ARMOR.md).

``character_armor`` puts a ready armor on and changes it: metals, edges, points, one piece's shape, one side's. What is
chosen is kept on the scene's character as names and numbers (``Character.armor``); the plates are cut to the body again
whenever it, or what is worn under them, changes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np

from .creator_commands import characters_dir

ARMOR_READS = ("list_armors",)
ARMOR_EDITS = ("character_armor", "armor_to_objects")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class ArmorCommands:
    """Mixed into the Engine (through ``DressCommands``)."""

    if TYPE_CHECKING:
        scene: Any

        def _tools_write(self, label: str, c, **fields) -> None: ...
        def _wearer(self, name: str): ...
        def import_scene(self, path: str, kind: str = "auto", name: str = "", scale: float = 1.0, offset: float = 0.0,
                         camera: bool = True) -> dict: ...

    def list_armors(self) -> dict[str, Any]:
        """The ready armors for ``character_armor``; the metals and leathers (sRGB, 0 to 1), finishes, edges and helm styles; the
        settings every piece has and each piece's own, with their usual values; and from what to what each may go."""
        from . import armor as A

        return {"armors": {n: {"about": a["about"], "pieces": list(A.settings_of({"armor": n})["pieces"])} for n, a in A.ARMORS.items()},
                "metals": {n: list(m[0]) for n, m in A.METALS.items()}, "leathers": {n: list(c) for n, c in A.LEATHERS.items()},
                "finishes": list(A.FINISHES), "edges": list(A.EDGES), "helms": list(A.HELMS), "emblems": list(A.EMBLEMS), "settings": dict(A.ALL),
                "pieces": {p: dict(v) for p, v in A.PIECES.items()}, "names": A.names(),
                "limits": {k: list(v) for k, v in A.LIMITS.items()}, "lames": {k: list(v) for k, v in A.LAMES.items()}}  # fmt: skip

    def character_armor(self, name: str, armor: str = "", settings: dict | None = None, pieces: dict | None = None, without: list | None = None,
                        over: float | None = None, detail: float | None = None, arms_out: bool | None = None) -> dict[str, Any]:  # fmt: skip
        """Put plate armor on character ``name``: a ready ``armor`` (``list_armors``; "none" takes it off; "" keeps the one worn
        and changes that). ``settings`` go over every piece, such as {"metal": "bronze", "trim": "gold", "points": 0.8};
        ``pieces`` over some, a pair or one side: {"pauldrons": {"size": 1.4}, "left pauldron": {"spikes": 3}, "helm": {"style":
        "barbute"}}; a metal is a name, "leather" or three numbers from 0 to 1. ``without`` leaves pieces out, such as ["helm"]
        ([] wears them all). ``over``: metres left for padding or mail under it; ``detail``: metres between a plate's
        points; ``arms_out``: false lets the arms hang as animated, though plates may then cut. The plates are cut to
        this body, slide at the joints and keep clear of each other. Works on any character with our own skeleton. What
        was chosen before stays as long as the armor stays the same. One undo step."""
        from . import armor as A
        from . import armory

        c = self._wearer(name)
        if armor == "none":
            self._tools_write(f"armor off {name}", c, armor={})
            return {"name": name, "armor": {}}
        if not armor and not c.armor:
            raise _err(f"{name} wears no armor yet; name one (list_armors)")
        try:
            new: dict = dict(c.armor) if not armor or armor == c.armor.get("armor") else {"armor": armor}
            if settings:
                new["all"] = {**new.get("all", {}), **dict(settings)}
                # what is said last counts: a piece's own earlier choice of the same setting goes
                new["pieces"] = {p: {k: v for k, v in x.items() if k not in settings} for p, x in new.get("pieces", {}).items()}
            if pieces:
                old = {p: dict(x) for p, x in new.get("pieces", {}).items()}
                for p, x in dict(pieces).items():
                    for side in A.SIDES if p in A.PIECES and p not in A.SINGLE else ():
                        one = old.get(f"{side} {A.one_of(p)}", {})
                        for k in set(one) & set(x):
                            del one[k]
                    old[p] = {**old.get(p, {}), **dict(x)}
                new["pieces"] = old
            new["pieces"] = {p: x for p, x in new.get("pieces", {}).items() if x}
            if not new["pieces"]:
                del new["pieces"]
            for k, v in (("without", None if without is None else list(without)), ("over", over), ("detail", detail), ("arms_out", arms_out)):
                if v is not None:
                    new[k] = v
            full = A.settings_of(new)
            made = armory.make(c.package, new, c.outfit)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
            raise _err(f"{name} can't wear that: {e}") from None
        self._tools_write(f"{full['armor']} armor on {name}", c, armor=new)
        return {"name": name, "armor": full["armor"], "triangles": made.triangles if made else 0, "pieces": full["pieces"]}

    def armor_to_objects(self, name: str, pieces: list | None = None, kind: str = "geometry") -> dict[str, Any]:
        """Copy character ``name``'s plates into the scene as objects of their own, one for each piece in ``pieces`` (all by
        default), as they were fitted (standing, arms a little out), to change by hand, hang on a stand or export.
        ``kind``: "geometry" keeps the mesh, "field" makes something to model with. The armor stays on. Returns
        {objects}. One undo step for each piece."""
        from ..interchange import write
        from ..interchange import model as M
        from . import armor as A
        from . import armory

        c = self._wearer(name)
        if not c.armor:
            raise _err(f"{name} wears no armor")
        if kind not in ("geometry", "field"):
            raise _err("kind must be geometry or field")
        try:
            made = armory.make(c.package, c.armor, c.outfit)
            asked = {p: A._spread(p) for p in (pieces or A.settings_of(c.armor)["pieces"])}
        except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
            raise _err(f"can't copy that: {e}") from None
        if made is None:
            raise _err(f"{name} wears no plates")
        gone = [p for p, them in asked.items() if pieces and not any(n in made.rest for n in them)]
        if gone:
            raise _err(f"{name} doesn't wear {', '.join(gone)}")
        want = dict.fromkeys(n for them in asked.values() for n in them if n in made.rest)  # (of a pair, the side it wears)
        out = {}
        folder = characters_dir() / "armor"
        folder.mkdir(parents=True, exist_ok=True)
        for n in want:
            points, tris, uses, looks = made.still(n, np.asarray(c.position, float))
            doc = M.Doc(materials=[M.Material(name=what, colour=tuple(rgb), roughness=r, metallic=float(what not in ("straps", "glove"))) for what, rgb, r in looks])
            doc.nodes.append(M.Node(name=n.replace(" ", "_"), data=M.Mesh(points, np.full(len(tris), 3), tris.ravel(), material=uses)))
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{name}_{n}")
            path = folder / f"{stem}.glb"
            k = 1
            while path.exists():
                k += 1
                path = folder / f"{stem}_{k}.glb"
            write(doc, path)
            out[n] = self.import_scene(str(path), kind=kind, name=stem)["node"]
        return {"name": name, "objects": out}


__all__ = ["ARMOR_EDITS", "ARMOR_READS", "ArmorCommands"]
