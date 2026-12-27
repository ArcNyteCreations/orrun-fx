# SPDX-License-Identifier: GPL-3.0-or-later
"""Flesh commands: simulated muscle, fat and skin for a character (docs/plans/flesh-sim.md). The FLESH screen sends these;
scripts and agents can too.

``flesh_setup`` does all of it by itself; ``flesh_set`` moves the sliders; ``flesh_test`` plays the test poses and says what
to look at. A character with flesh is baked, dressed and rendered like any other."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from ..core import progress

FLESH_COMMANDS = ("flesh_info", "flesh_setup", "flesh_set", "flesh_part", "flesh_test", "flesh_remove")
SETUP_STEPS = 10  # the words flesh/fit.py and flesh/tissue.py say on the way
FLESH_READS = ("flesh_info", "flesh_test")
QUALITY = {"draft": {"cell": 0.012, "substeps": 8}, "final": {"cell": 0.008, "substeps": 24}}  # finer pieces need smaller steps
# name -> (label, setting, low, high, what the ends mean); a slider goes 0..1 in even steps of ratio
SLIDERS = {
    "flex": ("Flex strength", "flex", None, 1.5, "How much muscles tighten and bulge with the motion"),
    "firmness": ("Muscle firmness", "muscle", 2.0e3, 3.2e4, "Relaxed to rock hard"),
    "softness": ("Fat softness", "fat", 8.0e3, 5.0e2, "Lean and tight to very soft"),
    "skin": ("Skin tension", "skin", 75.0, 1200.0, "Loose to tight"),
    "gravity": ("Gravity", "gravity", None, 2.0, "How much fat shifts when the body leans or lies down"),
    "smooth": ("Fold smoothing", "smooth", None, 1.0, "Off keeps every crease the simulation makes"),
}
# what a test pose missed -> (words, settings times this, what that does)
FIXES = {"broke_down": ("The simulation broke down", {"substeps": 2}, "Take smaller steps"),
         "inside_out_pct": ("Some tissue turned inside out", {"substeps": 2}, "Take smaller steps"),
         "crossed_pct": ("Skin passes through itself", {"substeps": 2}, "Take smaller steps"),
         "stretch_p99": ("Skin stretched to more than twice its size", {"fat": 0.5}, "Soften the fat"),
         "longest": ("A bit of flesh is pulled out into a spike", {"substeps": 2}, "Take smaller steps"),
         "volume_pct": ("The body changes volume", {"volume": 4}, "Keep volume harder"),
         "muscle_pct": ("A muscle changes volume", {}, "No setting is known to help"),
         "arm_bend_deg": ("The arm bends more or less than it was posed", {}, "Import the body again: its shoulders and elbows then sit on its bones"),
         "elbow_out_mm": ("A bone comes through the skin of the bent elbow", {"smooth": 0.5}, "Smooth the skin less"),
         "elbow_rest_mm": ("A bone at the elbow sticks out of the skin before anything moves", {}, "No setting is known to help"),
         "folds_mm": ("The skin shows new sharp folds", {"smooth": 2}, "Smooth the folds more"),
         "forearm_out_mm": ("A forearm bone sticks out of the skin", {}, "No setting is known to help"),
         "forearm_turn_deg": ("A forearm's bones do not face the way the hand does", {}, "No setting is known to help"),
         "bone_out_mm": ("A bone comes through the skin", {}, "Import the body again: its joints then sit on its bones"),
         "bone_in_mm": ("Two bones pass into each other", {}, "Import the body again: its joints then sit on its bones")}  # fmt: skip


def slider_value(key: str, t: float) -> float:
    """The setting a slider at ``t`` (0..1) means."""
    _, _, lo, hi, _ = SLIDERS[key]
    return hi * t if lo is None else lo * (hi / lo) ** t


def slider_at(key: str, value: float) -> float:
    import math

    _, _, lo, hi, _ = SLIDERS[key]
    t = value / hi if lo is None else math.log(max(value, min(lo, hi)) / lo) / math.log(hi / lo)
    return min(1.0, max(0.0, t))


def _held(setting: str, value: float):
    """A setting's value within what it may be."""
    from .model import LIMITS

    lo, hi = LIMITS[setting]
    return min(max(type(lo)(value), lo), hi)


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _steps():
    """A set-up step's words, passed on as this command's progress."""
    n = [0]

    def say(text: str) -> None:
        n[0] += 1
        progress.report(min(n[0], SETUP_STEPS), SETUP_STEPS, text)

    return say


class FleshCommands:
    """Mixed into Engine."""

    if TYPE_CHECKING:
        scene: Any
        _undo: list

        def set_param(self, name: str, param: str, value: Any) -> Any: ...

    def _flesh_character(self, name: str):
        for c in self.scene.characters:
            if c.name == name:
                return c
        names = ", ".join(c.name for c in self.scene.characters) or "none yet"
        raise _err(f"no character named {name!r} (there are: {names})")

    @contextmanager
    def _flesh_step(self):
        """Every change inside is one undo step."""
        last = self._undo[-1] if self._undo else None
        yield
        new = next((i + 1 for i in range(len(self._undo) - 1, -1, -1) if self._undo[i] is last), 0)  # a full history drops old steps
        del self._undo[new + 1:]

    def _flesh_put(self, name: str, tier: str, flesh: dict) -> None:
        """Tier and settings together, one undo step."""
        c = self._flesh_character(name)
        with self._flesh_step():
            if c.tier != tier:
                self.set_param(name, "tier", tier)  # drops the settings: they have other names
            if self._flesh_character(name).flesh != flesh:
                self.set_param(name, "flesh", flesh)

    def flesh_info(self, name: str) -> dict[str, Any]:
        """How far a character's flesh is set up: on or off, why it can't be (``refusal``), whether its anatomy is fitted and
        its tissue built, the settings and sliders (0..1), and the last test poses' findings."""
        from ..solvers.character import load_character
        from . import setup
        from .model import TissueSettings

        c = self._flesh_character(name)
        ch = load_character(c)
        on = c.tier == "tissue"
        s = TissueSettings.of(c.flesh if on else {})
        out: dict[str, Any] = {"name": name, "on": on, "refusal": setup.refusal(ch, c.package), "settings": s.to_dict(),
                               "quality": next((q for q, v in QUALITY.items() if abs(v["cell"] - s.cell) < 1e-6), "custom"),
                               "sliders": {k: round(slider_at(k, getattr(s, v[1])), 3) for k, v in SLIDERS.items()}}
        fit = setup.folder(c.package) / f"fit-{setup._key(ch)}.npz"
        out["fitted"] = fit.exists()
        out["built"] = setup.tissue_path(ch, c.package, s.cell, s.region).exists()
        out["tests"] = self._flesh_results(ch, c, s) if out["built"] else {}
        return out

    @staticmethod
    def _flesh_test_file(ch, c, s):
        from . import setup

        return setup.folder(c.package) / f"tests-{setup._key(ch)}.json"

    def _flesh_keep(self, ch, c, move: str, solver, also=None) -> None:
        """The skin a test pose ended with, for ``flesh_seen``. ``also``: more triangles to look at."""
        import numpy as np

        from .check import faults

        x = solver.points()
        if not np.isfinite(x).all():
            x = solver.rest
        path = self._flesh_test_file(ch, c, None).with_suffix(f".{move}.npz")
        np.savez_compressed(path, x=x.astype(np.float32), faces=solver.faces, bad=faults(solver.rest, solver.faces, x) if also is None else faults(solver.rest, solver.faces, x) | also)

    def flesh_seen(self, name: str, move: str):
        """((points, triangles), which triangles are wrong, (low, high) corner of what to look at) of the last run of a test
        pose, where the character stands; None before one."""
        import numpy as np

        from ..solvers.character import load_character

        c = self._flesh_character(name)
        try:
            with np.load(self._flesh_test_file(load_character(c), c, None).with_suffix(f".{move}.npz")) as d:
                x, faces, bad = d["x"] + np.asarray(c.position, np.float32), d["faces"], d["bad"]
        except (OSError, KeyError, ValueError):
            return None
        at = x[faces[bad]].reshape(-1, 3) if bad.any() else x
        mid, half = (at.min(0) + at.max(0)) / 2, np.maximum((at.max(0) - at.min(0)) / 2, 0.15)
        return (x, faces), bad, (mid - half, mid + half)

    def _flesh_results(self, ch, c, s) -> dict:
        """The test poses' findings that still hold for these settings."""
        try:
            d = json.loads(self._flesh_test_file(ch, c, s).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return d.get("moves", {}) if d.get("settings") == s.to_dict() else {}

    def flesh_setup(self, name: str, quality: str = "draft") -> dict[str, Any]:
        """Give a character simulated muscle, fat and skin: fits real bones and muscles inside its body, fills it with tissue
        and switches it on. Nothing to place by hand. ``quality``: draft (quick looks) or final. The first time takes a few
        minutes; it is kept beside the character's package. One undo step."""
        from ..solvers.character import load_character
        from . import setup
        from .model import TissueSettings

        if quality not in QUALITY:
            raise _err(f"quality is one of {', '.join(QUALITY)}")
        c = self._flesh_character(name)
        ch = load_character(c)
        why = setup.refusal(ch, c.package)
        if why:
            raise _err(f"{name} can't have simulated muscle and skin: {why}")
        on = c.tier == "tissue"
        flesh = {**(c.flesh if on else {}), **QUALITY[quality]}
        try:
            setup.prepare(ch, c.package, TissueSettings.of(flesh), _steps())
        except ValueError as e:  # not a body the rig can measure, or a bad setting
            raise _err(f"could not set up the flesh of {name}: {e}") from None
        if not on:  # what flesh_remove goes back to
            flesh["before"] = {"tier": c.tier, "activation": c.activation}
        with self._flesh_step():
            self._flesh_put(name, "tissue", flesh)
            if c.activation != "motion" and not c.muscles:  # nobody keyed a muscle: they flex with the motion by themselves
                self.set_param(name, "activation", "motion")
        return self.flesh_info(name)

    def flesh_set(self, name: str, sliders: dict | None = None, settings: dict | None = None) -> dict[str, Any]:
        """Change how a character's flesh feels: ``sliders`` 0..1 (flex, firmness, softness, skin, smooth) and/or solver
        ``settings`` by name (see flesh_info). One undo step."""
        from .model import TissueSettings

        c = self._flesh_character(name)
        if c.tier != "tissue":
            raise _err(f"set up the flesh of {name} first (flesh_setup)")
        new = dict(c.flesh)
        for k, t in (sliders or {}).items():
            if k not in SLIDERS:
                raise _err(f"no slider {k!r} (there are: {', '.join(SLIDERS)})")
            if not isinstance(t, (int, float)) or not 0 <= t <= 1:
                raise _err(f"slider {k} goes from 0 to 1")
            new[SLIDERS[k][1]] = slider_value(k, float(t))
        new.update(settings or {})
        try:
            TissueSettings.of(new)
        except (TypeError, ValueError) as e:
            raise _err(str(e)) from None
        self._flesh_put(name, "tissue", new)
        return self.flesh_info(name)

    def flesh_part(self, name: str, part: str, values: dict | None = None, both: bool = True) -> dict[str, Any]:
        """Settings of one muscle or breast, on top of the whole body's. ``values``: size, firmness and strength of a muscle;
        size, firmness, support and bounce of a breast (1 is as measured, support 0 is bare), and
        all but size of "Male genitals", where the mesh has them; None puts it back to usual.
        ``both``: the same part on the other side too. One undo step. Returns the part's settings, their limits and usual."""
        from . import parts

        c = self._flesh_character(name)
        if c.tier != "tissue":
            raise _err(f"set up the flesh of {name} first (flesh_setup)")
        own = {k: dict(v) for k, v in c.flesh.get("parts", {}).items()}
        for p in dict.fromkeys([part, parts.other_side(part)] if both else [part]):
            own[p] = {**own.get(p, {}), **values} if values is not None else {}
        try:
            own = parts.checked(own)
        except (TypeError, ValueError, AttributeError) as e:
            raise _err(str(e)) from None
        flesh = {k: v for k, v in c.flesh.items() if k != "parts"}
        self._flesh_put(name, "tissue", {**flesh, "parts": own} if own else flesh)
        return {"name": name, "part": part, "values": {**parts.usual(part), **own.get(part, {})}, "limits": parts.limits(part), "usual": parts.usual(part)}

    def flesh_test(self, name: str, moves: list | None = None, frames: int = 12) -> dict[str, Any]:
        """Play the test poses on a character's flesh (side, front, down, elbow, squat, or some of them) and measure them.
        Each says what it ``misses`` and how to fix it. Changes nothing in the scene."""
        from ..solvers.character import load_character
        from . import check, setup
        from .model import TissueSettings
        from .solver import TissueSolver

        c = self._flesh_character(name)
        if c.tier != "tissue":
            raise _err(f"set up the flesh of {name} first (flesh_setup)")
        unknown = [m for m in moves or [] if m not in check.MOVES]
        if unknown:
            raise _err(f"no test pose {unknown[0]!r} (there are: {', '.join(check.MOVES)})")
        if not 4 <= int(frames) <= 240:
            raise _err("frames is 4..240")
        ch, s = load_character(c), TissueSettings.of(c.flesh)
        got = self._flesh_results(ch, c, s)
        solver = TissueSolver(setup.prepare(ch, c.package, s, _steps()), ch, float(self.scene.settings.fps))
        moves = moves or list(check.MOVES)
        bones = check.BonesSeen(ch, c.package)
        try:
            for i, m in enumerate(moves):
                def say(k, n, i=i, m=m):
                    progress.report(i * n + k, len(moves) * n, f"{check.MOVES[m][0]}: {k} of {n}")

                try:
                    r: dict[str, Any] = check.run(solver, m, int(frames), say)
                except RuntimeError:  # out of range: a finding like any other, and the other poses still run
                    r = {"move": m, "misses": ["broke_down"]}
                also = None
                if "broke_down" not in r["misses"]:
                    x = solver.points()
                    r |= bones.judge(solver.goal, x)
                    r["misses"] += (more := [k for k in ("bone_out_mm", "bone_in_mm") if r[k] > check.MARKS[k]])
                    also = bones.near(x) if "bone_out_mm" in more else None
                self._flesh_keep(ch, c, m, solver, also)
                r["findings"] = [{"what": FIXES[k][0], "fix": FIXES[k][2], "settings": {q: _held(q, x * getattr(s, q)) for q, x in FIXES[k][1].items()}} for k in r["misses"]]
                got[m] = r
        finally:
            solver.close()
        path = self._flesh_test_file(ch, c, s)
        path.write_text(json.dumps({"settings": s.to_dict(), "moves": got}), encoding="utf-8")
        return {"name": name, "tests": got}

    def flesh_remove(self, name: str) -> dict[str, Any]:
        """Switch a character's simulated flesh off: it goes back to the skin it had before (it keeps its body, rig and keys;
        the fitted anatomy stays on disk). One undo step."""
        c = self._flesh_character(name)
        if c.tier == "tissue":
            was = {"tier": "hero", "activation": c.activation, **c.flesh.get("before", {})}
            with self._flesh_step():
                self._flesh_put(name, was["tier"], {})
                if c.activation != was["activation"]:
                    self.set_param(name, "activation", was["activation"])
        return self.flesh_info(name)
