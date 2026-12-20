# SPDX-License-Identifier: GPL-3.0-or-later
"""The character creator's engine commands (the Create area, MCP group ``char_body``) on grown skeletons (P2).

A character made here is grown from its genome (``splatchar.grown.creator``: sex, stature and heritable skeleton
traits): its whole skeleton is grown from the traits (``splatchar.grown.skeleton``) and the full anatomical body
(bones, muscles, organs, fat, joint limits) is built on it (``full_body.zanatomy_body(grown=...)``). Each final
edit writes a new version of the character's package (older versions are never touched) and points the scene's
character at it: one undo step, and undo goes back to the previous version. The genome travels in the package, so
the character is re-derived from its traits, never from a baked shape.

While a slider is dragged (``final=False``) nothing is written: the grown skeleton (a few ms) carries the rest skin
and the viewport shows that preview at once; the release builds the body for real.

Packages go to ``characters_dir()``: ORRUNFX_CHARACTER_DIR, else the user's app data folder.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

CREATE_READS = ("character_sliders", "character_presets", "character_tiers")
CREATE_EDITS = ("new_character", "set_character_sliders", "apply_character_preset", "set_character_outputs",
                "create_character_batch", "reroll_character", "promote_character", "publish_character",
                "drag_character_body", "sculpt_character_skin")  # fmt: skip
# a drag on the body moves the girth slider of the region under the pointer (P3, Black Desert style)
REGION_SLIDER = {"neckcircumference": "neck", "chestcircumference": "chest_girth", "waistcircumference": "waist",
                 "waistdepth": "belly", "buttockcircumference": "hip_girth", "thighcircumference": "thighs",
                 "calfcircumference": "calves", "bicepscircumferenceflexed": "upper_arms",
                 "forearmcircumferenceflexed": "forearms"}  # fmt: skip
SCULPT_RADIUS = 0.04  # default brush radius (m) of sculpt_character_skin
CREATE_COMMANDS = CREATE_READS + CREATE_EDITS
TIERS = ("hero", "background", "crowd", "far")
OUTPUTS = ("mesh", "surfels")


def characters_dir() -> Path:
    """Where grown characters' packages are written: ORRUNFX_CHARACTER_DIR, else the app data folder."""
    env = os.environ.get("ORRUNFX_CHARACTER_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "orrun-fx" / "characters"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "orrun-fx" / "characters"


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def build_package(name: str, genome, out_root: Path | None = None, note: str = "") -> str:
    """Grow the character from its genome, build its anatomical body and publish a new package version.
    Returns the version's root layer."""
    from splatchar.grown.creator import genome_measurements
    from splatchar.package import publish

    gb = genome.body(name=name)
    ch = gb.character
    ch.measurements.update(genome_measurements(genome))
    ch.measurements.update({"mass_kg": round(gb.mass["mass_kg"], 2), "fat_level_sd": round(gb.fat_level, 3)})
    root = Path(out_root) if out_root else characters_dir()
    return str(publish(ch, root, note=note or "grown character (creator)").path)


def preview_mesh(genome, position=(0.0, 0.0, 0.0)) -> dict:
    """The live preview (P3 analytic proxy, under 100 ms): the reference skin carried onto the genome's grown
    skeleton, each girth region moved to the genome's girths in one solve, plus the sculpt layer (no body build)."""
    from splatchar.full_body import mhr_neutral
    from splatchar.grown.tissue import grow_skin, sculpt_move

    from ..core.character_view import triangulate_faces

    _sk, body, _h = mhr_neutral()
    r = grow_skin(genome.sex, genome.stature, genome.traits, iterations=1, measured=False)
    pts = r.skin.points + sculpt_move(r.skin, genome.sculpt)[:, None] * r.skin.normals()
    pts = pts + np.asarray(position, np.float64)
    return {"points": pts.astype(np.float32), "triangles": triangulate_faces(body.face_counts, body.face_indices)}


class CreatorCommands:
    """Mixed into the Engine: the Create area's commands."""

    # -- helpers --------------------------------------------------------------------------------------------------
    def _creator_obj(self, name: str):
        for c in getattr(self.scene, "characters", []) or []:
            if c.name == name:
                return c
        raise _err(f"no character named {name!r} (make one with new_character)")

    def _genome(self, name: str, live: bool = True):
        """The character's genome: a live edit's while one is in progress (unless ``live`` is False), else its
        package's."""
        from splatchar.grown.creator import genome_from

        from ..solvers.character import load_character

        cur = getattr(self, "_creator_live", {}).get(name) if live else None
        if cur is not None:
            return cur
        g = genome_from(load_character(self._creator_obj(name)).measurements)
        if g is None:
            raise _err(f"{name!r} was not made in the creator (it has no genome); make one with new_character")
        return g

    def _creator_publish(self, name: str, genome, label: str) -> dict:
        path = build_package(name, genome)
        self._creator_live.pop(name, None)
        self.character_preview.pop(name, None)
        self.set_param(name, "package", path)
        self._creator_label(label)
        return path

    def _creator_label(self, label: str) -> None:
        """Name the last undo step for what the person did (not the package swap under it)."""
        if self._undo:
            self._undo[-1] = (f"{self.actor}: {label}" if self.actor else label, self._undo[-1][1])

    def _creator_state(self, name: str, genome=None) -> dict:
        from splatchar.grown.creator import describe

        g = genome if genome is not None else self._genome(name)
        c = self._creator_obj(name)
        return {"name": name, "package": c.package, "tier": c.tier, "output": c.output, "grown": True,
                "sex": g.sex, "height_cm": round(100.0 * g.skeleton().stature, 2), "sliders": describe(g)}

    @property
    def _creator_live(self) -> dict:
        d = self.__dict__.get("_creator_live_d")
        if d is None:
            d = self.__dict__["_creator_live_d"] = {}
        return d

    @property
    def character_preview(self) -> dict:
        """name -> live preview mesh while a slider is dragged (read by core.character_view)."""
        d = self.__dict__.get("_character_preview_d")
        if d is None:
            d = self.__dict__["_character_preview_d"] = {}
        return d

    # -- reads ----------------------------------------------------------------------------------------------------
    def character_sliders(self, name: str) -> dict[str, Any]:
        """The Create area's sliders for a character made in the creator: id, label, panel (body or face), range
        and value in population SDs (0 = the average of its sex), the measure in cm; plus its sex, height, tier
        and output. A character imported from a package (no genome) has no sliders."""
        try:
            return self._creator_state(name)
        except Exception as e:  # noqa: BLE001 - a package without a genome
            if "no genome" in str(e):
                c = self._creator_obj(name)
                return {"name": name, "package": c.package, "tier": c.tier, "output": c.output, "grown": False,
                        "sliders": [], "note": str(e)}
            raise

    def character_presets(self) -> dict[str, Any]:
        """Body and face presets (id, label, panel, slider values in SDs)."""
        from splatchar.grown.creator import presets

        return {"presets": presets()}

    def character_tiers(self, name: str = "") -> dict[str, Any]:
        """What each tier makes (mesh detail, surfels, skin binding, flesh sim) and the character's tier."""
        from splatchar.create.tiers import describe_tiers

        out: dict[str, Any] = {"tiers": describe_tiers()}
        if name:
            out["character"] = {"name": name, "tier": self._creator_obj(name).tier}
        return out

    # -- edits ----------------------------------------------------------------------------------------------------
    def new_character(self, name: str, tier: str = "hero", preset: str = "", seed: int = -1, sex: float = 0.5,
                      output: str = "mesh", position: list | None = None) -> dict[str, Any]:
        """Make a character grown from anatomy: sex 0 (female) .. 1 (male); seed >= 0 draws a person from the
        population (stature and every skeleton trait), else the default body of that sex (``default_genome``: a woman
        has the reference build, a man the survey average); preset (a body preset id) shapes it. Its whole skeleton
        is grown from those traits and its anatomical body built on it (about 2 s). One undo step."""
        from splatchar.grown.creator import apply_preset, default_genome, random_genome

        if tier not in TIERS:
            raise _err(f"tier must be one of {TIERS}")
        if output not in OUTPUTS:
            raise _err(f"output must be one of {OUTPUTS}")
        if name in self.scene.object_names():
            raise _err(f"object {name!r} already exists")
        s = float(np.clip(sex, 0.0, 1.0))
        g = random_genome(seed, s) if seed >= 0 else default_genome(s)
        if preset:
            try:
                g = apply_preset(g, preset)["genome"]
            except ValueError as e:
                raise _err(str(e)) from None
        path = build_package(name, g)
        self.create_object("character", name, package=path, tier=tier, output=output,
                           position=list(position or [0.0, 0.0, 0.0]))
        self._creator_label(f"new character {name}")
        return self._creator_state(name, g)

    def set_character_sliders(self, name: str, values: dict, final: bool = True) -> dict[str, Any]:
        """Move sliders ({id: SDs}; body, physique (muscle, body fat, girths) and face); the rest hold (height scales the body as the population does; torso and leg
        length change height). final=False is a live move while dragging: the viewport shows the grown skeleton's
        preview at once and nothing is written; final=True builds and publishes the body (one undo step)."""
        from splatchar.grown.creator import solve

        try:
            r = solve(self._genome(name), {str(k): float(v) for k, v in dict(values).items()})
        except ValueError as e:
            raise _err(str(e)) from None
        g = r["genome"]
        if not final:
            self._creator_live[name] = g
            self.character_preview[name] = preview_mesh(g, self._creator_obj(name).position)
            return {**self._creator_state(name, g), "error": r["error"], "live": True}
        self._creator_publish(name, g, f"shape {name}")
        return {**self._creator_state(name, g), "error": r["error"]}

    def _skin_point(self, name: str, point, live: bool = True) -> tuple[Any, Any, int, np.ndarray]:
        """The genome, its proxy skin, the skin point nearest ``point`` (world) and every point's distance to it."""
        from splatchar.grown.tissue import grow_skin

        g = self._genome(name, live)
        r = grow_skin(g.sex, g.stature, g.traits, iterations=1, measured=False)
        p = np.asarray(point, np.float64).reshape(3) - np.asarray(self._creator_obj(name).position, np.float64)
        d = np.linalg.norm(r.skin.points - p, axis=1)
        return g, r, int(d.argmin()), d

    def drag_character_body(self, name: str, point: list, amount: float, final: bool = True) -> dict[str, Any]:
        """Drag on the body (Black Desert style): the girth region under ``point`` (world, on or near the skin)
        grows by ``amount`` SDs; its slider moves and every other slider holds. Belly, waist, hips and thighs are
        fat depots, so they gain fat first; neck, arms and calves gain muscle. final=False is a live drag (no
        undo step); final=True builds and publishes (one undo step)."""
        from splatchar.grown.creator import read
        from splatchar.grown.tissue import GIRTHS

        _g, r, i, d = self._skin_point(name, point, live=False)
        if d[i] > 0.05:
            raise _err(f"no skin within 5 cm of {list(point)} (nearest {d[i]:.3f} m)")
        w = np.array([r.regions[k][i] for k in GIRTHS])
        if w.max() < 0.2:
            raise _err("that part of the body (head, hands, feet) has no physique slider; use the Body or Face sliders")
        region = GIRTHS[int(w.argmax())]
        sid = REGION_SLIDER[region]
        # amount is measured from the committed shape (a live drag sends its running total, not steps)
        self._creator_live.pop(name, None)
        out = self.set_character_sliders(name, {sid: read(self._genome(name, live=False))[sid] + float(amount)}, final)
        if final:
            self._creator_label(f"drag {sid} on {name}")
        return {**out, "region": region, "slider": sid}

    def sculpt_character_skin(self, name: str, point: list, amount: float, radius: float = SCULPT_RADIUS) -> dict[str, Any]:
        """The small skin-sculpt layer (L2): push the skin out (amount > 0, m) or in round ``point`` (world), with a
        smooth falloff over ``radius``. Offsets are clamped to +-8 mm, kept in rest-skin coordinates (they survive
        trait changes) and never inherited. One undo step."""
        from dataclasses import replace

        from splatchar.grown.tissue import SCULPT_LIMIT

        if not 0.005 <= float(radius) <= 0.3:
            raise _err("radius must be 0.005..0.3 m")
        g, _r, i, d = self._skin_point(name, point)
        if d[i] > 0.05:
            raise _err(f"no skin within 5 cm of {list(point)} (nearest {d[i]:.3f} m)")
        t = np.clip(1.0 - d / float(radius), 0.0, 1.0)
        w = t * t * (3 - 2 * t)
        sc = dict(g.sculpt)
        for k in np.nonzero(w > 0)[0]:
            v = float(np.clip(sc.get(int(k), 0.0) + float(amount) * w[k], -SCULPT_LIMIT, SCULPT_LIMIT))
            if v:
                sc[int(k)] = v
            else:
                sc.pop(int(k), None)
        g = replace(g, sculpt=sc)
        self._creator_publish(name, g, f"sculpt skin on {name}")
        return {**self._creator_state(name, g), "points": int((w > 0).sum()),
                "max_offset_mm": round(1000 * max((abs(v) for v in sc.values()), default=0.0), 2)}

    def apply_character_preset(self, name: str, preset: str, amount: float = 1.0) -> dict[str, Any]:
        """Apply a body or face preset (amount 0..1 blends from the current shape). One undo step."""
        from splatchar.grown.creator import apply_preset

        try:
            r = apply_preset(self._genome(name), preset, amount)
        except ValueError as e:
            raise _err(str(e)) from None
        self._creator_publish(name, r["genome"], f"preset {preset} on {name}")
        return {**self._creator_state(name, r["genome"]), "error": r["error"]}

    def set_character_outputs(self, name: str, output: str = "", tier: str = "") -> dict[str, Any]:
        """The character's final look (output: mesh or surfels) and/or its tier (hero, background, crowd, far).
        One undo step."""
        if output and output not in OUTPUTS:
            raise _err(f"output must be one of {OUTPUTS}")
        if tier and tier not in TIERS:
            raise _err(f"tier must be one of {TIERS}")
        if not (output or tier):
            raise _err("give output and/or tier")
        self._creator_obj(name)
        if output:
            self.set_param(name, "output", output)
        if tier:
            self.set_param(name, "tier", tier)
        c = self._creator_obj(name)
        if output and tier and len(self._undo) > 1:  # both in one step
            self._undo.pop()
        return {"name": name, "output": c.output, "tier": c.tier}

    def reroll_character(self, name: str, seed: int = -1) -> dict[str, Any]:
        """Draw a new person of the same sex from the population (seed < 0: the next seed). One undo step."""
        from splatchar.grown.creator import random_genome

        g0 = self._genome(name)
        if seed < 0:
            seed = int(self.__dict__.get("_creator_seed", 0)) + 1
        self.__dict__["_creator_seed"] = seed
        g = random_genome(seed, g0.sex)
        self._creator_publish(name, g, f"reroll {name}")
        return {**self._creator_state(name, g), "seed": seed}

    def promote_character(self, name: str, tier: str = "hero") -> dict[str, Any]:
        """Set a character's tier (a background character promoted to hero). One undo step."""
        if tier not in TIERS:
            raise _err(f"tier must be one of {TIERS}")
        c = self._creator_obj(name)
        self.set_param(name, "tier", tier)
        return {"name": name, "tier": tier, "package": c.package}

    def publish_character(self, name: str, path: str = "") -> dict[str, Any]:
        """Write the character's current version as a package under ``path`` (a folder; empty = the characters
        folder) for other scenes and tools. The scene is unchanged."""
        g = self._genome(name)
        out = build_package(name, g, Path(path) if path else None, note="published from the creator")
        return {"name": name, "package": out}

    def create_character_batch(self, count: int = 4, prefix: str = "background", seed: int = 0,
                               tier: str = "background", sex: float = -1.0, spacing: float = 0.8,
                               ranges: dict | None = None) -> dict[str, Any]:
        """Make ``count`` background characters drawn from the population (seed + i each; sex -1 = either), in a
        row ``spacing`` m apart. ``ranges`` ({slider: [low, high]} in SDs) keeps each drawn person inside them (a
        slider outside its range is moved to the nearest end, the rest held). One undo step."""
        from splatchar.grown.creator import SLIDERS, random_genome, read, solve

        if not 1 <= int(count) <= 32:
            raise _err("count must be 1..32")
        if tier not in TIERS:
            raise _err(f"tier must be one of {TIERS}")
        ranges = {str(k): sorted(float(x) for x in v) for k, v in dict(ranges or {}).items()}
        unknown = set(ranges) - {s[0] for s in SLIDERS}
        if unknown:
            raise _err(f"unknown sliders {sorted(unknown)} in ranges; sliders: {[s[0] for s in SLIDERS]}")
        taken = set(self.scene.object_names())
        before = len(self._undo)
        summaries = []
        for i in range(int(count)):
            n = 1
            while f"{prefix}{n}" in taken:
                n += 1
            name = f"{prefix}{n}"
            taken.add(name)
            g = random_genome(int(seed) + i, None if sex < 0 else float(sex))
            now = read(g)
            fix = {k: float(np.clip(now[k], lo, hi)) for k, (lo, hi) in ranges.items() if not lo <= now[k] <= hi}
            if fix:
                g = solve(g, fix)["genome"]
            path = build_package(name, g)
            self.create_object("character", name, package=path, tier=tier, position=[spacing * i, 0.0, 0.0])
            summaries.append({"name": name, "seed": int(seed) + i, "sex": g.sex,
                              "height_cm": round(100.0 * g.skeleton().stature, 1)})
        if len(self._undo) > before:  # one step for the whole batch
            first = self._undo[before]
            del self._undo[before + 1:]
            self._undo[before] = first
            self._creator_label(f"batch of {count} characters")
        return {"summaries": summaries}


__all__ = ["CREATE_COMMANDS", "CREATE_EDITS", "CREATE_READS", "CreatorCommands", "build_package", "characters_dir",
           "preview_mesh"]
