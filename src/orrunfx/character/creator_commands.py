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
from typing import TYPE_CHECKING, Any

import numpy as np

from ..folders import app_dir
from .skin_commands import SKIN_EDITS, SKIN_READS, SkinCommands

CREATE_READS = ("character_sliders", "character_presets", "character_tiers", *SKIN_READS)
CREATE_EDITS = ("new_character", "set_character_sliders", "apply_character_preset", "set_character_outputs",
                "create_character_batch", "reroll_character", "promote_character", "publish_character",
                "import_body", *SKIN_EDITS)  # fmt: skip
CREATE_COMMANDS = CREATE_READS + CREATE_EDITS
TIERS = ("hero", "background", "crowd", "far")
OUTPUTS = ("mesh", "surfels")


def characters_dir() -> Path:
    """Where grown characters' packages are written: ORRUNFX_CHARACTER_DIR, else the app data folder."""
    env = os.environ.get("ORRUNFX_CHARACTER_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return app_dir(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "characters"
    return app_dir(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "characters"


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def build_package(name: str, genome, out_root: Path | None = None, note: str = "") -> str:
    """Grow the character from its genome, build its anatomical body and publish a new package version.
    Returns the version's root layer."""
    from splatchar.full_body import zanatomy_body
    from splatchar.grown.creator import genome_measurements
    from splatchar.package import publish

    ch = zanatomy_body(name=name, grown=genome.skeleton())
    ch.measurements.update(genome_measurements(genome))
    root = Path(out_root) if out_root else characters_dir()
    return str(publish(ch, root, note=note or "grown character (creator)").path)


def preview_mesh(genome, position=(0.0, 0.0, 0.0)) -> dict:
    """The live preview: the reference rest skin carried onto the genome's grown skeleton (no body build)."""
    from splatchar.full_body import grown_skin, mhr_neutral

    from ..core.character_view import triangulate_faces

    _sk, body, _h = mhr_neutral()
    pts = grown_skin(genome.skeleton(), body).points + np.asarray(position, np.float64)
    return {"points": pts.astype(np.float32), "triangles": triangulate_faces(body.face_counts, body.face_indices)}


class CreatorCommands(SkinCommands):
    """Mixed into the Engine: the Create area's commands."""

    if TYPE_CHECKING:  # what the Engine supplies (core/commands.py)
        scene: Any
        _undo: list
        actor: str

        def set_param(self, *args: Any, **kwargs: Any) -> Any: ...
        def create_object(self, *args: Any, **kwargs: Any) -> Any: ...

    # -- helpers --------------------------------------------------------------------------------------------------
    def _creator_obj(self, name: str):
        for c in getattr(self.scene, "characters", []) or []:
            if c.name == name:
                return c
        raise _err(f"no character named {name!r} (make one with new_character)")

    def _genome(self, name: str):
        """The character's genome: a live edit's while one is in progress, else its package's."""
        from splatchar.grown.creator import genome_from

        from ..solvers.character import load_character

        live = getattr(self, "_creator_live", {}).get(name)
        if live is not None:
            return live
        g = genome_from(load_character(self._creator_obj(name)).measurements)
        if g is None:
            raise _err(f"{name!r} was not made in the creator (it has no genome); make one with new_character")
        return g

    def _creator_publish(self, name: str, genome, label: str) -> str:
        from .skin_look import write

        path, skin = build_package(name, genome), self._package_skin(name)
        if skin is not None:  # a published character brought its skin beside its package
            write(path, skin)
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
                      output: str = "mesh", position: list | None = None, people: Any = "human",
                      age: float = 30.0) -> dict[str, Any]:  # fmt: skip
        """Make a character grown from anatomy: sex 0 (female) .. 1 (male); seed >= 0 draws a person from the
        population (stature and every skeleton trait), else the average body of that sex; preset (a body preset
        id) shapes it. Its whole skeleton is grown from those traits and its anatomical body built on it
        (about 2 s). people (an id of list_peoples, or up to three with weights: {"elf": 1, "human": 2}) gives it skin,
        marks, eyes and hair as nodes, drawn with the same seed (else the people's average), and its body's shape where
        a people has one; "" adds no skin. One undo step."""
        from splatchar.grown.creator import Genome, apply_preset, random_genome, solve

        if tier not in TIERS:
            raise _err(f"tier must be one of {TIERS}")
        if output not in OUTPUTS:
            raise _err(f"output must be one of {OUTPUTS}")
        if name in self.scene.object_names():
            raise _err(f"object {name!r} already exists")
        s = float(np.clip(sex, 0.0, 1.0))
        g = random_genome(seed, s) if seed >= 0 else Genome(s)
        if preset:
            try:
                g = apply_preset(g, preset)["genome"]
            except ValueError as e:
                raise _err(str(e)) from None
        before = self._undo[-1] if self._undo else None
        self._drop_left([name])
        who = self._draw(people, seed, age)
        if who and who["shape"]:
            g = solve(g, who["shape"])["genome"]
        path = build_package(name, g)
        self.create_object("character", name, package=path, tier=tier, output=output,
                           position=list(position or [0.0, 0.0, 0.0]))
        if who:
            self._dress(name, people, max(seed, 0), 1.0 if seed >= 0 else 0.0, float(age))
        self._one_step(before, f"new character {name}")
        return self._creator_state(name, g)

    def import_body(self, path: str, name: str = "", height_m: float = 0.0, up: str = "auto", tier: str = "background",
                    position: list | None = None, look: bool = True, skin_mm: float = 0.0, bump: float = 1.0,
                    micro_bump: float = 1.0, skin_roughness: float = 0.0) -> dict[str, Any]:  # fmt: skip
        """Make a posable character from a finished body mesh (OBJ, glTF/GLB, USD, FBX or Alembic); a
        skeleton in the file is left out. Its shape is kept exactly as it is; our skeleton, joint limits, bones and muscles are placed from the body's own shape
        and its skin gets weights, fingers included. The body must stand in an A-pose or T-pose with open hands,
        fingers apart, and hands and arms clear of the body. height_m: the person's height in metres (0: the file's own
        size, in m, cm or mm). up: z, y or auto. The result says how closely our body fitted (fit_p90_mm,
        hand_fit_p90_mm). look also brings the file's textures and materials: skin becomes our skin, eyes, teeth and
        clothes keep their maps, see-through parts (cornea, lashes, hair cards) are left out and named under "look".
        skin_mm: 0 stores each part of the skin as finely as its own pictures (down to 0.125 mm, about a 4K face); 0.3 to 4 sets
        one size for all of it. bump: times the strength of the file's bump. micro_bump: the same for the small bump
        Character Creator tiles over the skin, read from the .json it writes beside an FBX. skin_roughness: added to
        the skin's roughness, -1 to 1. An FBX's face shapes (Character Creator's, or any with the ARKit names) come along, so the
        body can blink, look and talk; "face" says how many of our 52 were found and what is missing. About 20 s, and
        some minutes more for the textures. One undo step."""
        from splatchar.bodyrig import NotABody

        from .body_look import SKIN_MM_RANGE
        from .import_body import import_package

        if tier not in TIERS:
            raise _err(f"tier must be one of {TIERS}")
        name = name or Path(path).stem
        if name in self.scene.object_names():
            raise _err(f"object {name!r} already exists")
        lo, hi = SKIN_MM_RANGE
        if skin_mm and not lo <= skin_mm <= hi:
            raise _err(f"skin_mm must be {lo} to {hi}, or 0")
        if not (0 <= bump <= 10 and 0 <= micro_bump <= 10 and -1 <= skin_roughness <= 1):
            raise _err("bump and micro_bump must be 0 to 10, skin_roughness -1 to 1")
        try:
            package, report = import_package(path, name, characters_dir(), up, float(height_m), bool(look),
                                             float(skin_mm), float(bump), float(micro_bump), float(skin_roughness))
        except NotABody as e:
            raise _err(f"{Path(path).name}: {e}") from None
        except (ValueError, OSError) as e:
            raise _err(f"{Path(path).name}: {e}") from None
        self.create_object("character", name, package=package, tier=tier, output="mesh",
                           position=list(position or [0.0, 0.0, 0.0]))  # fmt: skip
        self._creator_label(f"import body {name}")
        return {"name": name, "package": package, **report}

    def set_character_sliders(self, name: str, values: dict, final: bool = True) -> dict[str, Any]:
        """Move sliders ({id: SDs}); the rest hold (height scales the body as the population does; torso and leg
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
        folder) for other scenes and tools, its skin with it. The scene is unchanged."""
        from .skin_look import write

        g = self._genome(name)
        on = self._worn(name)[2]
        skin = on.skin if on is not None else self._package_skin(name)
        out = build_package(name, g, Path(path) if path else None, note="published from the creator")
        if skin is not None:
            write(out, skin)
        return {"name": name, "package": out,
                **({"note": "masks on its skin nodes belong to this scene and are not in the package"} if skin is not None and skin.masked else {})}  # fmt: skip

    def create_character_batch(self, count: int = 4, prefix: str = "background", seed: int = 0,
                               tier: str = "background", sex: float = -1.0, spacing: float = 0.8,
                               ranges: dict | None = None, people: Any = "human") -> dict[str, Any]:
        """Make ``count`` background characters drawn from the population (seed + i each; sex -1 = either), in a
        row ``spacing`` m apart. ``ranges`` ({slider: [low, high]} in SDs) keeps each drawn person inside them (a
        slider outside its range is moved to the nearest end, the rest held). ``people`` (see new_character) dresses them all
        from one set of skin nodes, each as another person; "" adds no skin. One undo step."""
        from splatchar.grown.creator import SLIDERS, random_genome, read, solve

        from . import peoples as PE
        from .skin_commands import mix_of
        from .skin_nodes import own_seed

        if not 1 <= int(count) <= 32:
            raise _err("count must be 1..32")
        if tier not in TIERS:
            raise _err(f"tier must be one of {TIERS}")
        ranges = {str(k): sorted(float(x) for x in v) for k, v in dict(ranges or {}).items()}
        unknown = set(ranges) - {s[0] for s in SLIDERS}
        if unknown:
            raise _err(f"unknown sliders {sorted(unknown)} in ranges; sliders: {[s[0] for s in SLIDERS]}")
        mix = mix_of(people) if self._draw(people, int(seed), 30.0) else []
        taken = set(self.scene.object_names())
        before = self._undo[-1] if self._undo else None
        summaries = []
        for i in range(int(count)):
            n = 1
            while f"{prefix}{n}" in taken:
                n += 1
            name = f"{prefix}{n}"
            taken.add(name)
            g = random_genome(int(seed) + i, None if sex < 0 else float(sex))
            shape = PE.draw_mix(mix, own_seed(int(seed), name))["shape"] if mix else {}
            if shape:
                g = solve(g, shape)["genome"]
            now = read(g)
            fix = {k: float(np.clip(now[k], lo, hi)) for k, (lo, hi) in ranges.items() if not lo <= now[k] <= hi}
            if fix:
                g = solve(g, fix)["genome"]
            path = build_package(name, g)
            self.create_object("character", name, package=path, tier=tier, position=[spacing * i, 0.0, 0.0])
            summaries.append({"name": name, "seed": int(seed) + i, "sex": g.sex,
                              "height_cm": round(100.0 * g.skeleton().stature, 1)})
        self._drop_left([str(s["name"]) for s in summaries])
        if mix:
            self._crowd_skin([str(s["name"]) for s in summaries], mix, int(seed), prefix)
        self._one_step(before, f"batch of {count} characters")
        return {"summaries": summaries}


__all__ = ["CREATE_COMMANDS", "CREATE_EDITS", "CREATE_READS", "CreatorCommands", "build_package", "characters_dir",
           "preview_mesh"]
