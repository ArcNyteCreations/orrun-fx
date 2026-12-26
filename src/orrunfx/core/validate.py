# SPDX-License-Identifier: GPL-3.0-or-later
"""Input checks shared by the command API and scene loading.

Everything that reaches the engine from outside (an MCP agent, a scene file,
the UI) passes through here, so bad input becomes a clear ValueError instead
of a crash, a NaN or a scene that cannot be saved. The fuzz tests in
tests/fuzz hammer these functions.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import fields
from typing import Any

from . import params as P

SOLVERS = ("rigid", "fluid", "cloth", "anim", "gas", "character", "metal", "hair", "field", "weather", "force")
CHARACTER_TIERS = ("hero", "background", "crowd", "far", "tissue")  # splatchar FleshSettings.preset levels; tissue = orrunfx.flesh
CLOTH_BACKENDS = ("auto", "vbd", "zozo", "nedo")
COUPLING_MODES = ("one_way", "lagged", "strong", "field")
MAX_NAME = 128
MAX_SEED = 2**32 - 1
MAX_STEP_FRAMES = 100_000
# Fluid particle budget per scene: tens of millions fit a 24 GB RTX 4090.
MAX_PARTICLES = int(os.environ.get("ORRUNFX_MAX_PARTICLES", 50_000_000))
_DEVICE = re.compile(r"^(cpu|cuda(:\d{1,2})?)$")


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_choice(value: Any, options, what: str) -> Any:
    if not isinstance(value, str) or value not in options:
        raise ValueError(f"unknown {what} {value!r}; choose from {sorted(options)}")
    return value


def check_number(value: Any, what: str, lo: float, hi: float) -> float:
    if not is_number(value) or not lo <= value <= hi:
        raise ValueError(f"{what} must be a number from {lo:g} to {hi:g}, got {value!r}")
    return value


def check_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"a name must be non-empty text, got {name!r}")
    if len(name) > MAX_NAME:
        raise ValueError(f"a name can be at most {MAX_NAME} characters")
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ValueError("a name cannot contain control characters")
    return name


def check_int(value: Any, what: str, lo: int, hi: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
        raise ValueError(f"{what} must be a whole number from {lo} to {hi}, got {value!r}")
    return value


def check_device(device: Any) -> str | None:
    if device is None:
        return None
    if not isinstance(device, str) or not _DEVICE.match(device):
        raise ValueError(f"device must be 'cpu', 'cuda', 'cuda:N' or null, got {device!r}")
    return device


def check_vec(value: Any, what: str, n: int = 3) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != n or not all(is_number(v) for v in value):
        raise ValueError(f"{what} needs {n} finite numbers, got {value!r}")
    return tuple(float(v) for v in value)


def check_box(lo: Any, hi: Any, what: str) -> None:
    P.validate("fluid_block", "lo", lo)
    P.validate("fluid_block", "hi", hi)
    if any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise ValueError(f"{what}: hi {list(hi)} must be above lo {list(lo)} on every axis")


def check_object_params(kind: str, values: dict) -> None:
    allowed = P.SPECS[kind]
    for k, v in values.items():
        if k not in allowed:
            raise ValueError(f"{kind} has no parameter {k!r}; valid: {sorted(allowed)}")
        P.validate(kind, k, v)


def _on_off(v) -> str:
    if not isinstance(v, bool):
        raise ValueError(f"asleep must be true or false, got {v!r}")
    return "on" if v else "off"


def particle_estimate(fluid) -> int:
    """Particles a fluid block will be filled with (same lattice as the SPH solver)."""
    n = 1
    for a, b in zip(fluid.lo, fluid.hi, strict=True):
        n *= max(0, math.floor((b - a - fluid.spacing) / fluid.spacing + 1e-9) + 1)
    return n




def check_engine_settings(values: dict) -> None:
    """The settings among ``values`` that are on or off, or name an engine (every on/off one, so a new one is checked
    too)."""
    from ..scene.scene import Settings

    for f in fields(Settings):
        if isinstance(f.default, bool) and f.name in values and not isinstance(values[f.name], bool):
            raise ValueError(f"{f.name} is true or false")


def validate_scene(scene, known: set | None = None) -> None:
    """Raise ValueError if anything in the scene is out of limits or malformed.

    ``known`` caches objects already checked (by their values), so revalidating a
    10k-object scene after one edit only checks the object that changed."""
    from ..scene.scene import FluidBlock, RigidBox

    s = scene.settings
    P.validate("settings", "fps", s.fps)
    for k in ("gravity", "rigid_substeps", "rigid_iterations"):
        P.validate("settings", k, getattr(s, k))
    check_int(s.seed, "seed", 0, MAX_SEED)
    check_device(s.device)
    check_choice(s.cloth_backend, CLOTH_BACKENDS, "cloth backend")
    check_engine_settings({f.name: getattr(s, f.name) for f in fields(s)})
    if getattr(scene, "render", None) is not None:
        from .render_commands import check_render_settings

        check_render_settings(scene.render)
    if getattr(scene, "lighting", None) is not None:
        from .lighting_commands import check_lighting

        check_lighting(scene.lighting)
    if getattr(scene, "matches", None):
        from ..character.match.points import check_matches

        check_matches(scene.matches)
    if getattr(scene, "outfits", None):
        from ..cloth.worn import check_outfits

        check_outfits(scene)
    if getattr(scene, "body_guides", None):
        from ..cloth.worn import check_guides

        check_guides(scene)
    if scene.tank is not None:
        check_box(scene.tank.lo, scene.tank.hi, "tank")
    seen: set[str] = set()
    for objs, cls, kind in ((scene.rigid_boxes, RigidBox, "rigid_box"), (scene.fluids, FluidBlock, "fluid_block")):
        for o in objs:
            if not isinstance(o, cls):
                raise ValueError(f"{kind} entry is not a {cls.__name__}")
            if not isinstance(o.name, str):
                check_name(o.name)  # raises
            if o.name in seen:
                raise ValueError(f"object {o.name!r} appears twice")
            seen.add(o.name)
            key = None
            if known is not None:
                key = (cls, *vars(o).values())
                try:
                    if key in known:
                        continue
                except TypeError:  # unhashable junk inside: check it the slow way
                    key = None
            check_name(o.name)
            if kind == "fluid_block":  # poured rows from a file: (t, x, y, z, mass) numbers each, or none
                rows = getattr(o, "emit", ())
                if not isinstance(rows, (list, tuple)) or any(
                        not isinstance(r, (list, tuple)) or len(r) != 5
                        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                                   for v in r) for r in rows):
                    raise ValueError(f"fluid {o.name!r}: emit must be a list of [t, x, y, z, mass] rows")
            spec = "fluid_emitter" if getattr(o, "emit", ()) else kind  # poured liquid has its own limits
            vals = {f.name: getattr(o, f.name) for f in fields(o) if f.name in P.SPECS[spec]}
            if "asleep" in vals:
                vals["asleep"] = _on_off(o.asleep)
            check_object_params(spec, vals)
            check_choice(o.solver, SOLVERS, "solver")
            if kind == "fluid_block":
                check_box(o.lo, o.hi, f"fluid {o.name!r}")
                if getattr(o, "material", "none") not in ("", "none") and o.temperature > 0:
                    from ..destruction.materials import structural

                    melt = structural(o.material).melting_point
                    if o.temperature < melt:
                        raise ValueError(f"fluid {o.name!r} starts at {o.temperature:g} K, below {o.material}'s "
                                         f"melting point ({melt:g} K): it would be solid, not liquid")
                # poured liquid: about its mass over one particle's (a particle holds ~ density x spacing^3)
                emit = getattr(o, "emit", ())
                if not isinstance(emit, (list, tuple)):
                    raise ValueError(f"fluid {o.name!r}: emit must be a list of rows (time, x, y, z, mass)")
                for r in emit:
                    check_vec(r, f"fluid {o.name!r} emit row", 5)
                    check_number(r[4], f"fluid {o.name!r} emit mass", 0.0, 1e9)
                poured = sum(r[4] for r in emit) / (o.density * o.spacing ** 3)
                n = particle_estimate(o) + math.ceil(poured)
                if n > MAX_PARTICLES:
                    raise ValueError(f"fluid {o.name!r} would have ~{n:,} particles; the limit is {MAX_PARTICLES:,}"
                                     " (raise spacing or shrink the block)")
            if key is not None:
                if len(known) > 200_000:
                    known.clear()
                known.add(key)
    for b in getattr(scene, "breakables", []):
        check_name(b.name)
        if b.name in seen:
            raise ValueError(f"object {b.name!r} appears twice")
        seen.add(b.name)
        check_choice(b.solver, SOLVERS, "solver")
        _check_finite(b, f"breakable {b.name!r}")
        vals = {f.name: getattr(b, f.name) for f in fields(b) if f.name in P.SPECS["breakable"]}
        vals["density"] = vals["density"] or 0.0
        vals["glue"] = "on" if vals["glue"] else "off"
        vals["anchored"] = "on" if vals["anchored"] else "off"
        vals["asleep"] = _on_off(b.asleep)
        for k in ("impact", "grain"):
            if vals[k] is None:
                vals.pop(k)
        check_object_params("breakable", vals)
        from ..destruction.build import check as check_breakable

        check_breakable(b)
    for m in getattr(scene, "metal_sheets", []):
        check_name(m.name)
        if m.name in seen:
            raise ValueError(f"object {m.name!r} appears twice")
        seen.add(m.name)
        check_choice(m.solver, ("metal",), "solver")
        _check_finite(m, f"metal sheet {m.name!r}")
        from ..solvers.metal_shell import check_sheet

        check_sheet(m)
    if getattr(scene, "mpm_bodies", None):
        from ..solvers.mpm import check_scene as check_mpm

        check_mpm(scene)
    if getattr(scene, "liquid_bodies", None):
        from ..solvers.liquid import check_scene as check_liquid

        check_liquid(scene)
    if getattr(scene, "weathers", None):
        from ..weather.scene import check_scene as check_weather

        check_weather(scene, seen)
    if getattr(scene, "forces", None):
        from ..coupling.forces import check_scene as check_forces

        check_forces(scene, seen)
    for kind, objs in (("garment", scene.garments), ("strap", scene.straps), ("hardware", scene.hardware),
                       ("animated_box", scene.animated_boxes),
                       ("mesh_collider", getattr(scene, "mesh_colliders", [])),
                       ("field_collider", getattr(scene, "field_colliders", [])),
                       ("character", getattr(scene, "characters", [])), ("hair", getattr(scene, "hair", []))):
        for o in objs:
            check_name(o.name)
            if o.name in seen:
                raise ValueError(f"object {o.name!r} appears twice")
            seen.add(o.name)
            check_choice(o.solver, SOLVERS, "solver")
            _check_finite(o, f"{kind} {o.name!r}")
            if kind == "character":
                check_character(o)
    _check_gas(scene, seen)
    for a in scene.attachments:
        if a.object not in seen or (a.target != "world" and a.target not in seen):
            raise ValueError(f"attachment {a.object!r} → {a.target!r} points at a missing object")
        _check_finite(a, f"attachment of {a.object!r}")
    rigid_parts = {o.name for o in scene.rigid_boxes} | {b.name for b in getattr(scene, "breakables", [])}
    joint_names = set()
    for j in getattr(scene, "joints", []):
        check_name(j.name)
        if j.name in joint_names:
            raise ValueError(f"joint {j.name!r} appears twice")
        joint_names.add(j.name)
        _check_finite(j, f"joint {j.name!r}")
        for end in (j.a, j.b):
            if end != "world" and end.split("/")[0] not in rigid_parts:
                raise ValueError(f"joint {j.name!r}: no rigid box or breakable named {end.split('/')[0]!r}")
        from ..destruction.joints import check as check_joint

        check_joint(j)
    for r in scene.coupling:
        if not isinstance(r, dict) or set(r) != {"source", "target", "mode"}:
            raise ValueError(f"a coupling rule is {{source, target, mode}}, got {r!r}")
        check_choice(r["source"], SOLVERS, "solver")
        check_choice(r["target"], SOLVERS, "solver")
        check_choice(r["mode"], COUPLING_MODES, "coupling mode")
        if r["source"] == r["target"]:
            raise ValueError("a solver cannot be coupled to itself")
        if r["source"] == "field" and (r["target"] not in ("fluid", "gas", "cloth") or r["mode"] != "one_way"):
            raise ValueError("field colliders push fluid, gas and cloth, one way")
    frames = set()
    for m in scene.markers:
        if not isinstance(m, dict) or set(m) != {"frame", "name", "note"}:
            raise ValueError(f"a marker is {{frame, name, note}}, got {m!r}")
        check_int(m["frame"], "marker frame", 0, 10**9)
        if not isinstance(m["name"], str) or not isinstance(m["note"], str):
            raise ValueError("marker name and note must be text")
        if m["frame"] in frames:
            raise ValueError(f"two markers at frame {m['frame']}")
        frames.add(m["frame"])
    if scene.sounds:
        from ..audio.strips import check_all

        check_all(scene.sounds)
    from .view_commands import check_views

    check_views(scene.views)
    names = set()
    for b in getattr(scene, "bricks", ()):
        if not isinstance(b, dict) or set(b) - {"frames"} != {"name", "store"}:
            raise ValueError(f"a brick object is {{name, store, frames?}}, got {b!r}")
        check_name(b["name"])
        if b["name"] in names:
            raise ValueError(f"two brick objects are called {b['name']!r}")
        names.add(b["name"])
        if not isinstance(b["store"], str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", b["store"]):
            raise ValueError(f"brick object {b['name']!r}: store must be sha256:<64 hex digits>")
        if "frames" in b:
            _check_brick_frames(b)
    if getattr(scene, "compose", None) is not None:
        from ..scene.compose import check_block

        check_block(scene.compose)  # ComposeError is a ValueError
    for k, v in scene.node_layout.items():
        if not isinstance(k, str):
            raise ValueError("node ids are text")
        check_vec(v, f"position of node {k!r}", 2)


MAX_BRICK_FRAMES = 100_000


def _check_brick_frames(b: dict) -> None:
    """``frames``: the store shown from each frame on, ``[[frame, "sha256:<hex>"], ...]`` sorted, frames unique
    (held until the next sample, docs/COMPOSITION.md "Time")."""
    fr = b["frames"]
    if not isinstance(fr, list) or not fr or len(fr) > MAX_BRICK_FRAMES:
        raise ValueError(f"brick object {b['name']!r}: frames is a list of [frame, store] (1 to {MAX_BRICK_FRAMES})")
    last = None
    for s in fr:
        if (not isinstance(s, list) or len(s) != 2 or not is_number(s[0]) or not isinstance(s[1], str)
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", s[1])):
            raise ValueError(f"brick object {b['name']!r}: a frame is [frame, \"sha256:<64 hex>\"], got {s!r}")
        if last is not None and not s[0] > last:
            raise ValueError(f"brick object {b['name']!r}: frames must be in increasing order")
        last = s[0]
    if fr[0][1] != b["store"]:
        raise ValueError(f"brick object {b['name']!r}: its store is its first frame's store")


MAX_GAS_CELLS = 4096**3  # domain size in voxels (sparse: only busy tiles take memory)
GAS_SIDES = ("-x", "+x", "-y", "+y", "-z", "+z")


def _check_gas(scene, seen: set) -> None:
    for d in getattr(scene, "gas_domains", []):
        check_name(d.name)
        if d.name in seen:
            raise ValueError(f"object {d.name!r} appears twice")
        seen.add(d.name)
        _check_finite(d, f"gas domain {d.name!r}")
        check_box(d.lo, d.hi, f"gas domain {d.name!r}")
        if not is_number(d.voxel_size) or d.voxel_size <= 0:
            raise ValueError(f"gas domain {d.name!r}: voxel size must be above 0")
        cells = 1
        for a, b in zip(d.lo, d.hi, strict=True):
            cells *= math.ceil((b - a) / d.voxel_size)
        if cells > MAX_GAS_CELLS:
            raise ValueError(f"gas domain {d.name!r} spans ~{cells:,} voxels; the limit is {MAX_GAS_CELLS:,}"
                             " (raise voxel size or shrink the domain)")
        for side in d.closed:
            check_choice(side, GAS_SIDES, "domain side")
        check_int(d.max_steps, "gas max steps", 1, 64)
        check_int(d.min_steps, "gas min steps", 1, 64)
        check_int(d.pad, "gas pad", 0, 8)
        check_int(d.max_tiles, "gas max tiles", 1, 4_000_000)
        for name in ("ambient", "cfl", "time_scale"):
            if getattr(d, name) <= 0:
                raise ValueError(f"gas domain {d.name!r}: {name} must be above 0")
        for name in ("burn_rate", "flame_lifetime", "heat", "max_temperature"):
            if getattr(d, name) <= 0:
                raise ValueError(f"gas domain {d.name!r}: {name.replace('_', ' ')} must be above 0")
        for name in ("dissipation", "cooling", "vorticity", "soot", "expansion", "turbulence", "ignition",
                     "flame_brightness", "flame_vorticity", "smoke_opacity"):
            if getattr(d, name) < 0:
                raise ValueError(f"gas domain {d.name!r}: {name} cannot be negative")
        for name in ("smoke_color", "flame_tint"):
            if min(check_vec(getattr(d, name), f"gas domain {d.name!r} {name.replace('_', ' ')}")) < 0:
                raise ValueError(f"gas domain {d.name!r}: {name.replace('_', ' ')} cannot be negative")
        if not -1.0 < d.smoke_scatter < 1.0:
            raise ValueError(f"gas domain {d.name!r}: smoke scatter must be between -1 and 1")
        check_choice(d.combustion, ("simple", "oxygen"), "gas combustion")
        check_choice(d.air, ("full", "fast"), "gas air motion")
        check_choice(d.solver, SOLVERS, "solver")
    for g in getattr(scene, "gas_sources", []):
        check_name(g.name)
        if g.name in seen:
            raise ValueError(f"object {g.name!r} appears twice")
        seen.add(g.name)
        _check_finite(g, f"gas source {g.name!r}")
        check_choice(g.shape, ("sphere", "box", "cylinder", "model", "map"), "source shape")
        if g.shape in ("model", "map") and not g.model:
            raise ValueError(f"gas source {g.name!r}: set Model to the node it takes its shape from")
        check_vec(g.rotation, f"gas source {g.name!r} rotation")
        for f in ("grow", "skin", "spread", "substeps", "trails", "trail_speed", "trail_spread", "trail_least"):
            if getattr(g, f) < 0:
                raise ValueError(f"gas source {g.name!r}: {f} cannot be negative")
        if g.trail_time <= 0 or g.trail_size <= 0:
            raise ValueError(f"gas source {g.name!r}: trail time and size must be above 0")
        check_choice(g.mode, ("max", "add", "remove"), "source mode")
        check_vec(g.center, f"gas source {g.name!r} centre")
        size = check_vec(g.size, f"gas source {g.name!r} size")
        if min(size[:1] if g.shape == "sphere" else size) <= 0:
            raise ValueError(f"gas source {g.name!r}: size must be above 0")
        if not 0.0 <= g.noise <= 1.0:
            raise ValueError(f"gas source {g.name!r}: noise is between 0 and 1")
        if g.fuel < 0 or g.density < 0:
            raise ValueError(f"gas source {g.name!r}: fuel and density cannot be negative")
        if g.noise_size <= 0:
            raise ValueError(f"gas source {g.name!r}: noise size must be above 0")
        bodies = {b.name for b in (*scene.rigid_boxes, *getattr(scene, "animated_boxes", ()), *getattr(scene, "breakables", ()))}
        if g.attach_to and g.attach_to not in bodies:
            raise ValueError(f"gas source {g.name!r} rides on {g.attach_to!r}, which is not a rigid or animated box or a breakable")
        check_choice(g.solver, SOLVERS, "solver")


def _check_finite(v, what: str, depth: int = 0) -> None:
    """Every number inside a (nested) dataclass, list or tuple must be finite."""
    if depth > 8:
        raise ValueError(f"{what} is nested too deeply")
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return
    if isinstance(v, int | float):
        if not math.isfinite(v):
            raise ValueError(f"{what} holds a non-finite number")
        return
    if isinstance(v, list | tuple):
        for x in v:
            _check_finite(x, what, depth + 1)
        return
    if isinstance(v, dict):
        for x in v.values():
            _check_finite(x, what, depth + 1)
        return
    if hasattr(v, "__dataclass_fields__"):
        for f in fields(v):
            _check_finite(getattr(v, f.name), what, depth + 1)


__all__ = [
    "CLOTH_BACKENDS", "COUPLING_MODES", "MAX_STEP_FRAMES", "SOLVERS", "check_box", "check_choice", "check_device", "check_int",
    "check_name", "check_object_params", "check_vec", "is_number", "particle_estimate", "validate_scene",
]  # fmt: skip


def check_character(c) -> None:
    """Shape checks for a character object (the package itself is read when the object is created)."""
    if not isinstance(c.package, str) or not c.package.strip():
        raise ValueError(f"character {c.name!r} needs a package: the path of its root USD layer")
    check_choice(c.tier, CHARACTER_TIERS, "character tier")
    check_choice(c.output, ("mesh", "surfels"), "character output")
    if c.solver != "character":
        raise ValueError(f"character {c.name!r} is solved by the character solver")
    if not isinstance(c.flesh, dict):
        raise ValueError(f"character {c.name!r}: flesh holds solver settings by name")
    if not is_number(c.arm_room) or not 0.0 <= c.arm_room <= 0.3:
        raise ValueError(f"character {c.name!r}: arm_room is from 0 (off) to 0.3 metres")
    from ..character.hairdo import settings_of

    from ..character.armor import settings_of as armor_of
    from ..character.wardrobe import settings_of as outfit_of

    try:
        settings_of(c.hairstyle)
        outfit_of(c.outfit)
        armor_of(c.armor)
    except (TypeError, ValueError) as e:
        raise ValueError(f"character {c.name!r}: {e}") from None
    for x in c.speech:
        if not isinstance(x, dict) or not {"name", "sound", "start"} <= set(x) or not isinstance(x["sound"], str):
            raise ValueError(f"character {c.name!r}: a line of speech needs a name, a sound file and a start frame")
        if not is_number(x["start"]) or x["start"] < 0 or not is_number(x.get("volume", 1.0)) or x.get("volume", 1.0) < 0:
            raise ValueError(f"character {c.name!r}: a line's start and volume are numbers from 0 up")
    last = -math.inf
    for k in c.keys:
        if not is_number(k.time) or k.time < 0 or k.time <= last:
            raise ValueError(f"character {c.name!r}: key times must be numbers from 0 up, each later than the last")
        last = k.time
        if not isinstance(k.pose, dict):
            raise ValueError(f"character {c.name!r}: a key's pose maps joint names to [x, y, z] degrees")
        for j, v in k.pose.items():
            if not isinstance(j, str) or len(v) != 3 or not all(is_number(x) and abs(x) <= 720 for x in v):
                raise ValueError(f"character {c.name!r}: joint {j!r} needs [x, y, z] degrees (each within 720)")
