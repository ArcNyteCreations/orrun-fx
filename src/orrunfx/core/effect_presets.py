# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready effects (docs/EFFECTS.md "Ready effects"): each builds a subnet of ordinary nodes with a few sliders promoted, so it
can be opened (Enter) and changed. ``Engine.create_effect`` adds one in a single undo step."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Recipe:
    """Nodes by key; in expressions ``{key}`` is the node's name in the scene."""

    nodes: list = field(default_factory=list)  # (key, type, params, {channel: expression})
    links: list = field(default_factory=list)  # (from, output, to, input)
    sliders: list = field(default_factory=list)  # (key.param, label), and a heading if it has one

    def add(self, key: str, type_: str, params: dict | None = None, after: str | None = None, out: str = "geometry",
            into: str = "geometry", **expr) -> str:
        """``after``: the node wired into it. Expressions by channel, with ``__`` for the dot."""
        self.nodes.append((key, type_, params or {}, {k.replace("__", "."): v for k, v in expr.items()}))
        if after is not None:
            self.links.append((after, out, key, into))
        return key

    def wire(self, a: str, out: str, b: str, into: str) -> None:
        self.links.append((a, out, b, into))

    def particles(self, key: str, source: dict, *forces, step: dict | None = None, emitter: tuple | None = None, **expr) -> str:
        """A simulation zone that makes, moves and ends particles; gives its end node."""
        b = self.add(f"{key}_sim", "sim_begin")
        last = self.add(f"{key}_source", "particle_source", {"life_spread": 0.3 * source.get("life", 1.0), **source}, b, **expr)
        if emitter:
            self.wire(*emitter, last, "emitter")
        for k, type_, params, wires, ex in forces:
            last = self.add(f"{key}_{k}", type_, params, last, **ex)
            for w in wires:
                self.wire(w[0], w[1], last, w[2])
        last = self.add(f"{key}_move", "particle_step", {"gravity": (0.0, 0.0, 0.0), **(step or {})}, last)
        last = self.add(f"{key}_end_old", "particle_kill", {}, last)
        e = self.add(f"{key}_sim_end", "sim_end", {}, last)
        self.wire(b, "zone", e, "zone")
        return e

    def show(self, *keys: str) -> None:
        """Everything in ``keys`` merged into the effect's output."""
        self.add("all", "merge_geometry")
        for k in keys:
            self.wire(k, "geometry", "all", "geometry")
        self.add("output", "effect_output", {}, "all")


def same(node: str, param: str, to: str = "", scale: str = "") -> dict:
    """Expressions that make a vector follow another node's."""
    return {f"{to or param}__{c}": f'ch("{{{node}}}.{param}.{c}"){scale}' for c in "xyz"}


def _force_field(at, size) -> Recipe:
    r = Recipe()
    r.add("ball", "sphere_mesh", {"radius": size, "rows": 48, "columns": 96, "center": tuple(at + [0, 0, 0.8 * size])})
    hits = r.particles("hits", {"rate": 1.5, "life": 1.0, "velocity": (0.0, 0.0, 0.0), "spread": 0.0}, emitter=("ball", "geometry"))
    r.add("shield", "energy_surface", {"pattern": "hexagons", "scale": 0.22 * size, "brightness": 0.35, "amount": 0.92, "sharpness": 5.0,
                                       "rim": 5.0, "rim_width": 3.0, "contact": 0.08 * size, "distortion": 1.0,
                                       "ring_speed": 1.4 * size, "ring_width": 0.05 * size, "ring_strength": 8.0}, "ball")
    r.wire(hits, "geometry", "shield", "hits")
    r.show("shield")
    r.sliders = [("ball.center", "Center"), ("ball.radius", "Size"), ("shield.colour", "Colour"), ("shield.brightness", "Brightness"),
                 ("shield.pattern", "Pattern"), ("shield.scale", "Pattern size"), ("shield.rim", "Rim"),
                 ("shield.distortion", "Distortion"), ("hits_source.rate", "Hits a second")]
    return r


def _beam(at, size) -> Recipe:
    r = Recipe()
    a, b = at + [-2.0 * size, 0, size], at + [2.0 * size, 0, size]
    r.add("core", "lightning", {"start": tuple(a), "end": tuple(b), "jagged": 0.004, "detail": 6, "branches": 0, "strikes": 0.0,
                                "crawl": 12.0, "radius": 0.02 * size})
    r.add("core_glow", "glow_look", {"colour": (1.0, 0.25, 0.08), "strength": 60.0, "radius": 0.0}, "core")
    r.add("shell_tube", "curve_tube", {"radius": 3.0, "sides": 24}, "core")
    r.add("shell", "energy_surface", {"brightness": 0.45, "scale": 0.15 * size, "flow": (4.0 * size, 0.0, 0.0), "rim": 0.0, "change": 2.0,
                                      "colour2": (1.0, 0.45, 0.15)}, "shell_tube", **same("core_glow", "colour"))
    r.add("arcs", "lightning", {"jagged": 0.05, "detail": 7, "branches": 6, "branch_length": 0.12, "strikes": 14.0, "radius": 0.004 * size},
          **same("core", "start"), **same("core", "end"))
    r.add("arcs_glow", "glow_look", {"strength": 40.0, "radius": 0.0}, "arcs", **same("core_glow", "colour"))
    end = r.particles("sparks", {"rate": 1500.0, "radius": 0.02 * size, "life": 0.5, "velocity": (0.0, 0.0, 0.8 * size), "spread": 4.0 * size,
                                 "size": 0.004 * size},
                      ("air", "force_turbulence", {"strength": 1.5 * size, "size": 0.4 * size}, (), {}),
                      step={"gravity": (0.0, 0.0, -9.81), "drag": 1.5}, **same("core", "end", "center"))
    r.add("sparks_streaks", "particle_streaks", {"length": 0.025, "points": 3}, end)
    r.add("sparks_glow", "glow_look", {"strength": 60.0, "radius": 0.0}, "sparks_streaks", **same("core_glow", "colour"))
    r.show("core_glow", "shell", "arcs_glow", "sparks_glow")
    r.sliders = [("core.start", "From"), ("core.end", "To"), ("core_glow.colour", "Colour"), ("core_glow.strength", "Brightness"),
                 ("core.radius", "Thickness"), ("shell.brightness", "Shell"), ("arcs.branches", "Arcs"), ("sparks_source.rate", "Sparks a second")]
    return r


def _lightning(at, size) -> Recipe:
    r = Recipe()
    r.add("bolt", "lightning", {"start": tuple(at + [0.6 * size, 0, 3.0 * size]), "end": tuple(at), "branches": 14, "detail": 8,
                                "radius": 0.012 * size})
    r.add("bolt_glow", "glow_look", {"colour": (0.45, 0.6, 1.0), "strength": 120.0, "radius": 0.0}, "bolt",
          strength="value * (0.3 + 0.7 * rand(floor(F), 3))")
    r.show("bolt_glow")
    r.sliders = [("bolt.start", "From"), ("bolt.end", "To"), ("bolt_glow.colour", "Colour"), ("bolt.radius", "Thickness"),
                 ("bolt.jagged", "Jagged"), ("bolt.branches", "Branches"), ("bolt.strikes", "Strikes a second"), ("bolt.seed", "Seed")]
    return r


def _portal(at, size) -> Recipe:
    r = Recipe()
    r.add("door", "portal", {"position": tuple(at + [0, 0, 1.1 * size]), "size": size, "to_position": tuple(at + [8.0 * size, 0, 1.1 * size])})
    r.add("edge", "curve_resample", {"count": 240}, "door", "edge")
    r.add("edge_wobble", "point_noise", {"kind": "vector", "strength": 0.05 * size, "size": 0.25 * size, "speed": 1.5, "octaves": 3}, "edge")
    r.add("edge_glow", "glow_look", {"colour": (1.0, 0.42, 0.08), "strength": 45.0, "radius": 0.012 * size}, "edge_wobble")
    end = r.particles("sparks", {"rate": 3000.0, "life": 0.7, "velocity": (0.0, 0.0, 0.0), "spread": 0.8 * size, "size": 0.004 * size},
                      ("round", "force_curve", {"speed": 5.0 * size, "swirl": 1.0 * size, "distance": 0.04 * size, "pull": 1.0, "grip": 5.0},
                       (("edge", "geometry", "curve"),), {}),
                      ("air", "force_turbulence", {"strength": 1.6 * size, "size": 0.3 * size, "grip": 2.0}, (), {}),
                      step={"gravity": (0.0, 0.0, -2.0)}, emitter=("edge", "geometry"))
    r.add("sparks_streaks", "particle_streaks", {"length": 0.03, "points": 3}, end)
    r.add("sparks_glow", "glow_look", {"strength": 45.0, "radius": 0.0}, "sparks_streaks", **same("edge_glow", "colour"))
    r.add("frame", "curve_tube", {"radius": 0.28 * size, "sides": 32}, "door", "edge")
    r.add("frame_lens", "energy_surface", {"brightness": 0.0, "rim": 0.0, "lens": 16.0, "scale": 0.2 * size, "change": 1.0}, "frame")
    r.show("door", "edge_glow", "sparks_glow", "frame_lens")
    r.sliders = [("door.position", "Position"), ("door.direction", "Faces"), ("door.size", "Size"), ("door.to_position", "Shows position"),
                 ("door.to_direction", "Shows direction"), ("edge_glow.colour", "Edge colour"), ("edge_glow.strength", "Edge brightness"),
                 ("edge_wobble.strength", "Edge wobble"), ("frame_lens.lens", "Frame bends light"), ("frame_lens.distortion", "Frame shimmer"),
                 ("sparks_source.rate", "Sparks a second")]
    return r


def _shockwave(at, size) -> Recipe:
    r = Recipe()
    r.add("timing", "effect_timing", {"size": 3.0 * size, "start": 10.0, "duration": 0.8, "strength": 1.0})
    t = 'clamp((F - ch("{timing}.start")) / max(1, ch("{timing}.duration") * FPS), 0, 1)'
    grow = f'max(0.01, ch("{{timing}}.size") * (1 - pow(1 - {t}, 3)))'
    fade = f'ch("{{timing}}.strength") * pow(1 - {t}, 2) * min(1, max(0, F - ch("{{timing}}.start")))'
    r.add("ball", "sphere_mesh", {"rows": 64, "columns": 128, "center": tuple(at)}, radius=grow)
    r.add("wave", "energy_surface", {"colour": (0.35, 0.6, 1.0), "brightness": 1.0, "amount": 0.6, "scale": 0.3 * size, "rim": 8.0,
                                     "rim_width": 5.0, "distortion": 1.0}, "ball", brightness=f"0.6 * {fade}", distortion=f"min(20, 8 * {fade})")
    r.add("ring", "curve_shape", {"points": 200, "position": tuple(at + [0, 0, 0.02 * size])}, radius=grow, **same("ball", "center", "position"))
    r.add("ring_wobble", "point_noise", {"strength": 0.06 * size, "size": 0.3 * size, "octaves": 4, "speed": 3.0}, "ring")
    r.add("ring_glow", "glow_look", {"radius": 0.012 * size}, "ring_wobble", strength=f"60 * {fade}", **same("wave", "colour"))
    burst = 'ch("{timing}.strength") * 12000 * max(0, sign(2.5 - abs(F - ch("{timing}.start") - 1)))'
    end = r.particles("dust", {"radius": 0.05 * size, "life": 0.9, "velocity": (0.0, 0.0, 0.5 * size), "normal_speed": 7.0 * size,
                               "spread": 5.0 * size, "size": 0.004 * size},
                      ("air", "force_turbulence", {"strength": 2.0 * size, "size": 0.8 * size, "grip": 0.8}, (), {}),
                      step={"gravity": (0.0, 0.0, -4.0), "drag": 1.0}, rate=burst, **same("ball", "center"))
    r.add("dust_streaks", "particle_streaks", {"length": 0.04, "points": 3}, end)
    r.add("dust_glow", "glow_look", {"strength": 25.0, "radius": 0.0}, "dust_streaks", **same("wave", "colour"))
    r.show("wave", "ring_glow", "dust_glow")
    r.sliders = [("ball.center", "Center"), ("timing.size", "Size"), ("timing.start", "Start frame"), ("timing.duration", "Duration"),
                 ("timing.strength", "Strength"), ("wave.colour", "Colour")]
    return r


def _spell(at, size) -> Recipe:
    r = Recipe()
    r.add("circle", "curve_shape", {"radius": size, "position": tuple(at + [0, 0, 0.02 * size]), "points": 160})
    follow = same("circle", "position")
    r.add("circle_in", "curve_shape", {"points": 160}, radius='0.82 * ch("{circle}.radius")', **follow)
    r.add("star", "curve_shape", {"shape": "star", "turns": 6, "points": 13}, radius='0.82 * ch("{circle}.radius")', start="T * 40",
          inner='0.47 * ch("{circle}.radius")', **follow)
    r.add("marks", "merge_geometry")
    for k in ("circle", "circle_in", "star"):
        r.wire(k, "geometry", "marks", "geometry")
    r.add("marks_glow", "glow_look", {"colour": (0.25, 0.9, 0.55), "strength": 14.0, "radius": 0.008 * size}, "marks",
          strength="value * (1 + 0.25 * noise(T * 3, 1))")
    r.add("coil", "curve_shape", {"shape": "helix", "height": 2.0 * size, "turns": 3.0, "points": 240}, start="T * 90",
          radius='0.75 * ch("{circle}.radius")', inner='0.15 * ch("{circle}.radius")', **follow)
    end = r.particles("motes", {"rate": 1200.0, "life": 2.4, "velocity": (0.0, 0.0, 0.5 * size), "spread": 0.2 * size, "size": 0.0035 * size},
                      ("wind", "force_curve", {"speed": 3.2 * size, "swirl": 0.5 * size, "distance": 0.04 * size, "pull": 4.0, "grip": 8.0},
                       (("coil", "geometry", "curve"),), {}),
                      ("air", "force_turbulence", {"strength": 0.5 * size, "size": 0.35 * size, "grip": 2.0}, (), {}),
                      emitter=("coil", "geometry"))
    r.add("motes_streaks", "particle_streaks", {"length": 0.04, "points": 3}, end)
    r.add("motes_glow", "glow_look", {"strength": 18.0, "radius": 0.0, "end_colour": (0.1, 0.3, 1.0)}, "motes_streaks",
          **same("marks_glow", "colour"))
    r.show("marks_glow", "motes_glow")
    r.sliders = [("circle.position", "Position"), ("circle.radius", "Size"), ("marks_glow.colour", "Colour"),
                 ("marks_glow.strength", "Circle brightness"), ("motes_glow.strength", "Sparks brightness"), ("motes_glow.end_colour", "End colour"),
                 ("motes_source.rate", "Sparks a second"), ("motes_air.strength", "Wildness")]
    return r


def _black_hole(at, size) -> Recipe:
    r = Recipe()
    r.add("hole", "black_hole", {"position": tuple(at + [0, 0, 3.0 * size]), "radius": 0.4 * size})
    r.add("stars", "star_sky")
    r.show("hole", "stars")
    r.sliders = [("hole.position", "Position"), ("hole.radius", "Size"), ("hole.axis", "Disk axis"), ("hole.brightness", "Brightness"),
                 ("hole.temperature", "Temperature"), ("hole.outer", "Disk size"), ("hole.streaks", "Streaks"), ("hole.speed", "Spin speed"),
                 ("hole.shift", "Motion shift"), ("stars.density", "Stars")]
    return r


def _flock(at, size) -> Recipe:
    r = Recipe()
    r.add("path", "curve_shape", {"radius": 3.0 * size, "position": tuple(at + [0, 0, 2.2 * size]), "points": 160})
    r.add("path_wavy", "point_noise", {"kind": "vector", "strength": 0.9 * size, "size": 3.0 * size, "speed": 0.0, "octaves": 1}, "path")
    r.add("start", "sphere_mesh", {"rows": 16, "columns": 32}, radius='0.35 * ch("{path}.radius")', center__x='ch("{path}.position.x") + ch("{path}.radius")',
          center__y='ch("{path}.position.y")', center__z='ch("{path}.position.z")')
    r.add("boids", "scatter", {"count": 150}, "start")
    r.add("sim", "sim_begin", {}, "boids")
    r.add("steer", "flock", {"air_speed_max": 4.0 * size, "speed": 0.7, "air_personal_space": 0.35 * size, "sight": 3.0 * size, "path_width": 0.8 * size,
                             "path": 1.0}, "sim")
    r.wire("path_wavy", "geometry", "steer", "path")
    r.add("move", "particle_step", {"gravity": (0.0, 0.0, 0.0)}, "steer")
    r.add("sim_end", "sim_end", {}, "move")
    r.wire("sim", "zone", "sim_end", "zone")
    # a plain dart, nose along x: wire any other shape into the copies in its place
    r.add("ball", "sphere_mesh", {"radius": 0.5, "rows": 4, "columns": 6, "center": (0.0, 0.0, 0.0)})
    r.add("body", "transform_geometry", {"scale": (1.0, 0.16, 0.14)}, "ball")
    r.add("wings", "transform_geometry", {"scale": (0.26, 1.1, 0.03), "translate": (-0.12, 0.0, 0.02)}, "ball")
    r.add("dart", "merge_geometry", {}, "body")
    r.wire("wings", "geometry", "dart", "geometry")
    r.add("paint", "look_surface", {"colour": (0.85, 0.28, 0.08), "roughness": 0.45})
    r.add("dart_look", "look_output", {}, "dart")
    r.wire("paint", "shader", "dart_look", "shader")
    r.add("copies", "instance_on_points", {"face": "x", "scale": (0.26 * size,) * 3, "random_size": 0.2}, "sim_end", into="points")
    r.wire("dart_look", "geometry", "copies", "things")
    r.add("output", "effect_output", {}, "copies")
    r.sliders = [("path.position", "Center"), ("path.radius", "Path radius"), ("path_wavy.strength", "Path waves"), ("boids.count", "How many"),
                 ("copies.scale", "Size of each"), ("paint.colour", "Colour"), ("steer.air_speed_max", "Max speed"),
                 ("steer.air_personal_space", "Personal space"), ("steer.path_width", "Path width"), ("steer.together", "Stay together"),
                 ("steer.wander", "Wander")]
    return r


def sparks_at_hits(found: str, params: dict, size: float) -> Recipe:
    """Sparks from every hit a Hits node holds; ``size``: how large the things are that hit [m]."""
    r = Recipe()
    r.add("hits", "hits", {**params, "found": found})
    r.add("sim", "sim_begin")
    r.add("air", "force_turbulence", {"strength": 3.0, "size": 0.4, "grip": 1.0}, "sim")
    r.add("move", "particle_step", {"gravity": (0.0, 0.0, -9.81), "drag": 0.6}, "air")
    r.add("ground", "particle_collide", {"bounce": 0.35}, "move")
    r.add("burst", "particle_burst", {"count": 220, "size": 0.0025}, "ground")  # last: new ones are already where they should be
    r.wire("hits", "geometry", "burst", "hits")
    r.add("end_old", "particle_kill", {}, "burst")
    r.add("sim_end", "sim_end", {}, "end_old")
    r.wire("sim", "zone", "sim_end", "zone")
    r.add("streaks", "particle_streaks", {"length": 0.02, "points": 3}, "sim_end")
    r.add("glow", "glow_look", {"colour": (1.0, 0.55, 0.18), "end_colour": (1.0, 0.12, 0.02), "strength": 90.0, "radius": 0.0}, "streaks")
    r.show("glow")
    r.sliders = [("hits.of", "What hits"), ("hits.against", "What it hits"), ("hits.least_speed", "Least speed"), ("burst.count", "Sparks a hit"),
                 ("burst.bounce", "Bounce"), ("burst.along", "Along"), ("burst.spread", "Random speed"), ("burst.life", "Life"),
                 ("glow.colour", "Colour"), ("glow.end_colour", "End colour"), ("glow.strength", "Brightness")]
    return r


@dataclass(frozen=True)
class Effect:
    label: str
    help: str
    build: Callable


EFFECTS = {
    "black_hole": Effect("Black hole", "Bends the light of everything round it, with a glowing disk and stars", _black_hole),
    "force_field": Effect("Force field", "A see-through shield with a pattern that ripples where it is hit", _force_field),
    "portal": Effect("Portal", "A round opening that shows another place, with a burning edge you can change or remove", _portal),
    "flock": Effect("Flock", "Many small things that fly as one along a path: put a bird, a fish or a spark in place of the darts", _flock),
    "beam": Effect("Energy beam", "A glowing beam with arcs round it and sparks where it lands", _beam),
    "lightning": Effect("Lightning", "Branching bolts that strike again and again", _lightning),
    "shockwave": Effect("Shockwave", "A blast that spreads, bends the view and throws sparks", _shockwave),
    "spell": Effect("Magic spell", "A turning circle of light with sparks winding up from it", _spell),
}


def recipe(kind: str, position=(0.0, 0.0, 0.0), size: float = 1.0) -> Recipe:
    return EFFECTS[kind].build(np.asarray(position, float), float(size))
