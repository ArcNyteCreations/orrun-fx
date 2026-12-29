# SPDX-License-Identifier: GPL-3.0-or-later
"""Hits (where things of the shot hit each other, as points) and Particle Burst on Hit (particles thrown out there); docs/DESTRUCTION.md
"Effects where things hit". The hits are looked for once (``find_hits``) and kept on the node, so a replay is always the same."""

from __future__ import annotations

import numpy as np

from . import hits as H
from .geometry import Geometry, GeometryError
from .nodegraph import GraphError, Socket, node
from .params import ParamSpec
from .particle_nodes import GEO_IN, GEO_OUT, MAX_EMIT, MAX_PARTICLES, _keep_detail, _seed


@node("hits", "Contacts", "particles", "geometry", outputs=[GEO_OUT],
      params={"of": ParamSpec("Source", text=True, max_len=256, help="Only hits of this object (a box, a breakable, a character, or a mesh or field node). Empty: anything that moves"),
              "against": ParamSpec("Collider", text=True, max_len=256, help="Only hits on this object, or ground. Empty: anything"),
              "least_speed": ParamSpec("Min Speed", "m/s", 0.0, 1000.0, 0.0, 20.0, 0.1, 2, help="Slower hits, straight into the surface, are left out"),
              "again": ParamSpec("Repeat Delay", "s", 0.0, 100.0, 0.0, 2.0, 0.01, 2, help="Two things that stay in touch hit once; after this long apart they can hit again"),
              "seconds": ParamSpec("Duration", "s", 0.05, 600.0, 0.5, 20.0, 0.1, 2, help="How much of the shot is played to look for hits"),
              "found": ParamSpec("Cached Hits", text=True, max_len=1 << 20, help="Each hit's frame, place, normal, way and speed (JSON). Find Hits Again looks for them afresh after the shot has changed")},
      defaults={"of": "", "against": "", "least_speed": 2.0, "again": 0.15, "seconds": 3.0, "found": ""},
      time_dependent=True, summary="Hits[ of {of}][ on {against}] at {least_speed} or faster")
def _hits(ctx, inputs, p):  # noqa: ARG001
    """One point for every hit so far: ``N`` straight out of what was hit, ``v`` how the thing that hit it moved past, ``speed`` straight
    into the surface, ``frame`` when, ``age`` seconds since. Wire it into Particle Burst on Hit, or into an Energy Surface's Hits."""
    try:
        found = [h for h in H.parse(p["found"]) if h.frame <= ctx.frame + 1e-6 and h.speed >= float(p["least_speed"])]
    except ValueError as e:
        raise GraphError(f"node {ctx.node_id!r}: {e}") from None
    g = Geometry.from_points(np.array([h.at for h in found], float).reshape(-1, 3))
    frame = np.array([h.frame for h in found], float)
    g.set_attrib("point", "N", np.array([h.normal for h in found], float).reshape(-1, 3))
    g.set_attrib("point", "v", np.array([h.way for h in found], float).reshape(-1, 3))
    g.set_attrib("point", "speed", np.array([h.speed for h in found], float))
    g.set_attrib("point", "frame", frame)
    g.set_attrib("point", "age", (float(ctx.frame) - frame) / float(ctx.fps))
    return {"geometry": g}


@node("particle_burst", "Particle Burst on Hit", "particles", "geometry", inputs=[GEO_IN, Socket("hits", "geometry")], outputs=[GEO_OUT],
      params={"count": ParamSpec("Particles per Hit", "", 0, 1_000_000, 0, 2000, 1, 0, integer=True, help="From a hit at Full speed or faster; slower ones throw fewer"),
              "full_speed": ParamSpec("Reference Speed", "m/s", 0.01, 1000.0, 0.1, 30.0, 0.1, 2, help="How hard a hit throws the whole number"),
              "bounce": ParamSpec("Bounciness", "", 0.0, 100.0, 0.0, 2.0, 0.01, 2, help="Share of the hit's speed they fly off the surface with"),
              "along": ParamSpec("Axis", "", 0.0, 100.0, 0.0, 2.0, 0.01, 2, help="Share of the sideways speed they take with them, as sparks fly on past the edge that struck them"),
              "spread": ParamSpec("Random Velocity", "m/s", 0.0, 1000.0, 0.0, 20.0, 0.1, 2, help="A random push in any direction off the surface, up to this"),
              "life": ParamSpec("Lifetime", "s", 0.0, 1.0e5, 0.0, 10.0, 0.05, 2, help="How long each lives (Particle Kill ends them; 0: forever)"),
              "life_spread": ParamSpec("Lifetime Variation", "s", 0.0, 1.0e5, 0.0, 5.0, 0.05, 2, help="Random ± on life"),
              "size": ParamSpec("Size", "m", 0.0, 100.0, 0.0, 0.2, 0.001, 4, help="pscale of each particle"),
              "seed": ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another random set")},
      defaults={"count": 150, "full_speed": 6.0, "bounce": 0.5, "along": 0.5, "spread": 4.0, "life": 0.6, "life_spread": 0.4, "size": 0.003, "seed": 0},
      time_dependent=True, summary="Throws {count} particles from each hit[, living {life}]")
def _burst(ctx, inputs, p):
    """Throws particles from every hit in the step it happens in, off the surface that was hit. Goes inside a Simulation,
    after Particle Step: they are made where they have got to since the hit's own moment, which may lie between two frames."""
    g = inputs.get("geometry") or Geometry()
    h = inputs.get("hits")
    if h is None or not h.count("point"):
        return {"geometry": g}
    if not h.has_attrib("point", "frame"):
        raise GraphError(f"node {ctx.node_id!r}: its hits need a frame each; wire a Hits node in")
    t, dt = float(ctx.time), float(ctx.step)
    when = np.asarray(h.read("point", "frame"), float) / float(ctx.fps)
    now = np.flatnonzero((when > t - dt + 1e-7) & (when <= t + 1e-7))
    rng = _seed("burst", int(p["seed"]), ctx.node_id, round(t * 1e6))
    speed = np.asarray(h.read("point", "speed"), float)[now] if h.has_attrib("point", "speed") else np.full(len(now), float(p["full_speed"]))
    n = np.rint(int(p["count"]) * np.clip(speed / float(p["full_speed"]), 0.0, 1.0)).astype(int)
    total = int(n.sum())
    if total == 0:
        return {"geometry": g}
    if total > MAX_EMIT or g.count("point") + total > MAX_PARTICLES:
        raise GeometryError(f"{total:,} particles in one step is too many; lower Particles a hit or raise Least speed")
    k = np.repeat(np.arange(len(now)), n)
    N = np.asarray(h.read("point", "N"), float)[now][k]
    way = np.asarray(h.read("point", "v"), float)[now][k] if h.has_attrib("point", "v") else np.zeros((total, 3))
    side = way - np.einsum("ij,ij->i", way, N)[:, None] * N
    d = rng.normal(size=(total, 3))
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    d *= np.where(np.einsum("ij,ij->i", d, N) < 0, -1.0, 1.0)[:, None]  # off the surface, not into it
    v = (float(p["bounce"]) * speed[k] * rng.random(total))[:, None] * N + (float(p["along"]) * rng.random(total))[:, None] * side + d * (float(p["spread"]) * rng.random(total))[:, None]
    late = (t - when[now][k])[:, None]
    new = Geometry.from_points(np.asarray(h.P, float)[now][k] + v * late)
    first = int(g.detail("next_id")) if "next_id" in g.attribs["detail"] else 0
    new.set_attrib("point", "v", v)
    new.set_attrib("point", "id", np.arange(first, first + total, dtype=np.int64), type="int")
    new.set_attrib("point", "age", late[:, 0])
    new.set_attrib("point", "life", np.maximum(0.02, float(p["life"]) + float(p["life_spread"]) * rng.uniform(-1, 1, total)))
    new.set_attrib("point", "pscale", np.full(total, float(p["size"])))
    new.set_group("point", "particles", np.ones(total, dtype=bool))
    out = Geometry.merge([g, new]) if g.count("point") or g.count("prim") else _keep_detail(g, new)
    out.set_attrib("detail", "next_id", [first + total], type="int")
    return {"geometry": out}
