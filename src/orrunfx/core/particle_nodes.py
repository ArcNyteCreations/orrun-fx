# SPDX-License-Identifier: GPL-3.0-or-later
"""Forces and particle operators: the parts a custom effect is built from inside a simulation zone (N5).

**Forces** (Wind, Fan, Point Force, Vortex, Drag) change velocities over one step (``Ctx.step``). They push
particles, any points of a mesh (the point attribute ``v``, m/s) and, when the geometry carries a gas
(``core/gas_nodes.py``), the gas's flow through its voxel faces too, so one Vortex spins the sparks and the
smoke round them together. Every force is an acceleration ``a(P, v, t)``, applied the same way to a
particle's ``v`` and to each staggered face of the gas (with the flow interpolated to that face).

**Particle operators** make, steer and end particles: Particle Source (emits from a shape, points or a
surface, with ``id``, ``v``, ``age``, ``life``), Particle Attract (pulls toward a place or a goal shape),
Particle Collide (bounces off the ground, a sphere or a mesh, marking ``hit``), Particle Kill (by age, on
hit, outside a box, or at random) and Advect by Volume (carried by the smoke's flow). Step Particles
(N4) moves them and ages them.

Particle nodes work on the points outside the gas group; a ``Group`` field narrows it further. Everything is
seeded from the node's seed and the time, so a simulation runs the same every time.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from . import gas_nodes as GN
from .geometry import Geometry, GeometryError
from .nodegraph import GraphError, Socket, describe, node
from .params import ParamSpec

GEO_IN = Socket("geometry", "geometry")
GEO_OUT = Socket("geometry", "geometry")
MAX_EMIT = 2_000_000  # particles one Particle Source may make in one step
MAX_PARTICLES = 50_000_000
MAX_HIT_TESTS = 400_000_000  # particle x triangle tests one collision step may do


def _place(label: str, help: str) -> ParamSpec:
    return ParamSpec(label, "m", soft_min=-5.0, soft_max=5.0, step=0.01, vector=True, help=help)


_GROUP = ParamSpec(
    "Group", text=True, max_len=256, help="Which points (empty: every point that is not gas); !name for all but a group"
)
_GAS = ParamSpec("Affect Gas", toggle=True, help="Also push the gas's flow when the geometry carries one")


def _in(inputs, ctx, name: str = "geometry") -> Geometry:
    g = inputs.get(name)
    if g is None:
        raise GraphError(f"node {ctx.node_id!r}: nothing is wired into {name!r}")
    return g


def targets(g: Geometry, group: str) -> np.ndarray:
    """Points a particle node works on: the group's, never the gas's voxels."""
    try:
        m = g.select("point", group)
    except (KeyError, GeometryError) as e:
        raise GeometryError(f"no point group {group!r}") from e
    return m & ~GN.gas_mask(g)


def _velocity(g: Geometry) -> np.ndarray:
    n = g.count("point")
    if not g.has_attrib("point", "v"):
        return np.zeros((n, 3))
    v = np.array(g.read("point", "v"), dtype=np.float64)
    if v.shape != (n, 3):
        raise GeometryError(f"v must be a 3-vector point attribute; it is {v.shape}")
    return v


def _seed(*parts) -> np.random.Generator:
    h = hashlib.sha256(repr(parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


# -- forces -------------------------------------------------------------------------------------------------
def apply_force(g: Geometry, ctx, p: dict, accel) -> Geometry:
    """``accel(P (n,3), v (n,3), t) -> (n,3)`` added over one step to the targeted points' ``v`` and, with
    ``gas`` on, to the gas's face velocities: each face gets its own component of the force, evaluated at the
    face with the whole flow there (its own component exact, the others interpolated)."""
    dt, t = float(ctx.step), float(ctx.time)
    out = g.copy()
    m = targets(out, p.get("group", ""))
    if m.any():
        v = _velocity(out)
        v[m] = v[m] + accel(np.asarray(out.P[m], dtype=np.float64), v[m], t) * dt
        out.set_attrib("point", "v", v)
    if p.get("gas") and GN.has_gas(out):
        gm = GN.gas_mask(out)
        if gm.any():
            vol = GN.Volume.of(out, ctx.node_id)
            ijk = np.asarray(out.read("point", "voxel"), dtype=np.float64)[gm]
            vel = np.array(out.read("point", "vel"), dtype=np.float64)
            gv = vel[gm]
            sampler = GN.Sampler(out)
            new = gv.copy()
            for a in range(3):
                off = np.full(3, 0.5)
                off[a] = 0.0
                pos = vol.origin + (ijk + off) * vol.dx
                full = sampler.velocity(pos)  # the whole flow at the face (a force may mix components)
                full[:, a] = gv[:, a]  # its own component exactly
                new[:, a] = gv[:, a] + accel(pos, full, t)[:, a] * dt
            gv = new
            vel[gm] = gv
            out.set_attrib("point", "vel", vel)
    return out


def _falloff(r: np.ndarray, radius: float) -> np.ndarray:
    """1 at the centre, easing to 0 at ``radius`` (smooth, no kink); radius 0: everywhere 1."""
    if radius <= 0:
        return np.ones_like(r)
    x = np.clip(r / radius, 0.0, 1.0)
    return (1.0 - x * x) ** 2


def _noise(P: np.ndarray, t: float, size: float, speed: float, seed: int) -> np.ndarray:
    """Smooth, divergence-free-ish swirling noise (a sum of rotated sine waves): each component in [-1, 1]."""
    rng = _seed("wind", seed)
    k = rng.normal(size=(6, 3))
    k /= np.linalg.norm(k, axis=1, keepdims=True)
    d = rng.normal(size=(6, 3))
    d = np.cross(d, k)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)  # wave direction across its k: no divergence
    ph = rng.uniform(0, 2 * np.pi, 6)
    w = 2 * np.pi / max(size, 1e-6)
    s = np.sin((P @ k.T) * w + ph + t * speed * w)  # (n, 6)
    return (s @ d) / math.sqrt(3.0)


@node(
    "force_wind",
    "Particle Wind",
    "particles",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "velocity": ParamSpec(
            "Wind", "m/s", -1000.0, 1000.0, -20.0, 20.0, 0.1, 2, vector=True, help="The air's speed and direction"
        ),
        "drag": ParamSpec(
            "Air Resistance",
            "1/s",
            0.0,
            1000.0,
            0.0,
            10.0,
            0.05,
            2,
            help="How fast things take the wind's speed: 1 closes about 63 % of the gap a second",
        ),
        "turbulence": ParamSpec(
            "Amplitude", "m/s", 0.0, 1000.0, 0.0, 10.0, 0.1, 2, help="Swirling changes in the wind (0: steady)"
        ),
        "gust_size": ParamSpec("Turbulence Size", "m", 0.001, 10000.0, 0.1, 20.0, 0.1, 2, help="Size of the swirls"),
        "gust_speed": ParamSpec(
            "Gust Speed", "m/s", 0.0, 1000.0, 0.0, 10.0, 0.1, 2, help="How fast the swirls move through"
        ),
        "seed": ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another gust pattern"),
        "group": _GROUP,
        "gas": _GAS,
    },
    defaults={
        "velocity": (3.0, 0.0, 0.0),
        "drag": 1.0,
        "turbulence": 0.0,
        "gust_size": 2.0,
        "gust_speed": 1.0,
        "seed": 0,
        "group": "",
        "gas": True,
    },
    time_dependent=True,
    summary="Wind {velocity}[ with {turbulence} gusts]",
)
def _force_wind(ctx, inputs, p):
    """Air moving at a speed: things are dragged toward it, the faster the more grip they have."""
    wind = np.asarray(p["velocity"], dtype=np.float64)
    k, amp = float(p["drag"]), float(p["turbulence"])

    def accel(P, v, t):
        air = np.broadcast_to(wind, P.shape)
        if amp > 0:
            air = air + amp * _noise(P, t, float(p["gust_size"]), float(p["gust_speed"]), int(p["seed"]))
        return k * (air - v)

    return {"geometry": apply_force(_in(inputs, ctx), ctx, p, accel)}


@node(
    "force_fan",
    "Particle Fan",
    "particles",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "position": _place("Location", help="Where the fan sits"),
        "direction": ParamSpec(
            "Direction", "", -1.0, 1.0, -1.0, 1.0, 0.01, 3, vector=True, help="The direction it blows"
        ),
        "speed": ParamSpec("Speed", "m/s", -1000.0, 1000.0, 0.0, 30.0, 0.1, 2, help="Air speed at the fan"),
        "angle": ParamSpec("Cone Angle", "°", 0.0, 89.0, 0.0, 89.0, 1.0, 1, help="Half-angle of its cone"),
        "reach": ParamSpec(
            "Max Distance", "m", 0.0, 100000.0, 0.0, 50.0, 0.1, 2, help="How far it blows; the air slows to nothing there"
        ),
        "drag": ParamSpec("Air Resistance", "1/s", 0.0, 1000.0, 0.0, 10.0, 0.05, 2, help="How fast things take the fan's speed"),
        "group": _GROUP,
        "gas": _GAS,
    },
    defaults={
        "position": (0.0, 0.0, 0.0),
        "direction": (0.0, 0.0, 1.0),
        "speed": 5.0,
        "angle": 20.0,
        "reach": 5.0,
        "drag": 2.0,
        "group": "",
        "gas": True,
    },
    time_dependent=True,
    summary="Blows {speed} in a {angle} cone from {position:pos}, reaching {reach}",
)
def _force_fan(ctx, inputs, p):
    """A cone of moving air: inside it things are dragged toward the fan's speed, which fades with distance
    and toward the cone's edge."""
    o = np.asarray(p["position"], dtype=np.float64)
    d = np.asarray(p["direction"], dtype=np.float64)
    if np.linalg.norm(d) < 1e-9:
        raise GeometryError("the fan needs a direction")
    d = d / np.linalg.norm(d)
    cos_edge = math.cos(math.radians(float(p["angle"])))
    reach, k, speed = float(p["reach"]), float(p["drag"]), float(p["speed"])

    def accel(P, v, t):
        r = P - o
        along = r @ d
        dist = np.linalg.norm(r, axis=1)
        cos = np.where(dist > 1e-12, along / np.maximum(dist, 1e-12), 1.0)
        edge = np.clip((cos - cos_edge) / max(1.0 - cos_edge, 1e-6), 0.0, 1.0)
        w = (along > 0) * edge * _falloff(along, reach)
        return k * w[:, None] * (speed * d[None, :] - v)

    return {"geometry": apply_force(_in(inputs, ctx), ctx, p, accel)}


@describe(
    "force_point",
    "Point Force",
    "particles",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "position": _place("Location", help="The point things are pulled to (or pushed from)"),
        "strength": ParamSpec(
            "Strength", "m/s²", -1.0e5, 1.0e5, -50.0, 50.0, 0.1, 2, help="Pull toward the point; negative pushes away"
        ),
        "radius": ParamSpec(
            "Radius", "m", 0.0, 100000.0, 0.0, 20.0, 0.1, 2, help="Fades to nothing here (0: reaches everywhere)"
        ),
        "group": _GROUP,
        "gas": _GAS,
    },
    defaults={"position": (0.0, 0.0, 1.0), "strength": 10.0, "radius": 0.0, "group": "", "gas": True},
    time_dependent=True,
    summary="Pulls toward {position:pos} at {strength}[ within {radius}]",
)
def _force_point(ctx, inputs, p):
    """Pulls everything toward a point (negative strength pushes away), fading to nothing at the radius."""
    o = np.asarray(p["position"], dtype=np.float64)
    s, radius = float(p["strength"]), float(p["radius"])

    def accel(P, v, t):
        r = o - P
        dist = np.linalg.norm(r, axis=1)
        dirn = r / np.maximum(dist, 1e-9)[:, None]
        return (s * _falloff(dist, radius))[:, None] * dirn

    return {"geometry": apply_force(_in(inputs, ctx), ctx, p, accel)}


@describe(
    "force_vortex",
    "Particle Vortex",
    "particles",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "position": _place("Location", help="A point on the vortex's axis"),
        "axis": ParamSpec(
            "Axis",
            "",
            -1.0,
            1.0,
            -1.0,
            1.0,
            0.01,
            3,
            vector=True,
            help="What it spins round (counter-clockwise looking down it)",
        ),
        "swirl": ParamSpec("Orbit Speed", "m/s", -1000.0, 1000.0, -20.0, 20.0, 0.1, 2, help="Speed round the axis"),
        "pull": ParamSpec(
            "Suction Scale", "m/s²", -1.0e4, 1.0e4, -20.0, 20.0, 0.1, 2, help="Toward the axis (negative: flung out)"
        ),
        "lift": ParamSpec("Lift Speed", "m/s²", -1.0e4, 1.0e4, -20.0, 20.0, 0.1, 2, help="Along the axis"),
        "radius": ParamSpec("Radius", "m", 0.001, 100000.0, 0.1, 20.0, 0.1, 2, help="Fades to nothing here"),
        "drag": ParamSpec("Air Resistance", "1/s", 0.0, 1000.0, 0.0, 10.0, 0.05, 2, help="How fast things take up the swirl"),
        "group": _GROUP,
        "gas": _GAS,
    },
    defaults={
        "position": (0.0, 0.0, 0.0),
        "axis": (0.0, 0.0, 1.0),
        "swirl": 4.0,
        "pull": 2.0,
        "lift": 0.0,
        "radius": 2.0,
        "drag": 2.0,
        "group": "",
        "gas": True,
    },
    time_dependent=True,
    summary="Spins things {swirl} round an axis at {position:pos}[, pulling in {pull}][, lifting {lift}]",
)
def _force_vortex(ctx, inputs, p):
    """A whirl round an axis: things are dragged toward a swirling speed round it, pulled in and lifted along
    it, all fading to nothing at the radius (a tornado, a portal, a spell circling a hand)."""
    o = np.asarray(p["position"], dtype=np.float64)
    ax = np.asarray(p["axis"], dtype=np.float64)
    if np.linalg.norm(ax) < 1e-9:
        raise GeometryError("the vortex needs an axis")
    ax = ax / np.linalg.norm(ax)
    swirl, pull, lift = float(p["swirl"]), float(p["pull"]), float(p["lift"])
    radius, k = float(p["radius"]), float(p["drag"])

    def accel(P, v, t):
        r = P - o
        radial = r - np.outer(r @ ax, ax)
        dist = np.linalg.norm(radial, axis=1)
        out_dir = radial / np.maximum(dist, 1e-9)[:, None]
        tangent = np.cross(ax[None, :], out_dir)
        f = _falloff(dist, radius)[:, None]
        spin = k * (swirl * tangent - v)  # only the part along the tangent is steered
        spin = (spin * tangent).sum(1, keepdims=True) * tangent
        return f * (spin - pull * out_dir + lift * ax[None, :])

    return {"geometry": apply_force(_in(inputs, ctx), ctx, p, accel)}


@describe(
    "force_drag",
    "Particle Drag",
    "particles",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "rate": ParamSpec(
            "Drag", "1/s", 0.0, 1000.0, 0.0, 10.0, 0.05, 2, help="How fast motion fades: 1 loses about 63 % a second"
        ),
        "air": ParamSpec(
            "Air Speed",
            "m/s",
            -1000.0,
            1000.0,
            -20.0,
            20.0,
            0.1,
            2,
            vector=True,
            help="Motion relative to this fades (still air: 0)",
        ),
        "group": _GROUP,
        "gas": _GAS,
    },
    defaults={"rate": 0.5, "air": (0.0, 0.0, 0.0), "group": "", "gas": False},
    time_dependent=True,
    summary="Slows things by {rate}",
)
def _force_drag(ctx, inputs, p):
    """Slows motion relative to the air, exactly over the step (``v`` decays by ``exp(-rate dt)``, so a big
    rate stops things instead of flipping them)."""
    air = np.asarray(p["air"], dtype=np.float64)
    rate, dt = float(p["rate"]), float(ctx.step)
    # exact decay over the step, written as the acceleration that gives it, so apply_force stays one code path
    k = (1.0 - math.exp(-rate * dt)) / dt if dt > 0 else 0.0

    def accel(P, v, t):
        return k * (air[None, :] - v)

    return {"geometry": apply_force(_in(inputs, ctx), ctx, p, accel)}


# -- particle operators ----------------------------------------------------------------------------------------
def _emit_count(rate: float, t: float, dt: float) -> int:
    """Particles due this step: a running total of ``rate x time`` rounded down, so fractions carry over and a
    run gives the same counts at any substeps."""
    return max(0, int(math.floor(rate * t + 1e-9)) - int(math.floor(rate * (t - dt) + 1e-9)))


def _surface_samples(src: Geometry, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    tri, _owner = src.triangles()
    P = np.asarray(src.P, dtype=np.float64)
    if len(tri):
        a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
        cr = np.cross(b - a, c - a)
        area = np.linalg.norm(cr, axis=1)
        if area.sum() > 0:
            pick = rng.choice(len(tri), size=n, p=area / area.sum())
            u, w = rng.random(n), rng.random(n)
            flip = u + w > 1
            u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
            pos = a[pick] + u[:, None] * (b - a)[pick] + w[:, None] * (c - a)[pick]
            nrm = cr[pick] / np.maximum(area[pick], 1e-12)[:, None]
            return pos, nrm
    if not len(P):
        raise GeometryError("the emitter has no points")
    pick = rng.integers(0, len(P), size=n)
    nrm = np.asarray(src.read("point", "N"), dtype=np.float64)[pick] if src.has_attrib("point", "N") else \
        np.zeros((n, 3))  # fmt: skip
    return P[pick], nrm


@describe(
    "particle_source",
    "Particle Source",
    "particles",
    "geometry",
    inputs=[GEO_IN, Socket("emitter", "geometry")],
    outputs=[GEO_OUT],
    params={
        "rate": ParamSpec("Rate", "/s", 0.0, 1.0e8, 0.0, 10000.0, 10.0, 1, help="Particles made a second"),
        "center": _place("Center", help="With no emitter wired: the middle of the ball they start in"),
        "radius": ParamSpec(
            "Radius", "m", 0.0, 10000.0, 0.0, 5.0, 0.01, 3, help="With no emitter wired: the ball's radius"
        ),
        "velocity": ParamSpec(
            "Velocity", "m/s", -1000.0, 1000.0, -20.0, 20.0, 0.1, 2, vector=True, help="Starting velocity"
        ),
        "normal_speed": ParamSpec(
            "Normal Velocity",
            "m/s",
            -1000.0,
            1000.0,
            -10.0,
            10.0,
            0.1,
            2,
            help="Extra speed along the emitter's surface normal",
        ),
        "spread": ParamSpec(
            "Random Velocity", "m/s", 0.0, 1000.0, 0.0, 10.0, 0.1, 2, help="A random push in any direction, up to this"
        ),
        "life": ParamSpec(
            "Lifetime", "s", 0.0, 1.0e5, 0.0, 10.0, 0.1, 2, help="How long each lives (Particle Kill ends them; 0: forever)"
        ),
        "life_spread": ParamSpec("Lifetime Variation", "s", 0.0, 1.0e5, 0.0, 5.0, 0.1, 2, help="Random ± on life"),
        "size": ParamSpec("Size", "m", 0.0, 100.0, 0.0, 0.2, 0.001, 4, help="pscale of each particle"),
        "seed": ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another random set"),
    },
    defaults={
        "rate": 200.0,
        "center": (0.0, 0.0, 0.5),
        "radius": 0.1,
        "velocity": (0.0, 0.0, 1.0),
        "normal_speed": 0.0,
        "spread": 0.5,
        "life": 2.0,
        "life_spread": 0.5,
        "size": 0.01,
        "seed": 0,
    },
    time_dependent=True,
    summary="Makes {rate} particles at {velocity}[, living {life}]",
)
def _particle_source(ctx, inputs, p):
    """Makes particles every step: from a surface wired into ``emitter`` (area-weighted), its points when it
    has no faces, or a ball. Each gets ``id``, ``v``, ``age`` 0, ``life`` and ``pscale``, in the point group
    ``particles``. The count follows the rate exactly over time, whatever the steps a frame."""
    g = inputs.get("geometry") or Geometry()
    t, dt = float(ctx.time), float(ctx.step)
    n = _emit_count(float(p["rate"]), t, dt)
    if n > MAX_EMIT:
        raise GeometryError(f"{n:,} particles in one step is more than {MAX_EMIT:,}; lower the rate or add steps")
    if n == 0:
        return {"geometry": g}
    if g.count("point") + n > MAX_PARTICLES:
        raise GeometryError(f"more than {MAX_PARTICLES:,} points; kill old particles (Particle Kill) or lower the rate")
    rng = _seed("source", int(p["seed"]), ctx.node_id, round(t * 1e6))
    em = inputs.get("emitter")
    if em is not None and em.count("point"):
        pos, nrm = _surface_samples(em, n, rng)
    else:
        d = rng.normal(size=(n, 3))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        pos = np.asarray(p["center"], dtype=np.float64) + d * (float(p["radius"]) * rng.random(n) ** (1 / 3))[:, None]
        nrm = d
    d = rng.normal(size=(n, 3))
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    vel = (
        np.asarray(p["velocity"], dtype=np.float64)
        + float(p["normal_speed"]) * nrm
        + d * (float(p["spread"]) * rng.random(n))[:, None]
    )
    life = np.maximum(0.0, float(p["life"]) + float(p["life_spread"]) * rng.uniform(-1, 1, n))
    first = int(g.detail("next_id")) if "next_id" in g.attribs["detail"] else 0
    new = Geometry.from_points(pos)
    new.set_attrib("point", "v", vel)
    new.set_attrib("point", "id", np.arange(first, first + n, dtype=np.int64), type="int")
    new.set_attrib("point", "age", np.zeros(n))
    new.set_attrib("point", "life", life)
    new.set_attrib("point", "pscale", np.full(n, float(p["size"])))
    new.set_group("point", "particles", np.ones(n, dtype=bool))
    out = Geometry.merge([g, new]) if g.count("point") or g.count("prim") else _keep_detail(g, new)
    out.set_attrib("detail", "next_id", [first + n], type="int")
    return {"geometry": out}


def _keep_detail(src: Geometry, out: Geometry) -> Geometry:
    out = out.copy()
    for name in src.attribs["detail"]:
        if name not in out.attribs["detail"]:
            out.attribs["detail"][name] = src.read("detail", name).copy()
    return out


@node(
    "particle_attract",
    "Particle Attract",
    "particles",
    "geometry",
    inputs=[GEO_IN, Socket("goal", "geometry")],
    outputs=[GEO_OUT],
    params={
        "position": _place("Location", help="With no goal wired: the place they are pulled to"),
        "match": ParamSpec(
            "Goal Mapping",
            choices=("nearest", "same number", "same id"),
            help="Which goal point each particle heads for: the nearest, the point with its "
            "number (wraps round), or the one with its id",
        ),
        "strength": ParamSpec(
            "Strength", "1/s²", 0.0, 1.0e5, 0.0, 100.0, 0.1, 2, help="Spring toward the goal: bigger arrives sooner"
        ),
        "damping": ParamSpec(
            "Damping",
            "1/s",
            0.0,
            1.0e4,
            0.0,
            20.0,
            0.1,
            2,
            help="Slows them as they close in (2 × √strength: no overshoot)",
        ),
        "radius": ParamSpec(
            "Max Distance", "m", 0.0, 100000.0, 0.0, 20.0, 0.1, 2, help="Only particles this close are pulled (0: all)"
        ),
        "group": _GROUP,
    },
    defaults={
        "position": (0.0, 0.0, 1.0),
        "match": "nearest",
        "strength": 20.0,
        "damping": 6.0,
        "radius": 0.0,
        "group": "",
    },
    time_dependent=True,
    summary="Pulls particles to their {match} goal at {strength}",
)
def _particle_attract(ctx, inputs, p):
    """Pulls particles toward goals like a damped spring: a place, or points of a goal shape wired in
    (particles gathering into a sigil, sparks flowing onto a sword's edge)."""
    g = _in(inputs, ctx).copy()
    m = targets(g, p["group"])
    if not m.any():
        return {"geometry": g}
    P = np.asarray(g.P[m], dtype=np.float64)
    goal = inputs.get("goal")
    if goal is not None and goal.count("point"):
        G = np.asarray(goal.P, dtype=np.float64)
        if p["match"] == "nearest":
            from scipy.spatial import KDTree

            _d, idx = KDTree(G).query(P)
            T = G[idx]
        elif p["match"] == "same number":
            T = G[np.arange(len(P)) % len(G)]
        else:
            if not (g.has_attrib("point", "id") and goal.has_attrib("point", "id")):
                raise GeometryError("same id needs an id attribute on the particles and the goal")
            gid = np.asarray(goal.read("point", "id"), dtype=np.int64)
            order = np.argsort(gid, kind="stable")
            pid = np.asarray(g.read("point", "id"), dtype=np.int64)[m]
            pos = np.minimum(np.searchsorted(gid[order], pid), len(gid) - 1)
            found = gid[order][pos] == pid
            T = np.where(found[:, None], G[order][pos], P)
    else:
        T = np.broadcast_to(np.asarray(p["position"], dtype=np.float64), P.shape)
    v = _velocity(g)
    r = T - P
    w = np.ones(len(P)) if float(p["radius"]) <= 0 else (np.linalg.norm(r, axis=1) <= float(p["radius"]))
    a = float(p["strength"]) * r - float(p["damping"]) * v[m]
    v[m] = v[m] + w[:, None] * a * float(ctx.step)
    g.set_attrib("point", "v", v)
    return {"geometry": g}


def _hit_triangles(P0: np.ndarray, P1: np.ndarray, A, B, C) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First hit of each segment P0 -> P1 with the triangles (Moller-Trumbore): (hit?, t along, normal)."""
    n = len(P0)
    best = np.full(n, np.inf)
    nrm = np.zeros((n, 3))
    e1, e2 = B - A, C - A
    fn = np.cross(e1, e2)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    d = P1 - P0
    chunk = max(1, int(4_000_000 // max(len(A), 1)))
    for s in range(0, n, chunk):
        o, dd = P0[s : s + chunk, None, :], d[s : s + chunk, None, :]
        pv = np.cross(dd, e2[None])
        det = (e1[None] * pv).sum(-1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - A[None]
        u = (tv * pv).sum(-1) * inv
        qv = np.cross(tv, e1[None])
        v = (dd * qv).sum(-1) * inv
        t = (e2[None] * qv).sum(-1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)
        t = np.where(hit, t, np.inf)
        j = np.argmin(t, axis=1)
        tb = t[np.arange(len(j)), j]
        best[s : s + chunk] = tb
        nrm[s : s + chunk] = fn[j]
    return np.isfinite(best), np.where(np.isfinite(best), best, 1.0), nrm


@node(
    "particle_collide",
    "Particle Collide",
    "particles",
    "geometry",
    inputs=[GEO_IN, Socket("collider", "geometry")],
    outputs=[GEO_OUT],
    params={
        "ground": ParamSpec("Ground", toggle=True, help="Collide with the ground plane"),
        "height": ParamSpec("Ground Height", "m", -1.0e5, 1.0e5, -5.0, 5.0, 0.01, 3, help="Where it is (z)"),
        "bounce": ParamSpec(
            "Bounciness", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="Speed kept off a hit, across the surface (0: none, 1: all)"
        ),
        "friction": ParamSpec(
            "Friction", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="Speed lost along the surface on a hit"
        ),
        "response": ParamSpec(
            "On Collision",
            choices=("bounce", "stick", "kill"),
            help="bounce off, stop where they hit, or die (Particle Kill reads hit)",
        ),
        "group": _GROUP,
    },
    defaults={"ground": True, "height": 0.0, "bounce": 0.4, "friction": 0.2, "response": "bounce", "group": ""},
    time_dependent=True,
    summary="Particles {response} off what they hit[, the ground at {height}{?ground}]",
)
def _particle_collide(ctx, inputs, p):
    """Stops particles going through the ground or the faces of a collider wired in: the move this step (from
    ``P - v dt`` to ``P``; put it after Step Particles) is tested against them, and a hit puts the particle on
    the surface and bounces, sticks or kills it. Sets ``hit`` (1 on the step it hit) and ``hitN``."""
    g = _in(inputs, ctx).copy()
    n = g.count("point")
    m = targets(g, p["group"])
    old = np.asarray(g.read("point", "hit"), dtype=np.int64) if g.has_attrib("point", "hit") else np.zeros(n, np.int64)
    hit = np.where(m, 0, old) if old.shape == (n,) else np.zeros(n, np.int64)  # a later Collide keeps others' hits
    if m.any():
        dt = float(ctx.step)
        v = _velocity(g)
        P1 = np.asarray(g.P[m], dtype=np.float64)
        P0 = P1 - v[m] * dt
        got = np.zeros(len(P1), dtype=bool)
        tt = np.ones(len(P1))
        N = np.zeros((len(P1), 3))
        col = inputs.get("collider")
        if col is not None and col.count("prim"):
            tri, _o = col.triangles()
            if len(tri):
                if len(tri) * len(P1) > MAX_HIT_TESTS:
                    raise GeometryError(
                        f"{len(P1):,} particles against {len(tri):,} faces is too many tests a step; "
                        "use a simpler collider (fewer faces)"
                    )
                CP = np.asarray(col.P, dtype=np.float64)
                h, t, nn = _hit_triangles(P0, P1, CP[tri[:, 0]], CP[tri[:, 1]], CP[tri[:, 2]])
                nn = np.where(((nn * (P1 - P0)).sum(1) > 0)[:, None], -nn, nn)  # face the incoming particle
                got, tt, N = h, np.where(h, t, tt), np.where(h[:, None], nn, N)
        if p["ground"]:
            z = float(p["height"])
            below = P1[:, 2] < z
            dz = P0[:, 2] - P1[:, 2]
            tg = np.where(below & (dz > 0), np.clip((P0[:, 2] - z) / np.where(dz > 0, dz, 1.0), 0.0, 1.0), 0.0)
            take = below & (~got | (tg < tt))
            got = got | below
            tt = np.where(take, tg, tt)
            N = np.where(take[:, None], np.array([0.0, 0.0, 1.0]), N)
        if got.any():
            vm = v[m]
            contact = P0 + (P1 - P0) * tt[:, None] + N * 1e-5
            vn = (vm * N).sum(1, keepdims=True)
            vt = vm - vn * N
            if p["response"] == "bounce":
                newv = vt * (1.0 - float(p["friction"])) - float(p["bounce"]) * np.minimum(vn, 0.0) * N + \
                    np.maximum(vn, 0.0) * N  # fmt: skip
            else:
                newv = np.zeros_like(vm)
            Pm = P1.copy()
            Pm[got] = contact[got]
            vm[got] = newv[got]
            v[m] = vm
            pts = np.array(g.P, dtype=np.float64)
            pts[m] = Pm
            g.attribs["point"]["P"] = pts
            g.set_attrib("point", "v", v)
            idx = np.nonzero(m)[0]
            hit[idx[got]] = 1
            hn = (
                np.array(g.read("point", "hitN"), dtype=np.float64)
                if g.has_attrib("point", "hitN")
                else np.zeros((n, 3))
            )
            hn[idx[got]] = N[got]
            g.set_attrib("point", "hitN", hn)
            if p["response"] == "kill":
                dead = np.zeros(n, dtype=bool)
                dead[idx[got]] = True
                g = g.delete("point", dead)
                hit = hit[~dead]
    g.set_attrib("point", "hit", hit, type="int")
    return {"geometry": g}


@describe(
    "particle_kill",
    "Particle Kill",
    "particles",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "old": ParamSpec("By Age", toggle=True, help="When age reaches life (life 0 lives forever)"),
        "on_hit": ParamSpec("On Collision", toggle=True, help="When Particle Collide marked a hit this step"),
        "outside": ParamSpec("Outside Box", toggle=True, help="When they leave the box below"),
        "center": _place("Box Center", help="Middle of the box they may stay in"),
        "size": ParamSpec("Box Size", "m", 0.0, 1.0e6, 0.0, 50.0, 0.1, 2, vector=True, help="Its size"),
        "chance": ParamSpec(
            "Chance",
            "1/s",
            0.0,
            1.0e4,
            0.0,
            10.0,
            0.01,
            3,
            help="Chance a second of dying for no reason (thins a crowd)",
        ),
        "seed": ParamSpec("Seed", "", 0, 1_000_000, 0, 100, 1, 0, integer=True, help="Another random set"),
        "group": _GROUP,
    },
    defaults={
        "old": True,
        "on_hit": False,
        "outside": False,
        "center": (0.0, 0.0, 0.0),
        "size": (20.0, 20.0, 20.0),
        "chance": 0.0,
        "seed": 0,
        "group": "",
    },
    time_dependent=True,
    summary="Ends particles[ when old{?old}][, on a hit{?on_hit}][, outside {size}{?outside}][, {chance} at random]",
)
def _particle_kill(ctx, inputs, p):
    """Removes particles: when their age reaches their life, when they hit, when they leave a box, or at
    random. Gas voxels and points outside the group stay."""
    g = _in(inputs, ctx)
    m = targets(g, p["group"])
    dead = np.zeros(g.count("point"), dtype=bool)
    if p["old"] and g.has_attrib("point", "age") and g.has_attrib("point", "life"):
        age = np.asarray(g.read("point", "age"), dtype=np.float64)
        life = np.asarray(g.read("point", "life"), dtype=np.float64)
        dead |= (life > 0) & (age >= life)
    if p["on_hit"] and g.has_attrib("point", "hit"):
        dead |= np.asarray(g.read("point", "hit")) != 0
    if p["outside"]:
        c = np.asarray(p["center"], dtype=np.float64)
        h = np.asarray(p["size"], dtype=np.float64) / 2
        dead |= np.any(np.abs(np.asarray(g.P, dtype=np.float64) - c) > h, axis=1)
    if float(p["chance"]) > 0:
        rng = _seed("kill", int(p["seed"]), ctx.node_id, round(float(ctx.time) * 1e6))
        dead |= rng.random(g.count("point")) < 1.0 - math.exp(-float(p["chance"]) * float(ctx.step))
    dead &= m
    return {"geometry": g.delete("point", dead) if dead.any() else g}


@node(
    "particle_follow_gas",
    "Advect by Volume",
    "particles",
    "geometry",
    inputs=[GEO_IN],
    outputs=[GEO_OUT],
    params={
        "grip": ParamSpec(
            "Air Resistance",
            "1/s",
            0.0,
            1000.0,
            0.0,
            50.0,
            0.1,
            2,
            help="How fast particles take the smoke's speed (big: they ride it exactly)",
        ),
        "group": _GROUP,
    },
    defaults={"grip": 10.0, "group": ""},
    time_dependent=True,
    summary="Particles ride the gas's flow, grip {grip}",
)
def _particle_follow_gas(ctx, inputs, p):
    """Drags particles toward the flow of the gas in the same geometry (sampled from its staggered faces), so
    sparks and embers ride the smoke; particles outside the gas's voxels keep their speed. Exact over the step, so a big grip does not overshoot."""
    g = _in(inputs, ctx)
    if not GN.has_gas(g):
        raise GraphError(f"node {ctx.node_id!r}: no gas in the geometry; merge it in or start one with Gas Volume")
    out = g.copy()
    m = targets(out, p["group"])
    if m.any():
        v = _velocity(out)
        flow, inside = GN.velocity_at(out, np.asarray(out.P[m], dtype=np.float64))
        keep = math.exp(-float(p["grip"]) * float(ctx.step))
        vm = v[m]
        vm[inside] = flow[inside] + (vm[inside] - flow[inside]) * keep  # outside the smoke they fly on
        v[m] = vm
        out.set_attrib("point", "v", v)
    return {"geometry": out}


_FEELS_DEFAULTS = {"drag": 2.0, "iron": False, "group": "", "gas": False}


@node(
    "force_objects",
    "Force Fields",
    "particles",
    "geometry",
    inputs=[GEO_IN, Socket("forces", "objects", multi=True)],
    outputs=[GEO_OUT],
    params={
        "drag": ParamSpec("Air Resistance", "1/s", 0.0, 1000.0, 0.0, 10.0, 0.05, 2, help="How fast things take the speed of the wind"),
        "iron": ParamSpec("Magnetic", toggle=True, help="Magnets pull these particles as if they were iron"),
        "group": _GROUP,
        "gas": _GAS,
    },
    defaults=_FEELS_DEFAULTS,
    time_dependent=True,
    summary="Takes the forces wired in, wind at {drag} a second[, and magnets{?iron}]",
)
def _force_objects(ctx, inputs, p):
    """Force objects (wind, vortex, magnet, push, spring...) acting on particles, the same ones the simulations feel: wire
    the Force nodes into ``forces``. One that rides on a box counts where its own position says, and of its weights the one
    for everything else (``*``)."""
    from ..coupling.forces import FEELS, IRON_ROW, PLAIN, ForceField, kick
    from .nodegraph import Bundle

    who, dt, k = FEELS["particles"], float(ctx.step), float(p["drag"])
    field = ForceField([f for f in Bundle.merge(inputs.get("forces") or []).forces if f.on])
    field.advance(float(ctx.time))

    def accel(P, v, t):
        u, w, stir = field.air(P, who)
        # exact over the step, however hard the grip
        out = ((1.0 - np.exp(-(k * w + stir) * dt)) / max(dt, 1e-9))[:, None] * (u - v)
        h = max(dt, 1e-9)
        return out + (kick(v, field.act(P, v, who, IRON_ROW if p["iron"] else PLAIN), h) - v) / h

    return {"geometry": apply_force(_in(inputs, ctx), ctx, p, accel)}


def _register_parallel() -> None:
    """Forces and particle operators are NumPy on their own copies: safe on the evaluator's pool (for-each
    passes side by side). The gas nodes run on the graphics card and stay on the calling thread."""
    from .evaluator import parallel_safe

    for k in (
        "force_wind",
        "force_fan",
        "force_point",
        "force_vortex",
        "force_drag",
        "force_objects",
        "particle_source",
        "particle_attract",
        "particle_collide",
        "particle_kill",
    ):
        parallel_safe(k)


_register_parallel()
