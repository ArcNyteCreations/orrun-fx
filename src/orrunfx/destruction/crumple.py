# SPDX-License-Identifier: GPL-3.0-or-later
"""Plastic metal crumple (D4): thin sheet steel, aluminium and titanium plates that dent, fold and tear.

A plate is a triangle mesh of its mid-surface. Each step (XPBD, Müller et al. 2020; Gauss-Seidel over colour
groups, so runs repeat exactly):

* **Stretch** keeps every edge at its rest length with the membrane stiffness ``E t``. Past the yield strain
  ``sigma_y / E`` the rest length grows with it (the sheet stretches for good), and the yield strain rises with
  the plastic strain (linear work hardening up to ``ultimate`` at ``tear_strain``), so a dent spreads out
  instead of drawing into a tight cup.
* **Bend** keeps the angle across every inner edge at its rest angle with the plate's bending stiffness
  ``D = E t^3 / 12 (1 - nu^2)`` (discrete shells: ``k = 3 |e|^2 D / (A1 + A2)``). Past the yield angle
  ``theta_y = kappa_y h_e`` (yield curvature ``kappa_y = 2 sigma_y / (E t)``, ``h_e = (A1 + A2) / 3|e|``) the
  rest angle follows: the dent stays when the load goes (perfectly plastic in bending).
* **Welds** hold chosen edge vertices to the world (a plate welded into its frame). Each weld point holds
  ``weld_strength`` (N per metre of seam) times its share of the seam and lets go past it, so a hard hit
  tears the plate out of its frame weld by weld.
* **Contact** with the ground and with colliders from other solvers (rigid boxes and pieces, through the
  coupler), with friction; the push on each collider is summed for two-way coupling.

Real steel is far stiffer than any explicit step can follow; XPBD's compliance form stays stable at any
stiffness, and the substep count sets how closely the plate follows it."""

from __future__ import annotations

import math
from dataclasses import dataclass

from types import SimpleNamespace

import numpy as np
import warp as wp

from ..core.tri_edges import edges_and_quads


@dataclass
class SheetMaterial:
    name: str
    density: float  # kg/m^3
    youngs: float  # Pa
    poisson: float
    yield_stress: float  # Pa
    tear_strain: float  # stretch at which a weld or the sheet itself gives
    sound: str
    ultimate: float = 0.0  # Pa, stress at tear_strain (linear strain hardening from yield to here)


SHEETS = {
    "sheet_steel": SheetMaterial("sheet_steel", 7850.0, 200e9, 0.29, 250e6, 0.25, "steel", 400e6),
    "aluminium": SheetMaterial("aluminium", 2700.0, 69e9, 0.33, 95e6, 0.15, "aluminium", 110e6),
    "titanium": SheetMaterial("titanium", 4500.0, 110e9, 0.34, 830e6, 0.20, "titanium", 900e6),
    # solid parts modeled with fields that are thin enough to bend (docs/FIELD_MODELING.md, F3c)
    "steel": SheetMaterial("steel", 7850.0, 200e9, 0.29, 350e6, 0.20, "steel", 600e6),
    "spring_steel": SheetMaterial("spring_steel", 7850.0, 205e9, 0.29, 1200e6, 0.08, "steel", 1500e6),
}


def sheet_material(name: str) -> SheetMaterial:
    try:
        return SHEETS[name]
    except KeyError:
        raise ValueError(f"metal sheet material must be one of {list(SHEETS)}") from None


# ---------------------------------------------------------------------------------------------------- kernels
@wp.kernel
def _predict(x: wp.array[wp.vec3], v: wp.array[wp.vec3], x_prev: wp.array[wp.vec3], inv_m: wp.array[float],
             g: wp.vec3, dt: float):
    i = wp.tid()
    x_prev[i] = x[i]
    if inv_m[i] == 0.0:
        return
    v[i] = v[i] + g * dt
    x[i] = x[i] + v[i] * dt


@wp.kernel
def _stretch(ids: wp.array[wp.int32], ea: wp.array[wp.int32], eb: wp.array[wp.int32], rest: wp.array[float],
             comp: wp.array[float], lam: wp.array[float], x: wp.array[wp.vec3], inv_m: wp.array[float], dt: float):
    t = wp.tid()
    e = ids[t]
    a = ea[e]
    b = eb[e]
    w = inv_m[a] + inv_m[b]
    if w == 0.0:
        return
    d = x[a] - x[b]
    ln = wp.length(d)
    if ln < 1.0e-12:
        return
    n = d / ln
    c = ln - rest[e]
    at = comp[e] / (dt * dt)
    dl = (-c - at * lam[e]) / (w + at)
    lam[e] = lam[e] + dl
    x[a] = x[a] + n * (dl * inv_m[a])
    x[b] = x[b] - n * (dl * inv_m[b])


@wp.func
def _dihedral(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3):
    e = x1 - x0
    n1 = wp.cross(x2 - x0, x2 - x1)
    n2 = wp.cross(x3 - x1, x3 - x0)
    l1 = wp.length(n1)
    l2 = wp.length(n2)
    le = wp.length(e)
    if l1 < 1.0e-14 or l2 < 1.0e-14 or le < 1.0e-12:
        return 0.0
    m1 = n1 / l1
    m2 = n2 / l2
    return wp.atan2(wp.dot(wp.cross(m1, m2), e / le), wp.dot(m1, m2))


@wp.kernel
def _bend(ids: wp.array[wp.int32], quad: wp.array[wp.vec4i], rest: wp.array[float], comp: wp.array[float],
          lam: wp.array[float], x: wp.array[wp.vec3], inv_m: wp.array[float], dt: float):
    t = wp.tid()
    h = ids[t]
    q = quad[h]
    x0 = x[q[0]]
    x1 = x[q[1]]
    x2 = x[q[2]]
    x3 = x[q[3]]
    e = x1 - x0
    le = wp.length(e)
    n1 = wp.cross(x2 - x0, x2 - x1)
    n2 = wp.cross(x3 - x1, x3 - x0)
    s1 = wp.dot(n1, n1)
    s2 = wp.dot(n2, n2)
    if le < 1.0e-12 or s1 < 1.0e-24 or s2 < 1.0e-24:
        return
    a = n1 / s1
    b = n2 / s2
    # gradients of the dihedral angle (Bridson et al. 2003, sign checked against finite differences)
    g2 = -le * a
    g3 = -le * b
    g0 = -(wp.dot(x2 - x1, e) / le * a + wp.dot(x3 - x1, e) / le * b)
    g1 = wp.dot(x2 - x0, e) / le * a + wp.dot(x3 - x0, e) / le * b
    th = _dihedral(x0, x1, x2, x3)
    c = th - rest[h]
    if c > 3.14159265:
        c = c - 6.2831853
    if c < -3.14159265:
        c = c + 6.2831853
    w = (inv_m[q[0]] * wp.dot(g0, g0) + inv_m[q[1]] * wp.dot(g1, g1) + inv_m[q[2]] * wp.dot(g2, g2)
         + inv_m[q[3]] * wp.dot(g3, g3))
    at = comp[h] / (dt * dt)
    if w + at < 1.0e-20:
        return
    dl = (-c - at * lam[h]) / (w + at)
    lam[h] = lam[h] + dl
    x[q[0]] = x0 + g0 * (dl * inv_m[q[0]])
    x[q[1]] = x1 + g1 * (dl * inv_m[q[1]])
    x[q[2]] = x2 + g2 * (dl * inv_m[q[2]])
    x[q[3]] = x3 + g3 * (dl * inv_m[q[3]])


@wp.kernel
def _welds(vid: wp.array[wp.int32], target: wp.array[wp.vec3], limit: wp.array[float], broken: wp.array[wp.int32],
           x: wp.array[wp.vec3], inv_m: wp.array[float], dt: float, force: wp.array[float],
           events: wp.array[wp.int32], step: int):
    k = wp.tid()
    if broken[k] != 0:
        return
    i = vid[k]
    d = x[i] - target[k]
    # the force it takes to hold the vertex here this substep: m |d| / dt^2
    f = force[k] + wp.length(d) / (wp.max(inv_m[i], 1.0e-12) * dt * dt)  # summed over this substep's passes
    force[k] = f
    if f > limit[k]:
        broken[k] = 1
        events[k] = step
        return
    x[i] = target[k]
    # A held point held by a solid (weld_body) is held where that solid is (_follow): within the sheet's small
    # steps the solid leads. The solid does not get this pull back; it carries the sheet's mass and takes the
    # sheet's weight and pushes instead (CrumpleSheets.reaction): the pull, handed over a sync step late,
    # rocked a light grip under a long blade harder every step.

@wp.kernel
def _follow(body: wp.array[wp.int32], local: wp.array[wp.vec3], box_q: wp.array[wp.transform], origin: wp.vec3,
            target: wp.array[wp.vec3]):
    """Held points of a sheet held by a solid (a blade's tang in its grip) go where the solid has moved them."""
    k = wp.tid()
    b = body[k]
    if b >= 0:
        target[k] = wp.transform_point(box_q[b], local[k]) - origin


@wp.kernel
def _holders(vid: wp.array[wp.int32], x0: wp.array[wp.vec3], origin: wp.vec3, pad: float, reach: float, n_box: int,
             box_q: wp.array[wp.transform], planes: wp.array[wp.vec4], prange: wp.array[wp.vec2i],
             inv_mass: wp.array[float], body: wp.array[wp.int32], local: wp.array[wp.vec3]):
    """Each held point is held by the heaviest solid it starts inside (a solid that cannot move counts as
    heaviest), else by the nearest solid within ``reach``: points held where a part meets another (the blade
    just above its guard) must follow it too, or the world and the solid would pull one stiff sheet apart.
    Held by the world when no solid is near."""
    k = wp.tid()
    i = vid[k]
    p = x0[i] + origin
    b = int(-1)
    best = float(1.0e30)
    near = int(-1)
    near_d = float(reach)
    for c in range(n_box):
        q = wp.transform_point(wp.transform_inverse(box_q[c]), p)
        sd = float(-1.0e30)
        pr = prange[c]
        for m in range(pr[1]):
            pl = planes[pr[0] + m]
            sd = wp.max(sd, wp.dot(wp.vec3(pl[0], pl[1], pl[2]), q) - pl[3])
        if sd < pad and inv_mass[c] < best:
            best = inv_mass[c]
            b = c
        elif sd < near_d:
            near_d = sd
            near = c
    if b < 0:
        b = near
    body[k] = b
    if b >= 0:
        local[k] = wp.transform_point(wp.transform_inverse(box_q[b]), x0[i] + origin)


@wp.func
def _hull_push(p: wp.vec3, xf: wp.transform, planes: wp.array[wp.vec4], pr: wp.vec2i, pad: float):
    """(push out of the padded convex solid, along its outward normal) for a point inside it, else zero. The
    solid is its face planes n . q <= d in its own frame (boxes are six planes)."""
    q = wp.transform_point(wp.transform_inverse(xf), p)
    depth = float(-1.0e30)
    nl = wp.vec3(0.0, 0.0, 1.0)
    for k in range(pr[1]):
        pl = planes[pr[0] + k]
        nk = wp.vec3(pl[0], pl[1], pl[2])
        dk = wp.dot(nk, q) - pl[3] - pad
        if dk > depth:
            depth = dk
            nl = nk
    if depth >= 0.0:
        return wp.vec3(0.0)
    return wp.quat_rotate(wp.transform_get_rotation(xf), nl * (-depth))


SEPARATE_SPEED = wp.constant(0.5)  # m/s: how fast a sheet point may leave a solid it was found inside


@wp.kernel
def _collide(x: wp.array[wp.vec3], x_prev: wp.array[wp.vec3], inv_m: wp.array[float], origin: wp.vec3, floor: float,
             pad: float,
             mu: float, n_box: int, box_q: wp.array[wp.transform], planes: wp.array[wp.vec4], prange: wp.array[wp.vec2i],
             box_qd: wp.array[wp.spatial_vector], dt: float, acc_f: wp.array[wp.vec3], acc_t: wp.array[wp.vec3],
             ignore: wp.array[wp.vec2i], j_sub: wp.array[wp.vec3], capped: int):
    i = wp.tid()
    if inv_m[i] == 0.0:
        return
    p = x[i]
    ign = ignore[i]
    n_hit = n_box
    if ign[0] == -2:
        n_hit = 0  # started inside three or more solids: joined to all of them
    # ground
    if p[2] < floor + pad:
        move = p - x_prev[i]
        tang = wp.vec3(move[0], move[1], 0.0)
        pen = floor + pad - p[2]
        tl = wp.length(tang)
        if tl > 0.0:
            tang = tang * (wp.max(tl - mu * pen, 0.0) / tl)
        p = wp.vec3(x_prev[i][0] + tang[0], x_prev[i][1] + tang[1], floor + pad)
    for k in range(n_hit):
        if k == ign[0] or k == ign[1]:
            continue  # the sheet started inside this solid: it is joined to it, not hitting it
        push = _hull_push(p + origin, box_q[k], planes, prange[k], pad)
        pl = wp.length(push)
        if pl > 0.0:
            n = push / pl
            # move with the box's surface (friction) and out of it
            r = p + origin - wp.transform_get_translation(box_q[k])
            vb = wp.spatial_top(box_qd[k]) + wp.cross(wp.spatial_bottom(box_qd[k]), r)
            # never push faster than the solid comes on, plus a slow separation: a solid handed over a little
            # deeper than the sheet saw it (its own solver moved it on before feeling the sheet) would otherwise
            # fire the touching points off at depth / dt, metres per second from a millimetre
            cap = wp.max(wp.dot(vb, n), 0.0) * dt + SEPARATE_SPEED * dt
            if capped != 0 and pl > cap:
                push = n * cap
                pl = cap
            rel = (p - x_prev[i]) - vb * dt
            rt = rel - wp.dot(rel, n) * n
            rtl = wp.length(rt)
            fric = wp.vec3(0.0)
            if rtl > 0.0:
                fric = -rt * (wp.min(mu * pl, rtl) / rtl)
            dp = push + fric
            p = p + dp
            # the sheet's push back on the box: momentum the vertex took, as a force over this substep
            fb = -dp / (inv_m[i] * dt * dt)
            wp.atomic_add(acc_f, k, fb)
            wp.atomic_add(acc_t, k, wp.cross(r, fb))
            wp.atomic_add(j_sub, k, fb * dt)
    x[i] = p


@wp.kernel
def _advance_boxes(q: wp.array[wp.transform], qd: wp.array[wp.spatial_vector], inv_mass: wp.array[float],
                   j_sub: wp.array[wp.vec3], dt: float, dv: wp.array[wp.vec3], dx: wp.array[wp.vec3],
                   ease_v: wp.array[wp.vec3], ease_w: wp.array[wp.vec3]):
    """Solids touching a sheet move on inside the sheet's small steps and feel each step's push at once, so
    momentum is traded every step instead of once per sync step (lagged contact against a stiff sheet fed
    energy in: a box hitting at 4 m/s left at 8.9 m/s). Their real state comes back from their own solver at
    every sync step; only the push is handed over."""
    k = wp.tid()
    kick = j_sub[k] * inv_mass[k]
    v = wp.spatial_top(qd[k]) + kick
    qd[k] = wp.spatial_vector(v, wp.spatial_bottom(qd[k]))
    t = q[k]
    w = wp.spatial_bottom(qd[k]) + ease_w[k]
    r = wp.transform_get_rotation(t)
    r = wp.normalize(r + wp.quat(w[0], w[1], w[2], 0.0) * r * (0.5 * dt))
    q[k] = wp.transform(wp.transform_get_translation(t) + (v + ease_v[k]) * dt, r)
    j_sub[k] = wp.vec3(0.0)
    # how far the sheets' pushes moved it off the path its own solver will report next sync step
    dv[k] = dv[k] + kick
    dx[k] = dx[k] + dv[k] * dt


@wp.kernel
def _ease(prev: wp.array[wp.transform], q: wp.array[wp.transform], inv_t: float, ease_v: wp.array[wp.vec3],
          ease_w: wp.array[wp.vec3]):
    """Start the sync step where the sheets last saw each solid and drift to where its own solver says it is
    over the step, instead of jumping there: a sheet held by a solid (a blade in its grip) is stiff enough
    that a millimetre's jump in one small step pulls kilonewtons and blows up."""
    k = wp.tid()
    a = prev[k]
    b = q[k]
    ease_v[k] = (wp.transform_get_translation(b) - wp.transform_get_translation(a)) * inv_t
    d = wp.transform_get_rotation(b) * wp.quat_inverse(wp.transform_get_rotation(a))
    if d[3] < 0.0:
        d = -d  # the short way round
    axis = wp.vec3()
    angle = float(0.0)
    wp.quat_to_axis_angle(d, axis, angle)
    ease_w[k] = axis * (angle * inv_t)
    q[k] = a


@wp.kernel
def _catch_up(q: wp.array[wp.transform], qd: wp.array[wp.spatial_vector], dv: wp.array[wp.vec3],
              dx: wp.array[wp.vec3], dv_last: wp.array[wp.vec3], off: wp.array[wp.vec3], half_dt: float):
    """The solid's own solver feels the sheets' pushes one sync step late: add back what it has not felt yet,
    so the sheets don't meet the solid where it would have been without them.

    Its solver spreads each handed-back push over a whole sync step as a steady force, so it ends that step
    half a step's worth of the push short in position, for good; that shortfall is kept while the contact
    lasts and dropped once the solid has left the sheets (nothing then sees it)."""
    k = wp.tid()
    if wp.length(dv[k]) == 0.0 and wp.length(dv_last[k]) == 0.0:
        off[k] = wp.vec3(0.0)
    else:
        off[k] = off[k] + dv_last[k] * half_dt
    qd[k] = wp.spatial_vector(wp.spatial_top(qd[k]) + dv[k], wp.spatial_bottom(qd[k]))
    t = q[k]
    q[k] = wp.transform(wp.transform_get_translation(t) + dx[k] + off[k], wp.transform_get_rotation(t))
    dv_last[k] = dv[k]
    dv[k] = wp.vec3(0.0)
    dx[k] = wp.vec3(0.0)


@wp.kernel
def _embedded(x: wp.array[wp.vec3], origin: wp.vec3, pad: float, n_box: int, box_q: wp.array[wp.transform],
              planes: wp.array[wp.vec4], prange: wp.array[wp.vec2i], ignore: wp.array[wp.vec2i]):
    """The solids each vertex starts inside (a tang in its grip, a blade through its guard): up to two by index,
    -2 for three or more."""
    i = wp.tid()
    a = int(-1)
    b = int(-1)
    for k in range(n_box):
        if a != -2 and wp.length(_hull_push(x[i] + origin, box_q[k], planes, prange[k], pad)) > 0.0:
            if a < 0:
                a = k
            elif b < 0:
                b = k
            else:
                a = -2
                b = -2
    ignore[i] = wp.vec2i(a, b)


@wp.kernel
def _velocity(x: wp.array[wp.vec3], x_prev: wp.array[wp.vec3], v: wp.array[wp.vec3], inv_m: wp.array[float],
              inv_dt: float, damp: float):
    i = wp.tid()
    if inv_m[i] == 0.0:
        v[i] = wp.vec3(0.0)
        return
    v[i] = (x[i] - x_prev[i]) * inv_dt * damp


@wp.kernel
def _yield_stretch(ea: wp.array[wp.int32], eb: wp.array[wp.int32], rest: wp.array[float], x: wp.array[wp.vec3],
                   strain_y0: wp.array[float], hardening: wp.array[float], plastic: wp.array[float]):
    e = wp.tid()
    ln = wp.length(x[ea[e]] - x[eb[e]])
    r = rest[e]
    s = ln / r - 1.0
    strain_y = strain_y0[e] + hardening[e] * plastic[e]  # work hardening: the more it has flowed, the harder
    if s > strain_y:
        nr = ln / (1.0 + strain_y)
        plastic[e] = plastic[e] + (nr - r) / r
        rest[e] = nr
    elif s < -strain_y:
        nr = ln / (1.0 - strain_y)
        plastic[e] = plastic[e] + (r - nr) / r
        rest[e] = nr


@wp.kernel
def _yield_bend(quad: wp.array[wp.vec4i], rest: wp.array[float], theta_y: wp.array[float], x: wp.array[wp.vec3],
                plastic: wp.array[float], work: wp.array[float], moment_y: wp.array[float]):
    h = wp.tid()
    q = quad[h]
    th = _dihedral(x[q[0]], x[q[1]], x[q[2]], x[q[3]])
    c = th - rest[h]
    if c > 3.14159265:
        c = c - 6.2831853
    if c < -3.14159265:
        c = c + 6.2831853
    ty = theta_y[h]
    if c > ty:
        d = c - ty
        rest[h] = rest[h] + d
        plastic[h] = plastic[h] + d
        work[h] = work[h] + moment_y[h] * d
    elif c < -ty:
        d = -c - ty
        rest[h] = rest[h] - d
        plastic[h] = plastic[h] + d
        work[h] = work[h] + moment_y[h] * d


# ---------------------------------------------------------------------------------------------------- meshes
def plate_mesh(width: float, height: float, resolution: float) -> tuple[np.ndarray, np.ndarray]:
    """A flat plate in its own x-y plane, centred, as triangles about ``resolution`` across (alternating
    diagonals, so it has no built-in fold direction)."""
    nx = max(2, int(math.ceil(width / resolution)))
    ny = max(2, int(math.ceil(height / resolution)))
    xs = np.linspace(-width / 2, width / 2, nx + 1)
    ys = np.linspace(-height / 2, height / 2, ny + 1)
    v = np.array([[x, y, 0.0] for y in ys for x in xs])
    f = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i, (j + 1) * (nx + 1) + i + 1
            if (i + j) % 2 == 0:
                f += [(a, b, d), (a, d, c)]
            else:
                f += [(a, b, c), (b, d, c)]
    return v, np.array(f, np.int64)


def edges_and_hinges(f: np.ndarray):
    """Unique edges (E, 2) and, for every inner edge, the hinge quad (x0, x1, x2, x3): its two ends and the
    opposite corners of its two triangles."""
    return edges_and_quads(f)  # triangle (a, b, c) and its neighbour with corner d


def colour(pairs: np.ndarray, n_vertices: int) -> list[np.ndarray]:
    """Greedy colouring of constraints (rows of vertex ids) so that no two of one colour share a vertex."""
    rows = np.asarray(pairs).tolist()
    taken = [0] * n_vertices  # per vertex, the colours that already touch it, as bits
    groups: list[list[int]] = []
    for i, row in enumerate(rows):
        busy = 0
        for v in row:
            busy |= taken[v]
        g = (~busy & (busy + 1)).bit_length() - 1  # the first colour none of them has
        if g == len(groups):
            groups.append([])
        groups[g].append(i)
        for v in row:
            taken[v] |= 1 << g
    return [np.array(g, np.int32) for g in groups]


# ---------------------------------------------------------------------------------------------------- the sheet
class CrumpleSheets:
    """All metal sheets of one solver, on the device."""

    def __init__(self, sheets: list[dict], device: str, floor_z: float, gravity, stretch_yield: float = 0.0,
                 iterations: int = 12, friction: float = 0.4, damping: float = 0.0, sub_coupled: bool = False):
        """``sheets``: dicts with name, vertices (world, (n, 3)), faces, thickness, material (SheetMaterial),
        welds (vertex ids held to the world), weld_strength (N/m; 0 = never lets go), velocity."""
        self.device = device
        self.iterations = iterations
        self.sub_coupled = bool(sub_coupled)  # move touching solids within the small steps (mesh sheets)
        self.floor = float(floor_z)
        self.g = wp.vec3(*[float(v) for v in gravity])
        self.friction = float(friction)
        self.damping = float(damping)
        self.stretch_yield = float(stretch_yield)
        xs, fs, inv_m, v0 = [], [], [], []
        edges, quads, e_comp, b_comp, b_ty, b_my = [], [], [], [], [], []
        e_y0, e_hard = [], []
        weld_v, weld_lim = [], []
        self.ranges: dict[str, tuple[int, int, int, int]] = {}  # name -> (first vertex, count, first face, faces)
        self.thickness: dict[str, float] = {}
        self.materials: dict[str, SheetMaterial] = {}
        n0 = f0 = 0
        for sh in sheets:
            v = np.asarray(sh["vertices"], float)
            f = np.asarray(sh["faces"], np.int64)
            mat: SheetMaterial = sh["material"]
            t = float(sh["thickness"])
            area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
            m = np.zeros(len(v))
            for k in range(3):
                np.add.at(m, f[:, k], area * mat.density * t / 3.0)
            im = np.where(m > 0, 1.0 / np.maximum(m, 1e-12), 0.0)
            e, q = edges_and_hinges(f)
            ln = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
            k_mem = mat.youngs * t  # N/m per edge (membrane)
            e_comp += list(1.0 / np.full(len(e), k_mem))
            ey = max(mat.yield_stress / mat.youngs, self.stretch_yield)
            e_y0 += [ey] * len(e)
            e_hard += [max(mat.ultimate - mat.yield_stress, 0.0) / max(mat.tear_strain, 1e-6) / mat.youngs] * len(e)
            D = mat.youngs * t ** 3 / (12.0 * (1.0 - mat.poisson ** 2))
            kappa_y = 2.0 * mat.yield_stress / (mat.youngs * t)
            m_y = mat.yield_stress * t * t / 4.0  # plastic moment per metre of hinge (rectangular section)
            kb, per_curv = _calibrated_hinges(v, f, q, D)
            for j, (a, b, _c, _d) in enumerate(q):
                le = np.linalg.norm(v[b] - v[a])
                b_comp.append(1.0 / kb[j])
                b_ty.append(kappa_y * per_curv[j])  # the hinge yields when the plate reaches its yield curvature
                b_my.append(m_y * le)
            edges.append(e + n0)
            quads.append(q + n0)
            xs.append(v)
            fs.append(f + n0)
            inv_m.append(im)
            v0.append(np.tile(np.asarray(sh.get("velocity", (0, 0, 0)), float), (len(v), 1)))
            welds = np.asarray(sh.get("welds", []), np.int64)
            if len(welds):
                seam = float(sh.get("weld_spacing", 0.0)) or float(np.mean(ln))
                lim = sh.get("weld_strength", 0.0) * seam
                weld_v += list(welds + n0)
                weld_lim += [lim if lim > 0 else 1e30] * len(welds)
            self.ranges[sh["name"]] = (n0, len(v), f0, len(f))
            self.thickness[sh["name"]] = t
            self.materials[sh["name"]] = mat
            n0 += len(v)
            f0 += len(f)
        self.count = n0
        x = np.vstack(xs) if xs else np.zeros((0, 3))
        # positions are stored about the sheets' middle: float32 keeps sub-micron steps there (a substep moves a
        # vertex by g dt^2 ~ 0.5 um, below float32's step at a few metres from the world origin)
        self.origin = x.mean(axis=0) if len(x) else np.zeros(3)
        x = x - self.origin
        self.floor_local = self.floor - float(self.origin[2])
        self.faces = np.vstack(fs) if fs else np.zeros((0, 3), np.int64)
        self.edges = np.vstack(edges) if edges else np.zeros((0, 2), np.int64)
        self.quads = np.vstack(quads) if quads else np.zeros((0, 4), np.int64)
        self._x0 = x.copy()
        self._v0 = np.vstack(v0) if v0 else np.zeros((0, 3))
        self._rest_len = np.linalg.norm(x[self.edges[:, 0]] - x[self.edges[:, 1]], axis=1)
        self._rest_ang = np.array([_dihedral_np(*x[q]) for q in self.quads])

        def arr(a, dtype):
            np_t = np.int32 if dtype in (wp.int32, wp.vec4i) else np.float32
            return wp.array(np.asarray(a, np_t), dtype=dtype, device=device)

        self.x = arr(x, wp.vec3)
        self.x_prev = arr(x, wp.vec3)
        self.v = arr(self._v0, wp.vec3)
        im_all = np.concatenate(inv_m) if inv_m else np.zeros(0)
        self.inv_m = arr(im_all, float)
        self.ea = arr(self.edges[:, 0], wp.int32)
        self.eb = arr(self.edges[:, 1], wp.int32)
        self.rest_len = arr(self._rest_len, float)
        self.e_comp = arr(e_comp, float)
        self.e_y0 = arr(e_y0, float)
        self.e_hard = arr(e_hard, float)
        self.quad = arr(self.quads, wp.vec4i)
        self.rest_ang = arr(self._rest_ang, float)
        self.b_comp = arr(b_comp, float)
        self.theta_y = arr(b_ty, float)
        self.moment_y = arr(b_my, float)
        self.e_lam = wp.zeros(len(self.edges), dtype=float, device=device)
        self.b_lam = wp.zeros(len(self.quads), dtype=float, device=device)
        self.e_plastic = wp.zeros(len(self.edges), dtype=float, device=device)
        self.b_plastic = wp.zeros(len(self.quads), dtype=float, device=device)
        self.b_work = wp.zeros(len(self.quads), dtype=float, device=device)
        self.e_colours = [wp.array(c, dtype=wp.int32, device=device) for c in colour(self.edges, n0)]
        self.b_colours = [wp.array(c, dtype=wp.int32, device=device) for c in colour(self.quads, n0)]
        self.weld_v = arr(weld_v, wp.int32)
        self.weld_target = arr(x[np.asarray(weld_v, np.int64)] if weld_v else np.zeros((0, 3)), wp.vec3)
        self.weld_limit = arr(weld_lim, float)
        self.weld_broken = wp.zeros(len(weld_v), dtype=wp.int32, device=device)
        self.weld_force = wp.zeros(len(weld_v), dtype=float, device=device)
        self.weld_event = wp.full(len(weld_v), -1, dtype=wp.int32, device=device)
        # held points held by a solid rather than the world (mesh sheets: found when the colliders first come)
        self.weld_body = wp.full(len(weld_v), -1, dtype=wp.int32, device=device)
        self.weld_local = wp.zeros(len(weld_v), dtype=wp.vec3, device=device)
        self._weld_home = wp.clone(self.weld_target)
        self.step_count = 0
        self.ignore = wp.full(max(n0, 1), wp.vec2i(-1, -1), dtype=wp.vec2i, device=device)
        self._x_start = wp.array(x.astype(np.float32), dtype=wp.vec3, device=device)
        self._embed_pending = True
        self._followed = False
        self.set_boxes(None)

    # -- colliders --------------------------------------------------------------------------------------
    def set_boxes(self, colliders) -> None:
        """Colliders from other solvers: boxes, or convex solids when they carry face planes (fracture pieces)."""
        dev = self.device
        to = lambda a: a if a.device == dev else a.to(dev)  # noqa: E731
        if colliders is None or colliders.count == 0:
            self.n_box = 0
            self.box_q = wp.zeros(1, dtype=wp.transform, device=dev)
            self.box_qd = wp.zeros(1, dtype=wp.spatial_vector, device=dev)
            self.planes = wp.zeros(1, dtype=wp.vec4, device=dev)
            self.prange = wp.zeros(1, dtype=wp.vec2i, device=dev)
        else:
            self.n_box = colliders.count
            self.box_q, self.box_qd = to(colliders.transform), to(colliders.velocity)
            if colliders.planes is not None:
                self.planes, self.prange = to(colliders.planes), to(colliders.plane_range)
            else:
                from ..coupling.interfaces import box_planes

                half = colliders.half_extents.numpy()
                key = half.tobytes()
                if getattr(self, "_box_key", None) != key:
                    flat = [pl for h in half for pl in box_planes(h)]
                    self._box_planes = (wp.array(np.asarray(flat, np.float32), dtype=wp.vec4, device=dev),
                                        wp.array(np.array([(6 * k, 6) for k in range(len(half))], np.int32),
                                                 dtype=wp.vec2i, device=dev))
                    self._box_key = key
                self.planes, self.prange = self._box_planes
        n = max(self.n_box, 1)
        if getattr(self, "acc_f", None) is None or self.acc_f.shape[0] != n:
            self.acc_f = wp.zeros(n, dtype=wp.vec3, device=dev)
            self.acc_t = wp.zeros(n, dtype=wp.vec3, device=dev)
            self.acc_steps = 0
        self.j_sub = wp.zeros(n, dtype=wp.vec3, device=dev)
        # the boxes as the sheets see them during this sync step (moved on by their pushes; see _advance_boxes)
        prev = getattr(self, "box_q_local", None)
        self.box_q = wp.clone(self.box_q)
        self.box_qd = wp.clone(self.box_qd)
        if getattr(self, "ease_v", None) is None or self.ease_v.shape[0] != n:
            self.ease_v = wp.zeros(n, dtype=wp.vec3, device=dev)
            self.ease_w = wp.zeros(n, dtype=wp.vec3, device=dev)
            prev = None
        self.ease_v.zero_()
        self.ease_w.zero_()
        if getattr(self, "box_dv", None) is None or self.box_dv.shape[0] != n:
            self.box_dv = wp.zeros(n, dtype=wp.vec3, device=dev)
            self.box_dx = wp.zeros(n, dtype=wp.vec3, device=dev)
            self.box_dv_last = wp.zeros(n, dtype=wp.vec3, device=dev)
            self.box_off = wp.zeros(n, dtype=wp.vec3, device=dev)
        elif self.n_box and self.sub_coupled:
            wp.launch(_catch_up, self.n_box, [self.box_q, self.box_qd, self.box_dv, self.box_dx, self.box_dv_last,
                                              self.box_off, 0.5 * self._sync_time], device=dev)
            if prev is not None and prev.shape[0] == self.box_q.shape[0] and self._sync_time > 0.0:
                wp.launch(_ease, self.n_box, [prev, self.box_q, 1.0 / self._sync_time, self.ease_v, self.ease_w],
                          device=dev)
        self.box_q_local = self.box_q if self.sub_coupled and self.n_box else None
        self._sync_time = 0.0  # length of the sync step the sheets are about to take
        mass = None if colliders is None or colliders.count == 0 else colliders.mass
        if mass is not None and self.sub_coupled:
            m = mass.numpy()[: self.n_box]
            self.box_inv_mass = wp.array(np.where(m > 0, 1.0 / np.maximum(m, 1e-12), 0.0).astype(np.float32),
                                         dtype=float, device=dev)
        else:
            self.box_inv_mass = wp.zeros(n, dtype=float, device=dev)

    def _one_holder_per_sheet(self, origin) -> None:
        """A sheet held by several pieces of one part (a tang through a grip broken into glued pieces) is held
        by the heaviest of them alone: the pieces shift against each other by fractions of a millimetre as
        their glue settles, and stiff steel pinned to two of them pulls kilonewtons from that."""
        body = self.weld_body.numpy()
        if not (body >= 0).any():
            return
        vid = self.weld_v.numpy()
        inv = self.box_inv_mass.numpy()
        q = self.box_q.numpy()
        x0 = self._x_start.numpy()[vid] + np.asarray(self.origin, np.float32)
        local = self.weld_local.numpy()
        for a, n, _, _ in self.ranges.values():
            mine = (vid >= a) & (vid < a + n) & (body >= 0)
            if not mine.any():
                continue
            cand = np.unique(body[mine])
            b = int(cand[np.argmin(inv[cand])])
            body[mine] = b
            t = wp.transform(wp.vec3(*q[b, :3]), wp.quat(*q[b, 3:]))
            inv_t = wp.transform_inverse(t)
            for k in np.flatnonzero(mine):
                local[k] = wp.transform_point(inv_t, wp.vec3(*x0[k]))
        self.weld_body.assign(body)
        self.weld_local.assign(local)
        # what each solid carries: the sheets it holds have to move with it (ForceBatch.added_mass)
        im = self.inv_m.numpy()
        carried = np.zeros(self.n_box, np.float64)
        for a, n, _, _ in self.ranges.values():
            mine = (vid >= a) & (vid < a + n) & (body >= 0)
            if mine.any():
                m = im[a:a + n]
                carried[body[mine][0]] += float((1.0 / m[m > 0]).sum())
        self.carried = carried

    def reset(self) -> None:
        self.x.assign(self._x0.astype(np.float32))
        self.x_prev.assign(self._x0.astype(np.float32))
        self.v.assign(self._v0.astype(np.float32))
        self.rest_len.assign(self._rest_len.astype(np.float32))
        self.rest_ang.assign(self._rest_ang.astype(np.float32))
        for a in (self.e_plastic, self.b_plastic, self.b_work, self.weld_broken, self.weld_force, self.acc_f, self.acc_t):
            a.zero_()
        self.weld_event.fill_(-1)
        self.step_count = 0
        self.acc_steps = 0
        self.ignore.fill_(wp.vec2i(-1, -1))
        self._embed_pending = True
        self.weld_target.assign(self._weld_home)
        self.weld_body.fill_(-1)
        self._followed = False
        self.carried = None

    # -- stepping ---------------------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        if not self.count:
            return
        d = self.device
        wp.launch(_predict, self.count, [self.x, self.v, self.x_prev, self.inv_m, self.g, dt], device=d)
        pad = 0.5 * min(self.thickness.values()) + 1e-4
        origin = wp.vec3(*[float(c) for c in self.origin])
        if self._followed and self.n_box:
            wp.launch(_follow, self.weld_v.shape[0], [self.weld_body, self.weld_local, self.box_q, origin,
                                                      self.weld_target], device=d)
        self.weld_force.zero_()
        self.e_lam.zero_()
        self.b_lam.zero_()
        round_ = self._round(dt)
        for call, welds in round_:
            if welds:
                call.set_param_at_index(9, self.step_count)
        for _ in range(self.iterations):
            for call, _welds_ in round_:
                call.launch()
        if self._embed_pending and self.n_box:  # once the colliders are known: who starts inside what
            # a margin of a few millimetres more: points right beside a solid they are joined to (the blade just
            # above its guard) would otherwise push it away for good
            wp.launch(_embedded, self.count, [self._x_start, origin, 3.0 * pad + 0.002, self.n_box, self.box_q, self.planes,
                                              self.prange, self.ignore], device=d)
            self._embed_pending = False
            if self.sub_coupled and self.held_by_solids and self.weld_v.shape[0]:
                wp.launch(_holders, self.weld_v.shape[0], [self.weld_v, self._x_start, origin, 3.0 * pad + 0.002, 0.03,
                                                           self.n_box, self.box_q, self.planes, self.prange,
                                                           self.box_inv_mass, self.weld_body, self.weld_local],
                          device=d)
                self._one_holder_per_sheet(origin)
                self._followed = bool((self.weld_body.numpy() >= 0).any())
        wp.launch(_collide, self.count, [self.x, self.x_prev, self.inv_m, origin,
                                         self.floor_local, pad, self.friction, self.n_box,
                                         self.box_q, self.planes, self.prange, self.box_qd, dt, self.acc_f, self.acc_t,
                                         self.ignore, self.j_sub, int(self.sub_coupled)],
                   device=d)
        if self.n_box:
            wp.launch(_advance_boxes, self.n_box, [self.box_q, self.box_qd, self.box_inv_mass, self.j_sub, dt,
                                                    self.box_dv, self.box_dx, self.ease_v, self.ease_w],
                      device=d)
        if len(self.quads):
            wp.launch(_yield_bend, len(self.quads), [self.quad, self.rest_ang, self.theta_y, self.x, self.b_plastic,
                                                     self.b_work, self.moment_y], device=d)
        wp.launch(_yield_stretch, len(self.edges), [self.ea, self.eb, self.rest_len, self.x, self.e_y0, self.e_hard,
                                                    self.e_plastic], device=d)
        wp.launch(_velocity, self.count, [self.x, self.x_prev, self.v, self.inv_m, 1.0 / dt,
                                          math.exp(-self.damping * dt)], device=d)
        self.step_count += 1
        self.acc_steps += 1
        self._sync_time = getattr(self, "_sync_time", 0.0) + dt

    def _round(self, dt: float) -> list:
        """One round of the solver as launches made ready once: [(launch, whether it is the welds')]. A step is some hundred
        small launches, and packing their arguments took longer than running them. Kept while the arrays are the same ones."""
        welds = [self.weld_v, self.weld_target, self.weld_limit, self.weld_broken, self.x, self.inv_m, dt, self.weld_force,
                 self.weld_event, self.step_count]
        todo = [(_bend, col, [col, self.quad, self.rest_ang, self.b_comp, self.b_lam, self.x, self.inv_m, dt]) for col in self.b_colours]
        todo += [(_stretch, col, [col, self.ea, self.eb, self.rest_len, self.e_comp, self.e_lam, self.x, self.inv_m, dt])
                 for col in self.e_colours]
        todo += [(_welds, self.weld_v, welds)]
        todo = [t for t in todo if t[1].shape[0]]
        key = [dt, *(a for _, _, args in todo for a in args if isinstance(a, wp.array))]
        got = self.__dict__.setdefault("_ready", SimpleNamespace(key=[], calls=[]))
        if len(got.key) != len(key) or got.key[0] != dt or any(a is not b for a, b in zip(got.key[1:], key[1:], strict=True)):
            got.calls = [(wp.launch(kernel, over.shape[0], args, device=self.device, record_cmd=True), kernel is _welds)
                         for kernel, over, args in todo]
            got.key = key  # (the arrays themselves: a ready launch holds only their addresses)
        return got.calls

    # -- reading --------------------------------------------------------------------------------------------
    def positions(self, name: str | None = None) -> np.ndarray:
        """World positions (float64)."""
        x = self.x.numpy().astype(float) + self.origin
        if name is None:
            return x
        a, n, _, _ = self.ranges[name]
        return x[a:a + n]

    def triangles(self, name: str) -> np.ndarray:
        a, _, f0, nf = self.ranges[name]
        return self.faces[f0:f0 + nf] - a

    def dent(self, name: str) -> dict:
        """How bent the sheet is for good: the largest and summed plastic hinge rotation (rad), plastic stretch,
        energy that went into bending (J), and how far it now sits from flat (m)."""
        a, n, _, _ = self.ranges[name]
        qmask = (self.quads[:, 0] >= a) & (self.quads[:, 0] < a + n)
        emask = (self.edges[:, 0] >= a) & (self.edges[:, 0] < a + n)
        bp = self.b_plastic.numpy()[qmask]
        x = self.positions(name)
        c = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - c, full_matrices=False)
        off = np.abs((x - c) @ vt[2])
        return {"max_fold": float(bp.max(initial=0.0)), "total_fold": float(bp.sum()),
                "plastic_stretch": float(self.e_plastic.numpy()[emask].max(initial=0.0)),
                "bend_energy": float(self.b_work.numpy()[qmask].sum()), "out_of_plane": float(off.max())}

    def welds_broken(self) -> int:
        return int(self.weld_broken.numpy().sum())

    held_by_solids = True  # with sub_coupled: held points follow the solid they start in or by
    carried: np.ndarray | None = None  # per collider: mass of sheet it holds [kg] (None: holds none)

    def reaction(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean force and torque the sheets pushed on each collider since the last call, then cleared."""
        s = max(self.acc_steps, 1)
        f, t = self.acc_f.numpy()[: self.n_box] / s, self.acc_t.numpy()[: self.n_box] / s
        if self.carried is not None and len(self.carried) == self.n_box:
            # a holder moves with the sheet it holds (its mass goes in as ForceBatch.added_mass), so it takes
            # the sheet's outside forces: its weight, and the opposite of every push it gave other solids
            held = np.flatnonzero(self.carried > 0)
            pushes = f.sum(axis=0) - f[held].sum(axis=0)
            g = np.array([self.g[0], self.g[1], self.g[2]], np.float32)
            for b in held:
                share = self.carried[b] / self.carried[held].sum()
                f[b] = f[b] + self.carried[b] * g - share * pushes
        self.acc_f.zero_()
        self.acc_t.zero_()
        self.acc_steps = 0
        return f, t


def _calibrated_hinges(v: np.ndarray, f: np.ndarray, q: np.ndarray, D: float) -> tuple[np.ndarray, np.ndarray]:
    """Bending stiffness per hinge, and hinge angle per unit curvature, measured on the mesh itself.

    The discrete-shells stiffness ``3 |e|^2 D / (A1 + A2)`` overcounts on real triangulations (2.75 to 2.9 x on
    a grid with alternating diagonals), so each sheet is bent onto cylinders across three directions and the
    stiffnesses are scaled until the mesh stores the plate's own energy ``D kappa^2 A / 2``. The same bends
    give each hinge's angle per unit curvature, which sets where it yields."""
    if not len(q):
        return np.zeros(0), np.zeros(0)
    a, b, c, d = q.T
    le = np.linalg.norm(v[b] - v[a], axis=1)
    a1 = 0.5 * np.linalg.norm(np.cross(v[b] - v[a], v[c] - v[a]), axis=1)
    a2 = 0.5 * np.linalg.norm(np.cross(v[b] - v[a], v[d] - v[a]), axis=1)
    k = 3.0 * le * le * D / np.maximum(a1 + a2, 1e-12)
    centre = v.mean(axis=0)
    _, sv, vt = np.linalg.svd(v - centre, full_matrices=False)
    size = float(np.ptp(v, axis=0).max())
    if sv[2] > 1e-3 * size * np.sqrt(len(v)):  # not flat: no cylinder to compare against; use the usual factor
        return k / 2.8, (a1 + a2) * 2.0 / (3.0 * np.maximum(le, 1e-12))
    loc = (v - centre) @ vt.T
    area = float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())
    kappa = 0.2 / size
    per = np.zeros(len(q))
    energy = 0.0
    for ang in (0.0, np.pi / 4, np.pi / 2):
        u = loc[:, 0] * np.cos(ang) + loc[:, 1] * np.sin(ang)
        w = loc.copy()
        r = 1.0 / kappa
        w[:, 0] = loc[:, 0] + (r * np.sin(u / r) - u) * np.cos(ang)
        w[:, 1] = loc[:, 1] + (r * np.sin(u / r) - u) * np.sin(ang)
        w[:, 2] = r * (1.0 - np.cos(u / r))
        th = np.array([_dihedral_np(*w[i]) for i in q])
        per = np.maximum(per, np.abs(th) / kappa)
        energy += float(0.5 * (k * th * th).sum()) / (0.5 * D * kappa * kappa * area)
    return k / (energy / 3.0), per


def _dihedral_np(x0, x1, x2, x3) -> float:
    e = x1 - x0
    n1 = np.cross(x2 - x0, x2 - x1)
    n2 = np.cross(x3 - x1, x3 - x0)
    l1, l2, le = np.linalg.norm(n1), np.linalg.norm(n2), np.linalg.norm(e)
    if l1 < 1e-14 or l2 < 1e-14 or le < 1e-12:
        return 0.0
    m1, m2 = n1 / l1, n2 / l2
    return float(np.arctan2(np.dot(np.cross(m1, m2), e / le), np.dot(m1, m2)))
