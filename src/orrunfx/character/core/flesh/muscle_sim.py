# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulated muscles: the muscle rod solver (anatomical rig phase A2).

The kinematic muscle field (:class:`orrunfx.character.core.muscles.MuscleField`) places every muscle
exactly on its path: no inertia, no jiggle, no contact. Here each muscle's round-cone ends
("knots") are particles. Per substep, on CPU or CUDA (Warp):

1. **Inertia and gravity.** Free knots keep their velocity; attachment and tendon knots
   ride the kinematic pose (tendons are stiff).
2. **Shape spring.** Each knot is pulled to its kinematic place by an implicit spring whose
   frequency rises with activation (relaxed ``relaxed_hz``, fully flexed ``active_hz``):
   a flexed muscle is firm, a relaxed one jiggles.
3. **Even spacing.** Neighbouring knots of one muscle keep their kinematic spacing, softly,
   so a belly can swing sideways but knots do not bunch.
4. **Contact.** Knot spheres of different muscles push apart (they slide past each other:
   no friction), then knots are pushed out of the bone rows along the field normal. A muscle
   pair may overlap as far as it did at rest (the modelled anatomy overlaps by design),
   never further; a knot and a bone row likewise.
5. **Damping** of the velocity relative to the kinematic motion.

The radii then follow the constant-volume profile from each muscle's simulated length, and
are scaled so the drawn chain of cones keeps its rest volume. The output is the same
round-cone rows as the kinematic field (``MuscleField.at_pose(..., knots=...)``), so the fat
and skin sim on top does not change: :class:`FleshSolver` takes ``muscles="sim"``.

Memory: about 600 bytes per knot, mostly the contact candidate lists; the full Z-Anatomy
body (710 muscles, 7,810 knots) uses 4.7 MB. On CPU it steps in about 20 ms a frame.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import warp as wp

from ..muscles import MuscleField
from .solver import round_cone

__all__ = ["MuscleSim", "MuscleSimSettings"]


@dataclass
class MuscleSimSettings:
    fps: float = 24.0
    substeps: int = 8
    relaxed_hz: float = 6.0  # shape spring of a relaxed muscle (soft-tissue wobble, a few Hz to ~10)
    active_hz: float = 16.0  # and of a fully activated one (activation raises it 2 to 3 times)
    damping_ratio: float = 0.3  # of the shape spring, on velocity relative to the kinematic motion
    spacing_stiffness: float = 0.25  # 0..1 per pass: how hard knots keep their kinematic spacing
    spacing_passes: int = 2
    contact_passes: int = 4
    muscle_contact: bool = True
    bone_contact: bool = True
    bone_margin: float = 0.015  # metres a knot may move (relative to a bone) between candidate refreshes
    muscle_margin: float = 0.01  # and relative to a neighbouring muscle's knot
    bone_candidates: int = 64  # most bone rows one knot checks
    muscle_candidates: int = 64  # most other-muscle knots one knot checks
    cull_refresh: int = 1  # frames between candidate refreshes
    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # the modelled rest shape already holds gravity sag
    # a held pose sleeps: once the pose and activation stay the same and every knot is slower than sleep_speed
    # for quiet_time, frames cost nothing until the pose or activation changes (Orrastra docs/SPARSE_SOLVERS.md)
    sleep: bool = True
    sleep_speed: float = 5.0e-3  # m/s (a full body at rest keeps ~2-3 mm/s of contact jitter; 0.1 mm a frame)
    quiet_time: float = 0.25  # s

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- kernels
@wp.func
def lerp3(a: wp.vec3, b: wp.vec3, t: float):
    return a * (1.0 - t) + b * t


@wp.kernel
def predict(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    kin0: wp.array(dtype=wp.vec3),
    kin1: wp.array(dtype=wp.vec3),
    t: float,
    g: wp.vec3,
    dt: float,
):
    i = wp.tid()
    x_prev[i] = x[i]
    if inv_mass[i] == 0.0:
        x[i] = lerp3(kin0[i], kin1[i], t)
        return
    v[i] = v[i] + g * dt
    x[i] = x[i] + v[i] * dt


@wp.kernel
def shape_spring(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    kin0: wp.array(dtype=wp.vec3),
    kin1: wp.array(dtype=wp.vec3),
    muscle: wp.array(dtype=int),
    omega2: wp.array(dtype=float),
    t: float,
    dt: float,
):
    """Implicit unit-mass spring to the kinematic knot (XPBD with compliance 1/omega^2)."""
    i = wp.tid()
    if inv_mass[i] == 0.0:
        return
    k = omega2[muscle[i]] * dt * dt
    x[i] = x[i] + (lerp3(kin0[i], kin1[i], t) - x[i]) * (k / (1.0 + k))


@wp.kernel
def spacing_chain(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    kin0: wp.array(dtype=wp.vec3),
    kin1: wp.array(dtype=wp.vec3),
    start: wp.array(dtype=int),
    count: wp.array(dtype=int),
    t: float,
    stiffness: float,
    passes: int,
):
    """One thread per muscle: Gauss-Seidel along its chain. Only the spacing along the
    kinematic centre line is corrected, so a belly swinging sideways is not pulled straight
    (that is the shape spring's job, with its own frequency)."""
    m = wp.tid()
    s = start[m]
    n = count[m]
    for _p in range(passes):
        for k in range(n - 1):
            i = s + k
            j = i + 1
            seg = lerp3(kin0[j], kin1[j], t) - lerp3(kin0[i], kin1[i], t)
            rest = wp.length(seg)
            w = inv_mass[i] + inv_mass[j]
            if w > 0.0 and rest > 1.0e-9:
                tan = seg / rest
                c = stiffness * (wp.dot(x[j] - x[i], tan) - rest) / w
                x[i] = x[i] + tan * (c * inv_mass[i])
                x[j] = x[j] - tan * (c * inv_mass[j])


@wp.kernel
def muscle_candidates(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    muscle: wp.array(dtype=int),
    reach: float,
    margin: float,
    cand: wp.array2d(dtype=int),
    ncand: wp.array(dtype=int),
    overflow: wp.array(dtype=int),
):
    """Knots of other muscles within ``margin`` of touching this knot's sphere."""
    i = wp.tid()
    p = x[i]
    cap = cand.shape[1]
    n = int(0)  # noqa: UP018 (Warp needs a dynamic variable)
    q = wp.hash_grid_query(grid, p, radius[i] + reach + margin)
    j = int(0)  # noqa: UP018 (Warp needs a dynamic variable)
    while wp.hash_grid_query_next(q, j):
        if muscle[j] != muscle[i]:
            if wp.length(p - x[j]) - radius[i] - radius[j] < margin:
                if n < cap:
                    cand[i, n] = j
                    n += 1
                else:
                    wp.atomic_add(overflow, 0, 1)
    ncand[i] = n


@wp.func
def pair_allowance(xi: wp.vec3, xj: wp.vec3, ri: float, rj: float):
    """How far two knot spheres may overlap: as far as they did at rest (the modelled
    anatomy overlaps by design), and not at all if they were apart."""
    return wp.min(wp.length(xi - xj) - ri - rj, 0.0)


@wp.func
def bone_allowance(xi: wp.vec3, ri: float, a: wp.vec3, b: wp.vec3, rr: wp.vec2):
    d, _g = round_cone(xi, a, b, rr[0], rr[1])
    return wp.min(d - ri, 0.0)


@wp.kernel
def muscle_contact(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    rest_x: wp.array(dtype=wp.vec3),
    rest_r: wp.array(dtype=float),
    cand: wp.array2d(dtype=int),
    ncand: wp.array(dtype=int),
    dx: wp.array(dtype=wp.vec3),
):
    """Jacobi: push knot spheres of different muscles apart, beyond the overlap the pair had
    at rest."""
    i = wp.tid()
    dx[i] = wp.vec3(0.0)
    if inv_mass[i] == 0.0:
        return
    p = x[i]
    acc = wp.vec3(0.0)
    cnt = int(0)  # noqa: UP018 (Warp needs a dynamic variable)
    for c_ in range(ncand[i]):
        j = cand[i, c_]
        d = p - x[j]
        ln = wp.length(d)
        gap = radius[i] + radius[j] + pair_allowance(rest_x[i], rest_x[j], rest_r[i], rest_r[j])
        if ln < gap and ln > 1.0e-9:
            acc = acc + d * ((gap - ln) / ln * inv_mass[i] / (inv_mass[i] + inv_mass[j]))
            cnt += 1
    if cnt > 0:
        dx[i] = acc / float(cnt)


@wp.kernel
def apply_dx(x: wp.array(dtype=wp.vec3), dx: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    x[i] = x[i] + dx[i]


@wp.kernel
def bone_contact(
    x: wp.array(dtype=wp.vec3),
    inv_mass: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    rest_x: wp.array(dtype=wp.vec3),
    rest_r: wp.array(dtype=float),
    ra: wp.array(dtype=wp.vec3),
    rb: wp.array(dtype=wp.vec3),
    a0: wp.array(dtype=wp.vec3),
    b0: wp.array(dtype=wp.vec3),
    a1: wp.array(dtype=wp.vec3),
    b1: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=wp.vec2),
    cand: wp.array2d(dtype=int),
    ncand: wp.array(dtype=int),
    t: float,
):
    """Push knot spheres out of their candidate bone rows, along the row's normal, beyond
    the depth that knot had in that row at rest."""
    i = wp.tid()
    if inv_mass[i] == 0.0:
        return
    p = x[i]
    r = radius[i]
    # a few sweeps: a knot pushed out of one bone row can land in its neighbour (rib, vertebra)
    for _sweep in range(3):
        for c_ in range(ncand[i]):
            k = cand[i, c_]
            a = lerp3(a0[k], a1[k], t)
            b = lerp3(b0[k], b1[k], t)
            rr = br[k]
            # cheap cull: the row's bounding sphere
            c = (a + b) * 0.5
            reach = wp.length(b - a) * 0.5 + wp.max(rr[0], rr[1]) + r
            if wp.length(p - c) > reach:
                continue
            d, g = round_cone(p, a, b, rr[0], rr[1])
            pen = bone_allowance(rest_x[i], rest_r[i], ra[k], rb[k], rr) - (d - r)
            if pen > 0.0:
                p = p + g * pen
    x[i] = p


@wp.kernel
def bone_candidates(
    x: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=wp.vec2),
    margin: float,
    cand: wp.array2d(dtype=int),
    ncand: wp.array(dtype=int),
    overflow: wp.array(dtype=int),
):
    """Bone rows within ``margin`` of the knot sphere. Rows are few per knot, so the contact
    loop touches a handful instead of every bone of the body."""
    i = wp.tid()
    cap = cand.shape[1]
    n = int(0)  # noqa: UP018 (Warp needs a dynamic variable)
    for k in range(a.shape[0]):
        c = (a[k] + b[k]) * 0.5
        reach = wp.length(b[k] - a[k]) * 0.5 + wp.max(br[k][0], br[k][1]) + radius[i] + margin
        if wp.length(x[i] - c) > reach:
            continue
        d, _g = round_cone(x[i], a[k], b[k], br[k][0], br[k][1])
        if d - radius[i] < margin:
            if n < cap:
                cand[i, n] = k
                n += 1
            else:
                wp.atomic_add(overflow, 0, 1)
    ncand[i] = n


@wp.kernel
def predicted(
    x: wp.array(dtype=wp.vec3),
    kin0: wp.array(dtype=wp.vec3),
    kin1: wp.array(dtype=wp.vec3),
    out: wp.array(dtype=wp.vec3),
):
    """Where a knot will be if it keeps its offset from the kinematic pose: the place to
    look for contacts this frame."""
    i = wp.tid()
    out[i] = x[i] + kin1[i] - kin0[i]


@wp.kernel
def update_velocity(
    x: wp.array(dtype=wp.vec3),
    x_prev: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    kin0: wp.array(dtype=wp.vec3),
    kin1: wp.array(dtype=wp.vec3),
    muscle: wp.array(dtype=int),
    damp: wp.array(dtype=float),
    fps: float,
    dt: float,
):
    i = wp.tid()
    vi = (x[i] - x_prev[i]) / dt
    vk = (kin1[i] - kin0[i]) * fps
    c = wp.min(damp[muscle[i]] * dt, 1.0)
    v[i] = vk + (vi - vk) * (1.0 - c)


@wp.kernel
def bone_penetration_kernel(
    x: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    rest_x: wp.array(dtype=wp.vec3),
    rest_r: wp.array(dtype=float),
    ra: wp.array(dtype=wp.vec3),
    rb: wp.array(dtype=wp.vec3),
    a: wp.array(dtype=wp.vec3),
    b: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=wp.vec2),
    out: wp.array(dtype=float),
):
    """Deepest a knot sphere sits in any bone row beyond its rest depth there (every row)."""
    i = wp.tid()
    m = float(0.0)  # noqa: UP018 (Warp needs a dynamic variable)
    for k in range(a.shape[0]):
        d, _g = round_cone(x[i], a[k], b[k], br[k][0], br[k][1])
        m = wp.max(m, bone_allowance(rest_x[i], rest_r[i], ra[k], rb[k], br[k]) - (d - radius[i]))
    out[i] = m


@wp.kernel
def muscle_penetration_kernel(
    grid: wp.uint64,
    x: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    rest_x: wp.array(dtype=wp.vec3),
    rest_r: wp.array(dtype=float),
    muscle: wp.array(dtype=int),
    reach: float,
    out: wp.array(dtype=float),
):
    """Deepest a knot sphere sits in another muscle's knot beyond that pair's rest overlap."""
    i = wp.tid()
    p = x[i]
    m = float(0.0)  # noqa: UP018 (Warp needs a dynamic variable)
    q = wp.hash_grid_query(grid, p, radius[i] + reach)
    j = int(0)  # noqa: UP018 (Warp needs a dynamic variable)
    while wp.hash_grid_query_next(q, j):
        if muscle[j] != muscle[i]:
            gap = radius[i] + radius[j] + pair_allowance(rest_x[i], rest_x[j], rest_r[i], rest_r[j])
            m = wp.max(m, gap - wp.length(p - x[j]))
    out[i] = m


# ---------------------------------------------------------------- solver
class MuscleSim:
    """Simulated muscle knots on a :class:`MuscleField`. Drive it like the flesh solver:
    ``set_pose(world, activation)`` then ``step_frame()``; ``posed()`` gives the posed field
    rows with the simulated muscles."""

    def __init__(self, field: MuscleField, settings: MuscleSimSettings | dict | None = None, device: str | None = None):
        wp.init()
        if isinstance(settings, dict):
            settings = MuscleSimSettings(**settings)
        self.settings = s = settings or MuscleSimSettings()
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        self.field = field
        ch = field.ch
        self.names = [m.name for m in ch.muscles]
        rest = field.at_pose(field.rest_world)
        kin = rest.knots  # (M, T, 3)
        M, T = kin.shape[:2]
        self.M, self.T = M, T
        valid = field.knot_valid()  # (M, T)
        count = valid.sum(1)
        # attachments, padding and tendon knots ride the kinematic pose
        pinned = ~valid
        pinned[:, 0] = True
        pinned[np.arange(M), np.maximum(count - 1, 0)] = True
        pinned |= field._m_wT <= 1e-6
        self.pinned = pinned
        P = M * T
        self.P = P
        dev = self.device
        f32 = np.float32
        self.muscle_of = np.repeat(np.arange(M), T)
        r0 = rest.knot_radii.reshape(-1)
        self.max_radius = float(r0.max()) if P else 0.0
        self.x = wp.array(kin.reshape(-1, 3).astype(f32), dtype=wp.vec3, device=dev)
        self.x_prev = wp.zeros_like(self.x)
        self.v = wp.zeros_like(self.x)
        self.kin0 = wp.array(kin.reshape(-1, 3).astype(f32), dtype=wp.vec3, device=dev)
        self.kin1 = wp.array(kin.reshape(-1, 3).astype(f32), dtype=wp.vec3, device=dev)
        self.inv_mass = wp.array(np.where(pinned.reshape(-1), 0.0, 1.0).astype(f32), dtype=float, device=dev)
        self.radius = wp.array(r0.astype(f32), dtype=float, device=dev)
        self.muscle = wp.array(self.muscle_of.astype(np.int32), dtype=int, device=dev)
        self.start = wp.array((np.arange(M) * T).astype(np.int32), dtype=int, device=dev)
        self.count = wp.array(count.astype(np.int32), dtype=int, device=dev)
        self.omega2 = wp.zeros(M, dtype=float, device=dev)
        self.damp = wp.zeros(M, dtype=float, device=dev)
        self.dx = wp.zeros_like(self.x)
        ba, bb, brad = field.bone_rows(field.rest_world)
        self.n_bones = len(ba)
        self.bone_r = wp.array(np.asarray(brad, f32).reshape(-1, 2), dtype=wp.vec2, device=dev)
        self.a0 = wp.array(np.asarray(ba, f32).reshape(-1, 3), dtype=wp.vec3, device=dev)
        self.b0 = wp.array(np.asarray(bb, f32).reshape(-1, 3), dtype=wp.vec3, device=dev)
        self.a1 = wp.clone(self.a0)
        self.b1 = wp.clone(self.b0)
        # cell size ~ a knot sphere pair; the grid wraps, so its size only sets the hashing
        self.grid = wp.HashGrid(64, 64, 64, device=dev)
        self.reach = self.max_radius
        self.cand = wp.zeros((P, max(int(s.bone_candidates), 1)), dtype=int, device=dev)
        self.ncand = wp.zeros(P, dtype=int, device=dev)
        self.mcand = wp.zeros((P, max(int(s.muscle_candidates), 1)), dtype=int, device=dev)
        self.nmcand = wp.zeros(P, dtype=int, device=dev)
        self._overflow = wp.zeros(1, dtype=int, device=dev)
        self.candidates_overflow = 0
        # rest state, for the overlap each pair is allowed
        self.rest_x = wp.clone(self.x)
        self.rest_r = wp.clone(self.radius)
        self.rest_a = wp.clone(self.a0)
        self.rest_b = wp.clone(self.b0)
        self.set_activation(None)
        self.frame = 0
        self._posed = False
        self._world = field.rest_world
        self._act: dict[str, float] = {}
        self.asleep = False
        self._held = False  # this frame's pose and activation equal the last frame's
        self._quiet = 0.0
        self.frames_asleep = 0

    # ---- driving
    def set_activation(self, activation: dict[str, float] | None) -> None:
        s = self.settings
        a = np.array([float(np.clip((activation or {}).get(n, 0.0), 0.0, 1.0)) for n in self.names])
        hz = s.relaxed_hz + a * (s.active_hz - s.relaxed_hz)
        w = 2.0 * math.pi * hz
        self.omega2.assign((w * w).astype(np.float32))
        self.damp.assign((2.0 * s.damping_ratio * w).astype(np.float32))
        self._act = dict(activation or {})

    def set_pose(self, world: np.ndarray, activation: dict[str, float] | None = None) -> None:
        """Targets for the next frame: posed joint world matrices (J, 4, 4)."""
        world = np.asarray(world, np.float64)
        self._held = self._posed and np.array_equal(world, self._world) and dict(activation or {}) == self._act
        if self._held and self.asleep:
            return  # nothing to do: every target is what it was
        self.asleep = False
        if not self._held:
            self._quiet = 0.0
        kin = self.field.kinematic_knots(world).reshape(-1, 3).astype(np.float32)
        ba, bb, _ = self.field.bone_rows(world)
        if self._posed:
            wp.copy(self.kin0, self.kin1)
            wp.copy(self.a0, self.a1)
            wp.copy(self.b0, self.b1)
        self.kin1.assign(kin)
        if self.n_bones:
            self.a1.assign(np.asarray(ba, np.float32))
            self.b1.assign(np.asarray(bb, np.float32))
        if not self._posed:  # first frame: start on the targets, no jump
            wp.copy(self.kin0, self.kin1)
            wp.copy(self.x, self.kin1)
            if self.n_bones:
                wp.copy(self.a0, self.a1)
                wp.copy(self.b0, self.b1)
            self._posed = True
        self.set_activation(activation)
        self._world = world
        r = self.settings.cull_refresh
        if self.P and (self.frame == 0 or not r or self.frame % r == 0):
            self.refresh_candidates()
        # contact uses this pose's radii (activation thickens the belly before it moves)
        self.radius.assign(self.field.at_pose(world, activation).knot_radii.reshape(-1).astype(np.float32))

    def refresh_candidates(self) -> None:
        """Rebuild each knot's lists of nearby bone rows and other muscles' knots, around
        where the knots are now and where this frame's bones are."""
        s = self.settings
        self._overflow.zero_()
        wp.launch(predicted, self.P, [self.x, self.kin0, self.kin1], [self.dx], device=self.device)
        if self.n_bones:
            wp.launch(
                bone_candidates,
                self.P,
                [self.dx, self.radius, self.a1, self.b1, self.bone_r, s.bone_margin],
                [self.cand, self.ncand, self._overflow],
                device=self.device,
            )
        if s.muscle_contact:
            self.grid.build(self.dx, max(2.0 * self.max_radius, 1e-3))
            wp.launch(
                muscle_candidates,
                self.P,
                [self.grid.id, self.dx, self.radius, self.muscle, self.reach, s.muscle_margin],
                [self.mcand, self.nmcand, self._overflow],
                device=self.device,
            )
        self.candidates_overflow = int(self._overflow.numpy()[0])

    def step(self, sub: int) -> None:
        s = self.settings
        n = max(int(s.substeps), 1)
        dt = 1.0 / (s.fps * n)
        t = (sub + 1) / n
        dev, P = self.device, self.P
        wp.launch(
            predict,
            P,
            [self.x, self.v, self.x_prev, self.inv_mass, self.kin0, self.kin1, t, wp.vec3(*s.gravity), dt],
            device=dev,
        )
        wp.launch(
            shape_spring,
            P,
            [self.x, self.inv_mass, self.kin0, self.kin1, self.muscle, self.omega2, t, dt],
            device=dev,
        )
        wp.launch(
            spacing_chain,
            self.M,
            [
                self.x,
                self.inv_mass,
                self.kin0,
                self.kin1,
                self.start,
                self.count,
                t,
                s.spacing_stiffness,
                s.spacing_passes,
            ],
            device=dev,
        )
        for _ in range(s.contact_passes):
            if s.muscle_contact:
                wp.launch(
                    muscle_contact,
                    P,
                    [self.x, self.inv_mass, self.radius, self.rest_x, self.rest_r, self.mcand, self.nmcand],
                    [self.dx],
                    device=dev,
                )
                wp.launch(apply_dx, P, [self.x, self.dx], device=dev)
            if s.bone_contact and self.n_bones:
                wp.launch(
                    bone_contact,
                    P,
                    [
                        self.x,
                        self.inv_mass,
                        self.radius,
                        self.rest_x,
                        self.rest_r,
                        self.rest_a,
                        self.rest_b,
                        self.a0,
                        self.b0,
                        self.a1,
                        self.b1,
                        self.bone_r,
                        self.cand,
                        self.ncand,
                        t,
                    ],
                    device=dev,
                )
        wp.launch(
            update_velocity,
            P,
            [self.x, self.x_prev, self.v, self.kin0, self.kin1, self.muscle, self.damp, s.fps, dt],
            device=dev,
        )

    def step_frame(self) -> None:
        """All substeps of one frame."""
        s = self.settings
        if self.asleep:
            self.frames_asleep += 1
            self.frame += 1
            return
        if self.P:
            for sub in range(max(int(s.substeps), 1)):
                self.step(sub)
        self.frame += 1
        if s.sleep and self._held and self.P:
            fastest = float(np.sqrt((self.v.numpy().astype(np.float64) ** 2).sum(1).max()))
            self._quiet = self._quiet + 1.0 / s.fps if fastest < s.sleep_speed else 0.0
            if self._quiet >= s.quiet_time:
                self.asleep = True
                self.v.zero_()

    def posed(self):
        """The posed muscle field with the simulated knots (``PosedField``)."""
        return self.field.at_pose(self._world, self._act, self.knots())

    def reset(self) -> None:
        self._posed = False
        self.v.zero_()
        self.frame = 0
        self.asleep = False
        self._held = False
        self._quiet = 0.0

    # ---- results
    def knots(self) -> np.ndarray:
        """Simulated knots (M, T, 3), world space."""
        return self.x.numpy().astype(np.float64).reshape(self.M, self.T, 3)

    def kinematic(self) -> np.ndarray:
        return self.kin1.numpy().astype(np.float64).reshape(self.M, self.T, 3)

    def velocities(self) -> np.ndarray:
        return self.v.numpy().astype(np.float64).reshape(self.M, self.T, 3)

    def bone_penetration(self) -> np.ndarray:
        """Per knot (M, T): metres deeper into any bone than that knot sat in it at rest,
        checked against every bone row (not only the candidates)."""
        if not self.n_bones or not self.P:
            return np.zeros((self.M, self.T))
        out = wp.zeros(self.P, dtype=float, device=self.device)
        wp.launch(
            bone_penetration_kernel,
            self.P,
            [self.x, self.radius, self.rest_x, self.rest_r, self.rest_a, self.rest_b, self.a1, self.b1, self.bone_r],
            [out],
            device=self.device,
        )
        pen = out.numpy()
        pen[self.pinned.reshape(-1)] = 0.0
        return pen.reshape(self.M, self.T).astype(np.float64)

    def muscle_penetration(self) -> np.ndarray:
        """Per knot (M, T): metres deeper into another muscle than that pair overlapped at rest."""
        if not self.P:
            return np.zeros((self.M, self.T))
        out = wp.zeros(self.P, dtype=float, device=self.device)
        self.grid.build(self.x, max(2.0 * self.max_radius, 1e-3))
        wp.launch(
            muscle_penetration_kernel,
            self.P,
            [self.grid.id, self.x, self.radius, self.rest_x, self.rest_r, self.muscle, self.reach],
            [out],
            device=self.device,
        )
        pen = out.numpy()
        pen[self.pinned.reshape(-1)] = 0.0
        return pen.reshape(self.M, self.T).astype(np.float64)

    def memory_bytes(self) -> int:
        """Device memory of the solver's own arrays."""
        arrays = [
            self.x, self.x_prev, self.v, self.kin0, self.kin1, self.dx, self.inv_mass, self.radius,
            self.muscle, self.rest_x, self.rest_r, self.rest_a, self.rest_b, self.start, self.count,
            self.omega2, self.damp,
            self.a0, self.b0, self.a1, self.b1, self.bone_r, self.cand, self.ncand, self.mcand, self.nmcand,
        ]  # fmt: skip
        return int(sum(a.capacity for a in arrays))

    def stats(self) -> dict:
        return {"muscles": self.M, "knots": self.P, "bones": self.n_bones, "bytes": self.memory_bytes()}
