# SPDX-License-Identifier: GPL-3.0-or-later
"""Damage that simulations leave on field parts (docs/FIELD_MODELING.md, FS1b).

A shot is simulated on a private copy of the scene; every hit on a piece of a part made from a field (Field to
Physical) and every piece that burned becomes a timed damage edit in the part's own rest frame, so the field,
and every mesh, splat and collider made from it later, keeps what happened:

* **dents** where something hit a ductile part (metals) or crushed a wood part: the energy the hit took out,
  shared between the two sides by how soft they are, is spent pushing material in at the part's flow stress
  (``E = sigma * volume``); the dent's volume sets its depth and width (a shallow dish, 0.15 deep per radius,
  deeper and wider for bigger hits). Brittle parts (glass, stone, concrete) break instead and get no dents.
* **holes** where a small, fast body (a bullet: under 3 cm, over 80 m/s) hit: straight through the wall when
  its energy beats the work to shear a plug out of it, a blind hole that deep otherwise.
* **scorch** on every piece that caught fire, from the frame it lit, as strong as its char is deep.

Hits come from the same contact finding the sound engine uses (audio/modal/bridge.py ``events_from_motion``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BULLET_SPEED = 80.0  # m/s: faster small bodies punch holes (rigid bodies are capped at 100 m/s)
BULLET_SIZE = 0.03  # m: the widest calibre that counts as a bullet
DENT_SHAPE = 0.15  # depth per radius of a dent's dish
MIN_DENT = 1e-4  # m: shallower dents are not kept
MIN_SPEED = 0.5  # m/s: slower touches (resting, rocking) leave nothing


@dataclass
class SimDamage:
    edits: dict[str, list[dict]] = field(default_factory=dict)  # part -> edits in its rest frame
    hits: int = 0  # impacts on field parts that were looked at
    skipped: list[str] = field(default_factory=list)  # why some hits left nothing


def flow_stress(m) -> float:
    """The stress at which a material gives way under a dent [Pa]: yield for metals, crushing across the grain
    for wood (a quarter of its crushing strength along it); 0 for brittle materials (they break instead)."""
    if m.behaviour == "ductile":
        return float(m.yield_stress or 0.6 * m.tensile)
    if m.behaviour == "splinter":
        return 0.25 * float(m.compressive)
    return 0.0


def dent_size(energy: float, sigma: float, reach: float) -> tuple[float, float]:
    """(radius, depth) of the dish that ``energy`` pushes in at flow stress ``sigma``: volume = E / sigma,
    a dish of volume pi R^2 d / 3 with d = DENT_SHAPE R, never wider than ``reach``."""
    vol = energy / sigma
    R = (3.0 * vol / (np.pi * DENT_SHAPE)) ** (1.0 / 3.0)
    if R > reach:
        R = reach
        d = min(3.0 * vol / (np.pi * R * R), 0.5 * R)
    else:
        d = DENT_SHAPE * R
    return float(R), float(d)


def damage_from_sim(scene, parts: dict[str, str], seconds: float, field_of=None) -> SimDamage:
    """Simulate ``scene`` (a private copy is made) for ``seconds`` and collect the damage on the breakables named
    in ``parts`` (breakable name -> field part). ``field_of(part)`` gives a part's field for holes (rays find
    where a bullet leaves the wall); without it bullets make blind holes."""
    from ..audio.modal.bridge import MotionSettings, events_from_motion, mass_of
    from ..core.simulation import Simulation
    from ..destruction.cuts import cuts_of
    from ..destruction.build import break_up, material_of
    from ..destruction.materials import structural
    from ..destruction.sound import bake

    scene = type(scene).from_dict(scene.to_dict())
    sim = Simulation(scene)
    r = sim.solvers.get("rigid")
    out = SimDamage()
    if r is None:
        out.skipped.append("the scene has no rigid pieces to simulate")
        return out
    fps = float(scene.settings.fps)
    gas = sim.solvers.get("gas")
    burner = getattr(gas, "burner", None) if gas is not None else None
    frames, cuts = [r.body_transforms().copy()], [cuts_of(r)]
    # body speeds at the start of every frame: a bullet crosses its whole path inside one frame, so the speed
    # the frame-by-frame contact finding sees is far too low
    vel = [r.state_0.body_qd.numpy()[:, :3].copy() if r.model.body_count else np.zeros((0, 3))]
    lit: dict[int, tuple[int, float]] = {}  # body -> (first frame alight, deepest char)
    n = max(1, int(round(seconds * fps)))
    for f in range(1, n + 1):
        sim.step()
        frames.append(r.body_transforms().copy())
        cuts.append(cuts_of(r))
        vel.append(r.state_0.body_qd.numpy()[:, :3].copy() if r.model.body_count else np.zeros((0, 3)))
        if burner is not None and "rigid" in burner.sets:  # either gas engine (Warp or simkit)
            a, ch = burner.alight("rigid"), burner.char("rigid")
            for b in np.flatnonzero(a):
                first = lit.get(int(b), (f, 0.0))[0]
                lit[int(b)] = (first, max(float(ch[b]), lit.get(int(b), (f, 0.0))[1]))
    baked = bake(scene, frames, fps, floor=True, cuts=cuts)
    objs = {o.name: o for o in baked.objects}
    mats = {b.name: material_of(b) for b in scene.breakables}
    sizes = {o.name: max(o.size(), 1e-3) for o in baked.objects}
    # the rigid solver's body order: rigid boxes, then each breakable's pieces, then the parts of those that broke again
    # (as in bake, which numbers a part from its breakable's first body)
    first = {b.name: i for i, b in enumerate([b for b in scene.rigid_boxes if b.solver == "rigid"])}
    n_bodies = len(first)
    for b in [b for b in scene.breakables if b.solver == "rigid"]:
        first[b.name] = n_bodies
        n_bodies += len(break_up(b).pieces)
    index = {}
    for o in baked.objects:
        if o.name != "ground":
            head, _, k = o.name.rpartition("/")
            index[o.name] = first[head] + int(k) if head else first[o.name]
    name_of = {i: name for name, i in index.items()}

    def before(name: str, t: float) -> tuple[int, np.ndarray]:
        """The frame that starts the step a hit happened in, and the body's velocity then."""
        f = int(np.clip(np.floor(t * fps + 1e-9), 0, len(vel) - 1))
        i = index.get(name)
        return f, (vel[f][i].astype(np.float64) if i is not None and i < len(vel[f]) else np.zeros(3))

    def owner(name: str) -> str | None:
        br = name.split("/")[0]
        return br if br in parts else None

    def stress(name: str) -> float:
        br = name.split("/")[0]
        if br in mats:
            return flow_stress(mats[br])
        if name == "ground":
            return flow_stress(structural("concrete")) or 3.0e7
        return 2.5e8  # a rigid box: as hard as mild steel

    events = events_from_motion(baked, MotionSettings(surface_samples=600, impact_speed=MIN_SPEED)).events
    for ev in events:
        if ev.kind != "impact":
            continue
        sides = [(ev.a, ev.b, ev.local_a, ev.normal_local_a), (ev.b, ev.a, ev.local_b, ev.normal_local_b)]
        energy = 0.5 * abs(ev.impulse) * ev.normal_speed  # what the hit took out along its normal
        sa, sb = stress(ev.a), stress(ev.b)
        soft = {ev.a: 1.0 / sa if sa > 0 else 0.0, ev.b: 1.0 / sb if sb > 0 else 0.0}
        total = sum(soft.values()) or 1.0
        for me, other, local, nloc in sides:
            br = owner(me)
            if br is None or local is None or nloc is None:
                continue
            out.hits += 1
            o = objs[me]
            M0 = o.matrices[0]
            at = M0[:3, :3] @ np.asarray(local) + M0[:3, 3]  # where it was hit, in the part's rest frame
            push = M0[:3, :3] @ np.asarray(nloc)  # into the part
            frame = float(round(ev.time * fps))
            part = parts[br]
            mat = mats[br]
            fb, vb = before(other, ev.time)
            v_in = max(ev.normal_speed, float(np.linalg.norm(vb)))
            if other in objs and _calibre(objs[other]) <= BULLET_SIZE and v_in >= BULLET_SPEED:
                # the bullet's own line: its centre and velocity at the start of that step, in the part's rest frame
                b_ = objs[other]
                Mb, Mp = b_.matrices[fb], o.matrices[fb]
                back = M0 @ np.linalg.inv(Mp)  # world at that frame -> the part's rest frame
                c = back[:3, :3] @ (Mb[:3, :3] @ b_.centroid() + Mb[:3, 3]) + back[:3, 3]
                ke = 0.5 * mass_of(b_) * v_in * v_in
                d = back[:3, :3] @ (vb if np.linalg.norm(vb) > 0 else push)
                e = _hole(field_of(part) if field_of else None, c, d, _calibre(b_), ke, mat)
                if e is not None:
                    out.edits.setdefault(part, []).append({**e, "frame": frame})
                continue
            sigma = flow_stress(mat)
            if sigma <= 0:
                continue  # brittle: it breaks, it does not dent
            share = energy * soft[me] / total
            R, d = dent_size(share, sigma, 0.5 * min(sizes[me], sizes.get(other, sizes[me])))
            if d < MIN_DENT:
                continue
            out.edits.setdefault(part, []).append({"kind": "dent", "tool": "impact", "at": at.tolist(),
                                                   "direction": push.tolist(), "radius": R, "depth": d,
                                                   "frame": frame})
    for b, (f0, depth) in sorted(lit.items()):
        if b not in name_of:
            continue
        name = name_of[b]
        br = owner(name)
        if br is None:
            continue
        o = objs[name]
        M0 = o.matrices[0]
        c = M0[:3, :3] @ o.centroid() + M0[:3, 3]
        burnout = 0.5 * float(np.min(np.ptp(o.vertices, axis=0)))
        strength = float(np.clip(0.4 + 0.6 * depth / max(burnout, 1e-6), 0.0, 1.0))
        out.edits.setdefault(parts[br], []).append({"kind": "scorch", "tool": "torch", "at": c.tolist(),
                                                    "radius": 0.6 * sizes[name], "strength": strength,
                                                    "frame": float(f0)})
    return out


def _calibre(o) -> float:
    """A bullet's width: the middle one of its three extents (a slug flies point first)."""
    return float(np.sort(np.ptp(o.vertices, axis=0))[1])


def _hole(f, at, push, calibre, energy, mat) -> dict | None:
    """A bullet hole made by a bullet flying from ``at`` along ``push``: through the wall if ``energy`` beats shearing a plug out of it
    (the plug's side, pi d t, sheared at 0.6 of the ultimate strength over half the thickness), else blind."""
    from .damage import bullet, ray_through

    push = push / np.linalg.norm(push)
    start = at
    if f is None:
        return {"kind": "cut", "tool": "bullet", "radius": 0.5 * calibre,
                "points": [start.tolist(), (at + 2.0 * calibre * push).tolist()]}
    entry, exit_ = ray_through(f, start, push)
    if entry is None:
        return None
    t = float(np.linalg.norm(exit_ - entry)) if exit_ is not None else 4.0 * calibre
    tau = 0.6 * float(mat.tensile)
    plug = tau * np.pi * calibre * t * 0.5 * t
    if energy >= plug:
        e = bullet(f, start, push, calibre, through=True)
    else:
        e = bullet(f, start, push, calibre, through=False, depth=max(t * energy / plug, 0.5 * calibre))
    e.pop("entry", None)
    e.pop("exit", None)
    return e
