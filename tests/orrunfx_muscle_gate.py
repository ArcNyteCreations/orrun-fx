# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate A2 (docs/characters/anatomical-rig.md): the muscle rod solver.

- :func:`arm_gate` (CPU, in CI) runs the stub arm: a fast shoulder swing that stops,
  relaxed and with the biceps fully activated, for jiggle, settle and jitter; and a swing
  plus a 110 degree elbow flex for volume and contact.
- :func:`full_body_gate` (by hand on a 4090) times the full Z-Anatomy body.

Jiggle is measured on the biceps' belly knots as their offset from the kinematic path,
relative to where that offset finally settles (contact with bone can hold a belly a few
millimetres off its path at a bent pose; that is contact, not jiggle).
"""

from __future__ import annotations

import time

import numpy as np

from orrunfx.character.core.muscles import MuscleField
from orrunfx.character.core.flesh.gate import pose_at
from orrunfx.character.core.flesh.muscle_sim import MuscleSim, MuscleSimSettings

ARM_THRESHOLDS = {
    "max_volume_error": 0.02,
    "max_bone_mm": 0.5,
    "max_muscle_p99_mm": 1.0,
    "min_overshoot_mm": 2.0,
    "max_settle_s": 0.8,
    "max_active_overshoot_ratio": 0.4,
    "max_jitter_mm": 0.01,
}

BODY_THRESHOLDS = {"max_frame_ms_cuda": 4.0, "max_device_mb": 64.0}

BICEPS = "biceps_brachii.L"


def _jiggle(ch, field, settings, activation: float, swing_deg: float, move_s: float, hold_s: float, device):
    sim = MuscleSim(field, settings, device)
    fps = sim.settings.fps
    m = sim.names.index(BICEPS)
    belly = ~sim.pinned[m]
    act = {BICEPS: activation} if activation else None
    offs, knots = [], []
    for f in range(int(round((move_s + hold_s) * fps)) + 1):
        sim.set_pose(pose_at(ch, f / fps, 0.0, swing_deg, move_s), act)
        sim.step_frame()
        k = sim.knots()
        offs.append((k[m] - sim.kinematic()[m])[belly])
        knots.append(k[m][belly])
    offs = np.array(offs)  # (F, B, 3)
    stop = int(np.ceil(move_s * fps))
    rel = np.linalg.norm(offs - offs[-1], axis=2).max(1)  # (F,)
    after = rel[stop:]
    over = float(after.max())
    moving = np.nonzero(after > 1e-4)[0]
    settle = float((moving[-1] + 1) / fps) if len(moving) else 0.0
    tail = np.array(knots[-int(0.5 * fps) :])
    jitter = float(np.linalg.norm(np.diff(tail, axis=0), axis=2).max()) if len(tail) > 1 else 0.0
    return {"overshoot_mm": over * 1000, "settle_s": settle, "jitter_mm": jitter * 1000, "offset_mm": rel * 1000}


def _contact(ch, field, settings, flex_deg, swing_deg, move_s, hold_s, device):
    sim = MuscleSim(field, settings, device)
    fps = sim.settings.fps
    vol, bone, musc = 0.0, 0.0, 0.0
    free = ~sim.pinned
    for f in range(int(round((move_s + hold_s) * fps)) + 1):
        sim.set_pose(pose_at(ch, f / fps, flex_deg, swing_deg, move_s))
        sim.step_frame()
        pf = sim.posed()
        vd = field.drawn_volume(pf.knots, pf.knot_radii)
        vol = max(vol, float(np.abs(vd / field._m_Vdrawn - 1.0).max()))
        bone = max(bone, float(sim.bone_penetration().max()))
        mp = sim.muscle_penetration()[free]
        musc = max(musc, float(np.percentile(mp, 99)) if mp.size else 0.0)
    return {"volume_error": vol, "bone_mm": bone * 1000, "muscle_p99_mm": musc * 1000, "frame_ms": None}


def arm_gate(
    settings: MuscleSimSettings | dict | None = None,
    device: str | None = "cpu",
    swing_deg: float = 35.0,
    flex_deg: float = 110.0,
    move_s: float = 0.35,
    hold_s: float = 1.5,
    thresholds: dict | None = None,
) -> dict:
    from orrunfx.character.core.stub import stub_arm

    th = {**ARM_THRESHOLDS, **(thresholds or {})}
    ch = stub_arm(splats=False)
    field = MuscleField(ch)
    t0 = time.perf_counter()
    relaxed = _jiggle(ch, field, settings, 0.0, swing_deg, move_s, hold_s, device)
    active = _jiggle(ch, field, settings, 1.0, swing_deg, move_s, hold_s, device)
    contact = _contact(ch, field, settings, flex_deg, swing_deg, move_s, hold_s, device)
    ratio = active["overshoot_mm"] / max(relaxed["overshoot_mm"], 1e-9)
    checks = {
        "volume": contact["volume_error"] <= th["max_volume_error"],
        "bone": contact["bone_mm"] <= th["max_bone_mm"],
        "muscle": contact["muscle_p99_mm"] <= th["max_muscle_p99_mm"],
        "jiggle": relaxed["overshoot_mm"] >= th["min_overshoot_mm"],
        "settle": relaxed["settle_s"] <= th["max_settle_s"],
        "active_firmer": ratio <= th["max_active_overshoot_ratio"],
        "jitter": max(relaxed["jitter_mm"], active["jitter_mm"]) <= th["max_jitter_mm"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "relaxed": {k: v for k, v in relaxed.items() if k != "offset_mm"},
        "active": {k: v for k, v in active.items() if k != "offset_mm"},
        "active_ratio": ratio,
        "contact": contact,
        "relaxed_offset_mm": relaxed["offset_mm"].tolist(),
        "seconds": time.perf_counter() - t0,
        "thresholds": th,
    }


def full_body_gate(
    settings: MuscleSimSettings | dict | None = None,
    device: str | None = None,
    frames: int = 48,
    thresholds: dict | None = None,
) -> dict:
    """Times the muscle solver on the full Z-Anatomy body (both arms swinging, the spine
    bending). By hand on a 4090; on CPU it reports but does not judge the time."""
    import warp as wp

    from orrunfx.character.core.full_body import zanatomy_body
    from orrunfx.character.core.flesh.pose import world_from_spec

    th = {**BODY_THRESHOLDS, **(thresholds or {})}
    ch = zanatomy_body()
    field = MuscleField(ch)
    sim = MuscleSim(field, settings, device)
    joints = ch.skeleton.joints
    moving = [j for j in joints if any(k in j.lower() for k in ("upperarm", "uparm", "clavicle", "spine"))][:6]
    times = []
    for f in range(frames):
        u = 0.5 - 0.5 * np.cos(2 * np.pi * f / max(frames, 1))
        world = world_from_spec(ch, {j: [0.0, 25.0 * u, 0.0] for j in moving})
        sim.set_pose(world)
        wp.synchronize_device(sim.device)
        t = time.perf_counter()
        sim.step_frame()
        wp.synchronize_device(sim.device)
        times.append(time.perf_counter() - t)
    pf = sim.posed()
    vd = field.drawn_volume(pf.knots, pf.knot_radii)
    ms = float(np.median(times[4:]) * 1000) if len(times) > 4 else float(np.median(times) * 1000)
    mb = sim.memory_bytes() / 2**20
    cuda = str(sim.device).startswith("cuda")
    return {
        "device": str(sim.device),
        "muscles": sim.M,
        "knots": sim.P,
        "moving_joints": moving,
        "frame_ms": ms,
        "device_mb": mb,
        "volume_error": float(np.abs(vd / field._m_Vdrawn - 1.0).max()),
        "bone_mm": float(sim.bone_penetration().max() * 1000),
        "muscle_p99_mm": float(np.percentile(sim.muscle_penetration()[~sim.pinned], 99) * 1000),
        "candidates_overflow": sim.candidates_overflow,
        "passed": (ms <= th["max_frame_ms_cuda"] or not cuda) and mb <= th["max_device_mb"],
        "timed": cuda,
        "thresholds": th,
    }
