# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate A1 (docs/characters/anatomical-rig.md): any body plan builds into anatomy that works.

``plan_report(name)`` builds a template, runs the anatomy validator and measures every grown
muscle's moment arm across its whole range of motion. ``limb_flesh(...)`` runs the fat and skin
sim on a creature's limb through a fast move and a dead stop, and measures it with the same
numbers as the phase 3 flesh gate (slides, jiggles, settles, no jitter, stable).
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from orrunfx.character.core.anatomy_rules import check_character, moment_arm
from orrunfx.character.core.muscles import pose_world
from orrunfx.character.core.rig.plans import build_plan

THRESHOLDS = {
    "max_errors": 0,
    "max_build_s": 10.0,
    "max_validate_s": 30.0,
    "max_arm_flips": 0,
}

FLESH_THRESHOLDS = {
    "max_stretch_ratio": 0.6,
    "min_slide_mm": 1.0,
    "min_jiggle_mm": 1.0,
    "max_settle_s": 1.0,
    "max_jitter_mm": 0.01,
    "max_anchor_dist_mm": 30.0,
}


def arm_flips(ch, samples: int = 7) -> list[str]:
    """Grown muscles whose moment arm about their own degree of freedom changes sign (or drops
    under 1 mm) somewhere in its range: ``<joint>_<dof>_<pos|neg>`` names say which way it pulls."""
    specs = {s.joint: s for s in ch.joint_specs}
    bad = []
    for m in ch.muscles:
        js = specs.get(m.insertion_joint)
        dof = next((d for d in js.dofs if m.group.startswith(d.name + "_")), None) if js else None
        if dof is None:
            continue
        want = 1.0 if m.group.endswith("_pos") else -1.0
        for at in np.linspace(dof.min_deg, dof.max_deg, samples):
            if want * moment_arm(ch, m, m.insertion_joint, dof.name, at=float(at)) < 0.001:
                bad.append(f"{m.name} at {dof.name} {at:.0f} deg")
                break
    return bad


def plan_report(name: str, thresholds: dict | None = None, **kw) -> dict:
    th = {**THRESHOLDS, **(thresholds or {})}
    t0 = time.perf_counter()
    plan = build_plan(name, **kw)
    t1 = time.perf_counter()
    ch = plan.character
    issues = check_character(ch)
    t2 = time.perf_counter()
    errors = [i for i in issues if i.severity == "error"]
    codes = Counter(i.code for i in issues)
    flips = arm_flips(ch)
    m = {
        "joints": len(ch.skeleton.joints),
        "dofs": sum(len(s.dofs) for s in ch.joint_specs),
        "muscles": len(ch.muscles),
        "skin_points": len(ch.body.points),
        "build_s": t1 - t0,
        "validate_s": t2 - t1,
        "errors": len(errors),
        "unactuated": codes.get("dof_unactuated", 0) + codes.get("dof_weak", 0),
        "through_bone": codes.get("muscle_through_bone", 0),
        "arm_flips": len(flips),
        "warnings": {k: v for k, v in codes.items() if k not in {i.code for i in errors}},
    }
    checks = {
        "validator_clean": m["errors"] <= th["max_errors"],
        "every_dof_both_ways": m["unactuated"] == 0,
        "arms_keep_sign": m["arm_flips"] <= th["max_arm_flips"],
        "no_muscle_through_bone": m["through_bone"] == 0,
        "build_time": m["build_s"] <= th["max_build_s"],
        "validate_time": m["validate_s"] <= th["max_validate_s"],
    }
    return {
        "plan": name,
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": m,
        "errors": [f"{i.code} {i.path}: {i.message}" for i in errors],
        "arm_flips": flips,
        "thresholds": th,
        "character": ch,
        "plan_object": plan,
    }


def _ease(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def limb_flesh(
    name: str = "quadruped",
    moves: dict | None = None,
    region_joints: tuple[str, ...] = ("shoulder.L",),
    move_s: float = 0.3,
    hold_s: float = 1.5,
    tail_s: float = 0.5,
    voxel: float = 0.016,
    device: str | None = None,
    thresholds: dict | None = None,
    settings=None,
) -> dict:
    """Fat and skin on a creature limb: swing the joints in ``moves`` ({joint: {dof: degrees}}) in
    ``move_s``, stop dead, hold; measure the skin over ``region_joints``."""
    import warp as wp

    from orrunfx.character.core.flesh.gate import edge_strain
    from orrunfx.character.core.flesh.solver import FleshSettings, FleshSolver, glued, mesh_edges

    th = {**FLESH_THRESHOLDS, **(thresholds or {})}
    moves = moves or {"shoulder.L": {"flex": 35.0}, "elbow.L": {"flex": 45.0}}
    ch = build_plan(name, voxel=voxel).character
    s = settings or FleshSettings()
    sol = FleshSolver(s)
    sol.build(ch, device)
    edges = mesh_edges(ch.body.face_counts, ch.body.face_indices, diagonals=False)
    rest = sol.rest_points
    rest_len = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    sk = ch.skeleton
    want = [sk.index(j) for j in region_joints]
    ji, jw = ch.body.joint_indices, ch.body.joint_weights
    owned = (np.isin(ji, want) * jw).sum(1)
    region_pts = np.nonzero(owned > 0.8)[0]  # the segment itself, not the creases at its ends
    region = np.isin(edges, region_pts).all(1)
    n_frames = int(round((move_s + hold_s) * s.fps))
    stop = int(np.ceil(move_s * s.fps))
    ke, post = [], []
    sim_s = 0.0
    for f in range(n_frames + 1):
        u = _ease(f / s.fps / move_s)
        world = pose_world(ch, {j: {d: u * v for d, v in dv.items()} for j, dv in moves.items()})
        sol.set_pose(world)
        if f:
            wp.synchronize_device(sol.device)
            ts = time.perf_counter()
            sol.step_frame()
            wp.synchronize_device(sol.device)
            if f > 1:
                sim_s += time.perf_counter() - ts
        x = sol.points()
        v = sol.velocities()
        ke.append(0.5 * float(np.sum(v[region_pts] ** 2)))
        if f >= stop:
            post.append(x)
    x = sol.points()
    g = glued(sol._prims_np, sol.anchors(), sol.depth0, s.normal_blend)
    strain_sim = edge_strain(x, edges, rest_len)[region]
    strain_glued = edge_strain(g, edges, rest_len)[region]
    slide = np.linalg.norm(sol.slide_offsets()[region_pts], axis=1)
    ke = np.array(ke)
    after = ke[stop:]
    peak = after.max() if len(after) else 0.0
    above = np.nonzero(after > 1e-3 * max(peak, 1e-30))[0]
    post = np.array(post)
    jig = np.linalg.norm(post[:, region_pts] - x[None, region_pts], axis=2).max(axis=1)
    tail = post[-int(tail_s * s.fps) - 1 :]
    shake = np.linalg.norm(np.diff(tail, n=2, axis=0), axis=2).max(axis=0)
    m = {
        "particles": len(rest),
        "region_particles": len(region_pts),
        "stretch_ratio": float(strain_sim.mean() / max(strain_glued.mean(), 1e-12)),
        "stretch_glued": float(strain_glued.mean()),
        "stretch_sim": float(strain_sim.mean()),
        "mean_slide_mm": float(slide.mean() * 1e3),
        "jiggle_mm": float(jig.max() * 1e3),
        "settle_s": float((above[-1] + 1) / s.fps if len(above) else 0.0),
        "jitter_mm": float(shake[region_pts].max() * 1e3),
        "max_anchor_dist_mm": float(np.linalg.norm(x - sol.anchors(), axis=1)[region_pts].max() * 1e3),
        "finite": bool(np.isfinite(x).all()),
        "sim_ms_per_frame": sim_s / max(n_frames - 1, 1) * 1e3,
    }
    checks = {
        "slides_not_stretches": m["stretch_ratio"] <= th["max_stretch_ratio"]
        and m["mean_slide_mm"] >= th["min_slide_mm"],
        "jiggles": m["jiggle_mm"] >= th["min_jiggle_mm"],
        "settles": m["settle_s"] <= th["max_settle_s"],
        "no_jitter": m["jitter_mm"] <= th["max_jitter_mm"],
        "stable": m["finite"] and m["max_anchor_dist_mm"] <= th["max_anchor_dist_mm"],
    }
    return {
        "plan": name,
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": m,
        "thresholds": th,
        "device": str(sol.device),
    }
