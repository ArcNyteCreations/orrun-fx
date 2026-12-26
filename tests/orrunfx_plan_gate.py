# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate A1 (docs/characters/anatomical-rig.md): any body plan builds into anatomy that works.

``plan_report(name)`` builds a template, runs the anatomy validator and measures every grown
muscle's moment arm across its whole range of motion.
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from orrunfx.character.core.anatomy_rules import check_character, moment_arm
from orrunfx.character.core.rig.plans import build_plan

THRESHOLDS = {
    "max_errors": 0,
    "max_build_s": 10.0,
    "max_validate_s": 30.0,
    "max_arm_flips": 0,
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
