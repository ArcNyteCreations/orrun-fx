# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate A7 "drag a control": one Pose tool update, timed part by part (Orrastra docs/characters/anatomical-rig.md).

A drag update is what the app does each mouse move: a few warm-started IK steps toward the control's target
(``control.solve``, ``DRAG_ITERS``), the reach colours (``control.reach``) and the live flesh at the crowd tier
(the kinematic muscle and fat field posed, the skin read back). Drawing the body is the viewport's cost and is
not timed here. The gate is 16 ms per update for the full human on a 4090; a CPU only reports.
"""

from __future__ import annotations

import time

import numpy as np

DRAG_ITERS = 6  # Orrastra app/rig_controls.py: IK steps per mouse move
GATE_MS = 16.0


def _hand(lim) -> str:
    names = lim.sk.joints
    for want in ("hand.l", "hand_l", "l_hand", "lefthand", "l_wrist", "hand"):
        hits = [n for n in names if want in n.lower().replace(" ", "")]
        if hits:
            return min(hits, key=len)  # "l_wrist", not "l_wrist_twist"
    has = {int(j) for j in lim._dof_joint}
    ends = [j for j in range(lim.J) if lim.parents[j] in has and not any(lim.parents[c] == j for c in range(lim.J))]
    return names[ends[0]]


def drag_gate(ch=None, device: str = "cpu", steps: int = 40, warm: int = 5) -> dict:
    """Time ``steps`` drag updates of a hand control on ``ch`` (default: the full Z-Anatomy human) on ``device``.
    Returns per-part medians in ms (``ik_ms``, ``reach_ms``, ``flesh_ms``, ``total_ms``) and the gate."""
    import warp as wp

    from ..flesh.pose import world_from_spec
    from ..flesh.solver import FleshSettings, FleshSolver
    from . import control
    from .limits import JointLimits

    if ch is None:
        from ..full_body import zanatomy_body

        ch = zanatomy_body()
    lim = JointLimits(ch)
    sol = FleshSolver(FleshSettings.preset("crowd"))
    sol.build(ch, device, sheet=getattr(ch, "sheet", None))
    hand = _hand(lim)
    q = np.zeros(lim.D)
    _, tr = lim.world(q[None])
    start = tr[0, lim.sk.index(hand)].copy()
    parts: dict[str, list[float]] = {"ik_ms": [], "reach_ms": [], "flesh_ms": [], "total_ms": []}
    for i in range(warm + steps):
        a = 2.0 * np.pi * i / max(steps, 1)
        target = start + 0.12 * np.array([0.0, -np.sin(a), 1.0 - np.cos(a)])
        t0 = time.perf_counter()
        q = control.solve(lim, [control.Goal(hand, tuple(target), chain=2)], q, iters=DRAG_ITERS, starts=0).q
        t1 = time.perf_counter()
        control.reach(lim, q)
        t2 = time.perf_counter()
        sol.set_pose(world_from_spec(ch, control.euler_of(lim, q)))
        sol.step_frame()
        np.asarray(sol.points())
        wp.synchronize_device(device)
        t3 = time.perf_counter()
        if i >= warm:
            for k, v in (("ik_ms", t1 - t0), ("reach_ms", t2 - t1), ("flesh_ms", t3 - t2), ("total_ms", t3 - t0)):
                parts[k].append(1000.0 * v)
    out = {k: round(float(np.median(v)), 2) for k, v in parts.items()}
    out.update(device=device, joints=lim.J, dofs=lim.D, control=hand, gate_ms=GATE_MS,
               passed=out["total_ms"] < GATE_MS)  # fmt: skip
    return out


__all__ = ["GATE_MS", "drag_gate"]
