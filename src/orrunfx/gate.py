# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase-1 gate: rigid boxes in a water tank, built and run through MCP calls only.

    python -m orrunfx.gate [--seconds 10] [--device cuda:0] [--usd out.usda]

Prints each check and exits non-zero if any fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import numpy as np


async def _call(server, name, args=None):
    r = await server.call_tool(name, args or {})
    if r.is_error:
        raise RuntimeError(f"{name} failed: {r.content}")
    return r.structured_content["result"] if r.structured_content else None


async def run_gate(seconds: float = 10.0, device: str | None = None, usd: str | None = None, spacing: float = 0.05):
    from .mcp.server import create_server

    server = create_server()
    t0 = time.time()
    await _call(server, "new_scene", {"preset": "fluid_tank_gate", "params": {"spacing": spacing, "device": device}})
    await _call(server, "set_settings", {"params": {"repeatable": True}})  # the gate is a film-cache run
    if usd:
        await _call(server, "start_recording")
    frames = int(round(seconds * 24))
    stats = await _call(server, "step", {"frames": frames})
    if usd:
        await _call(server, "export_cache", {"path": usd})
    elapsed = time.time() - t0
    return server.engine, stats, elapsed


def check(engine, stats) -> list[tuple[str, bool, str]]:
    sim = engine.sim
    scene = engine.scene
    water = sim.solvers["liquid"]
    rigid = sim.solvers["rigid"]
    x = water.positions()[water.flags() == 0]
    surface = float(np.percentile(x[:, 2], 98)) + water.particle_radius()
    z = {k: v["position"][2] for k, v in stats["rigid"]["bodies"].items()}
    he = {b.name: b.half_extents[2] for b in scene.rigid_boxes}
    lo, hi = np.array(scene.tank.lo), np.array(scene.tank.hi)
    out = []
    out.append(("light box floats (top above surface)", z["light"] + he["light"] > surface, f"top {z['light'] + he['light']:.3f} m, surface {surface:.3f} m"))
    # as heavy as water it has no level of its own: it drifts, and one that comes up shows its top for a moment
    out.append(("neutral box stays submerged off the floor",
                z["neutral"] - he["neutral"] > 0.05 and z["neutral"] + 0.25 * he["neutral"] < surface,
                f"centre {z['neutral']:.3f} m"))  # fmt: skip
    out.append(("heavy box sinks to the floor", z["heavy"] - he["heavy"] < 0.05, f"bottom {z['heavy'] - he['heavy']:.3f} m"))
    out.append(("ordering light > neutral > heavy", z["light"] > z["neutral"] > z["heavy"], json.dumps({k: round(v, 3) for k, v in z.items()})))
    inside_tank = np.all((x >= lo - 1e-4) & (x[:, :2] <= hi[:2] + 1e-4).all(1)[:, None], axis=1)
    out.append(("no water leaves the tank", bool(inside_tank.all()), f"{int((~inside_tank).sum())} outside"))
    q = rigid.body_transforms()
    inside = 0
    for i, b in enumerate([b for b in scene.rigid_boxes]):
        c, quat = q[i, :3], q[i, 3:]
        lp = _rotate_inv(quat, x - c)
        inside += int(np.all(np.abs(lp) < np.array(b.half_extents) - 0.25 * water.c.dx, axis=1).sum())
    out.append(("no water inside rigid bodies", inside == 0, f"{inside} particles"))
    # the level the poured water and what the boxes push aside come to
    pool = scene.liquid_bodies[0]
    area = float(np.prod(hi[:2] - lo[:2]))
    aside = sum(min(b.density / pool.density, 1.0) * 8 * float(np.prod(b.half_extents)) for b in scene.rigid_boxes)
    level = float(np.prod(np.subtract(pool.hi, pool.lo))) / area + aside / area
    out.append(("the water keeps its volume (level within a cell)", abs(surface - level) < water.c.dx, f"{surface:.3f} m, {level:.3f} m expected"))
    return out


def _rotate_inv(q, v):
    # rotate vectors v by the inverse of quaternion q = (x, y, z, w)
    u, w = np.array(q[:3]), q[3]
    u = -u
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--usd", default=None, help="write the run as a .usda cache")
    ap.add_argument("--spacing", type=float, default=0.05)
    a = ap.parse_args(argv)
    engine, stats, elapsed = asyncio.run(run_gate(a.seconds, a.device, a.usd, a.spacing))
    print(f"device {stats['device']}, {stats['liquid']['particles']} particles, {a.seconds:g} s simulated in {elapsed:.1f} s")
    ok = True
    for name, passed, detail in check(engine, stats):
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")
    print("GATE PASSED" if ok else "GATE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
