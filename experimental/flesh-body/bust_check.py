# SPDX-License-Identifier: GPL-3.0-or-later
"""How far a breast travels on the chest in walking and running, against measurements (Norris 2020, PMC7365429: vertical
range walking 3.6 / 2.6 / 1.4 cm and running 6.7 / 4.6 / 2.7 cm for bare, low and high support, larger breasts).
Solves the chest only: the tissue round the breasts, its cut edge carried by the bones."""

import argparse
import pickle

import numpy as np

from orrunfx.flesh import bust
from orrunfx.flesh.bust import NAMES
from orrunfx.flesh.model import TissueModel, TissueSettings
from orrunfx.solid.core import SolidCore

FPS, PARTS = 24.0, 4
GAITS = {"walk": (2.0, 0.020), "run": (2.7, 0.043)}  # steps a second, half the trunk's up and down [m]


def chest_only(t: dict, reach: float = 0.05) -> dict:
    """The arrays of the tissue within ``reach`` of the breasts."""
    from scipy.spatial import cKDTree

    c = t["x"][t["tet"]].mean(1)
    keep = cKDTree(c[t["breast"].any(1)]).query(c)[0] < reach
    out = {k: (v[keep] if getattr(v, "ndim", 0) and len(v) == len(keep) else v) for k, v in t.items()}
    used, other = (np.zeros(len(t["x"]), bool) for _ in range(2))
    used[t["tet"][keep]], other[t["tet"][~keep]] = True, True
    new = np.cumsum(used) - 1
    hold = np.where(other & (t["hold"] == 0), 100, t["hold"])
    out |= {k: t[k][used] for k in ("x", "carry", "apart", "breast_deep")} | {"hold": hold[used], "tet": new[out["tet"]], "rim": np.zeros(0, int)}
    tri = t["tri"][used[t["tri"]].all(1)]
    return out | {"tri": new[tri], "rim_w": t["rim_w"][:0]}


def travel(model: TissueModel, gait: str, seconds: float = 1.6) -> dict:
    hz, amp = GAITS[gait]
    s, b_ = model.settings, model.bust
    c = SolidCore(model.m)
    c.newton_steps, c.cg_iterations, c.carry, c.cmesh_mu = s.newton, s.cg, True, 0.0
    c.rest_min, c.contact_k = 0.012, 4000.0
    b_.start()
    tip = [np.argmin(np.where(b_.near[:, i] > 0.5, model.x[:, 1], 9)) for i in range(2)]
    at = lambda time: amp * np.sin(2 * np.pi * hz * time) * min(time * hz / 2, 1)  # noqa: E731
    x, nodes, rows, J = model.x, model.x, [], []
    up = np.array([0, 0, 1.0])
    dt = 1 / FPS / PARTS
    for k in range(int(seconds * FPS) * PARTS):
        a, b = x + at(k * dt) * up, x + at((k + 1) * dt) * up
        c.set_kinematic(a, b)
        c.set_external_forces(b_.carry(c, nodes, a, b, dt, np.eye(3), np.eye(3)))
        c.step(dt, max(1, s.substeps // PARTS))
        if k % PARTS == PARTS - 1:
            nodes = c.positions().astype(float)
            rows.append((nodes - b)[tip])
            J.append(model.J(nodes).min())
    c.close()
    r = np.array(rows)[int(0.8 * FPS):]
    d = nodes - b
    return {"up": np.ptp(r[..., 2], 0) * 100, "forward": np.ptp(r[..., 1], 0) * 100, "shift": r.mean(0)[:, 2] * 100, "J": min(J), "still": float(np.abs(d[model.hold > 0]).max())}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("tissue")
    a.add_argument("fit")
    a.add_argument("--set", nargs="*", default=[], help="size=1.2 support=0.5 ... for both breasts")
    a.add_argument("--tune", nargs="*", default=[], help="TISSUE=250 SKIN=25 ...: numbers of flesh/bust.py to try")
    a.add_argument("--gaits", default="walk,run")
    a = a.parse_args()
    with open(a.fit, "rb") as f:
        F, r, *_ = pickle.load(f)
    for k, v in (q.split("=") for q in a.tune):
        setattr(bust, k, type(getattr(bust, k))(float(v)) if not isinstance(getattr(bust, k), tuple) else tuple(float(q) for q in v.split(",")))
    part = {k: float(v) for k, v in (q.split("=") for q in a.set)}
    with np.load(a.tissue) as d:
        t = chest_only({k: d[k] for k in d.files})
    m = TissueModel(t, F.shapes, r.joints, r.bind, t["rim_w"], TissueSettings.of({"cell": 0.012, "parts": {n: part for n in NAMES}}))
    for g in a.gaits.split(","):
        q = travel(m, g)
        print(a.tune, part, len(m.tet), "pieces", "ml", np.round(np.array(m.bust.volume) * 1e6), g, "up cm", q["up"].round(2), "forward", q["forward"].round(2),
              "shift", q["shift"].round(2), "least volume", round(q["J"], 2), flush=True)
