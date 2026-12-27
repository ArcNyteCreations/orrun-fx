# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the flesh check's numbers come from: the most stretched edges of the shown skin and which step made them, and one
muscle's volume along its length. Numbers only.

    python experimental/flesh-body/where.py body.npz points_key faces_key move [--keep folder] [--muscle "Left plantaris"] ..."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

from orrunfx.flesh.check import run
from orrunfx.flesh.model import skinned
from orrunfx.flesh.shapes import PARTS


def edges(solver, most: int = 14) -> None:
    """After ``run``: edges over 3x with the rig alone, once bound to the flesh, and as shown."""
    s = solver
    rig = skinned(s.rest, s.W, s.world @ s.inv)
    bound = s.bind(s.nodes, rig)
    steps = {"rig": rig, "bind": bound, "shown": s.relax.settle(bound, rig, s.model.settings.smooth)}
    f, names = s.faces, list(s.character.skeleton.joints)
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    ln = {k: np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) for k, p in {"rest": s.rest, **steps}.items()}
    e, ln = e[ln["rest"] > 1e-6], {k: v[ln["rest"] > 1e-6] for k, v in ln.items()}
    # the tissue's own skin nearest to each end, how far it moved, and how much its pieces are stretched
    used = np.unique(s.model.tri)
    tree = KDTree(s.model.x[used])
    for k in steps:
        g = ln[k] / ln["rest"]
        grown = np.where(g > 3, ln[k] - ln["rest"], 0)
        w = np.argsort(-grown)[:most]
        print(f"EDGES {k}: over 3x {(g > 3).sum()}, over 2x {(g > 2).sum()}")
        for i in w[grown[w] > 0]:
            a, b = e[i]
            (na, nb), gap = (used[tree.query(s.rest[[a, b]])[1]], ln["rest"][i])
            far = np.linalg.norm(s.nodes[na] - s.nodes[nb]) - np.linalg.norm(s.model.x[na] - s.model.x[nb])
            print(f"  {1e3 * gap:.1f} mm grew: rig {ln['rig'][i] / gap:.1f}x, bind {ln['bind'][i] / gap:.1f}x, shown {ln['shown'][i] / gap:.1f}x; cover {s.bind.cover[a]:.2f} {s.bind.cover[b]:.2f}; "
                  f"tissue under them moved apart by {1e3 * far:.1f} mm; {names[s.W[a].argmax()]} / {names[s.W[b].argmax()]}")


def muscle(model, nodes, world, name: str, slabs: int = 12) -> None:
    """The volume of a muscle's pieces along it, beside what the bones alone would make of them."""
    w = np.nonzero(model.muscle == model.names.index(name))[0]
    if not len(w):
        print("MUSCLE", name, "has no pieces")
        return
    J, put, vol = (model.J(nodes) / model.wanted)[w], (model.J(model.pose(world)[0]) / model.wanted)[w], model.m.tet_p[w, 9].astype(float)
    z = model.x[model.tet[w]].mean(1)
    t = (z - z.mean(0)) @ np.linalg.svd(z - z.mean(0), full_matrices=False)[2][0]
    held = model.hold[model.tet[w]]
    print(f"MUSCLE {name}: {len(w)} pieces, {1e6 * vol.sum():.1f} ml, now {np.average(J, weights=vol):.2f} of it; by the bones alone {np.average(put, weights=vol):.2f}")
    for lo in np.linspace(t.min(), t.max(), slabs + 1)[:-1]:
        k = (t >= lo) & (t <= lo + (t.max() - t.min()) / slabs)
        if k.any():
            near = {PARTS[h - 1] if h <= len(PARTS) else "rim" for h in np.unique(held[k]) if h > 0}
            print(f"  at {1e3 * (lo - t.min()):.0f} mm: {k.sum()} pieces {1e6 * vol[k].sum():.2f} ml, {np.average(J[k], weights=vol[k]):.2f} (least {J[k].min():.2f}), by the bones {np.average(put[k], weights=vol[k]):.2f}, tied to {sorted(near)}")


def main() -> None:
    from orrunfx.character.import_body import build_character
    from orrunfx.flesh.model import TissueSettings
    from orrunfx.flesh.setup import prepare
    from orrunfx.flesh.solver import TissueSolver

    a = argparse.ArgumentParser()
    for k in ("body", "points", "faces", "move"):
        a.add_argument(k)
    a.add_argument("--keep", default="")
    a.add_argument("--muscle", action="append", default=[])
    a = a.parse_args()
    d = np.load(a.body)
    ch, _ = build_character("body", d[a.points].astype(float), d[a.faces])
    s = TissueSolver(prepare(ch, str(Path(a.keep) / "body.usda") if a.keep else "", TissueSettings(substeps=16), print), ch)
    print("FLESH", run(s, a.move))
    edges(s)
    for m in a.muscle:
        muscle(s.model, s.nodes, s.world, m)
    s.close()


if __name__ == "__main__":
    main()
