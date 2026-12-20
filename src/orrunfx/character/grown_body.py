# SPDX-License-Identifier: GPL-3.0-or-later
"""The grown body (``splatchar.grown``) as a C1 character source: what the skin field bakes.

The release skin is the dense real-scan body carried onto the member's grown skeleton plus the tissue layer
(``tissue.dense_points``, 18,439 points; a build-time guide, never shown), with the member's sex characteristics
(``splatchar.grown.sex``) merged into its signed distance, so the skin bricks bake one closed surface.
"""

from __future__ import annotations

import numpy as np

from .skin_surface import CharacterSource


class SexDistance:
    """The skin's distance with the member's sex characteristics merged in (world points). The guide mesh answers
    closest-point questions and ray casts; ``field`` marks a distance that is not the mesh's own, so skin tiles
    snap their samples onto the true surface (``stores.skin_samples``)."""

    def __init__(self, mesh, shapes):
        self.mesh, self.shapes = mesh, shapes
        self.closest = mesh.closest
        self.field = shapes

    def __getattr__(self, name):
        return getattr(self.__dict__["mesh"], name)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64)
        return self.shapes.apply(np.asarray(self.mesh(p), np.float64), p)

    def query(self, p: np.ndarray, batch: int = 4_000_000):
        _d, face, bary = self.mesh.query(p, batch)
        return self(p), face, bary


def grown_source(genome, name: str = "Grown", levels: int = 2):
    """(source, grown body, sex shapes) for a genome (``splatchar.grown.creator.Genome``)."""
    from splatchar.grown import sex as SX
    from splatchar.grown import tissue as T

    gs = genome.skeleton()
    gb = genome.body(name)
    pts = T.dense_points(gs, np.asarray(gb.character.body.points, np.float64))
    pts = T.breast_form(pts, genome.sex, genome.traits, float(gs.stature), adult=float(genome.adult))
    d = T.mhr_shape()
    faces = d["lod1_faces"].astype(np.int64)
    names = list(gs.skeleton.joints)
    q = gs.joint_positions()
    joints = np.array([q[j] for j in names], np.float64)
    src = CharacterSource.from_arrays(name, pts, faces, names, joints, d["lod1_joint_indices"].astype(np.int64),
                                      d["lod1_joint_weights"].astype(np.float64), levels=levels)
    st = float(gs.stature)
    # owner rule: no sex layer (genitals, nipples, breast form) below adult age
    if genome.adult:
        shapes = SX.build(genome.sex, genome.traits, pts, faces, st, T._lvl(genome.sex, "chestheight") * st)
    else:
        shapes = SX.SexShapes()
    src._distance = SexDistance(src.distance, shapes)
    return src, gb, shapes
