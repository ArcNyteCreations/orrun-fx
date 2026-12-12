# SPDX-License-Identifier: GPL-3.0-or-later
"""Fibres as flat arrays, and their round trip through a geometry wire.

A ``Strands`` holds every fibre's points in one ``(P, 3)`` float32 array; ``counts`` says how many
points each fibre has. On a graph wire fibres are a ``Geometry`` with one open polyline per fibre
(docs/HAIR.md lists the attributes), so attribute, group and spreadsheet tools work on them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.geometry import Geometry
from .kinds import KINDS


@dataclass
class Strands:
    points: np.ndarray  # (P, 3) float32
    counts: np.ndarray  # (S,) int32, points per fibre (>= 2)
    width: np.ndarray  # (P,) float32, radius (m)
    normal: np.ndarray  # (P, 3) float32, ribbon normal (which way a flat fibre faces)
    kind: np.ndarray  # (S,) object array of kind names
    root_tri: np.ndarray  # (S, 3) int64, skin points of the follicle's triangle (-1 if unknown)
    root_uvw: np.ndarray  # (S, 3) float32, barycentric position in that face
    ids: np.ndarray  # (S,) int64, stable fibre id
    prim_extra: dict[str, np.ndarray] = field(default_factory=dict)  # clump, melanin, ...
    point_extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.counts)

    @property
    def offsets(self) -> np.ndarray:
        """Start of each fibre in ``points`` (S + 1 entries)."""
        return np.concatenate([[0], np.cumsum(self.counts, dtype=np.int64)])

    @property
    def nbytes(self) -> int:
        arrays = [self.points, self.counts, self.width, self.normal, self.root_tri, self.root_uvw, self.ids,
                  *self.prim_extra.values(), *self.point_extra.values()]
        return int(sum(a.nbytes for a in arrays)) + 8 * len(self.kind)

    def uniform(self) -> int | None:
        """Points per fibre if every fibre has the same count, else None."""
        if len(self.counts) and np.all(self.counts == self.counts[0]):
            return int(self.counts[0])
        return None

    def grid(self) -> np.ndarray:
        """Points as (S, n, 3) when every fibre has n points."""
        n = self.uniform()
        if n is None:
            raise ValueError("fibres have different point counts")
        return self.points.reshape(len(self.counts), n, 3)

    def arc_lengths(self) -> np.ndarray:
        """Length of each fibre (m)."""
        seg = np.linalg.norm(np.diff(self.points.astype(np.float64), axis=0), axis=1)
        last = self.offsets[1:] - 1  # a fibre's last point: the step after it belongs to the next fibre
        seg[last[:-1]] = 0.0
        csum = np.concatenate([[0.0], np.cumsum(seg)])
        return csum[self.offsets[1:] - 1] - csum[self.offsets[:-1]]

    def tangents(self) -> np.ndarray:
        """Unit direction of each point toward the next one (the tip copies the segment before it)."""
        p = self.points.astype(np.float64)
        t = np.zeros_like(p)
        t[:-1] = p[1:] - p[:-1]
        last = self.offsets[1:] - 1
        t[last] = t[last - 1]
        return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)

    # -- geometry wire ----------------------------------------------------------------------------
    def to_geometry(self) -> Geometry:
        g = Geometry()
        g.attribs["point"]["P"] = self.points.astype(np.float64)
        g.vertex_point = np.arange(len(self.points), dtype=np.int64)
        g.prim_start = self.offsets.astype(np.int64)
        g.prim_closed = np.zeros(len(self.counts), dtype=bool)
        g.set_attrib("point", "width", self.width.astype(np.float64))
        g.set_attrib("point", "N", self.normal.astype(np.float64))
        g.set_attrib("prim", "kind", self.kind.astype(object), type="string")
        g.set_attrib("prim", "root_tri", self.root_tri.astype(np.int64), type="int")
        g.set_attrib("prim", "root_uvw", self.root_uvw.astype(np.float64))
        g.set_attrib("prim", "id", self.ids.astype(np.int64), type="int")
        for k, v in self.prim_extra.items():
            g.set_attrib("prim", k, v, type="int" if v.dtype.kind in "iu" else "float")
        for k, v in self.point_extra.items():
            g.set_attrib("point", k, v, type="int" if v.dtype.kind in "iu" else "float")
        return g

    @classmethod
    def from_geometry(cls, g: Geometry) -> Strands:
        """Open polylines of a geometry as fibres (closed polygons are skipped). Missing attributes get
        defaults: hair kind, its root radius, no root binding."""
        sizes = np.diff(g.prim_start)
        keep = (~g.prim_closed) & (sizes >= 2)
        starts, ends = g.prim_start[:-1][keep], g.prim_start[1:][keep]
        verts = np.concatenate([np.arange(a, b) for a, b in zip(starts, ends, strict=True)]) if len(starts) else \
            np.zeros(0, dtype=np.int64)
        pts = g.vertex_point[verts]
        counts = (ends - starts).astype(np.int32)
        s = len(counts)
        pa, pr = g.attribs["point"], g.attribs["prim"]
        kinds = pr["kind"][keep].astype(object) if "kind" in pr else np.full(s, "hair", dtype=object)
        if "width" in pa:
            width = pa["width"][pts]
        else:
            width = np.repeat([KINDS[k].radius_root if k in KINDS else 40e-6 for k in kinds], counts)
        normal = pa["N"][pts] if "N" in pa and pa["N"].ndim == 2 else np.tile([0.0, 0.0, 1.0], (len(pts), 1))
        st = cls(
            points=g.P[pts].astype(np.float32),
            counts=counts,
            width=np.asarray(width, np.float32),
            normal=np.asarray(normal, np.float32),
            kind=kinds,
            root_tri=pr["root_tri"][keep].astype(np.int64).reshape(-1, 3) if "root_tri" in pr else np.full((s, 3), -1, np.int64),
            root_uvw=pr["root_uvw"][keep].astype(np.float32) if "root_uvw" in pr else np.zeros((s, 3), np.float32),
            ids=pr["id"][keep].astype(np.int64) if "id" in pr else np.arange(s, dtype=np.int64),
        )
        known = {"kind", "root_tri", "root_uvw", "id"}
        for k, v in pr.items():
            if k not in known and v.dtype != object:
                st.prim_extra[k] = v[keep]
        for k, v in pa.items():
            if k not in {"P", "width", "N"} and v.dtype != object:
                st.point_extra[k] = v[pts]
        return st
