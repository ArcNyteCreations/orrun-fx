# SPDX-License-Identifier: GPL-3.0-or-later
"""Compact splats: 32 bytes a splat instead of about 184 (docs/NATIVE_CORE.md "Compact splats").

A splatchar ``SplatSet`` keeps every splat in float64: its binding (triangle, barycentric, offset), local
rotation, scales, opacity, albedo, roughness, specular and a normal, about 184 bytes. That is right for the
body that owns it, but a town of ten billion splats can't be held that way. ``SplatStore`` keeps world-space
splats in chunks of CHUNK rows, sorted in Z-order so a chunk is compact in space:

=================  =====================================================  =======
field              encoding                                               bytes
=================  =====================================================  =======
position           float32 (``positions="f32"``), or uint16 steps of the   12 / 6
                   chunk's box (``"q16"``, lod.quantize's encoding)
rotation           smallest three, 2 + 3 x 10 bits                            4
scale              float16 of log(sigma); 0 stays exactly 0 (surfels)        6
albedo             float16, linear ACEScg                                     6
material           uint16 (look/ index)                                       2
opacity            uint8 of 0..1                                              1
flags              shell (bits 0-1), kind (bits 2-4)                          1
=================  =====================================================  =======

so 32 bytes with float32 positions and 26 (plus 24 bytes a chunk) with 16-bit ones. Positions are never
float16 (renderer rule: skin mean free path is about 0.3 mm). Hair fibres (``kind == HAIR_KIND``) are kept in
their own block, as in lod.SplatLOD, with the renderer's (n, 5) hair parameters as float16 beside them.

What it costs in accuracy (``roundtrip_error``; the gate is tests/core/test_splatstore.py): rotations within
0.3 degrees (about 0.28 worst case), scales within 0.4 % (sigma from 0.12 um to 3 km; 0.8 % below that), albedo within float16's 1 part in 2048,
opacity within 1/510, positions within half a step of the chunk box (q16) or exact (f32 from float32 input).

The binding format of splatchar stays as it is: ``from_splatset`` poses a SplatSet and packs the result.
Solvers never read this store; it is what the renderer, the viewport and the stream read.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import native
from .chunks import CHUNK
from .lod import HAIR_KIND, SplatLOD

SHELL_BITS, KIND_SHIFT = 0x3, 2
RECORD_BYTES = native.SPLAT_RECORD.itemsize  # 20
HAIR_PARAMS = 5  # renderer's hair contract: melanin, redness, long. rough, azim. rough, cuticle tilt


@dataclass
class SplatBlock:
    """One run of splats in Z-order chunks: positions (float32) or q (uint16) with per-chunk lo/hi, records."""

    records: np.ndarray  # (n,) native.SPLAT_RECORD
    chunk: int
    positions: np.ndarray | None = None  # (n, 3) float32 ("f32")
    q: np.ndarray | None = None  # (n, 3) uint16 ("q16")
    lo: np.ndarray | None = None  # (k, 3) float32 chunk boxes
    hi: np.ndarray | None = None
    hair: np.ndarray | None = None  # (n, 5) float16 hair parameters, NaN = none
    order: np.ndarray | None = field(default=None, repr=False)  # input row of each stored splat (not stored)

    def __len__(self) -> int:
        return len(self.records)

    @property
    def nbytes(self) -> int:
        """Bytes the block keeps (the order map is a conversion aid, not counted)."""
        parts = [self.records, self.positions, self.q, self.lo, self.hi, self.hair]
        return int(sum(p.nbytes for p in parts if p is not None))

    def points(self) -> np.ndarray:
        if self.positions is not None:
            return self.positions
        return native.dequantize_chunks(self.q, self.lo, self.hi, self.chunk)

    def unpack(self) -> dict:
        """Every attribute decoded: center, scale, rot (wxyz), color, opacity (float32), material, shell, kind
        (int32), and hair (float32) when the block has it. Rows in stored (Z) order; ``order`` maps them back."""
        u = native.unpack_splats(self.records)
        out = {
            "center": self.points(),
            "scale": u["scale"],
            "rot": u["rot"],
            "color": u["albedo"],
            "opacity": u["opacity"],
            "material": u["material"].astype(np.int32),
            "shell": (u["flags"] & SHELL_BITS).astype(np.int32),
            "kind": (u["flags"] >> KIND_SHIFT & 0x7).astype(np.int32),
        }
        if self.hair is not None:
            out["hair"] = self.hair.astype(np.float32)
        return out


@dataclass
class SplatStore:
    surface: SplatBlock | None
    hair: SplatBlock | None

    def __len__(self) -> int:
        return sum(len(b) for b in self.blocks())

    def blocks(self) -> list[SplatBlock]:
        return [b for b in (self.surface, self.hair) if b is not None]

    @property
    def nbytes(self) -> int:
        return sum(b.nbytes for b in self.blocks())

    @property
    def bytes_per_splat(self) -> float:
        return self.nbytes / max(len(self), 1)

    @classmethod
    def pack(cls, points, scale, rot, color, opacity, material=None, shell=None, kind=None, hair=None,
             positions: str = "f32", chunk: int = CHUNK, sort: bool = True) -> SplatStore:
        """Pack world-space splats (scale = standard deviations, rot = wxyz). Hair rows (kind == HAIR_KIND)
        go to their own block with ``hair`` (n, 5) beside them. ``sort`` puts each block in Z-order so chunks
        are compact in space (needed for good 16-bit positions)."""
        if positions not in ("f32", "q16"):
            raise ValueError("positions must be 'f32' or 'q16'")
        p = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
        n = len(p)
        if not np.isfinite(p).all():
            raise ValueError("positions must be finite")
        kind = np.zeros(n, np.int64) if kind is None else np.asarray(kind, np.int64).reshape(n)
        shell = np.zeros(n, np.int64) if shell is None else np.asarray(shell, np.int64).reshape(n)
        if (kind < 0).any() or (kind > 7).any() or (shell < 0).any() or (shell > SHELL_BITS).any():
            raise ValueError("kind must be 0..7 and shell 0..3")
        flags = (shell | kind << KIND_SHIFT).astype(np.uint8)
        cols = {"scale": np.asarray(scale, np.float32).reshape(n, 3), "rot": np.asarray(rot, np.float32).reshape(n, 4),
                "color": np.asarray(color, np.float32).reshape(n, 3), "opacity": np.asarray(opacity, np.float32).reshape(n),
                "material": np.zeros(n, np.int64) if material is None else np.asarray(material).reshape(n),
                "flags": flags}
        is_hair = kind == HAIR_KIND
        hp = None
        if hair is not None:
            if not is_hair.any() and n:
                raise ValueError(f"hair parameters given but no row has kind {HAIR_KIND}")
            hp = np.asarray(hair, np.float32).reshape(n, HAIR_PARAMS)

        def block(rows: np.ndarray) -> SplatBlock | None:
            if not len(rows):
                return None
            P = p[rows]
            order = native.morton_order(P) if sort else np.arange(len(rows), dtype=np.int64)
            P, src = np.ascontiguousarray(P[order]), rows[order]
            rec = native.pack_splats(cols["scale"][src], cols["rot"][src], cols["color"][src],
                                     cols["opacity"][src], cols["material"][src], cols["flags"][src])
            b = SplatBlock(rec, chunk, order=src)
            if positions == "f32":
                b.positions = P
            else:
                b.lo, b.hi = native.chunk_bounds(P, chunk)
                b.q = native.quantize_chunks(P, b.lo, b.hi, chunk)
            if hp is not None and (kind[rows] == HAIR_KIND).all():
                b.hair = hp[src].astype(np.float16)
            return b

        return cls(block(np.flatnonzero(~is_hair)), block(np.flatnonzero(is_hair)))

    def unpack(self) -> dict:
        """All splats decoded, back in input order (``kind`` tells hair rows apart)."""
        n, start, parts = len(self), 0, []
        for b in self.blocks():  # a block without its order map comes back in stored order
            order = b.order if b.order is not None else np.arange(start, start + len(b))
            parts.append((order, b.unpack()))
            start += len(b)
        if not parts:
            f32 = np.float32
            return {"center": np.zeros((0, 3), f32), "scale": np.zeros((0, 3), f32), "rot": np.zeros((0, 4), f32),
                    "color": np.zeros((0, 3), f32), "opacity": np.zeros(0, f32), "material": np.zeros(0, np.int32),
                    "shell": np.zeros(0, np.int32), "kind": np.zeros(0, np.int32)}
        out: dict[str, np.ndarray] = {}
        for order, u in parts:
            for k, v in u.items():
                if k not in out:
                    fill = np.nan if v.dtype.kind == "f" else 0
                    out[k] = np.full((n, *v.shape[1:]), fill, v.dtype)
                out[k][order] = v
        return out

    def lod(self, chunk: int = CHUNK) -> SplatLOD:
        """lod.SplatLOD of the decoded splats (surface and hair kept apart, as the store keeps them)."""
        u = self.unpack()
        return SplatLOD(u["center"], u["scale"], u["rot"], u["color"], u["opacity"], u["material"], u["shell"],
                        u["kind"], chunk=chunk)


def from_surfels(centres, normals, radii, albedo, opacity=None, positions: str = "f32", chunk: int = CHUNK) -> SplatStore:
    """Round discs (surfels) given by centre, unit normal and radius (one sigma; (n,) or (n, 2) axes): a store
    whose splats' local z is each normal. For producers that have normals rather than rotations."""
    n = np.asarray(normals, np.float64).reshape(-1, 3)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    q = np.concatenate([1.0 + n[:, 2:3], -n[:, 1:2], n[:, 0:1], np.zeros((len(n), 1))], axis=1)  # +z -> n
    q[q[:, 0] < 1e-9] = (0.0, 1.0, 0.0, 0.0)  # n = -z: half a turn about x
    r = np.asarray(radii, np.float32).reshape(len(n), -1)
    scale = np.zeros((len(n), 3), np.float32)
    scale[:, :2] = r if r.shape[1] == 2 else r[:, :1]
    op = np.ones(len(n), np.float32) if opacity is None else opacity
    return SplatStore.pack(centres, scale, q, albedo, op, positions=positions, chunk=chunk)


# -- plain arrays: the frame cache and the store file ----------------------------------------------------------
FORMAT = "orrunfx.splats/1"
_BLOCKS = ("surface", "hair")


def to_arrays(store: SplatStore) -> dict[str, np.ndarray]:
    """The store as named plain arrays (records as (n, 20) uint8), for the frame cache and ``save``.
    The order map is a conversion aid and is left out, so a store read back draws in stored order."""
    out: dict[str, np.ndarray] = {"chunk": np.array([store.blocks()[0].chunk if store.blocks() else CHUNK], np.int64)}
    for name in _BLOCKS:
        b = getattr(store, name)
        if b is None:
            continue
        out[f"{name}.records"] = b.records.view(np.uint8).reshape(len(b), RECORD_BYTES)
        for k in ("positions", "q", "lo", "hi", "hair"):
            v = getattr(b, k)
            if v is not None:
                out[f"{name}.{k}"] = v
    return out


def from_arrays(arrays: dict) -> SplatStore:
    """``to_arrays`` back (also reads what the frame cache or ``load`` gives)."""
    chunk = int(np.asarray(arrays.get("chunk", [CHUNK])).ravel()[0])
    blocks = {}
    for name in _BLOCKS:
        rec = arrays.get(f"{name}.records")
        if rec is None:
            blocks[name] = None
            continue
        rec = np.ascontiguousarray(rec, np.uint8).reshape(-1, RECORD_BYTES).view(native.SPLAT_RECORD).reshape(-1)
        kw = {k: np.asarray(arrays[f"{name}.{k}"]) for k in ("positions", "q", "lo", "hi", "hair") if f"{name}.{k}" in arrays}
        b = SplatBlock(rec, chunk, **kw)
        if (b.positions is None) == (b.q is None) or (b.q is not None and (b.lo is None or b.hi is None)):
            raise ValueError(f"{name} block needs float32 positions, or q with chunk boxes lo and hi")
        n = len(rec)
        if len(b.positions if b.positions is not None else b.q) != n:
            raise ValueError(f"{name} block: positions and records differ in length")
        if b.q is not None and not len(b.lo) == len(b.hi) == -(-n // chunk):
            raise ValueError(f"{name} block: {n} rows in chunks of {chunk} need {-(-n // chunk)} chunk boxes")
        if b.hair is not None and len(b.hair) != n:
            raise ValueError(f"{name} block: hair parameters and records differ in length")
        blocks[name] = b
    return SplatStore(blocks["surface"], blocks["hair"])


def save(store: SplatStore, path) -> None:
    """Write the store as an uncompressed .npz (format "orrunfx.splats/1"): what Orrun Render's
    ``orrunrender.splatfile`` reads, without importing Orrun FX."""
    from ..scene.scene import atomic_savez

    atomic_savez(path, {"format": np.array(FORMAT), **to_arrays(store)})


def load(path) -> SplatStore:
    with np.load(path, allow_pickle=False) as z:
        if "format" not in z.files or str(z["format"]) != FORMAT:
            raise ValueError(f"{path}: not a splat store (format {FORMAT})")
        return from_arrays({k: z[k] for k in z.files if k != "format"})


def from_splatset(splats, rest_points, posed_points=None, material=None, shell=None, kind=None, hair=None,
                  positions: str = "f32", chunk: int = CHUNK) -> SplatStore:
    """Pack a splatchar SplatSet posed on ``posed_points`` (rest pose when None). The SplatSet is not changed:
    its binding stays the character's own format, and this store is a world-space copy for drawing. ``kind``
    defaults to ``splats.extra["kind"]`` (else 0, surface); hair fibres need kind HAIR_KIND and their (n, 5)
    ``hair`` parameters (a "gaussian" SplatSet may be hair or fuzz, so the kernel alone doesn't say)."""
    from splatchar.splats import pose  # the package that defines SplatSet

    rest = np.asarray(rest_points, dtype=np.float64)
    pos, rot, scale, _cov, _stretch = pose(rest, rest if posed_points is None else posed_points, splats)
    if kind is None:
        kind = np.asarray(splats.extra["kind"]) if "kind" in splats.extra else None
    return SplatStore.pack(pos, scale, rot, splats.albedo, splats.opacity, material, shell, kind, hair=hair,
                           positions=positions, chunk=chunk)


def roundtrip_error(store: SplatStore, points, scale, rot, color, opacity) -> dict:
    """The largest error of each attribute after packing (inputs in the order given to pack):
    position (metres), rotation (degrees), scale (relative; exact zeros must stay zero), color (relative to
    max(|c|, 1e-3)), opacity (absolute)."""
    u = store.unpack()
    p = np.asarray(points, np.float64)
    q0 = np.asarray(rot, np.float64)
    q0 = q0 / np.linalg.norm(q0, axis=1, keepdims=True)
    q1 = u["rot"].astype(np.float64)
    q1 = q1 * np.where((q0 * q1).sum(axis=1) < 0, -1.0, 1.0)[:, None]  # q and -q are the same rotation
    chord = np.linalg.norm(q0 - q1, axis=1)  # stable for tiny angles, unlike arccos of a dot product
    s0 = np.asarray(scale, np.float64)
    s1 = u["scale"].astype(np.float64)
    zero = s0 == 0
    rel = np.where(zero, np.where(s1 == 0, 0.0, np.inf), np.abs(s1 - s0) / np.where(zero, 1.0, s0))
    c0 = np.asarray(color, np.float64)
    return {
        "position": float(np.abs(u["center"] - p).max(initial=0.0)),
        "rotation_deg": float(np.degrees(4 * np.arcsin(np.minimum(chord / 2, 1.0))).max(initial=0.0)),
        "scale_rel": float(rel.max(initial=0.0)),
        "color_rel": float((np.abs(u["color"] - c0) / np.maximum(np.abs(c0), 1e-3)).max(initial=0.0)),
        "opacity": float(np.abs(u["opacity"] - np.clip(np.asarray(opacity, np.float64), 0, 1)).max(initial=0.0)),
    }
