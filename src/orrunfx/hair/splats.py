# SPDX-License-Identifier: GPL-3.0-or-later
"""Fibres as strand-aligned Gaussians for Orrun Render (hair H5).

Every segment of every fibre becomes one Gaussian. Its local x axis is the strand tangent, so a renderer that
knows the ``hair`` rows can treat it as an exact capsule: centre at the segment's middle, ``scales`` = (half the
segment length, fibre radius, fibre radius). The renderer thread intersects hair rows analytically (ray against
capsule), which gives the offset ``h`` across the fibre that a hair BSDF needs, and keeps them in the same
Gaussian BVH as the skin.

``hair`` is (n, 5) per Gaussian: melanin 0..1, redness 0..1 (pheomelanin share, the same pigment model as skin),
longitudinal roughness, azimuthal roughness, cuticle tilt in degrees. A row of NaN means "not a hair": flat
fibres (feather vanes, scales) are ordinary Gaussians, wide along the ribbon and thin through it, with an albedo,
until the renderer adds a ribbon BSDF.

Two files, the same arrays in each: a plain ``.npz`` (renderer tests load it without importing the app) and a
USD ``ParticleField3DGaussianSplat`` prim (the splat schema the character packages use) with ``orrun:hair`` as a
float array of element size 5. Memory: 82 bytes per Gaussian, so 20k hairs of 16 segments are 26 MB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .kinds import KINDS
from .strands import Strands

FORMAT = "orrunfx.hair_splats/1"
HAIR_COLUMNS = ("melanin", "redness", "roughness", "radial_roughness", "tilt_deg")
# Principled Hair's defaults, per kind where a kind's fibres differ (coarse fibres are smoother and shinier)
ROUGHNESS = {"whisker": (0.2, 0.25), "quill": (0.15, 0.2), "spine": (0.15, 0.2), "tendril": (0.4, 0.4)}
DEFAULT_ROUGHNESS = (0.3, 0.3)
TILT_DEG = 2.0


@dataclass
class HairSplats:
    positions: np.ndarray  # (n, 3) float32, segment centres
    rotations: np.ndarray  # (n, 4) float32, unit quaternions (w, x, y, z); local x = strand tangent
    scales: np.ndarray  # (n, 3) float32: half segment length, radius (or half ribbon width), radius
    opacities: np.ndarray  # (n,) float32
    albedos: np.ndarray  # (n, 3) float32, linear preview colour from the pigment
    hair: np.ndarray  # (n, 5) float32, HAIR_COLUMNS; NaN row = not a hair (flat kinds)
    fibre: np.ndarray  # (n,) int32, which fibre (index into the groom's fibres)
    segment: np.ndarray  # (n,) int16, segment along that fibre, root first
    ids: np.ndarray  # (S,) int64, stable fibre ids, indexed by ``fibre``
    kinds: list[str] = field(default_factory=list)  # (S,) kind names, indexed by ``fibre``

    def __len__(self) -> int:
        return len(self.positions)

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (self.positions, self.rotations, self.scales, self.opacities,
                                          self.albedos, self.hair, self.fibre, self.segment)))

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        from ..scene.scene import atomic_savez

        return atomic_savez(p, {"format": np.array(FORMAT), "columns": np.array(HAIR_COLUMNS),
                                "positions": self.positions, "rotations": self.rotations, "scales": self.scales,
                                "opacities": self.opacities, "albedos": self.albedos, "hair": self.hair,
                                "fibre": self.fibre, "segment": self.segment, "ids": self.ids,
                                "kinds": np.array(self.kinds, dtype=str)}, compressed=True)

    @classmethod
    def load_npz(cls, path: str | Path) -> HairSplats:
        with np.load(path, allow_pickle=False) as z:
            if str(z["format"]) != FORMAT:
                raise ValueError(f"{path}: not a hair splat file ({z['format']})")
            return cls(positions=z["positions"], rotations=z["rotations"], scales=z["scales"],
                       opacities=z["opacities"], albedos=z["albedos"], hair=z["hair"], fibre=z["fibre"],
                       segment=z["segment"], ids=z["ids"], kinds=[str(k) for k in z["kinds"]])


def _frames_to_quat(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Unit quaternions (w, x, y, z) of rotation matrices whose columns are the orthonormal axes x, y, z."""
    m00, m11, m22 = x[:, 0], y[:, 1], z[:, 2]
    q = np.zeros((len(x), 4))
    tr = m00 + m11 + m22
    # Shepperd's method: pick the largest of w, x, y, z to divide by, per row
    c = np.argmax(np.stack([tr, m00, m11, m22], 1), axis=1)
    r = c == 0
    s = np.sqrt(np.maximum(1.0 + tr[r], 1e-12)) * 2.0
    q[r] = np.stack([0.25 * s, (y[r, 2] - z[r, 1]) / s, (z[r, 0] - x[r, 2]) / s, (x[r, 1] - y[r, 0]) / s], 1)
    r = c == 1
    s = np.sqrt(np.maximum(1.0 + m00[r] - m11[r] - m22[r], 1e-12)) * 2.0
    q[r] = np.stack([(y[r, 2] - z[r, 1]) / s, 0.25 * s, (y[r, 0] + x[r, 1]) / s, (z[r, 0] + x[r, 2]) / s], 1)
    r = c == 2
    s = np.sqrt(np.maximum(1.0 + m11[r] - m00[r] - m22[r], 1e-12)) * 2.0
    q[r] = np.stack([(z[r, 0] - x[r, 2]) / s, (y[r, 0] + x[r, 1]) / s, 0.25 * s, (z[r, 1] + y[r, 2]) / s], 1)
    r = c == 3
    s = np.sqrt(np.maximum(1.0 + m22[r] - m00[r] - m11[r], 1e-12)) * 2.0
    q[r] = np.stack([(x[r, 1] - y[r, 0]) / s, (z[r, 0] + x[r, 2]) / s, (z[r, 1] + y[r, 2]) / s, 0.25 * s], 1)
    q *= np.where(q[:, :1] < 0.0, -1.0, 1.0)  # w >= 0
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(n, 3, 3) rotation matrices from unit quaternions (w, x, y, z)."""
    q = np.asarray(q, np.float64)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1),
    ], 1)


def _per_fibre_params(st: Strands) -> tuple[np.ndarray, np.ndarray]:
    """(hair rows (S, 5) with NaN for flat kinds, albedo (S, 3)) per fibre."""
    from .usd import _colour, _pigment

    S = len(st)
    mel, red = _pigment(st)
    rough = np.array([ROUGHNESS.get(str(k), DEFAULT_ROUGHNESS) for k in st.kind], np.float64).reshape(S, 2)
    for i, key in enumerate(("hair_roughness", "hair_radial_roughness")):
        if key in st.prim_extra:
            rough[:, i] = np.asarray(st.prim_extra[key], np.float64)
    tilt = np.asarray(st.prim_extra.get("hair_tilt", np.full(S, TILT_DEG)), np.float64)
    rows = np.column_stack([np.clip(mel, 0, 1), np.clip(red, 0, 1), np.clip(rough, 0.001, 1), tilt])
    flat = np.array([str(k) in KINDS and KINDS[str(k)].section != "round" for k in st.kind], dtype=bool)
    rows[flat] = np.nan
    return rows, _colour(st, np.arange(S))


def fibre_gaussians(st: Strands, params: tuple[np.ndarray, np.ndarray] | None = None) -> HairSplats:
    """One Gaussian per fibre segment (see the module notes). ``params`` reuses ``_per_fibre_params`` across
    frames of a simulation, whose pigment does not change."""
    from .usd import ribbon_scale, ribbon_width

    S = len(st)
    off = st.offsets
    keep = np.ones(len(st.points), dtype=bool)
    keep[off[1:] - 1] = False  # a fibre's last point starts no segment
    i0 = np.flatnonzero(keep)
    i1 = i0 + 1
    fib = np.repeat(np.arange(S, dtype=np.int32), np.asarray(st.counts) - 1)
    seg = (i0 - off[fib]).astype(np.int16)
    P = st.points.astype(np.float64)
    d = P[i1] - P[i0]
    L = np.linalg.norm(d, axis=1)
    t = d / np.maximum(L, 1e-12)[:, None]
    # side axes: the fibre's normal (which way a ribbon faces) made perpendicular to the tangent
    n = st.normal[i0].astype(np.float64)
    n -= np.sum(n * t, 1)[:, None] * t
    nl = np.linalg.norm(n, axis=1)
    bad = nl < 1e-6
    if bad.any():  # no usable normal: any perpendicular will do for a round fibre
        helper = np.where(np.abs(t[bad, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        n[bad] = np.cross(t[bad], helper)
        nl[bad] = np.linalg.norm(n[bad], axis=1)
    n /= nl[:, None]
    b = np.cross(n, t)  # x = t, y = b, z = n is right-handed: t x b = n
    radius = 0.5 * (st.width[i0].astype(np.float64) + st.width[i1].astype(np.float64))
    sy = radius.copy()
    flat = np.array([str(k) in KINDS and KINDS[str(k)].section != "round" for k in st.kind], dtype=bool)
    wscale = ribbon_scale(st)
    for s in np.flatnonzero(flat):
        a, e = off[s] - s, off[s + 1] - s - 1  # this fibre's rows among the segments
        u = (np.arange(e - a) + 0.5) / max(e - a, 1)
        sy[a:e] = np.maximum(0.5 * wscale[s] * ribbon_width(str(st.kind[s]), u), radius[a:e])
    rows, colour = params if params is not None else _per_fibre_params(st)
    return HairSplats(
        positions=(0.5 * (P[i0] + P[i1])).astype(np.float32),
        rotations=_frames_to_quat(t, b, n).astype(np.float32),
        scales=np.column_stack([0.5 * L, sy, radius]).astype(np.float32),
        opacities=np.ones(len(i0), np.float32),
        albedos=colour[fib].astype(np.float32),
        hair=rows[fib].astype(np.float32),
        fibre=fib, segment=seg,
        ids=np.asarray(st.ids, np.int64).copy(),
        kinds=[str(k) for k in st.kind],
    )


def _fmtq(q: np.ndarray) -> str:
    return ", ".join(f"({w:.7g}, {x:.7g}, {y:.7g}, {z:.7g})" for w, x, y, z in np.asarray(q, np.float64))


def write_hair_splats(path: str | Path, frames: list[tuple[float, Strands]], name: str = "groom",
                      fps: float = 24.0) -> dict:
    """Write fibres as Gaussians to ``path``: ``.npz`` (one frame), ``.usda`` or ``.usdc`` (usd-core). ``frames``
    is [(frame, Strands)]; a simulation writes positions, orientations and scales as time samples."""
    from .usd import _fmt1, _fmt3, _fmti

    if not frames:
        raise ValueError("no frames to write")
    p = Path(path)
    first = frames[0][1]
    for _f, st in frames[1:]:
        if not np.array_equal(st.counts, first.counts):
            raise ValueError("every frame must have the same fibres (a simulation keeps its topology)")
    params = _per_fibre_params(first)
    splats = [(f, fibre_gaussians(st, params)) for f, st in frames]
    g0 = splats[0][1]
    start, end = frames[0][0], frames[-1][0]
    if p.suffix == ".npz":
        if len(frames) != 1:
            raise ValueError(".npz holds one frame; write .usda or .usdc for a frame range")
        g0.save_npz(p)
    elif p.suffix in (".usda", ".usdc"):
        p.parent.mkdir(parents=True, exist_ok=True)
        ident = "".join(c if c.isascii() and (c.isalnum() or c == "_") else "_" for c in name) or "groom"
        if ident[0].isdigit():
            ident = "_" + ident
        lo = np.min([(g.positions - 3 * g.scales.max(1, keepdims=True)).min(0) for _f, g in splats], 0)
        hi = np.max([(g.positions + 3 * g.scales.max(1, keepdims=True)).max(0) for _f, g in splats], 0)

        def attr(kind: str, nm: str, fmt) -> list[str]:
            if len(splats) == 1:
                return [f"        {kind} {nm} = [{fmt(getattr(g0, _ATTR[nm]))}]"]
            return ([f"        {kind} {nm}.timeSamples = {{"]
                    + [f"            {f:g}: [{fmt(getattr(g, _ATTR[nm]))}]," for f, g in splats] + ["        }"])

        hair = np.nan_to_num(g0.hair, nan=-1.0)  # USD text has no NaN literal: -1 melanin = not a hair
        out = ["#usda 1.0", "(", f'    defaultPrim = "{ident}"', f"    startTimeCode = {start:g}",
               f"    endTimeCode = {end:g}", f"    timeCodesPerSecond = {fps:g}", '    upAxis = "Z"',
               "    metersPerUnit = 1", ")", "",
               f'def ParticleField3DGaussianSplat "{ident}" (',
               f'    customData = {{string orrunfx = "hair_splats"; string format = "{FORMAT}"}}', ")", "{"]
        out += attr("point3f[]", "positions", _fmt3)
        out += attr("quatf[]", "orientations", _fmtq)
        out += attr("float3[]", "scales", _fmt3)
        out += [f"        float[] opacities = [{_fmt1(g0.opacities, '.4g')}]",
                "        int radiance:sphericalHarmonicsDegree = 0",
                f"        float3[] radiance:sphericalHarmonicsCoefficients = [{_fmt3(g0.albedos)}]",
                f"        float3[] extent = [{_fmt3(np.stack([lo, hi]))}]",
                ('        float[] primvars:orrun:hair = [' + _fmt1(hair, ".5g")
                 + '] (elementSize = 5\n            interpolation = "vertex")'),
                f'        int[] primvars:orrun:fibre = [{_fmti(g0.fibre)}] (interpolation = "vertex")',
                f'        int[] primvars:orrun:segment = [{_fmti(g0.segment)}] (interpolation = "vertex")',
                f'        color3f[] primvars:splatchar:albedo = [{_fmt3(g0.albedos)}] (interpolation = "vertex")',
                "}", ""]
        text = "\n".join(out)
        if p.suffix == ".usdc":
            try:
                from pxr import Sdf
            except ImportError:
                raise ValueError("writing .usdc needs usd-core (pip install usd-core); write .usda instead") from None
            layer = Sdf.Layer.CreateAnonymous(".usda")
            layer.ImportFromString(text)
            layer.Export(str(p))
        else:
            from ..scene.scene import atomic_write_text

            atomic_write_text(p, text)
    else:
        raise ValueError(f"path must end in .npz, .usda or .usdc, got {p.name!r}")
    return {"path": str(p), "gaussians": len(g0), "fibres": len(first), "hair_gaussians": int(np.sum(~np.isnan(g0.hair[:, 0]))),
            "frames": len(frames), "start": float(start), "end": float(end), "memory_bytes": g0.nbytes,
            "bytes": p.stat().st_size}


_ATTR = {"positions": "positions", "orientations": "rotations", "scales": "scales"}
