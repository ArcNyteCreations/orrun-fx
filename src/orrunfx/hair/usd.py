# SPDX-License-Identifier: GPL-3.0-or-later
"""Fibres out as USD for Cycles and other renderers (hair H4).

Round fibres (hair, fur, whiskers, quills, spines, tendrils) become one ``BasisCurves`` prim: cubic Catmull-Rom,
pinned so each curve runs through its root and tip, with a width per point (``widths`` are diameters) and
``melanin`` / ``melanin_redness`` per curve, the pigment parameters of Principled Hair (Chiang). Flat fibres
(feather vanes, scales) become a ``Mesh`` of ribbons facing off the skin. Both carry ``displayColor`` from the
same pigment and ``kind_index`` (an index into ``customData.kinds``). A simulated groom writes points as time
samples over a frame range; topology stays the first frame's.

The writer is plain text (no USD library needed); a path ending in ``.usdc`` is converted to the binary
format when ``pxr`` (usd-core) is installed, which is about four times smaller.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .kinds import KINDS
from .strands import Strands

KIND_NAMES = tuple(KINDS)


def _fmt3(a: np.ndarray) -> str:
    a = np.asarray(a, np.float64).reshape(-1, 3)
    return ", ".join(f"({x:.7g}, {y:.7g}, {z:.7g})" for x, y, z in a)  # 1 micrometre at 2 m


def _fmt1(a: np.ndarray, spec: str = ".6g") -> str:
    return ", ".join(format(float(x), spec) for x in np.asarray(a).ravel())


def _fmti(a: np.ndarray) -> str:
    return ", ".join(str(int(x)) for x in np.asarray(a).ravel())


def _pigment(st: Strands) -> tuple[np.ndarray, np.ndarray]:
    S = len(st)
    mel = st.prim_extra.get("melanin")
    red = st.prim_extra.get("melanin_redness")
    mel = np.full(S, 0.5) if mel is None else np.asarray(mel, np.float64)
    red = np.full(S, 0.2) if red is None else np.asarray(red, np.float64)
    return mel, red


def _colour(st: Strands, sel: np.ndarray) -> np.ndarray:
    """One display colour per fibre (the viewport's pigment preview at mid length)."""
    from .pigment import preview_colour

    mel, red = _pigment(st)
    out = np.zeros((len(sel), 3))
    for k in np.unique(np.stack([mel[sel], red[sel]], 1), axis=0):
        same = (mel[sel] == k[0]) & (red[sel] == k[1])
        out[same] = preview_colour(float(k[0]), float(k[1]), np.array([0.5]))[0]
    return out


def ribbon_width(kind_name: str, u: np.ndarray) -> np.ndarray:
    """Full width along a flat fibre (u = 0 root .. 1 tip): a feather vane starts past a bare quill and
    narrows to the tip; a scale is broad with a rounded tip."""
    k = KINDS[kind_name]
    if k.section == "plate":
        return k.width * np.sqrt(np.clip(1.0 - u**4, 0.0, 1.0))
    vane = np.clip((u - 0.12) / 0.88, 0.0, 1.0)
    return k.width * np.sqrt(np.clip(np.sin(np.pi * vane), 0.0, 1.0))


def ribbon_scale(st: Strands) -> np.ndarray:
    """Per fibre multiplier on a flat fibre's width (``width_scale``; scales narrow where they crowd)."""
    w = st.prim_extra.get("width_scale")
    return np.ones(len(st)) if w is None else np.asarray(w, np.float64)


def _ribbon_points(st: Strands, sel: np.ndarray) -> np.ndarray:
    """Two points per fibre point (left and right edge) for the flat fibres ``sel``."""
    off = st.offsets
    T = st.tangents()
    scale = ribbon_scale(st)
    out = []
    for s in sel:
        a, b = off[s], off[s + 1]
        p = st.points[a:b].astype(np.float64)
        side = np.cross(T[a:b], st.normal[a:b].astype(np.float64))
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
        w = 0.5 * scale[s] * ribbon_width(str(st.kind[s]), np.linspace(0.0, 1.0, b - a))[:, None]
        out.append(np.stack([p - w * side, p + w * side], 1).reshape(-1, 3))
    return np.concatenate(out) if out else np.zeros((0, 3))


def _ribbon_faces(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(faceVertexCounts, faceVertexIndices, face -> fibre) for ribbons of ``counts`` points each."""
    idx, owner = [], []
    base = 0
    for f, n in enumerate(counts):
        i = np.arange(n - 1)
        quads = np.stack([base + 2 * i, base + 2 * i + 2, base + 2 * i + 3, base + 2 * i + 1], 1)
        idx.append(quads.ravel())
        owner.append(np.full(n - 1, f))
        base += 2 * n
    idx = np.concatenate(idx) if idx else np.zeros(0, np.int64)
    owner = np.concatenate(owner) if owner else np.zeros(0, np.int64)
    return np.full(len(owner), 4), idx, owner


def write_hair_usda(path: str | Path, frames: list[tuple[float, Strands]], name: str = "groom",
                    fps: float = 24.0) -> dict:
    """Write fibres to ``path`` (.usda, or .usdc with usd-core). ``frames`` is [(frame, Strands)]: one entry for a
    still groom, several (same fibres, moving points) for a simulation. Returns what was written."""
    if not frames:
        raise ValueError("no frames to write")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    first = frames[0][1]
    for _f, st in frames[1:]:
        if not np.array_equal(st.counts, first.counts):
            raise ValueError("every frame must have the same fibres (a simulation keeps its topology)")
    flat = np.array([str(k) in KINDS and KINDS[str(k)].section != "round" for k in first.kind], dtype=bool)
    rnd, fl = np.flatnonzero(~flat), np.flatnonzero(flat)
    mel, red = _pigment(first)
    kind_idx = np.array([KIND_NAMES.index(str(k)) if str(k) in KINDS else -1 for k in first.kind], np.int64)
    start, end = frames[0][0], frames[-1][0]
    ident = "".join(c if c.isascii() and (c.isalnum() or c == "_") else "_" for c in name) or "groom"
    if ident[0].isdigit():
        ident = "_" + ident
    kinds_list = ", ".join(f'"{k}"' for k in KIND_NAMES)
    out = ["#usda 1.0", "(", f'    defaultPrim = "{ident}"', f"    startTimeCode = {start:g}",
           f"    endTimeCode = {end:g}", f"    timeCodesPerSecond = {fps:g}", '    upAxis = "Z"',
           "    metersPerUnit = 1", ")", "",
           f'def Xform "{ident}" (', f'    customData = {{string orrunfx = "hair"; string[] kinds = [{kinds_list}]}}',
           ")", "{"]
    off = first.offsets
    if len(rnd):
        pts_idx = np.concatenate([np.arange(off[s], off[s + 1]) for s in rnd])
        counts = first.counts[rnd]
        out += ['    def BasisCurves "fibres" (', '        customData = {string orrunfx = "hair_curves"}', "    )",
                "    {", '        uniform token type = "cubic"', '        uniform token basis = "catmullRom"',
                '        uniform token wrap = "pinned"', f"        int[] curveVertexCounts = [{_fmti(counts)}]"]
        if len(frames) == 1:
            out.append(f"        point3f[] points = [{_fmt3(first.points[pts_idx])}]")
        else:
            out.append("        point3f[] points.timeSamples = {")
            out += [f"            {f:g}: [{_fmt3(st.points[pts_idx])}]," for f, st in frames]
            out.append("        }")
        out += [f'        float[] widths = [{_fmt1(2.0 * first.width[pts_idx], ".5g")}] (interpolation = "vertex")',
                f'        float[] primvars:melanin = [{_fmt1(mel[rnd], ".4g")}] (interpolation = "uniform")',
                f'        float[] primvars:melanin_redness = [{_fmt1(red[rnd], ".4g")}] (interpolation = "uniform")',
                f'        int[] primvars:kind_index = [{_fmti(kind_idx[rnd])}] (interpolation = "uniform")',
                f'        color3f[] primvars:displayColor = [{_fmt3(_colour(first, rnd))}] (interpolation = "uniform")',
                "    }"]
    if len(fl):
        fvc, fvi, owner = _ribbon_faces(first.counts[fl])
        out += ['    def Mesh "ribbons" (', '        customData = {string orrunfx = "hair_ribbons"}', "    )", "    {",
                "        uniform bool doubleSided = 1", '        uniform token subdivisionScheme = "none"',
                f"        int[] faceVertexCounts = [{_fmti(fvc)}]", f"        int[] faceVertexIndices = [{_fmti(fvi)}]"]
        if len(frames) == 1:
            out.append(f"        point3f[] points = [{_fmt3(_ribbon_points(first, fl))}]")
        else:
            out.append("        point3f[] points.timeSamples = {")
            out += [f"            {f:g}: [{_fmt3(_ribbon_points(st, fl))}]," for f, st in frames]
            out.append("        }")
        out += [f'        float[] primvars:melanin = [{_fmt1(mel[fl][owner], ".4g")}] (interpolation = "uniform")',
                f'        float[] primvars:melanin_redness = [{_fmt1(red[fl][owner], ".4g")}] (interpolation = "uniform")',
                f'        int[] primvars:kind_index = [{_fmti(kind_idx[fl][owner])}] (interpolation = "uniform")',
                (f'        color3f[] primvars:displayColor = [{_fmt3(_colour(first, fl)[owner])}] '
                 '(interpolation = "uniform")'),
                "    }"]
    out += ["}", ""]
    text = "\n".join(out)
    written = p
    if p.suffix == ".usdc":
        try:
            from pxr import Sdf
        except ImportError:
            raise ValueError("writing .usdc needs usd-core (pip install usd-core); write .usda instead") from None
        layer = Sdf.Layer.CreateAnonymous(".usda")
        layer.ImportFromString(text)
        layer.Export(str(p))
    else:
        p.write_text(text, encoding="utf-8")
    return {"path": str(written), "curves": len(rnd), "ribbons": len(fl), "frames": len(frames),
            "start": float(start), "end": float(end), "bytes": written.stat().st_size}
