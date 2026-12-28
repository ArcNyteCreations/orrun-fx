# SPDX-License-Identifier: GPL-3.0-or-later
"""A thin writer over OpenUSD's Sdf layer API, for exports built from numpy arrays.

Arrays go into the layer as packed Vt arrays (``FromNumpy``: no per-element Python), and OpenUSD's own C++
writes the file: text for .usda, the binary crate format for .usdc and .usd. A 200k-point frame takes about
60 ms as text and 5 ms as .usdc, against about 380 ms for Python f-strings (B44).

Types are named as in a .usda file ("point3f[]", "uniform token", "quatf"...). Quaternions are passed as
(x, y, z, w), the order Warp and our arrays use; USD's own text shows them as (w, x, y, z).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Tf, Vt


def _vec(arr_type, dtype, width):
    def conv(v):
        return arr_type.FromNumpy(np.ascontiguousarray(np.asarray(v, dtype).reshape(-1, width)))

    return conv


def _flat(arr_type, dtype):
    def conv(v):
        return arr_type.FromNumpy(np.ascontiguousarray(np.asarray(v, dtype).ravel()))

    return conv


def _matrices(v):
    return Vt.Matrix4dArray.FromNumpy(np.ascontiguousarray(np.asarray(v, np.float64).reshape(-1, 4, 4)))


def _quat(v):
    x, y, z, w = (float(c) for c in v)
    return Gf.Quatf(w, x, y, z)


_TYPES = {  # .usda type name -> (Sdf type, value converter)
    "point3f[]": (Sdf.ValueTypeNames.Point3fArray, _vec(Vt.Vec3fArray, np.float32, 3)),
    "color3f[]": (Sdf.ValueTypeNames.Color3fArray, _vec(Vt.Vec3fArray, np.float32, 3)),
    "float3[]": (Sdf.ValueTypeNames.Float3Array, _vec(Vt.Vec3fArray, np.float32, 3)),
    "half3[]": (Sdf.ValueTypeNames.Half3Array, _vec(Vt.Vec3hArray, np.float16, 3)),
    "texCoord2f[]": (Sdf.ValueTypeNames.TexCoord2fArray, _vec(Vt.Vec2fArray, np.float32, 2)),
    "quatf[]": (Sdf.ValueTypeNames.QuatfArray, _vec(Vt.QuatfArray, np.float32, 4)),  # rows (x, y, z, w)
    "quath[]": (Sdf.ValueTypeNames.QuathArray, _vec(Vt.QuathArray, np.float16, 4)),  # rows (x, y, z, w)
    "int[]": (Sdf.ValueTypeNames.IntArray, _flat(Vt.IntArray, np.int32)),
    "float[]": (Sdf.ValueTypeNames.FloatArray, _flat(Vt.FloatArray, np.float32)),
    "matrix4d[]": (Sdf.ValueTypeNames.Matrix4dArray, _matrices),
    "token[]": (Sdf.ValueTypeNames.TokenArray, lambda v: Vt.TokenArray([str(t) for t in v])),
    "double3": (Sdf.ValueTypeNames.Double3, lambda v: Gf.Vec3d(*(float(c) for c in v))),
    "float3": (Sdf.ValueTypeNames.Float3, lambda v: Gf.Vec3f(*(float(c) for c in v))),
    "quatf": (Sdf.ValueTypeNames.Quatf, _quat),
    "double": (Sdf.ValueTypeNames.Double, float),
    "float": (Sdf.ValueTypeNames.Float, float),
    "bool": (Sdf.ValueTypeNames.Bool, bool),
    "token": (Sdf.ValueTypeNames.Token, str),
}


def custom(**values) -> dict:
    """customData with explicit USD types: str -> string, int -> int, float -> double, list -> string[]."""
    out = {}
    for k, v in values.items():
        if isinstance(v, bool):
            out[k] = Vt.Bool(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = Vt.Int(int(v))
        elif isinstance(v, (float, np.floating)):
            out[k] = Vt.Double(float(v))
        elif isinstance(v, (list, tuple)):
            out[k] = Vt.StringArray([str(s) for s in v])
        else:
            out[k] = str(v)
    return out


class UsdOut:
    """One USD layer being built. Paths are absolute prim paths ("/World/crate/geo")."""

    def __init__(self, default_prim: str, start: float | None = None, end: float | None = None,
                 fps: float | None = None, up_axis: str = "Z", meters_per_unit: float = 1.0):
        self.layer = Sdf.Layer.CreateAnonymous("orrunfx.usda")
        self.layer.defaultPrim = default_prim
        if start is not None and end is not None:
            self.layer.startTimeCode, self.layer.endTimeCode = float(start), float(end)
        if fps is not None:
            self.layer.timeCodesPerSecond = float(fps)
        self.layer.pseudoRoot.SetInfo("upAxis", up_axis)
        self.layer.pseudoRoot.SetInfo("metersPerUnit", float(meters_per_unit))

    def prim(self, path: str, type_name: str, data: dict | None = None, api: tuple[str, ...] = ()) -> str:
        spec = Sdf.CreatePrimInLayer(self.layer, path)
        spec.specifier = Sdf.SpecifierDef
        spec.typeName = type_name
        if data:
            spec.customData = data
        if api:
            spec.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=list(api)))
        return path

    def children(self, path: str) -> list[str]:
        spec = self.layer.GetPrimAtPath(path)
        return [c.name for c in spec.nameChildren] if spec else []

    def attr(self, prim: str, name: str, type_name: str, value=None, *, samples=None, interp: str | None = None):
        """An attribute: ``value`` (its default) or ``samples`` (pairs of frame and value), or both.
        "uniform token" style names set uniform variability."""
        uniform = type_name.startswith("uniform ")
        sdf_type, conv = _TYPES[type_name.removeprefix("uniform ")]
        spec = Sdf.AttributeSpec(self.layer.GetPrimAtPath(prim), name, sdf_type,
                                 Sdf.VariabilityUniform if uniform else Sdf.VariabilityVarying)
        if value is not None:
            spec.default = conv(value)
        if interp is not None:
            spec.SetInfo("interpolation", interp)
        if samples is not None:
            for frame, v in samples:
                self.layer.SetTimeSample(spec.path, float(frame), conv(v))
        return spec

    def rel(self, prim: str, name: str, target: str) -> None:
        spec = Sdf.RelationshipSpec(self.layer.GetPrimAtPath(prim), name, custom=False)
        spec.targetPathList.explicitItems.append(Sdf.Path(target))

    def save(self, path: str | Path) -> None:
        """Write the file: .usdc/.usd binary, anything else as text. Written beside it, then swapped in, so a
        failed export never leaves half a file in place of the last good one. Raises OSError on failure."""
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix == ".usdz":
            raise OSError(f"{p.name}: .usdz is a zip package; export .usdc and pack it with usdzip")
        binary = suffix in (".usdc", ".usd")
        tmp = p.with_name(f".{p.stem}.partial{'.usdc' if binary else '.usda'}")
        try:
            if suffix in (".usda", ".usdc", ".usd"):
                if not self.layer.Export(str(tmp), args={"format": "usdc"} if binary else {}):
                    raise OSError(f"could not write {p}")
            else:  # .txt and other names: the same text
                tmp.write_text(self.layer.ExportToString(), encoding="utf-8")
            os.replace(tmp, p)
        except Tf.ErrorException as e:  # OpenUSD reports a failed write as a C++ error, not an OSError
            raise OSError(f"could not write {p}: {str(e).strip().splitlines()[-1].strip()}") from None
        finally:
            tmp.unlink(missing_ok=True)
