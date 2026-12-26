"""Colour management through OpenColorIO: the one place that says how scene-linear light becomes what a screen shows.

The config is OCIO's built-in **ACES CG config** (``CONFIG``, pinned: ACES 2.1 output transforms, OCIO 2.6) with one
addition: **AgX**, our default view (``display.py``), built from OCIO transforms (Rec.709 -> inset matrix -> log2
allocation -> the contrast curve as a 1D LUT -> outset -> 2.2 power -> sRGB) so it lands on the same picture as
``display.agx`` (``tests/test_ocio.py``: within 0.004 of an 8-bit step). A studio config replaces ours whole only
when ``$ORRUNFX_OCIO`` names it (not plain ``$OCIO``: a config set for other programs names its displays and views
its own way); our names then map onto its own, falling back to its default display and view.

Views by the names the app and Blender use (``VIEWS``): AgX, Standard (the plain display encoding, clipped), ACES 2.0
(the SDR 100-nit ACES 2 output transform) and Raw. Displays: sRGB and Display P3 (``DISPLAYS``).

The renderer works in linear Rec.709 (``SCENE_LINEAR``); ACEScg colours are converted when they come in
(``look.py``). The viewport runs the same transform on the GPU: ``gpu_shader`` gives OCIO's own shader for the view
(its HLSL, which Slang compiles), with its lookup tables as buffers (``slang/realtime.py``).
"""

from __future__ import annotations

import functools
import os
import re

import numpy as np

CONFIG = "ocio://cg-config-v5.0.0_aces-v2.1_ocio-v2.6"
SCENE_LINEAR = "Linear Rec.709 (sRGB)"
DEFAULT_VIEW = "AgX"
DEFAULT_DISPLAY = "sRGB"
# our name -> the config's display
DISPLAYS = {"sRGB": "sRGB - Display", "Display P3": "Display P3 - Display"}
# our name -> the config's view per display (None: ours, added below)
_ACES_SDR = {"sRGB": "ACES 2.0 - SDR 100 nits (Rec.709)", "Display P3": "ACES 2.0 - SDR 100 nits (P3 D65)"}
VIEWS = ("AgX", "Standard", "ACES 2.0", "Raw")
# the renderer's own short names, kept working
_ALIASES = {"agx": "AgX", "standard": "Standard", "aces": "ACES 2.0", "raw": "Raw"}
AGX_LUT_SIZE = 4096


def view_name(view: str) -> str:
    """``view`` as one of ``VIEWS`` (accepts the renderer's lower-case names: agx, standard)."""
    v = _ALIASES.get(str(view), str(view))
    if v not in VIEWS:
        raise ValueError(f"view {view!r}: one of {', '.join(VIEWS)}")
    return v


def _ocio():
    try:
        import PyOpenColorIO as O  # noqa: N814, PLC0415
    except ImportError as e:  # pragma: no cover - a core dependency
        raise RuntimeError("OpenColorIO is not installed (pip install opencolorio)") from e
    return O


def _m44(m: np.ndarray) -> list[float]:
    """A row-vector 3x3 (``rgb @ m``) as OCIO's column-vector 4x4, row-major."""
    t = np.asarray(m, np.float64).T
    return [*t[0], 0.0, *t[1], 0.0, *t[2], 0.0, 0.0, 0.0, 0.0, 1.0]


def _agx_transform(O, display: str):  # noqa: N803
    """Reference (ACES2065-1) -> AgX on ``display`` (sRGB-encoded for sRGB, sRGB curve on P3 primaries for P3)."""
    from . import display as D  # noqa: PLC0415

    lut = O.Lut1DTransform(length=AGX_LUT_SIZE)
    x = np.linspace(0.0, 1.0, AGX_LUT_SIZE)
    y = D._contrast(x)  # noqa: SLF001
    for i, v in enumerate(y):
        lut.setValue(i, float(v), float(v), float(v))
    steps = [O.ColorSpaceTransform(src="ACES2065-1", dst=SCENE_LINEAR),
             O.RangeTransform(minInValue=1e-10, minOutValue=1e-10),
             O.MatrixTransform(_m44(D.INSET)),
             O.AllocationTransform(allocation=O.ALLOCATION_LG2, vars=[D.MIN_EV, D.MAX_EV]),
             lut,
             O.MatrixTransform(_m44(D.OUTSET)),
             O.RangeTransform(minInValue=0.0, minOutValue=0.0),
             O.ExponentTransform([2.2, 2.2, 2.2, 1.0])]
    if display == "Display P3":  # AgX's picture is made in Rec.709; shown on a P3 screen at the same colours
        steps.append(O.ColorSpaceTransform(src=SCENE_LINEAR, dst="Linear P3-D65"))
    steps += [O.RangeTransform(minInValue=0.0, maxInValue=1.0, minOutValue=0.0, maxOutValue=1.0),
              O.ExponentWithLinearTransform(gamma=[2.4, 2.4, 2.4, 1.0], offset=[0.055, 0.055, 0.055, 0.0],
                                            direction=O.TRANSFORM_DIR_INVERSE)]
    return O.GroupTransform(steps)


@functools.cache
def config():
    """The OCIO config: ``$ORRUNFX_OCIO`` when set, else the pinned built-in ACES CG config plus AgX."""
    O = _ocio()  # noqa: N806
    if os.environ.get("ORRUNFX_OCIO"):
        return O.Config.CreateFromFile(os.environ["ORRUNFX_OCIO"])
    c = O.Config.CreateFromBuiltinConfig(CONFIG)
    for ours, disp in DISPLAYS.items():
        cs = O.ColorSpace(referenceSpace=O.REFERENCE_SPACE_SCENE, name=f"AgX {ours}")
        cs.setFamily("Display")
        cs.setDescription("AgX (Troy Sobotka), Orrastra's default view: orrunrender/display.py")
        cs.setTransform(_agx_transform(O, ours), O.COLORSPACE_DIR_FROM_REFERENCE)
        c.addColorSpace(cs)
        c.addDisplayView(disp, "AgX", f"AgX {ours}")
    return c


def _resolve(view: str, display: str) -> tuple[str, str]:
    """(config display, config view) for our names. A studio config: the same names where it has them (an sRGB
    display may be "sRGB - Display"), else its default display / view."""
    v = view_name(view) if view in VIEWS or view in _ALIASES else str(view)
    if os.environ.get("ORRUNFX_OCIO"):
        c = config()
        disps = list(c.getDisplays())
        disp = next((d for d in (display, DISPLAYS.get(display, "")) if d in disps), c.getDefaultDisplay())
        views = list(c.getViews(disp))
        want = (v, {"Standard": "Un-tone-mapped", "ACES 2.0": _ACES_SDR.get(display, "")}.get(v, ""))
        return disp, next((w for w in want if w in views), c.getDefaultView(disp))
    if display not in DISPLAYS:
        raise ValueError(f"display {display!r}: one of {', '.join(DISPLAYS)}")
    cv = {"AgX": "AgX", "Standard": "Un-tone-mapped", "ACES 2.0": _ACES_SDR[display], "Raw": "Raw"}[v]
    return DISPLAYS[display], cv


@functools.cache
def processor(view: str = DEFAULT_VIEW, display: str = DEFAULT_DISPLAY, look: str = ""):
    """OCIO's processor from scene-linear Rec.709 to ``display`` through ``view`` (and an OCIO look)."""
    O = _ocio()  # noqa: N806
    c = config()
    disp, v = _resolve(view, display)
    src = SCENE_LINEAR if c.getColorSpace(SCENE_LINEAR) is not None else "scene_linear"  # a studio config's role
    t = O.DisplayViewTransform(src=src, display=disp, view=v)
    if look:
        lt = O.LookTransform(src=src, dst=src, looks=look)
        t = O.GroupTransform([lt, t])
    return c.getProcessor(t)


def to_display(img: np.ndarray, view: str = DEFAULT_VIEW, exposure: float = 0.0, display: str = DEFAULT_DISPLAY,
               look: str = "") -> np.ndarray:
    """Scene-linear Rec.709 (..., 3) -> display-encoded floats in [0, 1] (OCIO's CPU path)."""
    a = np.ascontiguousarray(np.asarray(img, np.float32)[..., :3] * np.float32(2.0**exposure))
    shape = a.shape
    flat = a.reshape(-1, 3).copy()
    processor(view, display, look).getDefaultCPUProcessor().applyRGB(flat)
    return np.clip(flat.reshape(shape), 0.0, 1.0)


# --- GPU: OCIO's own shader for Slang ---------------------------------------------------------------------------

_TEX = re.compile(r"^\s*(Texture[123]D)\s+(\w+)\s*;\s*$", re.M)
_SAMPLER = re.compile(r"^\s*SamplerState\s+\w+\s*;\s*$", re.M)


@functools.cache
def gpu_shader(view: str = DEFAULT_VIEW, display: str = DEFAULT_DISPLAY, look: str = "") -> tuple[str, dict]:
    """(Slang source of ``float4 ocio_display(float4)``, {buffer name: float32 (n, 4) table}) for the view.

    OCIO writes HLSL for the transform (``GPU_LANGUAGE_HLSL_DX11``); its lookup tables are textures sampled at texel
    centres (1D) or trilinearly (3D). Slang compiles the HLSL as it is; each texture becomes a
    ``StructuredBuffer<float4>`` with a small function that samples it the same way (linear between texel
    centres, clamped at the ends), so no texture or sampler needs binding."""
    O = _ocio()  # noqa: N806
    p = processor(view, display, look).getOptimizedGPUProcessor(O.OPTIMIZATION_DEFAULT)
    d = O.GpuShaderDesc.CreateShaderDesc(language=O.GPU_LANGUAGE_HLSL_DX11, functionName="ocio_display",
                                         resourcePrefix="ocio_")
    d.setTextureMaxWidth(1 << 20)  # 1D tables stay 1D
    p.extractGpuShaderInfo(d)
    if list(d.getUniforms()):
        raise RuntimeError("OCIO view with dynamic properties (uniforms) is not supported")
    src = d.getShaderText()
    tables: dict[str, np.ndarray] = {}
    helpers: list[str] = []
    for t in d.getTextures():
        vals = np.asarray(t.getValues(), np.float32)
        ch = 1 if t.channel == O.GpuShaderDesc.TEXTURE_RED_CHANNEL else 3
        rows = vals.reshape(-1, ch)
        if t.height != 1:
            raise RuntimeError(f"OCIO 2D table {t.textureName} ({t.width}x{t.height}) is not supported")
        tab = np.zeros((rows.shape[0], 4), np.float32)
        tab[:, :ch] = rows
        tables[t.textureName] = tab
        n = rows.shape[0]
        helpers.append(
            f"StructuredBuffer<float4> {t.textureName};\n"
            f"float4 {t.textureName}_at(float u)\n{{\n"
            f"    float x = clamp(u * {n}.0 - 0.5, 0.0, {n - 1}.0);\n"
            f"    int i = min(int(x), {max(n - 2, 0)});\n"
            f"    return lerp({t.textureName}[i], {t.textureName}[min(i + 1, {n - 1})], x - float(i));\n}}\n")
    for t in d.get3DTextures():
        e = int(t.edgeLen)
        vals = np.asarray(t.getValues(), np.float32).reshape(-1, 3)
        tab = np.zeros((vals.shape[0], 4), np.float32)
        tab[:, :3] = vals
        tables[t.textureName] = tab
        # OCIO's 3D tables: red varies fastest (index = r + e * (g + e * b))
        helpers.append(
            f"StructuredBuffer<float4> {t.textureName};\n"
            f"float4 {t.textureName}_at(float3 u)\n{{\n"
            f"    float3 x = clamp(u * {e}.0 - 0.5, 0.0, {e - 1}.0);\n"
            f"    int3 i = min(int3(x), int3({e - 2}));\n"
            f"    float3 f = x - float3(i);\n"
            f"    float4 c = 0.0;\n"
            f"    for (int k = 0; k < 8; k++)\n    {{\n"
            f"        int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);\n"
            f"        float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) * (o.z == 1 ? f.z : 1.0 - f.z);\n"
            f"        int3 j = i + o;\n"
            f"        c += w * {t.textureName}[j.x + {e} * (j.y + {e} * j.z)];\n    }}\n"
            f"    return c;\n}}\n")
    src = _SAMPLER.sub("", _TEX.sub("", src))
    for name in tables:
        src = re.sub(rf"\b{name}\.Sample\(\s*{name}Sampler\s*,", f"{name}_at(", src)
    if "Sample(" in src:
        raise RuntimeError("OCIO shader samples a table this module does not know")
    return "\n".join(helpers) + src, tables


__all__ = ["CONFIG", "DEFAULT_DISPLAY", "DEFAULT_VIEW", "DISPLAYS", "SCENE_LINEAR", "VIEWS", "config", "gpu_shader",
           "processor", "to_display", "view_name"]
