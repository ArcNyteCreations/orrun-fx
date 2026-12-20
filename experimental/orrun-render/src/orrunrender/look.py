"""Read Orrun FX's shared look definitions (``orrunfx.look``) into an Orrun Render scene.

The app's Lit viewport, its Cycles export and Orrun Render all describe materials with the same
Principled BSDF v2 names, so one look renders the same everywhere. This module only reads plain data: a
``Look`` / ``Material`` object, or the dicts ``Look.to_dict()`` and ``asdict(Material)`` give, so Orrun
Render never imports the app (it stays separate until it is promoted).

What maps today: every material input Orrun Render's Principled BSDF has (``orrunrender.principled``),
subsurface (weight, Radius x Scale), emission (colour x strength), the working space (ACEScg colours are
converted to linear Rec.709, the renderer's space), a constant or gradient world and the lamps (sun, point, spot,
area, as ``orrunrender.scene.Lamp``: Blender's units). Not yet: HDRI worlds; ``apply_look``
lists what it skipped.
"""

from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass

import numpy as np

from .principled import Principled
from .scene import Gaussians, Lamp, Material, Scene, Sky, quat_shining

# orrunfx.look.REC709_TO_ACESCG (Bradford D65 -> D60), inverted here to bring ACEScg colours back
_REC709_TO_ACESCG = np.array([[0.613097, 0.339523, 0.047379],
                              [0.070194, 0.916354, 0.013452],
                              [0.020616, 0.109570, 0.869815]])
_ACESCG_TO_REC709 = np.linalg.inv(_REC709_TO_ACESCG)

_PRINCIPLED_KEYS = ("metallic", "roughness", "ior", "specular_ior_level", "transmission_weight", "coat_weight",
                    "coat_roughness", "sheen_weight", "sheen_roughness")


def _as_dict(x) -> dict:
    if isinstance(x, dict):
        return x
    if is_dataclass(x):
        return asdict(x)
    raise TypeError(f"expected a look dataclass or dict, got {type(x).__name__}")


def _rgb(v, space: str) -> tuple[float, float, float]:
    c = np.asarray(v, dtype=np.float64)[:3]
    if space == "ACEScg":
        c = _ACESCG_TO_REC709 @ c
    return tuple(float(x) for x in c)


def material_from_look(m, working_space: str = "Rec709") -> Material:
    """An Orrun Render material from an ``orrunfx.look.Material`` (or its dict)."""
    d = _as_dict(m)
    kw = {k: float(d[k]) for k in _PRINCIPLED_KEYS if k in d}
    for k in ("specular_tint", "coat_tint", "sheen_tint"):
        if k in d:
            kw[k] = _rgb(d[k], working_space)
    if "coat_ior" in d:
        kw["coat_ior"] = float(d["coat_ior"])
    if "thin_walled" in d:
        kw["thin_walled"] = bool(d["thin_walled"])
    if "absorption" in d:
        kw["absorption"] = tuple(float(x) for x in d["absorption"])
    scale = float(d.get("subsurface_scale", 0.05))
    radius = tuple(max(float(r) * scale, 1e-6) for r in d.get("subsurface_radius", (1.0, 0.2, 0.1)))
    strength = float(d.get("emission_strength", 0.0))
    emission = tuple(c * strength for c in _rgb(d.get("emission_color", (1.0, 1.0, 1.0)), working_space))
    base = _rgb(d.get("base_color", (0.5, 0.5, 0.5)), working_space)
    return Material(albedo=base, emission=emission if strength > 0 else (0.0, 0.0, 0.0),
                    subsurface=min(max(float(d.get("subsurface_weight", 0.0)), 0.0), 1.0), subsurface_radius=radius,
                    name=str(d.get("name", "")), bsdf=Principled(**kw))


def lamp_from_look(li, working_space: str = "Rec709") -> Lamp:
    """An ``orrunfx.look.Light`` (or its dict) as an Orrun Render lamp. The look's ``size`` is the radius
    of a point or spot lamp, the edge of a square area lamp and the sun's angular diameter in degrees."""
    d = _as_dict(li)
    kind = str(d.get("kind", "point"))
    size = float(d.get("size", 0.25))
    kw = dict(kind=kind, power=float(d.get("power", 1000.0)), color=_rgb(d.get("color", (1.0, 1.0, 1.0)), working_space),
              position=tuple(map(float, d.get("position", (0.0, 0.0, 3.0)))),
              rotation=quat_shining(d.get("direction", (0.0, 0.0, -1.0))), name=str(d.get("name", "")))
    if kind in ("point", "spot"):
        kw["radius"] = size
    if kind == "spot":
        kw["spot_size"] = math.radians(float(d.get("spot_angle", 45.0)))
        kw["spot_blend"] = float(d.get("spot_blend", 0.15))
    if kind == "area":
        kw["size"] = (size, size)
    if kind == "sun":
        kw["angle"] = math.radians(size)
    return Lamp(**kw)


def apply_look(scene: Scene, look, names: list[str] | None = None) -> tuple[dict[str, int], list[str]]:
    """Adds the look's materials and lamps to ``scene`` and sets its world. ``names``: physical material names to
    resolve (default: the look's own materials). A ``Look`` object resolves names as the app does (scene
    override, then its library, then neutral grey); a dict only knows its own "materials". Returns
    (name -> material index, notes on what was not applied)."""
    resolve = getattr(look, "material", None)
    d = _as_dict(look)
    space = str(d.get("working_space", "Rec709"))
    mats = d.get("materials", {}) or {}
    names = list(mats) if names is None else list(dict.fromkeys(names))
    index: dict[str, int] = {}
    notes: list[str] = []
    for name in names:
        if callable(resolve):
            src = _as_dict(resolve(name))
        else:
            src = mats.get(name)
            if src is None:
                notes.append(f"material {name!r}: not in the look; neutral grey")
                src = {}
        scene.materials.append(material_from_look({**src, "name": name}, space))
        index[name] = len(scene.materials) - 1
    w = d.get("world") or {}
    kind = w.get("kind", "const")
    strength = float(w.get("strength", 1.0))
    if kind == "const":
        scene.environment = tuple(c * strength for c in _rgb(w.get("color", (0.05, 0.05, 0.05)), space))
    elif kind == "gradient":
        scene.sky = Sky(*(tuple(c * strength for c in _rgb(w.get(k, (0.2, 0.2, 0.2)), space))
                          for k in ("zenith", "horizon", "ground")))
        scene.environment = scene.sky.average()  # what reads only a constant world (none in the Slang renderer)
    else:
        notes.append(f"world {kind!r}: not supported yet; environment left unchanged")
    for li in d.get("lights", []) or []:
        scene.lamps.append(lamp_from_look(li, space))
    if float(d.get("exposure", 0.0)) != 0.0:
        notes.append("exposure: apply it when viewing (the renderer outputs scene-linear radiance)")
    return index, notes


def read_cloth_surfels(path, look=None, frame: float | None = None, scene: Scene | None = None) -> Gaussians:
    """Cloth surfels from an Orrun FX USD cache (``/World/<garment>/Surfels``, Points with customData
    kernel = "surfel"): positions and wxyz orientations at ``frame`` (default the first sample), scales
    (s, s, 0), opacities, primvars splatchar:albedo, orrun:material (an index into customData materials[])
    and orrun:shell. With ``scene`` and ``look``, each fabric name becomes a Principled material in the
    scene (``apply_look``) and the surfels point at it; the surfel's own albedo stays the base colour."""
    from pxr import Usd, UsdGeom  # usd-core: only this reader needs it

    stage = Usd.Stage.Open(str(path))
    prims = [p for p in stage.Traverse()
             if p.GetTypeName() == "Points" and p.GetCustomDataByKey("kernel") == "surfel"]
    if not prims:
        raise ValueError(f"{path}: no surfel Points (customData kernel = \"surfel\")")
    index: dict[str, int] = {}
    if scene is not None and look is not None:
        fabrics_all = [str(f) for p in prims for f in (p.GetCustomDataByKey("materials") or [])]
        index, _ = apply_look(scene, look, fabrics_all)
    parts = []
    for prim in prims:
        pts = UsdGeom.Points(prim)
        samples = pts.GetPointsAttr().GetTimeSamples()
        t = Usd.TimeCode(frame) if frame is not None else (Usd.TimeCode(samples[0]) if samples
                                                            else Usd.TimeCode.Default())
        pos = np.array(pts.GetPointsAttr().Get(t), dtype=np.float64).reshape(-1, 3)
        q = prim.GetAttribute("orientations").Get(t)
        rot = np.array([[x.GetReal(), *x.GetImaginary()] for x in q], dtype=np.float64).reshape(-1, 4)
        scales = np.array(prim.GetAttribute("scales").Get(t), dtype=np.float64).reshape(-1, 3)
        op_attr = prim.GetAttribute("opacities")
        op = (np.array(op_attr.Get(t), dtype=np.float64) if op_attr and op_attr.HasValue()
              else np.ones(len(pos)))
        pv = UsdGeom.PrimvarsAPI(prim)

        def primvar(name, default, pv=pv, t=t):
            v = pv.GetPrimvar(name)
            return np.array(v.Get(t)) if v and v.HasValue() else default

        alb = primvar("splatchar:albedo", np.full((len(pos), 3), 0.8)).astype(np.float64).reshape(-1, 3)
        mid = primvar("orrun:material", np.zeros(len(pos), dtype=np.int64)).astype(np.int64)
        shell = primvar("orrun:shell", np.zeros(len(pos), dtype=np.int64)).astype(np.int64)
        fabrics = [str(f) for f in (prim.GetCustomDataByKey("materials") or [])]
        material = np.full(len(pos), -1, dtype=np.int64)
        if index and fabrics:
            lut = np.array([index[f] for f in fabrics], dtype=np.int64)
            material = lut[np.clip(mid, 0, len(fabrics) - 1)]
        parts.append(Gaussians(pos, scales, rot, np.clip(op, 0.0, 1.0), np.clip(alb, 0.0, 1.0),
                               object_names=[str(prim.GetPath())], material=material, shell=shell))
    return parts[0] if len(parts) == 1 else Gaussians.concat(parts)
