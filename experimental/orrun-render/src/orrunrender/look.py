"""Read Orrastra's shared look definitions (``orrunfx.look``) into an Orrastra Render scene.

The app's Lit viewport, its Cycles export and Orrastra Render all describe materials with the same
Principled BSDF v2 names, so one look renders the same everywhere. This module only reads plain data: a
``Look`` / ``Material`` object, or the dicts ``Look.to_dict()`` and ``asdict(Material)`` give, so Orrastra
Render never imports the app (it stays separate until it is promoted).

What maps today: every material input Orrastra Render's Principled BSDF has (``orrunrender.principled``),
subsurface (weight, Radius x Scale), emission (colour x strength), the working space (ACEScg colours are
converted to linear Rec.709, the renderer's space), a constant or gradient world and the lamps (sun, point, spot,
area, as ``orrunrender.scene.Lamp``: Blender's units, with temperature, exposure, normalize, shape and spread), HDRI
worlds (a file or an image made in memory, e.g. the physical sky's bake), the studio sweep (``backdrop``, already
placed in world metres) and fog (``atmosphere``, a box in world metres: ``orrunrender.fog``, the scene's one
volume). ``apply_look`` lists what it skipped.
"""

from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass

import numpy as np

from . import night
from .controls import Visibility
from .lampfx import PATTERNS, Blocker, LampFx, LightPortal, Pattern, picture, read_ies
from .principled import Principled
from .scene import MAX_VOLUMES, EnvMap, Gaussians, Lamp, Material, Scene, Sky, quat_shining, quat_upright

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
    """An Orrastra Render material from an ``orrunfx.look.Material`` (or its dict)."""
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
    """An ``orrunfx.look.Light`` (or its dict) as an Orrastra Render lamp, in Cycles' terms: colour times the blackbody
    colour (``use_temperature``), power times 2^exposure (``Normalize`` off: times the lamp's area), area shape
    (square/rectangle/disk/ellipse, ``size`` x ``size_y``) and Spread. The look's ``size`` is the radius of a point
    or spot lamp, the edge of an area lamp and the sun's angular diameter in degrees. A light that is off has power 0."""
    d = _as_dict(li)
    kind = str(d.get("kind", "point"))
    size = float(d.get("size", 0.25))
    shape = str(d.get("shape", "square"))
    size_y = float(d.get("size_y", 0.0) or 0.0)
    sy = size if shape in ("square", "disk") or size_y <= 0 else size_y
    power = float(d.get("power", 1000.0)) * 2.0 ** float(d.get("exposure", 0.0))
    if not d.get("normalize", True):
        if kind == "area":
            power *= size * sy * (math.pi / 4.0 if shape in ("disk", "ellipse") else 1.0)
        elif kind in ("point", "spot"):
            power *= 4.0 * math.pi * max(size, 1e-3) ** 2
    if not d.get("enabled", True):
        power = 0.0
    color = np.asarray(_rgb(d.get("color", (1.0, 1.0, 1.0)), working_space))
    if d.get("use_temperature", False):
        color = color * np.asarray(blackbody_rgb(float(d.get("temperature", 6500.0))))
    color = color * np.asarray(_rgb(d.get("gel", (1.0, 1.0, 1.0)), working_space))
    kw = dict(kind=kind, power=power, color=tuple(float(c) for c in color),
              position=tuple(map(float, d.get("position", (0.0, 0.0, 3.0)))),
              rotation=quat_shining(d.get("direction", (0.0, 0.0, -1.0))), name=str(d.get("name", "")),
              lightgroup=str(d.get("lightgroup", "")))
    if kind in ("point", "spot"):
        kw["radius"] = size
    if kind == "spot":
        kw["spot_size"] = math.radians(float(d.get("spot_angle", 45.0)))
        kw["spot_blend"] = float(d.get("spot_blend", 0.15))
    if kind == "area":
        kw["size"] = (size, sy)
        kw["shape"] = "ellipse" if shape in ("disk", "ellipse") else "rectangle"
        kw["spread"] = math.radians(min(max(float(d.get("spread", 180.0)), 1.0), 180.0))
    if kind == "sun":
        kw["angle"] = math.radians(size)
    k = {f: float(d.get(f, 1.0)) for f in ("diffuse", "glossy", "transmission")}
    pattern, flap = str(d.get("pattern") or ""), float(d.get("flap_length") or 0.0)
    if pattern or flap > 0 or d.get("ies") or d.get("roll") or d.get("portal"):  # what stands on a lamp stands upright
        kw["rotation"] = quat_upright(d.get("direction", (0.0, 0.0, -1.0)), math.radians(float(d.get("roll") or 0.0)))
    fx = LampFx(ies=str(d.get("ies") or ""), factors=tuple(k.values()),
                flaps=tuple((float(d.get(f"flap_{side}", 90.0)), flap) for side in ("left", "right", "top", "bottom")),
                pattern=None if not pattern else Pattern(
                    pattern, float(d.get("pattern_distance", 0.5)), tuple(map(float, d.get("pattern_size", (0.0, 0.0)))),
                    tuple(map(float, d.get("pattern_offset", (0.0, 0.0)))), math.radians(float(d.get("pattern_rotation", 0.0))),
                    float(d.get("pattern_softness", 0.0)), bool(d.get("pattern_invert", False)),
                    float(d.get("pattern_strength", 1.0)), bool(d.get("pattern_repeat", False))))
    if not fx.plain:
        kw["fx"] = fx
    seen = Visibility(cast_shadow=bool(d.get("cast_shadow", True)), shown=bool(d.get("visible_camera", False)) and kind != "sun")
    if seen != Visibility():
        kw["seen"] = seen
    return Lamp(**kw)


def _readable(d: dict, notes: list[str]) -> dict:
    """A lamp's settings without a picture or a photometric file that can't be read; ``notes`` says which."""
    d, name = dict(d), d.get("name", "")
    if (p := str(d.get("pattern") or "")) and p not in PATTERNS:
        try:
            Pattern(p)
            picture(p)
        except (OSError, ValueError) as e:
            notes.append(f"light {name!r}: its pattern can't be read ({e}); it shines without one")
            d["pattern"] = ""
    if p := str(d.get("ies") or ""):
        try:
            read_ies(p)
        except (OSError, ValueError) as e:
            notes.append(f"light {name!r}: its photometric file can't be read ({e}); it shines evenly")
            d["ies"] = ""
    return d


def _turned(degrees) -> tuple[float, float, float, float]:
    """Degrees about X, then Y, then Z (Blender's XYZ Euler) as (w, x, y, z)."""
    (a, b, c), (x, y, z) = ([f(0.5 * math.radians(float(v))) for v in degrees] for f in (math.cos, math.sin))
    return (a * b * c + x * y * z, x * b * c - a * y * z, a * y * c + x * b * z, a * b * z - x * y * c)


def blackbody_rgb(kelvin: float) -> tuple[float, float, float]:
    """Blender's light Temperature colour (orrunfx.look.blackbody_rgb, the same fit; kept here so Orrastra Render never
    imports the app)."""
    t = float(kelvin)
    if t >= 12000.0:
        c = (0.8262954810464208, 0.9945080501520986, 1.566307710274283)
    elif t < 800.0:
        c = (5.413294490189271, -0.20319390035873933, -0.0822535242887164)
    else:
        i = 6 if t >= 6365 else 5 if t >= 3315 else 4 if t >= 1902 else 3 if t >= 1449 else 2 if t >= 1167 else \
            1 if t >= 965 else 0
        r, g, b = _BB_R[i], _BB_G[i], _BB_B[i]
        c = (r[0] / t + r[1] * t + r[2], g[0] / t + g[1] * t + g[2], ((b[0] * t + b[1]) * t + b[2]) * t + b[3])
    return (max(c[0], 0.0), max(c[1], 0.0), max(c[2], 0.0))


_BB_R = ((1.61919106e+03, -2.05010916e-03, 5.02995757e+00), (2.48845471e+03, -1.11330907e-03, 3.22621544e+00),
         (3.34143193e+03, -4.86551192e-04, 1.76486769e+00), (4.09461742e+03, -1.27446582e-04, 7.25731635e-01),
         (4.67028036e+03, 2.91258199e-05, 1.26703442e-01), (4.59509185e+03, 2.87495649e-05, 1.50345020e-01),
         (3.78717450e+03, 9.35907826e-06, 3.99075871e-01))
_BB_G = ((-4.88999748e+02, 6.04330754e-04, -7.55807526e-02), (-7.55994277e+02, 3.16730098e-04, 4.78306139e-01),
         (-1.02363977e+03, 1.20223470e-04, 9.36662319e-01), (-1.26571316e+03, 4.87340896e-06, 1.27054498e+00),
         (-1.42529332e+03, -4.01150431e-05, 1.43972784e+00), (-1.17554822e+03, -2.16378048e-05, 1.30408023e+00),
         (-5.00799571e+02, -4.59832026e-06, 1.09098763e+00))
_BB_B = ((5.96945309e-11, -4.85742887e-08, -9.70622247e-05, -4.07936148e-03),
         (2.40430366e-11, 5.55021075e-08, -1.98503712e-04, 2.89312858e-02),
         (-1.40949732e-11, 1.89878968e-07, -3.56632824e-04, 9.10767778e-02),
         (-3.61460868e-11, 2.84822009e-07, -4.93211319e-04, 1.56723440e-01),
         (-1.97075738e-11, 1.75359352e-07, -2.50542825e-04, -2.22783266e-02),
         (-1.61997957e-13, -1.64216008e-08, 3.86216271e-04, -7.38077418e-01),
         (6.72650283e-13, -2.73078809e-08, 4.24098264e-04, -7.52335691e-01))


def sweep_mesh(b: dict) -> tuple[np.ndarray, np.ndarray]:
    """A studio sweep (``orrunfx.look.Backdrop`` as a dict, in world metres: ``centre`` the subject's feet, ``yaw``
    degrees) as (vertices, triangles): a floor from ``front`` in front of the subject to ``distance`` behind it, a
    quarter-circle cove of ``radius``, then a wall up to ``height``. Faces point towards the subject (up / -Y)."""
    w, h = float(b.get("width", 4.0)), float(b.get("height", 2.4))
    dist, r, front = float(b.get("distance", 0.9)), float(b.get("radius", 0.5)), float(b.get("front", 3.0))
    r = min(max(r, 0.0), max(h - 1e-3, 0.0))
    prof = [(-front, 0.0), (dist - r, 0.0)]  # (y, z) along the profile
    n = 16
    for k in range(1, n + 1):
        a = 0.5 * math.pi * k / n
        prof.append((dist - r + r * math.sin(a), r - r * math.cos(a)))
    prof.append((dist, h))
    prof = [p for i, p in enumerate(prof) if i == 0 or math.dist(p, prof[i - 1]) > 1e-9]
    nx = 8
    xs = np.linspace(-w / 2, w / 2, nx + 1)
    v = np.array([(x, y, z) for (y, z) in prof for x in xs], np.float64)
    tris = []
    for i in range(len(prof) - 1):
        for j in range(nx):
            a, bb = i * (nx + 1) + j, i * (nx + 1) + j + 1
            c, dd = (i + 1) * (nx + 1) + j, (i + 1) * (nx + 1) + j + 1
            tris += [(a, bb, dd), (a, dd, c)]  # normal = up on the floor, -Y on the wall
    yaw = math.radians(float(b.get("yaw", 0.0)))
    rot = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    v = v @ rot.T + np.asarray(b.get("centre", (0.0, 0.0, 0.0)), np.float64)
    return v, np.asarray(tris, np.int64)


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
    elif kind == "hdri" and w.get("image") is not None:  # an image made in memory (the physical sky's bake)
        scene.set_env_map(EnvMap(np.asarray(w["image"], np.float32), strength, float(w.get("rotation", 0.0)),
                                 str(w.get("source", "sky"))))
    elif kind == "hdri":
        path = w.get("hdri", "")
        try:
            scene.set_env_map(str(path), strength, float(w.get("rotation", 0.0)))
        except (OSError, ValueError) as e:
            scene.environment = (0.05, 0.05, 0.05)
            notes.append(f"world HDRI {path!r} could not be read ({e}); a dim grey world instead")
    else:
        notes.append(f"world {kind!r}: not supported here; environment left unchanged")
    bd = d.get("backdrop")
    if bd:
        bd = _as_dict(bd)
        bm = bd.get("material") or {"name": "backdrop", "base_color": (0.18, 0.18, 0.18), "roughness": 0.9}
        scene.materials.append(material_from_look({**_as_dict(bm), "name": "backdrop"}, space))
        v, t = sweep_mesh(bd)
        scene.add_mesh("backdrop", v, t, len(scene.materials) - 1)
    for li in d.get("lights", []) or []:
        li_d = _readable(_as_dict(li), notes)
        lamp = lamp_from_look(li_d, space)
        if li_d.get("portal") and lamp.kind == "area":
            if li_d.get("enabled", True) and min(lamp.size) > 0:
                scene.light_portals.append(LightPortal(lamp.position, lamp.rotation, lamp.size, lamp.name))
            continue
        later = []
        lamp.volume = max(float(li_d.get("volume", 1.0)), 0.0)
        if lamp.volume != 1.0 and lamp.kind == "sun":
            later.append("volume")
        if later:
            notes.append(f"light {lamp.name!r}: {', '.join(later)} kept in the scene but not drawn by film yet")
        if lamp.kind == "sun" and any(x.kind == "sun" for x in scene.lamps):
            notes.append(f"light {lamp.name!r}: only one sun is drawn; this one is left out")
            continue
        scene.lamps.append(lamp)
    here = {x.name for x in scene.lamps}
    for bl in d.get("blockers") or ():
        bl = _as_dict(bl)
        on = tuple(bl.get("lights") or ())
        if not bl.get("enabled", True) or on and not here & set(on):  # (its lamps are off or gone: nothing to hold back)
            continue
        scene.blockers.append(Blocker(
            str(bl.get("kind", "rectangle")), tuple(map(float, bl.get("position", (0.0, 0.0, 2.0)))), _turned(bl.get("rotation", (0.0, 0.0, 0.0))),
            tuple(max(float(v), 1e-4) for v in bl.get("size", (1.0, 1.0, 1.0))), float(bl.get("density", 1.0)), float(bl.get("edge", 0.0)),
            _rgb(bl.get("color", (1.0, 1.0, 1.0)), space), tuple(x for x in on if x in here), str(bl.get("name", ""))))
    n = d.get("night")
    if n:
        n = _as_dict(n)
        if n.get("enabled", True):
            scene.night = night.plain(n)
            for li in night.lamps(scene.night, any(x.kind == "sun" for x in scene.lamps)):
                scene.lamps.append(lamp_from_look(li, space))
    a = d.get("atmosphere")
    if a:
        a = _as_dict(a)
        if not a.get("enabled", True):
            pass
        elif not a.get("lo") or not a.get("hi"):
            notes.append("fog: it needs a box (lo, hi); left out")
        elif len(scene.volumes) >= MAX_VOLUMES:
            notes.append(f"fog: the scene already has {MAX_VOLUMES} volumes, the most it can; the fog is left out")
        else:
            from .fog import fog_volume

            scene.add_volume(fog_volume(a["lo"], a["hi"], float(a.get("visibility", 30.0)),
                                        tuple(a.get("color", (0.9, 0.9, 0.9))), float(a.get("anisotropy", 0.5)),
                                        float(a.get("height", 0.0)), float(a.get("base", 0.0)),
                                        float(a.get("noise", 0.0)), float(a.get("noise_scale", 1.0)),
                                        int(a.get("seed", 0))))
    if float(d.get("exposure", 0.0)) != 0.0:
        notes.append("exposure: apply it when viewing (the renderer outputs scene-linear radiance)")
    return index, notes


def read_cloth_surfels(path, look=None, frame: float | None = None, scene: Scene | None = None) -> Gaussians:
    """Cloth surfels from an Orrastra USD cache (``/World/<garment>/Surfels``, Points with customData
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
