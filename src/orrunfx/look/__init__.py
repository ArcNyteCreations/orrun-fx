"""One look for every renderer: materials, lights, world and colour settings as plain data.

The Lit viewport, the Cycles export and Orrastra Render all read the same definitions, so a scene looks the
same in each of them (the EEVEE-versus-Cycles mismatch is what this avoids). Plain data only: dataclasses,
tuples and JSON, with no GL, Warp, Blender or experimental imports, so any of them can depend on it.

Names follow Blender's Principled BSDF (v2, Blender 4 and later) so the Cycles export is one to one:
``base_color`` is the "Base Color" input, ``subsurface_radius`` is "Subsurface Radius", and so on. Units are
Blender's: metres, watts for point/spot/area lights, W/m^2 for the sun, exposure in stops. Colours are
linear in the scene's working space (``Look.working_space``) and the view transform is AgX.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

RGB = tuple[float, float, float]


def _rgb(xs) -> RGB:
    """Three floats as an RGB (or xyz) tuple."""
    a, b, c = xs
    return (float(a), float(b), float(c))

WORKING_SPACES = (
    "Rec709",
    "ACEScg",
)  # Rec709 = linear Rec.709 / sRGB primaries (Blender's default)
VIEWS = ("AgX", "Standard")
LIGHT_KINDS = ("sun", "point", "spot", "area")
AREA_SHAPES = ("square", "rectangle", "disk", "ellipse")
WORLD_KINDS = ("const", "gradient", "hdri", "sky")

# Principled BSDF v2 inputs, our name -> Blender's socket name
BLENDER_INPUTS = {
    "base_color": "Base Color",
    "metallic": "Metallic",
    "roughness": "Roughness",
    "ior": "IOR",
    "alpha": "Alpha",
    "subsurface_weight": "Subsurface Weight",
    "subsurface_radius": "Subsurface Radius",
    "subsurface_scale": "Subsurface Scale",
    "specular_ior_level": "Specular IOR Level",
    "transmission_weight": "Transmission Weight",
    "coat_weight": "Coat Weight",
    "coat_roughness": "Coat Roughness",
    "sheen_weight": "Sheen Weight",
    "sheen_roughness": "Sheen Roughness",
    "emission_color": "Emission Color",
    "emission_strength": "Emission Strength",
}


def _rgb(v) -> RGB:
    r, g, b = (float(x) for x in v)
    return (r, g, b)


@dataclass(frozen=True)
class Material:
    """A Principled BSDF v2 surface. Defaults are Blender's, except a mid-grey base colour."""

    name: str = "default"
    base_color: RGB = (0.5, 0.5, 0.5)  # linear, working space
    metallic: float = 0.0
    roughness: float = 0.5
    ior: float = 1.5
    alpha: float = 1.0
    subsurface_weight: float = 0.0
    subsurface_radius: RGB = (
        1.0,
        0.2,
        0.1,
    )  # mean free path per channel, x subsurface_scale [m]
    subsurface_scale: float = 0.05
    specular_ior_level: float = 0.5
    transmission_weight: float = 0.0
    absorption: RGB = (0.0, 0.0, 0.0)  # inside a transmissive solid, per metre (Beer-Lambert; Orrastra Render film)
    coat_weight: float = 0.0
    coat_roughness: float = 0.03
    sheen_weight: float = 0.0
    sheen_roughness: float = 0.5
    emission_color: RGB = (1.0, 1.0, 1.0)
    emission_strength: float = 0.0

    def blender_inputs(self) -> dict[str, object]:
        """Principled BSDF socket name -> value, ready for ``node.inputs[k].default_value = v``
        (colours get alpha 1 as Blender's RGBA sockets want)."""
        out: dict[str, object] = {}
        for ours, theirs in BLENDER_INPUTS.items():
            v = getattr(self, ours)
            out[theirs] = (*v, 1.0) if ours in ("base_color", "emission_color") else v
        return out

    def display_rgb(self) -> RGB:
        """The base colour encoded for a display (sRGB curve), as the Lit viewport's shaders take it."""
        return tuple(linear_to_srgb(c) for c in self.base_color)  # type: ignore[return-value]


@dataclass(frozen=True)
class Light:
    """A lamp in Blender's terms (Blender 5 light settings, read from its source; docs/plans/lighting.md).
    ``direction`` points the way the light travels for sun/spot/area.

    Radiance follows Cycles exactly (orrunrender.scene.Lamp): an area lamp of power P and area A is a one-sided
    emitter of radiance P / (pi A) (disk and ellipse: A = pi/4 size size_y); a point or spot lamp a sphere of radiance
    P / (4 pi r^2 pi); the sun a disc of radiance E / (pi sin^2(angle / 2)). ``effective_color()`` folds in the
    blackbody ``temperature`` (when ``use_temperature``) and ``effective_power()`` the ``exposure`` (stops) and
    ``normalize`` = False (power then means per unit area / per unit sphere area, as Blender's "Normalize" off)."""

    name: str
    kind: str = "point"  # sun | point | spot | area
    color: RGB = (1.0, 1.0, 1.0)
    power: float = 1000.0  # watts (point/spot/area); for a sun: strength in W/m^2
    position: tuple[float, float, float] = (0.0, 0.0, 3.0)
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    size: float = 0.25  # radius (point/spot), edge length (area), angular diameter in degrees (sun)
    spot_angle: float = 45.0  # degrees, full cone
    spot_blend: float = 0.15
    size_y: float = 0.0  # an area light's second edge (its local Y), 0 = the same as size
    shape: str = "square"  # area: square | rectangle | disk | ellipse
    spread: float = 180.0  # area: degrees; under 180 narrows the beam like a honeycomb grid (Cycles' Spread)
    temperature: float = 6500.0  # kelvin, used when use_temperature
    use_temperature: bool = False
    exposure: float = 0.0  # stops on top of power
    normalize: bool = True
    cast_shadow: bool = True
    camera: bool = True  # seen directly by the camera (area lamps)
    volume: float = 1.0  # how much it lights fog and smoke (Blender's volume factor)
    lightgroup: str = ""
    enabled: bool = True
    # from here on (LIGHT_LATER): left out of a file while they are as they start
    visible_camera: bool = False  # the camera sees the lamp itself shine (Blender's Ray Visibility > Camera, off for lights)
    diffuse: float = 1.0  # how much it lights by dull, by shiny and by see-through surfaces (Blender's names)
    glossy: float = 1.0
    transmission: float = 1.0
    gel: RGB = (1.0, 1.0, 1.0)  # a colored sheet in front: what it lets through of red, green and blue
    ies: str = ""  # a photometric file (.ies): how strongly a real lamp shines each way (Blender's IES Texture)
    roll: float = 0.0  # degrees about its local Z; 0 keeps its picture and its flaps upright
    pattern: str = ""  # a picture the light shines through: one of PATTERNS, or a file; "" = none
    pattern_distance: float = 0.5  # m in front of the lamp; farther falls sharper (0: on the lamp itself)
    pattern_size: tuple[float, float] = (0.0, 0.0)  # m wide and high; 0 = as wide as the light is there
    pattern_offset: tuple[float, float] = (0.0, 0.0)  # moved right and up, in shares of its size
    pattern_rotation: float = 0.0  # degrees
    pattern_softness: float = 0.0  # 0..1
    pattern_strength: float = 1.0  # 0 = no pattern, 1 = all of it
    pattern_invert: bool = False
    pattern_repeat: bool = False
    flap_length: float = 0.0  # m; 0 = no flaps (barn doors)
    flap_left: float = 90.0  # degrees: 90 wide open, 0 straight ahead, under 0 folded in over the light
    flap_right: float = 90.0
    flap_top: float = 90.0
    flap_bottom: float = 90.0
    portal: bool = False  # area: gives no light, shows the sky's light the way in (Blender's Portal)

    def __post_init__(self):
        if self.kind not in LIGHT_KINDS:
            raise ValueError(f"light kind {self.kind!r} is not one of {LIGHT_KINDS}")
        if self.shape not in AREA_SHAPES:
            raise ValueError(f"area shape {self.shape!r} is not one of {AREA_SHAPES}")

    def later(self) -> dict:
        """The settings of LIGHT_LATER that were changed."""
        return {k: v for k in LIGHT_LATER if (v := getattr(self, k)) != getattr(Light, k)}

    def towards(self) -> tuple[float, float, float]:
        """Unit vector from the surface towards the light (for a sun)."""
        d = [-x for x in self.direction]
        n = math.sqrt(sum(x * x for x in d)) or 1.0
        return (d[0] / n, d[1] / n, d[2] / n)

    def size_xy(self) -> tuple[float, float]:
        """An area lamp's two edges (square and disk use ``size`` for both)."""
        y = self.size if self.shape in ("square", "disk") or self.size_y <= 0 else self.size_y
        return (float(self.size), float(y))

    def effective_color(self) -> RGB:
        """Colour times the blackbody colour of ``temperature`` (Rec.709 linear, luminance 1) when it is on, times the gel."""
        c = _rgb(a * g for a, g in zip(self.color, self.gel, strict=True))
        if not self.use_temperature:
            return c
        t = blackbody_rgb(self.temperature)
        return _rgb(a * k for a, k in zip(c, t, strict=True))

    def effective_power(self) -> float:
        """Power with exposure and Normalize applied (Blender: normalize off = power per m^2 of the area lamp, or
        per m^2 of a point lamp's sphere, so a bigger lamp gives more light)."""
        p = float(self.power) * 2.0 ** float(self.exposure)
        if not self.normalize:
            if self.kind == "area":
                sx, sy = self.size_xy()
                p *= sx * sy * (math.pi / 4.0 if self.shape in ("disk", "ellipse") else 1.0)
            elif self.kind in ("point", "spot"):
                p *= 4.0 * math.pi * max(self.size, 1e-3) ** 2
        return p if self.enabled and not (self.portal and self.kind == "area") else 0.0

    def radiance_scale(self) -> RGB:
        """Colour x strength, the factor a direct-light shader multiplies by (sun: irradiance)."""
        p = self.effective_power()
        return _rgb(c * p for c in self.effective_color())

    def irradiance_at(self, point) -> float:
        """About how much light (W/m^2, Blender's unit; the sun's strength) the lamp puts on a surface at ``point``
        facing it, from the formulas above (small-source limit). Lit's key light and the presets use it."""
        p = self.effective_power()
        if self.kind == "sun":
            return p
        d2 = max(sum((a - b) ** 2 for a, b in zip(self.position, point, strict=True)), 1e-6)
        if self.kind == "area":
            to = [b - a for a, b in zip(self.position, point, strict=True)]
            n = math.sqrt(sum(x * x for x in to)) or 1.0
            dn = math.sqrt(sum(x * x for x in self.direction)) or 1.0
            cos_l = max(sum(a * b for a, b in zip(to, self.direction, strict=True)) / (n * dn), 0.0)
            return p * cos_l / (math.pi * d2)
        e = p / (4.0 * math.pi * math.pi * d2)
        if self.kind == "spot":
            to = [b - a for a, b in zip(self.position, point, strict=True)]
            n = math.sqrt(sum(x * x for x in to)) or 1.0
            dn = math.sqrt(sum(x * x for x in self.direction)) or 1.0
            c = sum(a * b for a, b in zip(to, self.direction, strict=True)) / (n * dn)
            e *= spot_factor(c, self.spot_angle, self.spot_blend)
        return e


LIGHT_LATER = tuple(f.name for f in fields(Light))[[f.name for f in fields(Light)].index("visible_camera"):]
PATTERNS = ("window", "blinds", "leaves", "branches", "bars", "grid", "dots", "breakup", "clouds", "water", "gradient")  # orrunrender.lampfx
BLOCKER_KINDS = ("rectangle", "disk", "box", "sphere")


@dataclass(frozen=True)
class Blocker:
    """Something that holds light back and is itself never seen (a flag, a net, a scrim on a film set)."""

    name: str
    kind: str = "rectangle"  # rectangle | disk | box | sphere
    position: tuple[float, float, float] = (0.0, 0.0, 2.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)  # degrees about X, then Y, then Z; a flat one lies level at 0
    size: tuple[float, float, float] = (1.0, 1.0, 1.0)  # m: wide, high, deep
    density: float = 1.0  # 1 stops all light, 0 none
    edge: float = 0.0  # 0..1: the share of it that fades out at its edge
    color: RGB = (1.0, 1.0, 1.0)  # tints the light that comes through
    lights: tuple[str, ...] = ()  # the lamps it works on; none = all of them, the sun too
    enabled: bool = True

    def __post_init__(self):
        if self.kind not in BLOCKER_KINDS:
            raise ValueError(f"blocker kind {self.kind!r} is not one of {BLOCKER_KINDS}")


def spot_factor(cos_t: float, angle_deg: float, blend: float) -> float:
    """Cycles' spot attenuation: smoothstep(0, 1, (cos t - cos(a/2)) / ((1 - cos(a/2)) blend)), 0 outside."""
    ca = math.cos(math.radians(angle_deg) / 2.0)
    if cos_t <= ca:
        return 0.0
    if blend <= 0.0:
        return 1.0
    x = min((cos_t - ca) / ((1.0 - ca) * blend), 1.0)
    return x * x * (3.0 - 2.0 * x)


# Blender's blackbody fit (intern/cycles/kernel/tables.h + svm/math_util.h, adapted from Open Shading Language,
# BSD-3-Clause): R and G = a/t + b t + c, B = ((a t + b) t + c) t + d, per temperature band; linear Rec.709.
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


def blackbody_rgb(kelvin: float) -> RGB:
    """Linear Rec.709 colour of a blackbody at ``kelvin`` exactly as Blender's light Temperature and Blackbody node
    give it (``IMB_colormanagement_blackbody_temperature_to_rgb``: the fit above, clamped at 0; 800-12000 K, constant
    outside)."""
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


@dataclass(frozen=True)
class World:
    """The background light. ``gradient`` is a ground/horizon/zenith sky (Cycles: a gradient on the
    world's direction Z); ``hdri`` reads an environment image."""

    kind: str = "gradient"
    color: RGB = (0.05, 0.05, 0.05)  # const
    strength: float = 1.0
    zenith: RGB = (0.13, 0.14, 0.16)
    horizon: RGB = (0.34, 0.345, 0.355)
    ground: RGB = (0.07, 0.07, 0.072)
    hdri: str = ""  # when kind == "hdri": a file path, or a name in look.lighting.HDRIS (found in ORRUNFX_HDRI_DIR)
    rotation: float = 0.0  # degrees about Z
    # kind == "sky": Blender 5's Sky Texture, Multiple Scattering (look/sky.py), with its sun as a sun lamp
    sun_elevation: float = 15.0  # degrees
    sun_rotation: float = 0.0  # degrees
    sun_size: float = 0.545  # degrees
    sun_intensity: float = 1.0
    sun_disc: bool = True
    altitude: float = 100.0  # metres
    air: float = 1.0
    aerosol: float = 1.0
    ozone: float = 1.0

    def __post_init__(self):
        if self.kind not in WORLD_KINDS:
            raise ValueError(f"world kind {self.kind!r} is not one of {WORLD_KINDS}")


@dataclass(frozen=True)
class Backdrop:
    """A seamless studio sweep (a cyc): a floor that curves up into a back wall through a quarter-circle cove, so
    the subject stands on an endless matte ground: ``distance`` from the subject's centre to where the wall starts,
    the cove ``radius``, ``width``, wall ``height`` and how far the floor runs ``front`` towards the camera.
    ``yaw``: degrees about Z (0 = the wall on the +Y side, behind a subject seen from -Y); ``centre`` (x, y, z) the
    subject's feet. Metres."""

    width: float = 4.0
    height: float = 2.4
    distance: float = 0.9
    radius: float = 0.5
    front: float = 3.0
    yaw: float = 0.0
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    material: Material | None = None  # None = mid-grey matte (BACKDROP_GREY)


@dataclass(frozen=True)
class Atmosphere:
    """Fog in the shot (orrunrender.fog): even, height or patchy fog in a box, lit by the lamps, so light shafts
    ("god rays") and spot beams show where light passes. ``visibility``: metres at which fog hides a dark object
    (Koschmieder: extinction 3.912 / visibility); ``color``: how much light a droplet scatters rather than absorbs
    (linear albedo); ``anisotropy``: forward scattering (0 even, 0.7+ strong shafts looking towards the light);
    ``height`` > 0: the fog halves every ``height`` m above ``base`` (z, m); ``noise`` 0..1 patchiness at
    ``noise_scale`` m. The box is ``lo``..``hi`` (m); empty = the subject's stage (look/lighting.py)."""

    visibility: float = 30.0
    color: RGB = (0.9, 0.9, 0.9)
    anisotropy: float = 0.5
    height: float = 0.0
    base: float = 0.0
    noise: float = 0.0
    noise_scale: float = 1.0
    seed: int = 0
    lo: tuple[float, ...] = ()
    hi: tuple[float, ...] = ()
    enabled: bool = True

    def __post_init__(self):
        if not (self.visibility > 0 and math.isfinite(self.visibility)):
            raise ValueError("fog visibility is a distance in meters above 0")
        if not -0.95 <= self.anisotropy <= 0.95:
            raise ValueError("fog anisotropy is from -0.95 to 0.95")
        if not 0.0 <= self.noise <= 1.0:
            raise ValueError("fog noise is from 0 to 1")
        if len(self.lo) not in (0, 3) or len(self.hi) not in (0, 3) or len(self.lo) != len(self.hi):
            raise ValueError("fog box: lo and hi are both empty or both three numbers")


MOON_SURFACES = ("moon", "cratered", "smooth", "banded", "ice", "lava")
STAR_CATALOGS = ("invented", "earth")


@dataclass(frozen=True)
class Moon:
    """A moon in the night sky (orrunrender.night draws it). ``azimuth``: degrees clockwise from +Y, as the sky's Sun
    Rotation; ``elevation`` above the horizon; ``size``: how wide it looks in degrees (ours is 0.52); ``phase``: 0 new,
    0.25 the right half lit, 0.5 full, 0.75 the left half; ``tilt``: turns the lit side, ``roll`` the whole face
    (degrees anticlockwise), ``surface_turn`` which side it shows. ``surface``: "moon" is ours (NASA's map), the others
    are made from ``seed``; ``color2`` is their darker plains, bands, cracks or lava. ``brightness``: how bright it is
    drawn; ``light``: what it throws on the scene when it is up (W/m^2 on a surface facing it, whatever its phase; a sun
    lamp of 3 is a normal key), in ``light_color``. ``glow``: the soft halo, ``glow_size`` degrees wide; ``dark_side``:
    how much of the unlit part shows."""

    name: str = "Moon"
    azimuth: float = 0.0
    elevation: float = 25.0
    size: float = 0.52
    phase: float = 0.5
    tilt: float = 0.0
    color: RGB = (1.0, 0.98, 0.94)
    color2: RGB = (0.5, 0.42, 0.36)
    brightness: float = 2.0
    surface: str = "moon"
    seed: int = 0
    contrast: float = 1.0
    relief: float = 1.0
    surface_turn: float = 0.0
    roll: float = 0.0
    glow: float = 0.3
    glow_size: float = 3.0
    dark_side: float = 0.01
    light: float = 0.0
    light_color: RGB = (0.72, 0.82, 1.0)
    enabled: bool = True

    def __post_init__(self):
        if self.surface not in MOON_SURFACES:
            raise ValueError(f"moon surface {self.surface!r} is not one of {MOON_SURFACES}")

    def towards(self) -> tuple[float, float, float]:
        a, e = math.radians(self.azimuth), math.radians(self.elevation)
        return (math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e))


@dataclass(frozen=True)
class Night:
    """Stars, a milky way and moons, drawn behind everything on top of any world. ``catalog``: "invented" stars from
    ``seed`` (as many as a real sky has, times ``density``) or "earth", the real ones; ``faintest``: the faintest
    magnitude shown (6 is a dark night's limit for the eye, 8 the most there is); ``size``: a star's width in degrees
    (never under a pixel); ``saturation`` of the stars' colours; ``twinkle`` 0..1; ``latitude`` and ``turn`` (the local
    sidereal time in degrees) set which part of the star map is up, ``turn_speed`` turns it (degrees a second; the real
    sky does 0.0042); ``haze``: how much the air dims and reddens what is low; ``below_horizon``: also draw what is under
    the horizon (space, a scene high up). ``fade_in_daylight``: stars go out as a physical sky's sun comes up."""

    stars: bool = True
    catalog: str = "invented"
    seed: int = 0
    density: float = 1.0
    brightness: float = 1.0
    faintest: float = 7.0
    size: float = 0.02
    saturation: float = 1.0
    twinkle: float = 0.0
    latitude: float = 45.0
    turn: float = 0.0
    turn_speed: float = 0.0
    haze: float = 0.5
    below_horizon: bool = False
    fade_in_daylight: bool = True
    milky_way: float = 1.0
    milky_way_color: RGB = (1.0, 0.96, 0.92)
    milky_way_dust: float = 1.0
    milky_way_tilt: float = 60.0
    milky_way_turn: float = 0.0
    moons: tuple[Moon, ...] = ()
    enabled: bool = True

    def __post_init__(self):
        if self.catalog not in STAR_CATALOGS:
            raise ValueError(f"star catalog {self.catalog!r} is not one of {STAR_CATALOGS}")

    def lit_moons(self) -> list[Moon]:
        """The moons that throw light, strongest first."""
        up = [m for m in self.moons if m.enabled and m.light > 0.0
              and (self.below_horizon or m.elevation + 0.5 * m.size > 0.0)]
        return sorted(up, key=lambda m: -m.light) if self.enabled else []


@dataclass
class Look:
    """Everything a renderer needs besides geometry: colour settings, lights, world, materials."""

    working_space: str = "Rec709"
    view: str = "AgX"
    exposure: float = 0.0  # stops, as Blender's Film > Exposure
    lights: list[Light] = field(default_factory=list)
    world: World = field(default_factory=World)
    materials: dict[str, Material] = field(
        default_factory=dict
    )  # scene overrides on top of LIBRARY
    floor: Material | None = None  # the studio floor (None = no floor)
    preset: str = ""  # the lighting preset this look came from (look/lighting.py; "" = made by hand)
    backdrop: Backdrop | None = None  # a seamless studio sweep behind the subject (replaces the floor)
    atmosphere: Atmosphere | None = None  # fog, height fog, light shafts (None = clear air)
    night: Night | None = None  # stars, a milky way and moons behind everything (None = none)
    blockers: list[Blocker] = field(default_factory=list)  # what holds the lamps' light back

    def __post_init__(self):
        if self.working_space not in WORKING_SPACES:
            raise ValueError(
                f"working space {self.working_space!r} is not one of {WORKING_SPACES}"
            )
        if self.view not in VIEWS:
            raise ValueError(f"view {self.view!r} is not one of {VIEWS}")

    def material(self, name: str | None) -> Material:
        """The scene's material by name: its own override, else the library's, else neutral grey."""
        if name and name in self.materials:
            return self.materials[name]
        return material(name)

    def key(self) -> Light | None:
        """The strongest sun, which casts the viewport's shadow map (None if there is no sun)."""
        suns = [x for x in self.lights if x.kind == "sun"]
        return max(suns, key=lambda x: x.power) if suns else None

    def key_light(self, point=(0.0, 0.0, 1.0)) -> tuple[tuple[float, float, float], RGB] | None:
        """(direction towards the light, colour x irradiance at ``point``) of the light that puts the most light on
        ``point``, any kind (Lit's one shadowed key light); None without enabled lights."""
        best = None
        for li in [*self.lights, *self.moon_lights()]:
            if not li.enabled:
                continue
            e = li.irradiance_at(point)
            if best is None or e > best[0]:
                best = (e, li)
        if best is None or best[0] <= 0.0:
            return None
        e, li = best
        if li.kind == "sun":
            d = li.towards()
        else:
            v = [a - b for a, b in zip(li.position, point, strict=True)]
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            d = (v[0] / n, v[1] / n, v[2] / n)
        return d, _rgb(c * e for c in li.effective_color())

    def moon_lights(self) -> list[Light]:
        """The moons' light as sun lamps (what the light and exposure sums need; renderers place their own)."""
        return [Light(f"moon {m.name}", "sun", power=m.light, color=m.light_color, size=max(m.size, 0.05),
                      direction=_rgb(-x for x in m.towards())) for m in (self.night.lit_moons() if self.night else ())]

    def exposure_scale(self) -> float:
        return 2.0**self.exposure

    # -- files --------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        for li, row in zip(self.lights, d["lights"], strict=True):  # a plain lamp is written as it always was
            changed = li.later()
            for k in LIGHT_LATER:
                if k not in changed:
                    del row[k]
        if not self.blockers:
            del d["blockers"]
        d["version"] = 1
        return d

    def to_json(self, path: str | Path | None = None) -> str:
        text = json.dumps(self.to_dict(), indent=1)
        if path is not None:
            Path(path).write_text(text)
        return text


def _build(cls, d: dict):
    names = {f.name for f in fields(cls)}
    kw = {}
    for k, v in d.items():
        if k not in names:
            continue  # newer files may carry fields this version does not know
        kw[k] = _rgb(v) if isinstance(v, list) and len(v) == 3 else v
    return cls(**kw)


def look_from_dict(d: dict) -> Look:
    return Look(
        working_space=d.get("working_space", "Rec709"),
        view=d.get("view", "AgX"),
        exposure=float(d.get("exposure", 0.0)),
        lights=[light_from_dict(x) for x in d.get("lights", [])],
        world=_build(World, d.get("world", {})),
        materials={k: _build(Material, v) for k, v in d.get("materials", {}).items()},
        floor=_build(Material, d["floor"]) if d.get("floor") else None,
        preset=str(d.get("preset", "")),
        backdrop=_backdrop(d["backdrop"]) if d.get("backdrop") else None,
        atmosphere=_atmosphere(d["atmosphere"]) if d.get("atmosphere") else None,
        night=night_from_dict(d["night"]) if d.get("night") else None,
        blockers=[blocker_from_dict(x) for x in d.get("blockers") or ()],
    )


def light_from_dict(d: dict) -> Light:
    li = _build(Light, d)
    return replace(li, pattern_size=tuple(li.pattern_size), pattern_offset=tuple(li.pattern_offset)) if li.later() else li


def blocker_from_dict(d: dict) -> Blocker:
    names = d.get("lights") or ()
    if isinstance(names, str) or not all(isinstance(x, str) for x in names):
        raise ValueError("a blocker's lights is a list of lamp names")
    return replace(_build(Blocker, {k: v for k, v in d.items() if k != "lights"}), lights=tuple(names))


def _atmosphere(d: dict) -> Atmosphere:
    a = _build(Atmosphere, d)
    return replace(a, color=tuple(float(x) for x in a.color), lo=tuple(float(x) for x in a.lo),
                   hi=tuple(float(x) for x in a.hi))


def night_from_dict(d: dict) -> Night:
    d = dict(d)
    moons = tuple(_build(Moon, m) for m in d.pop("moons", None) or ())
    return replace(_build(Night, d), moons=moons)


def _backdrop(d: dict) -> Backdrop:
    d = dict(d)
    m = d.pop("material", None)
    b = _build(Backdrop, d)
    return replace(b, centre=tuple(float(x) for x in b.centre),
                   material=_build(Material, m) if isinstance(m, dict) else None)


def load_look(path_or_text: str | Path) -> Look:
    p = Path(path_or_text) if not str(path_or_text).lstrip().startswith("{") else None
    return look_from_dict(json.loads(p.read_text() if p else str(path_or_text)))


# -- colour ---------------------------------------------------------------------------------------
def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    c = max(0.0, c)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


# Rec.709 linear -> ACEScg (AP1), Bradford D65 -> D60, as Blender's OCIO config uses
REC709_TO_ACESCG = (
    (0.613097, 0.339523, 0.047379),
    (0.070194, 0.916354, 0.013452),
    (0.020616, 0.109570, 0.869815),
)


def to_working(rgb: RGB, space: str) -> RGB:
    """A linear Rec.709 colour expressed in ``space``."""
    if space == "Rec709":
        return rgb
    m = REC709_TO_ACESCG
    return tuple(sum(m[i][j] * rgb[j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _srgb(r: float, g: float, b: float) -> RGB:
    """Library colours are written as picked on screen (sRGB), stored linear."""
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))


# -- the library ------------------------------------------------------------------------------------
def _fabric(name, rgb, rough=0.85, sheen=0.6, **kw) -> Material:
    return Material(
        name,
        base_color=_srgb(*rgb),
        roughness=rough,
        sheen_weight=sheen,
        sheen_roughness=0.4,
        **kw,
    )


def _metal(name, rgb, rough) -> Material:
    return Material(name, base_color=_srgb(*rgb), metallic=1.0, roughness=rough)


def _matte(name, rgb, rough, **kw) -> Material:
    return Material(name, base_color=_srgb(*rgb), roughness=rough, **kw)


# Physical material names used by the solvers (cloth, rigid, destruction, sheet metal) -> their look.
# Base colours are typical measured albedos (sRGB as picked), not brand colours.
LIBRARY: dict[str, Material] = {
    m.name: m
    for m in (
        _fabric("cotton", (0.78, 0.76, 0.72)),
        _fabric("denim", (0.22, 0.30, 0.45), rough=0.9),
        _fabric("linen", (0.80, 0.76, 0.68)),
        _fabric("wool", (0.55, 0.50, 0.45), rough=0.95, sheen=0.9),
        _fabric("silk", (0.85, 0.80, 0.74), rough=0.35, sheen=0.3),
        _fabric("polyester", (0.40, 0.42, 0.48), rough=0.55, sheen=0.3),
        _fabric("nylon", (0.30, 0.32, 0.36), rough=0.45, sheen=0.2),
        _fabric("spandex", (0.15, 0.15, 0.17), rough=0.4, sheen=0.3),
        _fabric("canvas", (0.62, 0.58, 0.48), rough=0.9),
    _fabric("nylon_webbing", (0.20, 0.21, 0.23), rough=0.5, sheen=0.3),
    _fabric("cryosuit_shell", (0.70, 0.72, 0.74), rough=0.4, sheen=0.1, coat_weight=0.3, coat_roughness=0.2),
        _matte(
            "leather", (0.30, 0.18, 0.11), 0.45, coat_weight=0.2, coat_roughness=0.3
        ),
        _metal("steel", (0.56, 0.57, 0.58), 0.3),
        _metal("mail", (0.56, 0.57, 0.58), 0.35),
        _metal("mail_light", (0.80, 0.81, 0.82), 0.35),
        # plate armor by its finish; each piece brings its metal's colour and roughness (character/armor.py)
        *(_metal(f"armor_{n}", (0.66, 0.67, 0.69), r) for n, r in (("polished", 0.16), ("satin", 0.32), ("hammered", 0.26), ("worn", 0.34))),
        _metal("sheet_steel", (0.62, 0.64, 0.68), 0.3),
        _metal("spring_steel", (0.55, 0.56, 0.58), 0.18),  # ground and polished, as a blade
        _metal("aluminium", (0.91, 0.92, 0.92), 0.25),
        _metal("titanium", (0.54, 0.50, 0.45), 0.3),
        _metal("cast_iron", (0.38, 0.37, 0.36), 0.6),
        _metal("copper", (0.95, 0.64, 0.54), 0.25),
        _metal("gold", (1.0, 0.78, 0.34), 0.2),
    _metal("brass", (0.91, 0.78, 0.42), 0.3),
        Material(
            "glass",
            base_color=(1.0, 1.0, 1.0),
            roughness=0.0,
            ior=1.5,
            transmission_weight=1.0,
        ),
        Material(
            "water",
            base_color=(1.0, 1.0, 1.0),
            roughness=0.0,
            ior=1.333,
            transmission_weight=1.0,
            # pure water, Pope and Fry 1997 (1/m at 610, 550, 450 nm): clear in a glass, blue-green when deep
            absorption=(0.26, 0.0565, 0.0092),
        ),
        # the open sea from above: what light it sends back from below (a third of backscatter over absorption in clear
        # sea water, Morel and Prieur 1977) under its mirror; nobody sees its floor or the edge of the simulated part
        Material("deep_water", base_color=(0.002, 0.014, 0.035), roughness=0.03, ior=1.34),
        Material(
            "ice",
            base_color=(0.92, 0.96, 1.0),
            roughness=0.12,
            ior=1.31,
            transmission_weight=1.0,
        ),
        # growth layers (FS6): measured albedos as picked, not brand colours
        _matte("rust", (0.43, 0.20, 0.09), 0.9),
        _matte("frost", (0.90, 0.92, 0.95), 0.95),
        _matte("moss", (0.24, 0.33, 0.12), 0.95),
        Material("salt", base_color=(0.95, 0.95, 0.93), roughness=0.3, ior=1.544, transmission_weight=0.6),
        Material("quartz", base_color=(1.0, 1.0, 1.0), roughness=0.05, ior=1.544, transmission_weight=1.0),
        _matte("concrete", (0.55, 0.54, 0.52), 0.9),
        _matte("brick", (0.55, 0.30, 0.22), 0.9),
        _matte("stone", (0.50, 0.49, 0.47), 0.8),
    _matte("plasterboard", (0.85, 0.84, 0.82), 0.9),
        _matte("granite", (0.42, 0.40, 0.39), 0.5),
        _matte("plaster", (0.85, 0.84, 0.82), 0.9),
        _matte("oak", (0.50, 0.35, 0.20), 0.6),
        _matte("pine", (0.68, 0.51, 0.31), 0.6),
        _matte("timber", (0.55, 0.40, 0.26), 0.6),
        # broken faces (destruction/looks.py lays stones, rings and layers over these)
        _matte("concrete_broken", (0.45, 0.435, 0.41), 0.95),
        _matte("brick_broken", (0.46, 0.165, 0.085), 0.95),
        _matte("granite_broken", (0.48, 0.45, 0.43), 0.7),
        _matte("gypsum", (0.80, 0.79, 0.76), 0.95),
        _matte("oak_split", (0.56, 0.38, 0.205), 0.7),
        _metal("steel_torn", (0.50, 0.495, 0.485), 0.45),
        _metal("aluminium_torn", (0.80, 0.80, 0.80), 0.45),
        _metal("titanium_torn", (0.50, 0.46, 0.42), 0.45),
        _metal("cast_iron_broken", (0.24, 0.24, 0.245), 0.6),
        _metal("brushed_steel", (0.56, 0.57, 0.58), 0.3),
        _metal("anodized_aluminium", (0.75, 0.76, 0.77), 0.35),
        _matte("wood", (0.55, 0.40, 0.26), 0.6),
        _matte("plastic", (0.60, 0.60, 0.62), 0.35),
        _matte("rubber", (0.08, 0.08, 0.09), 0.7),
        _matte("clay", (0.62, 0.60, 0.58), 0.6),  # characters before they are painted
        # skin: Cycles random-walk SSS, radius as Blender's skin preset (scale 5 mm)
        Material(
            "skin",
            base_color=_srgb(0.80, 0.60, 0.50),
            roughness=0.4,
            subsurface_weight=1.0,
            subsurface_radius=(1.0, 0.35, 0.2),
            subsurface_scale=0.005,
            ior=1.4,
        ),
    )
}

NEUTRAL = Material()


def material(name: str | None) -> Material:
    """The library's material for a physical material name; neutral grey when the name is unknown."""
    if not name:
        return NEUTRAL
    return LIBRARY.get(name) or replace(NEUTRAL, name=name)


def studio_look() -> Look:
    """The viewport's studio: a warm key sun from the upper left, a soft grey sky, a dark floor.
    This is what the Lit viewport has shown since U1, now as data the other renderers read."""
    key = Light(
        "key",
        "sun",
        color=(1.0, 3.05 / 3.2, 2.85 / 3.2),
        power=3.2,
        direction=(-0.45, 0.55, -0.70),
        size=2.0,
    )
    return Look(
        exposure=math.log2(1.25),
        lights=[key],
        world=World(),
        floor=_matte("floor", (0.49, 0.49, 0.495), 0.18),
    )


def snow_day_look() -> Look:
    """A clear winter noon for snow: a small hard sun (0.53 degrees, the real disc) 35 degrees up, a blue sky
    giving about a sixth of the sun's irradiance on flat snow (clear-sky diffuse/direct ratio at that height), a bright snow
    ground for bounce, and exposure set so sunlit snow (albedo ~0.95) sits near 0.85 on screen, not clipped."""
    key = Light(
        "sun",
        "sun",
        color=(1.0, 0.985, 0.955),
        power=3.0,
        direction=(-0.47, 0.67, -0.574),  # 35 degrees above the horizon
        size=0.53,
    )
    sky = World(zenith=(0.035, 0.055, 0.11), horizon=(0.09, 0.10, 0.125), ground=(0.10, 0.10, 0.104))
    return Look(
        exposure=2.6,
        lights=[key],
        world=sky,
        floor=_matte("snow_floor", (0.86, 0.87, 0.89), 0.9),
    )


LOOKS = {"studio": studio_look, "snow_day": snow_day_look}

__all__ = [
    "BLENDER_INPUTS",
    "LIBRARY",
    "LIGHT_KINDS",
    "LOOKS",
    "NEUTRAL",
    "VIEWS",
    "WORKING_SPACES",
    "WORLD_KINDS",
    "Atmosphere",
    "Backdrop",
    "Light",
    "Look",
    "Material",
    "World",
    "linear_to_srgb",
    "load_look",
    "look_from_dict",
    "material",
    "srgb_to_linear",
    "snow_day_look",
    "studio_look",
    "to_working",
]
