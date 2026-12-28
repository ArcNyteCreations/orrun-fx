"""Scene description shared by Orrastra Render and the Cycles benchmark.

A scene is plain numpy data, so the same object can be handed to our renderer and to the Cycles
exporter in ``orrunrender.bench.cycles``: both render exactly the same geometry, materials, lights and
camera.

Units and conventions
- Right-handed, Z up (Blender's convention), metres.
- Colours are linear Rec.709 (Blender's default scene-linear space).
- Emission is radiance: a surface with ``emission=(1, 1, 1)`` seen directly gives a pixel value of 1,
  like a Cycles Emission shader with strength 1. Emitters shine from both sides, like Cycles meshes.
- Every surface is two-sided Lambertian in R1. From R3 a material (or a Gaussian) can instead be
  subsurface scattering, like Cycles' "Subsurface Scattering" node with the Random Walk method:
  ``subsurface`` is the weight (0 = Lambertian, 1 = all subsurface), ``subsurface_radius`` the mean free
  path per RGB channel in metres (Cycles' Radius x Scale), plus the entry IOR and roughness.
- Gaussians: centre, three axis scales (standard deviations), a rotation (unit quaternion w, x, y, z),
  an opacity in [0, 1] and an albedo. A Gaussian whose third scale is 0 is a flat 2D surfel (a disc in
  its local XY plane), which is what the splat skin is made of. Both are cut off at 3 standard
  deviations, as in 3DGRT.
- Fields (FR1): a unified-field brick store (``orrunrender.field.BrickSet``) under a 3x4 local-to-world matrix,
  with one material. Several instances may share one store. The surface is the store's level-0 zero set.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from . import lampfx
from .controls import Controls, LineStyle, Visibility
from .glare import Glare
from .hole import BlackHole, Stars
from .lampfx import LampFx
from .matgraph import MatGraph
from .portal import Portal
from .principled import Principled
from .skin import SkinParams
from .strands import Strands

CUTOFF_SIGMA = 3.0


def used_points(tris) -> tuple[np.ndarray, np.ndarray]:
    """The points ``tris`` names, in order, and ``tris`` (flat) counted in those: ``np.unique(..., return_inverse=True)``
    of whole numbers from 0 up, without the sort where they lie close enough together."""
    ids = np.asarray(tris).ravel()
    if not len(ids) or not np.issubdtype(ids.dtype, np.integer):
        used, local = np.unique(ids, return_inverse=True)
        return used, local.reshape(-1)
    first = int(ids.min())
    room = int(ids.max()) - first + 1
    if room > 8 * len(ids) + 1024:
        used, local = np.unique(ids, return_inverse=True)
        return used, local.reshape(-1)
    seen = np.zeros(room, bool)
    seen[ids - first] = True
    return (np.flatnonzero(seen) + first).astype(ids.dtype), (np.cumsum(seen) - 1)[ids - first]


@dataclass
class Material:
    albedo: tuple[float, float, float] = (0.8, 0.8, 0.8)
    emission: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Spectral renders only (R2): a blackbody emitter of this temperature in kelvin (e.g. 2856 = CIE
    # illuminant A, tungsten), normalised to luminance max(emission). 0 = the RGB emission as a spectrum
    # (D65 white). RGB renders (and Cycles) use the RGB of that blackbody instead.
    blackbody_k: float = 0.0
    # R3 subsurface scattering (random walk). The colour of the subsurface part is ``albedo``.
    subsurface: float = 0.0
    subsurface_radius: tuple[float, float, float] = (1.0, 0.2, 0.1)
    subsurface_ior: float = 1.4
    subsurface_roughness: float = 1.0
    # N1 biophysical skin: melanin/blood layers replace albedo and radius for the subsurface walk.
    skin: SkinParams | None = None
    # names for compositing: Cryptomatte material name (default "material<i>") and the light group an
    # emitter's light is filed under ("" = none), as Blender's light groups
    name: str = ""
    lightgroup: str = ""
    # Principled BSDF v2 (orrunrender.principled), base colour = ``albedo``; None = the R1 surface
    # (Lambertian, or the random walk when ``subsurface`` > 0). With a Principled BSDF, ``subsurface`` is
    # the node's Subsurface Weight and ``subsurface_radius`` its Radius x Scale.
    bsdf: Principled | None = None
    # OpenPBR geometry_opacity: the chance a ray stops at the surface (cutouts, leaves); 1 = solid. Tiles may vary it.
    opacity: float = 1.0
    # a look made of nodes (film mode): replaces the surface above, which other renderers and the live view still show
    graph: MatGraph | None = None
    # film mode (controls.py): who sees it and how the picture counts it; lines drawn on it; its light group for linking
    seen: Visibility | None = None
    line: LineStyle | None = None
    link: int = -1

    @property
    def is_emissive(self) -> bool:
        return max(self.emission) > 0.0


@dataclass
class Mesh:
    name: str
    vertices: np.ndarray  # (n, 3) float
    triangles: np.ndarray  # (m, 3) int
    material: int = 0
    # where the vertices are at the previous and next frame (same triangles), for motion blur; None = not moving
    vertices_prev: np.ndarray | None = None
    vertices_next: np.ndarray | None = None
    normals: np.ndarray | None = None  # (n, 3) at the vertices: shaded smooth with them; None = each triangle flat
    attrs: dict | None = None  # name -> (n,) or (n, up to 4) numbers a vertex, for looks made of nodes
    # the mesh drawn once for each of these (k, 3, 4) local-to-world matrices, its triangles kept once; None = once, as it is
    copies: np.ndarray | None = None
    copy_attrs: dict | None = None  # name -> (k,) or (k, up to 4) numbers a copy; they stand before ``attrs`` of that name
    copy_move: np.ndarray | None = None  # (k, 3): how far each copy moves in a frame, for motion blur
    # the colour this mesh has on the whole where its material's graph isn't run (the moving view); None = the material's
    seen: tuple | None = None
    # what the moving view draws in its place, where only the graph knows its holes: [(corners (k, 3, 3), linear colour)]
    moving: list | None = None
    # motion blur: (n,) which solid piece each vertex belongs to, a number of its own in the whole scene (-1: none). A piece keeps
    # its shape from vertices_prev to vertices_next, so rays meet it as one thing instead of triangle by triangle
    parts: np.ndarray | None = None

    def real(self) -> Mesh:
        """The mesh with every copy as triangles of its own."""
        if self.copies is None:
            return self
        k, n = len(self.copies), len(self.vertices)
        M = np.asarray(self.copies, float)
        put = lambda x: None if x is None else (np.einsum("kij,nj->kni", M[:, :, :3], x) + M[:, None, :, 3]).reshape(-1, 3)  # noqa: E731
        v = put(self.vertices)
        T = np.repeat(self.triangles[None], k, 0)
        back = np.linalg.det(M[:, :, :3]) < 0
        T[back] = T[back][:, :, ::-1]
        t = (T + (np.arange(k) * n)[:, None, None]).reshape(-1, 3)
        at = {a: np.tile(np.asarray(x), (k,) + (1,) * (np.ndim(x) - 1)) for a, x in (self.attrs or {}).items()}
        at |= {a: np.repeat(np.asarray(x), n, 0) for a, x in (self.copy_attrs or {}).items()}
        before, after = put(self.vertices_prev), put(self.vertices_next)
        if self.copy_move is not None:
            d = np.repeat(np.asarray(self.copy_move, float), n, 0)
            before, after = (v if before is None else before) - d, (v if after is None else after) + d
        return Mesh(self.name, v, t, self.material, before, after, attrs=at or None, seen=self.seen)


@dataclass
class FieldInstance:
    """A unified-field object: a brick store (``field.BrickSet``) placed by a 3x4 local-to-world ``matrix``."""
    name: str
    bricks: object
    matrix: np.ndarray
    material: int = 0
    # FR6 hero instance (bricks version 2): priority > 0 blends this store over the plain instances inside its
    # cover box (local lo xyz, hi xyz) across ``band`` (local units); see field_store.Store.distance
    priority: int = 0
    cover: tuple | None = None
    band: float = 0.0
    # FR4: where the instance is at the previous and next frame (3x4), for the Vector pass; None = not moving.
    # Not saved with the scene (a per-frame value, like Scene.camera_prev).
    matrix_prev: np.ndarray | None = None
    matrix_next: np.ndarray | None = None
    # FR9: the posed prism-tet shell carrying this instance (``shell.ShellMap``; None = not posed). ``matrix`` then
    # places the store in the shell's rest world; instances sharing one ShellMap are posed together.
    shell: object | None = None


@dataclass
class Camera:
    position: tuple[float, float, float] = (0.0, -4.0, 1.0)
    target: tuple[float, float, float] = (0.0, 0.0, 1.0)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    fov_deg: float = 40.0  # horizontal field of view
    width: int = 128
    height: int = 128
    # Depth of field (a thin lens, pbrt-v4 PerspectiveCamera / Cycles' camera DOF): f-stop 0 = a pinhole. The focal
    # length follows from the field of view across ``sensor_mm`` (Blender's 36 mm sensor fit), the lens radius is
    # focal length / (2 f-stop); ``focus_distance`` (scene units, along the view axis) 0 = the target's distance.
    fstop: float = 0.0
    focus_distance: float = 0.0
    sensor_mm: float = 36.0
    # Everything else a film camera has (lens.CameraFilm: other projections, shift, distortion, blades, fringing, clip,
    # pixel filter, shutter curve ...). None, or one with nothing changed: the plain camera.
    film: object | None = None
    lens_mm: float = 0.0  # the focal length the lens radius comes from (0: from the field of view; focus breathing differs)

    def extra(self):
        """The ``CameraFilm`` when it changes anything, else None."""
        return None if self.film is None or self.film.plain() else self.film

    def focal_mm(self) -> float:
        if self.lens_mm > 0:
            return self.lens_mm
        return self.sensor_mm / 2.0 / math.tan(math.radians(self.fov_deg) / 2.0)

    def lens(self, unit_scale: float = 1.0) -> tuple[float, float]:
        """(lens radius, focus distance) in scene units; radius 0 = pinhole."""
        pos, _, _, fwd = self.basis()
        focus = self.focus_distance if self.focus_distance > 0 else float(
            np.dot(np.asarray(self.target, np.float64) - pos, fwd))
        if self.fstop <= 0:
            return 0.0, focus
        return self.focal_mm() * 1.0e-3 / (2.0 * self.fstop) / unit_scale, focus

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Camera position, right, up and forward unit vectors."""
        pos = np.asarray(self.position, dtype=np.float64)
        fwd = np.asarray(self.target, dtype=np.float64) - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.asarray(self.up, dtype=np.float64))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        return pos, right, up, fwd


@dataclass
class Gaussians:
    positions: np.ndarray  # (n, 3)
    scales: np.ndarray  # (n, 3) standard deviations; scales[:, 2] == 0 makes a 2D surfel
    rotations: np.ndarray  # (n, 4) unit quaternions (w, x, y, z)
    opacities: np.ndarray  # (n,)
    albedos: np.ndarray  # (n, 3)
    # R3: per-Gaussian subsurface weight (n,) and mean free path (n, 3) in metres; None = no subsurface.
    # The splat skin is a closed shell of surfels: a ray that enters one walks inside the shell until it
    # crosses the shell again (each surfel it meets stops it with probability alpha).
    subsurface: np.ndarray | None = None
    subsurface_radius: np.ndarray | None = None
    subsurface_ior: float = 1.4
    subsurface_roughness: float = 1.0
    # N1: per-Gaussian biophysical skin (n, 6) = SkinParams fields; a row of NaN = not skin.
    skin: np.ndarray | None = None
    # compositing: which named object each Gaussian belongs to (Cryptomatte object/asset; an asset is the
    # part of a name before the first "/", e.g. "hero/hair" -> "hero")
    object_index: np.ndarray | None = None
    object_names: list[str] | None = None
    # Hair is not a splat: it renders as strands (FR8, ``Scene.add_strands``); splats are import/export only.
    # Principled surfaces on splats (cloth surfels): (n,) index into Scene.materials whose ``bsdf`` shades
    # this Gaussian, with the Gaussian's own albedo as base colour; -1 = the R1 surface.
    material: np.ndarray | None = None
    # (n,) 1 = this surfel is one face of a closed shell (seen from its front only, +z out), as the cloth
    # writer's orrun:shell; 0 = two-sided. Surfels with subsurface are always one-sided.
    shell: np.ndarray | None = None
    # S2: (k,) rows per chunk, in order (sum = n); each chunk gets its own BVH in the renderer, under a top-level
    # BVH over the chunks. None = one chunk.
    chunks: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float64).reshape(-1, 3)
        n = len(self.positions)
        self.scales = np.asarray(self.scales, dtype=np.float64).reshape(n, 3)
        self.rotations = np.asarray(self.rotations, dtype=np.float64).reshape(n, 4)
        self.opacities = np.asarray(self.opacities, dtype=np.float64).reshape(n)
        self.albedos = np.asarray(self.albedos, dtype=np.float64).reshape(n, 3)
        self.subsurface = (np.zeros(n) if self.subsurface is None
                           else np.broadcast_to(np.asarray(self.subsurface, dtype=np.float64), (n,)).copy())
        self.subsurface_radius = (np.ones((n, 3)) if self.subsurface_radius is None
                                  else np.broadcast_to(np.asarray(self.subsurface_radius, dtype=np.float64), (n, 3)).copy())
        self.object_names = list(self.object_names) if self.object_names else ["splats"]
        self.object_index = (np.zeros(n, dtype=np.int64) if self.object_index is None
                             else np.broadcast_to(np.asarray(self.object_index, dtype=np.int64), (n,)).copy())
        if n and (self.object_index.min() < 0 or self.object_index.max() >= len(self.object_names)):
            raise ValueError("Gaussian object_index must index object_names")
        self.shell = (np.zeros(n, dtype=np.int64) if self.shell is None
                      else np.broadcast_to(np.asarray(self.shell, dtype=np.int64), (n,)).copy())
        self.material = (np.full(n, -1, dtype=np.int64) if self.material is None
                         else np.broadcast_to(np.asarray(self.material, dtype=np.int64), (n,)).copy())
        if self.chunks is not None:
            self.chunks = np.asarray(self.chunks, dtype=np.int64).reshape(-1)
            if self.chunks.min(initial=0) < 0 or int(self.chunks.sum()) != n:
                raise ValueError("Gaussian chunks must be row counts (0 or more) that add up to the Gaussian count")
        if self.skin is not None:
            self.skin = np.broadcast_to(np.asarray(self.skin, dtype=np.float64), (n, 6)).copy()
            ok = ~np.isnan(self.skin[:, 0])
            k = self.skin[ok]
            if np.any((k[:, :4] < 0) | (k[:, :4] > 1)) or np.any(k[:, 4:] <= 0):
                raise ValueError("Gaussian skin: fractions must be in [0, 1], thickness and scatter positive")
        if np.any((self.subsurface < 0) | (self.subsurface > 1)):
            raise ValueError("Gaussian subsurface weights must be in [0, 1]")
        if np.any(self.subsurface_radius <= 0):
            raise ValueError("Gaussian subsurface radii must be positive")
        norms = np.linalg.norm(self.rotations, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Gaussian rotation quaternions must be non-zero")
        self.rotations = self.rotations / norms
        if np.any(self.scales[:, :2] <= 0) or np.any(self.scales[:, 2] < 0):
            raise ValueError("Gaussian scales must be positive (the third may be 0 for a surfel)")
        if np.any((self.opacities < 0) | (self.opacities > 1)):
            raise ValueError("Gaussian opacities must be in [0, 1]")

    def __len__(self) -> int:
        return len(self.positions)

    @property
    def is_surfel(self) -> np.ndarray:
        return self.scales[:, 2] == 0.0

    def rotation_matrices(self) -> np.ndarray:
        """(n, 3, 3) matrices whose columns are each Gaussian's local axes in world space."""
        return quat_to_matrix(self.rotations)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """World-space boxes around each Gaussian's 3-sigma ellipsoid (or disc)."""
        r = self.rotation_matrices()
        half = CUTOFF_SIGMA * np.sqrt(np.einsum("nij,nj->ni", r**2, self.scales**2)) + 1e-6
        return self.positions - half, self.positions + half

    @staticmethod
    def concat(parts: list[Gaussians]) -> Gaussians:
        return Gaussians(
            np.concatenate([p.positions for p in parts]),
            np.concatenate([p.scales for p in parts]),
            np.concatenate([p.rotations for p in parts]),
            np.concatenate([p.opacities for p in parts]),
            np.concatenate([p.albedos for p in parts]),
            np.concatenate([p.subsurface for p in parts]),
            np.concatenate([p.subsurface_radius for p in parts]),
            parts[0].subsurface_ior,
            parts[0].subsurface_roughness,
            None if all(p.skin is None for p in parts) else np.concatenate(
                [p.skin if p.skin is not None else np.full((len(p), 6), np.nan) for p in parts]),
            *Gaussians._merge_objects(parts),
            material=np.concatenate([p.material for p in parts]),
            shell=np.concatenate([p.shell for p in parts]),
            chunks=None if all(p.chunks is None for p in parts) else np.concatenate(
                [p.chunks if p.chunks is not None else [len(p)] for p in parts]),
        )

    @staticmethod
    def _merge_objects(parts: list[Gaussians]) -> tuple[np.ndarray, list[str]]:
        names: list[str] = []
        idx = []
        for p in parts:
            remap = []
            for nm in p.object_names:
                if nm not in names:
                    names.append(nm)
                remap.append(names.index(nm))
            idx.append(np.asarray(remap, dtype=np.int64)[p.object_index])
        return np.concatenate(idx), names


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - w * z)
    m[..., 0, 2] = 2 * (x * z + w * y)
    m[..., 1, 0] = 2 * (x * y + w * z)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - w * x)
    m[..., 2, 0] = 2 * (x * z - w * y)
    m[..., 2, 1] = 2 * (y * z + w * x)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(angle / 2)
    return np.array([math.cos(angle / 2), *(axis * s)])


LAMP_KINDS = ("point", "spot", "area", "sun")
SUN_MIN_HALF_ANGLE = 0.002  # radians: smaller suns are widened to this (float32 cone test)


@dataclass
class Lamp:
    """A Blender light, in Blender's units and conventions, so a Cycles scene maps one to one.

    - ``power``: Blender's Power in watts for point, spot and area lamps; for the sun its Strength
      (irradiance, W/m^2). Radiance follows Cycles: a point or spot lamp of radius r is a sphere of
      radiance P / (4 pi r^2 pi), an area lamp a one-sided emitter of radiance P / (area pi), the sun a
      disc of radiance E / (pi sin^2(angle / 2)).
    - ``rotation``: the lamp object's rotation (unit quaternion w, x, y, z). Like Blender, spot, area and
      sun lamps shine along their local -Z; an area lamp's local X and Y carry ``size``.
    - ``radius``: point and spot lamps (Blender's Radius, ``shadow_soft_size``), at least 1 mm here.
      Soft falloff is off (Cycles' ``use_soft_falloff = False``: a true sphere light).
    - ``spot_size`` (full cone angle) and ``spot_blend`` as Blender; ``angle`` = the sun's angular
      diameter in radians; ``shape`` = "rectangle" or "ellipse" for area lamps.
    - ``spread``: an area lamp's Spread (full angle, radians): under pi its emission falls off with the angle from
      its normal like light through a soft-box grid, renormalised so the power stays (Cycles' D10594 model).
    """
    kind: str = "point"
    power: float = 10.0
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    radius: float = 0.1
    size: tuple[float, float] = (1.0, 1.0)
    shape: str = "rectangle"
    spot_size: float = math.radians(45.0)
    spot_blend: float = 0.15
    angle: float = math.radians(0.526)
    name: str = ""
    lightgroup: str = ""
    spread: float = math.pi  # area lamps: Blender's Spread (radians, full angle; pi = no grid)
    link: int = -1  # light linking (controls.Visibility.lights): its group, 0 to 30; -1 = it lights everything
    seen: Visibility | None = None  # which rays its light reaches: diffuse, glossy, transmission, volume
    volume: float = 1.0  # how much it lights fog, smoke and clouds, times what it gives things (Blender's Volume Scatter; not the sun's)
    fx: LampFx | None = None  # gel, pattern, IES profile, flaps, how much it lights by kind of reflection (lampfx.py; film mode)

    def __post_init__(self) -> None:
        if self.kind not in LAMP_KINDS:
            raise ValueError(f"lamp kind must be one of {LAMP_KINDS}")
        if self.shape not in ("rectangle", "ellipse"):
            raise ValueError("area lamp shape must be 'rectangle' or 'ellipse'")
        if self.power < 0 or min(self.color) < 0:
            raise ValueError("lamp power and colour must be non-negative")

    def matrix(self) -> np.ndarray:
        """3x3 rotation: columns = the lamp's local X, Y, Z in world space."""
        q = np.asarray(self.rotation, dtype=np.float64)
        return quat_to_matrix(q[None] / np.linalg.norm(q))[0]

    @property
    def direction(self) -> np.ndarray:
        """Where the lamp shines (local -Z)."""
        return -self.matrix()[:, 2]


def spread_terms(spread: float) -> tuple[float, float]:
    """(tan(spread / 2), normalisation) of Cycles' area Spread (scene/light.cpp: the integral of
    cos x (1 - tan x / tan a) sin x over [0, a], divided by tan a; a third-order Taylor form at small angles)."""
    half = 0.5 * max(spread, 0.0)
    if half <= 0.0:
        return 0.0, 1e30
    t = math.tan(half)
    return t, (1.0 / (t - half) if half > 0.05 else 3.0 / half**3)


@dataclass
class LampGeometry:
    """What the renderer makes of a scene's lamps (``Scene.with_lamp_geometry``): the scene with point,
    spot and area lamps as emissive meshes, plus what plain emissive triangles can't say."""
    scene: Scene
    one_sided: set[int]                 # materials that emit from their front (winding) side only
    spot: dict[int, tuple]              # material -> (direction, cos half angle, spot_smooth, centre)
    sun: dict | None                    # dir (towards the sun), cos, pdf, radiance rgb, lightgroup
    spread: dict[int, tuple] = field(default_factory=dict)  # area Spread: material -> (direction, tan half, norm)
    proxies: set[int] = field(default_factory=set)  # materials of what stands in for glowing things (glow.py)
    glow_material: int = 0  # what the glowing things themselves are made of
    lamp_of: dict[int, Lamp] = field(default_factory=dict)  # the lamp behind each emitting material; -1 the sun


@dataclass
class Sky:
    """The app's gradient world (``orrunfx.look.World`` kind "gradient", as render/blender_look.py builds it in
    Cycles): radiance horizon + (zenith - horizon) max(z, 0)^0.6 + (ground - horizon) max(-z, 0)^0.35 for a
    direction with world Z ``z``. Colours are linear Rec.709 radiance (strength applied)."""

    zenith: tuple[float, float, float]
    horizon: tuple[float, float, float]
    ground: tuple[float, float, float]

    def __post_init__(self):
        for k in ("zenith", "horizon", "ground"):
            v = tuple(float(c) for c in getattr(self, k))
            if len(v) != 3 or min(v) < 0:
                raise ValueError(f"sky {k} must be three non-negative radiances")
            setattr(self, k, v)

    def radiance(self, d) -> np.ndarray:
        """Radiance towards unit directions ``d`` (n, 3) (the shaders' sky_rgb)."""
        z = np.clip(np.asarray(d, np.float64).reshape(-1, 3)[:, 2], -1.0, 1.0)
        a = np.where(z >= 0, np.abs(z) ** 0.6, 0.0)
        b = np.where(z < 0, np.abs(z) ** 0.35, 0.0)
        zen, hor, gnd = (np.asarray(getattr(self, k)) for k in ("zenith", "horizon", "ground"))
        return a[:, None] * zen + (1.0 - a - b)[:, None] * hor + b[:, None] * gnd

    def average(self) -> tuple[float, float, float]:
        """The mean radiance over the sphere (what a constant world of the same power would be)."""
        # mean of z^p over the upper hemisphere's uniform z = 1 / (p + 1)
        a, b = 1.0 / 1.6, 1.0 / 1.35
        zen, hor, gnd = (np.asarray(getattr(self, k)) for k in ("zenith", "horizon", "ground"))
        up = a * zen + (1 - a) * hor
        dn = b * gnd + (1 - b) * hor
        return tuple(float(c) for c in 0.5 * (up + dn))

    def rows(self) -> np.ndarray:
        """The shaders' g_sky (kind 1, then zenith, horizon, ground)."""
        return np.array([[1.0, 0, 0, 0], [*self.zenith, 0], [*self.horizon, 0], [*self.ground, 0]], np.float32)


@dataclass(eq=False)
class EnvMap:
    """An HDRI world (Cycles: Environment Texture, equirectangular, into Background): linear Rec.709 radiance
    ``image`` (H, W, 3), top row first, times ``strength``, turned ``rotation_deg`` about Z. Replaces the constant
    ``environment`` and the ``sky``; film mode samples it by importance (``orrunrender.envmap``)."""

    image: np.ndarray
    strength: float = 1.0
    rotation_deg: float = 0.0
    source: str = ""  # the file it came from (notes only)

    def __post_init__(self):
        img = np.asarray(self.image, np.float32)
        if img.ndim != 3 or img.shape[2] < 3 or img.shape[1] != 2 * img.shape[0]:
            raise ValueError("an environment map is an equirectangular (H, 2H, 3) image")
        self.image = np.ascontiguousarray(np.maximum(np.nan_to_num(img[..., :3]), 0.0))

    @staticmethod
    def load(path, strength: float = 1.0, rotation_deg: float = 0.0) -> EnvMap:
        from . import envmap

        return EnvMap(envmap.fit_width(envmap.load_image(path)), strength, rotation_deg, str(path))

    def radiance(self, d) -> np.ndarray:
        """Radiance towards unit directions ``d`` (n, 3): the shader's bilinear lookup."""
        from . import envmap

        return envmap.bilinear(self.image[::-1], envmap.directions_to_uv(d, self.rotation_deg)) * self.strength

    def average(self) -> tuple[float, float, float]:
        """Mean radiance over the sphere."""
        h = self.image.shape[0]
        w = np.cos(((h - 1 - np.arange(h) + 0.5) / h - 0.5) * math.pi)  # top row first
        m = (self.image * w[:, None, None]).sum((0, 1)) / (w.sum() * self.image.shape[1]) * self.strength
        return tuple(float(c) for c in m)


@dataclass
class WetMap:
    """Rain on surfaces, seen from above: per column the height of the topmost surface and how wet it is (0..1,
    and on to 2 where a puddle stands: a level mirror, ringed by ``rain`` mm/h at ``time`` seconds). What
    lies more than a column and a half lower than its column's top is under cover and stays dry. Film mode darkens and
    smooths wet dielectric surfaces (film.slang ``wet_at``)."""

    height: np.ndarray  # (ny, nx), scene units
    wet: np.ndarray  # (ny, nx)
    lo_xy: tuple[float, float]  # the corner of column (0, 0)
    cell: float
    outside: float = 0.0  # how wet everything past the map is
    time: float = 0.0
    rain: float = 0.0


VOLUME_GRIDS = ("density", "temperature_grid", "flame", "glow_grid", "color_grid", "glow_rgb", "velocity")
MAX_VOLUMES = 6  # a path walks through all of them at once (volume.slang vol_run_many)


@dataclass
class Scene:
    camera: Camera = field(default_factory=Camera)
    materials: list[Material] = field(default_factory=lambda: [Material()])
    meshes: list[Mesh] = field(default_factory=list)
    gaussians: Gaussians | None = None
    environment: tuple[float, float, float] = (0.0, 0.0, 0.0)  # constant background radiance
    max_bounces: int = 8
    unit_scale: float = 1.0  # metres per scene unit (biophysical skin coefficients are physical)
    environment_lightgroup: str = ""
    # previous and next frame's cameras, for the Vector (motion) pass; None = camera did not move
    camera_prev: Camera | None = None
    camera_next: Camera | None = None
    lamps: list[Lamp] = field(default_factory=list)
    fields: list[FieldInstance] = field(default_factory=list)
    strands: list[Strands] = field(default_factory=list)  # FR8: hair as curves
    volumes: list = field(default_factory=list)  # FR6: volume.Volume (smoke, fire, fog)
    sky: Sky | None = None  # a ground/horizon/zenith gradient world in place of the constant ``environment``
    env_map: EnvMap | None = None  # an HDRI world in place of both (film mode; others see its average)
    # motion blur (film mode, motion.py): the shutter's open time as a fraction of a frame, centred on the frame
    # (0 = none). The motion comes from camera_prev/next, FieldInstance.matrix_prev/next and Mesh.vertices_prev/next.
    shutter: float = 0.0
    shutter_position: float = 0.0  # -1: it closes on the frame, 0: the frame is its middle, 1: it opens on the frame
    glare: Glare | None = None  # glare.py: only the film preview reads it (finals take it from their settings)
    preview: tuple[int, bool] | None = None  # (most samples, denoised) of the film preview; None: its own
    wet: WetMap | None = None  # rain on what the camera sees (film mode)
    hole: BlackHole | None = None  # bends light round it (film mode, hole.py)
    glows: list = field(default_factory=list)  # glow.Glows: particles and curves (film mode)
    energy: list = field(default_factory=list)  # glow.EnergySurface: see-through sheets that add light (film mode)
    blockers: list = field(default_factory=list)  # lampfx.Blocker: hold light back, never seen (film mode)
    light_portals: list = field(default_factory=list)  # lampfx.LightPortal: openings daylight comes through (film mode)
    portals: list = field(default_factory=list)  # portal.Portal: discs that show another place (film mode)
    stars: Stars | None = None  # added to the world where the camera or a sharp reflection sees it (film mode)
    night: dict | None = None  # stars, milky way and moons added to the world, seen by the camera and mirrors (night.py)
    # biophysical skin model (orrunrender.skin): "layered" (scattering epidermis, NIST-fitted) or "absorbing" (before
    # it; scenes saved without the key load as "absorbing" so they render as they did)
    skin_model: str = "layered"
    # {name: {material: (graph, graph)}}: values that looks write into layers of their own (orrunfx.render.orrun.extra_passes)
    controls: Controls | None = None  # film mode: transparent film, bounces by kind, caustics (controls.py)
    look_passes: dict = field(default_factory=dict)

    def light_groups(self) -> list[str]:
        """Light group names in use, sorted."""
        names = {m.lightgroup for m in self.materials if m.lightgroup and m.is_emissive}
        if self.environment_lightgroup and max(self.environment) > 0:
            names.add(self.environment_lightgroup)
        if self.hole is not None and self.hole.lightgroup:
            names.add(self.hole.lightgroup)
        names |= {g.lightgroup for g in (*self.glows, *self.energy) if g.lightgroup}
        names |= {la.lightgroup for la in self.lamps if la.lightgroup and la.power > 0}
        return sorted(names)

    def set_env_map(self, env: EnvMap | str | Path | None, strength: float = 1.0, rotation_deg: float = 0.0) -> None:
        """Light the scene with an HDRI (an ``EnvMap`` or a file for ``EnvMap.load``); None removes it. The constant
        ``environment`` becomes its average (what reads only a constant world) and the gradient ``sky`` goes."""
        if env is not None and not isinstance(env, EnvMap):
            env = EnvMap.load(env, strength, rotation_deg)
        self.env_map = env
        if env is not None:
            self.sky = None
            self.environment = env.average()

    def add_lamp(self, kind: str = "point", **kw) -> Lamp:
        """A Blender-style lamp (see ``Lamp``); at most one sun."""
        lamp = Lamp(kind, **kw)
        if kind == "sun" and any(la.kind == "sun" for la in self.lamps):
            raise ValueError("only one sun lamp is supported")
        self.lamps.append(lamp)
        return lamp

    def _air_lamps(self) -> list[Lamp]:
        """The lamps, those with a ``volume`` factor as two in one place: one that lights things, one that lights the air. The
        second ones come last, so a lamp's number stays."""
        if not self.volumes:
            return list(self.lamps)
        out, air = [], []
        for la in self.lamps:
            if la.volume == 1.0 or la.kind == "sun":
                out.append(la)
                continue
            seen = la.seen or Visibility()
            out.append(replace(la, seen=replace(seen, volume=False)))
            if la.volume > 0.0 and seen.volume:
                air.append(replace(la, power=la.power * la.volume, seen=replace(
                    seen, camera=False, diffuse=False, glossy=False, transmission=False, shadow=False, shown=False)))
        return out + air

    def with_lamp_geometry(self, air: bool = False) -> LampGeometry:
        """A copy of the scene whose point, spot and area lamps are emissive meshes (spheres, rectangles,
        ellipses) that emit what the Cycles lamp emits, plus the sun's parameters. ``air``: lamps light volumes by their
        ``volume`` factor (for a renderer that draws volumes and reads ``Lamp.seen``)."""
        if not self.lamps and not self.glows and not self.energy:
            return LampGeometry(self, set(), {}, None)
        spread: dict[int, tuple] = {}
        sc = replace(self, materials=list(self.materials), meshes=list(self.meshes), fields=list(self.fields),
                     strands=list(self.strands), volumes=list(self.volumes), glows=list(self.glows), energy=list(self.energy),
                     lamps=[la for la in self.lamps if la.kind == "sun"])
        one_sided: set[int] = set()
        lamp_of: dict[int, Lamp] = {}
        spot: dict[int, tuple] = {}
        sun = None
        for i, la in enumerate(self._air_lamps() if air else self.lamps):
            name = la.name or f"lamp{i}"
            col = np.asarray(la.color, dtype=np.float64) * la.power
            R = la.matrix()
            if la.kind == "sun":
                half = max(la.angle / 2.0, SUN_MIN_HALF_ANGLE)
                one_minus_cos = 2.0 * math.sin(half / 2.0) ** 2
                sun = {"dir": -la.direction, "cos": math.cos(half), "pdf": 1.0 / (2.0 * math.pi * one_minus_cos),
                       "rgb": col / (math.pi * math.sin(half) ** 2), "lightgroup": la.lightgroup}
                lamp_of[-1] = la
                continue
            if la.kind in ("point", "spot"):
                r = max(la.radius, 1e-3)
                v, t = uv_sphere(la.position, r, rings=16, segments=32)
                area = _mesh_area(v, t)  # the tessellated sphere keeps the lamp's power
            else:
                sx, sy = la.size
                if la.shape == "ellipse":
                    k = 96
                    ang = 2.0 * math.pi * np.arange(k) / k
                    loc = np.stack([0.5 * sx * np.cos(ang), 0.5 * sy * np.sin(ang), np.zeros(k)], 1)
                    loc = np.concatenate([np.zeros((1, 3)), loc])
                    t = np.array([[0, 1 + (j + 1) % k, 1 + j] for j in range(k)])
                    area = math.pi * sx * sy / 4.0
                else:
                    loc = np.array([[-sx / 2, -sy / 2, 0], [-sx / 2, sy / 2, 0], [sx / 2, sy / 2, 0],
                                    [sx / 2, -sy / 2, 0.0]])
                    t = np.array([[0, 1, 2], [0, 2, 3]])  # winding normal = local -Z, where it shines
                    area = sx * sy
                v = loc @ R.T + np.asarray(la.position, dtype=np.float64)
            mi = sc.add_material(albedo=(0.0, 0.0, 0.0), emission=tuple(col / (math.pi * area)),
                                 name=name, lightgroup=la.lightgroup)
            sc.materials[mi].link, sc.materials[mi].seen = la.link, la.seen
            lamp_of[mi] = la
            one_sided.add(mi)
            if la.kind == "spot":
                cos_half = math.cos(la.spot_size / 2.0)
                smooth = 1.0 / ((1.0 - cos_half) * la.spot_blend) if la.spot_blend > 0 else 1e30
                spot[mi] = (la.direction, cos_half, smooth, np.asarray(la.position, dtype=np.float64))
            if la.kind == "area" and la.spread < math.pi - 1e-6:
                spread[mi] = (la.direction, *spread_terms(la.spread))
            sc.add_mesh(name, v, t, mi)
        out = LampGeometry(sc, one_sided, spot, sun, spread, lamp_of=lamp_of)
        if self.glows or self.energy:
            from . import glow

            out.glow_material = sc.add_material(albedo=(1.0, 1.0, 1.0), name="glow")
            v, t = glow.ball()
            for k, (centre, axes, power, group) in enumerate(glow.proxies(self.glows, self.energy)):
                p = v @ axes  # (a mirrored set of axes would turn it inside out)
                p = p if np.linalg.det(axes) > 0 else -p
                mi = sc.add_material(albedo=(0.0, 0.0, 0.0), emission=tuple(power / (math.pi * _mesh_area(p, t))),
                                     name=f"glow light {k}", lightgroup=group)
                one_sided.add(mi)
                out.proxies.add(mi)
                sc.add_mesh(f"glow light {k}", centre + p, t, mi)
        return out

    def material_name(self, i: int) -> str:
        return self.materials[i].name or f"material{i}"

    def add_material(self, albedo=(0.8, 0.8, 0.8), emission=(0.0, 0.0, 0.0), blackbody_k: float = 0.0,
                     subsurface: float = 0.0, subsurface_radius=(1.0, 0.2, 0.1), subsurface_ior: float = 1.4,
                     subsurface_roughness: float = 1.0, skin: SkinParams | None = None, name: str = "",
                     lightgroup: str = "", bsdf: Principled | None = None) -> int:
        """A blackbody emitter: ``emission=(L, L, L)`` sets its luminance, ``blackbody_k`` its temperature.
        ``subsurface`` > 0 makes (that share of) the surface a random-walk subsurface material."""
        if not 0.0 <= subsurface <= 1.0:
            raise ValueError("subsurface must be in [0, 1]")
        if min(subsurface_radius) <= 0:
            raise ValueError("subsurface_radius must be positive")
        if skin is not None:
            _check_skin(skin)
        self.materials.append(Material(tuple(map(float, albedo)), tuple(map(float, emission)), float(blackbody_k),
                                       float(subsurface), tuple(map(float, subsurface_radius)),
                                       float(subsurface_ior), float(subsurface_roughness), skin, str(name),
                                       str(lightgroup), bsdf))
        return len(self.materials) - 1

    def add_mesh(self, name: str, vertices, triangles, material: int = 0, normals=None, copies=None, copy_attrs: dict | None = None) -> Mesh:
        """Triangles as an object. ``normals`` (n, 3), at the vertices on the triangles' winding side: the film shades it
        smooth with them; without, each triangle is flat. ``copies`` (k, 3, 4): the mesh drawn once for each matrix."""
        if not 0 <= material < len(self.materials):
            raise ValueError(f"material {material} does not exist")
        mesh = Mesh(name, np.asarray(vertices, dtype=np.float64).reshape(-1, 3),
                    np.asarray(triangles, dtype=np.int64).reshape(-1, 3), material)
        if mesh.triangles.size and (mesh.triangles.min() < 0 or mesh.triangles.max() >= len(mesh.vertices)):
            raise ValueError(f"mesh {name} has triangle indices out of range")
        if normals is not None:
            mesh.normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
            if len(mesh.normals) != len(mesh.vertices):
                raise ValueError(f"mesh {name} has {len(mesh.normals)} normals for {len(mesh.vertices)} vertices")
        if copies is not None:
            mesh.copies = np.asarray(copies, np.float64).reshape(-1, 3, 4)
            mesh.copy_attrs = copy_attrs or None
            if not np.isfinite(mesh.copies).all():
                raise ValueError(f"mesh {name}: a copy's matrix has a number that isn't finite")
            for k, v in (copy_attrs or {}).items():
                if len(np.asarray(v)) != len(mesh.copies):
                    raise ValueError(f"mesh {name}: {k} needs one row for each of the {len(mesh.copies)} copies")
            if normals is not None:
                raise ValueError(f"mesh {name}: copies are shaded flat or by their look; they take no normals")
        self.meshes.append(mesh)
        return mesh

    def add_field(self, name: str, bricks, material: int = 0, matrix=None, hero=None, shell=None) -> FieldInstance:
        """FR1: a brick store (``field.BrickSet``) as an object, placed by ``matrix`` (3x4 or 4x4 local-to-world,
        default identity). Field surfaces can't emit light. FR6: subsurface and biophysical skin walk inside the field
        (inside = negative distance; the walk leaves where the distance turns positive). FR2: a store
        with surface tiles (``field_tiles``) shades with them: colour replaces the material's base colour,
        roughmetal its roughness and metallic, normal tiles bend the shading normal. FR9: ``shell`` (a
        ``shell.ShellMap``) poses the instance: ``matrix`` places the store in the shell's rest world, and the
        renderer traces it through the shell's posed tets."""
        if not 0 <= material < len(self.materials):
            raise ValueError(f"material {material} does not exist")
        mat = self.materials[material]
        if mat.is_emissive:
            raise ValueError("field surfaces can't be lights yet; use a mesh or a lamp")
        m = np.eye(4) if matrix is None else np.asarray(matrix, dtype=np.float64)
        m = m[:3, :4].reshape(3, 4).copy()
        if abs(np.linalg.det(m[:, :3])) < 1e-12:
            raise ValueError(f"field {name}: the matrix is singular")
        if not len(bricks.levels) or not len(bricks.levels[0]):
            raise ValueError(f"field {name} has no level-0 bricks")
        lv0 = bricks.levels[0]
        if getattr(lv0, "facing", None) is not None and "roughmetal" in getattr(lv0, "tiles", {}) and mat.bsdf is None:
            raise ValueError(f"field {name} has roughness/metal tiles (FR2): give it a Principled material "
                             "(add_material(..., bsdf=Principled())), whose roughness and metallic the tiles replace")
        tiles = getattr(lv0, "tiles", {}) if getattr(lv0, "facing", None) is not None else {}
        if any(k in tiles for k in ("skin_epi", "skin_derm")) and mat.skin is None:
            raise ValueError(f"field {name} has skin tiles (FR6): give it a skin material (add_material(..., "
                             "skin=SkinParams(...))), whose values stand where the store has no tile")
        inst = FieldInstance(str(name), bricks, m, int(material))
        if shell is not None:
            from .flow import FlowShell
            from .shell import ShellMap
            if not isinstance(shell, ShellMap | FlowShell):
                raise TypeError("shell must be a shell.ShellMap")
            inst.shell = shell
        if hero is not None:  # (priority, cover (6,), band)
            pri, cov, band = hero
            cov = tuple(map(float, np.asarray(cov, np.float64).reshape(6)))
            if int(pri) <= 0 or not all(cov[k] < cov[k + 3] for k in range(3)) or float(band) <= 0:
                raise ValueError(f"field {name}: a hero needs priority > 0, a cover box with lo < hi and a band > 0")
            inst.priority, inst.cover, inst.band = int(pri), cov, float(band)
        self.fields.append(inst)
        return inst

    def add_strands(self, st: Strands) -> Strands:
        """FR8: hair as curves (``strands.Strands``: the hair tool's Catmull-Rom curves, ``strands.read_hair_usda``,
        or ``strands.vellus`` grown on a field), shaded with the Huang 2022 hair BSDF."""
        if not isinstance(st, Strands):
            raise TypeError("add_strands takes a strands.Strands")
        if len(st):
            self.strands.append(st)
        return st

    def add_points(self, positions, radius, colour=(0.8, 0.8, 0.8), emission=(0.0, 0.0, 0.0),
                   velocity=(0.0, 0.0, 0.0), **kw):
        """Particles as solid balls (``glow.Glows.points``): one value for all or one a particle. ``velocity`` is how far
        each moves in a frame (motion blur). Those with ``emission`` light the scene."""
        from .glow import Glows
        self.glows.append(Glows.points(positions, radius, colour, emission, velocity, **kw))
        return self.glows[-1]

    def add_curves(self, points, counts, radius, colour=(0.8, 0.8, 0.8), emission=(0.0, 0.0, 0.0),
                   velocity=(0.0, 0.0, 0.0), **kw):
        """Polylines as solid round tubes (``glow.Glows.curves``), values per point."""
        from .glow import Glows
        self.glows.append(Glows.curves(points, counts, radius, colour, emission, velocity, **kw))
        return self.glows[-1]

    def add_energy(self, vertices, triangles, **kw):
        """A see-through sheet that adds light (``glow.EnergySurface``)."""
        from .glow import EnergySurface
        self.energy.append(EnergySurface(vertices, triangles, **kw))
        return self.energy[-1]

    def add_volume(self, vol) -> None:
        """FR6: a participating medium (``volume.Volume``: Cycles' Principled Volume over sparse grids, e.g.
        ``volume.pyro_volume(read_vdb(path), ambient)``). Grids are in scene units; density and emission are
        per metre (``unit_scale``). Several may overlap; the real-time core draws none, film mode all."""
        from .volume import Volume
        if not isinstance(vol, Volume):
            raise TypeError("add_volume takes a volume.Volume")
        if len(self.volumes) >= MAX_VOLUMES:
            raise ValueError(f"at most {MAX_VOLUMES} volumes in a scene")
        self.volumes.append(vol)

    def add_gaussians(self, g: Gaussians) -> None:
        self.gaussians = g if self.gaussians is None else Gaussians.concat([self.gaussians, g])

    def without_copies(self) -> Scene:
        """The scene with every mesh copy as triangles of its own (for the renderers that can't draw copies)."""
        if all(m.copies is None for m in self.meshes):
            return self
        return replace(self, meshes=[m.real() for m in self.meshes])

    def merged_triangles(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All meshes as one triangle soup: vertices, triangles, per-triangle material."""
        verts, tris, mats, base = [], [], [], 0
        for m in self.meshes:
            verts.append(m.vertices)
            tris.append(m.triangles + base)
            mats.append(np.full(len(m.triangles), m.material, dtype=np.int32))
            base += len(m.vertices)
        if not verts:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int32)
        return np.concatenate(verts), np.concatenate(tris), np.concatenate(mats)

    # --- save / load (JSON + npz), so a bench scene can be handed to other tools ---
    def save(self, path: str | Path) -> None:
        path = Path(path)
        arrays: dict[str, np.ndarray] = {}
        meta = {
            "camera": {k: v for k, v in self.camera.__dict__.items() if k != "film"},
            "film": None if self.camera.film is None else plain_dict(self.camera.film, arrays, "film_"),
            "controls": None if self.controls is None else asdict(self.controls),
            "materials": [{**m.__dict__, "skin": None if m.skin is None else m.skin.__dict__,
                           "bsdf": None if m.bsdf is None else m.bsdf.__dict__,
                           "graph": None if m.graph is None else m.graph.as_dict(),
                           "seen": None if m.seen is None else asdict(m.seen),
                           "line": None if m.line is None else asdict(m.line)}
                          for m in self.materials],
            "unit_scale": self.unit_scale,
            "skin_model": self.skin_model,
            "environment_lightgroup": self.environment_lightgroup,
            "meshes": [],
            "environment": list(self.environment),
            "sky": None if self.sky is None else self.sky.__dict__,
            "env_map": None if self.env_map is None else {k: v for k, v in self.env_map.__dict__.items()
                                                          if k != "image"},
            "max_bounces": self.max_bounces,
            "gaussians": self.gaussians is not None,
            "lamps": [{**{k: list(v) if isinstance(v, tuple) else v for k, v in la.__dict__.items()},
                       "seen": None if la.seen is None else asdict(la.seen),
                       "fx": lampfx.plain(la.fx, arrays, f"lampfx{i}")} for i, la in enumerate(self.lamps)],
            "blockers": [asdict(b) for b in self.blockers],
            "light_portals": [asdict(p) for p in self.light_portals],
            "fields": [],
            "strands": [],
            "hole": None if self.hole is None else asdict(self.hole),
            "stars": None if self.stars is None else asdict(self.stars),
            "night": self.night,
            "portals": [{"here": p.here.tolist(), "there": p.there.tolist(), "both_ways": p.both_ways} for p in self.portals],
        }
        for i, st in enumerate(self.strands):
            arrays.update({f"strands{i}_p": st.points, f"strands{i}_c": st.counts, f"strands{i}_w": st.widths,
                           f"strands{i}_h": st.hair})
            meta["strands"].append({"name": st.name, "basis": st.basis, "seen": None if st.seen is None else asdict(st.seen)})
        stores: dict[int, int] = {}
        shells: dict[int, int] = {}
        for f in self.fields:
            if f.shell is not None and id(f.shell) not in shells:  # FR9: each shell once (rest sheet + pose)
                k = shells[id(f.shell)] = len(shells)
                sh = f.shell
                if not hasattr(sh, "tris"):  # flow.FlowShell
                    arrays.update({f"shell{k}/flow_{n}": getattr(sh, n) for n in ("rest_shell", "tets", "prev", "next")})
                else:
                    arrays.update({f"shell{k}/rest": sh.rest, f"shell{k}/tris": sh.tris, f"shell{k}/h_in": sh.h_in,
                                   f"shell{k}/h_out": sh.h_out, f"shell{k}/rest_normals": sh.rest_normals,
                                   f"shell{k}/posed": sh.posed, f"shell{k}/posed_normals": sh.posed_normals})
                    if sh.tet_tri is not None:  # some of its tets are left out (a piece of a shell, a folded crease)
                        arrays.update({f"shell{k}/tets": sh.tets, f"shell{k}/tet_tri": sh.tet_tri})
                    arrays[f"shell{k}/trims"] = np.asarray(sh.trims)
                    arrays[f"shell{k}/sheet"] = np.asarray(sh.sheet)
                    if sh.wrinkle is not None:
                        arrays[f"shell{k}/wrinkle"] = sh.wrinkle
                    if sh.whole is not None:  # a piece: which shell of the scene's it was cut from, and that one's tets
                        first = min(shells[id(x.shell)] for x in self.fields if x.shell is not None
                                    and x.shell.whole is sh.whole and id(x.shell) in shells)
                        arrays[f"shell{k}/whole"] = np.asarray(first)
                        if first == k:
                            arrays[f"shell{k}/whole_tets"] = sh.whole.tets
                    if sh.subdiv is not None:  # the solver's sheet -> the shell's (Loop steps), as triplets
                        S = sh.subdiv
                        arrays.update({f"shell{k}/S_rows": S.rows, f"shell{k}/S_cols": S.cols,
                                       f"shell{k}/S_vals": S.vals, f"shell{k}/S_shape": np.asarray(S.shape)})
            if id(f.bricks) not in stores:
                stores[id(f.bricks)] = len(stores)
                from .field import to_arrays
                arrays.update(to_arrays(f.bricks, f"store{stores[id(f.bricks)]}/"))
            meta["fields"].append({"name": f.name, "store": stores[id(f.bricks)], "material": f.material,
                                   "matrix": np.asarray(f.matrix).tolist(),
                                   "hero": None if not f.priority else [f.priority, list(f.cover), f.band],
                                   "shell": None if f.shell is None else [shells[id(f.shell)], f.shell.name]})
        meta["volumes"] = []
        for i, v in enumerate(self.volumes):
            grids = {}
            for gname in VOLUME_GRIDS:
                g = getattr(v, gname)
                if g is not None:
                    arrays[f"vol{i}_{gname}_tiles"] = g.tiles
                    arrays[f"vol{i}_{gname}_blocks"] = g.blocks
                    grids[gname] = {"voxel_size": g.voxel_size, "translation": list(g.translation)}
            meta["volumes"].append({"grids": grids, **{k: (list(x) if isinstance(x, tuple) else x)
                                    for k, x in v.__dict__.items()
                                    if k not in VOLUME_GRIDS}})
        for key in ("glows", "energy"):
            meta[key] = []
            for i, g in enumerate(getattr(self, key)):
                d = {}
                for k, x in g.__dict__.items():
                    if isinstance(x, np.ndarray):
                        arrays[f"{key}{i}_{k}"] = x
                    else:
                        d[k] = list(x) if isinstance(x, tuple) else x
                meta[key].append(d)
        for i, m in enumerate(self.meshes):
            arrays[f"mesh{i}_v"] = m.vertices
            arrays[f"mesh{i}_t"] = m.triangles
            if m.normals is not None:
                arrays[f"mesh{i}_n"] = m.normals
            arrays.update({f"mesh{i}_a_{k}": np.asarray(v) for k, v in (m.attrs or {}).items()})
            d = {"name": m.name, "material": m.material, "attrs": sorted(m.attrs or {})}
            if m.copies is not None:
                arrays[f"mesh{i}_copies"] = np.asarray(m.copies)
                arrays.update({f"mesh{i}_c_{k}": np.asarray(v) for k, v in (m.copy_attrs or {}).items()})
                d["copy_attrs"] = sorted(m.copy_attrs or {})
            meta["meshes"].append(d)
        if self.gaussians is not None:
            g = self.gaussians
            arrays.update(g_pos=g.positions, g_scale=g.scales, g_rot=g.rotations, g_op=g.opacities, g_alb=g.albedos,
                          g_sss=g.subsurface, g_sss_r=g.subsurface_radius)
            meta["gaussian_sss"] = [g.subsurface_ior, g.subsurface_roughness]
            if g.skin is not None:
                arrays["g_skin"] = g.skin
            if (g.material >= 0).any():
                arrays["g_mat"] = g.material
            if (g.shell > 0).any():
                arrays["g_shell"] = g.shell
            arrays["g_obj"] = g.object_index
            meta["gaussian_objects"] = g.object_names
        if self.env_map is not None:
            arrays["env_map"] = self.env_map.image
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))

    @staticmethod
    def load(path: str | Path) -> Scene:
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        arrays = np.load(path.with_suffix(".npz"))
        cam = meta["camera"]
        scene = Scene(
            camera=Camera(**{k: tuple(v) if isinstance(v, list) else v for k, v in cam.items()}),
            materials=[Material(tuple(m["albedo"]), tuple(m["emission"]), float(m.get("blackbody_k", 0.0)),
                                float(m.get("subsurface", 0.0)), tuple(m.get("subsurface_radius", (1.0, 0.2, 0.1))),
                                float(m.get("subsurface_ior", 1.4)), float(m.get("subsurface_roughness", 1.0)),
                                SkinParams(**m["skin"]) if m.get("skin") else None,
                                str(m.get("name", "")), str(m.get("lightgroup", "")),
                                _principled(m.get("bsdf")), float(m.get("opacity", 1.0)),
                                MatGraph(**m["graph"]) if m.get("graph") else None,
                                from_dict(Visibility, m.get("seen")), from_dict(LineStyle, m.get("line")),
                                int(m.get("link", -1)))
                       for m in meta["materials"]],
            environment_lightgroup=str(meta.get("environment_lightgroup", "")),
            unit_scale=float(meta.get("unit_scale", 1.0)),
            skin_model=str(meta.get("skin_model", "absorbing")),
            environment=tuple(meta["environment"]),
            max_bounces=int(meta["max_bounces"]),
            sky=Sky(**meta["sky"]) if meta.get("sky") else None,
        )
        if meta.get("film"):
            from .lens import CameraFilm

            kw = {n[5:]: arrays[n] for n in arrays.files if n.startswith("film_")}
            scene.camera.film = CameraFilm(**{k: totuple(v) for k, v in meta["film"].items()}, **kw)
        scene.controls = from_dict(Controls, meta.get("controls"))
        for key, cls in (("hole", BlackHole), ("stars", Stars)):
            if meta.get(key):
                setattr(scene, key, cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta[key].items()}))
        scene.night = meta.get("night")
        scene.portals = [Portal(np.asarray(p["here"]), np.asarray(p["there"]), bool(p["both_ways"]))
                         for p in meta.get("portals", [])]
        for key in ("glows", "energy"):
            for i, d in enumerate(meta.get(key, [])):
                from .glow import EnergySurface, Glows
                pre = f"{key}{i}_"
                getattr(scene, key).append((Glows if key == "glows" else EnergySurface)(
                    **{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()},
                    **{n[len(pre):]: arrays[n] for n in arrays.files if n.startswith(pre)}))
        if meta.get("env_map"):
            scene.env_map = EnvMap(arrays["env_map"], **meta["env_map"])
        scene.blockers = [lampfx.Blocker(**{k: tuple(v) if isinstance(v, list) else v for k, v in b.items()})
                          for b in meta.get("blockers", [])]
        scene.light_portals = [lampfx.LightPortal(**{k: tuple(v) if isinstance(v, list) else v for k, v in p.items()})
                               for p in meta.get("light_portals", [])]
        scene.lamps = [Lamp(**{k: tuple(v) if isinstance(v, list) else from_dict(Visibility, v) if k == "seen"
                               else lampfx.from_plain(v, arrays) if k == "fx" else v for k, v in la.items()})
                       for la in meta.get("lamps", [])]
        for i, m in enumerate(meta["meshes"]):
            mesh = scene.add_mesh(m["name"], arrays[f"mesh{i}_v"], arrays[f"mesh{i}_t"], m["material"],
                                  arrays[f"mesh{i}_n"] if f"mesh{i}_n" in arrays else None)
            mesh.attrs = {k: arrays[f"mesh{i}_a_{k}"] for k in m.get("attrs", ())} or None
            if "copy_attrs" in m:
                mesh.copies = arrays[f"mesh{i}_copies"]
                mesh.copy_attrs = {k: arrays[f"mesh{i}_c_{k}"] for k in m["copy_attrs"]} or None
        loaded: dict[int, object] = {}
        shells: dict[int, object] = {}
        wholes: dict[int, object] = {}
        for f in meta.get("fields", []):
            sh = None
            if f.get("shell") is not None:
                k, sname = f["shell"]
                if k not in shells:
                    from .shell import ShellMap
                    a = {n.split("/", 1)[1]: arrays[n] for n in arrays.files if n.startswith(f"shell{k}/")}
                    if "flow_tets" in a:
                        from .flow import FlowShell
                        shells[k] = FlowShell(*(a[f"flow_{n}"] for n in ("rest_shell", "tets", "prev", "next")), str(sname))
                    else:
                        shells[k] = ShellMap(a["rest"], a["tris"], a["h_in"], a["h_out"], a["rest_normals"], str(sname))
                        if "S_rows" in a:
                            from .shell import LinOp
                            shells[k].subdiv = LinOp(a["S_rows"], a["S_cols"], a["S_vals"], tuple(int(x) for x in a["S_shape"]))
                        shells[k].pose(a["posed"], a["posed_normals"])
                        if "tets" in a:
                            shells[k].tets, shells[k].tet_tri = a["tets"], a["tet_tri"]
                        shells[k].trims = bool(a.get("trims", False))
                        shells[k].sheet = bool(a.get("sheet", False))
                        shells[k].wrinkle = a.get("wrinkle")
                        if "whole" in a:
                            import copy
                            i = int(a["whole"])
                            if i not in wholes:
                                wholes[i] = copy.copy(shells[k])
                                wholes[i].tets, wholes[i].tet_tri = arrays[f"shell{i}/whole_tets"], None
                            shells[k].whole = wholes[i]
                sh = shells[k]
            k = int(f["store"])
            if k not in loaded:
                from .field import from_arrays
                pre = f"store{k}/"
                loaded[k] = from_arrays({n[len(pre):]: arrays[n] for n in arrays.files if n.startswith(pre)})
            scene.add_field(f["name"], loaded[k], int(f["material"]), np.array(f["matrix"]), f.get("hero"), sh)
        for i, sm in enumerate(meta.get("strands", [])):
            scene.add_strands(Strands(arrays[f"strands{i}_p"], arrays[f"strands{i}_c"], arrays[f"strands{i}_w"],
                                      arrays[f"strands{i}_h"], sm["basis"], sm["name"], seen=from_dict(Visibility, sm.get("seen"))))
        hair_rows = None
        if "g_hair" in arrays:  # FR8 migration: hair splats (capsules) become straight two-point strands
            hair_rows = ~np.isnan(np.asarray(arrays["g_hair"], np.float64)[:, 0])
            if hair_rows.any():
                hr = np.asarray(arrays["g_hair"], np.float64)[hair_rows]
                sc = np.asarray(arrays["g_scale"], np.float64)[hair_rows]
                ax = quat_to_matrix(np.asarray(arrays["g_rot"], np.float64)[hair_rows])[:, :, 0] * sc[:, :1]
                c = np.asarray(arrays["g_pos"], np.float64)[hair_rows]
                scene.add_strands(Strands(np.stack([c - ax, c + ax], 1).reshape(-1, 3), np.full(len(c), 2),
                                          np.repeat(2.0 * sc[:, 1], 2), hr, "linear", "hair"))
        if meta["gaussians"] and hair_rows is not None and hair_rows.all():
            meta["gaussians"] = False
        for i, vm in enumerate(meta.get("volumes", [])):
            from .volume import Grid, Volume
            gr = {k: Grid(arrays[f"vol{i}_{k}_tiles"], arrays[f"vol{i}_{k}_blocks"], float(g["voxel_size"]),
                          tuple(g["translation"])) for k, g in vm["grids"].items()}
            kw = {k: (tuple(x) if isinstance(x, list) else x) for k, x in vm.items() if k != "grids"}
            scene.add_volume(Volume(**gr, **kw))
        if meta["gaussians"]:
            ior, rough = meta.get("gaussian_sss", [1.4, 1.0])
            arrays = {k: arrays[k] for k in arrays.files}
            if hair_rows is not None and hair_rows.any():
                for k in [k for k in arrays if k.startswith("g_") and k != "g_hair"]:
                    arrays[k] = arrays[k][~hair_rows]
            scene.gaussians = Gaussians(arrays["g_pos"], arrays["g_scale"], arrays["g_rot"], arrays["g_op"], arrays["g_alb"],
                                        arrays["g_sss"] if "g_sss" in arrays else None,
                                        arrays["g_sss_r"] if "g_sss_r" in arrays else None, float(ior), float(rough),
                                        arrays["g_skin"] if "g_skin" in arrays else None,
                                        arrays["g_obj"] if "g_obj" in arrays else None, meta.get("gaussian_objects"),
                                        arrays["g_mat"] if "g_mat" in arrays else None,
                                        arrays["g_shell"] if "g_shell" in arrays else None)
        return scene


def plain_dict(o, arrays: dict, prefix: str) -> dict:
    """A dataclass's values for JSON; its numpy arrays go into ``arrays`` instead."""
    out = {}
    for k, v in o.__dict__.items():
        if isinstance(v, np.ndarray):
            arrays[prefix + k] = v
        else:
            out[k] = v
    return out


def totuple(v):
    return tuple(totuple(x) for x in v) if isinstance(v, list) else v


def from_dict(cls, d: dict | None):
    return None if d is None else cls(**{k: totuple(v) for k, v in d.items()})


def _principled(d: dict | None) -> Principled | None:
    if not d:
        return None
    return Principled(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def _check_skin(p: SkinParams) -> None:
    if not all(0.0 <= v <= 1.0 for v in (p.melanin, p.eumelanin, p.blood, p.oxygenation)):
        raise ValueError("skin melanin, eumelanin, blood and oxygenation must be fractions in [0, 1]")
    if p.epidermis_mm <= 0 or p.scatter <= 0:
        raise ValueError("skin epidermis_mm and scatter must be positive")


# --- small geometry helpers for building test scenes ---

def quad(corner, edge_u, edge_v) -> tuple[np.ndarray, np.ndarray]:
    """A rectangle from a corner and two edges; its normal is edge_u x edge_v."""
    c = np.asarray(corner, dtype=np.float64)
    u = np.asarray(edge_u, dtype=np.float64)
    v = np.asarray(edge_v, dtype=np.float64)
    verts = np.array([c, c + u, c + u + v, c + v])
    return verts, np.array([[0, 1, 2], [0, 2, 3]])


def box(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    v = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                  [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]])
    t = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return v, t


def uv_sphere(center, radius: float, rings: int = 32, segments: int = 64) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(center, dtype=np.float64)
    verts = [c + [0, 0, radius]]
    for i in range(1, rings):
        th = math.pi * i / rings
        for j in range(segments):
            ph = 2 * math.pi * j / segments
            verts.append(c + radius * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]))
    verts.append(c - [0, 0, radius])
    tris = []
    for j in range(segments):
        tris.append([0, 1 + j, 1 + (j + 1) % segments])
    for i in range(rings - 2):
        a, b = 1 + i * segments, 1 + (i + 1) * segments
        for j in range(segments):
            j2 = (j + 1) % segments
            tris.append([a + j, b + j, b + j2])
            tris.append([a + j, b + j2, a + j2])
    last = len(verts) - 1
    a = 1 + (rings - 2) * segments
    for j in range(segments):
        tris.append([a + j, last, a + (j + 1) % segments])
    return np.array(verts), np.array(tris)


def quat_shining(direction) -> tuple[float, float, float, float]:
    """The rotation (w, x, y, z) that turns a lamp's local -Z (where Blender lamps shine) to ``direction``."""
    b = np.asarray(direction, dtype=np.float64)
    b = b / np.linalg.norm(b)
    a = np.array([0.0, 0.0, -1.0])
    axis = np.cross(a, b)
    s, c = np.linalg.norm(axis), float(np.dot(a, b))
    if s < 1e-9:
        return (1.0, 0.0, 0.0, 0.0) if c > 0 else (0.0, 1.0, 0.0, 0.0)
    return tuple(float(x) for x in quat_from_axis_angle(axis / s, math.atan2(s, c)))


def quat_upright(direction, roll: float = 0.0) -> tuple[float, float, float, float]:
    """As ``quat_shining``, with the lamp's local Y as near to up as it can be (Blender's aim: -Z along the way it shines, Y up),
    then turned by ``roll`` radians about its local Z."""
    z = -np.asarray(direction, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.cross((0.0, 0.0, 1.0), z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = math.cos(roll), math.sin(roll)
    m = np.stack([c * x + s * y, c * y - s * x, z], 1)
    k = int(np.argmax([m.trace(), m[0, 0], m[1, 1], m[2, 2]]))
    if k == 0:
        q = np.array([1.0 + m.trace(), m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    else:
        i = k - 1
        j, h = (i + 1) % 3, (i + 2) % 3
        q = np.zeros(4)
        q[0] = m[h, j] - m[j, h]
        q[1 + i] = 1.0 + m[i, i] - m[j, j] - m[h, h]
        q[1 + j] = m[j, i] + m[i, j]
        q[1 + h] = m[h, i] + m[i, h]
    return tuple(float(v) for v in q / np.linalg.norm(q))


def _mesh_area(v: np.ndarray, t: np.ndarray) -> float:
    return float(0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1).sum())
