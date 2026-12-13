"""Scene description shared by Orrun Render and the Cycles benchmark.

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
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .principled import Principled
from .skin import SkinParams

CUTOFF_SIGMA = 3.0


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

    @property
    def is_emissive(self) -> bool:
        return max(self.emission) > 0.0


@dataclass
class Mesh:
    name: str
    vertices: np.ndarray  # (n, 3) float
    triangles: np.ndarray  # (m, 3) int
    material: int = 0


@dataclass
class Camera:
    position: tuple[float, float, float] = (0.0, -4.0, 1.0)
    target: tuple[float, float, float] = (0.0, 0.0, 1.0)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    fov_deg: float = 40.0  # horizontal field of view
    width: int = 128
    height: int = 128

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
    # Hair (orrunfx.hair.splats contract): (n, 5) melanin, redness, roughness, radial roughness, cuticle tilt
    # in degrees; a row of NaN = not a hair. Hair rows are capsules: local x = tangent, scales = (half
    # length, radius, radius), shaded with the Huang 2022 hair BSDF (orrunrender.hair).
    hair: np.ndarray | None = None
    # Principled surfaces on splats (cloth surfels): (n,) index into Scene.materials whose ``bsdf`` shades
    # this Gaussian, with the Gaussian's own albedo as base colour; -1 = the R1 surface. Hair ignores it.
    material: np.ndarray | None = None
    # (n,) 1 = this surfel is one face of a closed shell (seen from its front only, +z out), as the cloth
    # writer's orrun:shell; 0 = two-sided. Surfels with subsurface are always one-sided.
    shell: np.ndarray | None = None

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
        if self.skin is not None:
            self.skin = np.broadcast_to(np.asarray(self.skin, dtype=np.float64), (n, 6)).copy()
            ok = ~np.isnan(self.skin[:, 0])
            k = self.skin[ok]
            if np.any((k[:, :4] < 0) | (k[:, :4] > 1)) or np.any(k[:, 4:] <= 0):
                raise ValueError("Gaussian skin: fractions must be in [0, 1], thickness and scatter positive")
        if self.hair is not None:
            self.hair = np.broadcast_to(np.asarray(self.hair, dtype=np.float64), (n, 5)).copy()
            k = self.hair[self.is_hair]
            if np.any((k[:, :2] < 0) | (k[:, :2] > 1)) or np.any(k[:, 2] <= 0):
                raise ValueError("Gaussian hair: melanin and redness must be in [0, 1], roughness positive")
            if np.any(self.scales[self.is_hair, 1] <= 0):
                raise ValueError("Gaussian hair: radius (second scale) must be positive")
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
        return (self.scales[:, 2] == 0.0) & ~self.is_hair

    @property
    def is_hair(self) -> np.ndarray:
        if self.hair is None:
            return np.zeros(len(self.positions), dtype=bool)
        return ~np.isnan(self.hair[:, 0])

    def rotation_matrices(self) -> np.ndarray:
        """(n, 3, 3) matrices whose columns are each Gaussian's local axes in world space."""
        return quat_to_matrix(self.rotations)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """World-space boxes around each Gaussian's 3-sigma ellipsoid (or disc)."""
        r = self.rotation_matrices()
        half = CUTOFF_SIGMA * np.sqrt(np.einsum("nij,nj->ni", r**2, self.scales**2)) + 1e-6
        hr = self.is_hair
        if hr.any():  # capsules: the segment's extent along each world axis plus the radius
            half[hr] = np.abs(r[hr, :, 0]) * self.scales[hr, :1] + self.scales[hr, 1:2] + 1e-6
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
            hair=None if all(p.hair is None for p in parts) else np.concatenate(
                [p.hair if p.hair is not None else np.full((len(p), 5), np.nan) for p in parts]),
            material=np.concatenate([p.material for p in parts]),
            shell=np.concatenate([p.shell for p in parts]),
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

    def light_groups(self) -> list[str]:
        """Light group names in use, sorted."""
        names = {m.lightgroup for m in self.materials if m.lightgroup and m.is_emissive}
        if self.environment_lightgroup and max(self.environment) > 0:
            names.add(self.environment_lightgroup)
        return sorted(names)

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

    def add_mesh(self, name: str, vertices, triangles, material: int = 0) -> Mesh:
        if not 0 <= material < len(self.materials):
            raise ValueError(f"material {material} does not exist")
        mesh = Mesh(name, np.asarray(vertices, dtype=np.float64).reshape(-1, 3),
                    np.asarray(triangles, dtype=np.int64).reshape(-1, 3), material)
        if mesh.triangles.size and (mesh.triangles.min() < 0 or mesh.triangles.max() >= len(mesh.vertices)):
            raise ValueError(f"mesh {name} has triangle indices out of range")
        self.meshes.append(mesh)
        return mesh

    def add_gaussians(self, g: Gaussians) -> None:
        self.gaussians = g if self.gaussians is None else Gaussians.concat([self.gaussians, g])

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
            "camera": self.camera.__dict__,
            "materials": [{**m.__dict__, "skin": None if m.skin is None else m.skin.__dict__,
                           "bsdf": None if m.bsdf is None else m.bsdf.__dict__}
                          for m in self.materials],
            "unit_scale": self.unit_scale,
            "environment_lightgroup": self.environment_lightgroup,
            "meshes": [],
            "environment": list(self.environment),
            "max_bounces": self.max_bounces,
            "gaussians": self.gaussians is not None,
        }
        for i, m in enumerate(self.meshes):
            arrays[f"mesh{i}_v"] = m.vertices
            arrays[f"mesh{i}_t"] = m.triangles
            meta["meshes"].append({"name": m.name, "material": m.material})
        if self.gaussians is not None:
            g = self.gaussians
            arrays.update(g_pos=g.positions, g_scale=g.scales, g_rot=g.rotations, g_op=g.opacities, g_alb=g.albedos,
                          g_sss=g.subsurface, g_sss_r=g.subsurface_radius)
            meta["gaussian_sss"] = [g.subsurface_ior, g.subsurface_roughness]
            if g.skin is not None:
                arrays["g_skin"] = g.skin
            if g.hair is not None:
                arrays["g_hair"] = g.hair
            if (g.material >= 0).any():
                arrays["g_mat"] = g.material
            if (g.shell > 0).any():
                arrays["g_shell"] = g.shell
            arrays["g_obj"] = g.object_index
            meta["gaussian_objects"] = g.object_names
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
                                _principled(m.get("bsdf")))
                       for m in meta["materials"]],
            environment_lightgroup=str(meta.get("environment_lightgroup", "")),
            unit_scale=float(meta.get("unit_scale", 1.0)),
            environment=tuple(meta["environment"]),
            max_bounces=int(meta["max_bounces"]),
        )
        for i, m in enumerate(meta["meshes"]):
            scene.add_mesh(m["name"], arrays[f"mesh{i}_v"], arrays[f"mesh{i}_t"], m["material"])
        if meta["gaussians"]:
            ior, rough = meta.get("gaussian_sss", [1.4, 1.0])
            scene.gaussians = Gaussians(arrays["g_pos"], arrays["g_scale"], arrays["g_rot"], arrays["g_op"], arrays["g_alb"],
                                        arrays["g_sss"] if "g_sss" in arrays else None,
                                        arrays["g_sss_r"] if "g_sss_r" in arrays else None, float(ior), float(rough),
                                        arrays["g_skin"] if "g_skin" in arrays else None,
                                        arrays["g_obj"] if "g_obj" in arrays else None, meta.get("gaussian_objects"),
                                        arrays["g_hair"] if "g_hair" in arrays else None,
                                        arrays["g_mat"] if "g_mat" in arrays else None,
                                        arrays["g_shell"] if "g_shell" in arrays else None)
        return scene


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
