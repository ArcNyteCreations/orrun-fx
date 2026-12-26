"""Render an Orrastra Render Scene in Mitsuba 3 (``pip install mitsuba``, BSD-3), the spectral reference.

Mitsuba 3 is a research renderer built to be physically correct; its spectral variants carry real
wavelengths, like Orrastra Render's spectral mode (R2). We use it as ground truth for colour accuracy
(target 7) where Cycles, an RGB renderer, takes shortcuts.

The scene is rebuilt one to one: the same triangles, diffuse reflectance (two-sided), emission (RGB
emitters follow the same uplift-times-D65 rule as ours; blackbody emitters are scaled to the same
luminance), constant environment, pinhole camera with the same horizontal field of view, box filter one
pixel wide and the same bounce count (Mitsuba's ``max_depth`` = our ``max_bounces`` + 2). Mitsuba's
area lights shine from their front only, so each emitter also gets a back-facing copy 10 micrometres
behind it, with the same material, to match our two-sided emitters. Gaussians are not supported.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass

import numpy as np

from .. import spectral as sp
from ..scene import Scene


@dataclass
class MitsubaResult:
    image: np.ndarray  # (h, w, 3) float32 linear sRGB, row 0 at the top
    seconds: float
    samples: int
    variant: str


def _mi(variant: str | None):
    try:
        import mitsuba as mi  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("The spectral reference needs Mitsuba 3: pip install mitsuba") from e
    if variant is None:
        for v in ("cuda_ad_spectral", "llvm_ad_spectral", "scalar_spectral"):
            if v in mi.variants():
                try:
                    mi.set_variant(v)
                    mi.load_dict({"type": "scene"})
                    break
                except Exception:  # noqa: BLE001 - a variant without its device (no CUDA/LLVM) fails here
                    continue
    else:
        mi.set_variant(variant)
    return mi


def mitsuba_blackbody_scale(temperature: float, luminance: float) -> float:
    """Mitsuba's blackbody spectrum is Planck's law per nanometre and its film divides by the integral
    of ybar; this scale gives that emitter the requested luminance."""
    lam, xyz, _ = sp.tables()
    y = float(np.sum(sp.planck(lam, temperature) * 1e-9 * xyz[:, 1]) / np.sum(xyz[:, 1]))
    return luminance / y


def _write_obj(path: str, verts: np.ndarray, tris: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in verts))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in tris))


def build_dict(scene: Scene, spp: int, folder: str) -> dict:
    if scene.gaussians is not None and len(scene.gaussians):
        raise ValueError("the Mitsuba reference renders mesh scenes only")
    cam = scene.camera
    d: dict = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": int(scene.max_bounces) + 2, "rr_depth": 5},
        "sensor": {
            "type": "perspective", "fov": float(cam.fov_deg), "fov_axis": "x",
            "near_clip": 1e-3, "far_clip": 1e4,
            "to_world": _look_at(cam.position, cam.target, cam.up),
            "film": {"type": "hdrfilm", "width": int(cam.width), "height": int(cam.height),
                     "rfilter": {"type": "box"}, "pixel_format": "rgb", "component_format": "float32"},
            "sampler": {"type": "independent", "sample_count": int(spp)},
        },
    }
    env = np.asarray(scene.environment, dtype=float)
    if env.max() > 0:
        d["env"] = {"type": "constant", "radiance": {"type": "rgb", "value": env.tolist()}}
    if scene.fields:
        raise NotImplementedError("field objects don't export yet: give the reference their mesh view")
    for i, mesh in enumerate(scene.meshes):
        mat = scene.materials[mesh.material]
        path = os.path.join(folder, f"m{i}.obj")
        _write_obj(path, mesh.vertices, mesh.triangles)
        shape = {"type": "obj", "filename": path, "face_normals": True,
                 "bsdf": {"type": "twosided", "material": {"type": "diffuse",
                          "reflectance": {"type": "rgb", "value": list(mat.albedo)}}}}
        if mat.is_emissive:
            radiance = _radiance(mat)
            shape["emitter"] = {"type": "area", "radiance": radiance}
            # back side: a flipped copy 10 um behind, with the same material, that emits the other way
            # (a null-BSDF copy did not show its emission to camera rays)
            v, t = mesh.vertices, mesh.triangles
            n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
            vn = np.zeros_like(v)
            np.add.at(vn, t.ravel(), np.repeat(n, 3, axis=0))
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
            back = os.path.join(folder, f"m{i}_back.obj")
            _write_obj(back, v - 1e-5 * vn, t[:, ::-1])
            d[f"shape{i}_back"] = {"type": "obj", "filename": back, "face_normals": True,
                                   "bsdf": shape["bsdf"], "emitter": {"type": "area", "radiance": _radiance(mat)}}
        d[f"shape{i}"] = shape
    return d


def _radiance(mat) -> dict:
    if mat.blackbody_k > 0:
        # Mitsuba's blackbody plugin takes no scale, so pass the same Planck spectrum as tabulated values
        lam, _, _ = sp.tables()
        k = mitsuba_blackbody_scale(mat.blackbody_k, max(mat.emission))
        values = k * sp.planck(lam, mat.blackbody_k) * 1e-9
        return {"type": "regular", "wavelength_min": float(lam[0]), "wavelength_max": float(lam[-1]),
                "values": ", ".join(f"{v:.9g}" for v in values)}
    return {"type": "rgb", "value": list(mat.emission)}


def _look_at(origin, target, up):
    import mitsuba as mi  # noqa: PLC0415

    return mi.ScalarTransform4f().look_at(origin=list(origin), target=list(target), up=list(up))


def render(scene: Scene, spp: int = 256, seed: int = 0, variant: str | None = None) -> MitsubaResult:
    mi = _mi(variant)
    with tempfile.TemporaryDirectory() as tmp:
        sc = mi.load_dict(build_dict(scene, spp, tmp))
        t0 = time.perf_counter()
        img = np.array(mi.render(sc, spp=int(spp), seed=int(seed)), dtype=np.float32)
        seconds = time.perf_counter() - t0
    return MitsubaResult(img[..., :3], seconds, int(spp), mi.variant())


def _regular(values: np.ndarray) -> dict:
    lam, _, _ = sp.tables()
    return {"type": "regular", "wavelength_min": float(lam[0]), "wavelength_max": float(lam[-1]),
            "values": ", ".join(f"{v:.9g}" for v in values)}


def skin_slab(params, spp: int = 1024, size: int = 8, variant: str | None = None) -> np.ndarray:
    """N1 reference: Mitsuba's volumetric path tracer on a flat half-space of the biophysical skin model
    (orrunrender.skin), lit by a white sky and seen straight down, in metres. Built from Mitsuba's own
    media, not our walk: a purely absorbing 'epidermis' layer over an isotropically scattering 'dermis',
    index-matched (null) boundaries. Returns the mean linear sRGB of the image. Built in millimetres:
    in metres Mitsuba's ray epsilon swallows the 60 um epidermis (the render comes out black).
    Media are shared by reference; Mitsuba's own white sky is divided out (its spectral round trip of
    RGB white is ~2% off one). Integrator volpathmis (spectral MIS): plain volpath converges very slowly
    in skin's red (still 2% low after 131k samples per pixel)."""
    from .. import skin  # noqa: PLC0415

    mi = _mi(variant)
    lam, _, _ = sp.tables()
    c = skin.coefficients(params, lam, unit_scale=1e-3)
    st = c["mua_derm"] + c["musp_derm"]
    e = float(c["epidermis"])
    media = {}
    media["epi"] = {"type": "homogeneous", "sigma_t": _regular(c["mua_epi"]), "albedo": 0.0,
           "phase": {"type": "isotropic"}}
    media["derm"] = {"type": "homogeneous", "sigma_t": _regular(st), "albedo": _regular(c["musp_derm"] / st),
            "phase": {"type": "isotropic"}}
    T = mi.ScalarTransform4f

    def plane(z, **sides):
        return {"type": "rectangle", "to_world": T().translate([0, 0, z]) @ T().scale(500.0),
                "bsdf": {"type": "null"}, **{k: {"type": "ref", "id": v} for k, v in sides.items()}}

    d = {
        "type": "scene",
        "integrator": {"type": "volpathmis", "max_depth": -1, "rr_depth": 200},
        "sensor": {"type": "perspective", "fov": 1.0, "to_world": _look_at((0, 0, 300.0), (0, 0, 0), (0, 1, 0)),
                   "film": {"type": "hdrfilm", "width": size, "height": size, "rfilter": {"type": "box"},
                            "pixel_format": "rgb", "component_format": "float32"},
                   "sampler": {"type": "independent", "sample_count": int(spp)}},
        "env": {"type": "constant", "radiance": {"type": "rgb", "value": [1.0, 1.0, 1.0]}},
        **media,
    }
    sky = np.array(mi.render(mi.load_dict(d), spp=16), dtype=np.float32)[..., :3].reshape(-1, 3).mean(0)
    d.update(top=plane(0.0, interior="epi"), interface=plane(-e, interior="derm", exterior="epi"),
             bottom=plane(-200.0, exterior="derm"))
    img = np.array(mi.render(mi.load_dict(d), spp=int(spp)), dtype=np.float32)
    return img[..., :3].reshape(-1, 3).mean(0) / sky
