# SPDX-License-Identifier: GPL-3.0-or-later
"""FR7: the hero gate and the finger macro gate, the renderer's last gates before rc.1 (PRE_RELEASE 2.7).

Every part is checked against an independent renderer running the same physics (owner's pick, 2026-12-17), so a
gap is a renderer bug, not a model choice:

- **hero** (``hero``): textured props from the Khronos glTF sample set (test inputs, never shipped) imported as U1
  brick stores and rendered in film mode, against Cycles rendering the source mesh and textures in the same studio
  (``field_reference``): FLIP over the frame and over the edge mask, each against Cycles' own noise floor (Cycles
  with another seed), plus the FR2 edge-speck check. Then every prop in one scene: the GPU memory it takes must leave
  8 GB of a 24 GB card free (design target) and the scene must render.
- **finger skin** (``finger_skin``): the finger macro's skin (a capsule 16 mm across at the 0.25 mm hero cell,
  biophysical skin, index-matched boundary) in spectral film mode against Mitsuba 3's volumetric path tracer on the
  same coefficients with the epidermis as a real 60 um layer (an offset mesh), not our thin-layer approximation:
  FLIP and the CIEDE2000 of each region's mean colour (lit, terminator, shadow, silhouette), so a curved-skin bias shows where it lives.
- **finger hair** (``finger_hair``): the vellus hairs on the finger against Cycles' Principled Hair with the Huang
  model (the model our strands use; Mitsuba's hair is Chiang's), same curves, same melanin, a plain diffuse finger.
  Film mode when it takes strands, else the FR1 core (``report["finger_hair"]["renderer"]`` says which).
- **photo** (``photo``): texture statistics of the finger render beside three free macro photos of skin
  (``PHOTOS``; CC0 / CC BY / CC BY-SA, test references only). The photos have no scale or grey card, so these numbers
  inform the judges; they never fail the gate.

Each run also writes the blind A/B pairs (``ab/``: our film render and the reference of the same shot, as PNGs) that
``orrunrender.bench.fr7_ab`` turns into the owner's blind A/B page.

    python -m orrunrender.bench.fr7 OUT [--parts hero,finger_skin,finger_hair,photo] [--quick]

``--quick`` renders tiny frames at few samples (a lavapipe smoke test; the numbers mean nothing). Gates on the
report: ``gate(report)`` (tools/slang/gate.py's ``fr7`` section).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from .. import metrics as M

# -- the bars (design page targets: FLIP <= 0.03 vs reference, spectral dE <= 1, hero scene fits 24 GB with 8 spare)
HERO_FLIP_OVER_NOISE = 0.03  # a view's FLIP may exceed Cycles' own noise floor by this much (frame and edges)
SKIN_FLIP = 0.03  # finger skin vs Mitsuba, each region's mean FLIP
SKIN_DE = 1.0  # finger skin vs Mitsuba, each region's mean CIEDE2000
HAIR_FLIP_OVER_NOISE = 0.03  # vellus vs Cycles Huang, over the hair mask, above Cycles' noise floor
HERO_VRAM_GB = 16.0  # 24 GB card with 8 GB spare
# The importer picks its cell from the texture texel (1000-3000 cells an axis for these props: the first 4090 run
# spent its whole 200 min importing one). The gate caps a prop's longest axis at this many cells.
PROP_CELLS = int(os.environ.get("FR7_PROP_CELLS", "512"))
# Each part runs in its own process and is killed (traceback dumped first) past its budget, so a slow part costs
# its budget and the rest still report. Seconds; hero is per prop, plus the side-by-side scene.
BUDGET_S = {"hero_prop": 15 * 60, "hero_scene": 10 * 60, "finger_skin": 25 * 60, "finger_hair": 15 * 60,
            "photo": 5 * 60}

ASSETS = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/{m}/glTF/"
# Khronos glTF sample props with base colour, metal-roughness, normal (and mostly occlusion) maps and no emission
# or alpha (the U1 import bakes neither, Cycles' glTF import would show both). Licences per the sample repo.
PROPS = {"SciFiHelmet": "CC0", "AntiqueCamera": "CC0", "Corset": "CC0", "Avocado": "CC0"}
PROP_VIEWS = {"SciFiHelmet": ("wide", "mid", "close")}  # the FR3 prop gets all three views; the rest wide + close

PHOTOS = {  # Wikimedia Commons; see /mnt/project-files/orrun-fx/characters/reference-photos.md
    "skin_closeup": ("https://upload.wikimedia.org/wikipedia/commons/e/e1/Human_skin_close-up.jpg",
                     "Montavius Howard via Pixabay, CC0"),
    "light_skin_hair": ("https://upload.wikimedia.org/wikipedia/commons/4/4d/Light_skin_and_hair.jpg",
                        "Helena Paffen, CC BY-SA 3.0"),
    "fingertips": ("https://upload.wikimedia.org/wikipedia/commons/1/1b/Fingertips_macro.jpg",
                   "notfrancois (Flickr), CC BY 2.0"),
}


def cache_dir() -> Path:
    d = Path(os.environ.get("ORRUN_BENCH_ASSETS", Path.home() / ".cache" / "orrun-bench")) / "fr7"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fetch(url: str, dst: Path) -> Path:
    if not dst.exists() or dst.stat().st_size == 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "orrun-bench/1.0"})
        part = dst.with_name(dst.name + ".part")  # a cut-off download never looks complete
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:  # noqa: S310 - fixed https hosts
            shutil.copyfileobj(r, f)
        os.replace(part, dst)
    return dst


def fetch_gltf(model: str, cache: Path | None = None) -> Path:
    """The sample model's .gltf with every buffer and image it names, downloaded once."""
    d = (cache or cache_dir()) / model
    base = ASSETS.format(m=model)
    g = _fetch(base + f"{model}.gltf", d / f"{model}.gltf")
    meta = json.loads(g.read_text())
    for item in [*meta.get("buffers", []), *meta.get("images", [])]:
        uri = item.get("uri")
        if uri and not uri.startswith("data:"):
            _fetch(base + urllib.request.pathname2url(urllib.request.url2pathname(uri)), d / urllib.request.url2pathname(uri))
    return g


def _source_key() -> str:
    """A hash of the importer's sources: a store cache entry is rebuilt when the U1 import changes."""
    import orrunfx.unified as U  # noqa: PLC0415

    h = hashlib.sha256()
    for f in sorted(Path(U.__file__).parent.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def prop_store(model: str, log=print) -> Path:
    """The prop imported as U1 brick stores (``orrunfx.unified.materials.import_parts``, sharp-edge planes on), saved
    under the cache, keyed by the importer's sources."""
    from orrunfx.unified import bricks as B  # noqa: PLC0415
    from orrunfx.unified import materials as UM  # noqa: PLC0415

    gltf = fetch_gltf(model)
    dst = cache_dir() / "stores" / f"{model}-{_source_key()}-c{PROP_CELLS}"
    if not (dst / "meta.json").exists():  # bricks.save writes meta.json last: without it the save was cut off
        shutil.rmtree(dst, ignore_errors=True)
        t0 = time.perf_counter()
        maps = UM.load_maps(gltf)
        step = import_step(maps["colour"])
        log(f"{model}: importing at step {step:.2f} texels (cap {PROP_CELLS} cells an axis)")
        asm = UM.import_parts(maps, step=step, edges=30.0, log=log)
        B.save(asm, dst)
        log(f"{model}: imported in {time.perf_counter() - t0:.0f} s")
    return dst


def import_step(parts, cells: int | None = None, r: int = 8) -> float:
    """``import_parts``' step (texture texels a tile texel, 0.75 by default) raised until the prop's longest axis
    is at most ``cells`` brick cells."""
    from orrunfx.unified import bricks as B  # noqa: PLC0415
    from orrunfx.unified import materials as UM  # noqa: PLC0415

    t = UM.C.texel_size(parts)
    ext = float(max(np.ptp(np.concatenate([np.asarray(p.points).reshape(-1, 3) for p in parts]), axis=0)))
    return max(0.75, ext * B.BRICK / ((cells or PROP_CELLS) * t * r))


# -- GPU memory ---------------------------------------------------------------------------------------------------
class VramPeak:
    """Peak used GPU memory (nvidia-smi, every 0.2 s) while the block runs, minus what was in use before it; None
    without nvidia-smi (lavapipe)."""

    def __init__(self):
        self.base = self.peak = None
        self._stop = threading.Event()

    @staticmethod
    def used_mb() -> float | None:
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        try:
            out = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=10, check=True).stdout
            return float(out.split()[0])
        except Exception:  # noqa: BLE001 - no driver, no number
            return None

    def __enter__(self):
        self.base = self.used_mb()
        self.peak = self.base
        if self.base is not None:
            threading.Thread(target=self._poll, daemon=True).start()
        return self

    def _poll(self):
        while not self._stop.wait(0.2):
            u = self.used_mb()
            if u is not None:
                self.peak = max(self.peak or 0.0, u)

    def sample(self) -> None:
        """Take a reading now (call it while the measured memory is still held: a short render can fall between
        two polls)."""
        u = self.used_mb()
        if u is not None:
            self.peak = max(self.peak or 0.0, u)

    def __exit__(self, *exc):
        self._stop.set()

    @property
    def gb(self) -> float | None:
        """Peak over baseline in GB; None without a reading or when nothing above the baseline was seen."""
        if self.base is None or self.peak is None or self.peak <= self.base:
            return None
        return (self.peak - self.base) / 1024.0


# -- hero ---------------------------------------------------------------------------------------------------------
def hero_models(quick: bool) -> list[str]:
    return ["SciFiHelmet"] if quick else list(PROPS)


def hero(out: Path, res: int, spp: int, cycles_spp: int, quick: bool, log=print, models=None,
         scene: bool = True) -> dict:
    from . import field_reference as FR  # noqa: PLC0415

    rows = {}
    for model in (hero_models(quick) if models is None else models):
        try:
            store = prop_store(model, log)
            views = ("wide",) if quick else PROP_VIEWS.get(model, ("wide", "close"))
            rep = FR.run(str(store), str(fetch_gltf(model)), str(out / "hero" / model), res=res, spp=spp,
                         cycles_spp=cycles_spp, views=views, cycles_device=os.environ.get("FR7_CYCLES_DEVICE", "GPU"))
            rows[model] = {"licence": PROPS[model], **rep}
            for v in views:
                _ab(out, f"hero_{model}_{v}", out / "hero" / model / f"{v}-orrun.png", out / "hero" / model / f"{v}-cycles.png")
        except Exception as e:  # noqa: BLE001 - one prop's failure is reported, the rest still run
            rows[model] = {"error": f"{type(e).__name__}: {e}"}
            log(f"hero {model}: {rows[model]['error']}")
    return {"props": rows, "scene": hero_scene(res, 4 if quick else 16, quick, log) if scene else None}


def hero_scene(res: int, spp: int, quick: bool, log=print) -> dict:
    """Every prop side by side in the studio, rendered in film mode: the GPU memory it takes (design: fits 24 GB
    with 8 GB spare) and its time a sample."""
    from ..slang.film import FilmRenderer  # noqa: PLC0415
    from . import field_reference as FR  # noqa: PLC0415

    import orrunrender.field_store as FS  # noqa: PLC0415

    models = ["SciFiHelmet"] if quick else list(PROPS)
    stores, boxes = [], []
    for m in models:
        try:
            st = FS.open_store(str(prop_store(m, log)))
        except Exception as e:  # noqa: BLE001
            return {"error": f"{m}: {type(e).__name__}: {e}"}
        lo, hi = FR.prop_box(st)
        stores.append(st)
        boxes.append((lo, hi))
    # line the props up along x, each scaled to the helmet's size, on one floor
    size = float(np.linalg.norm(boxes[0][1] - boxes[0][0]))
    mats, x = [], 0.0
    for lo, hi in boxes:
        k = size / float(np.linalg.norm(hi - lo))
        m = np.asarray(FR.Y_UP) * k
        ctr = (lo + hi) / 2 * k
        m[:, 3] = [x - ctr[0], -ctr[1], -lo[2] * k]
        mats.append(m)
        x += size * 1.1
    span_lo = np.array([-size / 2, -size / 2, 0.0])
    span_hi = np.array([x - size * 0.6, size / 2, size])
    s, mat = FR.studio(span_lo, span_hi, "wide", res)
    s.camera.height = res * 9 // 16
    for st, m in zip(stores, mats, strict=True):
        for k, (name, bs, mm) in enumerate(st.field_instances(m)):
            s.add_field(f"{name}-{k}", bs, mat, mm)
    try:
        with VramPeak() as vp:
            t0 = time.perf_counter()
            r = FilmRenderer(s)
            build = time.perf_counter() - t0
            t0 = time.perf_counter()
            r.render(spp, seed=1)
            secs = time.perf_counter() - t0
            vp.sample()  # still holding the scene
            nbytes = getattr(r, "nbytes", None)
            r.close()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", "props": models}
    row = {"props": models, "res": [s.camera.width, s.camera.height], "spp": spp, "build_s": round(build, 2),
           "ms_per_spp": round(1000 * secs / spp, 2), "scene_bytes": nbytes, "vram_gb": vp.gb}
    log(f"hero scene: {json.dumps(row)}")
    return row


# -- finger: skin vs Mitsuba ----------------------------------------------------------------------------------------
FINGER_R, FINGER_HALF = 8e-3, 22e-3


def finger_camera(width: int, height: int):
    from ..scene import Camera  # noqa: PLC0415

    return Camera(position=(0.002, -0.016, 0.031), target=(0.0, 0.0, 0.006), fov_deg=40, width=width, height=height)


KEY_QUAD = ((-0.04, -0.03, 0.05), (0.0, 0.02, 0.0), (0.02, 0.0, 0.01))
KEY_RADIANCE = (40.0, 38.0, 35.0)
ENV = (0.02, 0.02, 0.025)


def finger_skin_scene(width: int, height: int, params=None, cell: float = 0.25e-3):
    """The finger macro's skin alone: a field capsule with biophysical skin, index-matched (ior 1, smooth) so the
    reference can be the same media with null boundaries, under the finger macro's key and sky."""
    from ..scene import Scene, quad  # noqa: PLC0415
    from ..skin import PRESETS  # noqa: PLC0415
    from . import scenes as S  # noqa: PLC0415

    s = Scene(camera=finger_camera(width, height), environment=ENV, max_bounces=64)
    s.unit_scale = 1.0
    skin = s.add_material((0.8, 0.6, 0.5), subsurface=1.0, subsurface_ior=1.0, subsurface_roughness=0.0,
                          skin=params or PRESETS["fair"], name="skin")
    key = s.add_material(emission=KEY_RADIANCE, name="key")
    s.add_field("finger", S.field_capsule(FINGER_HALF, FINGER_R, cell), skin)
    s.add_mesh("key", *quad(*KEY_QUAD), key)
    return s


def mitsuba_finger_skin(scene, params, spp: int, variant: str | None = None) -> np.ndarray:
    """Mitsuba 3 (volpathmis, spectral) on the same finger: the capsule as a fine mesh with an epidermis layer (a
    second capsule ``epidermis_mm`` inside it) over the dermis, null (index-matched) boundaries, the same key quad
    (two-sided) and sky. Built in millimetres (Mitsuba's ray epsilon swallows a 60 um layer in metres)."""
    from .. import skin as SK  # noqa: PLC0415
    from . import mitsuba as MB  # noqa: PLC0415
    from . import scenes as S  # noqa: PLC0415

    mi = MB._mi(variant)
    lam, _, _ = MB.sp.tables()
    c = SK.coefficients(params, lam, unit_scale=1e-3)
    e = float(c["epidermis"])
    mm = 1000.0
    cam = scene.camera
    with tempfile.TemporaryDirectory() as tmp:
        outer = os.path.join(tmp, "outer.obj")
        inner = os.path.join(tmp, "inner.obj")
        v, t = S.capsule_mesh(FINGER_HALF * mm, FINGER_R * mm, segments=512, body_rings=256, cap_rings=128)
        MB._write_obj(outer, v, t)
        v, t = S.capsule_mesh(FINGER_HALF * mm, FINGER_R * mm - e, segments=512, body_rings=256, cap_rings=128)
        MB._write_obj(inner, v, t)
        kv, kt = _quad_np(KEY_QUAD)
        key = os.path.join(tmp, "key.obj")
        MB._write_obj(key, kv * mm, kt)
        mua_e = c["mua_epi"]
        st_d = c["mua_derm"] + c["musp_derm"]
        epi = {"type": "homogeneous", "sigma_t": MB._regular(mua_e + c.get("musp_epi", 0.0 * mua_e)),
               "albedo": MB._regular(c["musp_epi"] / (mua_e + c["musp_epi"])) if "musp_epi" in c else 0.0,
               "phase": {"type": "isotropic"}}
        derm = {"type": "homogeneous", "sigma_t": MB._regular(st_d), "albedo": MB._regular(c["musp_derm"] / st_d),
                "phase": {"type": "isotropic"}}
        d = {
            "type": "scene",
            "integrator": {"type": "volpathmis", "max_depth": -1, "rr_depth": 200},
            "sensor": {"type": "perspective", "fov": float(cam.fov_deg), "fov_axis": "x", "near_clip": 0.1,
                       "far_clip": 1e5, "to_world": MB._look_at(np.multiply(cam.position, mm), np.multiply(cam.target, mm),
                                                              cam.up),
                       "film": {"type": "hdrfilm", "width": int(cam.width), "height": int(cam.height),
                                "rfilter": {"type": "box"}, "pixel_format": "rgb", "component_format": "float32"},
                       "sampler": {"type": "independent", "sample_count": int(spp)}},
            "env": {"type": "constant", "radiance": {"type": "rgb", "value": list(ENV)}},
            "epi": epi, "derm": derm,
            "outer": {"type": "obj", "filename": outer, "bsdf": {"type": "null"}, "interior": {"type": "ref", "id": "epi"}},
            "inner": {"type": "obj", "filename": inner, "bsdf": {"type": "null"},
                      "interior": {"type": "ref", "id": "derm"}, "exterior": {"type": "ref", "id": "epi"}},
            "key": {"type": "obj", "filename": key, "face_normals": True,
                    "bsdf": {"type": "twosided", "material": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.0] * 3}}},
                    "emitter": {"type": "area", "radiance": {"type": "rgb", "value": list(KEY_RADIANCE)}}},
            "key_back": {"type": "obj", "filename": key, "face_normals": True, "flip_normals": True,
                         "bsdf": {"type": "null"},
                         "emitter": {"type": "area", "radiance": {"type": "rgb", "value": list(KEY_RADIANCE)}}},
        }
        img = np.array(mi.render(mi.load_dict(d), spp=int(spp)), dtype=np.float32)
    return img[..., :3]


def _quad_np(q):
    from ..scene import quad  # noqa: PLC0415

    v, t = quad(*q)
    return np.asarray(v, np.float64), np.asarray(t, np.int64)


def camera_rays(cam) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre rays (origin, unit direction), row 0 at the top, horizontal field of view (the renderers' camera)."""
    pos, right, up, fwd = cam.basis()
    w, h = cam.width, cam.height
    tx = math.tan(math.radians(cam.fov_deg) / 2)
    ys, xs = np.mgrid[0:h, 0:w]
    u = ((xs + 0.5) / w * 2 - 1) * tx
    v = (1 - (ys + 0.5) / h * 2) * tx * h / w
    d = fwd[None, None] + u[..., None] * right + v[..., None] * up
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.broadcast_to(pos, d.shape), d


def capsule_hit(o, d, half: float, r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ray-march an exact capsule SDF (along x): hit mask, unit normal and hit point per ray."""
    o = np.asarray(o, np.float64).reshape(-1, 3)
    d = np.asarray(d, np.float64).reshape(-1, 3)
    t = np.zeros(len(o))
    hit = np.zeros(len(o), bool)
    for _ in range(256):
        p = o + d * t[:, None]
        q = p.copy()
        q[:, 0] = np.clip(p[:, 0], -half, half)
        q[:, 1:] = 0
        dist = np.linalg.norm(p - q, axis=1) - r
        hit |= dist < 1e-7
        t = np.where(hit, t, t + np.maximum(dist, 1e-7))
        if (hit | (t > 1.0)).all():
            break
    p = o + d * t[:, None]
    q = p.copy()
    q[:, 0] = np.clip(p[:, 0], -half, half)
    q[:, 1:] = 0
    n = p - q
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return hit, n, p


def skin_regions(cam) -> dict[str, np.ndarray]:
    """Where on the finger a pixel lies: lit (key n.l > 0.35), terminator (|n.l| <= 0.35), shadow (n.l < -0.35),
    silhouette (n.v < 0.25, a 2-pixel rim of the finger)."""
    o, d = camera_rays(cam)
    hit, n, p = capsule_hit(o, d, FINGER_HALF, FINGER_R)
    kv, _ = _quad_np(KEY_QUAD)
    lvec = kv.mean(0)[None] - p  # to the key's centre from each hit point
    lvec /= np.linalg.norm(lvec, axis=1, keepdims=True)
    nl = (n * lvec).sum(1)
    nv = -(n * d.reshape(-1, 3)).sum(1)
    h, w = cam.height, cam.width
    sil = hit & (nv < 0.25)
    out = {"finger": hit, "lit": hit & ~sil & (nl > 0.35), "terminator": hit & ~sil & (np.abs(nl) <= 0.35),
           "shadow": hit & ~sil & (nl < -0.35), "silhouette": sil}
    return {k: v.reshape(h, w) for k, v in out.items()}


def finger_skin(out: Path, res: int, spp: int, ref_spp: int, quick: bool, log=print) -> dict:
    from .. import skin as SK  # noqa: PLC0415
    from ..skin import PRESETS  # noqa: PLC0415
    from ..slang.film import FilmRenderer  # noqa: PLC0415
    from . import mitsuba as MB  # noqa: PLC0415
    from . import ref_cache as RC  # noqa: PLC0415
    from . import scenes as S  # noqa: PLC0415

    w, h = res, res * 2 // 3
    rows = {}
    for name in (("fair",) if quick else ("fair", "dark")):
        params = PRESETS[name]
        s = finger_skin_scene(w, h, params)
        t0 = time.perf_counter()
        r = FilmRenderer(s, spectral=True)
        ours = r.render(spp, seed=1)
        r.close()
        t_or = time.perf_counter() - t0
        t0 = time.perf_counter()
        # Mitsuba's finger doesn't change between nights: rendered once, then read back (bench.ref_cache)
        k = RC.key("mitsuba", s, params, int(ref_spp), RC.version("mitsuba"),
                   RC.source(mitsuba_finger_skin, MB, SK, S.capsule_mesh))
        ref = RC.cached("mitsuba", k, lambda: mitsuba_finger_skin(s, params, ref_spp), log)
        t_mi = time.perf_counter() - t0
        regions = skin_regions(s.camera)
        err = _flip_map(ours, ref)
        # colour at one adaptation: white = twice the reference finger's mean luminance (L* ~ 76 there), so dE
        # measures colour, not where the exposure puts L* (scene-linear 1 is not white here)
        white = 2.0 * max(float(_lum(ref)[regions["finger"]].mean()), 1e-9)
        row = {"spp": spp, "mitsuba_spp": ref_spp, "seconds_orrun": round(t_or, 1), "seconds_mitsuba": round(t_mi, 1),
               "regions": {}}
        for k, m in regions.items():
            if m.sum() < 4:
                continue
            mo, mr = ours[m].mean(0), ref[m].mean(0)  # colour: the region's mean (per-pixel dE is sample noise)
            de = float(M.delta_e2000(M.srgb_to_lab(mo[None], white), M.srgb_to_lab(mr[None], white))[0])
            row["regions"][k] = {"pixels": int(m.sum()), "flip": float(err[m].mean()), "de": de,
                                 "brightness": float(ours[m].mean() / max(ref[m].mean(), 1e-12))}
        rows[name] = row
        d = out / "finger_skin"
        d.mkdir(parents=True, exist_ok=True)
        _png(d / f"{name}-orrun.png", _display(ours))
        _png(d / f"{name}-mitsuba.png", _display(ref))
        _png(d / f"{name}-flip.png", err)
        np.save(d / f"{name}-orrun.npy", ours.astype(np.float32))
        np.save(d / f"{name}-mitsuba.npy", ref.astype(np.float32))
        _ab(out, f"finger_skin_{name}", d / f"{name}-orrun.png", d / f"{name}-mitsuba.png")
        log(f"finger skin {name}: {json.dumps(row)}")
    return rows


# -- finger: vellus vs Cycles Huang ---------------------------------------------------------------------------------
def finger_hair(out: Path, res: int, spp: int, cycles_spp: int, quick: bool, log=print) -> dict:
    from . import cycles  # noqa: PLC0415
    from . import scenes as S  # noqa: PLC0415

    import copy  # noqa: PLC0415

    from . import slang_scenes as SS  # noqa: PLC0415

    w, h = res, res * 2 // 3
    n = 600 if quick else 3000
    which = "film"
    try:
        from ..slang.film import FilmRenderer  # noqa: PLC0415

        s = S.finger_macro(width=w, height=h, vellus=n)  # the key quad, as the finger gate is meant to be lit
        r = FilmRenderer(s)
    except ValueError:  # film mode without strands yet: the FR1 core (same Huang BSDF and strand tracer), sun-lit
        from ..slang.renderer import SlangRenderer  # noqa: PLC0415

        which = "fr1_core"
        s = SS.vellus_macro(width=w, height=h, vellus=n)
        r = SlangRenderer(s)
    # Cycles can't read bricks: its finger is the same capsule as a fine mesh, carrying the same strands
    ref_s = copy.deepcopy(s)
    mat = ref_s.fields[0].material
    ref_s.fields.clear()
    ref_s.add_mesh("finger", *S.capsule_mesh(FINGER_HALF, FINGER_R, 256, 128, 64), mat)
    bare = copy.deepcopy(ref_s)
    bare.strands.clear()
    t0 = time.perf_counter()
    ours = r.render(spp, seed=1)
    r.close()
    t_or = time.perf_counter() - t0
    dev = os.environ.get("FR7_CYCLES_DEVICE", "GPU")
    t0 = time.perf_counter()
    ref = cycles.render_cached(ref_s, cycles_spp, dev, seed=1).image  # read back when unchanged (bench.ref_cache)
    noise = cycles.render_cached(ref_s, cycles_spp, dev, seed=2).image
    t_cy = time.perf_counter() - t0
    base = cycles.render_cached(bare, cycles_spp, dev, seed=1).image  # same samples as ref: the difference is the hairs
    hair = np.abs(_lum(ref) - _lum(base)) > 0.02 * max(float(_lum(base).max()), 1e-6)  # where the hairs show
    err = _flip_map(ours, ref)
    nerr = _flip_map(noise, ref)
    row = {"renderer": which, "spp": spp, "cycles_spp": cycles_spp, "hair_pixels": int(hair.sum()),
           "flip_mean": float(err.mean()), "noise_flip_mean": float(nerr.mean()),
           "flip_hair": float(err[hair].mean()) if hair.any() else None,
           "noise_flip_hair": float(nerr[hair].mean()) if hair.any() else None,
           "seconds_orrun": round(t_or, 1), "seconds_cycles": round(t_cy, 1)}
    d = out / "finger_hair"
    d.mkdir(parents=True, exist_ok=True)
    _png(d / "orrun.png", _display(ours))
    _png(d / "cycles.png", _display(ref))
    _png(d / "flip.png", err)
    _png(d / "hair_mask.png", hair.astype(float))
    np.save(d / "orrun.npy", ours.astype(np.float32))
    _ab(out, "finger_hair", d / "orrun.png", d / "cycles.png")
    log(f"finger hair: {json.dumps(row)}")
    return row


# -- photo texture statistics ---------------------------------------------------------------------------------------
def texture_stats(img: np.ndarray) -> dict:
    """Scale-free texture numbers of a luminance image (judges' context, not a gate): the slope of its radially
    averaged power spectrum (how fast detail falls off), detail contrast (band-pass std over local mean, three
    octaves), and how strongly oriented the fine gradients are (0 = isotropic, 1 = one direction; cross-hatched
    furrows sit between)."""
    from scipy import ndimage  # noqa: PLC0415

    y = _lum(img) if img.ndim == 3 else np.asarray(img, np.float64)
    y = y / max(float(y.mean()), 1e-9)
    hh, ww = y.shape
    f = np.abs(np.fft.fftshift(np.fft.fft2(y - y.mean()))) ** 2
    yy, xx = np.indices(f.shape)
    rr = np.hypot(yy - hh / 2, xx - ww / 2).astype(int)
    radial = np.bincount(rr.ravel(), f.ravel()) / np.maximum(np.bincount(rr.ravel()), 1)
    k = np.arange(len(radial))
    sel = (k > 2) & (k < min(hh, ww) // 2)
    slope = float(np.polyfit(np.log(k[sel]), np.log(radial[sel] + 1e-30), 1)[0]) if sel.sum() > 3 else None
    bands = {}
    for o, sig in enumerate((1.0, 2.0, 4.0)):
        band = ndimage.gaussian_filter(y, sig) - ndimage.gaussian_filter(y, 2 * sig)
        bands[f"detail_contrast_{o}"] = float(band.std())
    gx, gy = ndimage.sobel(ndimage.gaussian_filter(y, 1.0), 1), ndimage.sobel(ndimage.gaussian_filter(y, 1.0), 0)
    jxx, jyy, jxy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    coh = float(np.hypot(jxx - jyy, 2 * jxy) / max(jxx + jyy, 1e-30))
    return {"spectrum_slope": slope, **bands, "orientation_coherence": coh}


def photo(out: Path, quick: bool, log=print) -> dict:
    from PIL import Image  # noqa: PLC0415

    rows = {}
    for name, (url, credit) in PHOTOS.items():
        try:
            p = _fetch(url, cache_dir() / "photos" / Path(url).name)
            im = Image.open(p).convert("RGB")
            im.thumbnail((768, 768))
            a = np.asarray(im, np.float64) / 255.0
            hh, ww = a.shape[:2]
            crop = a[hh // 4:3 * hh // 4, ww // 4:3 * ww // 4]  # the in-focus middle
            rows[name] = {"credit": credit, **texture_stats(_srgb_to_linear(crop))}
        except Exception as e:  # noqa: BLE001 - no network, no photo row
            rows[name] = {"credit": credit, "error": f"{type(e).__name__}: {e}"}
    for src in ("finger_skin/fair-orrun.npy", "finger_hair/orrun.npy"):
        f = out / src
        if f.exists():
            img = np.load(f)
            hh, ww = img.shape[:2]
            rows[f"orrun:{src}"] = texture_stats(img[hh // 4:3 * hh // 4, ww // 4:3 * ww // 4])
    log(f"photo stats: {json.dumps(rows)}")
    return rows


# -- helpers ------------------------------------------------------------------------------------------------------
def _lum(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, np.float64)
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def _srgb_to_linear(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _display(img: np.ndarray) -> np.ndarray:
    """Scene-linear -> display (AgX, the app's view transform), for the stills and the A/B pages."""
    from ..display import to_display  # noqa: PLC0415

    return np.clip(to_display(np.asarray(img, np.float32)), 0.0, 1.0)


def _flip_map(test: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """FLIP error map (LDR, on the display transform both images go through)."""
    from .field_reference import flip  # noqa: PLC0415

    _, err = flip(_display(ref), _display(test))
    return err


def _png(path: Path, img: np.ndarray) -> None:
    from PIL import Image  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.rint(np.asarray(img) * 255), 0, 255).astype(np.uint8)).save(path)


def _ab(out: Path, shot: str, ours: Path, ref: Path) -> None:
    """One blind A/B pair: ab/<shot>/orrun.png and ab/<shot>/reference.png (fr7_ab shuffles them)."""
    d = out / "ab" / shot
    d.mkdir(parents=True, exist_ok=True)
    if ours.exists() and ref.exists():
        shutil.copyfile(ours, d / "orrun.png")
        shutil.copyfile(ref, d / "reference.png")


# -- the gate -----------------------------------------------------------------------------------------------------
def gate(report: dict) -> list[str]:
    """What breaks the FR7 bars in a report (empty: pass). Missing parts break it: rc.1 needs every part green."""
    bad = []
    h = report.get("hero")
    if not isinstance(h, dict) or h.get("error"):
        bad.append(f"hero: {h.get('error') if isinstance(h, dict) else 'no result'}")
    else:
        for model, row in (h.get("props") or {}).items():
            if row.get("error"):
                bad.append(f"hero {model}: {row['error']}")
                continue
            for view, v in (row.get("views") or {}).items():
                for key in ("mean", "edges"):
                    f, n = v.get(f"flip_{key}"), v.get(f"noise_flip_{key}")
                    if f is None or n is None or f > n + HERO_FLIP_OVER_NOISE:
                        bad.append(f"hero {model} {view}: FLIP {key} {f} vs Cycles noise floor {n} "
                                   f"(+{HERO_FLIP_OVER_NOISE} allowed)")
                if not v.get("specks_pass", False):
                    bad.append(f"hero {model} {view}: {v.get('specks_per_1000_edge_px')} edge specks per 1000 px "
                               f"(Cycles {v.get('specks_reference_per_1000')})")
        sc = h.get("scene") or {}
        if sc.get("error"):
            bad.append(f"hero scene: {sc['error']}")
        elif sc.get("vram_gb") is None or sc["vram_gb"] > HERO_VRAM_GB:
            bad.append(f"hero scene: {sc.get('vram_gb')} GB of GPU memory (budget {HERO_VRAM_GB} GB: 8 GB spare on 24)")
    fs = report.get("finger_skin")
    if not isinstance(fs, dict) or not fs or fs.get("error"):
        bad.append(f"finger skin: {fs.get('error') if isinstance(fs, dict) else 'no result'}")
    else:
        for name, row in fs.items():
            for reg, v in (row.get("regions") or {}).items():
                if v["flip"] > SKIN_FLIP or v["de"] > SKIN_DE:
                    bad.append(f"finger skin {name} {reg}: FLIP {v['flip']:.4f} (<= {SKIN_FLIP}), dE {v['de']:.2f} "
                               f"(<= {SKIN_DE}) vs Mitsuba")
    fh = report.get("finger_hair")
    if not isinstance(fh, dict) or fh.get("error"):
        bad.append(f"finger hair: {fh.get('error') if isinstance(fh, dict) else 'no result'}")
    else:
        f, n = fh.get("flip_hair"), fh.get("noise_flip_hair")
        if f is None or n is None or f > n + HAIR_FLIP_OVER_NOISE:
            bad.append(f"finger hair: FLIP over the hairs {f} vs Cycles noise floor {n} (+{HAIR_FLIP_OVER_NOISE})")
        if fh.get("renderer") != "film":
            bad.append("finger hair: film mode can't render strands yet (checked on the FR1 core)")
    return bad


PARTS = ("hero", "finger_skin", "finger_hair", "photo")


def _settings(quick: bool):
    return (48, 4, 16) if quick else (512, 256, 1024)


def run_part(out: Path, part: str, quick: bool, log=print):
    """One part in this process. ``hero:<model>`` is one prop's row, ``hero:scene`` the side-by-side scene."""
    res, spp, ref_spp = _settings(quick)
    if part.startswith("hero:"):
        what = part.split(":", 1)[1]
        if what == "scene":
            return hero_scene(res, 4 if quick else 16, quick, log)
        return hero(out, res, spp, ref_spp, quick, log, models=[what], scene=False)["props"][what]
    if part == "hero":
        return hero(out, res, spp, ref_spp, quick, log)
    if part == "finger_skin":
        return finger_skin(out, res, spp, ref_spp * 4, quick, log)
    if part == "finger_hair":
        return finger_hair(out, res, spp, ref_spp, quick, log)
    if part == "photo":
        return photo(out, quick, log)
    raise ValueError(f"unknown part {part}")


def _budget(part: str) -> int:
    key = "hero_scene" if part == "hero:scene" else "hero_prop" if part.startswith("hero:") else part
    return int(os.environ.get(f"FR7_BUDGET_{key.upper()}", BUDGET_S[key]))


def run_child(out: Path, part: str, quick: bool, budget: float, log=print) -> dict:
    """``part`` in a child process, killed after ``budget`` seconds; the child dumps every thread's stack 30 s
    before that, so a timed-out row says where it was."""
    cmd = [sys.executable, "-u", "-m", "orrunrender.bench.fr7", str(out), "--parts", part, "--child", str(budget)]
    if quick:
        cmd.append("--quick")
    res_file = out / "parts" / (part.replace(":", "-") + ".json")
    res_file.unlink(missing_ok=True)
    tail: list[str] = []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def pump():
        for line in p.stdout:
            line = line.rstrip()
            log(line)
            tail.append(line)
            del tail[:-40]

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    try:
        p.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        th.join(5)
        return {"error": f"timeout: over its {budget:.0f} s budget", "tail": tail[-25:]}
    th.join(5)
    if res_file.exists():
        return json.loads(res_file.read_text())
    return {"error": f"child exited {p.returncode} without a result", "tail": tail[-25:]}


def run(out: Path, parts=PARTS, quick: bool = False, log=print, isolate: bool | None = None) -> dict:
    """Every part, each one's row in ``report.json`` as soon as it ends. ``isolate`` (default: off for ``quick``)
    runs each part, and each hero prop, in its own process under its time budget (:data:`BUDGET_S`)."""
    out.mkdir(parents=True, exist_ok=True)
    isolate = (not quick) if isolate is None else isolate
    report: dict = {"quick": quick}

    def one(part):
        t0 = time.perf_counter()
        if isolate:
            row = run_child(out, part, quick, _budget(part), log)
        else:
            try:
                row = run_part(out, part, quick, log)
            except Exception as e:  # noqa: BLE001 - a part's failure is its row
                import traceback  # noqa: PLC0415

                traceback.print_exc()
                row = {"error": f"{type(e).__name__}: {e}"}
        log(f"-- fr7 {part} done in {time.perf_counter() - t0:.0f} s")
        return row

    def save():
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))

    for part in parts:
        if part == "hero" and isolate:
            report["hero"] = {"props": {}, "scene": None}
            for model in hero_models(quick):
                report["hero"]["props"][model] = one(f"hero:{model}")
                save()
            report["hero"]["scene"] = one("hero:scene")
        else:
            report[part] = one(part)
        save()
    report["gate"] = gate(report)
    save()
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunrender.bench.fr7", description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--quick", action="store_true", help="tiny frames, few samples: a smoke test")
    ap.add_argument("--child", type=float, default=None, help=argparse.SUPPRESS)  # internal: one part, budget s
    ap.add_argument("--isolate", action="store_true", help="each part in its own process under its time budget")
    a = ap.parse_args(argv)
    if a.child is not None:
        import faulthandler  # noqa: PLC0415

        faulthandler.dump_traceback_later(max(1.0, a.child - 30), exit=False)
        row = run_part(a.out, a.parts, a.quick)
        dst = a.out / "parts" / (a.parts.replace(":", "-") + ".json")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(row, indent=1, default=str))
        return 0
    rep = run(a.out, a.parts.split(","), a.quick, isolate=True if a.isolate else None)
    print("FR7_JSON " + json.dumps({k: v for k, v in rep.items() if k != "photo"}, default=str), flush=True)
    for line in rep["gate"]:
        print("FR7 FAIL:", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
