"""Real head skin check (docs/plans/real-head-check.md): a real scanned head through the field import, with our
biophysical skin, in film mode. A feasibility look for the judges; no gate.

Asset: "Lee Perry-Smith" head scan by Infinite-Realities (https://www.ir-ltd.net), CC BY 3.0, as shipped in
three.js (examples/models/gltf/LeePerrySmith; files checked by sha256 below). 1024 px colour and tangent normal
maps, no eyes or hair, front of the head only.

Two skins, same light and cameras:
- ``bio``: layered biophysical skin, melanin / eumelanin / blood fitted per surface sample to the scan's colour map
  (``splatchar.family.skin_optics`` Lab, lightness weighted down: the map holds some baked shading), written as
  ``skin_epi`` / ``skin_derm`` f16 tiles; no colour tiles.
- ``scan``: the scan's colour tiles as albedo with a random-walk subsurface (skin radii), the texture-artist way.

Run by slang-render.yml (cmd=this file, gpu=any, checkout_ref=this branch). Writes slang-out/<view>_<skin>[_den].png
and prints each PNG into the log as base64 between PICTURE-BEGIN/END lines. Args (optional): px spp.
HEAD_ONLY=view_skin,... limits the shots. HEAD_LOCAL=1: no installs, local quick test (lavapipe).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(os.environ.get("HEAD_OUT", ROOT / "slang-out"))
BASE = "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/LeePerrySmith/"
FILES = {
    "LeePerrySmith.glb": "402b8a8ac9f03232e6d64b5962929703a069daf99d3c49ac8eb0e48bedc9c576",
    "Map-COL.jpg": "e976d73b31407f8d0967412bf468019ed26a5d5a32cf5811aabff7e816458a65",
    "Infinite-Level_02_Tangent_SmoothUV.jpg": "36925e51ad9b324b94e8faf4692da1b4132809f2762bb8d5bd549ffd215d4ca6",
}
# reference photos of real faces (Wikimedia Commons; licence, author), fetched as 1600 px thumbnails for the judges
REFS = {
    "ref_face34": ("c/c6/Marcelo_Calero_%287187_%2827009773380%29.jpg", "CC BY 2.0, Ministerio da Cultura (Brazil)"),
    "ref_front": ("4/4b/Sven.Littkowski.2011.JPG", "CC BY-SA 3.0, Sven Littkowski"),
    "ref_profile": ("d/dc/Gay_Pride_New_York_2007_-_SML_%28693685068%29.jpg", "CC BY-SA 2.0, See-ming Lee"),
    "ref_closeup": ("5/55/Sirio_Berati_Zoom.jpg", "CC BY 4.0, Olivier Clertant"),
    "ref_eye": (
        "d/d7/U_S_B-52%2C_F-15Es_conduct_patrols_in_support_of_OIR_%288804423%29.jpg",
        "Public domain, U.S. Air Force photo",
    ),
}
ASSET = os.environ.get("HEAD_ASSET", "lee")  # lee | marcus | scanstore | refs
# metres per scan unit. Lee: chin to crown 4.6 units ~ 23 cm (the scan is a bust: head, neck, shoulders). Marcus: m
UNIT_M = 0.05 if ASSET == "lee" else 1.0
# scan files live outside slang-out, which the workflow uploads: the scans are not ours to redistribute
WORK = Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir())) / "head_scan"
MARCUS_ZIP = "https://www.digitalrealitylab.com/wp-content/uploads/SampleScans/Marcus_PBR_Sample_01.zip"
CHUNK = int(os.environ.get("HEAD_CHUNK", "4"))
LIGHT = float(os.environ.get("HEAD_LIGHT", "1"))  # lamp power multiplier
# imported field stores kept between runs (the CPU import takes 10-20 min a scan); HEAD_CACHE="" turns it off
CACHE = os.environ.get("HEAD_CACHE", str(Path.home() / ".orrun-head-cache"))
CACHE_V = 3  # bump when the import (head_store) changes


def import_hash() -> str:
    """A short hash of the code and constants that make a cached store (mesh smoothing, fit, tiles): a change to any
    of them misses the cache instead of reusing a stale store (CACHE_V alone was missed once)."""
    import inspect

    names = ("head_store", "skin_grid", "skin_fit", "_main_patches", "_hair_patches", "roughness_values", "smooth_part",
             "loop_subdivide", "vertex_normals", "_weld", "mean_edge", "srgb_to_lab", "_lin", "_hood")
    src = "".join(inspect.getsource(globals()[n]) for n in names)
    src += repr((HAIR_SRGB, HAIR_COST, HAIR_FIT_DE, HAIR_HOOD, HAIR_LEAST_CM2, HAIR_MIN_COV, EPI_W, SMOOTH_MM, BLOOD_W, MOUTH_AT, MOUTH_R, UNIT_M))
    return hashlib.sha256(src.encode()).hexdigest()[:10]


def _hood(pts, v, size: float):
    """Mean of ``v`` over the ``size`` cube cell each point falls in."""
    import numpy as np

    _u, c = np.unique(np.floor(pts / size).astype(np.int64), axis=0, return_inverse=True)
    c = c.ravel()
    return (np.bincount(c, weights=v) / np.bincount(c))[c]


def _main_patches(pts, mask, size: float = 2e-3, keep: float = 0.3, most_cm2: float = 16.0, least_cm2: float = 0.0):
    """``mask`` kept only in its biggest connected patches (``size`` cells where most samples are masked, joined
    across a one-cell gap; patches with at least ``keep`` of the biggest one's cells and at most ``most_cm2`` of
    surface: both lips together are ~8 cm^2, a patch over a whole cheek or face is not lips)."""
    import numpy as np
    from scipy import ndimage

    if not mask.any():
        return mask
    ijk = np.floor(pts / size).astype(np.int64)
    lo = ijk.min(0)
    ijk -= lo
    grid = np.zeros(ijk.max(0) + 1, np.float32)
    cnt = np.zeros_like(grid)
    np.add.at(grid, tuple(ijk.T), mask.astype(np.float32))
    np.add.at(cnt, tuple(ijk.T), 1.0)
    on = grid >= 0.5 * np.maximum(cnt, 1.0)
    st = np.ones((3, 3, 3), bool)
    lab, n = ndimage.label(ndimage.binary_dilation(on, st), st)
    lab[~on] = 0
    if n == 0:
        return np.zeros_like(mask)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    most = most_cm2 * 1e-4 / size**2  # a surface crosses ~1 cell per size^2 of area
    ok = (sizes <= most) & (sizes >= least_cm2 * 1e-4 / size**2)
    ok[0] = False
    if not ok.any():
        return np.zeros_like(mask)
    big = ok & (sizes >= keep * sizes[ok].max())
    return mask & big[lab[tuple(ijk.T)]]


def _hair_patches(pts, cov, size: float = 2e-3):
    """Samples with hair cover that lie in real hair patches (see skin_fit)."""
    import numpy as np
    from scipy import ndimage

    mask = cov > 0.0
    if not mask.any():
        return mask
    ijk = np.floor(pts[mask] / size).astype(np.int64)
    ijk -= ijk.min(0)
    on = np.zeros(ijk.max(0) + 1, bool)
    on[tuple(ijk.T)] = True
    st = np.ones((3, 3, 3), bool)
    lab, n = ndimage.label(ndimage.binary_dilation(on, st), st)
    lab = lab[tuple(ijk.T)]
    cells = np.bincount(lab[np.unique(np.ravel_multi_index(ijk.T, on.shape), return_index=True)[1]], minlength=n + 1)
    dense = np.bincount(lab, weights=(cov[mask] >= HAIR_MIN_COV).astype(np.float64), minlength=n + 1)
    total = np.maximum(np.bincount(lab, minlength=n + 1), 1)
    ok = (cells >= HAIR_LEAST_CM2 * 1e-4 / size**2) & (dense >= 0.1 * total)
    out = np.zeros_like(mask)
    out[mask] = ok[lab]
    return out


def cached_store(key: str, build, tmp: Path):
    """The render-side store for ``key``: opened from the cache when a finished copy is there, else built, saved
    there (tmp when the cache is off) and opened."""
    from orrunrender import field_store
    from orrunrender.bench import c2_recipe as C2

    import numpy as np

    d = Path(CACHE) / f"v{CACHE_V}-{key}-{import_hash()}" if CACHE else tmp / key
    if CACHE and (d / ".done").is_file():
        print("cached field", d, flush=True)
        bs = field_store.open_store(d).bricks
    else:
        shutil.rmtree(d, ignore_errors=True)
        st = build()
        bs = C2.to_render(st, d)
        hc = getattr(st, "hair_cov", None)
        if hc is not None:  # hair roots (store points, coverage, area a sample), kept beside the store
            np.savez(d / "hair_cov.npz", p=hc[0], c=hc[1], mean=hc[2])
        (d / ".done").write_text("ok")
    if (d / "hair_cov.npz").is_file():
        z = np.load(d / "hair_cov.npz")
        bs.hair_cov = (z["p"], z["c"], float(z["mean"]))
    return bs


def install_extras() -> None:
    import importlib.util

    need = [p for m, p in (("scipy", "scipy"), ("PIL", "pillow")) if importlib.util.find_spec(m) is None]
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "orrunfx.components.cli", "install", "oidn"], env=env, check=False)
    print("oidn install exit", r.returncode, flush=True)
    # the Rust field core (all cores): without it the scan import falls back to the numpy twins, ~100x slower here
    # (3D Scan Store head 265 s -> 3 s). The render job doesn't install it, so build it when cargo is there.
    if importlib.util.find_spec("orrunfx_core") is None:
        cargo = shutil.which("cargo") or str(
            Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
        )
        if Path(cargo).is_file():
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "maturin"], check=False)
            env2 = {**os.environ, "PATH": str(Path(cargo).parent) + os.pathsep + os.environ.get("PATH", "")}
            wd = WORK / "wheels"
            r = subprocess.run(
                [sys.executable, "-m", "maturin", "build", "--release", "-q", "-o", str(wd)],
                cwd=ROOT / "native" / "orrunfx-core",
                env=env2,
                check=False,
            )
            whl = sorted(wd.glob("orrunfx_core-*.whl")) if r.returncode == 0 else []
            if whl:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(whl[-1])], check=False)
        importlib.invalidate_caches()
    print(
        "rust field core:",
        "yes" if importlib.util.find_spec("orrunfx_core") else "NO (numpy fallback, slow)",
        flush=True,
    )


def fetch(dst: Path) -> Path:
    """The scan's files, checked, and a .gltf that puts the colour and normal maps on the glb's mesh."""
    dst.mkdir(parents=True, exist_ok=True)
    for name, sha in FILES.items():
        p = dst / name
        if not p.exists():
            p.write_bytes(urllib.request.urlopen(BASE + name, timeout=120).read())
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{name}: sha256 mismatch")
    b = (dst / "LeePerrySmith.glb").read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    g = json.loads(b[20 : 20 + n])
    o = 20 + n
    m = struct.unpack("<I", b[o : o + 4])[0]
    import numpy as np

    data = bytearray(b[o + 8 : o + 8 + m])
    # three.js's copy stores V flipped for glTF (its loader flips textures): flip it back, or the beard lands on the
    # eyes and the eyebrows on the neck (owner 2026-12-18; checked by a UV raster against the colour map)
    acc = g["accessors"][g["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]]
    bv = g["bufferViews"][acc["bufferView"]]
    a0 = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    uv = np.frombuffer(bytes(data[a0 : a0 + 8 * acc["count"]]), np.float32).reshape(-1, 2).copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    data[a0 : a0 + 8 * acc["count"]] = uv.tobytes()
    acc.pop("min", None)
    acc.pop("max", None)
    (dst / "lee.bin").write_bytes(bytes(data))
    g["buffers"] = [{"uri": "lee.bin", "byteLength": m}]
    g["images"] = [{"uri": "Map-COL.jpg"}, {"uri": "Infinite-Level_02_Tangent_SmoothUV.jpg"}]
    g["textures"] = [{"source": 0}, {"source": 1}]
    g["materials"] = [
        {
            "name": "skin",
            "normalTexture": {"index": 1},
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.5},
        }
    ]
    g["nodes"] = [nd for nd in g["nodes"] if "mesh" in nd]
    g["scenes"] = [{"nodes": [0]}]
    g["scene"] = 0
    (dst / "lee.gltf").write_text(json.dumps(g))
    return dst / "lee.gltf"


def fetch_refs() -> None:
    """The reference photos into slang-out (best effort: Commons rate-limits; a missing one is logged)."""
    from PIL import Image

    for name, (path, lic) in REFS.items():
        base = path.rsplit("/", 1)[1]
        url = f"https://upload.wikimedia.org/wikipedia/commons/thumb/{path}/1280px-{base}"  # a standard thumb size
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "OrrunFX-look-check/0.1 (skin render test)"})
            p = OUT / f"{name}.jpg"
            p.write_bytes(urllib.request.urlopen(req, timeout=120).read())
            im = Image.open(p).convert("RGB")
            im.thumbnail((1024, 1024))
            im.save(OUT / f"{name}.png")
            print(name, lic, im.size, flush=True)
            _log_picture(name)
        except Exception as e:  # noqa: BLE001
            print("reference", name, "failed:", type(e).__name__, e, flush=True)
        time.sleep(3)


def fetch_marcus(dst: Path) -> Path:
    """The Marcus sample (owner's copy in HEAD_MARCUS_DIR, else downloaded): OBJ/ and Textures/m_*.jpg in ``dst``."""
    import zipfile

    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    own = Path(os.environ.get("HEAD_MARCUS_DIR", "C:/Users/torae/Cgen/head-scans/marcus"))  # Obelisk: owner's copy
    if (own / "Textures" / "m_diffuse.jpg").is_file():
        return own
    if not os.environ.get("HEAD_MARCUS_DOWNLOAD"):  # owner 2026-12-18: use their copy, don't fetch past the form
        raise SystemExit(f"no Marcus copy at {own} (HEAD_MARCUS_DOWNLOAD=1 fetches the zip)")
    dst.mkdir(parents=True, exist_ok=True)
    z = dst / "marcus.zip"
    if not z.exists():
        req = urllib.request.Request(MARCUS_ZIP, headers={"User-Agent": "Mozilla/5.0 (OrrunFX render test)"})
        with urllib.request.urlopen(req, timeout=600) as r, open(z, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 22)
    with zipfile.ZipFile(z) as zf:
        zf.extract("OBJ/Marcus_PBR_Sample_01.obj", dst)
        for k in ("diffuse", "normal"):
            zf.extract(f"Textures/Marcus_38_{k}.png", dst)
            Image.open(dst / "Textures" / f"Marcus_38_{k}.png").convert("RGB").save(
                dst / "Textures" / f"m_{k}.jpg", quality=95, subsampling=0
            )
    print("marcus sample ready", flush=True)
    return dst


def marcus_gltf(src: Path, dst: Path) -> Path:
    """Digital Reality Lab "Head PBR Scan Sample" (Marcus; free for personal and commercial use, credit "3D scan by
    Digital Reality Lab", www.digitalrealitylab.com): its OBJ head (subd 2, cm, Y up; eyebrow and lash cards left
    out) and 8k diffuse + tangent normal maps (re-saved as JPEG q95) as a .gltf. ``src`` holds OBJ/ and Textures/."""
    import numpy as np

    dst.mkdir(parents=True, exist_ok=True)
    V, VT, VN, F, HF = [], [], [], [], []
    grp = None
    with open(src / "OBJ" / "Marcus_PBR_Sample_01.obj") as fh:
        for line in fh:
            k = line[:2]
            if k == "v ":
                V.append(line.split()[1:4])
            elif k == "vt":
                VT.append(line.split()[1:3])
            elif k == "vn":
                VN.append(line.split()[1:4])
            elif k == "g ":
                grp = line.split()[1]
            elif k == "f " and grp and grp.startswith("Marcus"):
                c = [tuple(int(x) - 1 for x in w.split("/")) for w in line.split()[1:]]
                F.extend([(c[0], c[i], c[i + 1]) for i in range(1, len(c) - 1)])
            elif k == "f " and grp and grp.startswith(("Eyebrows", "Eyelashes")):  # hair cards: v//vn, no UVs
                c = [int(w.split("/")[0]) - 1 for w in line.split()[1:]]
                HF.extend([(c[0], c[i], c[i + 1]) for i in range(1, len(c) - 1)])
    V = np.asarray(V, np.float32) * 0.01  # cm -> m
    hf = np.asarray(HF, np.int64).reshape(-1, 3)
    used, hinv = np.unique(hf, return_inverse=True)
    np.savez(dst / "hair.npz", v=V[used], t=hinv.reshape(-1, 3))  # brows + lashes, metres, Y up
    VT = np.asarray(VT, np.float32)
    VN = np.asarray(VN, np.float32)
    corners = np.asarray(F, np.int64).reshape(-1, 3)
    key, inv = np.unique(corners, axis=0, return_inverse=True)
    pos, uv, nrm = V[key[:, 0]], VT[key[:, 1]], VN[key[:, 2]]
    uv = uv.astype(np.float32)  # this OBJ's V already runs top-down (checked against the maps: eyes on the eyes)
    idx = inv.reshape(-1).astype(np.uint32)
    blobs = [idx.tobytes(), pos.tobytes(), nrm.astype(np.float32).tobytes(), uv.tobytes()]
    offs = np.cumsum([0] + [len(b) for b in blobs])
    (dst / "marcus.bin").write_bytes(b"".join(blobs))
    for name in ("m_diffuse.jpg", "m_normal.jpg"):
        if not (dst / name).exists():
            shutil.copy(src / "Textures" / name, dst / name)
    g = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Marcus"}],
        "buffers": [{"uri": "marcus.bin", "byteLength": int(offs[-1])}],
        "bufferViews": [{"buffer": 0, "byteOffset": int(offs[i]), "byteLength": len(b)} for i, b in enumerate(blobs)],
        "accessors": [
            {"bufferView": 0, "componentType": 5125, "count": int(len(idx)), "type": "SCALAR"},
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": pos.min(0).tolist(),
                "max": pos.max(0).tolist(),
            },
            {"bufferView": 2, "componentType": 5126, "count": int(len(pos)), "type": "VEC3"},
            {"bufferView": 3, "componentType": 5126, "count": int(len(pos)), "type": "VEC2"},
        ],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 1, "NORMAL": 2, "TEXCOORD_0": 3}, "indices": 0, "material": 0}]}
        ],
        "images": [{"uri": "m_diffuse.jpg"}, {"uri": "m_normal.jpg"}],
        "textures": [{"source": 0}, {"source": 1}],
        "materials": [
            {
                "name": "skin",
                "normalTexture": {"index": 1},
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.5,
                },
            }
        ],
    }
    (dst / "marcus.gltf").write_text(json.dumps(g))
    return dst / "marcus.gltf"


def _read_obj(path: Path):
    """An OBJ's positions, UVs and (v, vt) triangle corners (vt -1 where the file has none)."""
    import numpy as np

    V, VT, F = [], [], []
    with open(path) as fh:
        for line in fh:
            k = line[:2]
            if k == "v ":
                V.append(line.split()[1:4])
            elif k == "vt":
                VT.append(line.split()[1:3])
            elif k == "f ":
                c = []
                for w in line.split()[1:]:
                    a = w.split("/")
                    c.append((int(a[0]) - 1, int(a[1]) - 1 if len(a) > 1 and a[1] else -1))
                F.extend([(c[0], c[i], c[i + 1]) for i in range(1, len(c) - 1)])
    return (
        np.asarray(V, np.float32),
        np.asarray(VT, np.float32).reshape(-1, 2),
        np.asarray(F, np.int64).reshape(-1, 3, 2),
    )


def _write_gltf(dst: Path, stem: str, pos, uv, idx, diffuse: Path, normal: Path) -> Path:
    """One textured triangle mesh (no normals: the importer makes them) as ``stem``.gltf with its two maps."""
    import numpy as np

    pos, uv, idx = np.asarray(pos, np.float32), np.asarray(uv, np.float32), np.asarray(idx, np.uint32).reshape(-1)
    blobs = [idx.tobytes(), pos.tobytes(), uv.tobytes()]
    offs = np.cumsum([0] + [len(b) for b in blobs])
    (dst / f"{stem}.bin").write_bytes(b"".join(blobs))
    for src in (diffuse, normal):
        if not (dst / src.name).exists():
            shutil.copy(src, dst / src.name)
    g = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": stem}],
        "buffers": [{"uri": f"{stem}.bin", "byteLength": int(offs[-1])}],
        "bufferViews": [{"buffer": 0, "byteOffset": int(offs[i]), "byteLength": len(b)} for i, b in enumerate(blobs)],
        "accessors": [
            {"bufferView": 0, "componentType": 5125, "count": int(len(idx)), "type": "SCALAR"},
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(len(pos)),
                "type": "VEC3",
                "min": pos.min(0).tolist(),
                "max": pos.max(0).tolist(),
            },
            {"bufferView": 2, "componentType": 5126, "count": int(len(pos)), "type": "VEC2"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 1, "TEXCOORD_0": 2}, "indices": 0, "material": 0}]}],
        "images": [{"uri": diffuse.name}, {"uri": normal.name}],
        "textures": [{"source": 0}, {"source": 1}],
        "materials": [
            {
                "name": stem,
                "normalTexture": {"index": 1},
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.5,
                },
            }
        ],
    }
    (dst / f"{stem}.gltf").write_text(json.dumps(g))
    return dst / f"{stem}.gltf"


def scanstore_gltf(src: Path, dst: Path) -> Path:
    """3D Scan Store "Free Head" (owner's download; free, credit in the owner's notes): ZBrush OBJs in metres, Y up,
    face toward +Z. Head (8k albedo + tangent normal) -> head.gltf; both eyeballs (4k maps) -> eyes.gltf; brows and
    lashes (no UVs) -> hair.npz; corneal lenses and the wet eye layer -> glass.npz. OBJ V runs bottom-up, glTF V
    top-down: flipped (checked by painting the maps from the UVs: brows over the eyes; HEAD_FLIP_V=0 turns it off)."""
    import numpy as np

    dst.mkdir(parents=True, exist_ok=True)
    flip = os.environ.get("HEAD_FLIP_V", "1") == "1"
    obj, tex = src / "OBJ", src / "Textures" / "JPG"

    def textured(names, stem, diffuse, normal):
        P, U, I, off = [], [], [], 0
        for n in names:
            V, VT, F = _read_obj(obj / n)
            c = F.reshape(-1, 2)
            key, inv = np.unique(c, axis=0, return_inverse=True)
            uv = VT[key[:, 1]].copy()
            if flip:
                uv[:, 1] = 1.0 - uv[:, 1]
            P.append(V[key[:, 0]])
            U.append(uv)
            I.append(inv.reshape(-1) + off)
            off += len(key)
        return _write_gltf(dst, stem, np.concatenate(P), np.concatenate(U), np.concatenate(I), diffuse, normal)

    def plain(names):
        P, T, off = [], [], 0
        for n in names:
            V, _, F = _read_obj(obj / n)
            f = F[:, :, 0]
            used, inv = np.unique(f, return_inverse=True)
            P.append(V[used])
            T.append(inv.reshape(-1, 3) + off)
            off += len(used)
        return np.concatenate(P), np.concatenate(T)

    head = textured(["Head.obj"], "head", tex / "Face" / "Face_Albedo.jpg", tex / "Face" / "Face_Normal.jpg")
    textured(
        ["Realtime Eyeball Left.obj", "Realtime Eyeball Right.obj"],
        "eyes",
        tex / "Eyes" / "Eyes_Balls_Diffuse.jpg",
        tex / "Eyes" / "Eyes_Balls_Normals.jpg",
    )
    v, t = plain(["Brows.obj", "Lashes.obj"])
    np.savez(dst / "hair.npz", v=v, t=t)
    v, t = plain(["Lens Left.obj", "Lens Right.obj", "Eye Wet.obj"])
    np.savez(dst / "glass.npz", v=v, t=t)
    return head


HAIR_SRGB = (30.0, 25.0, 25.0)  # dark hair (brows, beard) as seen in a scan's colour map
HAIR_COST = 2.0  # dE a unit of hair coverage must save before a texel counts as part hair
HAIR_HOOD = 0.1  # mean hair cover a 1.5 mm patch needs before its samples count as hair
HAIR_MIN_COV = 0.25  # least hair cover a sample keeps
HAIR_LEAST_CM2 = 1.0  # smallest connected hair patch (a brow is ~3 cm^2)
HAIR_FIT_DE = 2.5  # the skin left under hair must fit the skin model this well
MOUTH_AT = (0.0, 0.012, -0.033)  # stomion from the nose tip (m; Z up, face toward -Y): adult faces ~3.5 cm below
MOUTH_R = (0.032, 0.03, 0.017)  # semi-axes of the lip ellipsoid (m): both lips and their corners
SMOOTH_MM = 2.0  # blood and epidermis thickness are pulled toward their means over this size
BLOOD_W = 4.0  # dE per e-fold of blood away from its local mean
EPI_W = 6.0  # dE per e-fold of epidermis thickness away from the default (lips need a thin one; skin rarely does)


def skin_grid():
    """Skin values (n, 6) and their fit features (n, 4): Lab plus EPI_W * ln(epidermis / default), so thickness
    away from the default costs like colour error. Melanin, eumelanin share, blood (up to lip levels), oxygenation,
    epidermis thickness (lips 0.01-0.03 mm) and dermis scatter."""
    import numpy as np
    from splatchar.family import skin_optics as SO

    d = SO.Skin()
    axes = (
        np.geomspace(0.005, 0.35, 30),
        np.linspace(0.0, 1.0, 6),
        np.geomspace(0.002, 0.6, 40),
        np.array([0.6, 0.75, 0.9, 1.0]),
        np.array([0.012, 0.025, d.epidermis_mm, 0.1]),
        np.array([0.7, 1.0, 1.4, 1.9]),
    )
    P = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], 1)
    lab = np.concatenate([SO.lab(P[i : i + 4000]) for i in range(0, len(P), 4000)])
    return P, np.c_[lab, EPI_W * np.log(P[:, 4] / d.epidermis_mm)]


def srgb_to_lab(rgb255):
    import numpy as np
    from splatchar.family import skin_optics as SO

    lin = _lin(rgb255)
    M709 = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    return SO.xyz_to_lab(lin @ M709.T)  # D65 white maps to the model's white (Y = 1)


def _lin(rgb255):
    import numpy as np

    c = np.clip(np.asarray(rgb255, np.float64)[:, :3] / 255.0, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def skin_fit(rgb255, log=print, grid=None, pts=None, mouth=None):
    """Per-sample skin values (m, 6) and hair coverage (m,) for scan colours (sRGB 0..255). Each colour is split
    into skin and dark hair, ``c = (1 - a) skin + a hair`` in linear light (brows, beard shadow and stubble lie
    outside the skin model's colours, and forcing them into skin turns them muddy olive): for each coverage ``a``
    the rest is fitted to the layered skin model in Lab (full lightness weight: pores, freckles and stubble are
    lightness detail), and the ``a`` with the least ``dE + HAIR_COST * a`` wins. All six skin values are fitted;
    the epidermis is kept near its default by EPI_W, so only lips (outside the colours of default-thickness skin)
    get a thin one."""
    import numpy as np
    from scipy.spatial import cKDTree
    from splatchar.family import skin_optics as SO

    P, feat = grid if grid is not None else skin_grid()
    tree = cKDTree(feat)
    T = _lin(rgb255)
    H = _lin(np.array([HAIR_SRGB]))[0]
    M709 = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    best = np.full(len(T), np.inf)
    cov = np.zeros(len(T))
    pick = np.zeros(len(T), np.int64)
    d0 = None
    for a in np.linspace(0.0, 0.8, 9):
        S = (T - a * H) / (1.0 - a)
        ok = (S >= 0.0).all(1)
        q = np.c_[SO.xyz_to_lab(np.clip(S, 0.0, 1.0) @ M709.T), np.zeros(len(S))]
        dist, k = tree.query(q, workers=-1)
        if d0 is None:
            d0 = dist
        # hair only where the rest is then good skin: a spot no coverage explains (eyelid red, specks) stays skin
        ok &= (a == 0.0) | (dist < HAIR_FIT_DE)
        cost = np.where(ok, dist + HAIR_COST * a, np.inf)
        b = cost < best
        best[b], cov[b], pick[b] = cost[b], a, k[b]
    res = best - HAIR_COST * cov
    n_bad = 0
    if pts is not None:
        # texels neither skin nor skin + hair fit (dense brow centres, specks): the skin there is the nearest well
        # fitted skin, and what is darker than that skin is hair (coverage from linear luminance)
        pp = np.asarray(pts, np.float64)
        bad = res > HAIR_FIT_DE + 0.5
        good = np.nonzero(~bad)[0]
        if bad.any() and len(good):
            bi = np.nonzero(bad)[0]
            _d, j = cKDTree(pp[good]).query(pp[bi], workers=-1)
            nb = pick[good[j]]
            sk = T[good[j]]  # the neighbour's own scan colour stands for the skin under the hair
            y_skin, y, y_h = sk @ M709[1], T[bi] @ M709[1], H @ M709[1]
            a = np.clip((y_skin - y) / np.maximum(y_skin - y_h, 1e-6), 0.0, 0.8)
            # only hair-dark spots whose colour that skin + hair explains (a brow texel is ~0.2 of its skin's
            # luminance); eye shadow, dark circles and red lips are darker but not hair-coloured: they stay skin
            mix = (1.0 - a)[:, None] * sk + a[:, None] * H
            lab = lambda c: SO.xyz_to_lab(np.clip(c, 0.0, 1.0) @ M709.T)
            de = np.linalg.norm(lab(mix) - lab(T[bi]), axis=1)
            dark = (y < 0.5 * y_skin) & (de < HAIR_FIT_DE * 3.0)
            bi, nb, a = bi[dark], nb[dark], a[dark]
            n_bad = len(bi)
            pick[bi] = nb
            cov[bi] = a
            res[bi] = 0.0
        # lone hair texels (dark pores, shading on darker skin) are skin: hair needs a hairy 1.5 mm patch
        lone = (cov > 0.0) & (_hood(pp, cov, 1.5e-3) < HAIR_HOOD)
        cov[lone] = 0.0
        # hair only in connected patches of HAIR_LEAST_CM2 or more where at least a tenth of the samples have
        # HAIR_MIN_COV: a few dark specks on a shaved scalp are marks in the scan, and faint cover is the cheapest way
        # to nudge an out-of-gamut colour (Lee's scalp: 5 cm^2 patches all at 0.2; brows and beard reach 0.4-0.8)
        specks = (cov > 0.0) & ~_hair_patches(pp, cov)
        cov[specks] = 0.0
        lone |= specks
        # a thin epidermis only in the lips: the biggest patch (or two) where most samples want one; red cheek and
        # nose spots that also pick it render as blotches, so they refit at the default thickness
        thin = P[pick, 4] < 0.03
        if mouth is not None:  # the lips: thin samples inside the ellipsoid around the mouth (see mouth_centre)
            dm = (pp - mouth) / np.array([MOUTH_R[0], MOUTH_R[1], MOUTH_R[2]])
            lip = thin & ((dm**2).sum(1) < 1.0)
        else:
            lip = _main_patches(pp, thin)
        refit = thin & ~lip
        lone |= refit
        if lone.any():
            d_ = SO.Skin()
            sub = np.nonzero(P[:, 4] == d_.epidermis_mm)[0]
            S = (T[lone] - cov[lone, None] * H) / (1.0 - cov[lone, None])
            q = SO.xyz_to_lab(np.clip(S, 0.0, 1.0) @ M709.T)
            _d, k = cKDTree(feat[sub, :3]).query(q, workers=-1)
            pick[lone] = sub[k]
        # blood and epidermis change over millimetres in real skin, but a colour the model can't quite make has
        # near-equal fits far apart in blood/thickness, and neighbours jump between them (red blotches): refit
        # every sample with its blood and thickness pulled toward their 2 mm local means; melanin stays free
        lb, le = np.log(P[pick, 2]), np.log(P[pick, 4] / SO.Skin().epidermis_mm)
        ofs = np.full(3, SMOOTH_MM * 5e-4)
        lb_s = 0.5 * (_hood(pp, lb, SMOOTH_MM * 1e-3) + _hood(pp + ofs, lb, SMOOTH_MM * 1e-3))
        # a flush is wide: blood more than 0.4 (e-fold, +-50%) off its 1 cm mean is a patch, not a flush (Marcus's
        # forehead blob), so it is pulled back to that bound; the fit still sees the scan colour
        lb_c = _hood(pp, lb, 1e-2)
        lb_s = np.clip(lb_s, lb_c - 0.4, lb_c + 0.4)
        le_s = 0.5 * (_hood(pp, le, SMOOTH_MM * 1e-3) + _hood(pp + ofs, le, SMOOTH_MM * 1e-3))
        S = (T - cov[:, None] * H) / (1.0 - cov[:, None])
        q = np.c_[SO.xyz_to_lab(np.clip(S, 0.0, 1.0) @ M709.T), EPI_W * le_s, BLOOD_W * lb_s]
        # outside the lips the refit may only pick the default thickness (else it brings the blotches back)
        f5 = np.c_[feat[:, :4], BLOOD_W * np.log(P[:, 2])]
        pick = pick.copy()
        if lip.any():
            _d, pick[lip] = cKDTree(f5).query(q[lip], workers=-1)
        sub = np.nonzero(P[:, 4] == SO.Skin().epidermis_mm)[0]
        _d, k = cKDTree(f5[sub]).query(q[~lip], workers=-1)
        pick[~lip] = sub[k]
        res = np.linalg.norm(feat[pick, :3] - q[:, :3], axis=1)
    hair = cov > 0.05
    log(
        f"skin fit: scan Lab mean {srgb_to_lab(rgb255).mean(0).round(1)}; skin only dE mean {d0.mean():.2f} p95 "
        f"{np.percentile(d0, 95):.2f}; skin + hair dE mean {res.mean():.2f} p95 {np.percentile(res, 95):.2f}, "
        f"non-hair dE mean {res[~hair].mean():.2f}; hair on {hair.mean():.1%} of samples; melanin median "
        f"{np.median(P[pick, 0]):.3f}, blood median {np.median(P[pick, 2]):.4f}, thin epidermis (< 0.03 mm) on "
        f"{(P[pick, 4] < 0.03).mean():.1%}; {n_bad:,} dark unfitted samples took their neighbours' skin + hair"
    )
    return P[pick], cov


def _weld(points):
    import numpy as np

    key = np.round(np.asarray(points, np.float64) / 1e-7).astype(np.int64)
    _u, first, wid = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return np.asarray(points, np.float64)[first], wid.ravel()


def loop_subdivide(points, tris, uv):
    """One Loop subdivision step of a UV-mapped triangle mesh. Positions are smoothed on the welded surface (a scan
    exported with UV seams has split vertices there, which must move together); each original vertex keeps its UV
    and each new edge vertex takes its edge's UV midpoint, so seams stay seams. Boundary edges and vertices follow
    the boundary rules (crease curve), edges with more than two faces stay straight."""
    import numpy as np

    T = np.asarray(tris, np.int64)
    W, wid = _weld(points)
    m = len(T)
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])  # corner edges, face-major per block
    opp = np.concatenate([T[:, 2], T[:, 0], T[:, 1]])
    eo, inv_e = np.unique(np.sort(E, 1), axis=0, return_inverse=True)
    inv_e = inv_e.ravel()
    ew, inv_w = np.unique(np.sort(wid[eo], 1), axis=0, return_inverse=True)
    inv_w = inv_w.ravel()
    q = len(ew)
    we = inv_w[inv_e]  # welded edge of each corner edge
    cnt = np.bincount(we, minlength=q)
    osum = np.zeros((q, 3))
    np.add.at(osum, we, W[wid[opp]])
    mid = 0.5 * (W[ew[:, 0]] + W[ew[:, 1]])
    EP = np.where((cnt == 2)[:, None], 0.75 * mid + 0.125 * osum, mid)
    nv = len(W)
    val = np.bincount(ew.ravel(), minlength=nv).astype(np.float64)
    nsum = np.zeros((nv, 3))
    np.add.at(nsum, ew[:, 0], W[ew[:, 1]])
    np.add.at(nsum, ew[:, 1], W[ew[:, 0]])
    bd = ew[cnt == 1]
    bcnt = np.bincount(bd.ravel(), minlength=nv)
    bsum = np.zeros((nv, 3))
    np.add.at(bsum, bd[:, 0], W[bd[:, 1]])
    np.add.at(bsum, bd[:, 1], W[bd[:, 0]])
    beta = np.where(val > 3, 3.0 / (8.0 * np.maximum(val, 1)), 3.0 / 16.0)
    Wn = (1.0 - val * beta)[:, None] * W + beta[:, None] * nsum
    Wn = np.where((bcnt == 2)[:, None], 0.75 * W + 0.125 * bsum, Wn)
    Wn = np.where(((bcnt > 0) & (bcnt != 2))[:, None], W, Wn)  # corners and non-manifold spots stay put
    n = len(points)
    P = np.concatenate([Wn[wid], EP[inv_w]])
    U = np.concatenate([np.asarray(uv, np.float64), 0.5 * (uv[eo[:, 0]] + uv[eo[:, 1]])])
    e = n + inv_e.reshape(3, m)  # e[0]: edge (v0, v1), e[1]: (v1, v2), e[2]: (v2, v0)
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    F = np.concatenate([np.c_[a, e[0], e[2]], np.c_[e[0], b, e[1]], np.c_[e[2], e[1], c], np.c_[e[0], e[1], e[2]]])
    return P, F, U


def vertex_normals(points, tris):
    """Area-weighted vertex normals over the welded surface (the same normal on both sides of a UV seam)."""
    import numpy as np

    W, wid = _weld(points)
    T = wid[np.asarray(tris, np.int64)]
    fn = np.cross(W[T[:, 1]] - W[T[:, 0]], W[T[:, 2]] - W[T[:, 0]])
    acc = np.zeros_like(W)
    for k in range(3):
        np.add.at(acc, T[:, k], fn)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-30)
    return acc[wid]


def smooth_part(pt, levels: int):
    """A scan part with ``levels`` Loop steps and smooth vertex normals (the OBJ imports carry no normals, and the
    tangent-space normal map read against flat face normals shows every facet)."""
    from dataclasses import replace

    import numpy as np

    P, T, U = np.asarray(pt.points, np.float64), np.asarray(pt.tris, np.int64), np.asarray(pt.uv, np.float64)
    for _ in range(levels):
        P, T, U = loop_subdivide(P, T, U)
    return replace(pt, points=P, tris=T, uv=U, normals=vertex_normals(P, T), tangents=None)


def mean_edge(pt) -> float:
    import numpy as np

    P, T = np.asarray(pt.points, np.float64), np.asarray(pt.tris, np.int64)
    return float(np.linalg.norm(P[T[:, [1, 2, 0]]] - P[T], axis=2).mean())


def roughness_values(pts, P, cov, nose, normal_rgb):
    """Specular roughness per skin sample (0..1): the oily T-zone (nose, middle forehead) smoother than cheeks and
    chin, lips (thin epidermis) smoothest, hair-covered spots rougher, and pore relief from the normal map (tilted
    texels: pores, wrinkles) a little rougher. Regional trend after Weyrich et al. 2006 (SIGGRAPH, "Analysis of
    human faces using a measurement-based skin reflectance model": forehead and nose glossier than cheeks and chin);
    the values are the head check's choice, not measured."""
    import numpy as np

    d = pts - nose  # Z up, face toward -Y
    nose_w = np.exp(-((np.linalg.norm(d, axis=1) / 0.02) ** 2))
    fore = np.exp(-((d[:, 0] / 0.03) ** 2) - (((d[:, 2] - 0.07) / 0.03) ** 2)) * (d[:, 1] < 0.06)
    tz = np.clip(nose_w + fore, 0.0, 1.0)
    nrm = np.asarray(normal_rgb, np.float64)[:, :2] / 127.5 - 1.0
    tilt = np.clip(np.linalg.norm(nrm, axis=1) / 0.35, 0.0, 1.0)
    rough = 0.47 - 0.1 * tz + 0.06 * tilt
    lips = P[:, 4] < 0.03
    rough = np.where(lips, 0.3, rough)
    return np.clip(rough + 0.25 * np.clip(cov / 0.5, 0.0, 1.0), 0.2, 0.8)


def head_store(gltf: Path, skin: str, step: float, log=print, cell_mm: float | None = None, label: str = "head"):
    """The scan as one U1 brick store (as ``materials.import_parts`` bakes a part), Z up, metres; ``skin`` "bio":
    normal + skin tiles; "scan": colour + normal tiles."""
    import numpy as np
    from orrunfx.character import stores as S
    from orrunfx.unified import bricks as B
    from orrunfx.unified import materials as UM
    from orrunfx.unified.colour_quality import raster
    from orrunrender.skin import SkinParams

    UM_maps = UM.load_maps(gltf)
    R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]) * UNIT_M  # glTF Y up -> Z up, face toward -Y
    from dataclasses import replace

    maps = {}
    for k, parts in UM_maps.items():
        maps[k] = [
            replace(
                pt,
                points=np.asarray(pt.points, np.float64) @ R.T,
                normals=None if pt.normals is None else np.asarray(pt.normals, np.float64) @ (R / UNIT_M).T,
            )
            for pt in parts
        ]
    # coarse scans (3D Scan Store head: 12k quads, ~3.5 mm edges) are smoothed by Loop steps before the import, and
    # every scan gets smooth vertex normals (HEAD_SUBDIV sets the steps; default: one while edges are > 2.5 mm)
    lv = os.environ.get("HEAD_SUBDIV", "")
    edge = mean_edge(maps["colour"][0])
    levels = int(lv) if lv else (1 if edge > 2.5e-3 else 0)
    t1 = time.time()
    maps = {k: [smooth_part(pt, levels) for pt in parts] for k, parts in maps.items()}
    log(f"{label}: mean edge {edge * 1e3:.2f} mm, {levels} Loop step(s), {len(maps['colour'][0].tris):,} triangles, "
        f"smooth normals, {time.time() - t1:.0f} s")
    t = UM.C.texel_size(maps["colour"])
    r = 8
    if cell_mm is not None:  # a fixed cell: tile texels follow from it
        step = cell_mm * 1e-3 * B.BRICK / (t * r)
    cell = step * t * r / B.BRICK
    t0 = time.time()
    st = UM.part_store(maps["colour"][0], cell, name=label)
    log(f"{label} store: cell {cell * 1e3:.3f} mm, {len(st.levels[0]):,} bricks, {time.time() - t0:.0f} s")
    origin = st.origin
    chans = (("normal", "bc5", "normal-axis"),) + ((("colour", "bc7", "srgb"),) if skin == "scan" else ())
    for name, codec, enc in chans:
        src = maps[name][0]
        P, D, V, T, W = raster([src], step * t / 2, origin, where=True)
        if name == "normal":
            V = UM.facing_normals(src, T, W, V, D.astype(np.int64) % 6, enc)
        st.bake_tiles(
            B.TileChannel(name, codec, r, enc, (128.0, 128.0, 255.0) if name == "normal" else (128.0, 128.0, 128.0)),
            P.astype(np.float64) + origin,
            D.astype(np.int64) % 6,
            V,
        )
    if skin == "bio":
        P, D, V = raster([maps["colour"][0]], step * t / 2, origin)
        # the lips sit a fixed offset below the nose tip (the front-most point of the scan; ``origin`` is the
        # frame offset of P)
        mouth = P[np.argmin(P[:, 1])].astype(np.float64) + np.array(MOUTH_AT)
        fit, cov = skin_fit(V, log, pts=P, mouth=mouth)
        chs = S.skin_channels(SkinParams(), "f16", r)
        pts = P.astype(np.float64) + origin
        f = D.astype(np.int64) % 6
        st.bake_tiles(chs["skin_epi"], pts, f, fit[:, [0, 1, 4]])
        st.bake_tiles(chs["skin_derm"], pts, f, fit[:, [2, 3, 5]])
        # roughness tiles: the normal map rastered at the same samples gives the pore relief
        from dataclasses import replace as _rp

        _p2, _d2, NV = raster([_rp(maps["colour"][0], texture=maps["normal"][0].texture)], step * t / 2, origin)
        nose = pts[np.argmin(pts[:, 1])]
        rough = roughness_values(pts, fit, cov, nose, NV)
        log(f"{label} roughness: median {np.median(rough):.2f}, p5 {np.percentile(rough, 5):.2f}, p95 "
            f"{np.percentile(rough, 95):.2f}")
        st.bake_tiles(
            B.TileChannel("roughmetal", "bc5", r, "linear", (0.45 * 255, 0.0, 0.0)),
            pts,
            f,
            np.c_[rough * 255.0, np.zeros(len(rough))],
        )
        # hair roots: where a real share of the texel is hair AND its 1.5 mm neighbourhood is hairy too (a dark pore
        # on a shaved nose is one dark texel among skin, not stubble)
        keep = (cov >= 0.12) & (_hood(pts, cov, 1.5e-3) >= HAIR_HOOD)
        cp = maps["colour"][0]
        tv = np.asarray(cp.points)[np.asarray(cp.tris)]
        area = 0.5 * np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1).sum()
        st.hair_cov = (pts[keep], cov[keep], float(area / len(cov)))  # + the skin area a sample stands for (m^2)
    log(f"{label} {skin}: tiles baked, {time.time() - t0:.0f} s")
    return st


def scan_hair(bs, eye_c, brows: bool, seed: int = 0, log=print):
    """Hair strands where the skin fit found hair (``bs.hair_cov``: store points, coverage, skin area a sample):
    stubble everywhere (0.6-1.6 mm, 0.1 mm thick, lifted and lying downwards) and, when the scan has no brow mesh,
    brows in the band above the eyes (5-9 mm, lying outwards). Roots are drawn in proportion to coverage, as many
    as make the hairs' own area (length x width) cover that share of the skin, at most 150 hairs a cm^2."""
    import numpy as np
    from orrunrender.strands import Strands, vellus

    hc = getattr(bs, "hair_cov", None)
    if hc is None or len(hc[0]) == 0:
        return None
    p, c, a_s = hc
    rng = np.random.default_rng(seed)
    d = p - eye_c
    zone = (d[:, 2] > -0.004) & (d[:, 2] < 0.03) & (np.abs(d[:, 0]) < 0.065) & (d[:, 1] < 0.02)
    kinds = [
        ("stubble", ~zone, (0.6e-3, 1.6e-3), 50e-6, 30e-6, 35.0, np.array([0.0, 0.0, -1.0])),
    ]
    if brows:
        kinds.append(("brows", zone, (5e-3, 9e-3), 35e-6, 15e-6, 12.0, None))
    parts = []
    for name, sel, length, r0, r1, lift, flow in kinds:
        idx = np.nonzero(sel)[0]
        if len(idx) == 0:
            continue
        hair_area = float(c[idx].sum() * a_s)
        per = np.mean(length) * (r0 + r1)  # one hair's area lying on the skin
        n = int(min(hair_area / per, 1.5e6 * len(idx) * a_s, 60000))
        if n < 10:
            continue
        pick = rng.choice(idx, n, p=c[idx] / c[idx].sum())
        roots = p[pick] + rng.normal(scale=0.5 * np.sqrt(a_s), size=(n, 3))  # spread within a sample
        fl = flow if flow is not None else np.c_[np.sign(p[pick, 0] - eye_c[0]), np.zeros(n), np.full(n, 0.3)]
        st = vellus(bs, 0, seed=seed + len(parts), length=length, radius_root=r0, radius_tip=r1, lift_deg=lift,
                    flow=fl, melanin=0.85, redness=0.25, roughness=0.3, points=5 if name == "stubble" else 7,
                    roots=roots)
        log(f"{name}: {len(st):,} hairs over {hair_area * 1e4:.2f} cm^2 of hair cover")
        parts.append(st)
    return Strands.concat(parts) if parts else None


def _look_quat(d):
    import numpy as np

    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    a = np.array([0.0, 0.0, -1.0])
    c = float(a @ d)
    if c < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    q = np.array([1.0 + c, *np.cross(a, d)])
    q /= np.linalg.norm(q)
    return tuple(float(v) for v in q)


def main() -> None:
    px = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    spp = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    local = bool(os.environ.get("HEAD_LOCAL"))
    if not local:
        install_extras()
    sys.path[:0] = [
        str(ROOT / "src"),
        str(ROOT / "experimental/orrun-render/src"),
        str(ROOT / "packages/splatchar/src"),
    ]
    import numpy as np
    from PIL import Image

    from orrunfx.unified import colour as CO

    CO.read_image = lambda p: np.asarray(Image.open(p).convert("RGB"))  # no Qt (libEGL) needed on the pod
    from orrunrender.display import to_display
    from orrunrender.envmap import default_hdri
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene
    from orrunrender.skin import SkinParams
    from orrunrender.slang.film import FilmRenderer
    from splatchar.preview import write_png

    OUT.mkdir(parents=True, exist_ok=True)
    if not local and ASSET in ("lee", "refs"):
        fetch_refs()
    if ASSET == "refs":
        return
    if ASSET == "lee":
        gltf = fetch(WORK / "lee")
    elif ASSET == "scanstore":
        own = Path(os.environ.get("HEAD_SCANSTORE_DIR", "C:/Users/torae/Cgen/head-scans/scanstore"))
        if not (own / "OBJ" / "Head.obj").is_file():
            raise SystemExit(f"no 3D Scan Store head at {own}")
        gltf = scanstore_gltf(own, WORK / "scanstore")
    else:
        gltf = marcus_gltf(fetch_marcus(WORK / "marcus_src"), WORK / "marcus")
    eyes_gltf = gltf.parent / "eyes.gltf"
    # import step (texture texels a tile texel): Lee 0.75 (1024 px maps); Marcus's 8k maps (0.069 mm a texel) at a
    # 0.2 mm cell (the CPU brick bake took >20 min at 0.15 mm)
    step = float(os.environ.get("HEAD_STEP", "0.75" if ASSET == "lee" else "3.0"))  # 8k maps: 3.0 ~ 0.2 mm
    only = [s for s in os.environ.get("HEAD_ONLY", "").split(",") if s]
    skins = [k for k in ("bio", "scan") if not only or any(o.endswith(k) for o in only)]

    # framing from the nose tip (the scan's front-most point; Z up, face toward -Y)
    import orrunfx.unified.materials as UM

    pts = np.asarray(UM.load_maps(gltf)["colour"][0].points, np.float64)
    pts = np.c_[pts[:, 0], -pts[:, 2], pts[:, 1]] * UNIT_M
    nose = pts[np.argmin(pts[:, 1])]
    ctr = nose + np.array([0.0, 0.08, 0.01])  # middle of the head
    eye_c = nose + np.array([0.0, 0.025, 0.035])  # between the eyes
    print("nose tip", nose.round(4), flush=True)
    views = {  # name: (camera direction from target, target, horizontal fov, distance m)
        "face34": (np.array([-0.62, -0.78, 0.08]), ctr, 14.0, 1.3),  # ~0.32 m frame, a portrait lens
        "profile": (np.array([-0.98, -0.15, 0.05]), ctr, 14.0, 1.3),
        "eyes": (np.array([-0.3, -0.95, 0.06]), eye_c, 9.5, 0.6),  # ~0.1 m frame
    }
    hair = None
    if (gltf.parent / "hair.npz").is_file():
        hz = np.load(gltf.parent / "hair.npz")
        hv = np.asarray(hz["v"], np.float64)
        hair = (np.c_[hv[:, 0], -hv[:, 2], hv[:, 1]] * UNIT_M, np.asarray(hz["t"]))
        print("hair", len(hair[1]), "triangles", flush=True)
    glass = None
    if (gltf.parent / "glass.npz").is_file():
        gz = np.load(gltf.parent / "glass.npz")
        gv = np.asarray(gz["v"], np.float64)
        glass = (np.c_[gv[:, 0], -gv[:, 2], gv[:, 1]] * UNIT_M, np.asarray(gz["t"]))
    hdri = default_hdri()
    print("hdri", hdri, flush=True)

    hair_st = {}
    with tempfile.TemporaryDirectory() as tmp:
        eyes_bs = None
        if eyes_gltf.is_file():  # eyeballs: their own scan colour + normal tiles at a 0.1 mm cell
            eyes_bs = cached_store(
                f"{ASSET}-eyes-0.1mm",
                lambda: head_store(
                    eyes_gltf, "scan", 1.0, log=lambda s: print(s, flush=True), cell_mm=0.1, label="eyes"
                ),
                Path(tmp),
            )
        for skin in skins:
            bs = cached_store(
                f"{ASSET}-{skin}-step{step:g}",
                lambda: head_store(gltf, skin, step, log=lambda s: print(s, flush=True)),
                Path(tmp),
            )
            for view, (d, tgt, fov, dist) in views.items():
                name = f"{view}_{skin}"
                if only and name not in only:
                    continue
                d = d / np.linalg.norm(d)
                cam = Camera(
                    position=tuple(tgt + d * dist),
                    target=tuple(tgt),
                    up=(0.0, 0.0, 1.0),
                    fov_deg=fov,
                    width=px,
                    height=px,
                )
                s = Scene(camera=cam, max_bounces=12, environment=(0.02, 0.02, 0.022))
                if hdri is not None:
                    s.set_env_map(hdri, strength=0.08)
                # neutral portrait light: a big softbox key 45 deg to camera left and up, a weaker fill right, a
                # rim behind; lamps placed around the head, not the camera, so every view sees the same light
                for pos, power, size in (
                    ((-0.9, -0.9, 0.6), LIGHT * 20.0, (0.9, 0.7)),
                    ((0.9, -0.7, 0.1), LIGHT * 4.0, (1.0, 1.0)),
                    ((0.5, 0.9, 0.5), LIGHT * 6.0, (0.5, 0.5)),
                ):
                    p = ctr + np.array(pos)
                    s.add_lamp(
                        "area",
                        power=power,
                        color=(1.0, 0.98, 0.95),
                        position=tuple(p),
                        size=size,
                        rotation=_look_quat(ctr - p),
                    )
                if skin == "bio":
                    m = s.add_material(
                        albedo=(0.8, 0.6, 0.5),
                        subsurface=1.0,  # with a bsdf, only the subsurface weight sends light into the skin walk:
                        skin=SkinParams(),  # at 0 the skin (and its tiles) is skipped for a flat albedo diffuse
                        bsdf=Principled(roughness=0.45, ior=1.44, coat_weight=0.25, coat_roughness=0.3, coat_ior=1.44),
                    )
                else:
                    m = s.add_material(
                        albedo=(0.8, 0.6, 0.5),
                        subsurface=1.0,
                        subsurface_radius=(3.67e-3, 1.37e-3, 0.68e-3),  # m (Christensen-Burley skin)
                        bsdf=Principled(roughness=0.45, ior=1.44, coat_weight=0.25, coat_roughness=0.3, coat_ior=1.44),
                    )
                s.add_field("head", bs, m)
                if skin == "bio" and os.environ.get("HEAD_HAIR", "1") != "0":  # the fit's hair, grown as hair
                    if skin not in hair_st:
                        hair_st[skin] = scan_hair(bs, eye_c, brows=hair is None, log=lambda t: print(t, flush=True))
                    if hair_st[skin] is not None:
                        s.add_strands(hair_st[skin])
                if hair is not None:  # Marcus's eyebrows and lashes: dark brown hair as triangles
                    hm = s.add_material(
                        albedo=(0.05, 0.032, 0.022), name="brows", bsdf=Principled(roughness=0.35, ior=1.55)
                    )
                    s.add_mesh("brows", hair[0], hair[1], hm)
                if eyes_bs is not None:  # sclera/iris: diffuse-ish with a little gloss under the wet lens
                    em = s.add_material(albedo=(0.8, 0.8, 0.8), name="eyes", bsdf=Principled(roughness=0.35, ior=1.38))
                    s.add_field("eyes", eyes_bs, em)
                if glass is not None:  # corneal lenses + tear line: clear thin glass (no nested refraction)
                    gm = s.add_material(
                        albedo=(1.0, 1.0, 1.0),
                        name="cornea",
                        bsdf=Principled(roughness=0.02, ior=1.376, transmission_weight=1.0, thin_walled=True),
                    )
                    s.add_mesh("cornea", glass[0], glass[1], gm)
                t = time.time()
                r = FilmRenderer(s)
                den = None
                try:
                    r.render(spp, seed=1, chunk=CHUNK)
                    raw = np.asarray(r.image("srgb"), np.float64)
                    if not local:
                        try:
                            den = np.asarray(r.denoised("srgb", guide_spp=min(64, spp)), np.float64)
                        except Exception as e:  # noqa: BLE001
                            print("denoise failed:", type(e).__name__, e, flush=True)
                finally:
                    r.close()
                write_png(OUT / f"{name}.png", to_display(np.maximum(np.nan_to_num(raw), 0.0)))
                print(
                    name,
                    px,
                    "px",
                    spp,
                    "spp",
                    round(time.time() - t, 1),
                    "s mean",
                    round(float(np.nan_to_num(raw).mean()), 4),
                    "non-finite",
                    int((~np.isfinite(raw)).sum()),
                    flush=True,
                )
                if not local:
                    _log_picture(name)
                if den is not None:
                    write_png(OUT / f"{name}_den.png", to_display(np.maximum(np.nan_to_num(den), 0.0)))
                    _log_picture(name + "_den")
                    # AgX greys skin mid-tones (a* 10.7 -> ~4); "standard" keeps a camera-like saturation
                    write_png(
                        OUT / f"{name}_den_std.png", to_display(np.maximum(np.nan_to_num(den), 0.0), view="standard")
                    )
                    _log_picture(name + "_den_std")
    shutil.rmtree(WORK / "marcus_src", ignore_errors=True)
    shutil.rmtree(WORK / "scanstore", ignore_errors=True)


def _log_picture(name: str) -> None:
    import base64

    data = base64.b64encode((OUT / f"{name}.png").read_bytes()).decode()
    print(f"PICTURE-BEGIN {name}", flush=True)
    for i in range(0, len(data), 4000):
        print(data[i : i + 4000])
    print(f"PICTURE-END {name}", flush=True)


if __name__ == "__main__":
    main()
