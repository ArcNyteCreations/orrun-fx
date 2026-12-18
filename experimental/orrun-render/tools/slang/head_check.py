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
CACHE_V = 2  # bump when the import (head_store) changes


def cached_store(key: str, build, tmp: Path):
    """The render-side store for ``key``: opened from the cache when a finished copy is there, else built, saved
    there (tmp when the cache is off) and opened."""
    from orrunrender import field_store
    from orrunrender.bench import c2_recipe as C2

    if not CACHE:
        return C2.to_render(build(), tmp / key)
    d = Path(CACHE) / f"v{CACHE_V}-{key}"
    if (d / ".done").is_file():
        print("cached field", d, flush=True)
        return field_store.open_store(d).bricks
    shutil.rmtree(d, ignore_errors=True)
    bs = C2.to_render(build(), d)
    (d / ".done").write_text("ok")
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


def skin_fit(rgb255, log=print):
    """Per-sample skin values (m, 6) whose layered-model colour is nearest the scan colour (sRGB 0..255) in Lab,
    lightness at 0.35 weight (the colour map holds some baked shading and occlusion). Melanin, eumelanin share,
    blood, oxygenation and dermis scatter are fitted; the epidermis stays at the model's default."""
    import numpy as np
    from scipy.spatial import cKDTree
    from splatchar.family import skin_optics as SO

    mel = np.geomspace(0.005, 0.35, 36)
    eu = np.linspace(0.0, 1.0, 11)
    blood = np.geomspace(0.002, 0.25, 34)
    oxy = np.array([0.6, 0.75, 0.9, 1.0])
    sc = np.array([0.7, 1.0, 1.4, 1.9])
    M, E, Bl, O, Sc = np.meshgrid(mel, eu, blood, oxy, sc, indexing="ij")
    d = SO.Skin()
    P = np.stack(
        [
            M.ravel(),
            E.ravel(),
            Bl.ravel(),
            O.ravel(),
            np.full(M.size, d.epidermis_mm),
            Sc.ravel(),
        ],
        1,
    )
    lab = np.concatenate([SO.lab(P[i : i + 2000]) for i in range(0, len(P), 2000)])
    w = np.array([0.35, 1.0, 1.0])
    tree = cKDTree(lab * w)
    c = np.clip(np.asarray(rgb255, np.float64)[:, :3] / 255.0, 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M709 = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    tl = SO.xyz_to_lab(lin @ M709.T)  # D65 white maps to the model's white (Y = 1)
    dist, k = tree.query(tl * w)
    log(
        f"skin fit: scan Lab mean {tl.mean(0).round(1)}, fit Lab mean {lab[k].mean(0).round(1)}, "
        f"weighted dE mean {dist.mean():.2f} p95 {np.percentile(dist, 95):.2f}; "
        f"melanin median {np.median(P[k, 0]):.3f}, blood median {np.median(P[k, 2]):.4f}"
    )
    return P[k]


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
        fit = skin_fit(V, log)
        chs = S.skin_channels(SkinParams(), "f16", r)
        pts = P.astype(np.float64) + origin
        f = D.astype(np.int64) % 6
        st.bake_tiles(chs["skin_epi"], pts, f, fit[:, [0, 1, 4]])
        st.bake_tiles(chs["skin_derm"], pts, f, fit[:, [2, 3, 5]])
    log(f"{label} {skin}: tiles baked, {time.time() - t0:.0f} s")
    return st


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
