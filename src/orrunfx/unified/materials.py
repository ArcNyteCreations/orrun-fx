# SPDX-License-Identifier: GPL-3.0-or-later
"""Material maps in the brick store: roughness, metal, occlusion and normals as surface tiles
(docs/UNIFIED_FIELD.md "U1: material maps").

The colour quality study (``colour_quality``) settled base colour: least-squares tiles from an even bake grid, BC7,
4x4 tiles per brick, facing and object. This runs the same harness on a prop's other PBR maps, so the brick budget
is measured, not estimated:

* **orm**: occlusion (R), roughness (G), metal (B), glTF's packing, as one BC7 tile; and split as roughness +
  metal in BC5 plus occlusion in BC4 (the same 16 + 8 bytes a block, no colour line shared between channels).
* **normal**: the normal map's x and y in BC5, z rebuilt on read. Scored on the map's values (PSNR) and as the
  angle between the stored and the real normal. In the brick store (``import_parts``) the frame is the facing
  frame (``facing_normals``: no UVs or mesh tangents needed to read it); in ``measure`` it is the texture's own
  tangent frame, so those numbers are what any re-bake into tiles pays.
* **flat tiles**: how many tiles hold one value (max deviation <= 2 of 255) and could be stored as 4 bytes (one
  value and a size byte), the simplest adaptive tile size.

Bytes are per surface brick at brick cell = one texture texel (28 to 36 surface cells a brick, U0's objects), and
the whole brick (shape + colour + orm + normal) is checked against U0's 1.5 KB target.
``python -m orrunfx.unified.materials <prop.gltf>``. The app's Field Import node brings a prop in with
:func:`import_parts` (core/import_nodes.py).
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np

from ..core import native
from . import blocks as BC
from . import colour as C
from .colour_quality import DIRS, Tiles, _psnr, raster

MAPS = ("colour", "orm", "normal")
CELLS_PER_BRICK = (28, 36)  # surface cells of an 8x8x8 brick (U0: hard and smooth objects)
SHAPE_BYTES = 512 + 12 + 8 + 1 + 4  # u8 distance, coord, key, facing mask, first tile (bricks.Level)


GLB_MAGIC = 0x46546C67  # "glTF"


def _uri(path: Path, uri: str) -> Path:
    """A glTF's relative file reference, which must stay beside the file (no data: URIs, no climbing out)."""
    from urllib.parse import unquote

    if uri.startswith("data:") or "://" in uri:
        raise ValueError(f"{path.name}: embedded or remote resources ({uri[:24]}...) are not read; save the glTF with "
                         "separate files or as .glb")
    p = (path.parent / unquote(uri)).resolve()
    if path.parent.resolve() not in p.parents:
        raise ValueError(f"{path.name}: {uri!r} points outside the glTF's folder")
    return p


def read_gltf(path: str | Path) -> tuple[dict, list[bytes]]:
    """A .gltf (JSON + files beside it) or .glb (one binary file) as its JSON and its buffers' bytes."""
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) >= 12 and int.from_bytes(raw[:4], "little") == GLB_MAGIC:
        if int.from_bytes(raw[4:8], "little") != 2:
            raise ValueError(f"{path.name}: GLB version {int.from_bytes(raw[4:8], 'little')} (this reads 2)")
        g, bin_chunk, at = None, b"", 12
        while at + 8 <= len(raw):
            n, kind = int.from_bytes(raw[at:at + 4], "little"), raw[at + 4:at + 8]
            body = raw[at + 8:at + 8 + n]
            if kind == b"JSON":
                g = json.loads(body.decode("utf-8"))
            elif kind == b"BIN\0" and not bin_chunk:
                bin_chunk = body
            at += 8 + n + (-n % 4)
        if g is None:
            raise ValueError(f"{path.name}: a GLB without its JSON chunk")
        buffers = [bin_chunk if "uri" not in b else _uri(path, b["uri"]).read_bytes() for b in g.get("buffers", [])]
        return g, buffers
    g = json.loads(raw.decode("utf-8"))
    return g, [_uri(path, b["uri"]).read_bytes() for b in g.get("buffers", [])]


def load_maps(path: str | Path) -> dict[str, list[C.Part]]:
    """The prop's triangle parts once per map: base colour, ORM (occlusion R, roughness G, metal B; occlusion
    255 where the material has none) and the normal map, each as the part's ``texture``."""
    path = Path(path)
    g, buffers = read_gltf(path)
    cache: dict[int, np.ndarray] = {}

    def image(tex_index: int | None) -> np.ndarray | None:
        if tex_index is None:
            return None
        src = g["textures"][tex_index]["source"]
        if src not in cache:
            im = g["images"][src]
            if "bufferView" in im:  # a GLB (or embedded) image: its bytes are in a buffer
                bv = g["bufferViews"][im["bufferView"]]
                a = int(bv.get("byteOffset", 0))
                cache[src] = C.read_image_bytes(buffers[bv["buffer"]][a:a + int(bv["byteLength"])])
            else:
                cache[src] = C.read_image(_uri(path, im["uri"]))
        return cache[src]

    combos: dict[tuple, np.ndarray] = {}

    def orm(mat: dict) -> np.ndarray:
        mr = image(mat.get("pbrMetallicRoughness", {}).get("metallicRoughnessTexture", {}).get("index"))
        occ = image(mat.get("occlusionTexture", {}).get("index"))
        key = (id(mr), id(occ))
        if key not in combos:
            base = mr if mr is not None else occ
            if base is None:  # glTF's defaults: no occlusion, roughness factor 1, metal 0 here (dielectric)
                out = np.full((4, 4, 3), (255, 255, 0), np.uint8)
            else:
                if mr is not None:
                    out = base.copy()
                else:
                    out = np.zeros_like(base)
                    out[..., 1] = 255
                if occ is not None and occ is not mr:
                    yy = np.arange(out.shape[0]) * occ.shape[0] // out.shape[0]
                    xx = np.arange(out.shape[1]) * occ.shape[1] // out.shape[1]
                    out[..., 0] = occ[yy[:, None], xx[None, :], 0]
                elif occ is None:
                    out[..., 0] = 255
            combos[key] = out
        return combos[key]

    out: dict[str, list[C.Part]] = {m: [] for m in MAPS}

    def walk(ni: int, parent: np.ndarray) -> None:
        node = g["nodes"][ni]
        m = parent @ C._node_matrix(node)
        for prim in g["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
            if prim.get("mode", 4) != 4 or "TEXCOORD_0" not in prim["attributes"] or "material" not in prim:
                continue
            mat = g["materials"][prim["material"]]
            colour = image(mat.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index"))
            if colour is None:
                continue
            p = C._accessor(g, buffers, prim["attributes"]["POSITION"]).astype(np.float64)
            uv = C._accessor(g, buffers, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
            idx = C._accessor(g, buffers, prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim \
                else np.arange(len(p)).reshape(-1, 3)
            p = p @ m[:3, :3].T + m[:3, 3]
            att = prim["attributes"]
            vn = vt = None
            if "NORMAL" in att:  # normals take the inverse transpose; tangents the matrix itself
                vn = C._accessor(g, buffers, att["NORMAL"]).astype(np.float64) @ np.linalg.inv(m[:3, :3])
                vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
                if "TANGENT" in att:
                    vt = C._accessor(g, buffers, att["TANGENT"]).astype(np.float64).copy()
                    vt[:, :3] = vt[:, :3] @ m[:3, :3].T
                    vt[:, :3] /= np.maximum(np.linalg.norm(vt[:, :3], axis=1, keepdims=True), 1e-30)
                    vt[:, 3] *= np.sign(np.linalg.det(m[:3, :3])) or 1.0
            nm = image(mat.get("normalTexture", {}).get("index"))
            if nm is None:
                nm = np.full((4, 4, 3), (128, 128, 255), np.uint8)
            name = g["meshes"][node["mesh"]].get("name", "")
            for key, tex in (("colour", colour), ("orm", orm(mat)), ("normal", nm)):
                out[key].append(C.Part(p, idx, uv, tex, name, vn, vt))
        for c in node.get("children", []):
            walk(c, m)

    for ni in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(ni, np.eye(4))
    if not out["colour"]:
        raise ValueError(f"{path}: no textured triangles")
    return out


def _codec(img: np.ndarray, codec: str, channels=slice(0, 3)) -> tuple[np.ndarray, int]:
    """Tiles (t, 16, 3) through a block codec on some channels: decoded tiles and bytes."""
    per, _w, enc, dec = BC.CODECS[codec]
    out = img.copy()
    sub = img[..., channels]
    d = dec(enc(sub if codec != "bc4" else sub[..., :1]))
    out[..., channels] = d.reshape(sub.shape)
    return out, len(img) * per


def _angle(got: np.ndarray, want: np.ndarray) -> dict:
    """Angle (degrees) between normals stored as 0..255 maps (z rebuilt from x, y for ``got``)."""
    def unit(v):
        v = v.astype(np.float64) / 127.5 - 1
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    cos = np.clip((unit(got) * unit(want)).sum(1), -1, 1)
    a = np.degrees(np.arccos(cos))
    return {"angle_mean_deg": float(a.mean()), "angle_p99_deg": float(np.percentile(a, 99))}


def measure(maps: dict[str, list[C.Part]], test: int = 500_000, seed: int = 0, per_texel: int = 2,
            steps=(1.0, 0.75), log=print) -> dict:
    parts0 = maps["colour"]
    t = C.texel_size(parts0)
    lo = np.min([pt.points.min(0) for pt in parts0], 0)
    origin = np.asarray(np.floor(lo / (16 * t)) * 16 * t - 32 * t, np.float64)
    surface_texels = C.surface_area(parts0) / t**2
    te = C.sample(parts0, test, np.random.default_rng(seed))
    tp = (te.p - origin).astype(np.float32)
    td, _u, _v = C._facing(te.n)
    td = (td + DIRS * te.part).astype(np.int16)
    rows: list[dict] = []

    def per_brick(nbytes: float) -> list[float]:
        return [nbytes / surface_texels * c for c in CELLS_PER_BRICK]

    def row(m, store, step, nbytes, got, want, extra=None, cols=None):
        """``cols``: score only these channels (a store that keeps some of the map's channels)."""
        g, w = (got, want) if cols is None else (got[:, cols], want[:, cols])
        r = {"map": m, "store": store, "step": step, "bytes": int(nbytes), "b_per_brick": per_brick(nbytes),
             **_psnr(g, w), **(extra or {})}
        if m == "normal":
            r.update(_angle(got, want))
        rows.append(r)
        log(f"{m:7s} {store:34s} step {step:<5} {nbytes / 1e6:7.2f} MB {r['b_per_brick'][0]:6.1f}-"
            f"{r['b_per_brick'][1]:6.1f} B/brick {r['psnr_db']:6.2f} dB"
            + (f" {r['angle_mean_deg']:.2f} deg" if m == "normal" else ""))

    for m in MAPS:
        parts = maps[m]
        want = np.zeros((len(te.p), 3), np.float32)
        for j, pt in enumerate(parts):
            sel = te.part == j
            want[sel] = C.bilinear(pt.texture, te.uv[sel])
        seen = {id(pt.texture): pt.texture for pt in parts}
        tex_bytes = sum(x.shape[0] * x.shape[1] * 3 for x in seen.values())
        row(m, "texture rgb8", 1.0, tex_bytes, want, want)
        got, nb = _texture_codec(parts, te, "bc5" if m == "normal" else "bc7")
        row(m, "texture bc5" if m == "normal" else "texture bc7", 1.0, nb, got, want)
        t0 = time.perf_counter()
        P, D, V = raster(parts, t / per_texel, origin)
        log(f"{m}: bake grid {len(P):,} points in {time.perf_counter() - t0:.1f} s")
        for step in steps:
            t0 = time.perf_counter()
            layer = Tiles(4 * step * t, 4).fit(P, D, V)
            bake_s = time.perf_counter() - t0
            where = layer.where(tp, td)
            img = layer.img
            if m == "normal":
                img = img.copy()
                img[..., 2] = BC.normal_z(img[..., :2])
                dec, nb = _codec(layer.img, "bc5", slice(0, 2))
                dec[..., 2] = BC.normal_z(dec[..., :2])
                row(m, "tiles bc5 (x, y; z rebuilt)", step, nb, Tiles.read(dec, *where), want, {"bake_s": bake_s})
                variants = [("tiles rgb8 (z rebuilt)", img, len(img) * 48)]
            elif m == "orm":
                dec, nb = _codec(layer.img, "bc7")
                row(m, "tiles bc7", step, nb, Tiles.read(dec, *where), want, {"bake_s": bake_s})
                d2, nb2 = _codec(layer.img, "bc5", slice(1, 3))
                d2, nb3 = _codec(d2, "bc4", slice(0, 1))
                row(m, "tiles bc5 (rough, metal) + bc4 (occl.)", step, nb2 + nb3, Tiles.read(d2, *where), want)
                d4, nb4 = _codec(layer.img, "bc5", slice(1, 3))
                row(m, "tiles bc5 (rough, metal only)", step, nb4, Tiles.read(d4, *where), want, cols=[1, 2])
                row(m, "tiles rgb8 (rough, metal only)", step, len(img) * 32, Tiles.read(img, *where), want,
                    cols=[1, 2])
                variants = [("tiles rgb8", img, len(img) * 48)]
                dec_best = dec
            else:
                dec, nb = _codec(layer.img, "bc7")
                row(m, "tiles bc7", step, nb, Tiles.read(dec, *where), want, {"bake_s": bake_s})
                variants = [("tiles rgb8", img, len(img) * 48)]
                dec_best = dec
            for name, im, nb in variants:
                row(m, name, step, nb, Tiles.read(im, *where), want)
            # flat tiles: one value + a size byte where every texel is within 2 of the tile's mean
            mean = layer.img.mean(1, keepdims=True)
            flat = (np.abs(layer.img - mean).max((1, 2)) <= 2.0)
            per_tile = 16
            base = dec if m == "normal" else dec_best
            mixed = np.where(flat[:, None, None], mean, base)
            if m == "normal":
                mixed = mixed.copy()
                mixed[..., 2] = BC.normal_z(mixed[..., :2])
            nb_ad = int(flat.sum()) * 4 + int((~flat).sum()) * (per_tile + 1)
            row(m, "adaptive (flat tiles as one value)", step, nb_ad, Tiles.read(mixed, *where), want,
                {"flat_tiles": float(flat.mean()), "tiles": int(len(flat))})
            del layer, where
        del P, D, V
    return {"texel_m": t, "surface_texels": surface_texels, "per_texel": per_texel, "test_points": int(len(te.p)),
            "rows": rows, "budget": budget(rows)}


def _texture_codec(parts: list[C.Part], te, codec: str) -> tuple[np.ndarray, int]:
    """The maps as a game loads them (block compressed, no mips), read at the test points."""
    dec: dict[int, np.ndarray] = {}
    nbytes = 0
    for pt in parts:
        if id(pt.texture) in dec:
            continue
        im = pt.texture.astype(np.float32)
        h, w = (im.shape[0] // 4) * 4, (im.shape[1] // 4) * 4
        im = im[:h, :w]
        blk = im.reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
        d, nb = _codec(blk, codec, slice(0, 2) if codec == "bc5" else slice(0, 3))
        if codec == "bc5":
            d[..., 2] = BC.normal_z(d[..., :2])
        nbytes += nb
        dec[id(pt.texture)] = d.reshape(h // 4, w // 4, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, 3)
    got = np.zeros((len(te.p), 3), np.float32)
    for j, pt in enumerate(parts):
        sel = te.part == j
        got[sel] = C.bilinear(dec[id(pt.texture)], te.uv[sel])
    return got, nbytes


def budget(rows: list[dict]) -> dict:
    """A whole surface brick (shape + colour + orm + normal) at cell = texel, from the measured rows: full quality
    (0.75 texel BC7 / BC5) and adaptive (flat tiles as one value), and with materials twice as fine as the shape."""
    def pick(m, store, step):
        for r in rows:
            if r["map"] == m and r["store"] == store and r["step"] == step:
                return r["b_per_brick"]
        return None

    out = {}
    for label, picks in {
        "full quality (0.75 texel)": [("colour", "tiles bc7", 0.75), ("orm", "tiles bc5 (rough, metal only)", 0.75),
                                      ("normal", "tiles bc5 (x, y; z rebuilt)", 0.75)],
        "texel-sized": [("colour", "tiles bc7", 1.0), ("orm", "tiles bc5 (rough, metal only)", 1.0),
                        ("normal", "tiles bc5 (x, y; z rebuilt)", 1.0)],
        "adaptive, texel-sized": [("colour", "adaptive (flat tiles as one value)", 1.0),
                                  ("orm", "adaptive (flat tiles as one value)", 1.0),
                                  ("normal", "adaptive (flat tiles as one value)", 1.0)],
    }.items():
        got = [pick(*p) for p in picks]
        if any(g is None for g in got):
            continue
        mats = [sum(g[i] for g in got) for i in range(2)]
        out[label] = {"materials_b": mats, "brick_b": [SHAPE_BYTES + x for x in mats],
                      "brick_b_materials_2x_finer": [SHAPE_BYTES + 4 * x for x in mats]}
    return out


def measure_store(maps: dict[str, list[C.Part]], folder: str | Path, test: int = 200_000, step: float = 0.75,
                  log=print) -> dict:
    """Import a prop as brick stores (``import_parts``), save it and score every map read back from the store
    (bit-exact BC tiles, the store's own lookups) against the textures, with bytes and read times."""
    from . import bricks as B

    t0 = time.perf_counter()
    asm = import_parts(maps, step=step, log=log)
    import_s = time.perf_counter() - t0
    dst = B.save(asm, folder)
    back = B.open_store(dst)
    te = C.sample(maps["colour"], test, np.random.default_rng(1))
    n = te.n.astype(np.float64)
    out: dict = {"import_s": import_s, "step": step, "disk_b": B.folder_bytes(dst), "parts": len(asm.refs),
                 "bricks": sum(len(r.levels[0]) for r in asm.refs), "tiles": sum(r.levels[0].ntiles for r in asm.refs),
                 "memory_b": sum(sum(r.nbytes(0).values()) for r in asm.refs),
                 "texture_rgb8_b": sum(x.shape[0] * x.shape[1] * 3 for m in MAPS
                                       for x in {id(pt.texture): pt.texture for pt in maps[m]}.values())}
    out["memory_b_per_brick"] = out["memory_b"] / out["bricks"]
    out["disk_b_per_brick"] = out["disk_b"] / out["bricks"]
    d = back.sample_sdf(te.p)
    out["surface_error_cells"] = float(np.percentile(np.abs(d), 99) / asm.refs[0].cell)
    reads = {}
    for name, m, cols in (("colour", "colour", [0, 1, 2]), ("roughmetal", "orm", [1, 2]), ("occlusion", "orm", [0]),
                          ("normal", "normal", [0, 1, 2])):
        want = np.zeros((len(te.p), 3), np.float32)
        for j, pt in enumerate(maps[m]):
            sel = te.part == j
            want[sel] = C.bilinear(pt.texture, te.uv[sel])
            if name == "normal":
                assert te.tri is not None and te.bary is not None
                want[sel] = facing_normals(pt, te.tri[sel], te.bary[sel], want[sel], B.facing_of(te.n[sel]),
                                           back.refs[j].tile_channels["normal"].encoding)
        t1 = time.perf_counter()
        got = back.sample(name, te.p, n)
        reads[name] = {**_psnr(got[:, :len(cols)], want[:, cols]), "read_us": (time.perf_counter() - t1) / len(te.p) * 1e6}
        if name == "normal":
            reads[name].update(_angle(got, want))
        log(f"{name:10s} {reads[name]['psnr_db']:6.2f} dB read {reads[name]['read_us']:.1f} us a point")
    out["reads"] = reads
    log(f"store: {out['bricks']:,} bricks, {out['memory_b_per_brick']:.0f} B a brick in memory, "
        f"{out['disk_b_per_brick']:.0f} B on disk; {out['memory_b'] / 1e6:.1f} MB against {out['texture_rgb8_b'] / 1e6:.1f} MB "
        f"of RGB8 textures")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunfx.unified.materials", description=__doc__.split("\n\n")[0])
    ap.add_argument("gltf", help="a .gltf with base colour, metallic-roughness, occlusion and normal textures")
    ap.add_argument("--out", help="write the JSON here")
    ap.add_argument("--test", type=int, default=500_000)
    ap.add_argument("--per-texel", type=int, default=2, help="bake grid samples along one texture texel")
    ap.add_argument("--steps", type=float, nargs="+", default=[1.0, 0.75])
    ap.add_argument("--store", help="instead: import the prop as brick stores, save them in this folder and score "
                                    "reads from the store against the textures")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    if a.store:
        result = measure_store(load_maps(a.gltf), a.store, test=a.test, log=lambda s: print(s, file=sys.stderr))
        result["prop"] = Path(a.gltf).stem
        result["seconds"] = time.perf_counter() - t0
        text = json.dumps(result, indent=1)
        if a.out:
            Path(a.out).write_text(text + "\n")
        else:
            print(text)
        return 0
    result = measure(load_maps(a.gltf), test=a.test, per_texel=a.per_texel, steps=tuple(a.steps),
                     log=lambda s: print(s, file=sys.stderr))
    result["prop"] = Path(a.gltf).stem
    result["seconds"] = time.perf_counter() - t0
    text = json.dumps(result, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    else:
        print(text)
    return 0



# -- a textured prop as brick stores -------------------------------------------------------------------------------
def exact_mesh_distance(part: C.Part, device: str | None = None):
    """The signed distance to a triangle mesh: the closest point on its triangles through a BVH (Warp's
    ``mesh_query_point_sign_normal``: the sign from the angle-weighted pseudo-normal there, exact for a closed
    mesh; an open one gets the side it faces). Replaces :func:`mesh_distance`'s nearest surface sample, whose
    error of up to a quarter cell rippled the normals (Orrun Render FR3: the close-up "weave")."""
    import warp as wp

    wp.init()
    dev = wp.get_device(device)
    pts = np.asarray(part.points, np.float64)
    ctr = 0.5 * (pts.min(0) + pts.max(0))  # mesh and queries both centred in float64, then float32: keeps precision
    mesh = wp.Mesh(points=wp.array((pts - ctr).astype(np.float32), dtype=wp.vec3, device=dev),
                   indices=wp.array(np.asarray(part.tris, np.int32).ravel(), dtype=int, device=dev))
    big = float(np.linalg.norm(pts.max(0) - pts.min(0))) * 4 + 1.0

    return _MeshDistance(mesh, ctr, big, dev)


class _MeshDistance:
    """``exact_mesh_distance``'s callable: holds the Warp mesh (alive as long as the function is) and its centre."""

    def __init__(self, mesh, ctr: np.ndarray, big: float, dev):
        self.mesh, self.ctr, self.big, self.dev = mesh, ctr, big, dev

    def __call__(self, p: np.ndarray) -> np.ndarray:
        import warp as wp

        p = np.asarray(p, np.float64)
        out = np.empty(len(p))
        for a in range(0, len(p), 4_000_000):
            q = p[a:a + 4_000_000]
            qp = wp.array((q - self.ctr).astype(np.float32), dtype=wp.vec3, device=self.dev)
            d = wp.zeros(len(q), dtype=float, device=self.dev)
            wp.launch(_kernels(), len(q), [self.mesh.id, qp, self.big, d], device=self.dev)
            out[a:a + len(q)] = d.numpy()
        return out


@functools.cache
def _kernels():  # built on first use, so importing this module needs no Warp
    import warp as wp

    @wp.kernel
    def mesh_distance_kernel(mesh: wp.uint64, q: wp.array(dtype=wp.vec3), big: float, out: wp.array(dtype=float)):
        i = wp.tid()
        p = q[i]
        r = wp.mesh_query_point_sign_normal(mesh, p, big)
        # Warp's kernel language: the query result's fields exist on the device type, not in Warp's Python stubs
        if r.result:  # ty: ignore[missing-attribute]
            c = wp.mesh_eval_position(mesh, r.face, r.u, r.v)  # ty: ignore[missing-attribute]
            out[i] = r.sign * wp.length(p - c)  # ty: ignore[missing-attribute]
        else:
            out[i] = big

    return mesh_distance_kernel


def mesh_distance(part: C.Part, spacing: float, seed: int = 0):
    """An approximate signed distance to a triangle mesh: the nearest of dense surface samples (``spacing`` apart,
    so within about ``spacing / 2``), signed by that sample's face normal. Open or double-sided meshes get the
    sign of the side they face. A stand-in until an exact mesh distance (a BVH) is in the core."""
    from scipy.spatial import KDTree

    area = C.surface_area([part])
    n = int(min(max(area / spacing**2 * 2, 1000), 30_000_000))
    s = C.sample([part], n, np.random.default_rng(seed))
    tree = KDTree(s.p)
    # a coarse tree first: points more than 4 coarse spacings out (coarser levels, clamped by the band anyway)
    # take its answer; nearer ones search the fine tree only within a bound, which keeps every query short
    m = min(n, 100_000)
    pick = np.random.default_rng(seed + 1).choice(n, m, replace=False)
    coarse = KDTree(s.p[pick])
    gap = float(np.sqrt(area / m))  # spacing of the coarse samples

    def distance(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64)
        out = np.empty(len(p))
        for a in range(0, len(p), 1_000_000):
            q = p[a:a + 1_000_000]
            dc, ic = coarse.query(q, workers=-1)
            i = pick[ic]
            d = dc.copy()
            lo = 0.0
            for hi in (gap, 2 * gap, 4 * gap):  # a bounded search per band of the coarse answer
                near = np.nonzero((dc >= lo) & (dc < hi))[0]
                lo = hi
                if not len(near):
                    continue
                dn, inn = tree.query(q[near], distance_upper_bound=hi + gap, workers=-1)
                ok = np.isfinite(dn)
                d[near[ok]], i[near[ok]] = dn[ok], inn[ok]
            sign = np.where(((q - s.p[i]) * s.n[i]).sum(1) < 0, -1.0, 1.0)
            out[a:a + 1_000_000] = sign * d
        return out

    return distance


def _vertex_tangents(part: C.Part) -> np.ndarray:
    """(n, 4) vertex tangents + bitangent sign from the UVs (per-face dP/du summed per vertex), for meshes
    without glTF tangents."""
    a, b, c = (part.points[part.tris[:, k]] for k in range(3))
    ua, ub, uc = (part.uv[part.tris[:, k]] for k in range(3))
    e1, e2, d1, d2 = b - a, c - a, ub - ua, uc - ua
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    inv = np.where(np.abs(det) > 1e-30, 1 / np.where(det == 0, 1, det), 0)[:, None]
    tu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * inv
    tv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * inv
    T, Bv = np.zeros_like(part.points), np.zeros_like(part.points)
    for k in range(3):
        np.add.at(T, part.tris[:, k], tu)
        np.add.at(Bv, part.tris[:, k], tv)
    if part.normals is not None:
        n = part.normals
    else:  # summed face normals, as shading_frames uses (not cross(T, B), whose sign would follow the UVs)
        n = np.zeros_like(part.points)
        for k in range(3):
            np.add.at(n, part.tris[:, k], np.cross(e1, e2))
    w = np.where((np.cross(n, T) * Bv).sum(1) < 0, -1.0, 1.0)
    return np.concatenate([T, w[:, None]], 1)


def shading_frames(part: C.Part, tri: np.ndarray, bary: np.ndarray):
    """Mesh normal, tangent and bitangent (each (m, 3), world) at points given by triangle and barycentrics:
    vertex normals and tangents interpolated (face normals and UV tangents where the file has none)."""
    tv = part.tris[tri]
    a, b, c = (part.points[tv[:, k]] for k in range(3))
    if part.normals is not None:
        n = sum(bary[:, k:k + 1] * part.normals[tv[:, k]] for k in range(3))
    else:
        n = np.cross(b - a, c - a)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    tg = part.tangents if part.tangents is not None else _vertex_tangents(part)
    t = sum(bary[:, k:k + 1] * tg[tv[:, k], :3] for k in range(3))
    t = t - (t * n).sum(1, keepdims=True) * n
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-30)
    w = np.where(tg[tv[:, 0], 3] < 0, -1.0, 1.0)[:, None]
    return n, t, np.cross(n, t) * w


def facing_normals(part: C.Part, tri: np.ndarray, bary: np.ndarray, values: np.ndarray,
                   facing: np.ndarray, frame: str = "normal") -> np.ndarray:
    """Normal-map texels (m, 3) 0..255 in the mesh's tangent frame -> the brick store's facing frame, 0..255.
    The true normal ``N = normalize(x T + y B + z n)`` (glTF: ``v / 255 * 2 - 1``); with ``n`` the mesh normal and
    ``(a_u, a_v)`` the facing's in-plane axes, ``T_f = normalize(e_au - (n . e_au) n)``, ``B_f = n x T_f``, stored
    as ``(N . T_f, N . B_f, N . n)`` mapped by ``(v + 1) * 127.5`` (BC5 keeps the first two; z is rebuilt).
    ``frame="normal-axis"``: ``N`` in the facing's own axes instead, ``(N . e_au, N . e_av, N . e_f)`` with ``e_f``
    the facing direction: the read needs no surface normal, so it can't inherit the field normal's difference from
    the mesh's vertex normal (SciFi Helmet: 7.8 deg median) or its rounding ripple (Orrun Render FR3)."""
    n, t, b = shading_frames(part, tri, bary)
    x = np.asarray(values, np.float64) / 255 * 2 - 1
    N = x[:, :1] * t + x[:, 1:2] * b + x[:, 2:3] * n
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    if frame == "normal-axis":
        f = np.asarray(facing, np.int64)
        ax = np.array([[1, 2], [0, 2], [0, 1]])[f // 2]
        rr = np.arange(len(f))
        sgn = np.where(f % 2 == 0, 1.0, -1.0)
        out = np.stack([N[rr, ax[:, 0]], N[rr, ax[:, 1]], sgn * N[rr, f // 2]], 1)
        return ((np.clip(out, -1, 1) + 1) * 127.5).astype(np.float32)
    au = np.array([1, 0, 0])[np.asarray(facing) // 2]  # first in-plane axis: y for x facings, else x
    e = np.eye(3)[au]
    tf = e - (e * n).sum(1, keepdims=True) * n
    tf /= np.maximum(np.linalg.norm(tf, axis=1, keepdims=True), 1e-30)
    bf = np.cross(n, tf)
    out = np.stack([(N * tf).sum(1), (N * bf).sum(1), (N * n).sum(1)], 1)
    return ((np.clip(out, -1, 1) + 1) * 127.5).astype(np.float32)


def part_store(part: C.Part, cell: float, name: str = "", seed: int = 0, use_native: bool | None = None,
               edges: float | None = None):
    """One mesh as a brick store from the exact mesh distance (``meshsdf``): built by the compiled core, or
    without it by the numpy twin (same bits) for small meshes and Warp's BVH (:func:`exact_mesh_distance`) for
    big ones. ``edges`` as in ``BrickStore.from_distance`` (None: no sharp-edge cells)."""
    from . import bricks as B
    from . import meshsdf

    lo, hi = part.points.min(0), part.points.max(0)
    V, T = meshsdf.weld(part.points, part.tris)
    if not len(T):  # every triangle collapsed when welded: the sampled distance, as before
        return B.BrickStore.from_distance(mesh_distance(part, cell / 2, seed=seed), (lo, hi), cell, name=name,
                                          edges=None, use_native=use_native)
    if native.wants("brick_build", use_native):
        dist = meshsdf.distance(part.points, part.tris, use_native=use_native)[0] if edges is not None else None
        return B.BrickStore.from_distance(dist, (lo, hi), cell, name=name, edges=edges, program=meshsdf.program(0),
                                          meshes=[(V, T)], use_native=use_native)
    if len(part.tris) <= meshsdf.TWIN_MAX:
        dist = meshsdf.distance(part.points, part.tris, use_native=use_native)[0]
    else:
        dist = exact_mesh_distance(part)
    return B.BrickStore.from_distance(dist, (lo, hi), cell, name=name, edges=edges, use_native=use_native)


def import_parts(maps: dict[str, list[C.Part]], step: float = 0.75, per_texel: int = 2, r: int = 8,
                 log=lambda _s: None, edges: float | None = None, normal_frame: str = "normal-axis"):
    """Each mesh of a prop as its own brick store (its own tiles: what kept Flight Helmet 3.4 dB better), placed
    in one assembly store by identity instances. The brick cell is chosen so an r x r tile's texel is ``step``
    texture texels; colour (BC7, sRGB), roughness + metal (BC5), occlusion (BC4) and normals (BC5) are baked from
    the textures by least squares. The shape is the exact distance to the triangles (:func:`exact_mesh_distance`);
    ``edges`` (degrees, None for off) stores sharp-edge planes. Normals are stored in ``normal_frame``
    (:func:`facing_normals`; "normal-axis" by default, which a renderer reads without the surface normal)."""
    from . import bricks as B

    parts = maps["colour"]
    t = C.texel_size(parts)
    cell = step * t * r / B.BRICK
    assembly = B.BrickStore(np.zeros(3), cell, dense_top=False, name="assembly")
    for j, part in enumerate(parts):
        st = part_store(part, cell, name=part.name or f"part{j}", seed=j, edges=edges)
        origin = st.origin
        for name, codec, enc, pick in (("colour", "bc7", "srgb", None), ("roughmetal", "bc5", "linear", (1, 2)),
                                       ("occlusion", "bc4", "linear", (0,)), ("normal", "bc5", normal_frame, None)):
            src = maps["orm" if pick is not None else name][j]
            P, D, V, T, W = raster([src], step * t / per_texel, origin, where=True)
            if name == "normal":  # into the facing frame: a renderer has no UVs or mesh tangents
                V = facing_normals(src, T, W, V, D.astype(np.int64) % DIRS, normal_frame)
            if pick is not None:
                V = V[:, list(pick)]
            st.bake_tiles(B.TileChannel(name, codec, r, enc, (255.0, 255.0, 255.0) if name == "occlusion" else
                                        (128.0, 128.0, 255.0) if name == "normal" else (128.0, 128.0, 128.0)),
                          P.astype(np.float64) + origin, D.astype(np.int64) % DIRS, V)
        log(f"part {j} {st.name}: {len(st.levels[0]):,} bricks, {st.levels[0].ntiles:,} tiles")
        assembly.instance(st, np.eye(3, 4)[None])
    return assembly


if __name__ == "__main__":
    sys.exit(main())
