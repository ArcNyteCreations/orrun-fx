# SPDX-License-Identifier: GPL-3.0-or-later
"""U1 colour gate measurement (docs/UNIFIED_FIELD.md "Colour test"): the glTF reader, the two colour stores and
their byte counts, on a small textured cube written here (no downloaded assets)."""

import json

import numpy as np
import pytest
from PIL import Image

from orrunfx.unified import colour as C

# a unit cube: 6 faces, 4 own corners each (so every face has its own UV square in a 3x2 atlas)
_FACES = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
          ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]


def _cube(tex_size=96):
    P, UV, T = [], [], []
    for f, (n, a, b) in enumerate(_FACES):
        n, a, b = (np.array(v, float) for v in (n, a, b))
        c0 = 0.5 * n - 0.5 * a - 0.5 * b
        base = len(P)
        P += [c0, c0 + a, c0 + a + b, c0 + b]
        u0, v0 = (f % 3) / 3, (f // 3) / 2
        UV += [(u0, v0), (u0 + 1 / 3, v0), (u0 + 1 / 3, v0 + 0.5), (u0, v0 + 0.5)]
        T += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    yy, xx = np.mgrid[0:tex_size, 0:tex_size]
    tex = np.stack([(xx * 255 // tex_size), (yy * 255 // tex_size), ((xx // 6 + yy // 6) % 2) * 200], -1)
    return C.Part(np.array(P), np.array(T), np.array(UV), tex.astype(np.uint8), "cube")


@pytest.fixture(scope="module")
def result():
    return C.measure([_cube()], train=400_000, test=40_000, texel_steps=(1.0, 2.0), tile_res=(4,),
                     voxel_steps=(1.0, 2.0), texture_factors=(1, 2), fitted_brick=(8,))


def test_reader_places_parts_with_node_transforms(tmp_path):
    cube = _cube(16)
    pos = cube.points.astype(np.float32).tobytes()
    uv = cube.uv.astype(np.float32).tobytes()
    idx = cube.tris.astype(np.uint16).tobytes()
    (tmp_path / "c.bin").write_bytes(pos + uv + idx)
    Image.fromarray(cube.texture).save(tmp_path / "c.png")
    n = len(cube.points)
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
             {"buffer": 0, "byteOffset": len(pos), "byteLength": len(uv)},
             {"buffer": 0, "byteOffset": len(pos) + len(uv), "byteLength": len(idx)}]
    acc = [{"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3"},
           {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC2"},
           {"bufferView": 2, "componentType": 5123, "count": cube.tris.size, "type": "SCALAR"}]
    g = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
         "nodes": [{"translation": [10, 0, 0], "children": [1]}, {"mesh": 0, "scale": [2, 2, 2]}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
         "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
         "textures": [{"source": 0}], "images": [{"uri": "c.png"}], "buffers": [{"uri": "c.bin"}],
         "bufferViews": views, "accessors": acc}
    (tmp_path / "c.gltf").write_text(json.dumps(g))
    (part,) = C.load_gltf(tmp_path / "c.gltf")
    np.testing.assert_allclose(part.points, cube.points * 2 + [10, 0, 0], atol=1e-6)
    np.testing.assert_array_equal(part.tris, cube.tris)
    np.testing.assert_array_equal(part.texture, cube.texture)
    assert C.surface_area([part]) == pytest.approx(24.0)


def test_texel_size_and_texture_bytes():
    cube = _cube(96)
    # each face (1 m2) gets a 32 x 48 texel square of the 96 x 96 atlas
    assert C.texel_size([cube]) == pytest.approx(1 / np.sqrt(32 * 48))
    assert C.texture_bytes([cube]) == 96 * 96 * 3


def _row(result, store, step):
    (r,) = [r for r in result["rows"] if r["store"] == store and r["step"] == step]
    return r


def test_stores_count_their_bytes(result):
    flat = _row(result, "flat layer 4x4", 1.0)
    assert flat["bytes"] == flat["tiles"] * 4 * 4 * 3
    vox = _row(result, "per voxel", 1.0)
    assert vox["bytes"] == vox["bricks"] * 512 * 3
    assert _row(result, "texture", 2.0)["bytes"] == 48 * 48 * 3


def test_accuracy_follows_detail(result):
    """The texture is the reference; a re-bake at the same size loses a little; every store gets better with
    detail; on sharp-edged faces the flat layer beats colour per voxel at no more bytes (per voxel blends the two
    faces meeting at an edge)."""
    assert _row(result, "texture", 1.0)["psnr_db"] > 100
    assert 15 < _row(result, "texture re-baked", 1.0)["psnr_db"] < 100
    for store in ("flat layer 4x4", "fitted layer 8", "per voxel"):
        assert _row(result, store, 1.0)["psnr_db"] > _row(result, store, 2.0)["psnr_db"]
    flat, vox = _row(result, "flat layer 4x4", 1.0), _row(result, "per voxel", 1.0)
    assert flat["bytes"] <= vox["bytes"] and flat["psnr_db"] > vox["psnr_db"]


def test_render_draws_the_front_faces():
    cube = _cube()
    s = C.sample([cube], 200_000, np.random.default_rng(0))
    img = C.render(s.p, s.c, s.n, 128, view=(1.0, 0.7, 0.5), up=(0.0, 0.0, 1.0))
    drawn = np.any(img != 24, axis=2)
    assert img.shape == (128, 128, 3) and 0.3 < drawn.mean() < 0.95
