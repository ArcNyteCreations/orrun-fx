"""Minimal OpenEXR writer: scanline, uncompressed, 32-bit float R, G, B (no extra dependency).

Writes the ``chromaticities`` attribute, so tools such as Blender and Nuke know whether the pixels are
linear Rec.709 or ACEScg.
"""

from __future__ import annotations

import struct

import numpy as np

from .spectral import ACESCG_CHROMATICITIES

REC709_CHROMATICITIES = (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290)


def _attr(name: str, kind: str, data: bytes) -> bytes:
    return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(data)) + data


def write_exr(path, img: np.ndarray, space: str = "acescg") -> None:
    """Save an (h, w, 3) float image. ``space`` is ``acescg`` or ``srgb`` (linear Rec.709)."""
    img = np.ascontiguousarray(img, dtype=np.float32)
    h, w, _ = img.shape
    chroma = ACESCG_CHROMATICITIES if space == "acescg" else REC709_CHROMATICITIES
    channels = b"".join(c.encode() + b"\0" + struct.pack("<iBBBBii", 2, 0, 0, 0, 0, 1, 1) for c in "BGR") + b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = (struct.pack("<ii", 20000630, 2)
              + _attr("channels", "chlist", channels)
              + _attr("chromaticities", "chromaticities", struct.pack("<8f", *chroma))
              + _attr("compression", "compression", b"\0")
              + _attr("dataWindow", "box2i", box)
              + _attr("displayWindow", "box2i", box)
              + _attr("lineOrder", "lineOrder", b"\0")
              + _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
              + _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
              + _attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
              + b"\0")
    line_bytes = 3 * w * 4
    first = len(header) + 8 * h
    offsets = struct.pack(f"<{h}Q", *[first + y * (8 + line_bytes) for y in range(h)])
    with open(path, "wb") as f:
        f.write(header + offsets)
        for y in range(h):
            row = img[y]
            f.write(struct.pack("<ii", y, line_bytes))
            f.write(row[:, 2].tobytes() + row[:, 1].tobytes() + row[:, 0].tobytes())


def _zip_block(raw: bytes) -> bytes:
    """OpenEXR ZIP compression of one block: split even/odd bytes, delta predictor, zlib."""
    import zlib  # noqa: PLC0415

    a = np.frombuffer(raw, dtype=np.uint8)
    t = np.concatenate([a[0::2], a[1::2]]).astype(np.int16)
    if len(t) > 1:
        t[1:] = (t[1:] - t[:-1] + 128) & 255
    return zlib.compress(t.astype(np.uint8).tobytes(), 6)


def write_multilayer(path, channels: dict[str, np.ndarray], space: str = "srgb",
                     strings: dict[str, str] | None = None, compress: bool = True) -> None:
    """Save named float32 channels, each (h, w), as one scanline OpenEXR (ZIP, 16 lines a block) with
    chromaticities for ``space`` and extra string attributes (e.g. Cryptomatte manifests). Channel names
    like ``ViewLayer.Combined.R`` make it a multilayer file for Blender and Nuke."""
    names = sorted(channels, key=lambda n: n.encode())
    h, w = np.asarray(channels[names[0]]).shape[:2]
    data = [np.ascontiguousarray(channels[n], dtype=np.float32).reshape(h, w) for n in names]
    chroma = ACESCG_CHROMATICITIES if space == "acescg" else REC709_CHROMATICITIES
    chlist = b"".join(n.encode() + b"\0" + struct.pack("<iBBBBii", 2, 0, 0, 0, 0, 1, 1) for n in names) + b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    lines = 16 if compress else 1
    attrs = [
        _attr("channels", "chlist", chlist),
        _attr("chromaticities", "chromaticities", struct.pack("<8f", *chroma)),
        _attr("compression", "compression", bytes([3 if compress else 0])),
        _attr("dataWindow", "box2i", box),
        _attr("displayWindow", "box2i", box),
        _attr("lineOrder", "lineOrder", b"\0"),
        _attr("pixelAspectRatio", "float", struct.pack("<f", 1.0)),
        _attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0)),
        _attr("screenWindowWidth", "float", struct.pack("<f", 1.0)),
    ]
    attrs += [_attr(k, "string", v.encode("utf-8")) for k, v in sorted((strings or {}).items())]
    header = struct.pack("<ii", 20000630, 2) + b"".join(attrs) + b"\0"
    blocks = []
    for y0 in range(0, h, lines):
        y1 = min(y0 + lines, h)
        raw = b"".join(d[y].tobytes() for y in range(y0, y1) for d in data)
        if compress:
            z = _zip_block(raw)
            payload = z if len(z) < len(raw) else raw
        else:
            payload = raw
        blocks.append(struct.pack("<ii", y0, len(payload)) + payload)
    first = len(header) + 8 * len(blocks)
    offsets, pos = [], first
    for b in blocks:
        offsets.append(pos)
        pos += len(b)
    with open(path, "wb") as f:
        f.write(header + struct.pack(f"<{len(blocks)}Q", *offsets))
        for b in blocks:
            f.write(b)
