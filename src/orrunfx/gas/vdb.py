# SPDX-License-Identifier: GPL-3.0-or-later
"""OpenVDB file writer in plain Python and numpy (no OpenVDB library needed).

Writes float and vec3 grids as standard ``Tree_*_5_4_3`` trees (file format 224, read by OpenVDB 7 and
later: Blender, Houdini, Cycles, Arnold, RenderMan, Karma, EmberGen...). Our sparse grid's 8^3 tiles are
OpenVDB leaf nodes already, so a grid is written tile by tile: no dense copy, no conversion.

Values use OpenVDB's active-mask compression: a voxel is active when its value is not zero (fog
volumes: zero is empty air), and only active values are stored. Several grids (density, temperature,
flame, velocity) go into one file per frame, which Blender loads as one volume object.

The layout follows OpenVDB's documented stream format (``Archive::write``): header, file metadata,
then per grid a descriptor, its offsets, compression flags, metadata, transform, tree topology (root ->
32^3 internal -> 16^3 internal -> 8^3 leaves) and the leaf value buffers.
"""

from __future__ import annotations

import hashlib
import io
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FILE_VERSION = 224
LIBRARY_VERSION = (10, 0)
MAGIC = 0x56444220
COMPRESS_ACTIVE_MASK = 0x2
NO_MASK_OR_INACTIVE_VALS = 0


@dataclass
class VdbGrid:
    """One grid: ``tiles`` (n, 3) leaf coordinates in leaves (voxel = tile * 8 + local), ``blocks`` (n, 8, 8, 8)
    floats or (n, 8, 8, 8, 3) vectors indexed [x, y, z]. Voxel (i, j, k) has its centre at
    ``translation + (i, j, k) * voxel_size``."""

    name: str
    tiles: np.ndarray
    blocks: np.ndarray
    voxel_size: float
    translation: tuple = (0.0, 0.0, 0.0)
    grid_class: str = "fog volume"
    threshold: float = 0.0  # values with |v| <= threshold become empty air
    metadata: dict = field(default_factory=dict)

    @property
    def is_vector(self) -> bool:
        return self.blocks.ndim == 5


def _string(b: io.BytesIO, s: str) -> None:
    data = s.encode("utf-8")
    b.write(struct.pack("<I", len(data)))
    b.write(data)


def _meta(b: io.BytesIO, items: dict) -> None:
    """MetaMap: count, then name, type name, byte size and value per entry."""
    b.write(struct.pack("<I", len(items)))
    for name, value in items.items():
        _string(b, name)
        if isinstance(value, str):
            kind, raw = "string", value.encode("utf-8")
        elif isinstance(value, bool):
            kind, raw = "bool", struct.pack("<?", value)
        elif isinstance(value, int):
            kind, raw = "int64", struct.pack("<q", value)
        elif isinstance(value, float):
            kind, raw = "double", struct.pack("<d", value)
        elif isinstance(value, tuple) and len(value) == 3 and all(isinstance(x, int) for x in value):
            kind, raw = "vec3i", struct.pack("<3i", *value)
        elif isinstance(value, tuple) and len(value) == 3:
            kind, raw = "vec3d", struct.pack("<3d", *value)
        else:
            raise TypeError(f"metadata {name!r}: unsupported value {value!r}")
        _string(b, kind)
        b.write(struct.pack("<I", len(raw)))
        b.write(raw)


def _mask_bytes(bits: np.ndarray) -> bytes:
    """A NodeMask as stored: bit n in 64-bit word n // 64, least significant bit first, little-endian."""
    return np.packbits(bits.astype(np.uint8).reshape(-1), bitorder="little").tobytes()


class _Node:
    __slots__ = ("origin", "children", "leaf")

    def __init__(self, origin):
        self.origin = origin
        self.children: dict[int, _Node] = {}
        self.leaf = None  # (mask bits (512,), active values array)


def _offset(local: np.ndarray, child_total: int, log2dim: int) -> int:
    """InternalNode::coordToOffset for a coordinate relative to the node origin."""
    dim = 1 << log2dim
    x, y, z = ((local & ((dim << child_total) - 1)) >> child_total).tolist()
    return (x << (2 * log2dim)) + (y << log2dim) + z


def _tree(grid: VdbGrid) -> dict[tuple, _Node]:
    """Root children (32^3-tile internal nodes) keyed by origin, holding 16^3 nodes holding leaves."""
    blocks = np.asarray(grid.blocks, dtype=np.float32)
    tiles = np.asarray(grid.tiles, dtype=np.int64).reshape(-1, 3)
    if not len(tiles):  # an empty grid (smoke before the first frame cooks): a valid file with no voxels
        return {}
    mag = np.linalg.norm(blocks, axis=-1) if grid.is_vector else np.abs(blocks)
    active = mag > grid.threshold
    keep = active.reshape(len(tiles), -1).any(axis=1)
    roots: dict[tuple, _Node] = {}
    for t, block, act in zip(tiles[keep], blocks[keep], active[keep], strict=True):
        origin = t * 8
        r = tuple((origin & ~4095).tolist())
        node5 = roots.setdefault(r, _Node(np.array(r)))
        o5 = _offset(origin - node5.origin, 7, 5)
        node4 = node5.children.get(o5)
        if node4 is None:
            node4 = node5.children[o5] = _Node(origin & ~127)
        o4 = _offset(origin - node4.origin, 3, 4)
        leaf = node4.children[o4] = _Node(origin)
        flat_act = act.reshape(-1)  # [x, y, z] C order = VDB leaf offset order
        values = block.reshape(512, -1)[flat_act] if grid.is_vector else block.reshape(-1)[flat_act]
        leaf.leaf = (flat_act, np.ascontiguousarray(values, dtype="<f4"))
    return roots


def _internal_topology(b: io.BytesIO, node: _Node, log2dim: int) -> None:
    n = 1 << (3 * log2dim)
    child = np.zeros(n, dtype=bool)
    child[list(node.children)] = True
    b.write(_mask_bytes(child))  # child mask
    b.write(_mask_bytes(np.zeros(n, dtype=bool)))  # value mask: no active tiles
    b.write(struct.pack("<b", NO_MASK_OR_INACTIVE_VALS))  # every tile value is the background
    for off in sorted(node.children):
        c = node.children[off]
        if c.leaf is not None:
            b.write(_mask_bytes(c.leaf[0]))  # leaf topology = its value mask
        else:
            _internal_topology(b, c, 4)


def _leaves(node: _Node):
    for off in sorted(node.children):
        c = node.children[off]
        if c.leaf is not None:
            yield c
        else:
            yield from _leaves(c)


def _grid_bytes(b: io.BytesIO, grid: VdbGrid) -> None:
    """Everything after the grid descriptor: compression, metadata, transform, topology, buffers.

    Returns nothing; writes at the stream's position, which ``write_vdb`` tracks for the offsets."""
    roots = _tree(grid)
    b.write(struct.pack("<I", COMPRESS_ACTIVE_MASK))
    lo, hi, count = _bounds(roots)
    meta = {"class": grid.grid_class, "name": grid.name, "file_bbox_min": lo, "file_bbox_max": hi,
            "file_voxel_count": count, "is_local_space": False, "is_saved_as_half_float": False}
    if grid.is_vector:
        meta["vector_type"] = "invariant"
    meta.update(grid.metadata)
    _meta(b, meta)
    # transform: a uniform scale plus translation (voxel centres at integer index coordinates)
    _string(b, "UniformScaleTranslateMap")
    b.write(struct.pack("<3d", *grid.translation))
    v = float(grid.voxel_size)
    # ScaleTranslateMap stores translation, scale, voxel size, 1/scale, 1/scale^2, 1/(2 scale)
    for x in (v, v, 1.0 / v, 1.0 / (v * v), 0.5 / v):
        b.write(struct.pack("<3d", x, x, x))
    # topology
    b.write(struct.pack("<i", 1))  # buffer count
    b.write(struct.pack("<3f", 0.0, 0.0, 0.0) if grid.is_vector else struct.pack("<f", 0.0))  # background
    order = sorted(roots)  # std::map<Coord> order: x, then y, then z
    b.write(struct.pack("<II", 0, len(order)))  # root tiles, root children
    for key in order:
        b.write(struct.pack("<3i", *key))
        _internal_topology(b, roots[key], 5)
    return roots, order


def _bounds(roots) -> tuple[tuple, tuple, int]:
    mins, maxs, count = [], [], 0
    for node5 in roots.values():
        for leaf in _leaves(node5):
            act = leaf.leaf[0].reshape(8, 8, 8)
            ijk = np.argwhere(act) + leaf.origin
            mins.append(ijk.min(0))
            maxs.append(ijk.max(0))
            count += int(act.sum())
    if not mins:
        return (0, 0, 0), (0, 0, 0), 0
    return tuple(int(v) for v in np.min(mins, 0)), tuple(int(v) for v in np.max(maxs, 0)), count


def vdb_bytes(grids: list[VdbGrid], creator: str = "Orrun FX") -> bytes:
    """The bytes of a .vdb file holding ``grids``."""
    names = [g.name for g in grids]
    if len(set(names)) != len(names):
        raise ValueError("grid names must be unique in one file")
    b = io.BytesIO()
    b.write(struct.pack("<q", MAGIC))
    b.write(struct.pack("<III", FILE_VERSION, *LIBRARY_VERSION))
    b.write(struct.pack("<b", 1))  # has grid offsets
    uuid = b"\x00" * 36  # filled once the content hash is known (repeatable files)
    uuid_pos = b.tell()
    b.write(uuid)
    _meta(b, {"creator": creator})
    b.write(struct.pack("<i", len(grids)))
    for grid in grids:
        _string(b, grid.name)
        _string(b, "Tree_vec3s_5_4_3" if grid.is_vector else "Tree_float_5_4_3")
        _string(b, "")  # instance parent
        offsets_pos = b.tell()
        b.write(struct.pack("<3q", 0, 0, 0))
        grid_pos = b.tell()
        roots, order = _grid_bytes(b, grid)
        block_pos = b.tell()
        for key in order:
            for leaf in _leaves(roots[key]):
                bits, values = leaf.leaf
                b.write(_mask_bytes(bits))
                b.write(struct.pack("<b", NO_MASK_OR_INACTIVE_VALS))
                b.write(values.tobytes())
        end_pos = b.tell()
        b.seek(offsets_pos)
        b.write(struct.pack("<3q", grid_pos, block_pos, end_pos))
        b.seek(end_pos)
    data = bytearray(b.getvalue())
    h = hashlib.sha256(bytes(data)).hexdigest()
    tag = f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-a{h[17:20]}-{h[20:32]}".encode("ascii")
    data[uuid_pos:uuid_pos + 36] = tag
    return bytes(data)


def write_vdb(path: str | Path, grids: list[VdbGrid], creator: str = "Orrun FX") -> Path:
    """Write ``grids`` to ``path`` (atomically: a reader never sees half a file)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_bytes(vdb_bytes(grids, creator))
    tmp.replace(p)
    return p


def grids_from_tilegrid(grid, channels: dict[str, str], translation_offset: float = 0.5,
                        threshold: float = 1.0e-6) -> list[VdbGrid]:
    """VdbGrids from a ``TileGrid``: ``channels`` maps field name -> grid name in the file. The special
    field name ``"velocity"`` writes the staggered u, v, w as one cell-centred vec3 grid."""
    tiles = grid.active_tiles()
    trans = tuple(float(v) for v in grid.origin + translation_offset * grid.dx)
    out = []
    for field_name, grid_name in channels.items():
        if field_name == "velocity":
            blocks = np.stack([_centred(grid, c, a) for a, c in enumerate(("u", "v", "w"))], -1)
            out.append(VdbGrid(grid_name, tiles, blocks, grid.dx, trans, grid_class="unknown", threshold=threshold))
        else:
            blocks = grid.tile_values(field_name)
            out.append(VdbGrid(grid_name, tiles, blocks, grid.dx, trans, threshold=threshold))
    return out


def _centred(grid, name: str, axis: int) -> np.ndarray:
    """A staggered velocity component averaged to voxel centres, as (n, 8, 8, 8) tile blocks."""
    if hasattr(grid, "centre_component"):  # the simkit engine (gas.vk) runs its own kernel
        return grid.centre_component(name, axis)
    import warp as wp

    from .ops import k_centre_component

    out = grid.add_field("_export")
    wp.launch(k_centre_component, grid.threads, [grid.view, grid[name], axis, out], device=grid.device)
    return grid.tile_values("_export")


class _Reader:
    def __init__(self, data: bytes):
        self.d = data
        self.p = 0

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.p + size > len(self.d):
            raise ValueError("this VDB file is cut short")
        out = struct.unpack_from(fmt, self.d, self.p)
        self.p += size
        return out

    def string(self) -> str:
        (n,) = self.take("<I")
        return self.raw(n).decode("utf-8", "replace")

    def raw(self, n: int) -> bytes:
        if n < 0 or self.p + n > len(self.d):
            raise ValueError("this VDB file is cut short")
        s = self.d[self.p:self.p + n]
        self.p += n
        return s

    def meta(self) -> dict:
        (count,) = self.take("<I")
        out = {}
        for _ in range(count):
            name, kind = self.string(), self.string()
            (size,) = self.take("<I")
            raw = self.raw(size)
            fmt = {"string": None, "bool": "<?", "int64": "<q", "int32": "<i", "double": "<d", "float": "<f",
                   "vec3i": "<3i", "vec3d": "<3d", "vec3s": "<3f"}.get(kind, "raw")
            if fmt is None:
                out[name] = raw.decode("utf-8", "replace")
            elif fmt == "raw" or struct.calcsize(fmt) != size:
                out[name] = raw
            else:
                v = struct.unpack(fmt, raw)
                out[name] = v[0] if len(v) == 1 else v
        return out


def _lz4(src: bytes, size: int) -> bytes:
    """One LZ4 block (the published block format) of ``size`` bytes."""
    out, i, n = bytearray(), 0, len(src)
    while i < n:
        token = src[i]
        i += 1
        k = token >> 4
        if k == 15:
            while True:
                b = src[i]
                i += 1
                k += b
                if b != 255:
                    break
        out += src[i:i + k]
        i += k
        if i >= n:
            break
        back = src[i] | src[i + 1] << 8
        i += 2
        k = (token & 15) + 4
        if k == 19:
            while True:
                b = src[i]
                i += 1
                k += b
                if b != 255:
                    break
        at = len(out) - back
        if back == 0 or at < 0 or len(out) + k > size:
            raise ValueError("this VDB file is damaged")
        if back >= k:
            out += out[at:at + k]
        else:
            piece = bytes(out[at:])
            out += (piece * (k // back + 1))[:k]
    if len(out) != size:
        raise ValueError("this VDB file is damaged")
    return bytes(out)


def _blosc(src: bytes) -> bytes:
    """A Blosc 1 buffer as OpenVDB writes it: LZ4 or zlib blocks, their bytes shuffled."""
    if len(src) < 16:
        raise ValueError("this VDB file is damaged")
    _v, _vl, flags, step, size, block, _c = struct.unpack_from("<4B3I", src, 0)
    if size > 1 << 30:
        raise ValueError("this VDB file is damaged")
    if flags & 2:
        return src[16:16 + size]
    codec = flags >> 5
    if codec not in (1, 3) or flags & 4 or not block or not step:
        raise ValueError("this VDB file is packed in a way this reader does not know; save it again with Blosc LZ4 or zip")
    many = -(-size // block)
    out = bytearray()
    for b, start in enumerate(struct.unpack_from(f"<{many}i", src, 16)):
        n = min(block, size - b * block)
        parts = step if not flags & 16 and step <= 16 and n == block and n // step >= 128 else 1
        got, i = bytearray(), start
        for _ in range(parts):
            (k,) = struct.unpack_from("<i", src, i)
            piece = src[i + 4:i + 4 + k]
            i += 4 + k
            want = n // parts
            got += piece if k == want else _lz4(piece, want) if codec == 1 else zlib.decompress(piece)
        if flags & 1 and step > 1:
            whole = n // step
            a = np.frombuffer(bytes(got), np.uint8)
            got = a[:whole * step].reshape(step, whole).T.tobytes() + a[whole * step:].tobytes()
        out += got
    return bytes(out)


_TREES = {"float": ("<f4", 1), "double": ("<f8", 1), "int32": ("<i4", 1), "int64": ("<i8", 1), "vec3s": ("<f4", 3), "vec3d": ("<f8", 3), "vec3i": ("<i4", 3)}
MOST_LEAVES = 4_000_000


def read_vdb(path: str | Path, strict: bool = True) -> dict[str, dict]:
    """Read a .vdb: ours, or one from Blender, Houdini and others (float, double, int and vec3 trees of the usual 5-4-3 shape;
    zip, Blosc and half floats; filled tiles) into ``{name: {"tiles": (n, 3), "blocks": (n, 8, 8, 8[, 3]), "active": the voxels
    that count, "background", "voxel_size", "translation", "matrix", "metadata"}}``. ``matrix`` (4, 4) takes a voxel's numbers to
    its centre. Grids of other kinds raise, or are left out when not ``strict``."""
    r = _Reader(Path(path).read_bytes())
    (magic,) = r.take("<q")
    if magic != MAGIC:
        raise ValueError("not an OpenVDB file")
    version, _maj, _min = r.take("<III")
    if version < 222:
        raise ValueError(f"OpenVDB file format {version} is too old for this reader")
    (offsets,) = r.take("<b")
    if not offsets:
        raise ValueError("this VDB file was written as a stream, which this reader does not read")
    r.raw(36)
    r.meta()
    (count,) = r.take("<i")
    out: dict[str, dict] = {}
    for _ in range(count):
        name, kind, parent = r.string(), r.string(), r.string()
        name = name.split("\x1e")[0]
        _gpos, _bpos, end = r.take("<3q")
        if not r.p <= end <= len(r.d):
            raise ValueError("this VDB file is damaged")
        try:
            if parent:
                raise ValueError(f"grid {name!r}: shares another grid's voxels, which this reader does not read")
            got = _grid(r, name, kind)
        except ValueError:
            if strict or len(r.d) < end:
                raise
            got = None
        except (struct.error, IndexError, zlib.error):
            raise ValueError("this VDB file is damaged") from None
        r.p = end
        if got is not None:
            out[name] = got
    return out


def _transform(r: _Reader, name: str) -> np.ndarray:
    """The matrix from voxel numbers to places."""
    kind, m = r.string(), np.eye(4)
    if kind in ("UniformScaleTranslateMap", "ScaleTranslateMap"):
        m[:3, 3] = r.take("<3d")
        m[[0, 1, 2], [0, 1, 2]] = r.take("<3d")
        r.take("<12d")
    elif kind in ("UniformScaleMap", "ScaleMap"):
        m[[0, 1, 2], [0, 1, 2]] = r.take("<3d")
        r.take("<12d")
    elif kind == "TranslationMap":
        m[:3, 3] = r.take("<3d")
    elif kind in ("AffineMap", "UnitaryMap"):
        m = np.array(r.take("<16d")).reshape(4, 4).T
    else:
        raise ValueError(f"grid {name!r}: a {kind} transform, which this reader does not know")
    return m


def _grid(r: _Reader, name: str, kind: str) -> dict:
    half = kind.endswith("_HalfFloat")
    word = kind.removesuffix("_HalfFloat").removeprefix("Tree_")
    if not word.endswith("_5_4_3") or word[:-6] not in _TREES:
        raise ValueError(f"grid {name!r}: type {kind} is not supported by this reader")
    dtype, width = _TREES[word[:-6]]
    (compression,) = r.take("<I")
    masked = bool(compression & COMPRESS_ACTIVE_MASK)
    meta = r.meta()
    matrix = _transform(r, name)
    r.take("<i")
    size = np.dtype(dtype).itemsize * width

    def one() -> np.ndarray:
        return np.frombuffer(r.raw(size), dtype).astype(np.float64)

    background = one()
    stored = "<f2" if half else dtype

    def data(n: int) -> np.ndarray:
        want = n * width * np.dtype(stored).itemsize
        if compression & 0x5:  # zip or blosc: how many bytes, or minus the number when they are as they were
            (k,) = r.take("<q")
            raw = r.raw(-k) if k <= 0 else _blosc(r.raw(k)) if compression & 0x4 else zlib.decompress(r.raw(k), bufsize=want)
        else:
            raw = r.raw(want)
        if len(raw) != want:
            raise ValueError("this VDB file is damaged")
        return np.frombuffer(raw, stored).reshape(n, width)

    def bits(n: int) -> np.ndarray:
        return np.unpackbits(np.frombuffer(r.raw(n // 8), np.uint8), bitorder="little").astype(bool)

    def values(n: int, on: np.ndarray) -> np.ndarray:
        if not masked:
            return data(n).astype(np.float32)
        (how,) = r.take("<b")
        off = background if how == 0 else -background
        off2 = background
        if how in (2, 4, 5):
            off = one()
            if how == 5:
                off2 = one()
        pick = bits(n) if how in (3, 4, 5) else None
        if how == 6:
            return data(n).astype(np.float32)
        full = np.empty((n, width), np.float32)
        full[:] = off
        if pick is not None:
            full[pick] = off2
        full[on] = data(int(on.sum()))
        return full

    tiles, children = r.take("<II")
    leaves: list[tuple] = []  # (origin, voxels that count)
    filled: list[tuple] = []  # (origin of an 8-voxel cube, its value)
    for _ in range(tiles):
        _o, _v = r.take("<3i"), one()
        if r.take("<b")[0]:
            raise ValueError(f"grid {name!r}: is filled without end, which this reader does not read")

    def internal(origin, log2dim: int, child_total: int) -> None:
        n, dim = 1 << (3 * log2dim), 1 << log2dim
        child, value = bits(n), bits(n)
        got = values(n, value)
        for off in np.flatnonzero(value).tolist():
            o = origin + (np.array([off >> (2 * log2dim), (off >> log2dim) & (dim - 1), off & (dim - 1)]) << child_total)
            if log2dim == 4:
                filled.append((o, got[off]))
            else:
                a = np.stack(np.meshgrid(*[np.arange(16)] * 3, indexing="ij"), -1).reshape(-1, 3) * 8
                filled.extend((o + x, got[off]) for x in a)
            if len(filled) > MOST_LEAVES:
                raise ValueError(f"grid {name!r}: has too many voxels")
        for off in np.flatnonzero(child).tolist():
            o = origin + (np.array([off >> (2 * log2dim), (off >> log2dim) & (dim - 1), off & (dim - 1)]) << child_total)
            if log2dim == 4:
                leaves.append((o, bits(512)))
            else:
                internal(o, 4, 3)

    for _ in range(children):
        internal(np.array(r.take("<3i")), 5, 7)
    n = len(leaves)
    blocks = np.zeros((n + len(filled), 512, width), np.float32)
    active = np.ones((n + len(filled), 512), bool)
    for i in range(n):
        active[i] = on = bits(512)
        blocks[i] = values(512, on)
    for i, (_o, v) in enumerate(filled):
        blocks[n + i] = v
    shape = (len(blocks), 8, 8, 8)
    return {"tiles": np.array([o // 8 for o, _ in leaves + filled], dtype=np.int64).reshape(-1, 3),
            "blocks": blocks.reshape(*shape, 3) if width == 3 else blocks.reshape(shape), "active": active.reshape(shape),
            "background": background if width == 3 else float(background[0]), "voxel_size": float(matrix[0, 0]),
            "translation": tuple(float(x) for x in matrix[:3, 3]), "matrix": matrix, "metadata": meta}
