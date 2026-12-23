# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene files of other tools, in and out: USD, Alembic, glTF and FBX (docs/INTERCHANGE.md).

Every format module turns files into one plain description, :class:`~orrunfx.interchange.model.Doc`, and back.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from .model import Doc, InterchangeError

# extension -> (module that reads it, module that writes it)
FORMATS = {
    ".usd": ("usd_io", "usd_io"), ".usda": ("usd_io", "usd_io"), ".usdc": ("usd_io", "usd_io"),
    ".usdz": ("usd_io", ""), ".abc": ("abc_in", "abc_out"), ".gltf": ("gltf_io", "gltf_io"),
    ".glb": ("gltf_io", "gltf_io"), ".fbx": ("fbx_in", "fbx_out"),
}
READS = tuple(FORMATS)
WRITES = tuple(e for e, (_, out) in FORMATS.items() if out)


def _module(path: Path, side: int):
    name = FORMATS.get(path.suffix.lower(), ("", ""))[side]
    if not name:
        raise InterchangeError(f"{path.name}: scene files are {'written' if side else 'read'} as "
                               f"{', '.join(WRITES if side else READS)}")
    return import_module(f".{name}", __name__)


def read(path: str | Path, fps: float | None = None, clip: str | None = None) -> Doc:
    """The scene in a file, by its extension. Its animation is sampled once a frame, at ``fps`` or the file's own rate.
    ``clip`` names one animation in files that hold several (FBX, glTF)."""
    return _module(Path(path), 0).read(path, fps, clip)


def write(doc: Doc, path: str | Path) -> list[str]:
    """Write a scene in the format of ``path``'s extension. Returns what that format could not hold."""
    return doc.notes + _module(Path(path), 1).write(doc, path)
