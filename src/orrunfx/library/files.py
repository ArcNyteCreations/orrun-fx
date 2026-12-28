# SPDX-License-Identifier: GPL-3.0-or-later
"""The files a saved object reads: found in its settings, copied into the asset, and named again on placing.

A setting that holds the absolute path of a file that exists is a file the object needs, whatever the setting is
called; settings that hold data as JSON text (paint textures) are looked through too. In a saved payload such a path
reads ``{files}/<n>/<name>``, so an asset works on any computer.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

TOKEN = "{files}/"
MAX_BYTES = 8 * 2**30  # one asset's files
MAX_PATH = 4096
USD = (".usd", ".usda", ".usdc", ".usdz")
SIZES = {"KB": 2**10, "MB": 2**20, "GB": 2**30}


class FilesError(ValueError):
    pass


def size_text(n: float) -> str:
    for word, unit in reversed(SIZES.items()):
        if n >= unit:
            return f"{n / unit:.1f} {word}"
    return f"{int(n)} B"


def _file(v: str) -> bool:
    """Does this text name a file (or a saved brick store folder) on this computer?"""
    if not v or len(v) > MAX_PATH or "\n" in v or not os.path.isabs(v):
        return False
    try:
        return os.path.isfile(v) or os.path.isfile(os.path.join(v, "meta.json"))
    except (OSError, ValueError):
        return False


def _absent(v: str) -> bool:
    """Text that names a file which is not here: absolute, with a file ending."""
    if not v or len(v) > MAX_PATH or "\n" in v or not os.path.isabs(v) or not Path(v).suffix[1:].isalnum():
        return False
    try:
        return not os.path.exists(v)
    except (OSError, ValueError):
        return False


def walk(value: Any, change: Callable[[str], str]) -> Any:
    """``value`` with ``change`` applied to every text in it, also inside JSON kept as text. Text ``change`` leaves
    alone comes back as the same bytes."""
    if isinstance(value, dict):
        return {k: walk(v, change) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [walk(v, change) for v in value]
    if not isinstance(value, str):
        return value
    if value[:1] in "[{" and not value.startswith(TOKEN) and len(value) > 2:
        try:
            data = json.loads(value)
        except ValueError:
            return change(value)
        new = walk(data, change)
        return value if new == data else json.dumps(new, separators=(",", ":"))
    return change(value)


def closure(path: str | Path) -> tuple[list[Path], list[str]]:
    """(``path`` and every file it reads, those that are not on this computer): a glTF's buffers and pictures, an OBJ's materials and their pictures, a USD
    layer's layers and textures, a character's skin, face and hair with it, everything in a brick store folder. ``path`` comes first."""
    p = Path(path)
    if p.is_dir():
        return [p / "meta.json", *sorted(f for f in p.rglob("*") if f.is_file() and f != p / "meta.json")], []
    ext = p.suffix.lower()
    out = [p]
    if ext in (".gltf", ".glb"):
        from ..core.import_nodes import _files

        out = _files(p)
    elif ext == ".obj":
        out += _obj_files(p)
    elif ext in USD:
        out += _usd_files(p) + _character_files(p)
    seen: dict[str, Path] = {}
    absent: dict[str, None] = {}
    for f in out:
        if f.is_file():
            seen.setdefault(os.path.normcase(os.path.abspath(f)), Path(os.path.abspath(f)))
        else:
            absent[os.path.abspath(f)] = None
    return list(seen.values()), list(absent)


# a texture line's options in an .mtl file, with how many values follow ("map_Bump -bm 0.5 skin colour.png")
_MTL_OPTIONS = re.compile(r"-(?:(?:blendu|blendv|cc|clamp|imfchan|texres|type|bm|boost)\s+\S+|mm\s+\S+\s+\S+"
                          r"|[ost](?:\s+-?[\d.]+(?:e-?\d+)?){1,3})\s+", re.IGNORECASE)


def _mtl_picture(rest: str) -> str:
    """The file name of a texture line (it may hold spaces)."""
    rest = rest.strip()
    while m := _MTL_OPTIONS.match(rest):
        rest = rest[m.end():]
    return rest


def _obj_files(p: Path) -> list[Path]:
    out = []
    with open(p, encoding="utf-8", errors="replace") as f:
        libs = [ln.split(maxsplit=1)[1].strip() for ln in f if ln.startswith("mtllib ") and len(ln.split()) > 1]
    for lib in libs:
        m = p.parent / lib
        out.append(m)
        if not m.is_file():
            continue
        for ln in m.read_text(encoding="utf-8", errors="replace").splitlines():
            w = ln.split(maxsplit=1)
            if len(w) > 1 and (w[0].lower().startswith("map_") or w[0].lower() in ("bump", "disp", "norm")):
                out.append(m.parent / _mtl_picture(w[1]))
    return out


def _usd_files(p: Path) -> list[Path]:
    from pxr import UsdUtils

    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(p))
    return [Path(x) for x in [*(ly.realPath for ly in layers), *map(str, assets),
                              *(os.path.join(p.parent, str(m)) for m in missing)] if x]


def _character_files(p: Path) -> list[Path]:
    """What a character package keeps beside its USD layers, which name none of it: the baked skin, the face shapes, who it is."""
    from pxr import Sdf

    from ..character.body_look import FOLDER, MARK
    from ..character.core import conventions as C

    root = Sdf.Layer.FindOrOpen(str(p))
    if root is None or not any(a.default == C.FORMAT for r in root.rootPrims for a in r.attributes if a.name == f"{C.NS}:format"):
        return []  # somebody's own USD file: only what it names comes along
    d = p.parent

    out = sorted(f for f in d.rglob("*") if f.is_file() and ".tmp" not in f.name and not any(x.endswith(".tmp") for x in f.relative_to(d).parts))
    if (d / MARK).is_file():  # what is gone of its skin is said
        says = d / FOLDER / "look.json"
        try:
            out += [d / FOLDER / f for f in json.loads(says.read_text(encoding="utf-8"))["files"]]
        except (OSError, ValueError, KeyError, TypeError):
            out.append(says)
    return out


class Collector:
    """Copies the files a payload names into ``to`` (the version's ``files`` folder), each once."""

    def __init__(self, to: Path):
        self.to = Path(to)
        self.names: dict[str, str] = {}  # normal path -> its token
        self.missing: list[str] = []  # named files that are not on this computer
        self.bytes = 0

    def add(self, path: str) -> str:
        key = os.path.normcase(os.path.abspath(path))
        if key in self.names:
            return self.names[key]
        try:
            files, absent = closure(path)
        except Exception as e:  # noqa: BLE001 - a damaged glTF or USD file: say which
            raise FilesError(f"could not read {os.path.basename(path)}: {e}") from None
        self.missing += [f for f in absent if f not in self.missing]
        main = files[0]
        try:
            top = Path(os.path.commonpath([str(f.parent) for f in files]))
        except ValueError:  # another drive
            raise FilesError(f"{main.name} reads files on another drive; put them in one folder first") from None
        self.bytes += sum(f.stat().st_size for f in files)
        if self.bytes > MAX_BYTES:
            raise FilesError(f"the files are over {size_text(MAX_BYTES)}")
        slot = str(len(self.names) + 1)
        for f in files:
            into = self.to / slot / f.relative_to(top)
            into.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, into)
        rel = main.relative_to(top)
        token = f"{TOKEN}{slot}/{rel.as_posix()}"
        if Path(path).is_dir():  # a brick store: its folder is what the node names
            token = token.rsplit("/", 1)[0]
        self.names[key] = token
        return token

    def __call__(self, text: str) -> str:
        if _file(text):
            return self.add(text)
        if _absent(text) and text not in self.missing:
            self.missing.append(text)
        return text


def resolve(payload: Any, version: Path) -> Any:
    """A payload with its ``{files}/...`` names as real paths under ``version``. Refuses a name that leaves it."""
    base = (Path(version) / "files").resolve()

    def change(text: str) -> str:
        if not text.startswith(TOKEN):
            return text
        p = (base / text[len(TOKEN):]).resolve()
        if not p.is_relative_to(base):
            raise FilesError(f"the asset names a file outside itself: {text[:80]!r}")
        return str(p)

    return walk(payload, change)
