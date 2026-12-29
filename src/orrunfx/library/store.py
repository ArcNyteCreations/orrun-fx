# SPDX-License-Identifier: GPL-3.0-or-later
"""Saved assets on disk (docs/LIBRARY.md "Files").

    <library folder>/
      <name>-<id>/
        asset.json          what it is: id, name, kind, tags, licence, source, its versions
        v1/                 a version; never changed once written
          payload.json      what placing it adds (``commands`` makes and reads it)
          files/            the files it reads
          picture.jpg|png
          version.json      every file's size and SHA-256
      .trash/               removed assets (``restore`` brings one back)

The folders are the truth. ``Index`` keeps a copy of every ``asset.json`` so that thousands of assets list at once; it
is checked against the folders' times and can be deleted.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import uuid
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path

from ..folders import app_dir
from ..scene import fileformat, upgrade
from . import files as F

FORMAT = "orrun-library-asset"
BUNDLE = "orrun-library-bundle"
FORMAT_VERSION = 1
SUFFIX = ".orrunlib"
KINDS = ("object", "lighting", "sky", "scene", "model", "rig")  # what can be saved here; other kinds have their own stores
PICTURES = ("picture.jpg", "picture.png")
ID = re.compile(r"[0-9a-f]{12}")
MAX_JSON = 256 * 2**20
MAX_TAGS = 32
_LOCK = threading.RLock()


class LibraryError(ValueError):
    """The library can't do this (the message says why)."""


def user_root() -> Path:
    """The person's own library: ORRUNFX_LIBRARY_DIR, else beside the node assets in the app data folder."""
    env = os.environ.get("ORRUNFX_LIBRARY_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        return app_dir(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "library"
    return app_dir(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "library"


def _write(path: Path, data) -> None:
    from ..scene.scene import atomic_write_text

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False))


def _read(path: Path):
    if path.stat().st_size > MAX_JSON:
        raise LibraryError(f"{path.name} is too large")
    return json.loads(path.read_text(encoding="utf-8"))


def _user() -> dict:
    """What belongs to the person, not to an asset: favourites, what was used last, the other library folders."""
    try:
        d = _read(user_root() / "user.json")
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _set_user(**values) -> None:
    with _LOCK:
        _write(user_root() / "user.json", {**_user(), **values})


def favourites() -> list[str]:
    return [str(x) for x in _user().get("favourites", []) if isinstance(x, str)]


def set_favourite(ref: str, on: bool) -> None:
    have = [r for r in favourites() if r != ref]
    _set_user(favourites=[*have, ref] if on else have)


def recent() -> list[str]:
    return [str(x) for x in _user().get("recent", []) if isinstance(x, str)]


def used(ref: str) -> None:
    """``ref`` was just placed: first in Recent."""
    try:
        _set_user(recent=[ref, *(r for r in recent() if r != ref)][:40])
    except OSError:  # a read-only profile: Recent is a comfort, never a reason to fail
        pass


# -- the folders ---------------------------------------------------------------------------------------------------
def folders() -> list[dict]:
    """Every library folder: {"path", "writable", "own", "here"}; the person's own first."""
    out = [{"path": str(user_root()), "writable": True, "own": True, "here": True}]
    for f in _user().get("folders", []):
        if isinstance(f, dict) and isinstance(f.get("path"), str):
            out.append({"path": f["path"], "writable": bool(f.get("writable")), "own": False,
                        "here": os.path.isdir(f["path"])})
    return out


def add_folder(path: str | Path, writable: bool = False) -> None:
    p = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isdir(p):
        raise LibraryError(f"no folder at {p}")
    if os.path.normcase(p) == os.path.normcase(os.path.abspath(user_root())):
        raise LibraryError("that is your own library folder already")
    rest = [f for f in _user().get("folders", []) if os.path.normcase(f.get("path", "")) != os.path.normcase(p)]
    _set_user(folders=[*rest, {"path": p, "writable": bool(writable)}])


def remove_folder(path: str | Path) -> None:
    """Stop showing a library folder. Nothing in it is deleted."""
    p = os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))
    have = _user().get("folders", [])
    rest = [f for f in have if os.path.normcase(f.get("path", "")) != p]
    if len(rest) == len(have):
        raise LibraryError(f"{path} is not one of the library's folders")
    _set_user(folders=rest)


# -- checking an asset.json ----------------------------------------------------------------------------------------
def clean_text(v, what: str, most: int) -> str:
    if not isinstance(v, str):
        raise LibraryError(f"{what} is text")
    return " ".join(v.split())[:most]


def clean_tags(tags) -> list[str]:
    if isinstance(tags, str):
        tags = tags.replace(",", " ").split()
    if not isinstance(tags, list | tuple) or not all(isinstance(t, str) for t in tags):
        raise LibraryError("tags are a list of words")
    out = list(dict.fromkeys(re.sub(r"\s+", "-", t.strip().lower())[:40] for t in tags if t.strip()))
    if len(out) > MAX_TAGS:
        raise LibraryError(f"at most {MAX_TAGS} tags")
    return out


def check(d) -> dict:
    """An ``asset.json`` as plain checked data (it may come from someone else's computer)."""
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise LibraryError("not a library asset")
    if not isinstance(d.get("format_version"), int) or d["format_version"] > FORMAT_VERSION:
        raise LibraryError("this asset was saved by a newer Orrastra; update to open it")
    if not isinstance(d.get("id"), str) or not ID.fullmatch(d["id"]):
        raise LibraryError("the asset has no valid id")
    if d.get("kind") not in KINDS:
        raise LibraryError(f"unknown kind of asset {d.get('kind')!r}")
    versions = d.get("versions")
    if not isinstance(versions, list) or not versions:
        raise LibraryError("the asset has no versions")
    seen = []
    for v in versions:
        if not isinstance(v, dict) or not isinstance(v.get("v"), int) or isinstance(v["v"], bool) or v["v"] < 1:
            raise LibraryError("the asset's versions are damaged")
        if not isinstance(v.get("bytes") or 0, int) or not isinstance(v.get("missing") or [], list):
            raise LibraryError("the asset's versions are damaged")
        seen.append({"v": v["v"], "saved": str(v.get("saved", ""))[:40], "note": str(v.get("note", ""))[:300],
                     "bytes": int(v.get("bytes") or 0), "picture": str(v.get("picture") or ""),
                     "missing": [str(m)[:F.MAX_PATH] for m in v.get("missing") or []][:200]})
        if seen[-1]["picture"] not in ("", *PICTURES):
            raise LibraryError("the asset's versions are damaged")
    if len({v["v"] for v in seen}) != len(seen):
        raise LibraryError("the asset's versions are damaged")
    return {"format": FORMAT, "format_version": FORMAT_VERSION, "id": d["id"],
            "name": clean_text(d.get("name", ""), "name", 80) or "Untitled", "kind": d["kind"],
            "about": clean_text(d.get("about", ""), "about", 500), "tags": clean_tags(d.get("tags", [])),
            "licence": clean_text(d.get("licence", ""), "licence", 120),
            "source": clean_text(d.get("source", ""), "source", 300),
            "look_only": bool(d.get("look_only")), "created": str(d.get("created", ""))[:40],
            "versions": sorted(seen, key=lambda v: v["v"])}


# -- the index -----------------------------------------------------------------------------------------------------
class Index:
    """Every asset of every folder. ``rows()`` answers from memory; ``refresh()`` reads what changed on disk."""

    def __init__(self):
        self._rows: dict[str, dict] = {}  # folder path of the asset -> {"stamp", "meta" | "error"}
        self.loaded = False
        self.changes = 0  # goes up whenever the listing changes
        self.reads = 0  # asset.json files read so far (tests)

    def _file(self) -> Path:
        return user_root() / "index.json"

    def _load(self) -> None:
        self.loaded = True
        try:
            d = _read(self._file())
            if d.get("index") == FORMAT_VERSION:
                self._rows = {k: {"stamp": list(r["stamp"]), "meta": check(r["meta"])} for k, r in d["rows"].items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self._rows = {}

    def refresh(self) -> list[dict]:
        with _LOCK:
            if not self.loaded:
                self._load()
            old, new = self._rows, {}
            for root in folders():
                try:
                    names = [e.name for e in os.scandir(root["path"]) if not e.name.startswith(".") and e.is_dir()]
                except OSError:
                    continue
                for n in names:
                    home = os.path.join(root["path"], n)
                    f = os.path.join(home, "asset.json")
                    try:
                        st = os.stat(f)
                    except OSError:
                        continue
                    stamp = [st.st_mtime_ns, st.st_size]
                    was = old.get(home)
                    if was is not None and was["stamp"] == stamp:
                        new[home] = was
                        continue
                    self.reads += 1
                    try:
                        new[home] = {"stamp": stamp, "meta": check(_read(Path(f)))}
                    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as e:
                        new[home] = {"stamp": stamp, "error": str(e)}
            changed = new != old
            self._rows = new
            if changed:
                self.changes += 1
                try:
                    _write(self._file(), {"index": FORMAT_VERSION, "rows": {k: r for k, r in new.items() if "meta" in r}})
                except OSError:
                    pass  # no index on disk: the next start reads the folders again
            return self.rows()

    def rows(self) -> list[dict]:
        """Every readable asset: its ``asset.json`` data plus ``home`` (its folder) and ``writable``."""
        with _LOCK:
            if not self.loaded:
                return self.refresh()
            may = {os.path.normcase(os.path.abspath(f["path"])): f["writable"] for f in folders()}
            out, seen = [], set()
            for home, r in self._rows.items():
                root = os.path.normcase(os.path.abspath(os.path.dirname(home)))
                if "meta" not in r or root not in may or r["meta"]["id"] in seen:
                    continue  # the same asset in two folders shows once (the person's own folder comes first)
                seen.add(r["meta"]["id"])
                out.append({**r["meta"], "home": home, "writable": may[root]})
            return out

    def damaged(self) -> list[dict]:
        with _LOCK:
            return [{"home": h, "error": r["error"]} for h, r in self._rows.items() if "error" in r]


_INDEXES: dict[str, Index] = {}


def index() -> Index:
    """The index of the current library folder (tests point ORRUNFX_LIBRARY_DIR elsewhere)."""
    with _LOCK:
        return _INDEXES.setdefault(str(user_root()), Index())


def get(asset_id: str) -> dict:
    for again in (False, True):
        for a in index().refresh() if again else index().rows():
            if a["id"] == asset_id:
                return a
    raise LibraryError(f"no saved asset {asset_id!r} in the library (it may have been removed)")


def version_of(a: dict, v: int | None = None) -> dict:
    if v is None:
        return a["versions"][-1]
    for x in a["versions"]:
        if x["v"] == v:
            return x
    raise LibraryError(f"{a['name']} has no version {v}; it has {', '.join(str(x['v']) for x in a['versions'])}")


def version_dir(a: dict, v: int | None = None) -> Path:
    return Path(a["home"]) / f"v{version_of(a, v)['v']}"


def picture(a: dict, v: int | None = None) -> Path | None:
    x = version_of(a, v)
    f = version_dir(a, x["v"]) / x["picture"] if x["picture"] else None
    return f if f is not None and f.is_file() else None


def payload(a: dict, v: int | None = None) -> dict:
    """What a version adds, with its files' real paths."""
    d = version_dir(a, v)
    try:
        p = _read(d / "payload.json")
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as e:
        raise LibraryError(f"{a['name']} v{version_of(a, v)['v']} could not be read: {e}") from None
    if not isinstance(p, dict):
        raise LibraryError(f"{a['name']} is damaged")
    was = p.pop("scene_format", upgrade.OLDEST)
    try:
        if p.get("kind") == "lighting":
            p["lighting"] = upgrade.piece("lighting", p.get("lighting"), fileformat.check_piece(was), fileformat.FORMAT_VERSION)
        elif p.get("kind") == "object":
            p = upgrade.piece("object", p, fileformat.check_piece(was), fileformat.FORMAT_VERSION)
    except ValueError as e:
        raise LibraryError(f"{a['name']}: {e}") from None
    return F.resolve(p, d)


# -- saving --------------------------------------------------------------------------------------------------------
def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "asset"


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _files_of(d: Path) -> dict[str, list]:
    return {f.relative_to(d).as_posix(): [f.stat().st_size, _digest(f)] for f in sorted(d.rglob("*"))
            if f.is_file() and f.name != "version.json"}


def _may_write(a: dict) -> None:
    if not a["writable"]:
        raise LibraryError(f"{a['name']} is in a read-only library folder ({os.path.dirname(a['home'])})")


def _picture_into(picture: str | Path | None, to: Path) -> str:
    if picture is None or not str(picture):
        return ""
    p = Path(picture)
    try:
        head = p.open("rb").read(8)
    except OSError as e:
        raise LibraryError(f"no picture at {p}: {e.strerror or e}") from None
    name = "picture.png" if head.startswith(b"\x89PNG") else "picture.jpg" if head.startswith(b"\xff\xd8") else ""
    if not name:
        raise LibraryError("the picture must be a PNG or JPEG file")
    shutil.copyfile(p, to / name)
    return name


def save(name: str, kind: str, fill: Callable[[Path], tuple[dict, list[str]]], *, tags: Iterable[str] = (),
         about: str = "", licence: str = "", source: str = "", look_only: bool | None = None, note: str = "",
         picture: str | Path | None = None) -> tuple[dict, int]:
    """Save a version. ``fill(folder)`` writes the version's files and returns (payload, files that are not here).
    An asset of the same name and kind in the person's own library gets its next version; else a new asset is made.
    Returns (asset, version)."""
    name = clean_text(name, "name", 80)
    if not name:
        raise LibraryError("give the asset a name")
    if kind not in KINDS:
        raise LibraryError(f"kind is one of {', '.join(KINDS)}")
    root = user_root()
    root.mkdir(parents=True, exist_ok=True)
    tags = clean_tags(list(tags) if not isinstance(tags, str) else tags)
    tmp = Path(tempfile.mkdtemp(prefix=".new-", dir=root))
    try:
        data, missing = fill(tmp)
        _write(tmp / "payload.json", {**data, "scene_format": fileformat.FORMAT_VERSION})
        pic = _picture_into(picture, tmp)
        listed = _files_of(tmp)
        _write(tmp / "version.json", {"files": listed})
        with _LOCK:
            now = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
            old = next((a for a in index().refresh() if a["kind"] == kind and a["name"].lower() == name.lower()
                        and os.path.dirname(a["home"]) == str(root)), None)
            v = old["versions"][-1]["v"] + 1 if old else 1
            row = {"v": v, "saved": now, "note": clean_text(note, "note", 300), "picture": pic, "missing": missing,
                   "bytes": sum(b for b, _ in listed.values())}
            if old:
                home = Path(old["home"])
                meta = {**old, "versions": [*old["versions"], row], "tags": tags or old["tags"],
                        "about": about or old["about"], "licence": licence or old["licence"],
                        "source": source or old["source"],
                        "look_only": old["look_only"] if look_only is None else bool(look_only)}
            else:
                aid = uuid.uuid4().hex[:12]
                home = root / f"{_slug(name)}-{aid}"
                meta = {"format": FORMAT, "format_version": FORMAT_VERSION, "id": aid, "name": name, "kind": kind,
                        "about": about, "tags": tags, "licence": licence, "source": source,
                        "look_only": bool(look_only), "created": now, "versions": [row]}
            home.mkdir(exist_ok=True)
            to = home / f"v{v}"
            if to.exists():  # a version folder a crash left without its line in asset.json
                shutil.rmtree(to)
            os.replace(tmp, to)
            _put(home, meta)
        return get(str(meta["id"])), v
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _put(home: str | Path, meta: dict) -> None:
    _write(Path(home) / "asset.json", check(meta))
    index().refresh()


def edit(asset_id: str, **values) -> dict:
    """Change an asset's name, about, tags, licence, source or look_only (never what a version holds)."""
    with _LOCK:
        a = get(asset_id)
        _may_write(a)
        if "name" in values and not clean_text(values["name"], "name", 80):
            raise LibraryError("give the asset a name")
        if "name" in values and any(x["name"].lower() == values["name"].strip().lower() and x["kind"] == a["kind"]
                                    and x["id"] != a["id"] for x in index().rows()):
            raise LibraryError(f"{values['name'].strip()!r} is already the name of another one; choose a new name")
        _put(a["home"], {**a, **values})
        return get(asset_id)


def set_picture(asset_id: str, picture: str | Path) -> dict:
    """A new picture for the newest version (the picture is not part of what a version holds)."""
    with _LOCK:
        a = get(asset_id)
        _may_write(a)
        d, last = version_dir(a), a["versions"][-1]
        try:  # what was saved stays on the list as it was, so a damaged file is still found out (``verify``)
            listed = {k: v for k, v in _read(d / "version.json")["files"].items() if k not in PICTURES}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise LibraryError(f"{a['name']} v{last['v']} is damaged: its list of files can't be read") from None
        name = _picture_into(picture, d)
        for other in PICTURES:
            if other != name:
                (d / other).unlink(missing_ok=True)
        _write(d / "version.json", {"files": {**listed, name: _files_of(d)[name]}})
        _put(a["home"], {**a, "versions": [*a["versions"][:-1], {**last, "picture": name}]})
        return get(asset_id)


def remove(asset_id: str) -> Path:
    """Move an asset to its folder's ``.trash`` (``restore`` brings it back). Scenes keep what they placed, but a scene
    that reads the asset's files (a model, sky or scene) misses them until it is restored."""
    with _LOCK:
        a = get(asset_id)
        _may_write(a)
        home = Path(a["home"])
        bin_ = home.parent / ".trash"
        bin_.mkdir(exist_ok=True)
        to = bin_ / home.name
        n = 1
        while to.exists():
            to, n = bin_ / f"{home.name}.{n}", n + 1
        os.replace(home, to)
        index().refresh()
        return to


def trash() -> list[dict]:
    out = []
    for f in folders():
        bin_ = Path(f["path"]) / ".trash"
        if not f["writable"] or not bin_.is_dir():
            continue
        for d in bin_.iterdir():
            try:
                out.append({**check(_read(d / "asset.json")), "home": str(d)})
            except (OSError, ValueError, TypeError, OverflowError, RecursionError):
                continue
    return out


def restore(asset_id: str) -> dict:
    with _LOCK:
        a = next((x for x in trash() if x["id"] == asset_id), None)
        if a is None:
            raise LibraryError(f"no removed asset {asset_id!r} in the trash")
        d = Path(a["home"])
        to = d.parent.parent / re.sub(r"\.\d+$", "", d.name)  # the folder it had: scenes name files in it
        if to.exists():
            raise LibraryError(f"{a['name']} is in the library already")
        os.replace(d, to)
        index().refresh()
        return get(asset_id)


def verify(a: dict, v: int | None = None) -> list[str]:
    """What is wrong with a version's files: changed or missing ones ([] when every byte is as saved)."""
    d = version_dir(a, v)
    try:
        want = _read(d / "version.json")["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return ["version.json"]
    have = _files_of(d)
    return sorted(k for k in {*want, *have} if list(want.get(k, ())) != have.get(k))


# -- bundles -------------------------------------------------------------------------------------------------------
def export(ids: list[str], path: str | Path, all_versions: bool = False) -> dict:
    """Write assets into one ``.orrunlib`` file (their newest versions, or all of them)."""
    if not ids:
        raise LibraryError("choose at least one asset to export")
    path = Path(path)
    if path.suffix.lower() != SUFFIX:
        path = path.with_name(path.name + SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    listed: dict[str, list] = {}
    names = []
    fd, tmp = tempfile.mkstemp(prefix=".bundle-", dir=path.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for i in dict.fromkeys(ids):
                a = get(i)
                keep = a["versions"] if all_versions else a["versions"][-1:]
                for v in keep:
                    bad = verify(a, v["v"])
                    if bad:
                        raise LibraryError(f"{a['name']} v{v['v']} has changed or missing files ({bad[0]}); not exported")
                    d = version_dir(a, v["v"])
                    for rel, (size, sha) in {**_read(d / "version.json")["files"]}.items():
                        inside = f"{i}/v{v['v']}/{rel}"
                        z.write(d / rel, inside)
                        listed[inside] = [size, sha]
                meta = check({**a, "versions": keep})
                raw = json.dumps(meta, ensure_ascii=False).encode()
                z.writestr(f"{i}/asset.json", raw)
                listed[f"{i}/asset.json"] = [len(raw), hashlib.sha256(raw).hexdigest()]
                names.append(a["name"])
            z.writestr("bundle.json", json.dumps({"format": BUNDLE, "format_version": FORMAT_VERSION, "files": listed}))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return {"path": str(path), "assets": names, "bytes": path.stat().st_size}


def _safe(name: str) -> bool:
    parts = name.split("/")
    return (not name.startswith("/") and "\\" not in name and ":" not in name and "\0" not in name
            and all(p not in ("", ".", "..") for p in parts))


def bring_in(path: str | Path) -> list[dict]:
    """Add a bundle's assets to the person's own library. Every file is checked against the bundle's list first; an
    asset that is here already gains the versions it lacks."""
    path = Path(path)
    root = user_root()
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".new-", dir=root))
    try:
        try:
            with zipfile.ZipFile(path) as z:
                listed = _unpack(z, tmp)
        except (OSError, zipfile.BadZipFile, EOFError, RuntimeError, NotImplementedError) as e:
            raise LibraryError(f"{path.name} is not a library bundle: {e}") from None
        ids = sorted({k.split("/")[0] for k in listed})
        todo = []
        for i in ids:
            try:
                meta = check(_read(tmp / i / "asset.json")) if (tmp / i / "asset.json").is_file() else None
            except LibraryError:
                raise
            except (ValueError, TypeError, OverflowError, RecursionError):
                meta = None
            if meta is None or meta["id"] != i:
                raise LibraryError(f"{path.name} is damaged: an asset has no description")
            for v in meta["versions"]:
                d = tmp / i / f"v{v['v']}"
                if not (d / "payload.json").is_file():
                    raise LibraryError(f"{path.name} is damaged: {meta['name']} v{v['v']} is empty")
                _write(d / "version.json", {"files": {k[len(f"{i}/v{v['v']}/"):]: s for k, s in listed.items()
                                                       if k.startswith(f"{i}/v{v['v']}/")}})
            todo.append(meta)
        out = []
        with _LOCK:
            have = {a["id"]: a for a in index().refresh() if os.path.dirname(a["home"]) == str(root)}
            for meta in todo:  # everything is compared before anything is added
                a = have.get(meta["id"])
                mine = {v["v"] for v in a["versions"]} if a else set()
                for v in meta["versions"]:
                    if a and v["v"] in mine and _payload_digest(tmp / meta["id"] / f"v{v['v']}") != _payload_digest(
                            version_dir(a, v["v"])):
                        raise LibraryError(f"{meta['name']} v{v['v']} is in your library with other contents; remove "
                                           "yours first. Nothing was added")
            for meta in todo:
                a = have.get(meta["id"])
                home = Path(a["home"]) if a else root / f"{_slug(meta['name'])}-{meta['id']}"
                home.mkdir(exist_ok=True)
                mine = {v["v"]: v for v in a["versions"]} if a else {}
                for v in meta["versions"]:
                    if v["v"] in mine:
                        continue
                    dst = home / f"v{v['v']}"
                    if dst.exists():
                        shutil.rmtree(dst)
                    os.replace(tmp / meta["id"] / dst.name, dst)
                    mine[v["v"]] = v
                _put(home, {**(a or meta), "versions": [mine[k] for k in sorted(mine)]})
                out.append(get(meta["id"]))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _payload_digest(d: Path) -> dict:
    return {k: v for k, v in _read(d / "version.json")["files"].items() if k not in PICTURES}


def _unpack(z: zipfile.ZipFile, to: Path) -> dict[str, tuple[int, str]]:
    infos = {i.filename: i for i in z.infolist() if not i.is_dir()}
    if "bundle.json" not in infos or infos["bundle.json"].file_size > MAX_JSON:
        raise LibraryError("this file is not a library bundle")
    try:
        head = json.loads(z.read("bundle.json"))
        listed = head["files"]
        if head["format"] != BUNDLE or not isinstance(listed, dict):
            raise KeyError("format")
        if head["format_version"] > FORMAT_VERSION:
            raise LibraryError("this bundle was made by a newer Orrastra; update to open it")
        listed: dict[str, tuple[int, str]] = {str(k): (int(v[0]), str(v[1])) for k, v in listed.items()}
    except LibraryError:
        raise
    except (KeyError, TypeError, IndexError, AttributeError, ValueError, OverflowError, RecursionError):
        raise LibraryError("this file is not a library bundle") from None
    if set(infos) != {*listed, "bundle.json"}:
        raise LibraryError("the bundle's files do not match its list; it was changed or cut short")
    if sum(s for s, _ in listed.values()) > F.MAX_BYTES * 4:
        raise LibraryError("the bundle is too large")
    for name, (size, sha) in listed.items():
        if not _safe(name) or not ID.fullmatch(name.split("/")[0]):
            raise LibraryError(f"the bundle names a file outside itself: {name[:80]!r}")
        out = to / name
        out.parent.mkdir(parents=True, exist_ok=True)
        h, n = hashlib.sha256(), 0
        with z.open(infos[name]) as src, open(out, "wb") as dst:
            for block in iter(lambda s=src: s.read(1 << 20), b""):
                n += len(block)
                if n > size:  # a zip bomb: more than the list says
                    break
                h.update(block)
                dst.write(block)
        if n != size or h.hexdigest() != sha:
            raise LibraryError(f"{name.split('/', 1)[-1]} was changed after the bundle was made; nothing was added")
    return listed
