# SPDX-License-Identifier: GPL-3.0-or-later
"""Bump and roughness of an imported body as its maker set them (docs/plans/import-skin-detail.md).

Character Creator writes a .json beside its FBX with what the FBX can't hold: a second normal map, a small normal map
tiled over the skin with a mask, and how rough each area is. ``finish`` finds that file, combines all of it into one
normal map and one roughness map a material, and applies the import's own ``bump`` and ``micro_bump``.
Bump too fine for a texel is not dropped: it widens the highlight, so it goes into roughness.

Character Creator does not publish its shader. The bump maps are added as slopes; the area roughness scales are added to
the roughness map times its strength.

Skin drawn at that roughness is shinier than in CC4 itself. ``SKIN_ROUGHNESS_POWER`` brings it closer: the tuning of
the author of cc_blender_tools (a Blender add-on for CC4 files, GPL; the number is a fact, no code is taken), not a formula
of CC4's, checked on one body in Cycles against CC4's own picture."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .look_read import FileLook, Material, _Images, _orm, _scaled, _to_linear, _to_srgb, solid_of

ROWS = 256  # picture rows worked on at a time
SURE = 0.1  # how clearly a normal map's own shape must say which way its green points
STEEP = 0.1  # least blue a slope is read from
# region masks: by the picture's own file name (Std_Skin_Head_NMUILMask.tga) or the name the .json gives it
MASKS = {"nmuil": ("nose", "mouth", "upperlid", "innerlid"), "cfulc": ("cheek", "forehead", "upperlip", "chin"),
         "en": ("ear", "neck"), "rgba": ("rchannel", "gchannel", "bchannel", "achannel")}
MASK_NAMES = {"nmuil": "nosemouth", "cfulc": "cheekfore", "en": "earneck", "rgba": "rgbaarea"}  # fmt: skip
CARDS = re.compile(r"lash|brow|hair|beard|mustache|moustache", re.I)
SKIN_ROUGHNESS_POWER = 0.75  # its skin's roughness to ours: the setting soupday's cc_blender_tools uses for Cycles


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@dataclass
class Settings:
    """What the .json says about one material."""

    images: dict[str, str] = field(default_factory=dict)  # basecolor, normal, roughness, normalmapblend, ... : file
    strength: dict[str, float] = field(default_factory=dict)  # of the images that have one, 1 = as painted
    values: dict[str, float] = field(default_factory=dict)  # the shader's numbers
    colours: dict[str, np.ndarray] = field(default_factory=dict)  # ... and its colours, 0 to 1 as on a screen
    tint: np.ndarray | None = None  # what the colour picture is multiplied by
    opacity: float = 1.0


def _number(v) -> float | None:
    v = v[0] if isinstance(v, list) and v else v
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None


def _settings(m: dict) -> Settings:
    out = Settings()
    custom = m.get("Custom Shader")
    custom = custom if isinstance(custom, dict) else {}
    for group in (m.get("Textures"), custom.get("Image")):
        for k, v in (group if isinstance(group, dict) else {}).items():
            path = v.get("Texture Path") if isinstance(v, dict) else None
            if isinstance(path, str) and path:
                out.images[_key(k)] = path
                n = _number(v.get("Strength"))
                if n is not None:
                    out.strength[_key(k)] = n / 100.0
    values = custom.get("Variable")
    for k, v in (values if isinstance(values, dict) else {}).items():
        n = _number(v)
        if n is not None:
            out.values[_key(k)] = n
        if (c := _colour(v)) is not None:
            out.colours[_key(k)] = c
    out.tint = _colour(m.get("Diffuse Color"))
    n = _number(m.get("Opacity"))
    out.opacity = 1.0 if n is None else min(max(n, 0.0), 1.0)
    return out


def _colour(v) -> np.ndarray | None:
    ok = isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and np.isfinite(x) for x in v)
    return np.clip(np.array(v, np.float32) / 255.0, 0.0, 1.0) if ok else None


def read_json(path: Path) -> dict[str, Settings]:
    """Each material of a Character Creator .json by :func:`_key` of its name (none: another program's file)."""
    out: dict[str, Settings] = {}

    def walk(x) -> None:
        if not isinstance(x, dict):
            return
        for k, v in x.items():
            if k == "Materials" and isinstance(v, dict):
                for name, m in v.items():
                    if isinstance(m, dict) and ("Textures" in m or "Custom Shader" in m):
                        out.setdefault(_key(name), _settings(m))
            else:
                walk(v)

    try:
        walk(json.loads(path.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, RecursionError):
        return {}
    return out


# -- pictures -------------------------------------------------------------------------------------------------------
def green_up(img: np.ndarray) -> bool | None:
    """Whether a normal map's green points up the picture (OpenGL) or down (DirectX); None: it doesn't say. A surface's
    slope along x changes down the picture as its slope down the picture changes along x, so the two agree in one
    convention and oppose in the other."""
    h, w = img.shape[:2]
    if min(h, w) < 16:
        return None
    rows = np.unique(np.linspace(0, h - 2, min(h - 1, 1024)).astype(int))
    a, b = img[rows].astype(np.float32), img[rows + 1].astype(np.float32)
    x = (b[:, :-1, 0] - a[:, :-1, 0]) + (b[:, 1:, 0] - a[:, 1:, 0])
    y = (a[:, 1:, 1] - a[:, :-1, 1]) + (b[:, 1:, 1] - b[:, :-1, 1])
    # a cut between two pieces of skin in the picture is no slope
    ok = (np.abs(x) < 80) & (np.abs(y) < 80)
    size = np.sqrt(float((x[ok] ** 2).sum()) * float((y[ok] ** 2).sum()))
    r = float((x[ok] * y[ok]).sum()) / size if size > 0 else 0.0
    return None if abs(r) < SURE else bool(r < 0)


def _slopes(img: np.ndarray, up: bool) -> np.ndarray:
    """(…, 2) slopes of a normal map's texels, green up."""
    n = img[..., :3].astype(np.float32) / 127.5 - 1.0
    s = n[..., :2] / np.maximum(n[..., 2:], STEEP)
    s[np.abs(img[..., :2].astype(np.float32) - 127.5) <= 0.5] = 0.0  # 127 and 128 both mean flat
    if not up:
        s[..., 1] = -s[..., 1]
    return s


def _boxes(n: int, size: int, tiles: float):
    """(size, n) weights: the mean of a tiled line of ``n`` texels under each of ``size`` texels."""
    from scipy.sparse import csr_matrix

    step = tiles * n / size
    wide = max(step, 1.0)  # finer than the picture: between its two nearest texels
    lo = (np.arange(size) + 0.5) * step - 0.5 * wide
    k = int(np.ceil(wide)) + 1
    at = np.floor(lo).astype(np.int64)[:, None] + np.arange(k)
    w = np.clip(np.minimum(at + 1, lo[:, None] + wide) - np.maximum(at, lo[:, None]), 0.0, None) / wide
    return csr_matrix((w.ravel().astype(np.float32), (np.repeat(np.arange(size), k), at.ravel() % n)), (size, n))


def _at(img: np.ndarray, h: int, w: int, rows: np.ndarray) -> np.ndarray:
    """Some rows of ``img`` at the size (h, w); a smaller picture is blended between its texels."""
    H, W = img.shape[:2]
    if (H, W) == (h, w):
        return img[rows]

    def near(at, n, size):
        x = np.clip((at + 0.5) * n / size - 0.5, 0, n - 1)
        a = np.minimum(x.astype(np.int64), max(n - 2, 0))
        return a, np.minimum(a + 1, n - 1), (x - a).astype(np.float32)

    r0, r1, fr = near(rows, H, h)
    c0, c1, fc = near(np.arange(w), W, w)
    more = (1,) * (img.ndim - 2)
    fr, fc = fr.reshape(-1, 1, *more), fc.reshape(1, -1, *more)
    a, b = img[r0].astype(np.float32), img[r1].astype(np.float32)
    x = a + fr * (b - a)
    return x[:, c0] + fc * (x[:, c1] - x[:, c0])


def _card(m: Material, s: Settings, picture) -> list[str]:
    """Lashes, brows and hair cards in place: the material's opacity and tint, and for the hair shader its own colour from
    root to tip and its dyes. Character Creator doesn't publish that shader: the picture gives light and dark here, the
    settings the colour."""
    used = []
    v, c = s.values, s.colours
    if v.get("activechangehaircolor") and v.get("useroottipcolor") and "rootcolor" in c and "tipcolor" in c:
        own = m.colour[..., :3].astype(np.float32) / 255.0
        h, w = own.shape[:2]
        rows, grey = np.arange(h), own.mean(-1, keepdims=True)
        cover = _at(m.alpha.reshape(*m.alpha.shape[:2], -1)[..., :1], h, w, rows).astype(np.float32) + 1e-3
        shade = np.clip(grey / max(float((grey * cover).sum() / cover.sum()), 1e-3), 0.5, 1.5)
        root = picture("hairrootmap")
        t = np.full((h, w, 1), 0.5, np.float32) if root is None else _at(root[..., :1], h, w, rows).astype(np.float32) / 255.0
        if v.get("invertroottip"):
            t = 1.0 - t
        side = {k: min(max(v.get(f"{k}colorstrength", 1.0), 0.0), 1.0) for k in ("root", "tip")}
        k = side["root"] + t * (side["tip"] - side["root"])
        out = own + k * ((c["rootcolor"] + t * (c["tipcolor"] - c["rootcolor"])) * shade - own)
        strands = picture("hairidmap")
        for n in ("1st", "2nd") if strands is not None else ():
            dye, span = c.get(f"{n}dyecolor"), c.get(f"{n}dyedistributionfromgrayscale")
            if dye is not None and span is not None:
                x = _at(strands[..., :1], h, w, rows).astype(np.float32) / 255.0
                lo, mid, hi = (float(a) for a in span)
                on = np.clip(np.minimum((x - lo) / max(mid - lo, 1e-3), (hi - x) / max(hi - mid, 1e-3)), 0.0, 1.0)
                out += on * min(max(v.get(f"{n}dyestrength", 0.0), 0.0), 1.0) * (dye * shade - out)
        m.colour = np.round(255.0 * np.clip(out, 0.0, 1.0)).astype(np.uint8)
        used.append("hair colour")
    elif s.tint is not None and s.tint.min() < 0.995:
        m.colour = np.round(255.0 * _to_srgb(_to_linear(m.colour[..., :3] / 255.0) * _to_linear(s.tint))).astype(np.uint8)
        used.append("tint")
    return used


def _finish(m: Material, s: Settings, images: _Images, bump: float, micro_bump: float,
            sure_up: bool, usual: bool) -> tuple[list[str], list[str]]:  # fmt: skip
    """One material in place: (what was used, notes)."""
    used, notes = [], []
    v = s.values

    def picture(*names: str) -> np.ndarray | None:
        name = next((x for x in names if x in s.images), None)
        return None if name is None else images.file(s.images[name])

    if not m.mapped and (got := picture("basecolor")) is not None:
        m.colour, m.mapped = got[..., :3], True
    card, flat = bool(CARDS.search(m.name)), int(m.alpha.max())
    if m.alpha.min() == flat and (got := picture("opacity")) is not None:  # an FBX reaches us without its opacity picture
        m.alpha = _scaled(solid_of(got), (flat or 255) / 255.0)
        used.append("opacity")
    if card and s.opacity < 1.0 and flat == 255:  # (less: the file has said it already)
        m.alpha = _scaled(m.alpha, s.opacity)
    if card:
        used += _card(m, s, picture)
    said = 1.0 if m.normal_scaled else s.strength.get("normal", 1.0)  # (an .mtl's own -bm is applied already)
    if m.normal is None and (got := picture("normal")) is not None:
        m.normal = got[..., :3]
    layers = []  # (picture, strength, green up)
    if m.normal is not None:
        up = True if sure_up else green_up(m.normal)
        if (usual if up is None else up) is False:
            notes.append(f"{m.name}: its normal map's green points down (DirectX); turned")
        layers.append((m.normal, bump * said, usual if up is None else up))
    k = v.get("normalmapblendstrength", 0.0)
    if k and (got := picture("normalmapblend")) is not None:
        layers.append((got, bump * k, usual if (up := green_up(got)) is None else up))
        used.append("second normal map")
    micro, tiles = None, max(v.get("micronormaltiling", 1.0), 1e-3)
    k = micro_bump * v.get("micronormalstrength", 0.0)
    if k and (got := picture("micronormal")) is not None:
        up = green_up(got)
        micro = k * _slopes(got, not v.get("flipmicronormaly", 0.0) if up is None else up)
        used.append("micro-normal")
    def region(name: str) -> np.ndarray | None:
        for k, path in s.images.items():
            stem = re.sub(r"\.\w+$", "", path.replace("\\", "/").rsplit("/", 1)[-1]).lower()
            if k in (f"{name}mask", f"{name}map") or k.startswith(MASK_NAMES[name]) or stem.endswith(f"_{name}mask"):
                return images.file(path)
        return None

    mask = picture("micronormalmask") if micro is not None else None

    rough = picture("roughness")
    if rough is not None:
        rough, m.rough_mapped = rough[..., 0], True
        used.append("roughness")
    elif m.rough_mapped:
        rough = m.orm[..., 1]
    areas = []  # (mask channel, added roughness)
    add, scale = 0.0, 1.0
    if rough is not None and v and not v.get("keeporiginalroughness", 0.0):
        scale = v.get("originalroughnessstrength", 1.0)
        add = v.get("microroughnessscale", 0.0)
        rest = v.get("unmaskedroughnessscale", 0.0)
        for name, parts in MASKS.items():
            by = [v.get(f"{p}roughnessscale", 0.0) for p in parts]
            if not (any(by) or rest) or (got := region(name)) is None:
                if any(by):
                    notes.append(f"{m.name}: roughness of {', '.join(p for p, x in zip(parts, by, strict=False) if x)} left out, "
                                 "its mask is not in the .json")  # fmt: skip
                continue
            for c, x in enumerate(by):
                if c == 3 and got[..., 3].min() == 255:  # a picture without a fourth channel says nothing there
                    if x:
                        notes.append(f"{m.name}: roughness of {parts[3]} left out, its mask has no fourth channel")
                    continue
                if x != rest:
                    areas.append((got[..., c], x - rest))  # the masks don't overlap: outside them all is ``rest``
        add += rest
    skin = rough is not None and "microroughnessscale" in v and not v.get("keeporiginalroughness", 0.0)  # its skin shader
    power = SKIN_ROUGHNESS_POWER if skin else 1.0
    if micro is None and len(layers) < 2 and all(k == 1.0 and up for _i, k, up in layers):
        layers = []  # as it is
    if not layers and micro is None and "roughness" not in used and scale == 1.0 and power == 1.0 and not add and not areas:
        return used, notes
    sizes = [i.shape[:2] for i, _k, _u in layers] + ([] if rough is None else [rough.shape])
    if micro is not None:
        sizes.append(m.colour.shape[:2])
    h, w = (max(x[a] for x in sizes) for a in (0, 1))
    normal = np.empty((h, w, 3), np.uint8) if layers or micro is not None else None
    out = np.empty((h, w), np.uint8)
    if micro is not None:
        By, Bx = _boxes(micro.shape[0], h, tiles), _boxes(micro.shape[1], w, tiles)
        across = [(Bx @ x.T).T for x in (micro[..., 0], micro[..., 1], (micro**2).sum(-1))]
    for a in range(0, h, ROWS):
        rows = np.arange(a, min(a + ROWS, h))
        S = np.zeros((len(rows), w, 2), np.float32)
        for img, k, up in layers:
            S += k * _slopes(_at(img, h, w, rows), up)
        lost = 0.0
        if micro is not None:
            B = By[rows]
            fine = np.stack([B @ x for x in across], -1)
            c = 1.0 if mask is None else _at(mask[..., :1], h, w, rows).astype(np.float32) / 255.0
            S += fine[..., :2] * c
            lost = np.maximum(fine[..., 2:] - (fine[..., :2] ** 2).sum(-1, keepdims=True), 0.0) * c * c
            lost = 0.5 * lost[..., 0]  # along each axis
        if normal is not None:
            n = np.concatenate([S, np.ones_like(S[..., :1])], -1)
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            normal[rows] = np.round((n + 1.0) * 127.5).astype(np.uint8)
        if rough is None:  # our own values stay
            continue
        r = _at(rough, h, w, rows).astype(np.float32) / 255.0 * scale + add
        for img, x in areas:
            r = r + x * _at(img, h, w, rows).astype(np.float32) / 255.0
        r = np.clip(r, 0.0, 1.0) ** power
        out[rows] = np.round(255.0 * np.clip((r**4 + 2.0 * lost) ** 0.25, 0.0, 1.0)).astype(np.uint8)
    if normal is not None:
        m.normal = normal
    if rough is not None:
        m.orm = _orm(out, m.orm[..., 2], m.orm[..., 0])
    return used, notes


def finish(look: FileLook, source: str | Path, bump: float = 1.0, micro_bump: float = 1.0) -> None:
    """Combines each material's maps in place, with the settings in the .json beside ``source`` (the file the user picked)
    where there is one. ``bump`` and ``micro_bump`` multiply the file's strengths."""
    source = Path(source)
    beside = source.with_suffix(".json")
    said = read_json(beside) if beside.is_file() else {}
    images = _Images(source.parent)
    sure_up = source.suffix.lower() in (".gltf", ".glb")
    says = [] if sure_up else [green_up(m.normal) for m in look.materials if m.normal is not None]
    usual = says.count(False) <= says.count(True)  # for a map too plain to say: as the file's others
    got: dict[str, list[str]] = {}
    for m in look.materials:
        s = said.get(_key(m.name)) or said.get(_key(re.sub(r"[._]\d{3}$", "", m.name))) or Settings()
        used, notes = _finish(m, s, images, bump, micro_bump, sure_up, usual)
        look.notes += notes
        if used:
            got.setdefault(", ".join(used), []).append(m.name)
    look.notes += [f"from {beside.name}: {k} ({', '.join(v)})" for k, v in got.items()] + images.notes
