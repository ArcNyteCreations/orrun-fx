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
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..core import progress
from .look_read import FileLook, Material, _Images, _orm, _scaled, _to_linear, _to_srgb, solid_of

ROWS = 256  # picture rows worked on at a time
SURE = 0.1  # how clearly a normal map's own shape must say which way its green points
STEEP = 0.1  # least blue a slope is read from
# region masks: by the picture's own file name (Std_Skin_Head_NMUILMask.tga) or the name the .json gives it
MASKS = {"nmuil": ("nose", "mouth", "upperlid", "innerlid"), "cfulc": ("cheek", "forehead", "upperlip", "chin"),
         "en": ("ear", "neck"), "rgba": ("rchannel", "gchannel", "bchannel", "achannel")}
MASK_NAMES = {"nmuil": "nosemouth", "cfulc": "cheekfore", "en": "earneck", "rgba": "rgbaarea"}  # fmt: skip
CARDS = re.compile(r"lash|brow|hair|beard|mustache|moustache", re.I)
SHINE = 0.08 / ((1.44 - 1) / (1.44 + 1)) ** 2  # its "_Specular" (Unreal's: 0.08 reflected at 1) as a share of our skin's own
# Its eye shader draws the iris bigger than the picture has it. Not published: read off one body's picture (iris 12.0 mm and
# pupil 5.7 mm across, "Iris UV Radius" 0.21, "Pupil Scale" 0.955). At its usual radius, 0.16, the iris comes out as painted.
IRIS_PAINTED = 0.1265  # the iris' radius in its eye pictures, as a share of their width
IRIS_SEEN = 0.776  # the radius it is seen at for an "Iris UV Radius" of 1 (the edge's fade, "Limbus UV Width Color", too)
PUPIL_SEEN = 1.124  # how much its lens enlarges the pupil within the iris
# settings that do nothing at 0, with what only they switch on: not worth a note then
SWITCHES = {"activehumancolor": (), "activeblendmap": ("blendmapcolor", "blendmapstrength", "blendmask"),
            "active": ("skincolorrange", "range", "skinpreset", "red", "yellow", "black"),
            "basecolorblend2strength": ("basecolorblend2",), "basecolormapbrightness": (), "basecolormapsaturation": (),
            "blendmap2strength": ("eyeblendmap2",), "irisinnerscale": ("irisinnercolor", "innerirismask")}  # fmt: skip
PLAIN_SHINE = 0.5  # the specular level of any plain surface (4 % seen straight on), as Blender counts it
SKIN_ROUGHNESS_POWER = 0.75  # its skin's roughness to ours: the setting soupday's cc_blender_tools uses for Cycles


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


class _Seen(dict):
    """A dict that remembers what was asked for, so an import can say what it left out."""

    def __init__(self, *a):
        super().__init__(*a)
        self.seen = set()

    def __getitem__(self, k):
        self.seen.add(k)
        return super().__getitem__(k)

    def __contains__(self, k):
        self.seen.add(k)
        return super().__contains__(k)

    def get(self, k, default=None):
        self.seen.add(k)
        return super().get(k, default)


@dataclass
class Settings:
    """What the .json says about one material."""

    images: dict[str, str] = field(default_factory=_Seen)  # basecolor, normal, roughness, normalmapblend, ... : file
    strength: dict[str, float] = field(default_factory=dict)  # of the images that have one, 1 = as painted
    values: dict[str, float] = field(default_factory=_Seen)  # the shader's numbers
    colours: dict[str, np.ndarray] = field(default_factory=_Seen)  # ... and its colours, 0 to 1 (light, not screen numbers)
    tint: np.ndarray | None = None  # what the colour picture is multiplied by
    opacity: float = 1.0
    labels: dict[str, str] = field(default_factory=dict)  # each setting and picture as the file writes it
    inside: bool = False  # it names a scattering of its own
    glow: float = 0.0
    wrinkle: dict = field(default_factory=dict)  # its "Wrinkle" block, as it is

    def unused(self) -> list[str]:
        """What it says that nothing asked for, but for what is switched off."""
        off = {w for k, more in SWITCHES.items() if dict.get(self.values, k, 1.0) == 0.0 for w in (k, *more)}
        out = [self.labels.get(k, k) for d in (self.values, self.colours, self.images) for k in d
               if k not in getattr(d, "seen", ()) and k not in off and not k.startswith("padding") and not (d is self.images and k in ("basecolor", "normal", "opacity"))]
        return out + ["Subsurface Scatter"] * self.inside + ["Self Illumination"] * (self.glow > 0.0)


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
                out.labels[_key(k)] = f"{k} picture"
                n = _number(v.get("Strength"))
                if n is not None:
                    out.strength[_key(k)] = n / 100.0
    values = custom.get("Variable")
    for k, v in (values if isinstance(values, dict) else {}).items():
        out.labels.setdefault(_key(k), k)
        if (c := _colour(v)) is not None:
            out.colours[_key(k)] = c
        elif (n := _number(v)) is not None:
            out.values[_key(k)] = n
    out.wrinkle = w if isinstance(w := m.get("Wrinkle"), dict) else {}
    out.tint = _colour(m.get("Diffuse Color"))
    n = _number(m.get("Opacity"))
    out.inside = isinstance(m.get("Subsurface Scatter"), dict)
    out.glow = _number(m.get("Self Illumination")) or 0.0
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
    """Lashes, brows and hair cards in place: the material's tint, and for the hair shader its own colour from
    root to tip and its dyes. Character Creator doesn't publish that shader. Where root and tip are at full strength nothing of
    the picture's own colour is left, not even its light and dark: that is how cc_blender_tools mixes them, and CC4's own
    picture shows one even brown. The colours are light, not screen numbers: read as screen numbers brows come out half
    as bright as in its own picture. How much of a hair's plain shine is left, "Hair Specular Map Strength", goes with it."""
    used = []
    v, c = s.values, s.colours
    if v.get("activechangehaircolor") and v.get("useroottipcolor") and "rootcolor" in c and "tipcolor" in c:
        own = _to_linear(m.colour[..., :3] / 255.0).astype(np.float32)
        own = 1.0 + min(max(v.get("basecolormapstrength", 1.0), 0.0), 1.0) * (own - 1.0)
        h, w = own.shape[:2]
        rows = np.arange(h)
        root = picture("hairrootmap")
        t = np.full((h, w, 1), 0.5, np.float32) if root is None else _at(root[..., :1], h, w, rows).astype(np.float32) / 255.0
        if v.get("invertroottip"):
            t = 1.0 - t
        side = {k: min(max(v.get(f"{k}colorstrength", 1.0), 0.0), 1.0) for k in ("root", "tip")}
        k = side["root"] + t * (side["tip"] - side["root"])
        out = own + k * ((c["rootcolor"] + t * (c["tipcolor"] - c["rootcolor"])) - own)
        strands = picture("hairidmap")
        for n in ("1st", "2nd") if strands is not None else ():
            dye, span = c.get(f"{n}dyecolor"), c.get(f"{n}dyedistributionfromgrayscale")
            if dye is not None and span is not None:
                x = _at(strands[..., :1], h, w, rows).astype(np.float32) / 255.0
                lo, mid, hi = (float(a) for a in span)
                on = _smooth(np.minimum((x - lo) / max(mid - lo, 1e-3), (hi - x) / max(hi - mid, 1e-3)))
                out += on * min(max(v.get(f"{n}dyestrength", 0.0), 0.0), 1.0) * (dye - out)
        m.colour = np.round(255.0 * _to_srgb(out)).astype(np.uint8)
        used.append("hair color")
    if (k := v.get("hairspecularmapstrength")) is not None:
        got = picture("specular")
        level = min(max(k, 0.0), 1.0) * (1.0 if got is None else float(got[..., 0].mean()) / 255.0)
        m.shine = np.full((4, 4), round(255.0 * min(level / PLAIN_SHINE, 1.0)), np.uint8)
        used.append("hair shine")
    return used


def _tint(m: Material, s: Settings) -> list[str]:
    """What the material's colour picture is multiplied by, unless the file itself said it already."""
    if s.tint is None or s.tint.min() >= 0.995 or m.tinted:
        return []
    m.colour = np.round(255.0 * _to_srgb(_to_linear(m.colour[..., :3] / 255.0) * _to_linear(s.tint))).astype(np.uint8)
    m.tinted = True
    return ["tint"]


def _mouth(m: Material, s: Settings, picture) -> list[str]:
    """Teeth, gums and tongue in place: the brightness and paleness set for each. CC4's "Gums Mask" is white on the teeth."""
    v = s.values
    if "teethbrightness" in v or "gumsbrightness" in v:
        gums = picture("gumsmask")
        if gums is None:
            return []
        parts = [("teeth", False), ("gums", True)]
    elif {"brightness", "desaturation"} <= v.keys():
        gums, parts = None, [("", True)]
    else:
        return []
    set_to = {on: (max(v.get(f"{k}brightness", 1.0), 0.0), min(max(v.get(f"{k}desaturation", 0.0), 0.0), 1.0)) for k, on in parts}
    if all(x == (1.0, 0.0) for x in set_to.values()):
        return []
    h, w = m.colour.shape[:2]
    out = np.empty((h, w, 3), np.uint8)
    for a in range(0, h, ROWS):
        rows = np.arange(a, min(a + ROWS, h))
        c = _to_linear(m.colour[rows][..., :3] / 255.0)
        grey = (c @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
        made = {on: k * (c + pale * (grey - c)) for on, (k, pale) in set_to.items()}
        if gums is None:
            c = made[True]
        else:
            t = 1.0 - _at(gums[..., :1], h, w, rows).astype(np.float32) / 255.0
            c = made[False] + t * (made[True] - made[False])
        out[rows] = np.round(255.0 * _to_srgb(c)).astype(np.uint8)
    m.colour = out
    return ["brightness of teeth and gums" if gums is not None else "brightness"]


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _eye_shadow(m: Material, s: Settings) -> list[str]:
    """The soft shade Character Creator lays over the eye, in place, from its settings alone (its picture is empty). Its sheet
    runs from the outer corner (u 0) to the inner, from the lower lid (v 0) to the upper. Each side is full up to its own
    number from the edge and gone at the range beyond. That reading and the plain strengths are ours: the shader isn't
    published. Past the tear duct's place there is no shade (as cc_blender_tools reads that setting, faded over half of what is
    left of the sheet): the pink corner of the eye stays pink. The sheet is a filter with no light of its own, or a black pupil
    would turn brown behind it: light crosses it on its way in and out, so each crossing takes the root of what is left."""
    v, n = s.values, 256
    across = (np.arange(n, dtype=np.float32) + 0.5) / n
    u, down = np.meshgrid(across, across)  # rows from the upper lid

    def side(name: str, d: np.ndarray) -> np.ndarray:
        a = min(max(v.get(name, 0.0), 0.0), 1.0)
        wide = (1.0 - a) * min(max(v.get(f"{name}range", 1.0), 0.0), 1.0)
        return (1.0 - _smooth((d - a) / max(wide, 1e-3))) * (dict.get(v, name) is not None)

    duct = min(max(v.get("tearductposition", 1.0), 0.0), 1.0)
    here = 1.0 - _smooth((u - duct) / (0.5 * (1.0 - duct))) if duct < 0.999 else 1.0
    left, light = np.ones((n, n), np.float32), np.zeros((n, n, 3), np.float32)
    for k in ("shadow", "shadow2"):
        clear = np.ones_like(left)
        for name, d in (("top", down), ("bottom", 1.0 - down), ("innercorner", 1.0 - u), ("outercorner", u)):
            clear *= 1.0 - side(k + name, d)
        a = min(max(v.get(f"{k}strength", 0.0), 0.0), 1.0) * (1.0 - clear) * here
        light = light * (1.0 - a[..., None]) + a[..., None] * s.colours.get(f"{k}color", np.zeros(3, np.float32))
        left *= 1.0 - a
    cover = 1.0 - left
    if np.max(cover) < 0.004:
        return []
    m.colour = np.round(255.0 * _to_srgb(np.sqrt(left[..., None] + light))).astype(np.uint8)
    m.alpha = np.round(255.0 * cover).astype(np.uint8)
    m.orm, m.mapped, m.shade = _orm(1.0, 0.0), True, True
    return ["the soft shade round the eyes"]


def _eye(m: Material, s: Settings, images: _Images) -> list[str]:
    """An eyeball in place, as the cornea's shader ``s`` paints it: the iris at its set size, its pupil, the whites from their
    own picture, the brightness of both. Our cornea bends no light, so what the lens does to the sizes is in the picture."""
    v, c = s.values, s.colours

    def light(k: str) -> np.ndarray | None:
        got = images.file(s.images[k]) if k in s.images else None
        return None if got is None else _to_linear(got[..., :3] / 255.0).astype(np.float32)

    iris = light("basecolor")
    if iris is None:
        iris = _to_linear(m.colour[..., :3] / 255.0).astype(np.float32)
    whites = light("sclera")
    if whites is None:
        whites = iris
    h, w = iris.shape[:2]
    if min(h, w) < 16:
        return []
    edge = min(max(IRIS_SEEN * v.get("irisuvradius", 0.16), 0.02), 0.5)
    fade = min(max(IRIS_SEEN * v.get("limbusuvwidthcolor", 0.055) / edge, 0.02), 1.0)
    pupil = min(max(v.get("pupilscale", 1.0) * PUPIL_SEEN, 0.5), 2.0)
    bright = max(v.get("iriscolorbrightness", 1.0), 0.0) * c.get("iriscolor", np.ones(3, np.float32))
    pale = max(v.get("sclerabrightness", 1.0), 0.0)
    out = np.empty((h, w, 3), np.uint8)
    x = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
    for a in range(0, h, ROWS):
        rows = np.arange(a, min(a + ROWS, h))
        y = ((rows + 0.5) / h - 0.5).astype(np.float32)[:, None]
        r = np.maximum(np.hypot(x, y), 1e-6)
        q = r / edge  # 1 at the iris' edge
        # where in the picture: the middle stretched for the pupil, and past the edge no further than its dark ring
        at = np.minimum(q, 0.97) * (1.0 / pupil + (1.0 - 1.0 / pupil) * _smooth((q - 0.4) / 0.6)) * IRIS_PAINTED / r
        u, t = (x * at + 0.5) * w - 0.5, (y * at + 0.5) * h - 0.5
        i, j = (np.clip(np.floor(k).astype(np.int64), 0, n - 2) for k, n in ((u, w), (t, h)))
        fu, ft = np.clip(u - i, 0.0, 1.0)[..., None], np.clip(t - j, 0.0, 1.0)[..., None]
        inner = (iris[j, i] * (1 - fu) + iris[j, i + 1] * fu) * (1 - ft) + (iris[j + 1, i] * (1 - fu) + iris[j + 1, i + 1] * fu) * ft
        k = _smooth((q - 0.95) / fade)[..., None]
        out[rows] = np.round(255.0 * _to_srgb(inner * bright * (1 - k) + _at(whites, h, w, rows) * pale * k)).astype(np.uint8)
    m.colour, m.mapped = out, True
    return ["iris and pupil size, whites and their brightness"]


def _finish(m: Material, s: Settings, images: _Images, bump: float, micro_bump: float,
            sure_up: bool, usual: bool) -> tuple[list[str], list[str]]:  # fmt: skip
    """One material in place: (what was used, notes)."""
    progress.check()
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
    if "shadowstrength" in s.values and "shadowtop" in s.values:
        return used + _eye_shadow(m, s), notes
    if "hair color" not in used:
        used += _tint(m, s) + _mouth(m, s, picture)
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
    def region(name: str) -> str | None:
        for k, path in s.images.items():
            stem = re.sub(r"\.\w+$", "", path.replace("\\", "/").rsplit("/", 1)[-1]).lower()
            if k in (f"{name}mask", f"{name}map") or k.startswith(MASK_NAMES[name]) or stem.endswith(f"_{name}mask"):
                return s.images[k]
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
            file = region(name)
            got = images.file(file) if file is not None and (any(by) or rest) else None
            if got is None:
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
    if "microroughnessscale" not in v and m.orm[..., 2].max() == 0 and (got := picture("metallic")) is not None and got[..., 0].max() > 2:
        m.orm = _orm(m.orm[..., 1], got[..., 0], m.orm[..., 0])
        used.append("metal")
    if v.get("specular") is not None and "microroughnessscale" in v:
        level, got = min(max(v["specular"] * SHINE, 0.0), 1.0), picture("specularmask")
        if got is not None or level < 0.995:
            m.shine = _scaled(np.full((4, 4), 255, np.uint8) if got is None else got[..., 0], level)
            used.append("shine mask" if got is not None else "shine")
        if (got := picture("mouthcavitymaskandao")) is not None:  # red, green and blue: inside the mouth and nostrils nothing shines
            shut = got[..., :3].min(-1)  # (its darkening, "Nostril Ao" and such, is left out: the light finds these places dark itself)
            if m.shine is not None:
                size = tuple(max(x) for x in zip(shut.shape, m.shine.shape, strict=True))
                shut = np.round(_at(m.shine, *size, np.arange(size[0])) * (_at(shut, *size, np.arange(size[0])) / 255.0)).astype(np.uint8)
            m.shine = shut
            used.append("no shine in mouth and nostrils")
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


def _creases(m: Material, s: Settings, folder: Path, finish_one) -> tuple[Any, list[str]]:
    """The moving wrinkles of ``m`` (not finished yet), and notes: each skin is ``m`` with that skin's own pictures, finished the
    same way (``finish_one(material, settings, images)``), so that only the creases differ. None when the file has none."""
    from . import wrinkles as W

    def numbers(name: str, n: int) -> list[float]:
        got = s.wrinkle.get(name)
        got = got if isinstance(got, list) else []
        return [1.0 if i >= len(got) or (x := _number(got[i])) is None else x for i in range(n)]

    pictures = s.wrinkle.get("Textures")
    said = [str(x) for x in s.wrinkle.get("WrinkleRules") or []] if isinstance(s.wrinkle.get("WrinkleRules"), list) else []
    if not isinstance(pictures, dict) or not said:
        return None, []
    rules, unknown = {}, []
    for text, k in zip(said, numbers("WrinkleRuleWeights", len(said)), strict=True):
        if (r := W.parse_rule(text)) is None:
            unknown.append(text)
        else:
            rules[r] = k
    notes = [f"{m.name}: wrinkles we don't know, left out: {', '.join(unknown)}"] if unknown else []
    skins: list = []
    flows: list = []
    for k in range(1, W.SETS + 1):
        images = _Images(folder)  # its own: these are big, and nothing else asks for them

        def picture(what: str, k=k, images=images) -> tuple[str, np.ndarray | None]:
            v = pictures.get(f"{what}_{k}")
            path = v.get("Texture Path") if isinstance(v, dict) else None
            return (path, images.file(path)) if isinstance(path, str) and path else ("", None)

        got = {name: picture(what) for name, what in (("basecolor", "Diffuse"), ("normal", "Normal"), ("roughness", "Roughness"))}
        flows.append(None if (flow := picture("Flow")[1]) is None else flow[..., 0].copy())
        have = {name: im for name, (_path, im) in got.items() if im is not None}
        if len(have) < len(got):
            notes += [*images.notes, f"{m.name}: wrinkle set {k} left out, it needs its colour, normal and roughness pictures"]
            skins.append(None)
            continue
        skin = replace(m, colour=have["basecolor"][..., :3], normal=have["normal"][..., :3], mapped=True, rough_mapped=True,
                       normal_scaled=False, tinted=False)  # fmt: skip
        finish_one(skin, replace(s, images=_Seen({**s.images, **{a: path for a, (path, _im) in got.items()}})), images)
        skins.append(skin)
    rules = {r: k for r, k in rules.items() if skins[r.skin] is not None}
    whole = _number(s.wrinkle.get("WrinkleOverallWeight"))
    return (W.Creases(skins, flows, rules, 1.0 if whole is None else whole) if rules else None), notes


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
    for i, m in enumerate(look.materials):
        progress.step("Combining its pictures", i, len(look.materials))
        s = said.get(_key(m.name)) or said.get(_key(re.sub(r"[._]\d{3}$", "", m.name))) or Settings()
        creases, more = _creases(m, s, source.parent, lambda m, s, images: _finish(m, s, images, bump, micro_bump, sure_up, usual)) if s.wrinkle else (None, [])
        used, notes = _finish(m, s, images, bump, micro_bump, sure_up, usual)
        notes += more
        if creases is not None and m.normal is not None and m.rough_mapped and m.mapped:
            m.creases = creases
            used.append("moving wrinkles")
        for part, lens in said.items():
            if "irisuvradius" in lens.values and part.replace("cornea", "eye") == _key(m.name) != part:
                used += _eye(m, lens, images)
        look.notes += notes
        if used:
            got.setdefault(", ".join(used), []).append(m.name)
    look.notes += [f"from {beside.name}: {k} ({', '.join(v)})" for k, v in got.items()] + images.notes
    left: dict[str, list[str]] = {}
    for m in look.materials:
        s = said.get(_key(m.name))
        if s is not None and (names := s.unused()):
            left.setdefault(", ".join(names), []).append(m.name)
    look.notes += [f"in {beside.name}, not used ({', '.join(v)}): {k}" for k, v in left.items()]
