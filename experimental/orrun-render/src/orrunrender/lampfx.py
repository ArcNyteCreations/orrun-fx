# SPDX-License-Identifier: GPL-3.0-or-later
"""What stands between a lamp and what it lights: gels, patterns (gobos), IES profiles, flaps (barn doors) and blockers
(flags), and the openings that guide daylight indoors (``LightPortal``).

None of it is geometry the camera or a reflection could see. Each is a factor on the light that travels a straight way from
the lamp to a point, worked out where the film kernel weighs a light sample and where a path meets a lamp
(``slang/lights.slang`` ``lamp_filter``), so both agree and the picture stays unbiased.

Nothing set means nothing compiled: a scene without them runs the program it always ran.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

PATTERNS = ("window", "blinds", "leaves", "branches", "bars", "grid", "dots", "breakup", "clouds", "water", "gradient")
BLOCKER_KINDS = ("rectangle", "disk", "box", "sphere")
MAX_SIDE = 2048  # pattern pictures are shrunk to this
RECORD = 14  # rows a lamp's record takes in g_lx
BLOCK_ROWS = 5
PORTAL_ROWS = 4


@dataclass(eq=False)
class Pattern:
    """A see-through picture in front of a lamp: what is white lets the light through, black holds it back, and colors
    tint it, like a slide.

    - ``image``: one of ``PATTERNS``, or a (H, W, 3) array in linear light, top row first, or a file.
    - ``distance``: how far in front of the lamp it stands [scene units]. 0 puts it on the lamp itself (a picture on a soft box).
      The farther it stands from a lamp of a given size, the sharper it falls. For a point lamp it is a globe round the lamp.
    - ``size``: how wide and high it is (0: just as wide as the light there; a sun: 1).
    - ``repeat``: it goes on for ever; off, there is a dark frame round it.
    """

    image: object = "window"
    distance: float = 0.5
    size: tuple[float, float] = (0.0, 0.0)
    offset: tuple[float, float] = (0.0, 0.0)
    rotation: float = 0.0  # radians
    softness: float = 0.0  # 0..1: blurred by this share of a quarter of its width
    invert: bool = False
    strength: float = 1.0  # 0: no pattern, 1: all of it
    repeat: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.image, str) and self.image not in PATTERNS and not Path(self.image).is_file():
            raise ValueError(f"pattern {self.image!r} is neither a picture file nor one of {PATTERNS}")
        if self.distance < 0 or min(self.size) < 0:
            raise ValueError("a pattern's distance and size can't be negative")


@dataclass(eq=False)
class LampFx:
    """What one lamp has on it. ``flaps``: left, right, top, bottom as (angle in degrees, length): 90 is wide open, 0 straight
    ahead, less than 0 folds in over the lamp; length 0 is no flap. ``factors``: how much it lights by diffuse, glossy and
    transmitted reflection (Blender's three; the fog's is ``Lamp.volume``)."""

    gel: tuple[float, float, float] = (1.0, 1.0, 1.0)
    pattern: Pattern | None = None
    flaps: tuple[tuple[float, float], ...] = ((90.0, 0.0),) * 4
    ies: str = ""  # a photometric file (LM-63), or its text
    factors: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if len(self.flaps) != 4 or min(length for _, length in self.flaps) < 0:
            raise ValueError("a lamp has four flaps (angle, length), left, right, top and bottom")
        if min(self.factors) < 0 or min(self.gel) < 0:
            raise ValueError("a lamp's gel and factors can't be negative")

    @property
    def plain(self) -> bool:
        return (tuple(self.gel) == (1.0, 1.0, 1.0) and (self.pattern is None or self.pattern.strength <= 0)
                and all(length <= 0 for _, length in self.flaps) and not self.ies and tuple(self.factors) == (1.0, 1.0, 1.0))


@dataclass(eq=False)
class Blocker:
    """Something that holds light back and is itself never seen. ``size``: full width, height and depth (a flat one uses two).
    ``density`` 1 stops all light; ``edge`` 0..1 is the share of a flat one or a sphere that fades out; ``color`` tints what comes
    through. ``lamps``: the names of the lamps it works on (none: all of them, the sun too)."""

    kind: str = "rectangle"
    position: tuple[float, float, float] = (0.0, 0.0, 1.0)
    rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    size: tuple[float, float, float] = (1.0, 1.0, 1.0)
    density: float = 1.0
    edge: float = 0.0
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lamps: tuple[str, ...] = ()
    name: str = ""

    def __post_init__(self) -> None:
        if self.kind not in BLOCKER_KINDS:
            raise ValueError(f"blocker kind must be one of {BLOCKER_KINDS}")
        if min(self.size) <= 0:
            raise ValueError("a blocker needs a size")

    def rows(self) -> np.ndarray:
        q = np.asarray(self.rotation, np.float64)
        m = _matrix(q / np.linalg.norm(q)).T / (0.5 * np.asarray(self.size, np.float64))[:, None]
        t = -m @ np.asarray(self.position, np.float64)
        edge = min(max(float(self.edge), 0.0), 1.0)
        return np.array([[*m[0], t[0]], [*m[1], t[1]], [*m[2], t[2]],
                         [BLOCKER_KINDS.index(self.kind), min(max(float(self.density), 0.0), 1.0), edge, 0.0],
                         [*map(float, self.color), 0.0]], np.float32)


@dataclass(eq=False)
class LightPortal:
    """An opening daylight comes through (Blender's area lamp with Portal on): it gives no light, it tells the light samples of
    the world where to look. Put it in the opening, shining into the room (local -Z)."""

    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    size: tuple[float, float] = (1.0, 1.0)
    name: str = ""

    def rows(self) -> np.ndarray:
        q = np.asarray(self.rotation, np.float64)
        m = _matrix(q / np.linalg.norm(q))
        hx, hy = 0.5 * float(self.size[0]), 0.5 * float(self.size[1])
        return np.array([[*map(float, self.position), 0.0], [*m[:, 0], hx], [*m[:, 1], hy], [*-m[:, 2], 0.0]], np.float32)


def plain(fx: LampFx | None, arrays: dict, key: str) -> dict | None:
    """``fx`` as JSON values; a picture held in memory goes to ``arrays`` under ``key``."""
    if fx is None:
        return None
    d = asdict(fx)
    image = d["pattern"]["image"] if d["pattern"] else None
    if isinstance(image, np.ndarray):
        arrays[key] = image
        d["pattern"]["image"] = {"array": key}
    elif isinstance(image, Path):
        d["pattern"]["image"] = str(image)
    return d


def from_plain(d: dict | None, arrays) -> LampFx | None:
    if d is None:
        return None
    d = dict(d)
    p = d.pop("pattern", None)
    if p is not None:
        p = {k: tuple(v) if isinstance(v, list) else v for k, v in p.items()}
        if isinstance(p["image"], dict):
            p["image"] = arrays[p["image"]["array"]]
        p = Pattern(**p)
    flaps = tuple(tuple(f) for f in d.pop("flaps"))
    return LampFx(pattern=p, flaps=flaps, **{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def _matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# -- pictures ----------------------------------------------------------------------------------------------------------


def _blur(img: np.ndarray, sigma: float, wrap: bool) -> np.ndarray:
    """A Gaussian of ``sigma`` pixels; round the edges when the picture repeats, else into black."""
    if sigma < 0.3:
        return img
    h, w = img.shape[:2]
    pad = 0 if wrap else int(math.ceil(3 * sigma))
    a = np.pad(img, ((pad, pad), (pad, pad), (0, 0))) if pad else img
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.rfftfreq(a.shape[1])[None]
    k = np.exp(-2.0 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy))[..., None]
    out = np.fft.irfft2(np.fft.rfft2(a, axes=(0, 1)) * k, s=a.shape[:2], axes=(0, 1))
    return np.maximum(out[pad:pad + h, pad:pad + w], 0.0)


def _tile_noise(n: int, freq: int, seed: int) -> np.ndarray:
    """Smooth noise in 0..1 that repeats at its edges."""
    g = np.random.default_rng(seed).random((freq, freq))
    x = np.arange(n) * freq / n
    i = x.astype(int)
    f = x - i
    f = f * f * (3 - 2 * f)
    a, b = i % freq, (i + 1) % freq
    top = g[np.ix_(a, a)] * (1 - f) + g[np.ix_(a, b)] * f
    low = g[np.ix_(b, a)] * (1 - f) + g[np.ix_(b, b)] * f
    return top * (1 - f[:, None]) + low * f[:, None]


def _fbm(n: int, freq: int, octaves: int, seed: int) -> np.ndarray:
    out, amp, total = np.zeros((n, n)), 1.0, 0.0
    for k in range(octaves):
        out += amp * _tile_noise(n, min(freq << k, n), seed + k)
        total += amp
        amp *= 0.5
    return out / total


def _leaves(n: int, twigs: bool) -> np.ndarray:
    """Shadows of leaves (and the twigs that carry them): dark where they are; repeats at its edges."""
    rng = np.random.default_rng(11 if twigs else 7)
    img = np.ones((n, n))

    def put(cx, cy, reach, test):
        """Draws where ``test(dx, dy)`` holds, in a square of ``reach`` round (cx, cy), going on at the other side."""
        r = int(reach * n) + 2
        jx, jy = int(cx * n), int(cy * n)
        ix, iy = np.arange(jx - r, jx + r + 1), np.arange(jy - r, jy + r + 1)
        dx, dy = np.meshgrid((ix + 0.5) / n - cx, (iy + 0.5) / n - cy)
        part = np.ix_(iy % n, ix % n)
        img[part] = np.where(test(dx, dy), 0.0, img[part])

    def leaf(cx, cy, a, size):
        c, s = math.cos(a), math.sin(a)
        put(cx, cy, size, lambda dx, dy: np.abs(-dx * s + dy * c) < 0.36 * size * np.maximum(
            1 - ((dx * c + dy * s) / size) ** 2, 0) ** 1.4)

    for _ in range(9 if twigs else 0):
        x, y, a = rng.random(), rng.random(), rng.random() * 2 * math.pi
        width = 0.006 + 0.006 * rng.random()
        for k in range(34):
            put(x, y, width, lambda dx, dy, w=width * (1 - k / 45): dx * dx + dy * dy < w * w)
            if k % 4 == 3:
                b = a + rng.choice((-1, 1)) * (0.6 + 0.5 * rng.random())
                size = 0.03 + 0.02 * rng.random()
                leaf(x + math.cos(b) * size, y + math.sin(b) * size, b, size)
            a += rng.normal() * 0.12
            x, y = x + math.cos(a) * 0.012, y + math.sin(a) * 0.012
    for _ in range(0 if twigs else 150):
        leaf(rng.random(), rng.random(), rng.random() * 2 * math.pi, 0.035 + 0.04 * rng.random())
    return img


def _draw(name: str, n: int = 512) -> np.ndarray:
    u, v = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    if name == "window":  # six panes in a frame
        fu, fv = np.abs(((u - 0.04) / 0.92 * 2) % 1 - 0.5), np.abs(((v - 0.04) / 0.92 * 3) % 1 - 0.5)
        a = (fu < 0.46) & (fv < 0.44) & (np.abs(u - 0.5) < 0.46) & (np.abs(v - 0.5) < 0.46)
    elif name == "blinds":
        a = (np.abs((v * 14) % 1 - 0.5) < 0.27) & (np.abs(u - 0.32) > 0.004) & (np.abs(u - 0.68) > 0.004)
    elif name == "bars":
        a = np.abs((u * 8) % 1 - 0.5) < 0.38
    elif name == "grid":
        a = (np.abs((u * 8) % 1 - 0.5) < 0.42) & (np.abs((v * 8) % 1 - 0.5) < 0.42)
    elif name == "dots":
        row = np.floor(v * 8)
        a = ((u * 8 + 0.5 * (row % 2)) % 1 - 0.5) ** 2 + ((v * 8) % 1 - 0.5) ** 2 < 0.34 ** 2
    elif name == "breakup":
        a = np.clip((_fbm(n, 5, 4, 3) - 0.47) * 16 + 0.5, 0, 1)
    elif name == "clouds":
        a = np.clip((_fbm(n, 3, 6, 5) - 0.32) * 2.6, 0.05, 1)
    elif name == "water":  # light through ripples: bright threads where two slow noises cross
        a = 0.0
        for k in range(3):
            r = np.abs(_fbm(n, 5 + 2 * k, 2, 21 + 5 * k) - 0.5)
            a = a + np.exp(-r * (26 + 9 * k))
        a = 0.18 + 0.82 * np.clip(a / 1.5, 0, 1) ** 1.6
    elif name == "gradient":
        a = 1.0 - v
    elif name in ("leaves", "branches"):
        a = _leaves(n, name == "branches")
    else:
        raise ValueError(f"no pattern {name!r}")
    return np.repeat(np.asarray(a, np.float64)[..., None], 3, 2)


_drawn: dict[str, np.ndarray] = {}


def _read_picture(path) -> np.ndarray:
    """A picture file's display values, (H, W, 3) in 0..1, at most MAX_SIDE a side."""
    try:
        import av
    except ImportError as e:
        raise ValueError(f"reading a picture needs PyAV: {e}") from None
    with av.open(str(path)) as f:  # (its errors are OSError or ValueError)
        frame = next(f.decode(video=0), None) if f.streams.video else None
        if frame is None:
            raise ValueError(f"{path} holds no picture")
        k = min(1.0, MAX_SIDE / max(frame.width, frame.height))
        size = {"width": max(1, round(frame.width * k)), "height": max(1, round(frame.height * k))} if k < 1.0 else {}
        return frame.reformat(format="rgb24", **size, **({"interpolation": "AREA"} if size else {})).to_ndarray().astype(np.float64) / 255.0


def picture(image) -> np.ndarray:
    """A pattern's picture as (H, W, 3) linear transmissions in 0..1, top row first."""
    if isinstance(image, str) and image in PATTERNS:
        if image not in _drawn:
            _drawn[image] = _blur(_draw(image), 0.6, True).clip(0, 1)
        return _drawn[image]
    if isinstance(image, str | Path):
        c = _read_picture(image)
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    a = np.asarray(image, np.float64)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    if a.ndim != 3 or a.shape[2] < 3 or max(a.shape[:2]) > 4096:
        raise ValueError("a pattern's picture is (height, width, 3), at most 4096 a side")
    return np.clip(np.nan_to_num(a[..., :3]), 0.0, 1.0)


def pattern_texels(p: Pattern) -> np.ndarray:
    """The picture as the lamp sees it: blurred, turned to its negative, mixed with clear by its strength."""
    img = picture(p.image)
    if p.invert:
        img = 1.0 - img
    img = _blur(img, min(max(p.softness, 0.0), 1.0) * 0.25 * img.shape[1] / 2.0, p.repeat)
    k = min(max(float(p.strength), 0.0), 1.0)
    return (1.0 - k) + k * img


# -- photometric files -------------------------------------------------------------------------------------------------


def read_ies(source) -> np.ndarray:
    """An IES LM-63 file (or its text) as (91 x 2 + 1 vertical angles from straight ahead to straight back, 72 round) relative
    intensities, with mean 1 over the sphere: the lamp keeps its power and the file gives its shape."""
    text = str(source)
    if "TILT" not in text:
        path = Path(text)
        if path.stat().st_size > 8_000_000:
            raise ValueError("this photometric file is too large")
        text = path.read_text(errors="replace")
    lines = text.replace(",", " ").splitlines()
    at = next((i for i, ln in enumerate(lines) if ln.strip().upper().startswith("TILT")), None)
    if at is None:
        raise ValueError("not an IES file: it has no TILT line")
    try:
        nums = [float(t) for t in " ".join(lines[at + 1:]).split()]
        if "INCLUDE" in lines[at].upper():
            nums = nums[2 + 2 * int(nums[1]):]
        nv, nh, kind = int(nums[3]), int(nums[4]), int(nums[5])
        if nv < 2 or nh < 1 or len(nums) < 13 + nv + nh + nv * nh:
            raise ValueError("it ends too early")
        vert, hor = np.array(nums[13:13 + nv]), np.array(nums[13 + nv:13 + nv + nh])
        cd = np.array(nums[13 + nv + nh:13 + nv + nh + nv * nh]).reshape(nh, nv)
    except (ValueError, IndexError) as e:
        raise ValueError(f"not a readable IES file: {e}") from None
    if kind != 1:
        raise ValueError("this IES file is not of type C (the kind room and street lamps have)")
    cd = np.maximum(np.nan_to_num(cd), 0.0)
    theta, phi = np.linspace(0, 180, 183), np.arange(72) * 5.0
    span = hor[-1] - hor[0] if nh > 1 else 0.0  # the part of the circle the file gives; the rest is its mirror image
    a = phi.copy()
    if nh == 1:
        a[:] = hor[0]
    elif span <= 90.5:
        a = np.where(a > 180, 360 - a, a)
        a = np.where(a > 90, 180 - a, a)
    elif span <= 180.5 and hor[0] < 45:
        a = np.where(a > 180, 360 - a, a)
    elif span <= 180.5:  # 90 to 270
        a = np.where(a < 90, 180 - a, np.where(a > 270, 540 - a, a))
    rows = np.array([np.interp(theta, vert, row, left=0.0, right=0.0) for row in cd])
    j = np.clip(np.searchsorted(hor, a, side="right") - 1, 0, max(nh - 2, 0))
    k = np.minimum(j + 1, nh - 1)
    f = np.where(k > j, (a - hor[j]) / np.where(k > j, hor[k] - hor[j], 1.0), 0.0).clip(0, 1)
    out = (rows[j] * (1 - f)[:, None] + rows[k] * f[:, None]).T
    w = np.sin(np.radians(theta))
    mean = (out * w[:, None]).sum() / (w.sum() * out.shape[1])
    if mean <= 0:
        raise ValueError("this IES file gives no light")
    return out / mean


# -- what the kernel reads ---------------------------------------------------------------------------------------------


def _pattern_size(lamp, p: Pattern) -> tuple[float, float]:
    d = float(p.distance)
    if lamp.kind == "spot":
        auto = 2 * max(d, 1e-3) * math.tan(min(0.5 * lamp.spot_size, 1.4)) + 2 * lamp.radius
        auto = (auto, auto)
    elif lamp.kind == "area":
        grow = 0.0 if d <= 0 else 2 * d * math.tan(min(0.5 * lamp.spread, math.pi / 4))
        auto = (lamp.size[0] + grow, lamp.size[1] + grow)
    else:
        auto = (1.0, 1.0)
    return tuple(float(s) if s > 0 else a for s, a in zip(p.size, auto, strict=True))


def record(lamp, fx: LampFx, blockers: list[Blocker], first: int) -> np.ndarray:
    """A lamp's rows of ``g_lx`` when they start at row ``first``: the record, its blockers, its pictures' texels."""
    r = np.zeros((RECORD, 4), np.float32)
    m = lamp.matrix().T
    t = -m @ np.asarray(lamp.position, np.float64)
    r[0] = (*map(float, fx.gel), 0.0)
    r[1:4, :3], r[1:4, 3] = m, t
    parts, at = [r], first + RECORD
    mine = [b.rows() for b in blockers if not b.lamps or lamp.name in b.lamps]
    r[13, :2] = (at, len(mine))
    r[13, 2] = float(max(lamp.radius, 1e-3)) if lamp.kind in ("point", "spot") else 0.0
    parts += mine
    at += BLOCK_ROWS * len(mine)
    r[12, 2:] = -1.0
    r[11] = (*map(float, fx.factors), 0.0)
    if lamp.kind != "sun":
        half = (0.5 * lamp.size[0], 0.5 * lamp.size[1]) if lamp.kind == "area" else (1.05 * max(lamp.radius, 1e-3),) * 2
        r[12, :2] = half
        for k, (angle, length) in enumerate(fx.flaps):
            if length > 0:
                a = math.radians(min(max(angle, -80.0), 180.0))
                r[7 + k] = (math.sin(a), math.cos(a), length, 1.0)
    p = fx.pattern
    if p is not None and p.strength > 0:
        tex = pattern_texels(p)
        h, w = tex.shape[:2]
        globe = lamp.kind == "point"
        sx, sy = _pattern_size(lamp, p)
        d = max(float(p.distance), 1.01 * lamp.radius) if lamp.kind in ("point", "spot") else float(p.distance)  # (a ball shines from its front)
        r[4] = (at, w, h, 2.0 if globe else 1.0)
        r[5] = (1.0 / sx, 1.0 / sy, d, float(bool(p.repeat) or globe))
        r[6] = (*map(float, p.offset), math.cos(p.rotation), math.sin(p.rotation))
        if not p.repeat and not globe:  # (outside its frame a weaker pattern lets as much through as its black does)
            r[0, 3] = 1.0 - min(max(float(p.strength), 0.0), 1.0)
        parts.append(np.concatenate([tex.reshape(-1, 3), np.zeros((h * w, 1))], 1).astype(np.float32))
        at += h * w
    if fx.ies and lamp.kind != "sun":  # (a sun shines one way only)
        tab = read_ies(fx.ies)
        r[12, 2:] = (at, tab.shape[0])
        parts.append(np.repeat(tab.reshape(-1, 1), 4, 1).astype(np.float32))
    return np.concatenate(parts)


def table(scene, lamp_of: dict[int, object], n_materials: int) -> tuple[np.ndarray, bool, int, bool]:
    """(``g_lx``, whether some lamp has something on it, how many portals there are, whether some lamp lights diffuse, glossy or
    see-through things less). ``lamp_of``: the lamp behind each emitting material, -1 the sun. Row 0: portals, the first row of the
    table (sun, then materials) that says where each lamp's record starts (0: it has none)."""
    portals = list(getattr(scene, "light_portals", None) or ())
    blockers = list(getattr(scene, "blockers", None) or ())
    head = 1 + PORTAL_ROWS * len(portals)
    has = {m: la for m, la in lamp_of.items() if (la.fx is not None and not la.fx.plain)
           or any(not b.lamps or la.name in b.lamps for b in blockers)}
    n_dir = (n_materials + 1 + 3) // 4 if has else 0
    rows = np.zeros((head + n_dir, 4), np.float32)
    rows[0] = (len(portals), head, 0, 0)
    for i, p in enumerate(portals):
        rows[1 + PORTAL_ROWS * i:1 + PORTAL_ROWS * (i + 1)] = p.rows()
    parts, at = [rows], head + n_dir
    starts = np.zeros(4 * n_dir, np.float32)
    for m, la in has.items():
        rec = record(la, la.fx or LampFx(), blockers, at)
        starts[m + 1] = at
        parts.append(rec)
        at += len(rec)
    if at >= 1 << 24:
        raise ValueError("the pictures on the lamps are too large together; use smaller ones")
    rows[head:] = starts.reshape(-1, 4)
    shares = any(la.fx is not None and tuple(la.fx.factors) != (1.0, 1.0, 1.0) for la in has.values())
    return np.concatenate(parts), bool(has), len(portals), shares
