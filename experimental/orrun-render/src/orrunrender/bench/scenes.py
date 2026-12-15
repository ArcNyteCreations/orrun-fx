"""Benchmark scenes (see the design page, "What better than Cycles means").

Each function returns a Scene that both Orrun Render and Cycles render. R1 adds:
- ``cornell``  B1: the Cornell box, meshes only (target 2: agree with Cycles where both are right).
- ``furnace``  white furnace: a grey sphere (mesh or splat surfels) in a uniform white environment.
  A convex Lambertian object there must look exactly ``albedo * environment`` (target 1).
- ``hybrid``   B7-lite: splat surfels in a mesh room, lit by a mesh light; the surfels and meshes
  shadow and hide each other (target 6). Cycles renders the surfels as disc meshes whose shader mixes a
  Transparent BSDF by the same Gaussian alpha, so both renderers should agree.
R2 adds ``chart`` (B2, spectral colour). The hair phase adds ``groom``: curly hair (capsule splats with the
Huang hair BSDF) on a head, against Cycles' Principled Hair (Huang model) on the same curves. R3 adds:
- ``skin``     B4: subsurface "skin" on a head-sized sphere and a thin ear-like ellipsoid lit from behind,
  so light shows through the thin part. ``kind="mesh"`` is the polygon reference (both renderers);
  ``kind="surfel"`` is the same shapes as closed shells of 2D surfels (ours; Cycles gets disc meshes).
"""

from __future__ import annotations

import math

import numpy as np

from ..principled import Principled
from ..scene import Camera, Gaussians, Scene, box, quad, quat_from_axis_angle, quat_shining, uv_sphere


def cornell(width: int = 128, height: int = 128, max_bounces: int = 8) -> Scene:
    s = Scene(camera=Camera(position=(0.0, -3.9, 1.0), target=(0.0, 0.0, 1.0), fov_deg=39.3,
                            width=width, height=height), max_bounces=max_bounces)
    white = s.add_material((0.73, 0.73, 0.73))
    red = s.add_material((0.65, 0.05, 0.05))
    green = s.add_material((0.12, 0.45, 0.15))
    light = s.add_material((0.78, 0.78, 0.78), emission=(17.0, 12.0, 4.0))
    s.add_mesh("floor", *quad((-1, -1, 0), (2, 0, 0), (0, 2, 0)), white)
    s.add_mesh("ceiling", *quad((-1, -1, 2), (0, 2, 0), (2, 0, 0)), white)
    s.add_mesh("back", *quad((-1, 1, 0), (2, 0, 0), (0, 0, 2)), white)
    s.add_mesh("left", *quad((-1, -1, 0), (0, 2, 0), (0, 0, 2)), red)
    s.add_mesh("right", *quad((1, -1, 0), (0, 0, 2), (0, 2, 0)), green)
    s.add_mesh("light", *quad((-0.25, -0.2, 1.995), (0.5, 0, 0), (0, 0.4, 0)), light)
    from ..scene import box

    def rotated_box(center, size, angle):
        v, t = box(-np.asarray(size) / 2, np.asarray(size) / 2)
        c, si = math.cos(angle), math.sin(angle)
        r = np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]])
        return v @ r.T + np.asarray(center), t

    s.add_mesh("tall_box", *rotated_box((-0.33, 0.3, 0.6), (0.6, 0.6, 1.2), math.radians(18)), white)
    s.add_mesh("short_box", *rotated_box((0.35, -0.3, 0.3), (0.6, 0.6, 0.6), math.radians(-17)), white)
    return s


def sphere_surfels(center, radius: float, count: int, albedo, opacity: float = 1.0, coverage: float = 2.2) -> Gaussians:
    """Flat surfels tangent to a sphere, spread evenly (Fibonacci sphere). ``coverage`` sets disc size
    against spacing, so the shell is closed and light can't leak between discs."""
    i = np.arange(count) + 0.5
    phi = np.arccos(1 - 2 * i / count)
    theta = math.pi * (1 + 5**0.5) * i
    n = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    pos = np.asarray(center) + radius * n
    spacing = radius * math.sqrt(4 * math.pi / count)
    sigma = coverage * spacing / CUTOFF_FOR_SPACING
    rots = np.array([_quat_z_to(v) for v in n])
    scales = np.column_stack([np.full(count, sigma), np.full(count, sigma), np.zeros(count)])
    return Gaussians(pos, scales, rots, np.full(count, opacity), np.tile(np.asarray(albedo, dtype=float), (count, 1)))


CUTOFF_FOR_SPACING = 3.0


def ellipsoid_surfels(center, radii, count: int, albedo, opacity: float = 1.0, coverage: float = 2.2) -> Gaussians:
    """Flat surfels tangent to an axis-aligned ellipsoid, normals outward. Each disc is sized from the
    area its Fibonacci point covers, so thin and wide parts are closed alike."""
    a = np.asarray(radii, dtype=np.float64)
    i = np.arange(count) + 0.5
    phi = np.arccos(1 - 2 * i / count)
    theta = math.pi * (1 + 5**0.5) * i
    u = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    pos = np.asarray(center) + u * a
    g = u / a  # gradient of the implicit function: the outward normal
    gn = np.linalg.norm(g, axis=1)
    normals = g / gn[:, None]
    area = (4 * math.pi / count) * np.prod(a) * gn  # unit-sphere patch mapped onto the ellipsoid
    sigma = coverage * np.sqrt(area) / CUTOFF_FOR_SPACING
    rots = np.array([_quat_z_to(v) for v in normals])
    scales = np.column_stack([sigma, sigma, np.zeros(count)])
    return Gaussians(pos, scales, rots, np.full(count, opacity), np.tile(np.asarray(albedo, dtype=float), (count, 1)))


def _quat_z_to(v) -> np.ndarray:
    """Quaternion turning +Z onto unit vector v."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.asarray(v, dtype=float)
    c = float(np.dot(z, v))
    if c > 1 - 1e-9:
        return np.array([1.0, 0, 0, 0])
    if c < -1 + 1e-9:
        return np.array([0.0, 1.0, 0, 0])
    axis = np.cross(z, v)
    return quat_from_axis_angle(axis, math.acos(c))


PRINCIPLED_FURNACE = {
    "metal": Principled(metallic=1.0, roughness=0.6),
    "glass": Principled(transmission_weight=1.0, roughness=0.4),
    "plastic": Principled(roughness=0.4),
    "coat": Principled(roughness=0.5, coat_weight=1.0, coat_roughness=0.2),
    "sheen": Principled(roughness=0.7, sheen_weight=1.0, sheen_roughness=0.5),
}


def field_sphere(centre, radius: float, cell: float):
    """A sphere as a unified-field brick set (``orrunrender.field.from_sdf``), cell ``cell``."""
    from ..field import from_sdf  # noqa: PLC0415

    c = np.asarray(centre, np.float64)
    return from_sdf(lambda p: np.linalg.norm(p - c, axis=1) - radius, c - radius, c + radius, cell)


def furnace(kind: str = "mesh", albedo: float = 0.8, width: int = 64, height: int = 64) -> Scene:
    s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=40, width=width, height=height),
              environment=(1.0, 1.0, 1.0), max_bounces=32)
    if kind == "mesh":
        m = s.add_material((albedo,) * 3)
        s.add_mesh("sphere", *uv_sphere((0, 0, 0), 0.8, 48, 96), m)
    elif kind == "surfel":
        s.add_gaussians(sphere_surfels((0, 0, 0), 0.8, 6000, (albedo,) * 3, opacity=1.0))
    elif kind == "hair":
        # a tuft of crossing white fibres: light bounces between them, and must all come back out
        rng = np.random.default_rng(5)
        strands = []
        for _ in range(24):
            a = rng.normal(size=3)
            a /= np.linalg.norm(a)
            c = rng.uniform(-0.3, 0.3, 3)
            t = np.linspace(-0.9, 0.9, 9)[:, None]
            strands.append(c + t * a)
        s.add_gaussians(strand_capsules(strands, 0.04, melanin=0.0 if albedo >= 1.0 else 0.5))
    elif kind in PRINCIPLED_FURNACE:
        # Principled BSDF (orrunrender.principled) on a white sphere: energy-conserving lobes give back the sky
        m = s.add_material((albedo,) * 3, bsdf=PRINCIPLED_FURNACE[kind])
        s.add_mesh("sphere", *uv_sphere((0, 0, 0), 0.8, 48, 96), m)
    elif kind == "field":
        # FR1: the sphere as unified-field bricks (32 cells across its radius)
        m = s.add_material((albedo,) * 3)
        s.add_field("sphere", field_sphere((0, 0, 0), 0.8, 0.025), m)
    elif kind == "gaussian":
        # one opaque round 3D Gaussian: every ray that stops on it sees a convex shape lit by a white sky
        s.add_gaussians(Gaussians([[0, 0, 0]], [[0.3, 0.3, 0.3]], [[1, 0, 0, 0]], [1.0], [[albedo] * 3]))
    else:
        raise ValueError(f"unknown furnace kind {kind!r}")
    return s


def strand_capsules(strands, radius: float, melanin: float = 0.5, redness: float = 0.3, roughness: float = 0.3,
                    tilt_deg: float = 2.0, object_name: str = "hair") -> Gaussians:
    """Hair splats (the orrunfx.hair.splats layout) from polylines: one capsule per segment, local x along
    the segment, scales = (half length, radius, radius)."""
    pos, rot, sc = [], [], []
    for pts in strands:
        pts = np.asarray(pts, np.float64)
        a, b = pts[:-1], pts[1:]
        d = b - a
        ln = np.linalg.norm(d, axis=1)
        x = d / ln[:, None]
        ref = np.where(np.abs(x[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        y = np.cross(ref, x)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        z = np.cross(x, y)
        pos.append(0.5 * (a + b))
        rot.append(_quat_from_frames(x, y, z))
        sc.append(np.column_stack([0.5 * ln, np.full(len(ln), radius), np.full(len(ln), radius)]))
    pos, rot, sc = np.concatenate(pos), np.concatenate(rot), np.concatenate(sc)
    n = len(pos)
    hair = np.tile([melanin, redness, roughness, roughness, tilt_deg], (n, 1))
    from ..hair import sigma_rgb  # noqa: PLC0415

    preview = np.exp(-4.0 * sigma_rgb(hair))
    return Gaussians(pos, sc, rot, np.ones(n), preview, object_names=[object_name], hair=hair)


def _quat_from_frames(x, y, z) -> np.ndarray:
    """(w, x, y, z) quaternions of rotation matrices with columns x, y, z."""
    m = np.stack([x, y, z], axis=2)
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = np.zeros((len(m), 4))
    for i in range(len(m)):
        r = m[i]
        if tr[i] > 0:
            k = 2.0 * math.sqrt(1.0 + tr[i])
            q[i] = (0.25 * k, (r[2, 1] - r[1, 2]) / k, (r[0, 2] - r[2, 0]) / k, (r[1, 0] - r[0, 1]) / k)
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            k = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
            q[i] = ((r[2, 1] - r[1, 2]) / k, 0.25 * k, (r[0, 1] + r[1, 0]) / k, (r[0, 2] + r[2, 0]) / k)
        elif r[1, 1] > r[2, 2]:
            k = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
            q[i] = ((r[0, 2] - r[2, 0]) / k, (r[0, 1] + r[1, 0]) / k, 0.25 * k, (r[1, 2] + r[2, 1]) / k)
        else:
            k = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
            q[i] = ((r[1, 0] - r[0, 1]) / k, (r[0, 2] + r[2, 0]) / k, (r[1, 2] + r[2, 1]) / k, 0.25 * k)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def curly_groom(strands: int = 20000, segments: int = 8, seed: int = 11, head=(0.0, 0.0, 1.0),
                head_radius: float = 0.5) -> list[np.ndarray]:
    """Polylines for a curly groom on the upper half of a head sphere: each strand leaves the scalp along
    the normal, droops under gravity and curls around its own direction."""
    rng = np.random.default_rng(seed)
    out = []
    head = np.asarray(head, np.float64)
    for _ in range(strands):
        while True:
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            if v[2] > -0.15:
                break
        root = head + head_radius * v
        length = rng.uniform(0.22, 0.38)
        side = np.cross(v, [0.0, 0.0, 1.0])
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
        up = np.cross(side, v)
        phase = rng.uniform(0, 2 * math.pi)
        turns = rng.uniform(1.0, 2.5)
        amp = rng.uniform(0.015, 0.03)
        t = np.linspace(0.0, 1.0, segments + 1)[:, None]
        dirn = v[None, :] * (1.0 - t * 0.6) + np.array([0.0, 0.0, -1.0]) * (t * 0.9)
        dirn /= np.linalg.norm(dirn, axis=1, keepdims=True)
        spine = root + np.cumsum(np.concatenate([[[0, 0, 0]], dirn[:-1] * (length / segments)]), axis=0)
        ang = phase + 2 * math.pi * turns * t[:, 0]
        curl = amp * (np.cos(ang)[:, None] * side + np.sin(ang)[:, None] * up) * np.minimum(1.0, 4.0 * t)
        out.append(spine + curl)
    return out


def groom(width: int = 128, height: int = 128, strands: int = 20000, max_bounces: int = 8, melanin: float = 0.45,
          redness: float = 0.35, roughness: float = 0.3) -> Scene:
    """Hair gate scene: a curly brown groom (``strands`` x 8 capsule splats) on a grey head sphere, key light
    from the upper side and a dim sky, so both the highlight (R), the coloured glow (TT/TRT) and multiple
    scattering between fibres show."""
    s = Scene(camera=Camera(position=(0.0, -2.6, 1.25), target=(0.0, 0.0, 0.95), fov_deg=40, width=width,
                            height=height), environment=(0.08, 0.09, 0.11), max_bounces=max_bounces)
    grey = s.add_material((0.5, 0.45, 0.4), name="head")
    light = s.add_material(emission=(25.0, 24.0, 22.0), name="key")
    s.add_mesh("head", *uv_sphere((0.0, 0.0, 1.0), 0.5, 32, 64), grey)
    s.add_mesh("floor", *quad((-3, -3, 0), (6, 0, 0), (0, 6, 0)), grey)
    s.add_mesh("key", *quad((-1.6, -1.2, 2.2), (0, 0.8, 0), (0.8, 0, 0)), light)
    radius = 0.004 if strands >= 5000 else 0.004 * math.sqrt(5000 / max(strands, 1))
    s.add_gaussians(strand_capsules(curly_groom(strands), radius, melanin, redness, roughness))
    return s


def hybrid(width: int = 128, height: int = 128, max_bounces: int = 8, opacity: float = 0.9) -> Scene:
    """Splat surfels and meshes in one room: a surfel sphere and a translucent surfel sheet beside a
    mesh box, a mesh light above. Tests both shadow directions and depth order."""
    s = Scene(camera=Camera(position=(0.0, -3.6, 1.1), target=(0.0, 0.0, 0.7), fov_deg=45,
                            width=width, height=height), max_bounces=max_bounces)
    white = s.add_material((0.7, 0.7, 0.7))
    blue = s.add_material((0.15, 0.25, 0.7))
    light = s.add_material((0.0, 0.0, 0.0), emission=(12.0, 11.0, 9.0))
    s.add_mesh("floor", *quad((-2, -2, 0), (4, 0, 0), (0, 4, 0)), white)
    s.add_mesh("back", *quad((-2, 1.5, 0), (4, 0, 0), (0, 0, 3)), white)
    s.add_mesh("light", *quad((-0.4, -0.6, 2.4), (0, 0.8, 0), (0.8, 0, 0)), light)
    from ..scene import box

    s.add_mesh("box", *box((0.25, -0.2, 0.0), (0.85, 0.4, 0.7)), blue)
    # an opaque splat sphere (skin-like orange) on the left, casting a shadow on the floor and box
    s.add_gaussians(sphere_surfels((-0.45, 0.0, 0.45), 0.42, 2500, (0.8, 0.45, 0.3), opacity=1.0))
    # a translucent splat sheet in front of the box: the box shows through it, and it casts a soft shadow
    xs, zs = np.meshgrid(np.linspace(0.15, 0.95, 9), np.linspace(0.85, 1.45, 7))
    n = xs.size
    # every disc at its own depth (1 mm steps): Cycles counts exactly coplanar, overlapping transparent
    # faces only once (measured: a 5x5 overlapping sheet let through 0.43 of the light instead of 0.08),
    # while Orrun Render counts every one; real splat sheets are never exactly coplanar
    depth = np.random.default_rng(7).permutation(n) - n // 2
    pos = np.column_stack([xs.ravel(), -0.5 + 0.001 * depth, zs.ravel()])
    rot = np.tile(quat_from_axis_angle((1, 0, 0), math.pi / 2), (n, 1))  # disc normal along -Y (faces the camera)
    scales = np.column_stack([np.full(n, 0.06), np.full(n, 0.06), np.zeros(n)])
    s.add_gaussians(Gaussians(pos, scales, rot, np.full(n, opacity * 0.6), np.tile([0.3, 0.75, 0.35], (n, 1))))
    return s


# ColorChecker Classic patch colours (8-bit sRGB, the widely published BabelColor averages), row by row
COLORCHECKER_SRGB8 = [
    (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
    (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
    (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
    (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
]


def srgb8_to_linear(c) -> np.ndarray:
    x = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def chart(width: int = 192, height: int = 128, light: str = "d65", max_bounces: int = 4) -> Scene:
    """B2: a 6 x 4 colour chart on a dark board, lit by one large light behind the camera. ``light`` is
    ``d65`` (daylight white) or ``a`` (tungsten: a 2856 K blackbody, CIE illuminant A). Spectral renders
    differ from RGB ones here: the light's spectrum times each patch's spectrum is not RGB times RGB."""
    s = Scene(camera=Camera(position=(0.0, -2.2, 0.0), target=(0.0, 0.0, 0.0), fov_deg=34.0,
                            width=width, height=height), max_bounces=max_bounces)
    board = s.add_material((0.03, 0.03, 0.03))
    s.add_mesh("board", *quad((-0.8, 0.01, -0.55), (1.6, 0, 0), (0, 0, 1.1)), board)
    size, gap = 0.2, 0.04
    for i, rgb8 in enumerate(COLORCHECKER_SRGB8):
        r, c = divmod(i, 6)
        x0 = -3 * (size + gap) + gap / 2 + c * (size + gap)
        z0 = 2 * (size + gap) - gap / 2 - (r + 1) * (size + gap) + gap
        m = s.add_material(tuple(srgb8_to_linear(rgb8)))
        s.add_mesh(f"patch{i}", *quad((x0, 0.0, z0), (size, 0, 0), (0, 0, size)), m)
    if light == "d65":
        lm = s.add_material((0, 0, 0), emission=(6.0, 6.0, 6.0))
    elif light == "a":
        lm = s.add_material((0, 0, 0), emission=(6.0, 6.0, 6.0), blackbody_k=2856.0)
    else:
        raise ValueError(f"unknown light {light!r}")
    s.add_mesh("light", *quad((-1.0, -2.6, -0.8), (2.0, 0, 0), (0, 0, 1.6)), lm)
    return s


def chart_patch_centres(scene: Scene) -> list[tuple[int, int]]:
    """Pixel (row, column) of each patch centre in the chart scene's image."""
    cam = scene.camera
    pos, right, up, fwd = cam.basis()
    tan_half = math.tan(math.radians(cam.fov_deg) / 2)
    out = []
    for mesh in scene.meshes:
        if not mesh.name.startswith("patch"):
            continue
        c = mesh.vertices.mean(axis=0) - pos
        x = np.dot(c, right) / np.dot(c, fwd) / tan_half
        y = np.dot(c, up) / np.dot(c, fwd) / (tan_half * cam.height / cam.width)
        out.append((int((1 - y) / 2 * cam.height), int((x + 1) / 2 * cam.width)))
    return out


# B4 skin parameters: a skin-like colour and mean free paths in proportion to a 0.5 m "head" (real skin
# has about (1.0, 0.4, 0.2) mm mean free paths against a ~0.1 m head; the bench is 5x more translucent so
# the thin part glows and differences show)
SKIN_ALBEDO = (0.8, 0.5, 0.38)
SKIN_RADIUS = (0.12, 0.05, 0.025)
HEAD = ((-0.3, 0.0, 0.55), 0.45)
EAR = ((0.45, 0.1, 0.6), (0.3, 0.05, 0.34))


def skin(width: int = 128, height: int = 128, kind: str = "mesh", max_bounces: int = 8,
         surfels: int = 24000) -> Scene:
    s = Scene(camera=Camera(position=(0.15, -2.6, 0.75), target=(0.1, 0.0, 0.55), fov_deg=42,
                            width=width, height=height), environment=(0.04, 0.045, 0.05), max_bounces=max_bounces)
    floor = s.add_material((0.45, 0.45, 0.45))
    key = s.add_material((0.0, 0.0, 0.0), emission=(6.0, 5.6, 5.2))
    s.add_mesh("floor", *quad((-2, -2, 0), (4, 0, 0), (0, 4, 0)), floor)
    # a back light hidden behind the ear (it shows through the thin part) and a soft key from front left
    s.add_mesh("back", *quad((0.33, 0.55, 0.45), (0.24, 0, 0), (0, 0, 0.3)), key)
    fill = s.add_material((0.0, 0.0, 0.0), emission=(3.0, 3.0, 3.2))
    s.add_mesh("key", *quad((-1.4, -1.6, 0.5), (0.9, 0, 0), (0, 0, 0.9)), fill)
    if kind == "mesh":
        m = s.add_material(SKIN_ALBEDO, subsurface=1.0, subsurface_radius=SKIN_RADIUS)
        s.add_mesh("head", *uv_sphere(HEAD[0], HEAD[1], 64, 128), m)
        v, t = uv_sphere((0, 0, 0), 1.0, 64, 128)
        s.add_mesh("ear", v * np.asarray(EAR[1]) + np.asarray(EAR[0]), t, m)
    elif kind == "surfel":
        n_head = int(surfels * 0.6)
        head = ellipsoid_surfels(HEAD[0], (HEAD[1],) * 3, n_head, SKIN_ALBEDO)
        ear = ellipsoid_surfels(EAR[0], EAR[1], surfels - n_head, SKIN_ALBEDO)
        g = Gaussians.concat([head, ear])
        g.subsurface[:] = 1.0
        g.subsurface_radius[:] = SKIN_RADIUS
        s.add_gaussians(g)
    else:
        raise ValueError(f"unknown skin kind {kind!r}")
    return s


def materials(width: int = 192, height: int = 128, max_bounces: int = 8) -> Scene:
    """Principled BSDF gate: five balls (gold metal, rough glass, coated red plastic, blue fabric with sheen,
    tinted rough metal) on a grey floor under one area light and a dim sky."""
    s = Scene(camera=Camera(position=(0, -6.5, 1.6), target=(0, 0, 0.55), width=width, height=height, fov_deg=55),
              environment=(0.15, 0.16, 0.2), max_bounces=max_bounces)
    s.materials = []
    floor = s.add_material((0.45, 0.45, 0.45))
    lamp = s.add_material((0.0, 0.0, 0.0), emission=(10.0, 10.0, 10.0))
    s.add_mesh("floor", np.array([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], float),
               np.array([[0, 1, 2], [0, 2, 3]]), floor)
    s.add_mesh("lamp", np.array([[-1.2, -1.5, 4], [1.2, -1.5, 4], [1.2, 0.9, 4], [-1.2, 0.9, 4]], float),
               np.array([[0, 2, 1], [0, 3, 2]]), lamp)
    balls = [((1.0, 0.77, 0.34), Principled(metallic=1.0, roughness=0.25)),
             ((1.0, 1.0, 1.0), Principled(transmission_weight=1.0, roughness=0.15)),
             ((0.6, 0.08, 0.07), Principled(roughness=0.45, coat_weight=1.0, coat_roughness=0.05)),
             ((0.12, 0.2, 0.5), Principled(roughness=0.8, sheen_weight=1.0, sheen_roughness=0.4)),
             ((0.55, 0.57, 0.6), Principled(metallic=1.0, roughness=0.55, specular_tint=(0.9, 0.7, 0.5)))]
    for k, (col, b) in enumerate(balls):
        m = s.add_material(col, bsdf=b, name=f"ball{k}")
        s.add_mesh(f"ball{k}", *uv_sphere((-2.6 + 1.3 * k, 0, 0.55), 0.55, 32, 64), m)
    return s


def lamps(width: int = 192, height: int = 128, max_bounces: int = 8) -> Scene:
    """Lamps gate: Blender's four lamp kinds (a warm spot, a cool rectangle, a wall-washing ellipse, a
    point and a low sun) on a floor and wall with a box and two balls. No lamp is in view, so Cycles'
    per-version camera visibility of lamps does not matter."""
    s = Scene(camera=Camera(position=(0, -6.5, 1.6), target=(0, 0, 0.55), width=width, height=height, fov_deg=55),
              environment=(0.02, 0.02, 0.03), max_bounces=max_bounces)
    s.materials = []
    floor = s.add_material((0.45, 0.45, 0.45))
    wall = s.add_material((0.6, 0.55, 0.5))
    white = s.add_material((0.75, 0.75, 0.75))
    s.add_mesh("floor", *quad((-6, -7, 0), (12, 0, 0), (0, 10, 0)), floor)
    s.add_mesh("wall", *quad((-6, 3, 0), (0, 0, 5), (12, 0, 0)), wall)
    s.add_mesh("box", *box((-2.2, -0.6, 0), (-1.2, 0.4, 1.0)), white)
    gold = s.add_material((1.0, 0.77, 0.34), bsdf=Principled(metallic=1.0, roughness=0.3), name="gold")
    plastic = s.add_material((0.15, 0.35, 0.6), bsdf=Principled(roughness=0.35), name="plastic")
    s.add_mesh("gold", *uv_sphere((0.8, 0.0, 0.55), 0.55, 32, 64), gold)
    s.add_mesh("plastic", *uv_sphere((2.4, 0.6, 0.45), 0.45, 32, 64), plastic)
    aim = lambda p, t: quat_shining(np.subtract(t, p))  # noqa: E731
    s.add_lamp("spot", power=400.0, color=(1.0, 0.85, 0.6), position=(2.5, -1.5, 3.5), radius=0.05,
               rotation=aim((2.5, -1.5, 3.5), (0.8, 0.0, 0.3)), spot_size=math.radians(40), spot_blend=0.3,
               name="spot")
    s.add_lamp("area", power=150.0, color=(0.7, 0.8, 1.0), position=(-2.0, 0.5, 3.8), size=(1.0, 0.6),
               rotation=aim((-2.0, 0.5, 3.8), (-1.5, 0.0, 0.0)), name="rect")
    s.add_lamp("area", power=60.0, color=(1.0, 0.9, 0.8), position=(0.0, 2.2, 3.9), size=(0.5, 0.5),
               shape="ellipse", rotation=aim((0.0, 2.2, 3.9), (0.0, 3.0, 1.5)), name="ellipse")
    s.add_lamp("point", power=80.0, color=(1.0, 0.6, 0.4), position=(-0.5, -2.0, 3.6), radius=0.1, name="point")
    s.add_lamp("sun", power=2.0, color=(1.0, 0.95, 0.85), rotation=quat_shining((-0.5, 0.6, -0.6)),
               angle=math.radians(3.0), name="sun")
    return s


SCENES = {"cornell": cornell, "furnace": furnace, "hybrid": hybrid, "chart": chart, "skin": skin, "groom": groom,
          "materials": materials, "lamps": lamps}
# town (N2b) is registered after its definition below


def skin_slab(params, res: int = 8) -> Scene:
    """N1: a flat half-space of biophysical skin (``orrunrender.skin.SkinParams``) under a white sky, seen
    straight down, in metres, with an index-matched smooth entry: the scene ``bench.mitsuba.skin_slab``
    rebuilds from Mitsuba's own media."""
    s = Scene(camera=Camera(position=(0, 0, 0.3), target=(0, 0, 0), up=(0, 1, 0), fov_deg=1, width=res, height=res),
              environment=(1, 1, 1), max_bounces=8)
    m = s.add_material(subsurface=1.0, subsurface_ior=1.0, subsurface_roughness=0.0, skin=params)
    s.add_mesh("slab", *box((-1, -1, -0.5), (1, 1, 0)), m)
    return s


def town(width: int = 160, height: int = 96, lamps: int = 400, seed: int = 3, max_bounces: int = 4) -> Scene:
    """N2b many-light scene: a night street of ``lamps`` small lamps of mixed power among boxes and
    splat bushes, seen at a low angle. Each shading point is lit by a few nearby lamps out of hundreds,
    which is what a light tree is for."""
    rng = np.random.default_rng(seed)
    s = Scene(camera=Camera(position=(0.0, -9.0, 2.2), target=(0.0, 4.0, 0.0), fov_deg=60, width=width,
                            height=height), environment=(0.002, 0.002, 0.004), max_bounces=max_bounces)
    ground = s.add_material(albedo=(0.45, 0.45, 0.42), name="ground")
    wall = s.add_material(albedo=(0.7, 0.6, 0.5), name="wall")
    s.add_mesh("ground", *quad((-12, -12, 0), (24, 0, 0), (0, 24, 0)), ground)
    for i in range(30):
        c = rng.uniform((-10, -6, 0), (10, 11, 0))
        h = rng.uniform(0.5, 2.5)
        s.add_mesh(f"house{i}", *box(c - (0.6, 0.6, 0), c + (0.6, 0.6, h)), wall)
    for i in range(lamps):
        c = rng.uniform((-11, -8, 0.2), (11, 11, 1.2))
        power = rng.choice([4.0, 20.0, 80.0])
        warm = (1.0, 0.75, 0.45) if rng.random() < 0.7 else (0.6, 0.8, 1.0)
        m = s.add_material(emission=tuple(power * np.array(warm)), name=f"lamp{i}")
        e = 0.06
        s.add_mesh(f"lamp{i}", *quad(c - (e, e, 0), (2 * e, 0, 0), (0, 2 * e, 0)), m)
    g = sphere_surfels((2.0, 0.0, 0.5), 0.5, 1500, (0.2, 0.5, 0.15))
    g.object_names = ["bush"]
    s.add_gaussians(g)
    return s


SCENES["town"] = town


_FIELD_PROPS: dict = {}


def field_prop(cell: float = 0.004):
    """FR5: a hero prop as unified-field bricks (cached per cell): a rounded box with a ball sunk into its top and a
    hole through it, 0.6 m wide; flat faces, rounded edges, a sharp rim where the hole cuts the box."""
    if cell in _FIELD_PROPS:
        return _FIELD_PROPS[cell]
    from ..field import from_sdf  # noqa: PLC0415

    def sdf(p):
        q = np.abs(p - (0.0, 0.0, 0.2)) - (0.26, 0.18, 0.16)
        rbox = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0) - 0.04
        ball = np.linalg.norm(p - (0.08, 0.0, 0.42), axis=1) - 0.13
        hole = np.linalg.norm(p[:, [0, 2]] - (-0.12, 0.2), axis=1) - 0.07  # along y
        return np.maximum(np.minimum(rbox, ball), -hole)

    bs = from_sdf(sdf, (-0.31, -0.23, -0.01), (0.31, 0.23, 0.56), cell)
    _FIELD_PROPS[cell] = bs
    return bs


def field_hall(width: int = 192, height: int = 108, max_bounces: int = 6, props: int = 40, cell: float = 0.004,
               seed: int = 5) -> Scene:
    """FR5 viewport scene: a hall of brick-store props seen at 1080p, the way the Stage shows a set. One hero prop
    near the camera (its 4 mm cells about a pixel), ``props`` instances of the same store receding to 25 m (their
    cells far below a pixel: the levels of detail's case), a mesh figure (a character stand-in: body, head) and mesh
    walls and floor, lit by a sun, a window-sized area lamp and the sky."""
    rng = np.random.default_rng(seed)
    s = Scene(camera=Camera(position=(0.4, -2.2, 1.1), target=(0.0, 3.0, 0.45), fov_deg=55, width=width,
                            height=height), environment=(0.18, 0.21, 0.26), max_bounces=max_bounces)
    floor = s.add_material((0.42, 0.40, 0.37), name="floor")
    wall = s.add_material((0.62, 0.6, 0.56), name="wall")
    clay = s.add_material((0.7, 0.45, 0.3), bsdf=Principled(roughness=0.45), name="clay")
    steel = s.add_material((0.8, 0.8, 0.82), bsdf=Principled(metallic=1.0, roughness=0.25), name="steel")
    skin = s.add_material((0.75, 0.55, 0.45), name="figure")
    s.add_mesh("floor", *quad((-6, -4, 0), (12, 0, 0), (0, 34, 0)), floor)
    s.add_mesh("left", *quad((-6, -4, 0), (0, 34, 0), (0, 0, 5)), wall)
    s.add_mesh("right", *quad((6, -4, 0), (0, 0, 5), (0, 34, 0)), wall)
    bs = field_prop(cell)
    s.add_field("hero", bs, clay, np.array([[0.94, -0.34, 0, 0.0], [0.34, 0.94, 0, 0.3], [0, 0, 1, 0.0]]))
    for i in range(props):
        y = 1.5 + 23.5 * (i + rng.random()) / props
        x = rng.uniform(-5.0, 5.0)
        a = rng.uniform(0, 2 * math.pi)
        k = rng.uniform(0.8, 2.5)
        c, sn = math.cos(a) * k, math.sin(a) * k
        s.add_field(f"prop{i}", bs, steel if i % 3 == 0 else clay,
                    np.array([[c, -sn, 0, x], [sn, c, 0, y], [0, 0, k, 0.0]]))
    s.add_mesh("body", *uv_sphere((-0.9, 0.8, 0.75), 0.3, 24, 48), skin)  # a mesh figure in the same frame
    s.add_mesh("head", *uv_sphere((-0.9, 0.8, 1.27), 0.14, 24, 48), skin)
    s.add_lamp("sun", power=3.0, color=(1.0, 0.93, 0.82), rotation=quat_shining((0.4, 0.5, -0.75)),
               angle=math.radians(2.0), name="sun")
    s.add_lamp("area", power=300.0, color=(0.85, 0.9, 1.0), position=(-3.0, 0.0, 4.5), size=(1.5, 1.0),
               rotation=quat_shining((0.3, 0.1, -1.0)), name="window")
    return s


SCENES["field_hall"] = field_hall


# -- FR9: a posed body through a shell map ----------------------------------------------------------------------
def capsule_mesh(half: float, radius: float, segments: int = 32, body_rings: int = 24, cap_rings: int = 8):
    """A closed, welded capsule along x (from -half to +half, plus round caps): vertices and triangles."""
    rows = []  # (x, ring radius) from the -x pole to the +x pole
    for i in range(1, cap_rings + 1):
        a = math.pi / 2 * (1 - i / cap_rings)
        rows.append((-half - radius * math.sin(a), radius * math.cos(a)))
    for i in range(1, body_rings):
        rows.append((-half + 2 * half * i / body_rings, radius))
    for i in range(cap_rings):
        a = math.pi / 2 * i / cap_rings
        rows.append((half + radius * math.sin(a), radius * math.cos(a)))
    verts = [(-half - radius, 0.0, 0.0)]
    for x, rr in rows:
        for j in range(segments):
            ph = 2 * math.pi * j / segments
            verts.append((x, rr * math.cos(ph), rr * math.sin(ph)))
    verts.append((half + radius, 0.0, 0.0))
    tris = [[0, 1 + (j + 1) % segments, 1 + j] for j in range(segments)]
    for i in range(len(rows) - 1):
        a, b = 1 + i * segments, 1 + (i + 1) * segments
        for j in range(segments):
            j2 = (j + 1) % segments
            tris += [[a + j, a + j2, b + j2], [a + j, b + j2, b + j]]
    last = len(verts) - 1
    a = 1 + (len(rows) - 1) * segments
    tris += [[a + j, a + (j + 1) % segments, last] for j in range(segments)]
    return np.array(verts, np.float64), np.array(tris, np.int64)


def field_capsule(half: float, radius: float, cell: float):
    """The capsule of ``capsule_mesh`` as a brick store (exact distance to its axis segment, minus the radius)."""
    from ..field import from_sdf  # noqa: PLC0415

    def dist(p):
        q = np.zeros_like(p)
        q[:, 0] = np.clip(p[:, 0], -half, half)
        return np.linalg.norm(p - q, axis=1) - radius

    pad = np.array([half + radius, radius, radius])
    return from_sdf(dist, -pad, pad, cell)


def bend(verts, angle_deg: float, blend: float, axis=(0.0, 1.0, 0.0)):
    """Linear blend skinning of a two-bone limb along x, jointed at the origin: points past x = 0 turn by
    ``angle_deg`` about ``axis``, blended over |x| < ``blend`` (smoothstep weights)."""
    v = np.asarray(verts, np.float64)
    a = np.radians(angle_deg)
    k = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    x = np.clip((v[:, 0] + blend) / (2 * blend), 0.0, 1.0)
    w = x * x * (3 - 2 * x)
    return v * (1 - w[:, None]) + (v @ R.T) * w[:, None]


INNER_MM, OUTER_MM = 0.5, 0.5  # the finger's shell: the surface lies within tens of um of the sheet, relief 0.12 mm


def posed_finger(width: int = 128, height: int = 128, angle: float = 50.0, cell: float = 2.5e-4,
                 max_bounces: int = 8, skin: bool = True):
    """FR9 bench: a finger-sized capsule (radius 8 mm, 70 mm long) whose rest store is posed through a shell map,
    bent ``angle`` degrees at its middle joint. Returns (scene, shell, rest sheet vertices)."""
    from ..scene import SkinParams  # noqa: PLC0415
    from ..shell import ShellMap  # noqa: PLC0415

    half, r = 0.035, 0.008
    s = Scene(camera=Camera(position=(0.02, -0.12, 0.05), target=(0.01, 0.0, 0.01), fov_deg=40,
                            width=width, height=height), environment=(0.4, 0.42, 0.45), max_bounces=max_bounces)
    s.lamps = []
    if skin:
        mat = s.add_material((0.8, 0.6, 0.5), subsurface=1.0, subsurface_radius=(1.0, 0.35, 0.2), skin=SkinParams())
    else:
        mat = s.add_material((0.8, 0.6, 0.5))
    bs = field_capsule(half, r, cell)
    v, t = capsule_mesh(half, r, segments=48, body_rings=40, cap_rings=10)
    sh = ShellMap.build(v, t, inner=INNER_MM * 1e-3, outer=OUTER_MM * 1e-3, name="finger")
    sh.pose(bend(v, angle, 0.01))
    s.add_field("finger", bs, mat, shell=sh)
    return s, sh, v
