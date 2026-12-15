# SPDX-License-Identifier: GPL-3.0-or-later
"""FR1 path tracer core: Slang (Vulkan and D3D12, one source) against Orrun Render's Warp renderer on the 4090.

    python bench.py OUT [--apis vulkan,d3d12] [--only flip,speed,compile,qt,host,app]

- flip: FR1 hard/smooth x diffuse/glossy, FR2 tiles (baked U0 hard), FR3 golden store (sharp edges, 3-level page
  tables), FR8 strands (groom on a field head, white tuft furnace, vellus at finger macro), FR9 posed finger
  (diffuse, glossy) through its shell. Reference = Warp at REF_SPP. Noise floor = FLIP(Warp at SPP, other seed). Slang at SPP (other seed)
  must sit within it. Same-seed FLIP (Slang vs Warp, same sample streams) shows the port is the same renderer.
- speed: end-to-end paths per second at 1920x1080 (camera ray, shading, sun NEE + shadow ray, 3 bounces), best
  of 5 batches of 16 spp: FR1 hard glossy (1 object), 10,000 instances (mixed Lambert / metal), FR8 groom
  (20,000 Catmull-Rom strands on a field head) and FR9 posed finger (0.25 mm store bent through its shell).
- compile: cold (fresh caches and a salted program no cache has seen) and warm, process start to first frame, in
  subprocesses; Warp with an empty kernel cache.
- qt: 1080p in a native child QWidget's swapchain, 1 spp a frame (moving camera: accumulation reset each frame).
- host: SlangPy host costs (frame recording, buffer upload/streaming, BLAS/TLAS builds, instance writes).
- app: headless render_picture, device rebuild after close (device-lost stand-in).
- film: FR6 film mode (slang.FilmRenderer) against render.py's film path: meshes + emissive triangles, the five
  lamp kinds over Principled, a field skin ball (SSS walk, f16 skin tiles), a blackbody volume, and spectral
  (hero wavelengths) skin. Same seed against Warp on CPU (equal but for rounding and light-tree ties), film ms/spp
  on the 1080p skin ball; with SLANG_BENCH_FILM_CUDA=1 also the flip rule against Warp on CUDA and speed x Warp.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # repository root
RES, SPP, REF_SPP = 512, 256, 4096
W, H = 1920, 1080


def log(tag, obj):
    print(f"RESULT {tag} {json.dumps(obj)}", flush=True)


# -- scenes ----------------------------------------------------------------------------------------------------
def fr1_scene(name, mat, res=RES, w=None, h=None):
    from orrunrender.bench.field import scene_for, u0_bricks

    s = scene_for(name, res, mat, bricks=u0_bricks(name))
    if w:
        s.camera.width, s.camera.height = w, h
    return s


def tiles_scene(res=RES):
    from orrunrender.bench import field_materials as FM
    from orrunrender.bench.field import u0_bricks

    bs = FM.bake_all(u0_bricks("hard"))
    return FM.shot_scene([("hard", bs, None)], res, (1.3, -1.1, 0.9), (0, 0, 0))


def _sun_scene(cam):
    from orrunrender.scene import Scene, quat_from_axis_angle

    s = Scene(camera=cam, environment=(0.15, 0.17, 0.2), max_bounces=3)
    s.add_lamp("sun", power=3.0, rotation=tuple(quat_from_axis_angle([1.0, 0.6, 0.0], math.radians(40))),
               angle=math.radians(2.0))
    return s


def golden_scene(res=RES):
    from orrunrender import field_store as FS
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera

    st = FS.open_store(ROOT / "tests/data/unified/golden-bricks/assembly")
    lo, hi = (np.asarray(v, float) for v in st.bounds())
    ctr, rad = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
    s = _sun_scene(Camera(position=tuple(ctr + np.array([1.5, -1.3, 1.0]) * rad), target=tuple(ctr), fov_deg=40.0,
                          width=res, height=res))
    m = s.add_material((0.7, 0.55, 0.4), bsdf=Principled(roughness=0.3))
    for k, (name, b, mx) in enumerate(st.field_instances()):
        s.add_field(f"{name}-{k}", b, m, mx)
    return s


def instanced_scene(n_side=100, w=W, h=H, seed=1):
    """n_side^2 instances of the two U0 stores (alternating) on a jittered grid, random turn and scale, seen from
    above at a grazing angle so rays cross many instance boxes (the slang-measure scene, same seed)."""
    from orrunrender.bench.field import u0_bricks
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera

    hard, smooth = u0_bricks("hard"), u0_bricks("smooth")
    rng = np.random.default_rng(seed)
    sp = 1.6
    ext = n_side * sp
    s = _sun_scene(Camera(position=(-0.08 * ext, -0.08 * ext, 0.12 * ext + 2.0), target=(0.6 * ext, 0.6 * ext, 0.0),
                          fov_deg=55.0, width=w, height=h))
    m0 = s.add_material((0.7, 0.55, 0.4))
    m1 = s.add_material((0.5, 0.6, 0.7), bsdf=Principled(metallic=1.0, roughness=0.15))
    k = 0
    for j in range(n_side):
        for i in range(n_side):
            a = rng.uniform(0, 2 * np.pi)
            sc = rng.uniform(0.6, 1.4)
            c, sn = math.cos(a), math.sin(a)
            m = np.zeros((3, 4))
            m[:3, :3] = sc * np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
            m[:, 3] = [i * sp + rng.uniform(-0.3, 0.3), j * sp + rng.uniform(-0.3, 0.3), 0.0]
            s.add_field(f"i{k}", hard if (i + j) % 2 == 0 else smooth, m0 if k % 3 else m1, m)
            k += 1
    return s


def _warp_source_hash() -> str:
    """Hash of the Warp renderer's sources (orrunrender/*.py outside slang/ and bench/): a reference image is
    reused only while the renderer that drew it is unchanged."""
    import hashlib

    import orrunrender

    root = Path(orrunrender.__file__).parent
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        rel = f.relative_to(root).as_posix()
        if rel.startswith(("slang/", "bench/")):
            continue
        h.update(rel.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:16]


def warp_render(scene, spp, seed, case=None, **kw):
    """Warp's picture. With ``case`` and SLANG_BENCH_REF_CACHE set (the 4090 PC keeps that folder between runs,
    pods restore it from the Actions cache), the picture is reused while the Warp sources are unchanged: Warp is the
    frozen oracle, and its compiles plus reference renders took 2.7 h of one run after FR6/FR9 grew its kernels.

    SLANG_BENCH_REF_OPT=N (pods) draws the picture with Warp compiled at -ON in a child process: -O1 compiles in
    minutes where the default -O3 took 76 min on a cold 4090, and gives the same picture up to float rounding. The
    child keeps that build away from the speed section, whose Warp timings stay at -O3."""
    cache = os.environ.get("SLANG_BENCH_REF_CACHE")
    opt = os.environ.get("SLANG_BENCH_REF_OPT", "")
    f = None
    if case and cache:
        import hashlib
        import pickle

        key = hashlib.sha256(pickle.dumps((scene, spp, seed, sorted(kw.items())))).hexdigest()[:16]
        f = Path(cache) / _warp_source_hash() / f"{case}_{key}{f'_O{int(opt)}' if opt else ''}.npy"
        if f.exists():
            return np.load(f)
        if opt:
            f.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as td:
                job = Path(td) / "job.pkl"
                job.write_bytes(pickle.dumps((scene, spp, seed, kw)))
                subprocess.run([sys.executable, __file__, "_warp_ref", str(job), str(f), str(int(opt))], check=True)
            return np.load(f)
    from orrunrender.render import Renderer

    img = Renderer(scene, device="cuda:0", **kw).render(spp, seed=seed)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, np.asarray(img))
    return img


def warp_ref_child(job: str, out: str, opt: str) -> None:
    """``bench.py _warp_ref JOB OUT N``: one Warp reference picture with Warp compiled at -ON (see warp_render)."""
    import pickle

    import warp as wp

    wp.config.optimization_level = int(opt)
    from orrunrender.render import Renderer

    scene, spp, seed, kw = pickle.loads(Path(job).read_bytes())
    tmp = Path(out).with_suffix(".part.npy")
    np.save(tmp, np.asarray(Renderer(scene, device="cuda:0", **kw).render(spp, seed=seed)))
    tmp.replace(out)  # whole pictures only: a run cut by its timeout leaves no half-written cache file


def slang_render(scene, api, spp, seed, **kw):
    from orrunrender.slang import SlangRenderer

    return SlangRenderer(scene, api, **kw).render(spp, seed=seed)


def hair_scene(kind, res=RES):
    from orrunrender.bench import slang_scenes as SS

    if kind == "groom":
        return SS.groom_sun(2000, res, res)
    if kind == "tuft":
        return SS.white_tuft(res, res)
    return SS.vellus_macro(res, res * 2 // 3)


def posed_scene(glossy=False, res=RES, w=None, h=None):
    from orrunrender.bench import slang_scenes as SS

    return SS.posed_finger(w or res, h or res, glossy=glossy)[0]


# -- flip ------------------------------------------------------------------------------------------------------
def bench_flip(apis, out: Path) -> list:
    from orrunrender import metrics as M

    cases = [(f"fr1_{n}_{m}", (lambda n=n, m=m: fr1_scene(n, m)), {}) for n in ("hard", "smooth")
             for m in ("diffuse", "glossy")]
    cases += [("fr2_tiles_hard", tiles_scene, {}), ("fr3_golden_edges", golden_scene, {})]
    cases += [(f"fr8_{k}", (lambda k=k: hair_scene(k)), {}) for k in ("groom", "tuft", "vellus")]
    cases += [(f"fr9_posed_{m}", (lambda m=m: posed_scene(m == "glossy")), {}) for m in ("diffuse", "glossy")]
    rows = []
    for name, make, kw in cases:
        row = {"case": name}
        try:
            sc = make()
            ref = warp_render(sc, REF_SPP, 3, case=name, **kw)
            w11 = warp_render(sc, SPP, 11, case=name, **kw)
            w3 = warp_render(sc, SPP, 3, case=name, **kw)
            row["warp_noise_floor"] = M.flip(w11, ref)
            M.write_png(out / f"{name}_warp.png", M.to_srgb8(w11))
            for api in apis:
                try:
                    s11 = slang_render(sc, api, SPP, 11, **kw)
                    s3 = slang_render(sc, api, SPP, 3, **kw)
                    row[f"{api}_vs_ref"] = M.flip(s11, ref)
                    row[f"{api}_same_seed"] = M.flip(s3, w3)
                    row[f"{api}_max_abs_same_seed"] = float(np.abs(s3 - w3).max())
                    M.write_png(out / f"{name}_{api}.png", M.to_srgb8(s11))
                except Exception as e:  # noqa: BLE001
                    row[f"{api}_error"] = f"{type(e).__name__}: {e}"
                    traceback.print_exc()
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        log("flip", row)
        rows.append(row)
    return rows


# -- film (FR6) ------------------------------------------------------------------------------------------------
FILM_RES = 256


def skin_ball_scene(w=FILM_RES, h=FILM_RES):
    """A 7 cm field ball: a fair-skin material under dark-skin f16 tiles, a sun and a soft point lamp."""
    from orrunrender import field_tiles as FT
    from orrunrender.bench import scenes as S
    from orrunrender.scene import Camera, Scene, quat_from_axis_angle
    from orrunrender.skin import PRESETS

    s = Scene(camera=Camera(position=(0.05, -0.32, 0.06), target=(0, 0, 0), fov_deg=30, width=w, height=h),
              environment=(0.05, 0.055, 0.06), max_bounces=8)
    s.unit_scale = 1.0
    s.add_lamp("sun", power=3.0, rotation=tuple(quat_from_axis_angle([1.0, 0.4, 0.0], math.radians(50))),
               angle=math.radians(3.0))
    s.add_lamp("point", power=2.0, position=(-0.25, -0.2, 0.15), radius=0.05)
    m = s.add_material(albedo=(0.8, 0.6, 0.5), skin=PRESETS["fair"])
    bs = S.field_sphere((0, 0, 0), 0.07, 0.07 / 24)
    p, n = FT.surface_samples(bs, 1)
    t = PRESETS["dark"]
    for name, v in (("skin_epi", (t.melanin, t.eumelanin, t.epidermis_mm)),
                    ("skin_derm", (t.blood, t.oxygenation, t.scatter))):
        FT.bake(bs, FT.TileChannel(name, "f16", 8, "skin", v), lambda q, _n, v=v: np.tile(v, (len(q), 1)), p, n)
    s.add_field("ball", bs, m)
    return s


def volume_scene(res=FILM_RES):
    from orrunrender.scene import Camera, Scene
    from orrunrender.volume import Grid, Volume

    tiles = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    g = Grid(tiles, np.full((8, 8, 8, 8), 0.5, np.float32), 0.0625, (-0.5 + 0.03125,) * 3)
    s = Scene(camera=Camera(position=(0, -3, 0), target=(0, 0, 0), fov_deg=30, width=res, height=res))
    s.materials[0].albedo = (0, 0, 0)
    s.environment = (0.2, 0.2, 0.2)
    s.add_volume(Volume(g, color=(0.8, 0.7, 0.6), blackbody=0.5, temperature=1200.0))
    return s


def film_cases():
    from orrunrender.bench import scenes as S

    return [("film_cornell", lambda: S.cornell(FILM_RES, FILM_RES, 8), {}),
            ("film_lamps", lambda: S.lamps(FILM_RES * 3 // 2, FILM_RES, 8), {}),
            ("film_skin_ball", skin_ball_scene, {}),
            ("film_volume", volume_scene, {}),
            ("film_spectral_skin_ball", skin_ball_scene, {"spectral": True}),
            ("film_spectral_cornell", lambda: S.cornell(FILM_RES, FILM_RES, 8), {"spectral": True})]


SS_RES, SS_SPP, SS_TIE = 96, 16, {"film_lamps": 0.02}  # same-seed check: size, samples, tie-pixel share allowed


def bench_film(apis, out: Path) -> dict:
    """Same seed against Warp on CPU (FilmRenderer on this GPU's driver draws Warp's sample streams, so the pictures
    agree but for float rounding and light-tree ties): every film case, cheap on any 4090. Converged FLIP against
    Warp on CUDA (and film speed x Warp) only with SLANG_BENCH_FILM_CUDA=1: each film case is a new variant of the
    big Warp render module, whose cold CUDA compile ran a 4090 pod (and once Obelisk's runner) out of memory."""
    from orrunrender import metrics as M
    from orrunrender.render import Renderer

    from orrunrender.slang import FilmRenderer

    cuda = os.environ.get("SLANG_BENCH_FILM_CUDA") == "1"
    rows = []
    for name, make, kw in film_cases():
        row = {"case": name}
        try:
            sc = make()
            w, h = sc.camera.width, sc.camera.height
            sc.camera.width, sc.camera.height = SS_RES * w // max(w, h), SS_RES * h // max(w, h)
            ws = Renderer(sc, device="cpu", **kw).render(SS_SPP, seed=3)
            row["same_seed_tie_max"] = SS_TIE.get(name, 0.005)
            for api in apis:
                try:
                    ss = FilmRenderer(sc, api, **kw).render(SS_SPP, seed=3)
                    row[f"{api}_same_seed_mean_rel"] = abs(float(ss.mean()) - float(ws.mean())) / max(float(ws.mean()), 1e-3)
                    row[f"{api}_same_seed_ties"] = float((np.abs(ss - ws).max(-1) > 1e-3).mean())
                    row[f"{api}_max_abs_same_seed"] = float(np.abs(ss - ws).max())
                except Exception as e:  # noqa: BLE001
                    row[f"{api}_error"] = f"{type(e).__name__}: {e}"
                    traceback.print_exc()
            sc.camera.width, sc.camera.height = w, h
            if cuda:
                ref = warp_render(sc, REF_SPP, 3, case=name, **kw)
                w11 = warp_render(sc, SPP, 11, case=name, **kw)
                row["warp_noise_floor"] = M.flip(w11, ref)
                M.write_png(out / f"{name}_warp.png", M.to_srgb8(w11))
            for api in apis:
                try:
                    s11 = FilmRenderer(sc, api, **kw).render(SPP, seed=11)
                    M.write_png(out / f"{name}_{api}.png", M.to_srgb8(s11))
                    if cuda:
                        row[f"{api}_vs_ref"] = M.flip(s11, ref)
                except Exception as e:  # noqa: BLE001
                    row[f"{api}_error"] = f"{type(e).__name__}: {e}"
                    traceback.print_exc()
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        log("film", row)
        rows.append(row)
    speed = {"case": "film_skin_ball_1080p"}
    try:
        sc = skin_ball_scene(W, H)
        if cuda:
            r = Renderer(sc, device="cuda:0")
            r.render(16, seed=1, _image=False)
            t = _best(lambda: r.render(16, seed=1, _image=False))
            speed["warp_ms_per_spp"] = t / 16 * 1e3
            r = None
        for api in apis:
            try:
                f = FilmRenderer(sc, api)
                f.render(16, seed=1, _image=False)
                t = _best(lambda: f.render(16, seed=1, _image=False))
                speed[f"{api}_ms_per_spp"] = t / 16 * 1e3
                if cuda:
                    speed[f"{api}_x_warp"] = speed["warp_ms_per_spp"] / speed[f"{api}_ms_per_spp"]
                f = None
            except Exception as e:  # noqa: BLE001
                speed[f"{api}_error"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
    except Exception as e:  # noqa: BLE001
        speed["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    log("film_speed", speed)
    return {"flip": rows, "speed": speed}


def _groom_1080p():
    from orrunrender.bench import slang_scenes as SS

    return SS.groom_sun(20000, W, H)


# -- speed -----------------------------------------------------------------------------------------------------
def _best(fn, reps=5):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def bench_speed(apis) -> list:
    from orrunrender.render import Renderer
    from orrunrender.slang import SlangRenderer

    rows = []
    for name, make in (("fr1_hard_glossy_1080p", lambda: fr1_scene("hard", "glossy", w=W, h=H)),
                       ("instanced_10000_1080p", lambda: instanced_scene(100)),
                       ("fr8_groom_20000_1080p", lambda: _groom_1080p()),
                       ("fr9_posed_finger_1080p", lambda: posed_scene(w=W, h=H))):
        row = {"case": name}
        try:
            sc = make()
            npix = sc.camera.width * sc.camera.height
            row["instances"] = len(sc.fields)
            row["strands"] = int(sum(len(st) for st in getattr(sc, "strands", [])))
            r = Renderer(sc, device="cuda:0")
            r.render(16, seed=1, _image=False)
            t = _best(lambda: r.render(16, seed=1, _image=False))
            row["warp_mpaths_s"] = npix * 16 / t / 1e6
            row["warp_ms_per_spp"] = t / 16 * 1e3
            r = None  # free the Warp renderer before the Slang runs
            for api in apis:
                try:
                    s = SlangRenderer(sc, api)
                    s.render(16, seed=1, _image=False)
                    t = _best(lambda: s.render(16, seed=1, _image=False))
                    row[f"{api}_mpaths_s"] = npix * 16 / t / 1e6
                    row[f"{api}_ms_per_spp"] = t / 16 * 1e3
                    row[f"{api}_x_warp"] = row[f"{api}_mpaths_s"] / row["warp_mpaths_s"]
                    row[f"{api}_setup"] = s.timings
                    s = None
                except Exception as e:  # noqa: BLE001
                    row[f"{api}_error"] = f"{type(e).__name__}: {e}"
                    traceback.print_exc()
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        log("speed", row)
        rows.append(row)
    return rows


# -- compile (each measurement in its own process) -------------------------------------------------------------
def compile_child(kind: str, api: str, cache: str, salt: int | None) -> None:
    t0 = time.perf_counter()
    sc = fr1_scene("hard", "glossy", res=256)
    if kind == "warp":
        import warp as wp

        wp.config.kernel_cache_dir = cache
        wp.init()
        from orrunrender.render import Renderer

        t1 = time.perf_counter()
        Renderer(sc, device="cuda:0").render(1, seed=0)
    else:
        from orrunrender.slang import SlangRenderer, make_device

        t1 = time.perf_counter()
        dev = make_device(api, cache=Path(cache), salt=salt)
        r = SlangRenderer(sc, api, device=dev)
        r.render(1, seed=0)
    t2 = time.perf_counter()
    print("COMPILE " + json.dumps({"to_first_frame_s": t2 - t1, "process_s": t2 - t0}), flush=True)


def _run_child(kind, api, cache, salt=None, timeout=3600):
    cmd = [sys.executable, str(Path(__file__)), "_compile", kind, api, cache, str(salt if salt is not None else -1)]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=os.environ.copy())
    wall = time.perf_counter() - t0
    for line in p.stdout.splitlines():
        if line.startswith("COMPILE "):
            d = json.loads(line[8:])
            d["wall_s"] = wall
            return d
    return {"error": (p.stderr or p.stdout)[-1500:], "wall_s": wall}


def bench_compile(apis) -> dict:
    res = {}
    for api in apis:
        with tempfile.TemporaryDirectory() as td:
            salt = int(time.time() * 1000) % 1000000007
            res[f"{api}_cold"] = _run_child("slang", api, td, salt)
            res[f"{api}_warm"] = _run_child("slang", api, td, salt)
        log("compile", {api: [res[f"{api}_cold"], res[f"{api}_warm"]]})
    if os.environ.get("SLANG_BENCH_WARP_COMPILE") != "1":
        # Warp's cold compile is only a comparison number (3 s in runs 1-2; FR6/FR9 kernels can take 20 min cold
        # on a 4090 pod), so it is opt-in rather than risked on every run of the one 4090 PC.
        return res
    with tempfile.TemporaryDirectory() as td:
        try:
            res["warp_cold"] = _run_child("warp", "-", td, timeout=3000)
        except subprocess.TimeoutExpired:
            res["warp_cold"] = {"error": "over 3000 s"}
        res["warp_warm"] = _run_child("warp", "-", td)
    log("compile", {"warp": [res["warp_cold"], res["warp_warm"]]})
    return res


# -- qt --------------------------------------------------------------------------------------------------------
def bench_qt(apis, frames=200) -> dict:
    import slangpy as spy
    from PySide6 import QtCore, QtWidgets

    from orrunrender.slang import SlangRenderer

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    out = {}
    for api in apis:
        r: dict = {}
        try:
            sc = fr1_scene("hard", "glossy", w=W, h=H)
            s = SlangRenderer(sc, api)
            dev = s.dev
            present = dev.create_compute_kernel(dev.load_program("pt.slang", ["present"]))
            img = dev.create_texture(format=spy.Format.rgba8_unorm, width=W, height=H,
                                     usage=spy.TextureUsage.unordered_access | spy.TextureUsage.shader_resource
                                     | spy.TextureUsage.copy_source)

            def frame(enc):
                enc.clear_buffer(s.accum)
                s.encode(enc, 1, seed=int(time.perf_counter() * 1e3) & 0xFFFF, chunk=1, sample0=0)
                with enc.begin_compute_pass() as pe:
                    so = pe.bind_pipeline(present.pipeline)
                    cur = spy.ShaderCursor(so)
                    cur["R"] = s.res
                    cur["g_present"] = {"img": img, "w": W, "h": H, "inv_spp": 1.0}
                    pe.dispatch([W, H, 1])

            def offscreen():
                enc = dev.create_command_encoder()
                frame(enc)
                dev.submit_command_buffer(enc.finish())

            for _ in range(5):
                offscreen()
            dev.wait()
            t0 = time.perf_counter()
            for _ in range(frames):
                offscreen()
            dev.wait()
            r["offscreen_ms"] = (time.perf_counter() - t0) / frames * 1e3
            host = QtWidgets.QWidget()
            host.resize(W, H)
            host.setAttribute(QtCore.Qt.WidgetAttribute.WA_NativeWindow)
            host.setAttribute(QtCore.Qt.WidgetAttribute.WA_PaintOnScreen)
            host.setAttribute(QtCore.Qt.WidgetAttribute.WA_NoSystemBackground)
            host.show()
            app.processEvents()
            try:
                surf = dev.create_surface(spy.WindowHandle(hwnd=int(host.winId())))
                surf.configure(width=W, height=H, vsync=False)

                def shown():
                    enc = dev.create_command_encoder()
                    frame(enc)
                    tex = surf.acquire_next_image()
                    enc.blit(tex, img)
                    dev.submit_command_buffer(enc.finish())
                    del tex
                    surf.present()
                    app.processEvents()

                for _ in range(5):
                    shown()
                dev.wait()
                t0 = time.perf_counter()
                for _ in range(frames):
                    shown()
                dev.wait()
                r["swapchain_ms"] = (time.perf_counter() - t0) / frames * 1e3
            except Exception as e:  # noqa: BLE001
                r["swapchain_error"] = f"{type(e).__name__}: {e}"
            host.close()
        except Exception as e:  # noqa: BLE001
            r["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        log("qt", {api: r})
        out[api] = r
    return out


# -- host overhead (SlangPy) -----------------------------------------------------------------------------------
def bench_host(apis) -> dict:
    import slangpy as spy

    from orrunrender.slang.renderer import BUF, SlangRenderer, _tlas

    out = {}
    for api in apis:
        r: dict = {}
        try:
            sc = instanced_scene(100, 640, 360)
            s = SlangRenderer(sc, api)
            r["setup_10k_instances"] = dict(s.timings, bricks=s.n_bricks, mbytes=s.nbytes / 1e6)
            dev = s.dev
            # recording one 1-spp frame (bind ~45 resources + dispatch): CPU only, then CPU + GPU
            n = 200
            for _ in range(5):  # warm-up: first recordings create pipeline and descriptor state
                enc = dev.create_command_encoder()
                s.encode(enc, 1, 0, chunk=1, sample0=0)
                dev.submit_command_buffer(enc.finish())
            dev.wait()
            t0 = time.perf_counter()
            encs = []
            for _ in range(n):
                enc = dev.create_command_encoder()
                s.encode(enc, 1, 0, chunk=1, sample0=0)
                encs.append(enc.finish())
            r["record_frame_ms"] = (time.perf_counter() - t0) / n * 1e3
            t0 = time.perf_counter()
            for cb in encs:
                dev.submit_command_buffer(cb)
            dev.wait()
            r["submit_and_run_200_frames_ms"] = (time.perf_counter() - t0) / n * 1e3
            # uploads: a 256 MB brick pool, and streaming 1,000 bricks (1.46 MB of aprons) into it
            big = np.zeros(256 << 20, np.uint8)
            t0 = time.perf_counter()
            pool = dev.create_buffer(usage=BUF, data=big)
            dev.wait()
            r["upload_256mb_gbs"] = big.nbytes / (time.perf_counter() - t0) / 1e9
            chunk = np.ones(1000 * 729 * 2, np.uint8)
            ts = []
            for k in range(20):
                t0 = time.perf_counter()
                enc = dev.create_command_encoder()
                enc.upload_buffer_data(pool, k * chunk.nbytes, chunk)
                dev.submit_command_buffer(enc.finish())
                dev.wait()
                ts.append(time.perf_counter() - t0)
            r["stream_1000_bricks_ms"] = float(np.median(ts)) * 1e3
            del pool
            # moving 10,000 instances: Python instance writes + TLAS build
            mats = [np.asarray(f.matrix, np.float32) for f in sc.fields]
            blas = s.blases[0]
            t0 = time.perf_counter()
            il = dev.create_acceleration_structure_instance_list(len(mats))
            for k, m in enumerate(mats):
                il.write(k, {"transform": spy.float3x4(m), "instance_id": k, "instance_mask": 0xFF,
                             "instance_contribution_to_hit_group_index": 0,
                             "flags": spy.AccelerationStructureInstanceFlags.none,
                             "acceleration_structure": blas.handle})
            r["write_10k_instances_ms"] = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            _tlas(dev, [blas] * len(mats), mats)
            r["tlas_10k_total_ms"] = (time.perf_counter() - t0) * 1e3
        except Exception as e:  # noqa: BLE001
            r["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        log("host", {api: r})
        out[api] = r
    return out


# -- app checks ------------------------------------------------------------------------------------------------
def bench_app(apis) -> dict:
    import orrunrender.slang as SR

    out = {}
    sc = fr1_scene("hard", "glossy", res=256)
    for api in apis:
        r: dict = {}
        try:
            t0 = time.perf_counter()
            a = SR.render_picture(sc, spp=16, api=api)
            r["render_picture_first_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            SR.render_picture(sc, spp=16, api=api)
            r["render_picture_again_s"] = time.perf_counter() - t0
            # device-lost stand-in: close the device, render again from the scene's CPU-side bricks
            SR.drop_device(api)
            t0 = time.perf_counter()
            b = SR.render_picture(sc, spp=16, api=api)
            r["rebuild_after_close_s"] = time.perf_counter() - t0
            r["rebuild_same_image"] = bool(np.array_equal(a, b))
        except Exception as e:  # noqa: BLE001
            r["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        log("app", {api: r})
        out[api] = r
    return out


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_compile":
        kind, api, cache, salt = argv[1:5]
        compile_child(kind, api, cache, None if int(salt) < 0 else int(salt))
        return
    if argv and argv[0] == "_warp_ref":
        warp_ref_child(*argv[1:4])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--apis", default="vulkan,d3d12")
    ap.add_argument("--only", default="flip,film,speed,compile,qt,host,app")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    apis = a.apis.split(",")
    report = {}
    for part in a.only.split(","):
        t0 = time.perf_counter()
        try:
            report[part] = globals()[f"bench_{part}"](apis, a.out) if part in ("flip", "film") else globals()[f"bench_{part}"](apis)
        except Exception as e:  # noqa: BLE001
            report[part] = {"error": f"{type(e).__name__}: {e}"}
            traceback.print_exc()
        print(f"-- {part} done in {time.perf_counter() - t0:.0f} s", flush=True)
        (a.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print("REPORT_JSON " + json.dumps(report, default=str), flush=True)


if __name__ == "__main__":
    main()
