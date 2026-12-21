"""Film v2 gate (docs/plans/film-v2.md): film mode's time to equal error against Cycles on skin scenes.

Three mesh scenes, the same in both renderers (meshes, Principled random-walk subsurface skin, the FR2 studio's
area lamps, a dark floor): ``head`` (the Lee Perry-Smith scan's mesh, CC BY 3.0, as head_check.py fetches it),
``hand`` (the human family founder's body, camera on the left hand) and ``body`` (the whole founder).

Per scene and renderer:
- a converged reference of its own (``REF_SPP``),
- the marginal sample rate, (REF_SPP - HI) / (t(REF_SPP) - t(HI)), each a render from a clean start, so scene build,
  compile, BVH sync and each render call's fixed cost cancel the same way for both (before 2026-12-21 film's rate
  was the LO..HI window alone, which counted its ~35 ms a call; still logged as orrun_window_spp_per_s),
- the noise constant c = relMSE(HI) / (1/HI + 1/REF_SPP) (relMSE against its own reference, the reference's own
  noise taken out): an unbiased renderer's relMSE at n spp is c / n.

Time to reach error E is c / (E * rate), so the speed-up at equal error is (c_cycles / rate_cycles) /
(c_orrun / rate_orrun), the same for every E. Agreement: FLIP between the two references (the same picture, so
"equal error" means equal quality) and the brightness difference. Cycles runs OptiX on the 4090.

Run by slang-render.yml (cmd=this file, target=obelisk gpu=4090). Prints one JSON line per scene (GATE ...) and the
two references side by side as base64 PNGs (PICTURE-BEGIN/END). Env: V2_SCENES=head,hand,body, V2_RES (512),
V2_REF (1024), V2_LO (16), V2_HI (64), V2_CYCLES=0 skips Cycles (ours only), V2_AB_GUIDE=0 skips timing ours
without path guiding, V2_LOCAL=1 no installs (lavapipe).
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = Path(os.environ.get("V2_OUT", "slang-out"))
WORK = Path(os.environ.get("V2_WORK", str(Path.home() / ".orrun-v2-gate")))
RES = int(os.environ.get("V2_RES", "512"))
REF_SPP = int(os.environ.get("V2_REF", "1024"))
LO = int(os.environ.get("V2_LO", "16"))
HI = int(os.environ.get("V2_HI", "64"))
LOCAL = os.environ.get("V2_LOCAL") == "1"
WITH_CYCLES = os.environ.get("V2_CYCLES", "1") != "0"
REPEATS = int(os.environ.get("V2_REPEATS", "3"))  # film's rate: the median of this many (HI, REF_SPP) pairs
WARM_S = float(os.environ.get("V2_WARM_S", "2"))  # seconds of film renders before timing (GPU clocks up)
TARGET = 3.0  # owner: "like 3x what cycles gets"
SKIN = (0.80, 0.56, 0.46)
SKIN_RADIUS_M = (0.0050, 0.0018, 0.0009)  # mean free paths (red, green, blue) in metres: Cycles' skin preset scale


def install() -> None:
    need = [p for m, p in (("scipy", "scipy"), ("PIL", "pillow"), ("flip_evaluator", "flip-evaluator"))
            if importlib.util.find_spec(m) is None]
    if WITH_CYCLES and importlib.util.find_spec("bpy") is None:
        need.append("bpy")
    if importlib.util.find_spec("splatchar") is None:
        need += ["-e", str(ROOT / "packages" / "splatchar")]
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
        importlib.invalidate_caches()
    for sub in ("src", ""):  # an editable install's .pth is read only at start-up: put the package on the path now
        p = ROOT / "packages" / "splatchar" / sub
        if (p / "splatchar").is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def head_mesh() -> tuple[np.ndarray, np.ndarray]:
    """The Lee Perry-Smith scan's triangles (head_check.py's checked files), Z up, metres, chin at z = 0."""
    sys.path.insert(0, str(HERE))
    import head_check as HC  # noqa: PLC0415

    gltf = HC.fetch(WORK / "lee")
    g = json.loads(gltf.read_text())
    data = (gltf.parent / g["buffers"][0]["uri"]).read_bytes()
    prim = g["meshes"][0]["primitives"][0]

    def acc(i, dt, k):
        a = g["accessors"][i]
        bv = g["bufferViews"][a["bufferView"]]
        o = int(bv.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
        n = a["count"] * k
        return np.frombuffer(data[o:o + n * np.dtype(dt).itemsize], dt).reshape(-1, k) if k > 1 else \
            np.frombuffer(data[o:o + n * np.dtype(dt).itemsize], dt)

    v = acc(prim["attributes"]["POSITION"], np.float32, 3).astype(np.float64)
    ct = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[g["accessors"][prim["indices"]]["componentType"]]
    f = acc(prim["indices"], ct, 1).astype(np.int64).reshape(-1, 3)
    v = v @ np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # glTF Y up -> Z up (x, -z, y), as Blender imports
    v = (v - v.min(0)) * (0.24 / max(np.ptp(v[:, 2]), 1e-9))  # chin to crown ~24 cm
    v[:, :2] -= v[:, :2].mean(0)
    return v, f


def body_mesh() -> tuple[np.ndarray, np.ndarray]:
    from splatchar.family import Family, human_species  # noqa: PLC0415

    fam = Family(human_species())
    fam.add_founder("a", melanin=0.05)
    v = np.asarray(fam.body("a"), np.float64)
    return v, np.asarray(fam.species.faces, np.int64).reshape(-1, 3)


def make_scene(name: str):
    from orrunrender.bench.field_reference import studio  # noqa: PLC0415
    from orrunrender.principled import Principled  # noqa: PLC0415
    from orrunrender.scene import Camera  # noqa: PLC0415

    bio = name.endswith("_bio")  # biophysical layered skin (fair preset): ours only, Cycles has no equal material
    name = name.removesuffix("_bio")
    v, f = head_mesh() if name == "head" else body_mesh()
    lo, hi = v.min(0), v.max(0)
    s, _ = studio(lo, hi, "wide", RES, max_bounces=8)
    for la in s.lamps:  # the FR2 studio is set for grey props; skin at 0.8 albedo clips under it
        la.power *= 0.3
    if name == "hand":  # the founder's left hand: the last 12 cm of the body along +x
        side = v[v[:, 0] > hi[0] - 0.12]
        c = (side.min(0) + side.max(0)) / 2
        r = float(np.linalg.norm(np.ptp(side, 0))) / 2
        s.camera = Camera(position=tuple(c + np.array([0.6, -2.0, 0.5]) * r * 1.6), target=tuple(c), fov_deg=30.0,
                          width=RES, height=RES)
    if bio:
        from orrunrender.skin import PRESETS  # noqa: PLC0415

        skin = s.add_material(SKIN, subsurface=1.0, subsurface_radius=SKIN_RADIUS_M, skin=PRESETS["fair"],
                              bsdf=Principled(roughness=0.45))
    else:
        skin = s.add_material(SKIN, subsurface=1.0, subsurface_radius=SKIN_RADIUS_M,
                              bsdf=Principled(roughness=0.45))
    s.add_mesh(name, v, f, skin)
    return s


def relmse(a, b) -> float:
    return float(np.mean((np.asarray(a, np.float64) - b) ** 2 / (np.asarray(b, np.float64) ** 2 + 1e-2)))


def ours(scene, guiding: bool | None = None, **attrs) -> dict:
    from orrunrender.slang.film import FilmRenderer  # noqa: PLC0415

    r = type("Variant", (FilmRenderer,), attrs)(scene) if attrs else FilmRenderer(scene)
    if guiding is not None and hasattr(r, "guiding"):
        r.guiding = guiding
    r.render(1, seed=9)  # compile and warm up
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < WARM_S:  # the GPU's clocks up from idle before anything is timed
        r.render(16, seed=9)
    r.reset()
    t0 = time.perf_counter()
    ref = np.asarray(r.render(REF_SPP, seed=1), np.float64)
    t_ref = time.perf_counter() - t0
    r.reset()
    r.render(LO, seed=2)
    t0 = time.perf_counter()
    img = np.asarray(r.render(HI - LO, seed=2), np.float64)
    dt = time.perf_counter() - t0
    rates, fixed = [], []
    for i in range(REPEATS):  # HI and REF_SPP samples from clean starts, as cycles_run times Cycles (fixed costs cancel)
        r.reset()
        t0 = time.perf_counter()
        r.render(HI, seed=2)
        t_hi = time.perf_counter() - t0
        if i:  # the first round reuses the reference's time
            r.reset()
            t0 = time.perf_counter()
            r.render(REF_SPP, seed=1)
            t_ref_i = time.perf_counter() - t0
        else:
            t_ref_i = t_ref
        rates.append((REF_SPP - HI) / max(t_ref_i - t_hi, 1e-3))
        fixed.append(max(t_hi - HI / rates[-1], 0.0))
    del r
    rate = float(np.median(rates))
    # rate: the marginal samples a second, measured the same way for both renderers (2026-12-21: the old LO..HI
    # window rate counted a fixed ~35 ms a render() call against film only, and read 0.59-0.78x Cycles for ~1-1.2x).
    # window_rate: the old figure, kept to compare; fixed_s: what one render() call costs beyond its samples.
    return {"ref": ref, "img": img, "rate": rate, "window_rate": (HI - LO) / dt, "ref_s": t_ref,
            "fixed_s": float(np.median(fixed)), "rates": [round(x, 1) for x in rates], "steps": None}


def _attr(cur, v: str):
    """A V2_VARIANTS value as the class attribute's type (bools: 0 / false off)."""
    return v.lower() not in ("0", "false", "off") if isinstance(cur, bool) else type(cur)(v)


def _film_cls():
    from orrunrender.slang.film import FilmRenderer  # noqa: PLC0415

    return FilmRenderer


def cycles_run(scene) -> dict:
    from orrunrender.bench import cycles  # noqa: PLC0415

    ref = cycles.render(scene, spp=REF_SPP, device="GPU", seed=1)
    cycles.render(scene, spp=LO, device="GPU", seed=2)  # warm-up (kernels, caches)
    b = cycles.render(scene, spp=HI, device="GPU", seed=2)
    # marginal rate between HI and the reference: Blender's scene sync and BVH build cancel (LO..HI alone
    # is a few ms on a 4090 and timing noise swamped it: 4090 run 50611786343 read 48 M spp/s); median of REPEATS
    # pairs, as film's
    rates = []  # fresh pairs: the first reference above ran cold (kernel load), film's reference after a warm-up
    for _ in range(REPEATS):
        t_ref = cycles.render(scene, spp=REF_SPP, device="GPU", seed=1).seconds
        t_hi = cycles.render(scene, spp=HI, device="GPU", seed=2).seconds
        rates.append((REF_SPP - HI) / max(t_ref - t_hi, 1e-3))
    return {"ref": ref.image.astype(np.float64), "img": b.image.astype(np.float64), "rate": float(np.median(rates)),
            "rates": [round(x, 1) for x in rates], "ref_s": ref.seconds, "device": ref.device}


def noise_c(run: dict) -> float:
    return relmse(run["img"], run["ref"]) / (1.0 / HI + 1.0 / REF_SPP)


def log_picture(name: str, path: Path) -> None:
    data = base64.b64encode(path.read_bytes()).decode()
    print(f"PICTURE-BEGIN {name}", flush=True)
    for i in range(0, len(data), 4000):
        print(data[i:i + 4000])
    print(f"PICTURE-END {name}", flush=True)


def gpu_load(tag: str) -> None:
    """Log the GPU's load and the other processes on it, so a run skewed by another job is visible."""
    import subprocess  # noqa: PLC0415

    for q in (["--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
              ["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]):
        try:
            out = subprocess.run(["nvidia-smi", *q], capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError) as e:
            out = f"nvidia-smi unavailable: {e}"
        print(f"GPULOAD {tag}: {out}", flush=True)


def main() -> int:
    if not LOCAL:
        install()
    OUT.mkdir(parents=True, exist_ok=True)
    from orrunrender import metrics as M  # noqa: PLC0415
    from orrunrender.bench.field_reference import flip, to_srgb  # noqa: PLC0415

    gpu_load("start")
    rows = []
    for name in os.environ.get("V2_SCENES", "head,hand,body").split(","):
        scene = make_scene(name)
        o = ours(scene)
        row = {"scene": name, "res": RES, "ref_spp": REF_SPP, "lo": LO, "hi": HI,
               "orrun_spp_per_s": round(o["rate"], 3), "orrun_ref_s": round(o["ref_s"], 2),
               "orrun_window_spp_per_s": round(o["window_rate"], 3), "orrun_fixed_ms": round(1e3 * o["fixed_s"], 1),
               "orrun_rates": o["rates"],
               "orrun_c": round(noise_c(o), 5), "orrun_steps_per_sample": o["steps"]}
        pics = [o["ref"]]
        if os.environ.get("V2_AB_GUIDE", "0") == "1":  # M3 on/off at equal error (each against its own reference)
            g0 = ours(scene, guiding=False)
            row["orrun_noguide_spp_per_s"] = round(g0["rate"], 3)
            row["orrun_noguide_c"] = round(noise_c(g0), 5)
            row["guide_speedup"] = round((noise_c(g0) / g0["rate"]) / (noise_c(o) / o["rate"]), 3)
        # variants of ours (V2_VARIANTS "a=1,b=2;a=4": class attributes), each timed and against its own reference,
        # with its equal-error speed-up over the default and its reference's brightness against the default's (bias)
        for spec in filter(None, os.environ.get("V2_VARIANTS", "").split(";")):
            attrs = {k: _attr(getattr(_film_cls(), k), v) for k, v in (kv.split("=") for kv in spec.split(","))}
            try:
                v = ours(scene, **attrs)
            except Exception as e:  # noqa: BLE001 (a variant the GPU or driver refuses: report it, keep going)
                row[f"var[{spec}]"] = {"error": repr(e)[:200]}
                continue
            row[f"var[{spec}]"] = {"spp_per_s": round(v["rate"], 3), "c": round(noise_c(v), 5),
                                   "speedup": round((noise_c(o) / o["rate"]) / (noise_c(v) / v["rate"]), 3),
                                   "brightness_vs_default": round(M.mean_abs_rel(v["ref"], o["ref"]), 4),
                                   "mean_ratio": round(float(v["ref"].mean() / max(o["ref"].mean(), 1e-12)), 4)}
        if WITH_CYCLES and not name.endswith("_bio"):
            c = cycles_run(scene)
            row.update({"cycles_device": c["device"], "cycles_spp_per_s": round(c["rate"], 3), "cycles_rates": c["rates"],
                        "cycles_ref_s": round(c["ref_s"], 2), "cycles_c": round(noise_c(c), 5)})
            t_or = noise_c(o) / o["rate"]
            t_cy = noise_c(c) / c["rate"]
            row["speedup_equal_error"] = round(t_cy / t_or, 3)
            row["pass_3x"] = row["speedup_equal_error"] >= TARGET
            row["flip_refs"] = round(flip(to_srgb(c["ref"]), to_srgb(o["ref"]))[0], 4)
            row["brightness_diff"] = round(M.mean_abs_rel(o["ref"], c["ref"]), 4)
            pics.append(c["ref"])
        print("GATE " + json.dumps(row), flush=True)
        gpu_load(name)
        rows.append(row)
        M.write_png(OUT / f"v2_{name}.png", M.to_srgb8(np.concatenate(pics, axis=1)))
        log_picture(f"v2_{name}", OUT / f"v2_{name}.png")
    (OUT / "film_v2_gate.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
