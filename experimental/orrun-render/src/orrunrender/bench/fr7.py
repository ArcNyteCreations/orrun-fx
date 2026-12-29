# SPDX-License-Identifier: GPL-3.0-or-later
"""FR7: the hero gate, a check of film mode on textured props, run by hand (the finger parts were dropped,
owner 2026-12-29).

It is checked against an independent renderer running the same physics (owner's pick, 2026-12-17), so a gap is a
renderer bug, not a model choice:

- **hero** (``hero``): textured props from the Khronos glTF sample set (test inputs, never shipped) imported as U1
  brick stores and rendered in film mode, against Cycles rendering the source mesh and textures in the same studio
  (``field_reference``): FLIP over the frame and over the edge mask, each against Cycles' own noise floor (Cycles
  with another seed), plus the FR2 edge-speck check. Then every prop in one scene: the GPU memory it takes must leave
  8 GB of a 24 GB card free (design target) and the scene must render.
Each run also writes the blind A/B pairs (``ab/``: our film render and the reference of the same shot, as PNGs) that
``orrunrender.bench.fr7_ab`` turns into the owner's blind A/B page.

    python -m orrunrender.bench.fr7 OUT [--quick]

``--quick`` renders tiny frames at few samples (a lavapipe smoke test; the numbers mean nothing). Gates on the
report: ``gate(report)`` (tools/slang/gate.py's ``fr7`` section).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np


# -- the bars (design page targets: FLIP <= 0.03 vs reference, hero scene fits 24 GB with 8 spare)
HERO_FLIP_OVER_NOISE = 0.03  # a view's FLIP may exceed Cycles' own noise floor by this much (frame and edges)
HERO_VRAM_GB = 16.0  # 24 GB card with 8 GB spare
# The importer picks its cell from the texture texel (1000-3000 cells an axis for these props: the first 4090 run
# spent its whole 200 min importing one). The gate caps a prop's longest axis at this many cells.
PROP_CELLS = int(os.environ.get("FR7_PROP_CELLS", "512"))
# Each part runs in its own process and is killed (traceback dumped first) past its budget, so a slow part costs
# its budget and the rest still report. Seconds; hero is per prop, plus the side-by-side scene.
BUDGET_S = {"hero_prop": 15 * 60, "hero_scene": 10 * 60}

ASSETS = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/{m}/glTF/"
# Khronos glTF sample props with base colour, metal-roughness, normal (and mostly occlusion) maps and no emission
# or alpha (the U1 import bakes neither, Cycles' glTF import would show both). Licences per the sample repo.
PROPS = {"SciFiHelmet": "CC0", "AntiqueCamera": "CC0", "Corset": "CC0", "Avocado": "CC0"}
PROP_VIEWS = {"SciFiHelmet": ("wide", "mid", "close")}  # the FR3 prop gets all three views; the rest wide + close


def cache_dir() -> Path:
    d = Path(os.environ.get("ORRUN_BENCH_ASSETS", Path.home() / ".cache" / "orrun-bench")) / "fr7"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fetch(url: str, dst: Path) -> Path:
    if not dst.exists() or dst.stat().st_size == 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "orrun-bench/1.0"})
        part = dst.with_name(dst.name + ".part")  # a cut-off download never looks complete
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:  # noqa: S310 - fixed https hosts
            shutil.copyfileobj(r, f)
        os.replace(part, dst)
    return dst


def fetch_gltf(model: str, cache: Path | None = None) -> Path:
    """The sample model's .gltf with every buffer and image it names, downloaded once."""
    d = (cache or cache_dir()) / model
    base = ASSETS.format(m=model)
    g = _fetch(base + f"{model}.gltf", d / f"{model}.gltf")
    meta = json.loads(g.read_text())
    for item in [*meta.get("buffers", []), *meta.get("images", [])]:
        uri = item.get("uri")
        if uri and not uri.startswith("data:"):
            _fetch(base + urllib.request.pathname2url(urllib.request.url2pathname(uri)), d / urllib.request.url2pathname(uri))
    return g


def _source_key() -> str:
    """A hash of the importer's sources: a store cache entry is rebuilt when the U1 import changes."""
    import orrunfx.unified as U  # noqa: PLC0415

    h = hashlib.sha256()
    for f in sorted(Path(U.__file__).parent.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def prop_store(model: str, log=print) -> Path:
    """The prop imported as U1 brick stores (``orrunfx.unified.materials.import_parts``, sharp-edge planes on), saved
    under the cache, keyed by the importer's sources."""
    from orrunfx.unified import bricks as B  # noqa: PLC0415
    from orrunfx.unified import materials as UM  # noqa: PLC0415

    gltf = fetch_gltf(model)
    dst = cache_dir() / "stores" / f"{model}-{_source_key()}-c{PROP_CELLS}"
    if not (dst / "meta.json").exists():  # bricks.save writes meta.json last: without it the save was cut off
        shutil.rmtree(dst, ignore_errors=True)
        t0 = time.perf_counter()
        maps = UM.load_maps(gltf)
        step = import_step(maps["colour"])
        log(f"{model}: importing at step {step:.2f} texels (cap {PROP_CELLS} cells an axis)")
        asm = UM.import_parts(maps, step=step, edges=30.0, log=log)
        B.save(asm, dst)
        log(f"{model}: imported in {time.perf_counter() - t0:.0f} s")
    return dst


def import_step(parts, cells: int | None = None, r: int = 8) -> float:
    """``import_parts``' step (texture texels a tile texel, 0.75 by default) raised until the prop's longest axis
    is at most ``cells`` brick cells."""
    from orrunfx.unified import bricks as B  # noqa: PLC0415
    from orrunfx.unified import materials as UM  # noqa: PLC0415

    t = UM.C.texel_size(parts)
    ext = float(max(np.ptp(np.concatenate([np.asarray(p.points).reshape(-1, 3) for p in parts]), axis=0)))
    return max(0.75, ext * B.BRICK / ((cells or PROP_CELLS) * t * r))


# -- GPU memory ---------------------------------------------------------------------------------------------------
class VramPeak:
    """Peak used GPU memory (nvidia-smi, every 0.2 s) while the block runs, minus what was in use before it; None
    without nvidia-smi (lavapipe)."""

    def __init__(self):
        self.base = self.peak = None
        self._stop = threading.Event()

    @staticmethod
    def used_mb() -> float | None:
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        try:
            out = subprocess.run([exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=10, check=True).stdout
            return float(out.split()[0])
        except Exception:  # noqa: BLE001 - no driver, no number
            return None

    def __enter__(self):
        self.base = self.used_mb()
        self.peak = self.base
        if self.base is not None:
            threading.Thread(target=self._poll, daemon=True).start()
        return self

    def _poll(self):
        while not self._stop.wait(0.2):
            u = self.used_mb()
            if u is not None:
                self.peak = max(self.peak or 0.0, u)

    def sample(self) -> None:
        """Take a reading now (call it while the measured memory is still held: a short render can fall between
        two polls)."""
        u = self.used_mb()
        if u is not None:
            self.peak = max(self.peak or 0.0, u)

    def __exit__(self, *exc):
        self._stop.set()

    @property
    def gb(self) -> float | None:
        """Peak over baseline in GB; None without a reading or when nothing above the baseline was seen."""
        if self.base is None or self.peak is None or self.peak <= self.base:
            return None
        return (self.peak - self.base) / 1024.0


# -- hero ---------------------------------------------------------------------------------------------------------
def hero_models(quick: bool) -> list[str]:
    return ["SciFiHelmet"] if quick else list(PROPS)


def hero(out: Path, res: int, spp: int, cycles_spp: int, quick: bool, log=print, models=None,
         scene: bool = True) -> dict:
    from . import field_reference as FR  # noqa: PLC0415

    rows = {}
    for model in (hero_models(quick) if models is None else models):
        try:
            store = prop_store(model, log)
            views = ("wide",) if quick else PROP_VIEWS.get(model, ("wide", "close"))
            rep = FR.run(str(store), str(fetch_gltf(model)), str(out / "hero" / model), res=res, spp=spp,
                         cycles_spp=cycles_spp, views=views, cycles_device=os.environ.get("FR7_CYCLES_DEVICE", "GPU"))
            rows[model] = {"licence": PROPS[model], **rep}
            for v in views:
                _ab(out, f"hero_{model}_{v}", out / "hero" / model / f"{v}-orrun.png", out / "hero" / model / f"{v}-cycles.png")
        except Exception as e:  # noqa: BLE001 - one prop's failure is reported, the rest still run
            rows[model] = {"error": f"{type(e).__name__}: {e}"}
            log(f"hero {model}: {rows[model]['error']}")
    return {"props": rows, "scene": hero_scene(res, 4 if quick else 16, quick, log) if scene else None}


def hero_scene(res: int, spp: int, quick: bool, log=print) -> dict:
    """Every prop side by side in the studio, rendered in film mode: the GPU memory it takes (design: fits 24 GB
    with 8 GB spare) and its time a sample."""
    from ..slang.film import FilmRenderer  # noqa: PLC0415
    from . import field_reference as FR  # noqa: PLC0415

    import orrunrender.field_store as FS  # noqa: PLC0415

    models = ["SciFiHelmet"] if quick else list(PROPS)
    stores, boxes = [], []
    for m in models:
        try:
            st = FS.open_store(str(prop_store(m, log)))
        except Exception as e:  # noqa: BLE001
            return {"error": f"{m}: {type(e).__name__}: {e}"}
        lo, hi = FR.prop_box(st)
        stores.append(st)
        boxes.append((lo, hi))
    # line the props up along x, each scaled to the helmet's size, on one floor
    size = float(np.linalg.norm(boxes[0][1] - boxes[0][0]))
    mats, x = [], 0.0
    for lo, hi in boxes:
        k = size / float(np.linalg.norm(hi - lo))
        m = np.asarray(FR.Y_UP) * k
        ctr = (lo + hi) / 2 * k
        m[:, 3] = [x - ctr[0], -ctr[1], -lo[2] * k]
        mats.append(m)
        x += size * 1.1
    span_lo = np.array([-size / 2, -size / 2, 0.0])
    span_hi = np.array([x - size * 0.6, size / 2, size])
    s, mat = FR.studio(span_lo, span_hi, "wide", res)
    s.camera.height = res * 9 // 16
    for st, m in zip(stores, mats, strict=True):
        for k, (name, bs, mm) in enumerate(st.field_instances(m)):
            s.add_field(f"{name}-{k}", bs, mat, mm)
    try:
        with VramPeak() as vp:
            t0 = time.perf_counter()
            r = FilmRenderer(s)
            build = time.perf_counter() - t0
            t0 = time.perf_counter()
            r.render(spp, seed=1)
            secs = time.perf_counter() - t0
            vp.sample()  # still holding the scene
            nbytes = getattr(r, "nbytes", None)
            r.close()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}", "props": models}
    row = {"props": models, "res": [s.camera.width, s.camera.height], "spp": spp, "build_s": round(build, 2),
           "ms_per_spp": round(1000 * secs / spp, 2), "scene_bytes": nbytes, "vram_gb": vp.gb}
    log(f"hero scene: {json.dumps(row)}")
    return row


# -- helpers ------------------------------------------------------------------------------------------------------
def _lum(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, np.float64)
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def _display(img: np.ndarray) -> np.ndarray:
    """Scene-linear -> display (AgX, the app's view transform), for the stills and the A/B pages."""
    from ..display import to_display  # noqa: PLC0415

    return np.clip(to_display(np.asarray(img, np.float32)), 0.0, 1.0)


def _flip_map(test: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """FLIP error map (LDR, on the display transform both images go through)."""
    from .field_reference import flip  # noqa: PLC0415

    _, err = flip(_display(ref), _display(test))
    return err


def _png(path: Path, img: np.ndarray) -> None:
    from PIL import Image  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.rint(np.asarray(img) * 255), 0, 255).astype(np.uint8)).save(path)


def _ab(out: Path, shot: str, ours: Path, ref: Path) -> None:
    """One blind A/B pair: ab/<shot>/orrun.png and ab/<shot>/reference.png (fr7_ab shuffles them)."""
    d = out / "ab" / shot
    d.mkdir(parents=True, exist_ok=True)
    if ours.exists() and ref.exists():
        shutil.copyfile(ours, d / "orrun.png")
        shutil.copyfile(ref, d / "reference.png")


# -- the gate -----------------------------------------------------------------------------------------------------
def gate(report: dict) -> list[str]:
    """What breaks the FR7 bars in a report (empty: pass). A missing part breaks it."""
    bad = []
    h = report.get("hero")
    if not isinstance(h, dict) or h.get("error"):
        bad.append(f"hero: {h.get('error') if isinstance(h, dict) else 'no result'}")
    else:
        for model, row in (h.get("props") or {}).items():
            if row.get("error"):
                bad.append(f"hero {model}: {row['error']}")
                continue
            for view, v in (row.get("views") or {}).items():
                for key in ("mean", "edges"):
                    f, n = v.get(f"flip_{key}"), v.get(f"noise_flip_{key}")
                    if f is None or n is None or f > n + HERO_FLIP_OVER_NOISE:
                        bad.append(f"hero {model} {view}: FLIP {key} {f} vs Cycles noise floor {n} "
                                   f"(+{HERO_FLIP_OVER_NOISE} allowed)")
                if not v.get("specks_pass", False):
                    bad.append(f"hero {model} {view}: {v.get('specks_per_1000_edge_px')} edge specks per 1000 px "
                               f"(Cycles {v.get('specks_reference_per_1000')})")
        sc = h.get("scene") or {}
        if sc.get("error"):
            bad.append(f"hero scene: {sc['error']}")
        elif sc.get("vram_gb") is None or sc["vram_gb"] > HERO_VRAM_GB:
            bad.append(f"hero scene: {sc.get('vram_gb')} GB of GPU memory (budget {HERO_VRAM_GB} GB: 8 GB spare on 24)")
    return bad


PARTS = ("hero",)


def _settings(quick: bool):
    return (48, 4, 16) if quick else (512, 256, 1024)


def run_part(out: Path, part: str, quick: bool, log=print):
    """One part in this process. ``hero:<model>`` is one prop's row, ``hero:scene`` the side-by-side scene."""
    res, spp, ref_spp = _settings(quick)
    if part.startswith("hero:"):
        what = part.split(":", 1)[1]
        if what == "scene":
            return hero_scene(res, 4 if quick else 16, quick, log)
        return hero(out, res, spp, ref_spp, quick, log, models=[what], scene=False)["props"][what]
    if part == "hero":
        return hero(out, res, spp, ref_spp, quick, log)
    raise ValueError(f"unknown part {part}")


def _budget(part: str) -> int:
    key = "hero_scene" if part == "hero:scene" else "hero_prop" if part.startswith("hero:") else part
    return int(os.environ.get(f"FR7_BUDGET_{key.upper()}", BUDGET_S[key]))


def run_child(out: Path, part: str, quick: bool, budget: float, log=print) -> dict:
    """``part`` in a child process, killed after ``budget`` seconds; the child dumps every thread's stack 30 s
    before that, so a timed-out row says where it was."""
    cmd = [sys.executable, "-u", "-m", "orrunrender.bench.fr7", str(out), "--parts", part, "--child", str(budget)]
    if quick:
        cmd.append("--quick")
    res_file = out / "parts" / (part.replace(":", "-") + ".json")
    res_file.unlink(missing_ok=True)
    tail: list[str] = []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def pump():
        for line in p.stdout:
            line = line.rstrip()
            log(line)
            tail.append(line)
            del tail[:-40]

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    try:
        p.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        th.join(5)
        return {"error": f"timeout: over its {budget:.0f} s budget", "tail": tail[-25:]}
    th.join(5)
    if res_file.exists():
        return json.loads(res_file.read_text())
    return {"error": f"child exited {p.returncode} without a result", "tail": tail[-25:]}


def run(out: Path, parts=PARTS, quick: bool = False, log=print, isolate: bool | None = None) -> dict:
    """Every part, each one's row in ``report.json`` as soon as it ends. ``isolate`` (default: off for ``quick``)
    runs each part, and each hero prop, in its own process under its time budget (:data:`BUDGET_S`)."""
    out.mkdir(parents=True, exist_ok=True)
    isolate = (not quick) if isolate is None else isolate
    report: dict = {"quick": quick}

    def one(part):
        t0 = time.perf_counter()
        if isolate:
            row = run_child(out, part, quick, _budget(part), log)
        else:
            try:
                row = run_part(out, part, quick, log)
            except Exception as e:  # noqa: BLE001 - a part's failure is its row
                import traceback  # noqa: PLC0415

                traceback.print_exc()
                row = {"error": f"{type(e).__name__}: {e}"}
        log(f"-- fr7 {part} done in {time.perf_counter() - t0:.0f} s")
        return row

    def save():
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))

    for part in parts:
        if part == "hero" and isolate:
            report["hero"] = {"props": {}, "scene": None}
            for model in hero_models(quick):
                report["hero"]["props"][model] = one(f"hero:{model}")
                save()
            report["hero"]["scene"] = one("hero:scene")
        else:
            report[part] = one(part)
        save()
    report["gate"] = gate(report)
    save()
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunrender.bench.fr7", description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--quick", action="store_true", help="tiny frames, few samples: a smoke test")
    ap.add_argument("--child", type=float, default=None, help=argparse.SUPPRESS)  # internal: one part, budget s
    ap.add_argument("--isolate", action="store_true", help="each part in its own process under its time budget")
    a = ap.parse_args(argv)
    if a.child is not None:
        import faulthandler  # noqa: PLC0415

        faulthandler.dump_traceback_later(max(1.0, a.child - 30), exit=False)
        row = run_part(a.out, a.parts, a.quick)
        dst = a.out / "parts" / (a.parts.replace(":", "-") + ".json")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(row, indent=1, default=str))
        return 0
    rep = run(a.out, a.parts.split(","), a.quick, isolate=True if a.isolate else None)
    print("FR7_JSON " + json.dumps(rep, default=str), flush=True)
    for line in rep["gate"]:
        print("FR7 FAIL:", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
