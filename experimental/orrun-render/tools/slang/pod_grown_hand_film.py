"""The grown hand in film mode on a 4090 pod (slang-render.yml target=runpod, cmd=this file, checkout_ref=the grown
hand branch): the rest hand's skin store and the index fingertip's hero store (skin detail recipe, nail, veins),
rendered by the Slang film renderer with biophysical skin under a key light, a fill and a dim sky. The look check
for the judges; no gate.

Writes PNGs to slang-out/ (the workflow uploads it) and prints each
PNG into the log as base64 between PICTURE-BEGIN/END lines. GROWN_FILM_CHUNK: spp per dispatch (default 4). Args (optional): px spp.
Each shot is also written through Open Image Denoise (`<name>_den`, the oidn component, installed here) when it loads:
64 spp + the denoiser keeps the ridges (film-speed A/B: 16 spp denoised already beat 16 raw against 256), and four
shots at 256 spp no longer fit Obelisk's 120 minute step.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "slang-out"


def install_extras() -> None:
    """The pod's venv has the renderer only: the grown hand still needs scipy and Warp (its bone meshes)."""
    import importlib.util

    need = [p for m, p in (("scipy", "scipy"), ("warp", "warp-lang==1.20.1")) if importlib.util.find_spec(m) is None]
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
    # the denoiser: best effort, the raw shots still come without it
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "orrunfx.components.cli", "install", "oidn"], env=env, check=False)
    print("oidn install exit", r.returncode, flush=True)


def _look_quat(d):
    """Unit quaternion (w, x, y, z) turning local -Z onto direction ``d`` (lamps shine along -Z)."""
    import numpy as np

    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    a = np.array([0.0, 0.0, -1.0])
    c = float(a @ d)
    if c < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    x = np.cross(a, d)
    q = np.array([1.0 + c, *x])
    q /= np.linalg.norm(q)
    return tuple(float(v) for v in q)


def hdri() -> Path:
    """The default HDRI world (component hdri-overcast): installed, else fetched and checked against its sha256."""
    import hashlib
    import tomllib
    import urllib.request

    from orrunrender import envmap

    p = envmap.default_hdri()
    if p is not None:
        return p
    comps = tomllib.loads((ROOT / "src" / "orrunfx" / "components" / "components.toml").read_text("utf-8"))
    f = next(c for c in comps["component"] if c["id"] == "hdri-overcast")["files"][0]
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f["path"]
    if not dst.exists():
        data = urllib.request.urlopen(f["url"], timeout=120).read()
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            raise SystemExit("hdri-overcast: sha256 mismatch")
        dst.write_bytes(data)
    return dst


def main() -> None:
    px = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    spp = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    install_extras()
    sys.path[:0] = [
        str(ROOT / "src"),
        str(ROOT / "experimental/orrun-render/src"),
        str(ROOT / "packages/splatchar/src"),
    ]
    import numpy as np
    from orrunfx.character import grown_bench, recipe_maps as RM, stores as S
    from orrunfx.character import grown_hand as G

    from orrunrender.bench import c2_recipe as C2
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene
    from orrunrender.skin import PRESETS
    from orrunrender.slang.film import FilmRenderer
    from orrunrender.display import to_display
    from splatchar.preview import write_png

    OUT.mkdir(exist_ok=True)
    src = grown_bench.founder()
    src.seed = 0
    model = G.grow_member_hand(src)
    gs = G.grown_source(src, model)
    gs.seed = 0
    t0 = time.time()
    rs = RM.recipe_source(gs)
    xf_t, box_t = C2.fingertip_box(gs)
    tip = C2.fingertip_store(gs, rs, xf_t, box_t)
    xf_h, box_h = S.hero_regions(gs)["hand_l"]
    nls = S.nails(gs)
    hand = S.skin_store(gs, "hand_l", 0.0005, S.TILE_R["hero"], xf_h, box_h, nail_list=nls, rs=rs)  # creases too
    # the nail plates (clear over the bed) and their free edges (white), each its own store and material
    index = [n for n in nls if n.side == "l" and n.finger == "index"]
    plates = tuple(S.nails_store(gs, "l", nls, xf_h, part=k) for k in ("plate", "edge"))
    tip_plate = tuple(S.nails_store(gs, "l", index, xf_h, part=k) for k in ("plate", "edge"))
    print("stores baked", round(time.time() - t0, 1), "s", flush=True)

    nl = next(n for n in nls if n.side == "l" and n.finger == "index")
    u, v, w = nl.axes
    j3 = gs.joint("l_index3")
    c_tip = j3 + 0.5 * (nl.tip - j3)
    ax = np.asarray(xf_h, np.float64)[:, :3].T  # rows: along the hand, across it, through the palm (world)
    c_hand = np.asarray(xf_h, np.float64) @ np.r_[0.5 * (box_h[0] + box_h[1]), 1.0]

    env = hdri()

    def scene(cam: Camera) -> Scene:
        # Light like a macro photo (judges 2026-12-17, hand-next-step/VERDICT.md): an overcast HDRI world for soft
        # all-round light and real reflections, plus ONE large soft key (a 60 x 40 cm softbox) up and to the side.
        # Round 16 (HDRI 1.0, softbox 60 W) was ~3.5x the old lamps' light and blew the skin out to white plaster:
        # 0.25 / 15 W gives the old total (key ~5.5 W/m^2, sky ~0.7) with an 8:1 key to fill.
        # Rounds 1-15 used three small point lamps on a grey card: the rectangular nail highlights and CG look.
        s = Scene(camera=cam, max_bounces=12)
        s.set_env_map(env, strength=0.25)
        key = cam.position - np.asarray(cam.target)
        key = key / np.linalg.norm(key)
        up = np.asarray(cam.up, np.float64)
        side = np.cross(key, up)
        side /= np.linalg.norm(side)
        p_key = np.asarray(cam.target) + 0.6 * (key + 0.9 * side + 0.7 * up)
        s.add_lamp(
            "area",
            power=15.0,
            color=(1.0, 0.98, 0.95),
            position=tuple(p_key),
            size=(0.6, 0.4),
            rotation=_look_quat(np.asarray(cam.target) - p_key),
            name="softbox",
        )
        return s

    def shoot(name: str, store, xf, plate, eye, target, up, fov: float, fstop: float = 0.0) -> None:
        if os.environ.get("GROWN_FILM_ONLY") and name not in os.environ["GROWN_FILM_ONLY"].split(","):
            return
        with tempfile.TemporaryDirectory() as tmp:
            bs = C2.to_render(store, Path(tmp))
            cam = Camera(
                position=tuple(eye), target=tuple(target), up=tuple(up), fov_deg=fov, width=px, height=px, fstop=fstop
            )  # focus on the target
            s = scene(cam)
            # two-lobe skin specular: a broad base lobe plus the coat as the sharper oily film (d'Eon & Luebke 2007);
            # starting numbers from the renderer thread, to be fitted to the reference photos
            m = s.add_material(
                albedo=(0.8, 0.6, 0.5),
                skin=PRESETS["fair"],
                bsdf=Principled(roughness=0.5, ior=1.44, coat_weight=0.25, coat_roughness=0.3, coat_ior=1.44),
            )
            s.add_field(name, bs, m, matrix=xf)
            if plate is not None:  # keratin: a thin frosted shell, glossy on top
                pm = s.add_material(
                    albedo=(0.93, 0.85, 0.82),  # the frost lit from below by the bed: a pale pink, not milk white
                    name="nail",
                    bsdf=Principled(
                        # frosted keratin (owner, round 17: "more frosted, I shouldnt really see through it"): the
                        # plate is a stack of flattened cells that scatter, so the bed shows only as a soft pink glow.
                        # Rough transmission sparkled at 256 spp before OIDN; 64 spp + denoise handles it now.
                        roughness=0.3,
                        ior=1.55,
                        transmission_weight=0.35,
                        thin_walled=True,
                        coat_weight=1.0,  # the oily surface film keeps a gloss over the frost
                        coat_roughness=0.12,
                    ),
                )
                s.add_field(name + "_nail", C2.to_render(plate[0], Path(tmp) / "nail"), pm, matrix=xf_h)
                em = s.add_material(  # the free edge: air between the keratin layers scatters it white
                    albedo=(0.95, 0.93, 0.9),
                    name="nail_edge",
                    bsdf=Principled(roughness=0.75),  # matte
                )
                s.add_field(name + "_edge", C2.to_render(plate[1], Path(tmp) / "edge"), em, matrix=xf_h)
            t = time.time()
            r = FilmRenderer(s)
            try:
                r.render(spp, seed=1, chunk=CHUNK)
                raw = np.asarray(r.image("srgb"), np.float64)
                try:
                    # 64 guide samples: at 16 the normal guide was noisy over sub-pixel ridges and OIDN kept it as glitter
                    den = np.asarray(r.denoised("srgb", guide_spp=64), np.float64)
                except Exception as e:  # noqa: BLE001 - a missing or failing library leaves the raw shot
                    print("denoise failed:", type(e).__name__, e, flush=True)
                    den = None
            finally:
                r.close()
        bad = int((~np.isfinite(raw)).sum())
        img = np.clip(np.nan_to_num(raw), 0.0, 1.0)
        # the renderer gives scene-linear light: show it through the app's view (AgX), as the viewport does. Rounds
        # 1-10 wrote linear values straight into the PNG, which read dark and orange (sRGB gamma missing)
        write_png(OUT / f"{name}.png", to_display(np.maximum(np.nan_to_num(raw), 0.0)))
        print(
            name,
            px,
            "px",
            spp,
            "spp",
            round(time.time() - t, 1),
            "s",
            "mean",
            round(float(img.mean()), 4),
            "non-finite",
            bad,
            flush=True,
        )
        _log_picture(name)
        if den is not None:
            write_png(OUT / f"{name}_den.png", to_display(np.maximum(np.nan_to_num(den), 0.0)))
            _log_picture(name + "_den")

    d = -(0.75 * w + 0.5 * v + 0.35 * u)
    d /= np.linalg.norm(d)
    # Macro lens: a 100 mm macro at f/11 about 18 cm from the finger (1.2:1, the same 29 mm frame as before). The
    # renderer's lens takes its focal length from the field of view (focus at infinity), so the f-stop is set to
    # give the real lens's aperture radius, 100 mm / (2 * 11) = 4.5 mm: depth of field about 1 mm, like a photo.
    fov_m = 2.0 * np.degrees(np.arctan(14.5 / 180.0))
    f_m = 18.0 / np.tan(np.radians(fov_m) / 2.0)
    n_m = f_m / (2.0 * 100.0 / 11.0)
    shoot("grown_fingertip_nail_side", tip, xf_t, tip_plate, c_tip - d * 0.18, c_tip, u, fov_m, n_m)
    shoot("grown_fingertip_pad", tip, xf_t, tip_plate, c_tip - w * 0.18 + u * 0.02, c_tip, u, fov_m, n_m)  # pad: -w
    size = float(np.ptp(box_h, 0)[:2].max())
    # whole-hand shots only on request: on Windows their denoise guides lose the device (rounds 16-17)
    hands = (("grown_hand_back", ax[2] + 0.3 * ax[1]), ("grown_hand_palm", -ax[2] + 0.3 * ax[1]))
    for name, dd in hands if os.environ.get("GROWN_FILM_HANDS") else ():
        dd = dd / np.linalg.norm(dd)
        shoot(
            name,
            hand,
            xf_h,
            plates if name.endswith("back") else None,
            c_hand - dd * 0.6,
            c_hand,
            ax[0],
            np.degrees(2 * np.arctan(0.55 * size / 0.6)),
        )


CHUNK = int(os.environ.get("GROWN_FILM_CHUNK", "4"))


def _log_picture(name: str) -> None:
    """Print the PNG into the job log as base64 (artifact downloads are not reachable from every agent)."""
    import base64

    data = base64.b64encode((OUT / f"{name}.png").read_bytes()).decode()
    print(f"PICTURE-BEGIN {name}", flush=True)
    for i in range(0, len(data), 4000):
        print(data[i : i + 4000])
    print(f"PICTURE-END {name}", flush=True)


if __name__ == "__main__":
    main()
