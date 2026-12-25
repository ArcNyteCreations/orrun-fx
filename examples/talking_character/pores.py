# SPDX-License-Identifier: GPL-3.0-or-later
"""A cheek, eye and nose from close by (108 mm across), to judge pores and fine lines by. Run it like ``faces.py``: first a
patch, then the whole, ``slang-out/pores_*.png``."""

import os
import sys
import time
from pathlib import Path

from orrunfx.components import manifest, store
from orrunfx.core.commands import Engine
from orrunfx.render import orrun as O
from orrunrender.slang.film import FilmRenderer

START = time.time()
WIDE = 0.108  # m across the picture
SIZES = ((0.036, 460, 360, 64), (WIDE, 1372, 877, 64))  # m across, width, height, samples: a patch of cheek first


def say(what: str) -> None:
    print(f"[{time.time() - START:6.0f} s] {what}", flush=True)


def timed(name: str):
    """Says how long each step of the renderer takes, and its longest single piece of work for the card."""
    real = getattr(FilmRenderer, name)

    def run(self, *a, **k):
        t = time.time()
        got = real(self, *a, **k)
        say(f"  {name} {time.time() - t:.1f} s, longest piece {self.slice_max_s:.2f} s")
        return got

    setattr(FilmRenderer, name, run)


def main() -> None:
    from faces import show

    for name in ("render", "denoised"):
        timed(name)
    for c in manifest.load():
        if c.id == "oidn":
            store.install(c)
    store.activate()
    out = Path("slang-out").resolve()
    out.mkdir(exist_ok=True)
    sizes = SIZES[: 1 if "patch" in sys.argv else 2] if not os.environ.get("PORES_TEST") else ((WIDE, 171, 110, 1),)
    e = Engine()
    r = e.new_person("cheek", age=28, sex="female", tone=0.1, eyes="blue")
    say("made")
    z = 0.936 * r["height_m"]  # the eyes
    look, eye = [-0.041, -0.1, z - 0.024], [-0.041, -1.1, z - 0.024]
    with O.one_card():
        for wide, w, h, spp in sizes:
            e.set_render_settings(width=w, height=h, denoise=not os.environ.get("PORES_TEST"))
            tall = 2 * 57.29578 * (0.5 * wide * h / w) / (look[1] - eye[1])
            e.create_camera("cheek", eye=eye, target=look, fov=tall)
            e.apply_light_preset("portrait", eye=eye, lo=[-0.2, -0.15, z - 0.3], hi=[0.2, 0.09, z + 0.15])
            e.set_lighting(exposure=0.7, world={"color": [0.12, 0.12, 0.13]}, no_backdrop=True)
            e.render_final("0", str(out / f"pores_{w}_####.png"), spp=spp)
            say(f"{w} x {h}")
            show(next(out.glob(f"pores_{w}_*.png")), 1372)


if __name__ == "__main__":
    main()
