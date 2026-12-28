"""First hits of a batch of rays on the Slang device (for tests and benches), as the retired Warp
``field_gpu.trace_rays``: ``(t (inf = miss), field instance or triangle (-1 = miss), shading normal)``; ``kinds``
after a trace tells them apart (0 miss, 1 triangle, 3 field)."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from .film import FilmRenderer
from .renderer import BUF, DISPATCH_W


def _f4(a) -> np.ndarray:
    a = np.asarray(a, np.float32).reshape(-1, 3)
    return np.concatenate([a, np.zeros((len(a), 1), np.float32)], 1)


class Probe:
    """Uploads a scene once (a Scene, or a list of FieldInstance) and traces rays at it."""

    def __init__(self, scene, posed: bool = False, **kw):
        """``posed``: trace the fields alone on the FR1 core renderer, which takes posed bodies (FR9 shells); film
        mode (the default) does not yet."""
        from ..scene import Camera, Scene

        if not isinstance(scene, Scene):
            s = Scene(Camera(width=1, height=1))
            s.fields = list(scene)
            while len(s.materials) <= max((int(f.material) for f in s.fields), default=0):
                s.add_material()
            scene = s
        if posed:
            from .renderer import SlangRenderer

            self.r = SlangRenderer(scene, **kw)
        else:
            self.r = FilmRenderer(scene, **kw)
        self.kinds = np.zeros(0, np.int32)
        prog = ("probe_field.slang", "probe_field_main") if posed else ("probe.slang", "probe_main")
        self.posed = posed
        self.kernel = self.r.dev.create_compute_kernel(self.r.load_program(prog[0], [prog[1]]))

    def blocked(self, origins, dirs, tmin: float = 0.0, tmax: float = 1.0e30) -> np.ndarray:
        """The shadow query film mode's transmittance makes: True where something lies in (tmin, tmax)."""
        self.trace(origins, dirs, tmin, tmax, shadow=True)
        return self.kinds != 0

    def trace(self, origins, dirs, tmin: float = 0.0, tmax: float = 1.0e30, shadow: bool = False,
              back: float = 0.0):
        dev = self.r.dev
        o, d = _f4(origins), _f4(dirs)
        n = len(o)
        if n == 0:
            return np.zeros(0), np.zeros(0, np.int32), np.zeros((0, 3))
        bufs = {"o": dev.create_buffer(usage=BUF, data=o.view(np.uint8)),
                "d": dev.create_buffer(usage=BUF, data=d.view(np.uint8)),
                "hit": dev.create_buffer(usage=BUF, data=np.zeros((n, 4), np.float32).view(np.uint8)),
                "inst": dev.create_buffer(usage=BUF, data=np.zeros((n, 2), np.int32).view(np.uint8))}
        enc = dev.create_command_encoder()
        with enc.begin_compute_pass() as pe:
            cur = spy.ShaderCursor(pe.bind_pipeline(self.kernel.pipeline))
            cur["R"] = self.r.res
            cur["g_probe"] = {"n": n, "tmin": float(tmin), "tmax": float(tmax),
                              **({"back": float(back)} if self.posed else {"shadow": int(bool(shadow))})}
            for k, v in bufs.items():
                cur["P"][k] = v
            pe.dispatch([DISPATCH_W, (n + DISPATCH_W - 1) // DISPATCH_W, 1])
        dev.submit_command_buffer(enc.finish())
        dev.wait()
        hit = bufs["hit"].to_numpy().view(np.float32).reshape(n, 4).astype(np.float64)
        ki = bufs["inst"].to_numpy().view(np.int32).reshape(n, 2)
        self.kinds = ki[:, 0].copy()
        inst = np.where(self.kinds == 0, -1, ki[:, 1])
        t = hit[:, 3].copy()
        t[inst < 0] = np.inf
        return t, inst, hit[:, :3]


def trace_rays(fields, origins, dirs, tmin: float = 0.0, tmax: float = 1.0e30, **kw):
    """One-off: upload ``fields`` (Scene or FieldInstance list), trace, return (t, instance or triangle, normal)."""
    return Probe(fields, **kw).trace(origins, dirs, tmin, tmax)
