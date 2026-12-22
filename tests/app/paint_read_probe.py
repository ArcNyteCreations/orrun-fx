"""Where a quick picture's time goes with no window beside it, and how fast each way of reading the GPU is."""

import ast
import cProfile
import io
import pstats
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ns: dict = {}
for n in ast.parse((Path(__file__).parent / "paint_mode_shots.py").read_text()).body:
    if isinstance(n, ast.FunctionDef) and n.name == "housing":
        exec(compile(ast.Module([n], []), "x", "exec"), ns)

import slangpy as spy  # noqa: E402

from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.paint.gpu import gpu  # noqa: E402

g = gpu()
d = g.dev
c = time.perf_counter
for mb in (4, 24):
    size = mb << 20
    src = g.buffer(np.zeros(size // 4, np.float32))
    for _ in range(3):
        t0 = c()
        b = d.create_buffer(size=size, usage=spy.BufferUsage.copy_destination, memory_type=spy.MemoryType.read_back)
        t1 = c()
        e = d.create_command_encoder()
        e.copy_buffer(b, 0, src, 0, size)
        i = d.submit_command_buffer(e.finish())
        t2 = c()
        k = 0
        while not d.is_submit_finished(i):
            time.sleep(0.0003)
            k += 1
        t3 = c()
        a = b.to_numpy()
        t4 = c()
        a = a.copy()
        t5 = c()
        src.to_numpy()
        t6 = c()
        g.buffer(a)
        t7 = c()
        print(f"READ {mb} MB create {t1 - t0:.4f} submit {t2 - t1:.4f} wait {t3 - t2:.4f} ({k}) to_numpy {t4 - t3:.4f} "
              f"copy {t5 - t4:.4f} | old to_numpy {t6 - t5:.4f} | upload {t7 - t6:.4f}", flush=True)
t = c()
for _ in range(100):
    time.sleep(0.0003)
print(f"SLEEP of 0.0003 takes {(c() - t) / 100:.5f}", flush=True)

e = Engine()
ns["housing"](NS(send=lambda k, **a: getattr(e, k)(**a)))
e.paint_smart_material("housing", "chipped_paint")
for i in range(10):
    x, z = -0.06 + 0.024 * (i % 5), 0.062 + 0.03 * (i // 5)
    e.paint_stroke("housing", [[x, -0.074, z], [x + 0.014, -0.074, z + 0.02]], 0.004, color=[0.93, 0.68, 0.05], hardness=0.9)
e.paint_detail("housing", 32)
e.field("housing_paint")
e.quick_field("housing_paint", ready=True)


def ask(name, fn, profile=True):
    fn()
    p = cProfile.Profile()
    t = c()
    if profile:
        p.enable()
    q = e.quick_field("housing_paint")
    p.disable()
    print(f"QUICK {name} {c() - t:.3f} s {'' if q else 'none'}", flush=True)
    if profile:
        for key, m in (("tottime", 16), ("cumtime", 45)):
            b = io.StringIO()
            pstats.Stats(p, stream=b).sort_stats(key).print_stats(m)
            print("\n".join("  " + x[:150] for x in b.getvalue().splitlines()[7:] if x.strip()), flush=True)
    t = c()
    e.field("housing_paint")
    print(f"FINE {name} {c() - t:.3f} s", flush=True)


ask("fill", lambda: e.paint_fill_region("housing", point=[0.05, 0.0, 0.196], by="flat", color=[0.80, 0.55, 0.22]), False)
ask("fill", lambda: e.paint_fill_region("housing", point=[0.05, 0.0, 0.1], by="flat", color=[0.80, 0.15, 0.22]))
ask("hue", lambda: e.paint_add_filter("housing", "hue", {"hue": 150.0}))
ask("hue 2", lambda: e.paint_add_filter("housing", "hue", {"hue": 50.0}), False)
