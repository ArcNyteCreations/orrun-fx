# SPDX-License-Identifier: GPL-3.0-or-later
"""Five threads on one device: two draw and read back, the others make programs, kernels, buffers and textures.

``python stress.py [seconds]`` checks every number that comes back and prints how long an idle thread was held up."""

from __future__ import annotations

import faulthandler
import gc
import itertools
import sys
import threading
import time
import traceback

import numpy as np
import slangpy as spy

SOURCE = """RWStructuredBuffer<float> o; StructuredBuffer<float> a; uniform float k;
[shader("compute")][numthreads(8, 1, 1)] void main(uint3 t: SV_DispatchThreadID) { o[t.x] = a[t.x] * %d + k; }"""
BUFFER = (
    spy.BufferUsage.unordered_access
    | spy.BufferUsage.shader_resource
    | spy.BufferUsage.copy_source
    | spy.BufferUsage.copy_destination
)
TEXTURE = spy.TextureUsage.shader_resource | spy.TextureUsage.copy_source


class Stress:
    def __init__(self, seconds: float) -> None:
        self.dev = spy.create_device(type=spy.DeviceType.vulkan)
        self.end = time.perf_counter() + seconds
        self.errors: list[str] = []
        self.names = itertools.count()
        self.numbers = np.arange(4096, dtype=np.float32)
        self.shared = self.buffer(self.numbers)
        self.base = self.dev.create_compute_pipeline(self.program(3))

    def buffer(self, data):
        return self.dev.create_buffer(data=data, usage=BUFFER, struct_size=4)

    def program(self, times: int):
        module = self.dev.load_module_from_source(f"stress{next(self.names)}", SOURCE % times)
        return self.dev.link_program([module], [module.entry_point("main")])

    def run(self, pipeline, times: int, source, numbers) -> None:
        out = self.dev.create_buffer(size=numbers.nbytes, usage=BUFFER, struct_size=4)
        add = float(np.random.randint(100))
        enc = self.dev.create_command_encoder()
        with enc.begin_compute_pass() as work:
            cursor = spy.ShaderCursor(work.bind_pipeline(pipeline))
            cursor["o"], cursor["a"], cursor["k"] = out, source, add
            work.dispatch([len(numbers), 1, 1])
        self.dev.submit_command_buffer(enc.finish())
        same(out.to_numpy().view(np.float32), numbers * times + add)

    def programs(self) -> None:
        times = np.random.randint(1, 97)
        self.run(self.dev.create_compute_pipeline(self.program(times)), times, self.shared, self.numbers)

    def draws(self) -> None:
        self.run(self.base, 3, self.buffer(self.numbers[:512]), self.numbers[:512])

    def resources(self) -> None:
        picture = np.random.randint(0, 255, (64, 64, 4), dtype=np.uint8)
        tex = self.dev.create_texture(
            type=spy.TextureType.texture_2d, format=spy.Format.rgba8_unorm, width=64, height=64, usage=TEXTURE, data=picture
        )
        view = tex.create_view({})
        same(tex.to_numpy(), picture)
        big = np.random.rand(1 << 19).astype(np.float32)  # over 1 MB: copied without the GIL
        same(self.buffer(big).to_numpy().view(np.float32), big)
        del view

    def kernels(self) -> None:
        kernel = self.dev.create_compute_kernel(self.program(5))
        out = self.dev.create_buffer(size=1024, usage=BUFFER, struct_size=4)
        kernel.dispatch([256, 1, 1], vars={"o": out, "a": self.shared, "k": 2.0})
        same(out.to_numpy().view(np.float32), self.numbers[:256] * 5 + 2)
        gc.collect(0)

    def loop(self, job, done: dict[str, int]) -> None:
        try:
            while time.perf_counter() < self.end and not self.errors:
                job()
                done[threading.current_thread().name] += 1
        except Exception:  # noqa: BLE001 - reported below, and it stops the other threads
            self.errors.append(traceback.format_exc())


def drawing_while_compiling(dev) -> float:
    """The longest wait for an encoder while the driver compiles a big program, as a share of the driver's own time."""
    loops = "\n".join(
        f"for (int i{k} = 0; i{k} < int(x) % 7 + {k}; i{k}++) x = x > {k}.5 ? sin(x * {k}.25 + i{k}) : sqrt(abs(x)) + a[uint(x) % 8];"
        for k in range(400)
    )
    module = dev.load_module_from_source("big", (SOURCE % 3).replace("{ o[t.x] =", "{ float x = t.x; %s o[t.x] = x +" % loops))
    program = dev.link_program([module], [module.entry_point("main")])
    dev.create_compute_pipeline(program)  # Slang's own part is done once and kept: the second time is the driver's alone
    maker = threading.Thread(target=dev.create_compute_pipeline, args=(program,))
    worst, start = 0.0, time.perf_counter()
    maker.start()
    while maker.is_alive():
        t = time.perf_counter()
        dev.create_command_encoder().finish()
        worst = max(worst, time.perf_counter() - t)
        time.sleep(0.001)
    return worst / (time.perf_counter() - start)


def same(got, want) -> None:
    if not np.array_equal(got, want):
        raise AssertionError("wrong numbers came back")


def main() -> int:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
    faulthandler.enable()
    faulthandler.dump_traceback_later(seconds + 60, exit=True)  # a deadlock ends with every thread's stack
    s = Stress(seconds)
    jobs = {"programs": s.programs, "draws": s.draws, "draws 2": s.draws, "resources": s.resources, "kernels": s.kernels}
    done = dict.fromkeys(jobs, 0)
    threads = [threading.Thread(target=s.loop, args=(job, done), name=name) for name, job in jobs.items()]
    for t in threads:
        t.start()
    worst, last = 0.0, time.perf_counter()
    while any(t.is_alive() for t in threads):
        time.sleep(0.002)
        now = time.perf_counter()
        worst, last = max(worst, now - last), now
    print(done, f"an idle thread was held up {worst * 1000:.0f} ms at most", *s.errors)
    share = drawing_while_compiling(s.dev)
    print(f"drawing waited for {share:.0%} of the time the driver compiled")
    s.dev.close()
    return 1 if s.errors or not all(done.values()) or share > 0.5 else 0


if __name__ == "__main__":
    raise SystemExit(main())
