# Compiled core (Rust)

Orrun FX stays a Python app: Qt (PySide6) for the UI, Warp kernels for the GPU and the sims, Python for
scripting, nodes, agents and MCP. The compiled core is a small Rust library beside it, for the CPU loops that
Python and numpy do badly. It lives in `native/orrunfx-core` and is imported as `orrunfx_core`. Python code
never imports it directly: it goes through `orrunfx.core.native`.

Why, and why Rust: the profiling study (Dec 12, 2026,
[Compiled core study](https://claude.ai/artifact/N6Q4EXgUt5xPhnaFD4YeNQ)) found most slowness came from bugs
and from slow Python habits, not from the language. Sims already run as compiled kernels. The clear win
for compiled code is CPU geometry work (attributes, primitives, topology), where Rust beat well-written numpy
by 2 to 8x. Rust was chosen over C++ for its bindings (PyO3 and maturin make one `abi3` wheel per OS for
Python 3.11 and up), its plain Windows build, and its memory and thread safety. If we ever need a C++
library (OpenSubdiv, OpenVDB tools), wrap it with the `cxx` crate inside this core, not with a second
binding system.

## Rules

- **Every kernel has a numpy twin** in `orrunfx/core/native.py`, and both give the same bits: the same
  operations in the same order, with no fused multiply-add (Rust never contracts `a * b + c` on its own).
  `tests/core/test_native.py` compares them with `np.array_equal`.
- **The app works without the build.** `native.available()` is false when the wheel is missing, and
  `ORRUNFX_NATIVE=0` forces the twins. The main CI jobs run without the wheel, so the twins stay tested; the
  `Compiled core` jobs build it on Linux and Windows and set `ORRUNFX_REQUIRE_NATIVE=1`.
- **A kernel earns its place with a number.** It must be at least 1.5x faster than its numpy twin on
  1M elements (`test_phase1_gate_native_beats_numpy`; the limit fails only nightly, like every speed limit).
  If plain numpy is as fast, keep only numpy.
- **Release the GIL for long loops** (`py.detach`). Then the UI thread keeps drawing while geometry cooks.
- **Check input and raise `ValueError`.** Never panic across the boundary.
- **The core is CPU-side.** GPU work stays in Warp kernels. When the core needs a Warp array, it reads it as a
  numpy view (CPU) or receives its pointer (`__cuda_array_interface__`); it does not launch CUDA.

## Build

```
pip install "maturin>=1.9,<2"
maturin develop --release -m native/orrunfx-core/Cargo.toml   # into the active environment
maturin build --release -m native/orrunfx-core/Cargo.toml -o dist-native   # a wheel
```

You need a Rust toolchain from rustup (stable). The PC runners need it once, or they can install the wheel
that the `Compiled core / windows-latest` job uploads. The Windows app build (`windows-app.yml`) builds and
installs the wheel before PyInstaller, and `orrunfx.spec` freezes it in (about 1 MB). The installed app's
`--self-test` report says which kernels run (`checks.native_core.compiled`).

## Kernels

| Kernel | Used by | 1M elements: Rust vs numpy twin |
| --- | --- | ---: |
| `transform_points` (optional mask) | Transform Geometry (P, v, N) | 3.9 vs 33.7 ms |
| `any_out_of_range` | `Geometry.add_prims` | 1.1 vs 3.1 ms |
| `segment_first` | Attribute Promote "first" | 3.5 vs 15.4 ms |
| `segment_reduce` sum / min / max | Attribute Promote | sum 21.9 vs 63.6 ms, min 106 vs 343 ms |

Measured on a 4-core cloud machine, best of 5 runs. The promote numbers use a quad mesh's vertex-to-point
owners (sum) or shuffled owners (min).

## Phases

Each phase has to show its speed-up, measured, before the next one starts.

| Phase | What | Gate |
| --- | --- | --- |
| 0 | Python fixes: numpy fast paths (Transform, `add_prims`, promote) | 20 nodes on 1M points: 9.25 s before, 1.5 s after. The CI version (250k points) went from 1.09 s to 0.41 s |
| 1 | This crate, its fallback, parity tests, and CI on Linux and Windows | each kernel at least 1.5x its numpy twin; same bits; wheel under 2 MB |
| 2 | Geometry store in Rust: copy-on-write attribute columns (a node stops copying whole meshes: copies are now 40% of a big cook), topology (half-edge, connectivity, fuse, triangulate), BVH | the 1M chain in 0.5 s or less; the UI never stalls over 16 ms while it cooks |
| 3 | CPU algorithms picked by profiling: field mesher, pattern triangulation, fracture preparation, splat sorting | each at least 3x on its own benchmark |
| 4 | Gas host loop: a Warp graph per tile layout, fewer and fused kernels (Python and Warp, not Rust) | host time per gas step on a 4090 pod down by half |
| 5 | Viewport data path, only if a 4090 profile shows Python above 2 ms a frame | 60 fps on the gate scene |

North star: the core and the node-graph evaluator run headless with no Qt, as a small CLI and MCP engine
for pods, render farms and agents.

Not planned: a UI in Rust, rewriting Warp kernels, or porting the sims. The study found Python wasn't their
bottleneck.
