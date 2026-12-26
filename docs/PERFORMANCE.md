# Performance

How Orrastra stays fast, and the numbers behind each choice.

## Fast or repeatable runs

`Settings.repeatable` (default off) chooses between fast runs and bit-identical re-runs. Repeatable CUDA
runs make Warp record every atomic scatter and read a count back to the host after each launch, so
the CPU waits for the GPU about a thousand times a frame. Use repeatable for film caches, renders and
regression tests; leave it off while working. Code: `core/determinism.py`. (Timings: 24 frames of three boxes in a tank of
4,500 particles of the old Warp fluid and rigid engines, both gone since, on an RTX 4090 and i9-14900KF. They show what
repeatable runs cost the solvers that still run on Warp.)

| Run | 24 frames | Per frame |
| --- | ---: | ---: |
| 4090, before the switch (always repeatable) | 32.15 s | 1,340 ms |
| 4090, repeatable | 10.90 s | 454 ms |
| 4090, fast | 3.05 s | 127 ms |
| CPU, fast | 14.79 s | 616 ms |

## Geometry cooks and the compiled core

Big geometry cooks were slow because of Python habits, not because of Python itself. Transform Geometry
re-indexed every attribute through a boolean mask, even when the group was "everything", and
`Geometry.add_prims` checked each polygon in a Python loop. With those fixed, plus the compiled core
([NATIVE_CORE.md](NATIVE_CORE.md)) for the inner loops:

| 20 Transform / Randomize nodes (4-core CPU) | Before | After |
| --- | ---: | ---: |
| 1,000 x 1,000 grid (1M points) | 9.25 s | 1.5 s |
| 500 x 500 grid (CI gate, 0.7 s limit) | 1.09 s | 0.41 s |

What is left is mostly whole-geometry copies in every node (40% of the 1M cook). Phase 2 of the core adds
copy-on-write attributes for that.

## Next

- Cloth: VBD steps read the clock on the host (sewing, keyframed bodies), so cloth scenes step directly.
  Moving that time onto the device would let them replay too. ZOZO runs in its own process.
