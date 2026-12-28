# Performance

How Orrastra stays fast, and the numbers behind each choice.

## Fast or repeatable runs

`Settings.repeatable` (default off) says what may be left out while working. Off, a part of the shot that no view can see may wait. On,
everything is simulated whatever the views show, so a re-run is the same: use it for film caches, renders and regression tests.
The shaders themselves run in a fixed order either way.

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

