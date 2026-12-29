# Performance

How Orrastra stays fast, and the numbers behind each choice.

## Fast or repeatable runs

`Settings.repeatable` (default off) says what may be left out while working. Off, a part of the shot that no view can see may wait. On,
everything is simulated whatever the views show, so a re-run is the same: use it for film caches, renders and regression tests.
The shaders themselves run in a fixed order either way.

## The card stays awake while a simulation runs

An NVIDIA driver takes the thousands of tiny jobs of a simulation for idling and leaves the card at a sixth of its clock. So while
simulations run, Orrastra clears a small piece of the card's memory a hundred times a second beside them (`simkit/awake.py`): a tunic on a
walking person went from 3.5 s to 0.7 s a frame on an RTX 4080. It starts after half a second of steady work, stops a second after the
last, needs nothing but the driver, and does nothing on other makers' cards. It takes about 45 W more while it runs, and some of the
card's memory until ten seconds after. `ORRUNFX_CARD_AWAKE=0` turns it off.

## Matrix maths on few threads

numpy's OpenBLAS starts a thread per processor, and on many of them they mostly wait for each other: inverting the cloth solver's 432 x 432
coarse matrix took 490 ms on 24 threads and 11 ms on 4. `orrunfx/__init__.py` sets it to 4 at most (`OPENBLAS_NUM_THREADS` set outside wins).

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

