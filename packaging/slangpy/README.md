# Orrastra's own SlangPy build

SlangPy 0.43.1 holds Python's global lock (the GIL) while it compiles a shader, makes a pipeline, waits for the graphics card
or copies a result back. No other Python thread runs meanwhile, so work on a background thread froze the app's window too:
the first paint stroke stopped it for 11.9 seconds on a 4090.

`release-lock.patch` lets go of the lock in those calls. The GIL was also what kept two threads out of one Slang session and
one device queue, so the patch gives every device a lock of its own (`sgl/device/device_lock.h`). Threads that use different
devices (the view, the sims) never wait for each other. The patch also leaves out crash reporting (crashpad), which we don't use.

`slang-rhi.patch` changes the library under it. The graphics driver can compile one program for ten seconds; it tells SlangPy when
that starts and ends, so the device's lock is free meanwhile and the window goes on drawing. It also takes the card's LUID out of
the key a compiled program is kept under: Windows gives the card a new one at each start, and every program was compiled again.

- `version.py` names the build: `0.43.1+orrastra.p<hash of the patches>`.
- `.github/workflows/slangpy-wheel.yml` builds the wheels for Windows and Linux and publishes them as a release of this
  repository, when a patch changes. `pyproject.toml` and `experimental/orrun-render/pyproject.toml` point at them.
- `stress.py` runs five threads on one device and checks every number they get back, and that work goes on while the driver compiles.

## Changing the patch

1. Clone SlangPy at the commit in `version.py` with `--recurse-submodules`, apply both patches (`slang-rhi.patch` in
   `external/slang-rhi`), change them, build it
   (`cmake --preset linux-gcc`, then `cmake --build build/linux-gcc --config Release`) and run `stress.py` with the clone on
   `PYTHONPATH`.
2. Save `git diff -- src vcpkg.json` as `release-lock.patch` and `git -C external/slang-rhi diff` as `slang-rhi.patch`, and push:
   the workflow publishes the new build.
3. Put the new version in both `pyproject.toml` files, run `uv lock`, and `pytest tests/components/test_slangpy_build.py`.
