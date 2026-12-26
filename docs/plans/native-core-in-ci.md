# Plan: no silent numpy fallbacks in CI and render jobs (2026-12-18)

**Superseded 2026-12-25** by [remove-numpy-fallback.md](remove-numpy-fallback.md): the numpy twins and their switches are gone.

**Why.** `orrunfx.core.native` falls back to numpy twins when the `orrunfx_core` wheel is not installed. The GPU and
render jobs (`slang-render.yml` and others) install the app with `pip install -e .` and never build the Rust core, so
the real-head check's scan imports (`part_store`, `bake`) ran on numpy, mostly one core, 10-20 minutes each. Nothing
said so: the fallback is silent by design for users, but a CI job that wants speed or a result from the compiled
kernels must fail instead.

**Goal.** Every CI job that runs app code on a GPU or renders, builds and installs the Rust core, and a job that
sets `ORRUNFX_REQUIRE_NATIVE=1` fails at import when the core is missing, unless `ORRUNFX_NATIVE=0` is set on purpose.

**Scope.**
1. `.github/actions/native-core` (composite): install into `$VPY` the prebuilt wheel of release
   `core-wheel-<tree hash of native/orrunfx-core>` (Windows), else build it (pinned Rust, `maturin build --release --locked`);
   check `import orrunfx_core`, then set `ORRUNFX_REQUIRE_NATIVE=1` for the rest of the job. Obelisk (self-hosted Windows) has
   no Rust and the owner installs nothing by hand, so `core-wheel-windows.yml` builds the abi3 wheel on a hosted Windows
   runner and publishes it as that release (on push to main and PRs touching `native/orrunfx-core`).
2. Use it right after the install step in: slang-render, gpu-tests, look-test, pyro-look, pod-crash-gate,
   char-gpu-{field,hero,appearance,tests,spike}, vk-viewport, neural-cloth.
3. `orrunfx.core.native`: with `ORRUNFX_REQUIRE_NATIVE=1` and no `ORRUNFX_NATIVE=0`, a missing wheel raises a
   readable `ImportError` at import (an old wheel lacking a kernel stays a twin fallback; `test_native_twins` covers that).
4. Tests: native require-flag behaviour (subprocess); every job installing the app with `pip install -e` either uses the
   action or is on a short documented list of twin-on-purpose jobs (tests.yml shards, ui-shots, ui-stress, renderer-*);
   the rust toolchain pin test also reads composite actions.
5. `docs/audit/NATIVE_AUDIT.md`: heavy numpy loops with no native version, each tagged fine / port / reference copy only.
6. `docs/NATIVE_CORE.md` gets the rule.

**Out of scope.** Porting any loop (audit only); changing the main test shards (they test the twins on purpose);
any GPU run; touching the head-check runs in progress.

**Acceptance.**
1. Local: build the wheel, `ORRUNFX_REQUIRE_NATIVE=1` imports; without it, import fails with the message; with
   `ORRUNFX_NATIVE=0` it imports and uses twins.
2. `pytest tests/cloud tests/core/test_native*.py` pass; all workflow YAML parses.
3. The list of jobs with the action equals the list of jobs that run app code on a GPU/render job; the exceptions are named.
4. Audit lists every module with a numpy loop over points/voxels/bricks/strands that the scan or film paths reach,
   with a tag; fresh-subagent check of 5 random rows against the code.
5. Fresh-subagent verify against this plan, reported in the PR.
