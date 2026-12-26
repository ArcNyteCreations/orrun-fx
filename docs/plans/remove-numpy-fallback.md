# Plan: the compiled core only (2026-12-25)

**Why.** Owner, 2026-12-25: "we need to stop testing the fallback. We dont want to be using it", and "we need to finish
getting rid of code were not using". Every kernel of the Rust core had a slow numpy copy that ran when the core was
missing: about 2,400 lines, a second version of each rule to keep in step, and test jobs that spent most of their time
on it.

**Scope.** Remove the numpy copies, the switches that chose them (`use_native`, `native.wants`, `TWINS`, `ORRUNFX_NATIVE`,
`ORRUNFX_ALLOW_TWINS`) and the tests that compared the two. A missing core is one clear error.

**Stays.** Numpy code that is not a copy: inputs the core does not take, small arrays, Python-only fields. The GPU and
core engines of `meshquery`. The Warp reference engines of the sims (not part of this).

**Acceptance.**
1. The core gives the answers the copies gave, on every kernel and on the hard cases the old tests had: saved in
   `tests/data/native/reference.npz` from the old code before it was removed, compared by
   `tests/core/test_native_reference.py`.
2. Without the core: `NativeCoreMissing` with what to install, at the first kernel call; the app says so at the start.
3. Type check, lint and the touched tests pass.
4. Every CI job that runs the app's tests installs the core (done on the combined branch, before this goes in).

**Left for later.** `destruction/fracture.py` (`winding_inside`) and `look/ground.py` (`_laid`) keep their copies, and
`native.wants` with them, while other builds change those files.

**Found on the way.** A box brush with the "offset" edit was refused by the numpy copy only; the core read the box as a
capsule. The command refuses it now.
