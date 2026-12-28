# Warp out of the app

Goal: nothing in Orrastra uses NVIDIA Warp. Simulations already run on Slang (Vulkan); what is left moves to the compiled core, numpy or Slang, and
each old piece goes in the change that replaces it. Follows the one cloth solver (PR 789) and [metal on the solver](metal-on-the-solver.md).

## Scope
1. **Joint limits** and the skin's fold: compiled core (`PoseLimits`, `cone_fold`).
2. **Sounds:** struck, scraped and rolling things, bubbles, water and finite elements: compiled core (`ring_modes`, `ring_bubbles`, `water_folding`)
   and numpy.
3. **Field models as colliders:** by their bricks only; solvers hand each other numpy arrays.
4. **Small helpers:** closest point, rays, inside and out, crossings, winding numbers, folds and tucking: compiled core (`MeshBvh`).
5. **The package itself:** out of the dependencies, the installer, the licence list, GitHub's workflows, the manuals. `Settings.device` and the
   Compute Device preference go with it: they only chose where Warp ran.

## Out of scope
The renderer's kept reference pictures (`tests/data/warp_ref`) and the credit to Warp in the shaders that began as its code (random numbers, noise,
hash grid; Apache-2.0). `LICENSE-CUDA-EXCEPTION.txt` stays: optional tools bring a CUDA PyTorch, and it was agreed with the original author.

## Acceptance
- No import of `warp` or `newton` in `src`, `tests`, `packaging`, `scripts` or `experimental`, and neither in `uv.lock`.
- Every result is held to a formula, a brute force or values kept from before, not only to "it runs".
- Nothing is slower than it was; the numbers are in docs/NATIVE_CORE.md.
- The full suite, the installer's own test and the clean-machine test pass.

## Found on the way
A ray along an axis that ran exactly through a corner or along a box's side missed the mesh in the compiled core (0 times infinity in the box test).
Fixed in `native/orrunfx-core/src/mesh.rs`, with a test.
