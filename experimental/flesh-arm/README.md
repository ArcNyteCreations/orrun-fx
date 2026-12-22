# Upper-arm test

Can the unified solid solver carry muscle and fat? Plan and pass marks: [docs/plans/flesh-arm-test.md](../../docs/plans/flesh-arm-test.md).

- `build_arm.py` makes `arm-5.npz` / `arm-8.npz` (5 and 8 mm grids) from the atlas.
- `arm.py` model, motions, measurements. `reference.py` a second solver, written separately, for checking.
- `run_arm.py` the run (slang-render `cmd=`).

`arm-*.npz` are derived from BodyParts3D, (c) The Database Center for Life Science, licensed under
[CC Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (surfaces cut to the left arm, simplified, sampled to a grid).
