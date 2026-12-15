# Known limitations for the next release (packaging/release/notes.py reads this; docs/RELEASES.md)
#
# One line each: "- [#<issue> [fixed-by #<PR>]:] what users should know". Lines starting with # are notes.
# The list mirrors docs/handoff/PRE_RELEASE.md section 5; keep the two in step.
# An entry whose fixed-by PR is among the PRs merged for the release is left out of the notes on its own,
# so a fix that lands before the tag needs no edit here. Delete entries once a release ships their fix.

- #365 fixed-by #369: Hair: a hood (or other cloth) laid over hair can let hair fibres poke through when it runs on an NVIDIA GPU (CUDA).
- Windows with an NVIDIA RTX GPU is the supported setup; without one the app runs on the CPU, which is slow for big simulations.
- Some solvers keep their simulation cache in memory only, and a single Warp array holds at most 2.1 billion elements.
- ZOZO cloth collides with keyframed objects only (no two-way cloth against flying debris).
- Metal sheets don't tear through a plate or collide with each other.
- Gaussian splats are for import and export only.
- Rig: bending a knee past about 95 degrees can flip the hamstring and calf; skin contact on heavy bodies is still being tuned.
- Hair: many Smooth brush strokes make cooking slow (they are not cached yet).
