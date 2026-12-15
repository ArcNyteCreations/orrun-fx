# NeDO vs VBD head-to-head (test only)

Brief: project files `orrun-fx/cloth/nedo-vs-vbd/BRIEF.md`. Question: should NeDO (NVIDIA's learned cloth
optimizer, github.com/zhojyu/nedo, Apache-2.0) replace VBD as the fast / interactive cloth tier? ZOZO stays the
final-quality solver. Nothing here ships; no PR unless NeDO is adopted.

- `nedo_cloth.py`: `NedoClothSolver`, the VBD `ClothSolver` with its time step swapped for NeDO (mapping notes in
  its docstring). `install("nedo")` makes `Simulation` build it wherever it would build VBD, so the same scenes and
  gates run on both.
- `bench.py`: one case on one backend (timing, intersections, collider depth, stretch, seam gap, NaN/explosion, gate
  verdicts: elastica, hood odd crossings). `run.py`: groups of cases in subprocesses + report.
- `.github/workflows/nedo-vs-vbd.yml`: runs the groups on the local 4090, one job per group.
