# Slow steps from the Rust audit

Source: the port plan (rows 1-4) in `docs/audit/RUST_AUDIT.md` (PR 598). One PR.

## Goal
The slow single-step waits the audit measured get short, and every result stays what it was.

| Step | Test size | Audit "now" | Target |
|---|---|---|---|
| Matching cloth points after a ZOZO build | 200k points | 24 s | under 0.6 s |
| Sculpt Expand | 370k surface cells | 11 s | under 1 s |
| Cloth sheet setup (`SolidModel.add_cloth`, colouring) | 100k points | 5 s | under 0.6 s |
| Edge and hinge lists (crumpling, solid cloth, crumple sound) | 500k triangles | 4 s | under 0.6 s |
| Fracture inside test | 8,000 points, 40k triangles | 92 s | under 3 s |
| Filling a mesh for sound | 40k triangles | 13 s | under 1 s |
| Retopology | 5,000 / 30,000 quads | 38 s / 101 s | about half |

## Scope
1. Python fixes (no new kernel): the ZOZO match, sculpt Expand's neighbour graph, the solid cloth sheet
   (`add_cloth`, `hinges_of`, `quadratic_bending`, `colour`), `destruction.crumple.edges_and_hinges` and `colour`.
2. Rust kernels, each with its numpy twin (the code that ran until now):
   - `winding_inside`: the generalised winding number test (fracture).
   - `voxel_fill`: the cells of a grid whose centre is inside a closed mesh, by crossing parity (modal sound).
   - `quad_positions`: retopology's position-field sweeps.
3. Retopology's Python around the kernel: face normals and the per-face clean-up shortcuts.

## Out of scope
Dropping the numpy twins (the owner has not decided). The mesh import, the shared mesh toolkit, terrain noise and
routing (audit rows 5-7). New meshing or UV methods: retopology's maths-library solves stay as they are. No node
version or scene format change, because no result changes.

## Acceptance
- **Same results.** Old and new code are run side by side on the same input. Index results (matches, hinges, edges,
  colours, cells, tets, faces) are equal, in the same order. Floats are the same bits, except cloth rest values, which
  may differ by float rounding (relative 1e-6). The inside test gives the same answer for every point that is not on
  the surface.
- Retopology of the gate parts gives the same vertices, faces and UVs, bit for bit.
- Each row above meets its target on the 4-core cloud machine, both sides measured on that machine.
- New kernels follow `docs/NATIVE_CORE.md`: `guard`, checked sizes, `TWINS`, stub, a `bench/kernels.py` case at
  `--gate 1.5`, fmt and clippy clean, bad input is a `ValueError`.
- Bad input keeps its old errors (a ZOZO vertex that is not found, an Expand that reaches too far).
- The tests of the touched modules pass; new tests compare each step with the plain loop it replaced.

## As built
Same input, old code and new code, 4-core cloud machine without a GPU, whole step through the app's own function:

| Step | Test size | Before | Now |
|---|---|---|---|
| Matching cloth points after a ZOZO build | 200k points | 13.6 s | 0.2 to 1.1 s by layout (a sheet about 0.5 s, 0.8 s with a tenth of its points on seams) |
| Sculpt Expand | a ball at 0.76 mm cells (6,848 blocks) | 13.0 s | 1.9 s |
| Cloth sheet setup, unified solver | 100k points | 33.9 s + 3.4 s colouring | 0.35 s + 0.15 s |
| Edge and hinge lists | 998k triangles | 6.7 s (crumple sound's list 2.2 s) | 0.34 s (0.36 s) |
| Fracture inside test | 8,000 points, 40k triangles | 78.8 s | 0.9 s |
| Filling a mesh for sound | 40k triangles, 1.5M tets | 13.0 s | 0.9 s |
| Retopology (bracket gate part) | 5,000 quads | 20.9 s | 9.4 s |
| Retopology (bracket gate part) | 30,000 quads | 45.3 s | 21.0 s |

- **Expand misses its 1 s target.** The audit timed only the neighbour loop. The rest of the time is the walk over the
  canvas blocks (one small field read per block), which batching could change for fields whose culling depends on the
  batch, so it was left alone.
- **ZOZO matching can miss its 0.6 s target** when many points share a place (seams), as the second check measured.
- The code review found that a wood fracture whose pith lies exactly on a face could change, because the compiled inside
  test rounds differently on the surface. That one point still uses the numpy test (`ring_seeds`), with a test for it.
- Invalid meshes: a negative vertex id used to wrap round silently and is now a `ValueError` in the inside test, the
  sound fill and the cloth sheet; a too large one is a `ValueError` instead of an `IndexError`.
- The audit's cloth and retopology times differ from "Before" here: it timed a copy of the cloth loop, and its
  retopology shapes were its own.
- Results compared with the old code: matches, hinges, edges, colours, cells, tets, surfaces and Expand masks equal;
  retopology's vertices, faces, normals, UVs, charts and sharp edges bit for bit equal (bracket at 5,000 and 30,000,
  hull at 5,000); cloth bending values within 1.4e-7 relative.
- `core/tri_edges.py` replaced three copies of the same edge loop.
- What is left in retopology at 30,000 quads: UVs about 5 s (small least-squares solves), fitting about 6 s, the two
  sparse solves about 2 s, reading the dense surface 2.5 s.
