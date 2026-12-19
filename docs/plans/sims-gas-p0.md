# Plan: gas host fixes (P0 of boxless sparse domains)

Status: built 2026-12-19. Brief: project files orrun-fx/sims/boxless/BRIEF.md.

Goal: far-apart fires stop costing the box round both on the host. Scope: `tiles.sealed_pockets` per face-connected
tile group. Out of scope: device map partial upload and coarse-level rebuild (need GPU kernels; B2), hashed index,
removing the box. Acceptance: same pocket tiles as the one-box labeller (tests/gas/test_grid.py), existing gas tests
pass, host timings in docs/SPARSE_SOLVERS.md.
