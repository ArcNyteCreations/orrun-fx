---
name: field-modeling-f6
description: Read for the F6 quad remesher gate and F6b follow-up
---
Status: merged (PR 408, 2026-12-15)
- Gate passes (quads 99-100%, valence-4 93.6-96.4%, sharp 98-100%, 0 flips). CLI: `python -m orrunfx.unified.quadmesh --out docs/unified/f6/gate.json`.
- Instant Meshes loses sharp edges; QuadriFlow fails on hard parts. Ship F6 as is.
- LATER (F6b): regularity pass, knob flat-cap singularity, part/material attrs on Field Quad Remesh output; edges exactly on a grid line get no planes (dihedral fallback kept).
