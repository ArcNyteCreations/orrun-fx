# Faster finals: big woods and broken things

Asked 2026-12-23 (Pacific): big woods take 1.5 to 5 minutes to prepare for a final on the RTX 4090, and finals of the destruction
wall and plate take over 30 s a frame on the RTX 4080. Two fuzz-test crashes are fixed in the same change. General renderer speed work is
closed (Dec 21): only these cases are touched.

## Goal

1. A wood's preparation (everything before the first sample) takes much less time and memory, most of all when nothing but the
   camera changed since the last picture: frames of a flight through a wood, a second camera, a re-render.
2. Copies stay one shape in memory wherever a final can draw them so.
3. A destruction frame costs what its picture costs: what stands still is not traced as if it moved, and what moves as one solid is
   traced as one.
4. `curve_new` refuses a point that is no place. A scene file with an infinite number in its lighting is refused with the reason.

## How

- `tests/app/final_prep.py` measures every step of a final on the PCs, before and after.
- Moving triangles were software-tested boxes, one a triangle, and every triangle of a broken wall counted as moving. Now:
  triangles whose corners stay put go with the still ones; triangles of one solid piece (`Mesh.parts`) share one box, and the ray is
  taken into the piece's own space at its moment, where the card's own triangle test finds the hit. The motion is the same linear
  one between the shutter's keys, so the picture is the same.
- What a wood's preparation spends goes by measurement; the numbers are in the pull request.

## Out of scope

The renderer in general, sampling, denoising; the stage UI; new settings; a new scene format.

## Done means

- Same picture: the new motion path against the old one on a CPU device, difference at the level of rounding (test).
- Wall and plate frames timed before and after on the RTX 4080; a wood's first and second final timed before and after.
- Tests for both crashes.
- A fresh reviewer checks the change against this page.
