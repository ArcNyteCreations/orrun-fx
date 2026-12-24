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
  Frame 3 of the wall is traced in 11.7 s instead of 14.1 s. Nearly all of the rest is its dust: without it the same frame takes 0.6 s.
- A plate frame is slow because of its simulation (about 22 s a frame), not its picture: some hundred small launches a step were packed
  anew each time, and the search for tears went over the whole sheet. Launches are made ready once, and the search looks at the
  triangles that are pulled. On a CPU the sheet comes out the same to the last bit. On a graphics
  card it tears a little differently on every run, with the same code too.
- One renderer serves pictures that differ in their cameras alone (`orrun.Kept`, `FilmRenderer.look_from`), and a scene without a
  simulation is built once for motion blur, not three times.
- Copies of meshes have been kept as one shape since the plants change (#679); this change only corrects the docs that said otherwise.

## Out of scope

The renderer in general, sampling, denoising; the stage UI; new settings; a new scene format.

## Done means

- Same picture: the new motion path against the old one on a CPU device, difference at the level of rounding (test).
- Wall and plate frames timed before and after on the RTX 4080; a wood's first and second final timed before and after.
- Tests for both crashes.
- A fresh reviewer checks the change against this page.

## Measured

`tests/app/final_prep_ab.py` on MoonHome (RTX 4080), 2026-12-24, main's code (5ddc265d) and this branch's in turns, seconds. The wall is
the mean of two rounds, the rest one round. That PC runs the same code up to 1.7 times faster on some days, so only times from one run compare.

| | main | branch |
|---|---|---|
| Wall, frame 3: making the picture | 24.0 | 18.9 |
| Wall, frame 3: everything | 44.3 | 39.1 |
| Wall, frame 20: everything (94 to 98 s of it the simulation) | 121 | 120 |
| Plate, frame 12: 8 frames simulated | 185 | 135 |
| Wood, 90 m, 1600x900 | 58 | 49 |
| Wood, 90 m, three small frames | 125 | 102 |

A wall frame still takes more than 30 s there. What is left is the simulation, the dust, and building the scene.
