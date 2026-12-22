# Flesh: upper-arm test

Owner go: 2026-12-22 ("Arm test, report first"). Research and full plan: the "Muscle, fat and skin sim" document.
This is a go/no-go test, not a feature: nothing here is reachable from the app.

## Goal

Find out whether the unified solid solver can carry muscle and fat as one soft volume, before anything else is built.

## Scope

- Muscle fibres in the solver's tets (active and passive pull along a rest direction), one activation per muscle.
- One arm from real shapes (BodyParts3D 4.0: skin, humerus, radius, ulna, arm muscles) as a grid of tets, the real
  surfaces carried by it. Elbow bend, then a fast swing.
- Unit checks against known answers, a second solver written separately (numpy/scipy, double precision), and a timed GPU run.

## Out of scope

Shoulder, sliding between muscles, fascia and skin as their own layers, tendons as their own material, fitting to other
bodies, the FLESH bench, the scene format. Pictures are of the atlas arm only.

## Pass marks (written before the first run)

| # | Check | Mark |
| --- | --- | --- |
| P1 | Stable: 110 degree elbow bend and a fast swing | no NaN, at most 0.5 % of tets inside out |
| P2 | Volume at full bend | whole arm within 2 %, each upper-arm muscle within 5 % |
| P3 | Upper arm gets thicker when bent and flexed, more than bent only | girth up 3 to 15 %, and flexing adds to it |
| P4 | Right answer: same case as the second solver | mean 0.5 mm, worst 2 mm |
| P5 | Drag (the Otis complaint): fast swing against a run with 4x the effort | worst 5 mm |
| P6 | Speed on the RTX 4080 at a 5 mm grid | at most 1 s a frame for the arm; the full-body figure is an estimate from it |

## Changes after the first runs

- The first arm was cut through the middle of the biceps; it now goes up to the shoulder, and girth is read at 1.14 m
  (was 1.115 m). The marks did not change.
- A whole muscle pulling evenly between two fixed ends cannot get thicker (its volume and length are both fixed): in the
  first version flexing made the arm thinner. Pull now fades out towards both ends, which stand in for tendon.
- Contact in the elbow crease: contact is looked for where the bones carry the skin, and again before each Newton step.
- On the 5 mm arm that was not enough: pieces of the crease still turned inside out, because skin patches that are
  neighbours at rest were pushed apart as if they were two bodies touching. Self contact now skips pairs closer than
  20 mm at rest (`rest_min`), and the contact push is softer (1000 N/m, was 10 000). Inside out at full bend is then the
  same as with contact off (32 of 175,032 pieces, all at the joint). Cost: skin within that distance can overlap a
  little; 56 skin crossings are left at full bend. Finding contacts again each Newton step is now off by default.
- The first GPU swing (run 51031160177) failed P1 and P5 because of the test, not the solver: the arm starts straight,
  but the swing's first pose was bent by 20 degrees, so the bones jumped there in one step. The swing now starts from the
  rest pose. Bones also move along a curve within a frame (4 pieces) instead of one straight line.
- P5 is reported two ways, because "4x the effort" can mean more solving per substep or more substeps.
- Tried for the pinched crease and the sharp elbow tip: `rest_min` 10 mm (no change) and a skin of 300 N/m (rounder
  elbow, but a worse crease and volume -0.58 %). Neither kept; skin that slides over bone is the likely fix.

## Results (2026-12-22)

5 mm arm, 164,896 live pieces, 8 substeps, 2 Newton steps, 40 inner steps. Bend on the RTX 4080 (run 51031160177);
the corrected swing on lavapipe (same code, 8 frames); its GPU timing is still to come.

| # | Result | Verdict |
| --- | --- | --- |
| P1 | bend 0.019 % inside out; swing (90 degrees in a quarter second) 0 | pass |
| P2 | arm -0.30 %; upper-arm muscles -1.65 to +0.31 % | pass |
| P3 | girth +1.7 % bent, +3.5 % bent and flexed | pass, near the low end |
| P4 | 8 mm arm, 40 steps: mean 0.03 mm, worst 0.24 mm | pass |
| P5 | worst 5.9 mm at 40 inner steps, 3.6 mm at 50 | pass at 50 only |
| P6 | 0.79 s a frame at 40 inner steps; about 1.0 s expected at 50, not timed | pass at 40, open at 50 |

- P5 and P6 have not been met by one measured setting yet. 50 inner steps is the new default, and the next GPU run times
  it. 80 inner steps brings the worst down to 0.8 mm.
- More substeps change the jiggle itself: on the 8 mm arm 4x the substeps moves the worst point by 7.2 mm (mean 1.2),
  because long steps damp the jiggle.
- Look, beside a commercial tool's arm: the inner crease pinches into a small pocket (56 skin crossings) and the elbow
  tip is too sharp. Skin sliding over bone is not in this test.
- One body, one joint, held shoulder. Nothing here says a shoulder or a fitted body will work.
