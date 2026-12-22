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
