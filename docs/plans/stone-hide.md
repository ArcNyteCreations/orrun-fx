# Stone hide: patterns read from a picture, real stones on skin, marble skin (one PR)

Arc 2026-12-26, for the Abrako of the film (Fintro): match the stones of a picture; stones in strips along arms and legs with
the undersides soft; skin like translucent marble with very faint veins painted in; not too heavy for one character.

## Goal

1. **Import Pattern.** Open a picture, circle the patterned part, and every stone in it is outlined. Join, split, add and
   remove by click. The pattern keeps each stone's outline, size, length, direction and colours, and the width of the gaps.
2. **Stone hide.** A character wears a pattern: *grown* over areas of the body, or *copied* from the picture onto the same
   places of the face. The stones are real shape.
3. **Marble skin.** A clean white skin that glows, no streaks, with a few tiny veins in some places, in the skin's own pigment, on every kind of body.

## How a stone sits on a body

- Kept in the scene as names and numbers (`Character.hide`), like plate armor; laid out again from them, always the same.
- A stone is a middle on the skin, a frame, an outline (radii round the middle), a height and colours. Copying, growing and
  changes by hand all end in this one form.
- All stones of a body are **one field model** in the rest pose. Each stone stands in a prism of its own (its cell between
  its neighbours); a pose moves each prism as one rigid piece fitted to the skin under it. So a stone never bends, the skin
  between them takes the stretch, and the skin itself is not baked again. Every kind of body works the same.
- Growing: sizes, lengths and colours are drawn from the picture's stones; the cells even out (weighted Voronoi cells with
  Lloyd steps) until each has its size. The gap is the picture's own.
- Agate: bands through the stone's volume in its own two or three colours.

## What the owner's looks changed (2026-12-26)

- Every stone the reader finds on a face is copied, the guesses too; stones lie close together and look like stone, not gems.
- The brow plates are one hard ridge each, its lower edge a blade. Stones run up the bridge of the nose to the forehead at the
  picture's size, and down the back and sides of the neck; the throat stays soft.
- Round the eyes the skin is black at the lids, melting into orange, then golden yellow at the cheeks, crimson at the temples
  (`marble.eyes`). The eyes can glow like embers (`marble.ember`, `character/embers.py`), on every kind of body: magma all the way
  through, no pupil.
- Marble means the white glow of light inside the stone: smooth clean skin, no streaks, tiny veins in a few places only.
- Stones in the picture's own creams and golds, vivid, with dark brown grooves between them, right up to the brow ridges.
- No ears: a made person can have smooth sides of the head (`ears`). Later the owner kept Fintro's own ears; the setting stays.
- Stones lie like scales, close to the skin at the front and a little raised behind (`tilt`), on every area.
- Fintro's head is a sculpt the owner approved, so its stones and skin colors keep their places: a pattern may hold `placed` stones,
  `marks` and `skin`, worn with `copies={"placed": True}`. His files stay out of the repo.

## Blender's settings beside ours

Blender has no such tool. The nearest is geometry nodes: *Distribute Points on Faces* (density, distance min, seed, density
mask), *Instance on Points* (instance, pick, rotation, scale), and *Voronoi Texture* (scale, randomness, smoothness, distance).
Ours: size, size spread, gap, length, direction, randomness, seed, area with a soft edge, height, roundness of outline and of
the top, and single stones moved, scaled, turned or removed. Not ours: any object as the instance (the scatter nodes do that).

## Out of scope

Fintro's body, his face and dressing him (after the owner's look at a patch); acting; stones on cloth; growing scales by a
simulation of folding; new skin optics for the veins.

## Acceptance

1. **Reading:** on a drawn picture with known stones, at least 95 % found, outlines within 8 % of their area. On the reference
   picture a person needs few fixes (counted, reported).
2. **Growing:** the median size, the spread of sizes, the median length to width and the gap within 10 % of the pattern's.
3. **Rigid:** with elbow and knee fully bent every stone keeps its shape to a micrometre, and no stone stands off the skin or
   sinks in it by more than its own thickness.
4. **Apart:** no two stones cut each other, at rest or bent.
5. **Weight:** a whole body with stones on its strips has at most 25 % more blocks than its bare skin.
6. **Soft parts:** no stone on the front of the neck, the belly, or the undersides of arms and legs with the ready areas.
7. **Copying:** stones land on the face within 5 % of the head's height of where the picture shows them, both sides.
8. **Same again:** the same settings give the same stones; undo, saving and opening keep them.
9. **Look:** a stone and marble patch, lit from the front and from behind, and a whole arm bent, rendered by the app. Arc sees them.
10. **Fresh check** of the branch against this list.

## Measured (about 2,440 stones, every ready area, a grown woman's body)

- Rigid: to 2e-15. Posing all of them takes about 0.1 s.
- Apart, **nearly met**: at rest 2 pairs cut, 0.7 mm at most; with elbows, knees and neck bent 1 or 2, the same with `tilt` and
  without. On Fintro's head, whose placed stones stand close together, a 20 degree nod makes 71 cut by up to 1.5 mm.
- Weight: 12,322 blocks for every ready area, and under 6,100 for strips on the limbs. A made person has 24,046 blocks of skin and
  59,475 with eyes, teeth and tongue. So the limb strips stay under 25 % of her skin (tested) and the whole body is 21 % of all of her,
  but **51 % of her skin alone**, over the line. `detail` makes the stones coarser.
- Reading the reference picture: 109 stones, 28 of them offered as guesses; the owner kept them all, so no outline was fixed by hand.
- Growing, **partly met**: sizes and lengths within 6 %; on the thighs the spread of sizes is 25 to 29 % wider than the pattern's.
- The stones' field model is baked once, about two minutes for the whole body on four slow cores, and kept on disk.
