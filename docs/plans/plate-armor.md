# Plate armor for characters

Arc, 2026-12-25: the film has a lot of fantasy armor; build it from a position of knowledge. Research:
`orrun-fx/research/armor-and-clothing.md` in the project files (its section 7, steps 1 and 2). Sewn clothing, mail and saved outfit files
are the other thread's ("Dress characters in sewn film costumes").

## Goal
Name a style and a character is in full plate that fits their body. Change any piece's shape, metal or edge, by the numbers or by picking,
and animate without redoing anything: plates stay stiff, slide over each other at the joints and don't cut through one another.

## Scope
1. **Pieces**, each shaped from the body it goes on: helm, gorget, cuirass (breast and back), fauld, tassets, pauldrons, rerebraces, couters,
   vambraces, gauntlets, cuisses, poleyns, greaves, sabatons. Any can be left out; left and right can differ.
2. **Build**: real thickness, rounded, rolled or roped edges, a raised border in another metal, rivets, leather straps with buckles, keel,
   flutes, points, spikes, horns, wings, crest.
3. **Metals and finish**: steel, dark steel, bronze, brass, copper, gold, silver or any colour; polished, satin, hammered, worn.
4. **Ready armors** as starting points, fantasy ones included, and `size`, `points`, `flutes`... over all pieces at once.
5. **Joints**: lames at the elbows, knees, shoulders, wrists, fingers, waist, neck, ankles and toes that share the joint's turn.
6. Commands (API 1.44), a page part in the Person tab, scene format 51, final renders and exports.
7. What cloth needs: `armory.colliders(character, times)` for tabards and cloaks to rest on.

## Out of scope
Mail, scale and lamellar armor, sewn padding, tooled leather, engraving, dents from blows, armor from a picture, armor for bodies without
our skeleton (creatures with other limbs).

## How
- **Measures** come from `wardrobe.body_of` (shared with the outfits) and what is worn underneath.
- **A plate** is a surface over the limb or trunk, cut to an outline, then given thickness and edges. Holes (sights, breaths) are cuts too.
- **Joints cross nothing by construction.** Lames at a hinge are surfaces of revolution about the joint's own axis, one inside the
  other, so turning one never brings it nearer to the next; at the shoulder and wrist they are parts of spheres about the joint. Each
  takes a share of the turn, and no more than its slot allows, as sliding rivets do; the rest goes to the next one.
- **What hangs or floats** (pauldrons, tassets, fauld) is then moved off what lies under it, by the least turn and shift.
- The body itself is never changed; what is well under plates isn't drawn.

## Blender's settings for this area, and ours
Read from Blender 5.3.1 (`bpy`). Blender has no armor tool; these are the parts one would build it from.

| Blender | Here |
| --- | --- |
| Solidify: Thickness | `thickness` |
| Solidify: Offset | outward always: the inside keeps its clearance |
| Solidify: Fill Rim, High Quality Normals | always on |
| Solidify: Even Thickness | not made up for at sharp creases; the plates' ridges are rounded |
| Solidify: Clamp, Angle Clamp, creases, Flat Faces, Boundary Shape, Merge Threshold | not needed: the plates are made without the folds these repair |
| Solidify: Material Offset, Rim Material Offset | `trim` metal and `trim_width` of the border |
| Solidify: vertex groups | not on armor; make a piece editable (`armor_to_objects`) and use the mesh tools |
| Bevel: Width, Segments, Profile | `edge` (plain, rolled, roped) and `edge_size` |
| Bevel: limit method, miter, harden normals, face strength | not needed: only plate edges are rounded, normals are exact |
| Shrinkwrap: Target, Offset | the body, with `clearance` and `over` (what is worn underneath) |
| Shrinkwrap: Wrap Method, Snap Mode, Subdivision Levels, axes, Project Limit | not needed: pieces are drawn round the body, not projected |
| Mirror | both sides made alike; `left pauldron` and so on for one side |
| Array: Count, Relative Offset, Object Offset | `lames` |
| Copy Rotation / Armature: Influence | each lame's share of the turn, worked out; `play` is how far one slides |
| Limit Rotation, Floor | `play`; the pass that lifts plates off each other |
| Child Of, bone parenting | automatic, with the turn of the forearm left out where a real vambrace stays put |
| Materials: Metallic, Roughness, Base Color, Anisotropic | `metal`, `finish`, `colours`; a look made of nodes can be put on a piece |

## Checks
- **P1** every ready armor builds on a man, a woman, a child of 10, a heavy and a thin adult.
- **P2** at rest no plate cuts another and no drawn skin or cloth comes through a plate (over 1 mm).
- **P3** hinges: elbow, knee and finger lames don't cut each other anywhere in the joint's range, 2 degree steps, and leave no gap between
  neighbours.
- **P4** over the 74 ready motions: share of frames and of plate edges that cut another plate, reported; limit 0.5 % of edges in the worst motion.
- **P5** plates are closed, face outward, have no zero-area triangles; thickness is what was asked.
- **P6** a scene with armor saves, opens, undoes; older scenes open unchanged.
- **P7** a final render shows metal, border and leather; every button in the page is pressed by the UI test.
- **P8** a fresh check against this file; pictures from the real app for Arc.

## Results (2026-12-25, before joining)
- **P1** all ten build on a man, a woman, a child of 10, a heavy and a thin adult.
- **P2** plate edges that cut another plate at rest, on those bodies: knight 0.01 to 0.03 %, the other ready armors 0.01 to 0.17 %. Heaviest: helm against gorget on a heavy
  body in the wide armors (dwarven, crusader).
  Cloth and skin against plates (points at the end of an edge that goes through a plate's outside, over 1 mm and open to view): a tunic's skirt 0 after
  a fix (47 before); 36 to 44 points of a tunic and up to 32 of skin where they meet the rims of armholes and neck, up to 6 mm; so not zero.
- **P3** elbow, knee, index and middle finger lames never cut each other over the joint's whole range. On some hands the little finger's (15 to 18
  edges on the woman) and the thumb's touch at rest. Gaps between neighbours were looked at in pictures, not measured.
- **P4** knight, 58 poses taken from the 74 motions: 0.12 % of edges in the middle pose, 0.37 % at the 95th percentile, 0.43 % in the worst (a sword
  fight), inside the limit of 0.5 %. The wrist's lames clear each other over its whole bend, but touch when it leans more than about 15 degrees sideways. Past about 75 degrees of elbow bend (102 at the knee) the limb's own plates meet (docs/ARMOR.md).
- **P5** closed, outward, no zero-area triangles; only the leather gloves are open, at the wrist, on purpose.
- **P6** saves, opens and undoes. Opening older scenes isn't tested, on Arc's word (2026-12-25).
- **P7** final renders show metal, border and leather; `test_every_armor_control_is_one_command` presses every control of the page.
- A knight is 406,000 triangles with points 10 mm apart and 790,000 at the usual 5 mm.
- Arc's look at the first pictures: the shapes suit, but "they all have a weird wrist thing". The gauntlets' cuffs stood off the forearm like bells: they took
  the forearm's widest radius right at the wrist, and a loose sleeve was added to the padding. Now the cuff is a funnel that starts as flat as the wrist
  and is only as wide as the forearm's plate under it needs, and a sleeve is pressed flat there.
- Arc's target picture (2026-12-25): a knight in worn steel. Added for it: the ready armor "wandering knight", the cross helm, emblems, and leather as a
  plate's or a border's material. No plate cuts another at rest on the five bodies; 58 poses: 0.01 % in the middle one, 0.40 % in the worst. Not in it: mail sleeves,
  the hood and the torn cloak (sewn clothing, another build), the sword and shield, and engraving. Eleven ready armors now.
- Arc on the first wandering knight: "Sadly its kind of comical." Beside the picture: an egg of a helm, balls for shoulders, a long barrel of a breastplate,
  funnels for gloves, metal like foil. Changed: the helm follows the jaw, `dome` and `length` say how flat the shoulders and how short the breastplate are, plain gloves,
  duller and dirtier worn steel, trunk plates closer to the body, a loose top pressed in under the plates it shows beside, and an even edge where a pauldron makes room for the
  helm (it was ragged on every armor). Now 0 edges cut at rest on five bodies; 58 poses: 0.02 % in the
  middle one, 0.39 % in the worst.
- Over sewn clothes (2026-12-26, `character/padding.py`): cloth is drawn pressed in under the plates at each frame. Measured on the wandering knight over
  six sewn pieces, at rest, as samples of the cloth more than 2 mm outside a plate it belongs under: gambeson 9.3 % before and 0.01 % after, mail 16 % and
  0.4 %, tabard 15 % and 0.5 %. What is left is at the plates' rims. Only this one pose was measured, on clothes that are being cut again closer to the body.
  A frame takes about 0.8 s longer. Not done: pressing the cloth in exports.
- Recut clothes on a man (2026-12-27, at rest, arms out): samples more than 2 mm outside a plate they belong under, before and after pressing: mail 5.4 %
  and 0.02 %, tabard 3.6 % and 0.06 %, gambeson 0.3 % and 0.02 %. The shortest breastplate now ends about 4 cm higher, clear of a belt at the waist.
