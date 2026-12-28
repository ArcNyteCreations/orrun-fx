# Sewn film costumes

Arc, 2026-12-25: "There will be alot of fantasy armor and clothing in the movie I am making, we have the garmet creator, but is it
truely fleshed out?" and "Lets build from a possition of knowledge". Built from the research of the same day (Marvelous Designer's manual,
the AC9 add-on's docs, film practice). Steps 0, 5 and 3 of its plan, in that order. Commits only, handed to the joining thread after each step.

## Goal
Pick a person, say what they wear, press one button, and get real sewn clothes on them that hang, swing and are seen thick and
stitched in the final picture. Most fantasy costumes can be made this way, mail included, and each can be saved and put on someone else.

## Step 0: dress our people
Tried first: `dress` with an app-made person fails with "no mesh body in the scene". The measuring code itself reads our people well
(woman, man, child, elder: arms, legs, waist and shoulders found), so the missing part is the way in.
1. `dress` takes a character of the scene. Patterns are cut to the body at rest (arms out), whatever the first frame's pose is.
2. **Fitting run.** The clothes are sewn on the resting body, settle, and are then carried to the shot's first pose. What comes out is kept with
   the scene (`Scene.outfits`), so a shot starts dressed at its first frame. The run goes on in the background with progress and can be stopped.
   If the pattern, the body or the first pose changes, the kept shape no longer counts and the app says so.
3. Waistbands, belts and cloaks are held by the character itself, not by boxes, so a changed animation never leaves them behind.
4. Guides on the body: the points a pattern piece can be clicked onto, read from the resting body, plus guides of your own (a tail, a bag).
5. Clothes tab of the Person page: Describe Outfit.
6. Final renders: cloth with its thickness, a closed rim, and stitches.

## Step 5: clothing construction
More than one piece of a kind (shirt, gambeson, coat). Open coats, gambesons (quilted), tabards, cuffs, shirt collars, patch pockets,
pleats, buttons and zippers that open and close at a time, bound edges, a hooded cloak, outfit files.

## Step 3: chainmail
Mail as a fabric: a heavy sheet that gives easily one way and locks, measured from the link geometry, with real rings (4-in-1) placed by the
pattern's own coordinates, drawn as copies. Shirt, coif, skirt.

## The target look
Arc's knight picture (2026-12-25, 6:33 PM Pacific, sent to the armor thread). The sewn parts are one of the measured costumes (`knight` in
`cloth/costume_gate.py`): gambeson, mail hauberk, front panel, belt, a long cloak with a ragged hem, and a scarf at the neck.

## What changed on the way
- **The fitting body.** Four things stopped the solver when the arms came down, each cured in `solvers/skin_folds.py`: skin closing on the sleeve in the
  armpit (drawn back), skin that could not give (held by springs there), cloth caught between
  fingers and thigh (hands meet cloth as mittens; the skin hidden under base clothes is left out), and the body cutting through itself on the way (held there).
- **Skin that gives.** The skin under a hem gives as one with the hem's own thickness, a hip gives to a hand from any side, and how far skin gives changes
  by at most 5 mm a frame: a 23 mm jump in the armpit stopped the solver.
- **The drawn skin gives way too** (`cloth/tuck.py`). The solver's soft body let the cloth in, but the body drawn over it did not: skin showed through the tunic at
  the armpits and under the hands (228 cm2 seen from an average side). Skin the outfit covers is now drawn just beneath the cloth, at most 4 cm back: 3 cm2 left,
  deep in the creases. So the check below is what one sees, not the depth in a crease, where cloth and skin still mix.
- **One garment at a time.** The first run of nine costumes refused every layered outfit: sewn all at once, shirt, trousers and sleeves start through each other.
  Fit Outfit now sews from the skin out, each garment over the ones that already hang. An outfit of several layers is therefore always fitted, never sewn in the shot.
- **A shot starts on the body its fit ended on.** The coat's shot was refused: 690 crossings, because its body had none of the give the cloth had pressed in. A fit keeps
  that give now (about 130 KB), and the shot's body goes over to its own within half a second. Limit for the first frame: 99 % of the cloth, since a free hem still swings.
- **Mail starts past its lock** where it is laid out over other clothes; there, and only there, the lock eases until the next stage of the fit.
- **Skin may pass skin.** The first step of a walk and a sit stopped the solver, because the body met itself on the way there. That is no fault of the cloth: the
  body's own crossings are let be now, and the cloth still stops at every bit of skin.
- **Cloth slides while the body moves.** Gripped by the skin, the shoulders stayed stretched after the arms came down (6.1 %). The skin is slippery (0.1) during
  the move and grips again after it: 4.1 %.
- **A new piece goes round what hangs.** The knight stopped at its belt, which was laid through the folds of the tabard. Belts are laid round the folds, other pieces move out
  until they cut through nothing.
- **Buttons that open.** Tried in the solver for the first time, a front held by its buttons froze the whole coat: a shut snap's two triangles collided with each other.
  And letting go rounded its strength to zero, which the solver refuses. Both cured, with a test that opens a coat.
- **Arm room.** The walk puts the right hand 7 cm through the hip, dressed or not. Cloth between the two had nowhere to go, and 60 cm2 of skin showed.
  Arms now swing out by what the clothes need, 13 to 16 degrees at most in the walk, set by the clothes and changeable (`character/clothed_arms.py`).
- **Interfacing.** The first coat's front stood up in a ridge that hid its buttons. Tailors stiffen that strip and the collar from inside; so do we now.
- **Pleats** rest folded in bending only. Their size is the flat cloth's: a fold that opens towards the hem had squeezed 160 triangles flat.
- **Old scenes and the numpy fallback** are not tested (Arc, 2026-12-25): "we dont need to test old scenes, and we need to stop testing the fallback".
- **Stopping a fitting** is a button in the app, not a command for agents: their calls wait in line behind the fitting.

## Out of scope
Plates and their joints ("Build plate armor for characters"), scales, fur trim, embroidery, tooled leather, pictures to patterns, tearing
("Build painted snow and pourable materials").

## Agreed with the armor thread
`Character.armor` is theirs. Layers from the skin out: base layer, shirt and hose, gambeson, mail, plates, then tabard and cloak. `cloth/worn.py worn()` gives the
clothes at rest for cutting plates clear of them; `armory.colliders(character, times)` gives plates for cloth to rest on. An outfit file keeps their "armor" key untouched.

## Checks
| Check | Limit |
| --- | --- |
| Seams shut after fitting, on a woman, a man, a child of 9 and an elder of 75 | widest gap under 12 mm, past the thickness of padded cloth |
| Cloth inside the body at rest | no point deeper than 5 mm |
| Covered skin that shows through the cloth, posed and through a walk and a sit | under 4 cm2 from an average side |
| Fabric stretch, 99th percentile | under 5 % (belt 10 %) |
| A shot starts dressed: first frame against the kept shape | 99 % of the cloth under 1 mm |
| Final render: stitches and thickness | pixels of the thread's colour appear; a cut edge is as wide as the fabric |
| Each new piece of step 5 | sews shut, saves, loads, goes on a second body |
| Mail rings at rest | each passes through its four neighbours, none cross |
| Mail sheet | gives more across than along; the slopes it opens by follow from the rings' own sizes, since we have no published measurement of 4-in-1 mail to compare with |

Pictures come from the real app. Under 18 the base layer stays on, as everywhere.

## Blender's settings for this area, and ours
From Blender 5.3.1 (`bpy`). Have, part or lack; the lacks are listed at the end with what happens to them.

| Blender (Cloth) | Here |
| --- | --- |
| Quality steps, Speed | have: quality settings; part: speed through the scene's time |
| Vertex Mass, Air Damping | have: weight per area of the fabric; air drag |
| Bending Model (Angular, Linear) | have the better one: true bending stiffness |
| Tension, Compression, Shear, Bending stiffness | part: stretch and bending, the latter by grain; one membrane stiffness for tension, compression and shear |
| Damping of each | part: one damping per fabric |
| Stiffness by vertex group, with maximum | part: by panel, not painted |
| Internal Springs | lack |
| Pressure (Pressure, Scale, group) | part: pressure per garment |
| Pressure: Custom Volume, Target Volume, Fluid Density | lack |
| Pin Group, Pin Stiffness | have: pins on points, edges and lines, with stiffness, release and path |
| Sew Cloth, Sewing Force Max | have: seams with stiffness; no upper force needed, seams close slowly |
| Shrink Factor, group | have per garment, both ways of the grain |
| Goal (Default, Min, Max, Stiffness, Damping) | part: springy pins |
| Internal and Collider Friction | part: by fabric and body |
| Object Collision: Enable, Quality, Distance, Friction, group | have; group through layers |
| Restitution, Impulse Clamping | not needed: contact never passes through |
| Self Collision: Distance, Friction, group | have: always on, contact offset |
| Voxel Cell Size, Target Density and Strength | lack |
| Gravity, Effector Weights | have gravity, forces with on and off per object |
| Rest Shape Key, Dynamic Base Mesh | have: the pattern is the rest shape |

| Blender (thickness, fitting) | Here |
| --- | --- |
| Solidify: Thickness, Offset, Fill Rim | this build: the same three on a garment |
| Solidify: Even Thickness, Clamp | this build: always on |
| Solidify: Material Offset, Crease, groups | lack for cloth |
| Shrinkwrap, Surface Deform | not needed: the clothes are simulated on the body |

What happens to the lacks: they are gaps against Blender and stay open after this build. None is needed to fit or play a costume.
- **Internal Springs, Pressure by Custom Volume and Fluid Density** hold up closed, blown-up shapes (cushions, balloons). A garment's pressure covers puffed sleeves.
- **Separate tension, compression and shear stiffness, painted stiffness**: the solver takes one stiffness per fabric; the grain and the panels cover woven cloth.
- **Voxel Cell Size, Target Density and Strength** belong to Blender's grid method for self collision, which this solver replaces with true contact.
- **Solidify's Material Offset, Crease and groups** for cloth: linings of another colour come closest to being wanted, so that is the first to add.

## Results
Measured with `python -m orrunfx.cloth.costume_gate` and the ZOZO solver on GitHub's free machines (processor only; 25 minutes for the coat, 50 to 90 for
layered outfits, 4 hours for the knight), 2026-12-27. Stretch is the 99th percentile of the worst piece, once posed; the limits are in "Checks". No covered skin shows in any of them (at most 0.3 cm2).

| Costume | On | Widest seam | Stretch | State |
| --- | --- | --- | --- | --- |
| Shirt and trousers | woman | 3.2 mm | 4.3 % | good |
| Wool coat | man | 1.7 mm | 4.6 % | good |
| Quilted coat, mail hauberk, belt and coif | woman | 8.0 mm in the quilt | 4.8 % | good |
| Wool coat | woman | 2.4 mm | 4.5 % | good |
| Shirt, quilted coat and trousers | woman | 7.3 mm in the quilt | 5.8 % (the shirt) | closed, nothing caught; a little over the stretch limit |
| Shirt, quilted coat, belt and wool coat | woman | 7.1 mm in the quilt | 5.6 % (the shirt) | the same; the wool coat reached 5.5 % at rest |
| Shirt, quilted coat, belt and wool coat | man | 7.5 mm in the quilt | 6.2 % (the wool coat) | the same, and 22 cm of room at the coat's chest (at most 20) |
| Shirt, quilted coat, belt and wool coat | child | 7.3 mm in the quilt | 6.8 % (the wool coat) | closed, nothing caught; over the stretch limit |
| Knight: trousers, quilted coat, mail haubergeon, tabard, belt, torn cloak, scarf | man | 8.0 mm in the quilt | 5.1 % (the quilted coat) | closed, nothing caught; 14 cm of room at the quilted coat's chest (at most 13), 12 at the thigh. Sewn one commit before the last cut change |

Not measured with these cuts and this solver: the layers on the elder. The walk and the sit were checked on the first cuts only. Cutting the wool coat 2 cm wider again over quilting made it worse (6.1 % at rest).
What still pulls there is the back of the neckline and the armholes' front edges; a taped neckline is the next thing to try.

**The first knight was rejected** (2026-12-26). Arc: "It's all bunched up. It looks like a little kid full of like 10 layers of clothes that
don't fit them." Every number then checked had passed and the clothes were still far too big: the mail sleeve 58 cm round a 20 cm arm, the quilted
coat 104 cm round a 72 cm waist, the trousers 73 cm round a 44 cm thigh. The pieces have been drafted from the body since (docs/CLOTH.md, "How close
clothes are cut") and `cloth/room.py` fails clothes that are too big. **The recut knight in his plates was approved** 2026-12-27: "He looks good".
A costume is only done when its picture is close to its reference too.
Two causes beside the cut: each layer started as a ring wide enough for the arms, 34 cm from the body's middle, so mail stood open at the sides and the
coat's hem was left outside it (now it starts round the trunk, `Profile.trunk`); and tops were cut longer than from shoulder to waist, which
lay in rolls round the waist (`Frame.over_shoulder`).

Found on the way:
- **Sleeves** stood 6 to 8 cm open: a cuff cut narrower than the arm it starts on can't be pulled over it. Cuffs are now cut to the arm and the sleeve starts pushed up it.
- **A garment laid over a draped one** could start nearer to itself than it is thick (two sides of an armpit pushed out into each other), which no solver starts from.
  Every start is now checked point over face and edge over edge, and parted.
- **Skin through a scarf or hood** at the jaw was made by the drawing itself: skin that gives way to cloth beneath it took a scarf under the jaw for cloth in the cheek and pulled the
  cheek 4 cm in, out through the scarf. Skin now gives way only to cloth that lies over it: on the knight 7.9 cm2 went to 0.
- **A cloak thrown back** slid to the floor: with no cloth in front, nothing held its neckband until it was sewn shut. The band is now drawn round the neck and pinned there lightly.
  Over three layers of collar it then stood 14 cm open at its clasp: it started level beside the face, was drawn in through the jaw and caught there, and it was cut for a bare
  neck. It is now longer by each layer's thickness, starts with its ends tipped down, passes below the chin and lies along the collars (1.5 mm on the man, 0.6 % stretch).
- **A belt laid lower** left its buckle behind, and the solver refused to start. The buckle now moves with it.
- **A loose sleeve hung out through the open seam** of the quilted sleeve going on over it and was sewn in outside, though the seam measured closed. A sleeve over another now
  starts all but closed round it, wider than cut, and draws in. The gate counts edges of one garment that pass through another's sewn seams: 36 on the child before, none after.
- **Chance**: the solver never runs quite the same twice. The elder's shirt was left 58 mm open at a cuff once and closed to 1.9 mm the next time. A piece left more than
  2 cm open is now sewn once more, slower, and the better of the two is kept (`worn.fit`).
- Wide trousers stood through the quilted coat's open side seams and were sewn in outside it, which is what stretched them 7 %. A top now
  starts all but closed round what is under it, and where a trouser fold stands into a sleeve the sleeve is drawn in to its arm
  (`lay_over`, `cores`): pushed away from the body it only went deeper onto the fold. Sewn on the woman: nothing caught, stretch
  4.3 % in the coat and 3.5 % in the trousers (limit 5).
- **A scarf** left to fall by itself stood on the shoulders as a smooth cone and caught on the chin. Its upper edge is now drawn down round the neck, so the cloth between folds.
