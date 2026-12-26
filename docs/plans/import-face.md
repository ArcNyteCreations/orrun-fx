# Imported characters that blink, look and talk

Arc, 2026-12-24 6:27 PM Pacific: "Yes if you think thats the right step here, we put a new shape onto the regular cc4 body in CC4, lets
make it work seamlessly". Today `import_body` leaves a file's face shapes behind, so every face command refuses an imported body.

## Goal
Import Body on an FBX that has face shapes gives a character on which `character_say`, `character_look_at`, blinks,
expressions and `face_*` work as they do on a person from `new_person`, with no extra step.

## Method
1. **Read**: the Rust FBX reader (ufbx) also hands over every blend shape channel at full weight (name, points, offsets).
2. **Match**: names are compared without case, separators, `Left`/`L` spelling and CC's `A14_` numbers. Each of our 52 ARKit
   shapes has a short list of what may stand for it: itself (CC4's Traditional profile, Blender, VRM and most capture rigs),
   then CC4's Standard, Extended and HD profiles, where some are the sum of two or four parts.
3. **Every part of the body together**: shapes of the same name on skin, brows, tear line, eye shadow shell and tongue move together.
4. **Jaw**: CC4 opens the jaw with a bone (30 degrees, 35 in the Traditional profile) and lets the shape only correct the skin. The
   bone's part is added to each mesh whose own shape does not already hold it (CC4's "Mouth Open as Morph" export does).
   Teeth and tongue get theirs from the bone alone.
5. **Eyes**: the balls are the points that follow the file's eye bones; our eye channels turn them and keep the lids outside.
6. **Sizes in the bones**: CC4 keeps part of a figure's proportions as scales on its bones. A body whose bones carry sizes is brought in
   with them, in the pose it was bound in, and the shapes go through the same bones. Without this Kestrel comes in 1.797 m tall, not 1.703 m.
7. `face.npz` is written beside the package, the file `new_person` writes, so no scene format change.

## Blender's settings for the area
FBX import in Blender: "Import Custom Normals", bones, animation, scale, axes, and shape keys (always). We had all but shape keys;
this adds them for bodies. Shape keys as sliders on any imported mesh: not here (see Out).

## Out
Shapes from glTF and USD files; shapes on objects that are not characters; CC4's extra shapes with no ARKit twin (nostrils, ears,
speech shapes: our lip sync drives the 52). Moving wrinkle maps came later: `wrinkle-maps.md`.

## Acceptance (free body with shapes, exported to FBX by the test itself)
- F1 All 52 found for each of CC4's four profiles, by name; a missing one is named in the import's report.
- F2 The points that come out for a shape at 1 equal the file's own posed points within 0.1 mm, bone sizes included.
- F3 `character_say`, `character_look_at`, blink and expression run on the imported body and move it.
- F4 A file without shapes imports as before, and OBJ, USD and glTF bodies are unchanged.
- F5 On Kestrel (Obelisk only): lids meet at a full blink, lower teeth and tongue follow the jaw, eyes stay in their sockets; numbers
  first, then the quick preview clip for Arc.
- F6 Speech fits the head: the opening between the lips follows the voice's own face within 1 mm on every head, whatever the size of
  its shapes, and the lips meet on m, b and p (`audio/voice/mouth.py`, `FaceTrack.worn`). A weight of 0.6 is a different distance on
  each head, and the voice's face also rests in a slight frown; worn as they were, those made Kestrel look tense (2026-12-24).
