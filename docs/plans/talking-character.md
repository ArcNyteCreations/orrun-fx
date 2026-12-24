# One short talking clip: a dressed girl stands, looks up and says a line

Arc, 2026-12-23 (picked "One short test clip" after the feature panel). One PR. The clip is the test; what it needs is
built as features any scene can use, driven by commands (and so by agents), with buttons once the UI rebuild is on main.

## Goal
From an empty scene, a handful of commands give a girl of about ten in ordinary clothes, with hair, who stands, looks up,
and says a typed line with matching mouth and sound, rendered to a video.

## Rules this feature keeps
- **Children are always dressed.** A person made under 18 has an opaque base layer (T-shirt and shorts) in place of the
  skin there. The body underneath is not in the package, no setting removes it, and clothes go over it.
- Child shapes are artist-made (MakeHuman's CC0 age targets). No scans or measurements of children: Anny's growth-chart
  calibration (`shape_calibration/girls.pth`, `boys.pth`) is not used. MakeHuman's breast, nipple and genital targets are not in our data.
- The voice is designed from a description. No recording of a person is copied.

## What was looked at, and the pick for each link
| Link | Pick | Licence | Why, and what was passed over |
| --- | --- | --- | --- |
| Body at an age | MakeHuman base mesh and macro targets, as shipped in NAVER's `anny` 0.6.2 wheel | CC0 | One mesh from 5 to 90 years, artist-made, with eyes, teeth, tongue and lashes. Our ANSUR bodies are adult soldiers; MHR's shapes have no age |
| Face shapes | MakeHuman `faceunits01`: the 52 ARKit shapes on that mesh | CC0 | Same points as the body, move teeth and tongue too. ICT-FaceKit (MIT) and MHR's 72 expressions would need a transfer |
| Lip sync | Audio2Face-3D v3.0 on ONNX Runtime, on the processor | NVIDIA Open Model License (commercial use allowed) | Moves the whole face, gives ARKit weights, open weights, needs no TensorRT this way. Rhubarb (MIT) has nine mouth shapes only; callable-lipsync (Apache-2.0) is tiny, but says itself its ARKit output keeps about three quarters of the motion |
| Voice | Qwen3-TTS 1.7B VoiceDesign (already a component) | Apache-2.0 | Makes a new voice from words; runs on a GPU or slowly on the processor |
| Motion | 100STYLE "Neutral" idle, one cut | CC BY 4.0 (credit Mason, Starke, Komura) | Real standing: weight shift and breath. Quaternius (CC0) clips are game-styled. The look up is made by our own look-at |
| Clothes | Our `dress` command on the character, cloth solver as is | ours | Already drafts tunics and trousers; needed: take a character by name, and fit a child |
| Hair | Styles laid out by our own code (`character/hairdo.py`), guides moved by our hair solver | ours | MakeHuman's hair is textured cards |
| Skin | The skin store the import look already bakes, coloured from traits | ours | Joins the skin-traits work when that lands |

## Scope
1. `new_person(name, age, sex, weight, ...)`: a posable character package with face, eyes, teeth, base layer.
2. Face channels `face:<ARKit name>` on a character, keyed like any channel; `face_expression`, `face_blink`, `look_at`.
3. `character_say(name, text or file, frame)`: voice, mouth, and the sound in the rendered video.
4. `character_hair(name, style, colour, settings)`: bob and short, with brows and lashes, moved by the hair solver.
5. Clothes: the built-in T-shirt and shorts, in any colour. Plain garments are drawn as cloth sheets,
   like simulated ones (baked as fields, a hem folded back on itself cracked). An outfit from the cloth solver on a character is **left for later**: the
   clip doesn't need it, and `dress` only takes imported bodies today.
6. `character_motion(name, clip)`: a small shelf with a standing idle.
7. The clip itself, from a script of these commands kept in `examples/`.

## Out of scope
The cast in full, a creature editor, walking and sitting clips, joining shots, room echo, scars and tattoos, UI layout
(the UI thread owns `main_window`, keymap and panels), a night sky.

## Blender's settings for this area, and ours
| Blender | Here |
| --- | --- |
| Shape keys: value, min/max, mute, keyframes | `face:` channels with the same curves, handles and layers as joints |
| Shape key vertex groups, relative keys, corrective drivers | not yet: shapes are fixed to the ARKit 52 |
| Damped Track / Track To on head and eyes: target, influence | `look_at`: target point or object, start, how much of it the head takes, hold, release |
| Sound strip: file, start, volume, mute | `character_say`: file or text, start, volume, mute |
| Hair curves: length, density, clump, curl, noise, profile | length, count, fringe, parting, wave, volume, pigment, seed. Less than Blender: no combing of these styles by hand; the groom nodes do that for Hair Objects, which don't ride a character yet |
| Cloth: material, pressure, collision | unchanged, `docs/CLOTH.md` |

## Acceptance
- **P1** ages 5, 8, 10, 14, 17, 30, 70: the rig places every main joint inside the body; elbow, knee and shoulder bends keep volume within 2 %.
- **P2** under 18, trunk and hips up to the neckline, and the upper half of upper arms and thighs, belong to the base layer, in the package itself; tested for each age and both sexes, and for asked-for removal.
- **P3** each of the 52 shapes moves its own region only; closed lids cover the eye (no eye point outside the lid); lips meet for M, B, P within 1.5 mm.
- **P4** lip sync: jaw opening follows the voice's loudness (correlation above 0.5 on the test line), and the mouth is within 40 ms of the sound.
- **P5** look-at: eyes land within 1 degree of the target, eyes lead the head, neck stays inside its limits.
- **P6** no skin shows through the shirt and shorts in the clip; hair stays out of the head and off the face.
- **P7** the video has a sound track whose line starts on the asked frame (within one frame).
- **P8** a fresh check against this file, and Arc's look at real app pictures, before merging.

## Measured (fresh check, Dec 24)
P1, P2, P3, P5 and P7 pass: 14 people, volume within 0.9 %, lips 0.05 mm apart on M and B, eyes within 0.5 degrees, the line on its frame.
P6 passes after two fixes (guides are kept off the posed neck; skin under a hem is tucked 1.5 mm in).
**P4 is not met:** jaw against loudness correlates 0.20 on the test line, not 0.5. The model gives this itself. The line is mostly
"oh", "wow" and "so", which are loud with rounded, nearly closed lips, and in the pause the mouth hangs open in wonder. The mouth runs about 50 ms
ahead of the sound. A longer, plainer line would say more about the model than this one does.
