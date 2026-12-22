# Muscle, fat and skin sim

Status: started 2026-12-22 on the owner's go ("Build it, shoulder first"). One pull request. The arm test it builds on is
`flesh-arm-test.md`; the research is linked from the project's plan doc.

## Goal

A character with real muscle and bone shapes under its skin: muscles flex and keep their volume, fat and skin follow,
folds collide. The setup runs itself, and the result bakes. Look to match: HezFX and AdonisFX (paid, reference only).

## Scope, in order

1. **Shoulder test** (below). Stop and report if it fails.
2. Skin that slides over bone (the arm test's pinched crease and sharp elbow tip).
3. Tissue mesh and automatic fit of the real shapes inside an imported body. No hand-placed points.
4. Muscle flexing worked out from the motion.
5. FLESH bench: setup list, whole-body sliders, layers, test poses with Show and Fix, bake; code-mode commands.
6. Cloth pressure on flesh, and the breast tissue controls.

## Out of scope

Live full-body simulation, a trained playback model, face muscles, head, hands and feet (they keep normal posing),
animals.

## Rules

- The rest pose is the imported mesh, unchanged. The sim adds movement on top of normal posing.
- Default solver behaviour (cloth) stays bit-identical.
- Shapes are BodyParts3D 4.0 (CC BY 4.0), listed in components.toml if the app downloads them.

## Shoulder test

The left shoulder with half the chest and back, from the same atlas. Bones are moved by a rule: of a 150 degree raise, the
scapula turns 50 and the humerus 100 relative to it; the collarbone lifts with it. Two moves: sideways to 150 degrees,
forward to 120.

Pass marks (written before the first run):

| # | Check | Mark |
| --- | --- | --- |
| S1 | Stable | no NaN, at most 0.5 % of pieces inside out at any frame |
| S2 | Volume at full raise | whole piece within 2 %, each of the big muscles within 5 % |
| S3 | Skin does not pass through itself | at most 0.5 % of skin triangles cross another |
| S4 | Skin stretch | 99 % of skin triangles under 2x their rest area |
| S5 | Speed on the RTX 4080 at 8 mm | at most 2 s a frame |
| S6 | Look | armpit opens without a web or a hole; owner's eye |

### First detailed run (2026-12-22, RTX 4080, run 51091265602, 8 mm, 113,487 live tets)

| # | Side raise 150 | Forward raise 120 | Verdict |
| --- | --- | --- | --- |
| S1 | 0.16 % inside out at worst | 0.14 % | pass |
| S2 | whole -0.75 %; subscapularis -11.6 %, the rest within 5 % | whole -0.75 %; subscapularis -7.5 %, coracobrachialis -6.9 %, front deltoid -5.5 % | whole passes, muscles miss |
| S3 | 0.78 % | 0.70 % | miss |
| S4 | 2.00x | 1.70x | side raise right at the limit |
| S5 | 1.0 s a frame | 1.0 s | pass |
| S6 | armpit opens, no web, no hole | same | owner's eye |

Changed on the way: tissue held by two bones is left out (joint space; it was crushed between them), the two walls of the
armpit count as far apart for contact, the shoulder blade turns in its own plane (the first rule drove its tip into the
ribs in a forward raise), no inner sliding cut reaches the armpit skin, skin 200 N/m, contact 4000 N/m. Skin bending
stiffness up to 0.01 N m made no difference and was dropped. Skin crosses itself in the sharp fold on top of the shoulder.
