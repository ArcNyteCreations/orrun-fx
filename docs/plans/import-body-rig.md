# Characters: pose imported bodies with our rig (import-base phase 2)

Owner go 2026-12-21 20:24 UTC. Builds on PR 594 (`orrunfx.skeleton`, `attach_to_body`). One PR.

## Goal
Take any finished humanoid mesh (A-pose or T-pose, own topology, no skeleton) and get our skeleton, joint limits,
bones and muscles placed **from that body's own shape**, with skin weights good enough to bend elbow, knee and
shoulder and close the fist. The imported mesh is never changed: the wrapped template below is only a measuring tool.

## Method (published pieces, reimplemented in numpy/scipy; no new download)
1. **Template**: MHR LOD 1 (Meta, Apache-2.0; 18,439 points, 45 identity shapes, artist skin weights), a small cut
   kept in the repo.
2. **Landmarks from the target itself**: the five surface tips farthest from the pelvis along the skin (head, hands,
   feet), then five fingertips per hand the same way from the wrist. They choose the starting pose, so a T-pose and
   a different finger spread do not swap fingers.
3. **Articulated fit**: Gauss-Newton on identity, joint angles (fingers bend about their own axes) and segment
   lengths, nearest surface both ways with matching normals.
4. **Surface registration** of that fitted template onto the target (non-rigid ICP, Amberg et al. 2007), kept in
   memory only.
5. **Joints**: each joint moves with the ring of skin around it (weighted similarity fit of the ring), position and
   direction, then bone directions aligned to the child joint (idea of SOMA-X's skeleton transfer, NVIDIA 2026).
   Turning the joint frames matters: with positions only, a T-pose import would bend its elbow about the A-pose axis.
6. **Weights**: closest point on the registered template with distance and normal tests, unmatched points filled by
   weight inpainting (Abdrashitov et al., SIGGRAPH Asia 2023), at most 8 joints per point. Weights are then spread
   over the skin by 20 mm in the armpit and groin folds and by 3 mm at the finger webs, where copied weights jump.
7. **Bones** are scaled as a whole per joint to the measured body, so they keep their real shape. Trunk bones shrink
   together (at most 15 %) when a rib cage would poke through a slim chest.

Not chosen: learned riggers (SkinTokens, UniRig). SkinTokens needs 14 GB of GPU memory, its page does not state a
weight-file licence, and it reports no finger accuracy.

## Scope
- Fit library in `splatchar`; `skeleton.attach_to_body` takes joint frames as well as positions and shifts each
  joint's limits to the body's own rest pose.
- A command that turns a mesh file into a posable character package, so it works in the app and for agents.
- Body-part files with separate eyes, teeth and lashes: small pieces follow the skin they sit in.

## Out of scope
Changing the imported geometry in any way, region grafts, finger look work, reshaping sliders, pose correctives,
renders in film mode, face rig, clothes and hair.

## Acceptance (automated; every number against a reference)
Test bodies in CI: MHR posed by its own rig (true joints known) and MakeHuman bodies via Anny (CC0; different
topology, artist skeleton and weights). Licensed bodies: private run on Obelisk only.
- **B1** imported rest points byte-identical, before and after.
- **B2** joints: MHR posed/resized cases, median error <= 5 mm and fingers <= 3 mm against the true joints. On the
  MakeHuman bodies every main and finger joint lies inside the skin.
- **B3** elbow 90, knee 60, shoulder 90, fist: volume change < 2 % of the body **and** no tears: largest edge
  stretch no worse than 1.25x what the same body does with artist weights, and under 3.
- **B4** no finger moves its neighbour: bending one finger moves skin of the others by < 1 mm.
- **B5** T-pose import: elbow and finger bend directions within 10 deg of the true ones, limits shifted to match.
- **B6** beats the old copy (4 nearest points) on the same bodies.
- **B7** deterministic; bad input (hand closed or fused, not a person) is reported, not silently rigged.
- **B8** fresh-subagent check against this file, reported in the PR.

## Results (2026-12-21, CPU, 10-25 s per body)
| Gate | Result |
| --- | --- |
| B2 joints, 16 MHR bodies (8 shapes, A and T pose) | fingers: median 0.5-1.0 mm, worst 3.8 mm; any joint: worst 11 mm (head end) |
| B3 volume, all poses | within 0.8 % |
| B3 largest stretch, 13-18 k-point bodies | elbow 1.6, knee 1.4, shoulder 2.5, fist 2.5 (artist weights: 1.9, 1.8, 3.4, 2.9) |
| B3 fist on a 220 k-point body cut into four parts | 2.7 (artist weights on the same mesh: 3.3) |
| B6 old copy of 4 nearest points | fist 45, shoulder 6 |
| Bones under the skin at rest | 97-99 % of bone points (our own body, same test, muscles included: 98.7 %) |
| Same poses through the app's own joint limits | elbow, knee, shoulder exact; fist within 4.4 mm (finger bones touch) |
| Licensed CC4 body, run privately on Obelisk, numbers only (before the review fixes) | elbow 1.6, knee 1.3, shoulder 1.7, fist 2.5; volume within 0.5 %; hands fit to 0.4 mm |

What the review changed: a closed fist, a missing head, leg or foot are refused by name (they fitted well over the body
as a whole); every visible mesh of a USD file is read; glTF up axis, inside-out triangles and stray points are handled.
The finger muscles of our anatomical body are too short to let a straight wrist make a fist, so the app stopped the
fingers 70 mm short; `free_fists` corrects that for imported bodies. **The stock body still has it** (its shipped
behaviour is not changed here).

Limits of this evidence: the MHR bodies come from the same template that does the measuring, so B2 shows the fit is
exact, not that real people's joints are found to a millimetre. MakeHuman is the independent case, and has no agreed
true joints (ours sit 23-41 mm from its artist's at hip, knee, shoulder and elbow); there we test that joints lie inside the skin and that posing matches its artist weights.

Not carried over yet: texture coordinates and materials of the imported file. The command brings in shape only.
