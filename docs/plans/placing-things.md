# Placing things: drop and settle, reference pictures, hanging cables

Build 6 of the gap overview (2026-12-25). One piece of work, no pull request of its own (Arc: commits, not PRs). Command API 1.37; the scene
format does not change (new nodes only).

## Goal
- **Drop and settle**: pile apples in a crate or scatter tools on a bench, with nothing floating or overlapping, in one step.
- **Reference pictures**: put a front and a side picture in the scene in one step and model against them.
- **Hanging cables**: ropes, cables and chains between two points with the sag you want, with lanterns, flags or any object hung along them.

## Method
1. **Settle** (`rigid/settle.py`, command `settle_objects`): picked objects fall under gravity with the rigid solver we have
   (`rigid/core.py`) until they lie still, and are left there as ordinary objects with an ordinary transform. An object that bulges inward
   is several convex solids held together. Everything else that shows, the ground included, stays put and is fallen on. `drop_copies` first
   makes copies of an object above a place, each turned at random (Count, Spread, Random Size, Seed), then settles them. One undo step.
2. **Reference pictures** (node `reference_picture`, command `add_reference_pictures`): an object like an Empty, drawn in the view as a
   picture and never in a render. Picked, moved, hidden, attached and grouped as every object is.
3. **Cables** (nodes `hanging_cable` and `hang_along`, commands `hang_cable`, `hang_on_cable`): the exact catenary of the wanted sag or
   length, as rope, cable or chain. An end can be on any object, and follows it through the parenting we have. Wind leans and swings it.

## Blender's settings for the area
| Blender | Here |
|---|---|
| Image empty: Size, Offset X/Y, Depth, Side, Show In (Only Axis Aligned), Opacity | the same, same names |
| Image empty: Show In Orthographic, Perspective | not yet: the view has no orthographic mode, so the two switches would do nothing. They come with it |
| Image empty: image sequence and movie (Frames, Start, Offset, Cyclic) | the same |
| Add > Image > Reference, Background | the same two; Mesh Plane is Out |
| Rigid body: Mass, Friction, Bounciness, Damping Translation and Rotation | the same, for all that fall together (mass from Density) |
| Rigid body: Shape (Convex Hull, Mesh, Compound Parent) | Convex Hull, or Compound (the shape itself in parts) |
| Rigid world: Substeps Per Frame, Solver Iterations, Speed | the first two; Speed changes nothing in a pose at rest |
| Rigid body: Collections, Type, Margin | what falls and what is fallen on are the picked and the shown objects; no margin is needed |
| Bake to Keyframes, Apply Transformation | Apply is what settling does; keys with "Bake to Keyframes" |
| Curve: Bevel depth and resolution, Resolution U | Thickness, Sides, Points |

## Out
Cables that are simulated or drape over things (a sagging cable at rest and in wind is exact enough for dressing a set); a picture as a
rendered plane; settling cloth, liquid or characters; settling copies inside a Scatter node (make them objects first).

## Acceptance
- S1 Twelve apples over an open crate: all inside it, still, no apple floats (each touches something within 2 mm) and none overlaps by more than 2 mm.
- S2 An object that bulges inward (a tilted chair) comes to rest on its legs or side; its shape does not change by a hair.
- S3 Objects on a slope or terrain, on a mesh and on another field shape rest on the real surface, within 1 % of the object's size.
- S5 A believable pile and a cluttered bench are each made in a few steps from Library models (Arc on the gap overview, 2026-12-25: real settling,
  "makes making a realistic clutter much easier"): `drop_copies` into a crate, `settle_objects` on a table.
- S4 One undo brings everything back; a keyed, attached or land object is refused or handled with a plain reason.
- R1 Front and side pictures stand at right angles, the same height, on the ground, after one command, and turn up in no render.
- R2 Every setting in the table changes the view as Blender does (which side, which view, in front or behind).
- C1 The curve equals the catenary's formula within 0.1 mm; the sag or length asked for is what comes out; ends meet their points.
- C2 A chain's links are the size asked for, turned a quarter each, and touch but do not cross.
- C3 An end on an object follows it when it moves or is keyed; hung things hang straight down, evenly spaced.
- U1 Each tool is in the app's menus, in Blender's words, tested by the UI monkey and `ui_lint`; pictures from the real app.
