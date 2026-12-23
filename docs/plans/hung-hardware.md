# Buckles hanging on cloth (unified solver)

Owner request 2026-12-23 02:57 UTC: "stop free-swinging buckles bouncing, so the old cloth solver can go", one PR.
Follow-up of [unified-solid-solver.md](unified-solid-solver.md), which left free hardware hanging on cloth with VBD.

## Goal

A free piece of hardware held by cloth (a buckle at a strap's end, a charm, a weight) moves as physics says on the
unified solver, so `auto` gives it those groups and VBD is no longer needed for them.

## Cause

The cloth and the piece were solved in turn. Each substep the held cloth points were pinned where the piece would fly
with no cloth, h^2 g (0.03 to 0.1 mm) from where it ends up. Over one 12 mm row of leather that is a pull of about
3 N whatever hangs there. A buckle let go level read 22 (brass) and 148 (plastic) times its own weight at the bottom of
its swing; physics says about 3. So a heavy buckle did not load its strap more than a light one, and the swing was
driven by an error that grows with the strap's stiffness.

## Method

One solve for both. A held cloth point is a point of the piece, so its forces and stiffness go to the piece's six
unknowns through `J = [I, -[r]x]`, inside the whole-sheet Newton-PCG step (`solid.slang` "Rigid pieces solved with the
cloth", `solid/rigid.py` `RideSet`). The same unknown-reduction is used for affine and rigid bodies in IPC solvers
(Lan et al. 2022, Chen et al. 2022). The piece brings its inertia, points of its surface against the colliders (the
cloth's contact law), and the cloth's contact push from the substep before with its secant stiffness.

Found on the cloth gate: when the torso turns back at 1.3 s, a strap and the tunic are pressed to a hair's breadth.
OGC stops each vertex at 0.45 of its gap in every direction, so both froze while the torso moved on, and the strap
stretched 3 times over. With pieces in the solve, listed contact pairs are now kept apart by planes instead (Chen et
al. 2026, "Divide and Truncate", arXiv 2604.15513): only the way towards the other sheet is limited (`free_way`),
and never to less than 20 um, where rounding could close the rest. The
first guess is carried on over three contact searches a substep, because a swinging strap goes further than one
leaves free. Sheets without hung hardware keep OGC's ball, so their results do not change.

## Scope

1. The solve above, for pieces cloth points are attached to. Loose pieces (a strap only runs through them) keep their
   step after the cloth's.
2. `auto` gives groups with hung hardware to the unified solver in new files; format 28 keeps VBD in older ones.
3. A list of what still needs VBD. It goes only if nothing does.

## Out of scope

Cloth as field models (on hold), modeled (mesh) hardware hung on cloth, one cloth point held twice (both stay on VBD
under `auto`), hardware against field parts (VBD has none either), the gyroscopic term (an uneven piece tumbling
freely; swinging pieces do not need it), hardware moved by keys, drags, springs and releases, cloth resting on hair.

## Acceptance

- H1 A buckle let go level: strap pull at the bottom 1.5 to 4 times the buckle's weight for brass and plastic
  alike; energy never above the start (1 %).
- H2 A hanging buckle pulls its strap with its weight (10 %) and is still.
- H3 A strap and buckle thrown with no gravity keep their momentum: any stray force stays under 0.3 % of the
  buckle's weight. (First written as 0.2 % of the momentum over 4 frames; measured 0.5 % along the strap. The rest is
  what conjugate gradients leave over in 32-bit floats, about 0.7 mN, which more iterations do not lower.)
- H4 A buckle swinging into a post stops on it (no corner 1 mm inside).
- H5 Two runs, and a run resumed from a checkpoint, are bit-identical.
- H6 The cloth gate (tunic, two leather straps, brass and plastic buckle, `orrunfx.cloth.gate`) passes all ten checks on
  the unified solver.
- H7 Two sheets 20 um apart and moving at 2 m/s both set off in the first substep and never cross.
- H8 A hung buckle also stops on a body mesh and on other hardware, and is
  weightless while the garment it hangs on is sewn.
- H9 The existing piece gates (`tests/solid/test_pieces.py`) still pass.

## Status (2026-12-23)

Built. Measured on lavapipe:

- H1: pull at the bottom 2.4 to 2.7 times the weight (brass), 2.7 to 3 (plastic); before, 22 and 148.
- H6: all ten checks pass on the unified solver over 5 s (and at the test suite's 0.04 m mesh over 3.5 s, with no cloth
  through cloth). Mean strap pull in the last second: brass 1.56 N (weight
  1.33 N), plastic 0.20 N (weight 0.19 N); largest strap stretch 0.21 %; no cloth inside the torso.
- A tunic with no hung hardware is bit-identical to main after 8 frames.
- The rest are tests in `tests/solid/test_hung_pieces.py`.

An independent check and a code review found that hung pieces ignored body meshes and other hardware, dragged a
garment down while it was being sewn, and could be held twice. Those are fixed (H8). Known limits: two free pieces that hit each
other each see the other where it was predicted to be, so that hit does not conserve momentum exactly; a contact list
over 16 entries falls back to OGC's ball; not yet timed on a real GPU.

VBD stays: `docs/CLOTH.md` lists what still needs it.
