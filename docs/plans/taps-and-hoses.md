# Taps, hoses and drains for the full water (one PR)

Thread "Add taps and hoses to water", 2026-12-23. Arc: "Yes on the water work", "Intake and outtake". Built on main
after PR 649. This file is what the closing check is run against.

## Goal
Water can come in (a tap, a hose, a jet) and be taken out (a drain, a pump's suction) anywhere in the full water, from
any shape, and any shape can be the starting water. Nothing worse than Blender's inflow and outflow, and no domain box.

## Blender's settings for this area (manual, Physics > Fluid > Flow, liquid)
| Blender | Here |
| --- | --- |
| Behaviour: inflow, outflow, geometry | Water's Does: comes in, goes out, starts here |
| Any mesh as the source | Shape: box, ball, cylinder, or a field model (an imported mesh is one) |
| Use Flow, keyable | On, keyable |
| Initial velocity X, Y, Z | Velocity |
| Initial velocity Normal | Push out |
| Initial velocity Source | Takes on its motion |
| Surface emission | Grow |
| Is planar | Only at its skin |
| Sampling substeps | Not needed: water is added at every substep, at the shape's place then |
| Moving and parented sources | Keyframes, and Rides on a rigid or animated box |
| Texture, vertex group, smoke and fire settings | Not for liquids in Blender either, except texture and vertex group: **missing** |

More than Blender: a rate in litres a second, spread of the stream, suction at a rate.

## Design
- The Water node grows, no new node: `flow` gets `inflow` and `outflow` (a river keeps `spring`, `drain`, `rain`, `lake`),
  `shape` gets `cylinder` and `field`. New settings have defaults that change nothing in old files.
- `flip/taps.py` and its kernels work once a substep inside `FlipCore.run`, on the GPU's own particle list. New water goes
  into empty places (flag 2), so the count of places grows only when they run out.
- Inflow with a speed or a rate: particles leave the shape's skin where the flow points outward, each born at its own
  time inside the substep. The volume is exact to a particle. Inflow with neither: the shape is kept full.
- Outflow without a rate takes all that enters; with one, that volume and no more.
- Water pushed in below the surface pushes the rest away, and a drain draws the water round it.
- State that a resume needs is host numbers, saved in the checkpoint; buffers are made again.

## Out of scope
Rivers (their springs and drains are there already) and full water in one solver; time scale; guides; force objects on the
height map; texture and vertex group on a source.

## Acceptance (lavapipe)
- **T1** A tap at a set rate gives that volume within 1 % over a second, and its stream has the set speed within 5 %.
- **T2** Speed without a rate gives area x speed within 5 %. A shape kept full holds its volume within 10 %.
- **T3** A field model as starting water holds its volume within 5 %; a turned box the same as a straight one.
- **T4** A drain at a rate takes that volume within 1 %; one without takes everything that enters it.
- **T5** A tap and a drain at the same rate keep a tank's volume within 2 %. A jet under water raises the level by what it
  adds, within 5 %.
- **T6** Keyed off, nothing comes in. A tap riding a moving box pours where the box is, with its motion added.
- **T7** Resume in mid-pour is bit-identical. Scenes without taps give bit-identical results to main.
- **T8** A format 32 file opens; the command API, node contract, UI monkey, layering and ty checks pass.
- **T9** Real-app shots: a tap filling a basin, a hose swinging, a drain emptying a basin, water poured from a model.
