# Feathers

Tools for feathers of any kind: a coat on a body, a wing that folds, a crest, a costume. They are nodes on top of the hair system
([HAIR.md](HAIR.md)), so roots, the groom brushes, the curve nodes and wind work on feathers as they do on hair. There is no ready bird.

## Quick start

- **Add > Feathers > On the Picked Shape** covers the picked shape. It gets as many feathers as it takes to hide it (at most 1,500; more with
  Count on its Hair Roots) and they become a part of the shape, so they move with it.
- **Add > Feathers > Wing** makes a wing. Key **Fold** on its Main Feathers node to open and close it. **Wing for the Other Side** makes its pair.
- To paint where a type grows: pick the **Feather Paint** node, write the type's name in **Type**, and drag on the skin with the Groom tool. Ctrl (or
  the type `none`) clears feathers away.

Commands: `add_feathers`, `add_wing`, and `groom_stroke` on a Feather Paint node.

## The nodes

| Node | What it does |
|---|---|
| Feather Shape | One type of feather, from numbers or from curves you draw: the shaft and an edge on each side, two edges, or one closed outline. Short lines from the shaft outwards show how the barbs run |
| Trace Feather | One type of feather from a picture of a real one: outline, shaft and colours |
| Curves from Splines | Turns what you draw in Curve mode (Field Splines) into curves for Feather Shape and Main Feathers |
| Feather Types | Gives each feather on a body its type: by chance, as a blend, or by row |
| Feather Paint | Strokes that say where each type grows |
| Main Feathers | The few feathers that shape a wing, set along an arm |
| Feathers Between | All the others of the wing, worked out from the main ones, with rows of shorter feathers over the roots |
| Follow Main Feathers | Carries any feathers along with a few main ones that are keyed, posed or simulated |
| Feather Layering | Pushes overlapping feathers apart so that none cuts through another |
| Feather Strands | Makes the barbs. Wire it last |

A usual chain: Hair Roots > Groom Fibres (Feather) > Feather Types > Feather Layering > Feather Strands. For a wing: Main Feathers > Feathers Between >
Feather Types (by layer, Keep length on) > Feather Layering > Feather Strands. Wind (Fibre Solver) goes before Feather Layering.

## Drawing and tracing

- Draw flat, in any plane. The size is kept unless Length says otherwise. The quill is where the shaft sticks out of the vane.
- A picture for Trace Feather holds **one** feather on a plain backdrop, or cut out. Crop a picture of several. Turn *Leave out shadow* off for a grey
  feather on white, and *Turn round* on if the quill comes out at the wrong end.

## Where each type grows

Each type's name matters. In this order, later wins:

1. **Amounts**: `1, 1, 2` in the order the types are wired, or `flight 2, covert 1`.
2. **A map on the skin**: any number (0 to 1) on the points of the mesh in *Skin*, with the name of a type, says where that type may grow. Painted areas,
   noise and Attribute Wrangle all make those. Where every type is 0, nothing grows.
3. **Strokes** from Feather Paint. With *Only where painted*, feathers no stroke has reached are left out.

## Which feather lies on top

Feather Layering lays a feather that starts further up on those below it, as roof tiles lie, and of two side by side the one *Side* says. A number `order`
on the feathers overrides that, and `layer` comes before both (Feathers Between writes them). For feathers that move, wire them as they were before moving into
*Rest*: the order then never changes from frame to frame.

Roots and lengths stay. Where a coat runs together from all sides (the lowest point of a ball), feathers lie in a heap that no order makes flat. Those are left
partly in each other, nothing is laid on them, and `crowded` on them says how deep (m). Comb the flow so that they run past each other, or thin them there with Feather Paint.

## View and final render

The view makes a share of the barbs (*Shown in view*, 0.2), each wider so that nothing shows through. The final render makes all of them. *Make* gives curves for
other programs, or one plain sheet for each feather. The Solid view shows one mean colour; Rendered and the final show the real ones. The material is a Principled BSDF with
light coming through; a look or material nodes after Feather Strands replace it.

Up close each barb is a thin stem with a comb of side fibres (barbules), and there is air between them where they have let go of each other. *Gaps* says how
worn a feather is: at 0 the vane is closed and its rim clean, 0.5 is a worn feather, above 1 it is ragged. *Barbules per mm* says how fine the comb is. The gaps
let light and shadow through in renders; the quick views draw barbs whole.

## Limits

- Feather Layering takes about 9 s for 1,300 dense feathers on a ball and under a second for a wing of 71 (4 processor cores), and runs again after each
  painted stroke. Bypass it while you paint a big coat.
- A final frame may hold 60 million barb points (about 25,000 body feathers). Past that the node says so.
- Feathers on a field shape grow on a mesh of it, and that mesh is what is drawn with them.
