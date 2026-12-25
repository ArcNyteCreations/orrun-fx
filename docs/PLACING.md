# Placing things: piles, reference pictures, cables

Plan, with every Blender setting for this beside ours: [plans/placing-things.md](plans/placing-things.md).

## Drop and settle

Pick what should fall (Shift+click for more) and use **Object > Drop and Settle**. The things fall from where they are, knock into each other
and everything else that shows, and stay where they come to rest as ordinary objects. Nothing floats and nothing overlaps. What starts inside
something is raised out of it first. One undo brings everything back.

**Object > Drop Copies** makes a pile: pick what to copy, then Shift+click what it falls onto (a crate, a bench, the land). The copies are
objects of their own in one group, so any of them can still be moved, or dropped again after a change.

| Setting | What it does |
| --- | --- |
| Count, Seed | How many copies fall, and which pile comes out |
| Spread | The radius they are dropped within; 0 is what fits |
| Random Size | 0.2 makes each up to a fifth smaller or larger |
| Bake to Keyframes | Keeps the fall itself as keys from the current frame on |
| Shape | compound collides with a thing's own hollows; convex hull is faster and right for round, full things |
| Friction, Bounciness, Density, Damping, Substeps, Iterations | As in Blender's Rigid Body settings, for all that falls together |
| At Most | Ends a fall that does not come to rest; dropping again goes on from there |

A cluttered bench in three steps: put the tools roughly over it, pick them, Drop and Settle. For a fuller one, Drop Copies of small things
onto the bench afterwards; they land on and between the tools.

What a simulation moves, the land, lamps and cameras can't be dropped. Up to 400 things fall at once. A dozen pieces of
fruit into a basket take about half a minute on a plain processor.

## Reference pictures

- **Add > Image > Front and Side**: pick the pictures together. Names with front, side, left, right, back or top in them find their place
  by themselves. Set how tall what they show really is, and they stand round the middle, all the same height, each turned to its view.
- **Add > Image > Reference**: one picture, turned to the view you have now. **Background** is the same, kept behind everything.
- Dragging a picture or a video from a folder into the view adds it as a reference.

They are objects: move, turn, scale, hide, attach and group them as any other, and switch off Selectable once they stand right. No render shows them.
The sidebar has Blender's settings: Size, Offset, Depth (default, front, back), Side, Only Axis Aligned, Opacity, and for a numbered
sequence (`walk_####.png`) or a video Frames, Start Frame, Offset and Cyclic.

## Ropes, cables and chains

**Add > Cable** hangs a rope, a cable or a chain between the two picked objects, and it follows them. With one picked, it starts there; with none,
it hangs in front of the view. Each end that is held has an empty on its object, which can be moved by itself. The curve is the one a real cable hangs in: set
Sag or Length on its node, and Thickness, link size and Wind.

**Object > Hang on Cable** hangs things along a picked cable: the objects picked with it, in turn, or ready-made bulbs, flags or cloths. They hang
straight down, keep even distances, and move with the cable. A change to the object that hangs there shows on all.

A cable does not drape over things: it hangs free between its ends.

## In scripts

`settle_objects`, `drop_copies`, `add_reference_pictures`, `hang_cable` and `hang_on_cable`; each is one undo step.
