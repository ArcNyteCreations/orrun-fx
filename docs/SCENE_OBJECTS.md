# Objects in the scene

Several shapes can be in a scene at once. Each is an **object**: it has a name, a look, eyes for the view and the render, and a place.
The commands are in `core/object_commands.py`, the records in `core/scene_objects.py`.

## What an object is

An object is the *end* of a chain of nodes. `graph["objects"][id]` keeps what differs from the defaults:

| Key | Meaning |
|---|---|
| `node` | The node that ends its chain. It moves along when an edit adds a step or a step is deleted |
| `label` | Its name. A second "Leg" becomes "Leg.001" |
| `view`, `render` | Whether it shows in the view and in renders |
| `look` | Material, colour, roughness and metal |
| `collides` | Its friction, when cloth, water, smoke and rigid bodies stop at it |

A simulated object (a rigid box, a garment) is one by itself. A scene without records shows its one displayed node, as before.
An object used by another one (the cutter of a hole) is a part of it: it is listed under it and not drawn alone.

## Commands

| Command | Does |
|---|---|
| `add_shape`, `duplicate_object`, `remove_object` | Add, copy, delete |
| `list_objects`, `rename_object`, `show_object`, `activate_object` | List, name, show, pick |
| `place_object`, `transform_object`, `object_place`, `key_object` | Put, move, read and key its place |
| `combine_objects` | Cut one shape with another, join them, or keep the overlap; the first keeps its name and place |
| `object_look`, `object_collides` | What it looks like, and what stops at it |

Built land has no place of its own: water, scatters and the view read it from its node, so it stays where it is.
