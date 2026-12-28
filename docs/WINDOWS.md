# Windows in the scene

Glowing game windows that stand in the 3D scene: status, level up, skills, quests, items, warnings, a question with buttons, a machine's screen. They are
sheets of light, so they light what is near and show in the Lit view, the Rendered view and final renders. (For the app on
Microsoft Windows see [WINDOWS_APP.md](WINDOWS_APP.md).)

**Add > Windows** adds one, in one of six looks: modern, system, fantasy, sci-fi, amber, warning. It is a subnet of ordinary nodes with the
settings you need most on it. The Lens lists what is in the window, with buttons to add a part, move one up or down, or take one out.

```python
w = create_window(kind="status", look="fantasy", title="Status", position=[0, 0, 1.4], size=1.0, faces=[0, -1, 0])
w["params"]                                                    # setting -> the node.param behind it
set_node_param(name=w["nodes"]["who"], param="rows", value="Name | Sam\\nLevel | 3")
bar = add_to_window(window=w["net"], part="bar", params={"label": "Stamina", "value": 60}, at=2)
move_in_window(node=bar["node"], to=0)
take_from_window(node=bar["node"])
list_windows()                                                 # the kinds, looks and parts
```

`add_to_window(window=stats, part="list")` with the node of **Columns** puts a part beside the others in them. A window without a
position goes beside the ones already there.

`follow_camera=True` keeps a window turned to the render camera (it wires **Active Camera** into **Look At**; the scene has to keep a render camera).

## Writing in it

| In a text | Gives |
|---|---|
| `[b]bold[/]` `[i]slanted[/]` `[u]underlined[/]` `[sc]Small Capitals[/]` `[k=0.1]` | as named; `[/]` ends the last mark |
| `[gold]..[/]`, also `title` `main` `dim` `good` `bad` `text` | a colour of the window's look |
| `:heart:` `:sword:` `:check:` ... | an icon as a letter (the Icon part lists all 27) |
| `->` | an arrow |
| `{a}` `{b:.1f}` | the value at a, or b with one decimal (Window Text and Window List); key it and the text counts. `{{` writes a brace |

| A row of a list | Gives |
|---|---|
| `Strength \| 12` | a name and its value; more `\|`, more columns |
| `Strength \| 12 -> 15` | counts from 12 to 15 as it is written |
| `# Goals` | a heading |
| `> Throws fire` | a small line under the row before |
| `---` | a line across |

**Bar** has a value, a full mark, an earlier value shown behind it (*Show before*), three styles, and its number as value, share or
nothing. **Columns** puts parts side by side. Any other geometry wired into the window's **Items** is placed as it is, and made smaller if it is
too wide: a mesh, a Text to Shape, a chart of your own.

## Screens

Parts for a screen that shows something going on. They move with the scene's time, a frame always looks the same. Key *Speed* down to 0 and
a part stops where it is; key a graph's *Value*, *Amount* or *Rate* and it shows how that went in its last seconds.
Start from what the screen has to tell someone; **Add > Windows > Monitor** is one to change.

| Part | Shows |
|---|---|
| **Graph** | The last seconds of a value: a heartbeat, breath, wave, noise, steady, or your own numbers. *Drift* lets it creep, *Show Limits* marks where it should be, and outside them it turns to the bad color |
| **Log** | Lines that come one after another. In front of a line: `!` bad, `+` good, `*` gold, `~` dim |
| **Drawing** | A plan of typed lines, below |
| **Lamps** | One lamp for each letter: `#` on, `o` empty, `.` a point, `x` crossed out, `!` blinks, `+` good, `*` gold. Key *Off Fraction* and they die one by one |
| **Group** | Parts under one another, with a title and a frame. Groups in **Columns** make a screen with several fields |

A drawing has one thing on each line, with a color of the look and places as x y, 0 0 at the bottom left:

```
size 100 40                      how wide and high the places go
loop main 5 5 45 5 45 35 5 35    a closed line; line is an open one, area is filled
flow good 45 20 95 20            a line something runs along
circle bad! 70 20 6              middle and size; dot is filled; ! blinks
text dim@0.5 80 20 1 Pump        place, size, words; @0.5 is half as bright
at 50 20 {a}                     what follows is placed here and turned by a; at alone ends it
thick 2                          lines from here on
```

Another font on the window writes all of it in other letters, so a screen can be made in plain words first and then in an alien script.

## Moving

- *Opens at frame* and *Closes at frame* start it by itself; 0 means it is simply there. *Opens by*: unfold, roll down, grow, fade, scan, tiles, glitch.
- *Texts come in by*: letters, words, lines, fade, decode. Bars fill and numbers count at the same time. Parts come one after another, or all at once.
- **Open** and **Written** (0 to 1) can be keyed, alone or on top of that. So can the *Shown* of a text, list, bar or icon, a bar's *Value* and the *Picked* button.
- *Hover*, *Flicker* and *Scan lines* keep it alive.

A window that opens at a frame isn't there before it. Move the time slider past that frame to work on it.

## How it is built

**Window** gives its layers on separate outputs: panel, glow, frame, bars, text, and shapes (what else you wired in). In the ready windows
each goes into an **Energy Surface** with *Colours from points* on. So the light of each layer is an ordinary node: more *Distortion* on the panel, a
*Pattern* in it, an *Opacity* of 1 to hide what is behind. Every point has `Cd` (its light's colour) and `energy` (its share); each face has
`part` (border, title, text, bar, trail, icon, button...), to pick out with groups.

- *Look* gives colours, corners, border, title style and fonts. Each can be replaced; *Own colours* takes four of yours.
- Sizes such as *Room at the edges* are beside the text size, so *Text size* scales them all. The window grows with what is in it; *Position is* top makes it grow downwards.
- *Curve* bends it round the reader. *Depth* is how far the text floats in front of the panel.
- The camera, mirrors and glass see the panel itself; its light on other things comes from 256 points at most over all effects, so
  a very close surface shows a soft glow and no sharp picture of the text.

A part's node shows by itself too. It carries a note with its settings (`window_item`), from which the window lays it out again at its own width. If you
change the shape on the way, with a Transform for example, the note no longer fits and the shape is placed as it is.

## Where it ends

Windows are for pictures: they can't be clicked. Texts run left to right and use the letters the font has; the app brings Inter, Rajdhani, Cinzel and EB
Garamond (Latin), and any font file works for other scripts. The Lit and Solid views leave out the soft glow, which only the renders show.

Code: `core/windows.py` (layout, opening), `core/window_screens.py` (what runs), `core/window_nodes.py`, `core/window_presets.py`, `core/window_commands.py`, `core/window_icons.py`.
Plan and research: [plans/scene-windows.md](plans/scene-windows.md).
