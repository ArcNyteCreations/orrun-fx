# Windows: ready-made game windows that live in the scene

Asked for by the owner on 2026-12-23: windows as LitRPG stories have them (status, level up, skill lists, warnings) floating in
the scene. Any user, any story: nothing of anyone's story is in the repo, the presets or the sample text.

## What such windows look like

Read before designing: Territory Studio on *Atlas* (vfxvoice.com) and on screen graphics (pushing-pixels.org), PlatinumGames on
Astral Chain's windows (platinumgames.com/official-blog/article/10397), a Korean-comic system window rebuilt in Roblox
(devforum.roblox.com/t/2132743), LitRPG writing guides (litrpgreads.com).

| What they do | What we do about it |
|---|---|
| The light must have a source: a graphic near an actor lights them (Atlas) | Windows are sheets of light that light the scene, not a picture laid over it |
| Depth layers and parallax (Atlas) | Panel, frame and text lie a little apart (**Depth**) |
| Read in a moment: high contrast, simple shapes (Atlas, Astral Chain) | A dark see-through panel behind bright text; one main colour, few accents |
| Colour and line show the mood, the design stays (Atlas) | Five looks swap colours, fonts and border on the same content |
| Windows tilt back into the scene, look projected (Astral Chain) | Real place and direction, a curve, or always towards the camera |
| Small blue tiles pop in at random (Korean comics); a line that opens into a box; digital noise | Seven ways to open |
| Fields: name, level, class, attributes, health and mana bars, skills, quests, items, yes or no | Rows, bars, icons, buttons; nine ready windows |

## Scope

**W1 Window node.** Stacks what is wired into it, in order, in a frame that fits. Title; look (modern, system, fantasy, sci-fi,
warning) with every part of it replaceable (colours, corners, border, fonts); width, least height, text size, padding, depth, curve;
place, direction, turn, facing the camera; scan lines, flicker, floating. It gives plain faces on separate outputs (panel, frame,
bars, text, glow) for ordinary Energy Surface nodes, so anything about their light can be changed.

**W2 What goes in it.** Text, list (columns, icons), stat bar (parts, an earlier value behind it), icon (27 drawn ones, or any
geometry), line, buttons, side by side. Any other geometry wired in is placed as it is.

**W3 Animation.** `open` (0 to 1) and `written` (0 to 1) can be keyed; or give a frame to appear and one to close and it runs by itself.
Text types in (letters, words, lines, fade, decoding), numbers count up, bars fill, one thing after another or together. Values in
texts, bars and lists can be keyed too.

**W4 Ready windows.** Add > Windows: status, level up, skills, quest, item, message, warning, choice, and an empty one; each in any
look. Commands `list_windows`, `create_window`, `add_to_window` (scripts and agents), and buttons on the subnet to add a part.

**W5 Text as Blender has it.** What Text to Shape lacks (table below) goes into Text to Shape itself, so all text gets it.

**W6 In the working view.** Lit and Solid draw sheets of light as thin outlines, which can't be read. They get filled faces in their own colour.

## Blender's text settings (from bpy 5.3.1: TextCurve, TextBox, TextCharacterFormat)

| Blender | Here |
|---|---|
| size, align X, align Y, character, word and line spacing, text box, overflow, resolution, extrude, fill front/back or curves | Had it (Text to Shape) |
| shear | New: Slant |
| offset | New: Thicker |
| bevel depth, resolution (round) | New: Rounded edge, Steps |
| bold, italic, bold italic fonts | New: Bold font, Italic font; made from the main one when left empty |
| per letter: bold, italic, underline, small caps, material index, kerning | New: marks in the text (`[b]`, `[i]`, `[u]`, `[sc]`, `[c1]`..`[c9]`, `[k=0.1]`); the number becomes the attribute `style` |
| underline position and thickness, small caps scale | New |
| text on curve | New node: Text along Curve |
| several text boxes | `rest` of one Text to Shape into the next (had it) |
| offset X, Y | Transform (had it) |
| objects as font characters | Copies: `letter` tells which letter each copy is; Change what they copy with Copies on Points. Not one switch, as in Blender |
| bevel object, custom profile, taper, start and end of bevel | For letters as curves: Curve Tube 2 takes an outline, a thickness and Curve Trim. Not on filled letters |
| half fills (front only, back only) | Faces are one side; a solid's back can be deleted by group. No switch |
| path animation, texture space, fast edit, fill solver and rule | Not text settings or not needed: there is no texture space on copies, and filling is exact and fast |

## Out of scope

Clicking windows (they are shots, not an interface). Pictures inside the glow: a textured face can be wired in, but it is lit as a surface.
Right-to-left and joined scripts (Text to Shape has neither). Sounds.

## Design

- **An item is geometry that says what it is.** Each part node gives its own faces, laid out alone, and a note (detail attribute `window_item`)
  with its settings. The Window node lays the note out again at its own width. If the faces were changed on the way, the note no longer
  fits (a checksum) and the geometry is placed as it is. No new wire type.
- **Colour per point.** One Energy Surface can only have two colours, so it gets **Colours from points** (off by default, so shipped
  scenes keep their picture): `Cd` times its own colour. The renderer keeps the colour in a spare number of each vertex.
- **Faces come from exact outlines** (the CrossSection of manifold3d, as in Text to Shape): borders, cut corners, icons and halos are offsets and
  differences. A halo fades from 1 at the edge to 0.
- **Opening** works on the finished layers: faces are cut along lines where a way of opening needs it (tiles, scan, glitch).
- **No scene format change.** New nodes, and new settings whose default changes nothing (`ADDED_PARAMS`).

## Acceptance

1. Every ready window in every look builds in one undo step, cooks, and reaches the render scene; each part's settings change its geometry.
2. Nothing leaves the frame: at any width from 0.3 m to 3 m and text sizes in proportion, all text, bars and icons lie inside the
   panel, and rows don't overlap.
3. `open` = 1 and `written` = 1 give exactly the finished window for all seven ways of opening; `open` = 0 gives nothing; the amount of light
   of `written` never goes down as it rises (letters, words, lines, fade, bars; not decoding letters or counting digits, which change shape). Closing runs back.
4. Values can be keyed: a bar and the number beside it agree at every frame; a list's numbers count to exactly what is typed.
5. A wall near a window is lit by it in a film render, in the window's colour; Energy Surface with colours from points matches the same
   sheet split by colour (within noise). Scenes without the setting keep their picture, bit for bit.
6. Text to Shape: outlines after slant, thicker, bold and small caps agree with Blender 5.3.1's for the same font within 1 % of the letter's
   height where Blender has the same setting; old text scenes cook the same.
7. The Lit view shows readable text. Typing or a moving bar costs under 40 ms a frame for the largest ready window on this processor.
8. New menu entries and buttons are in the monkey test. Shots from the real app for the owner before the merge.
9. A fresh reader checks the result against this plan; findings in the PR.

## Result

- Built as planned. A window takes about 15 to 30 ms a frame on this 4-core processor when a bar in it moves (the largest ready one), and
  10 to 15 ms more for the Lit view's faces. Parts that stay the same are kept from frame to frame.
- The fresh reader found 13 things. Fixed: long bar labels left the panel, a moving bar took over 40 ms, bold letters were 4 % larger than
  Blender's, a pasted window still read the first one's brightness, new windows stood in one another, columns couldn't be filled by
  command, lists took no values, dates counted, and three unclear messages or lines in the guide.
- Small text from far away: the Lit and Solid views draw windows two to four times as fine as the screen and average them, so thin lines
  and small letters stay readable.
- The Rendered view's moving frames have no effects, so a window vanished whenever the camera moved. It is now laid over those frames
  as in the Lit view, hidden by what the camera rays hit; the still picture has it with its glow.
- Known limits: a window
  that follows the camera stops with an error when the scene's render camera is taken away. Line, Buttons and Columns have no *Shown*.
