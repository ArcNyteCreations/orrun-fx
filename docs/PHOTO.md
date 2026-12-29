# Camera Match

Find the camera that took a photo, trace things in the photo, and paint them on the land where they really are. **File > Camera Match…**,
or **Match photo…** in the Cameras panel. The plan and the list against Blender's settings are in
[plans/photo-match.md](plans/photo-match.md).

## Quick start: a real place

1. Bring the land in at its real size (a Terrain Image node, [TERRAIN.md](TERRAIN.md)) and open the photo with **Open Photo…** or by
   dropping it on the window. A camera is made for it and the photo shows behind the view.
2. Stand the camera roughly where the photo was taken: aim the view, then **Ctrl+Alt+Numpad 0**.
3. **Match the Skyline**, and **Try Every Direction** if you don't know which way it looks. **Solve Camera**.
4. A lake or the sea in the photo pins the place down too: on **Trace**, name an outline, click the water, then on **Camera** pick it
   under **Shoreline** and solve again. The camera is looked for within about the distance you give, at its height over the ground.
5. On **Trace**, outline what you want and press **Put on the Land**. It becomes a map of your own (Paint Map, [PLANTS.md](PLANTS.md)) that
   snow, plants and materials can follow. Tracing again and pressing it again replaces what this
   outline painted on that map before.

The left picture is the photo, the right one the land as the camera sees it now. **Land Over Photo** draws the land's folds on the photo,
to judge the match by eye. The text at the bottom says how far off it is in pixels.

## Finding the camera

| What you know | How |
|---|---|
| Places you can find in both | **Points**: click the photo, then the same place on the right, or **Pick in Main View** for an object's corner. Four or more, spread over the photo; at different heights is better |
| A building or a room | **X / Y / Z Lines**: drag along edges that run along the scene's axes, two or more for two of the axes. **Origin** and **Known Length** set where and how large |
| Mountains against the sky | **Match the Skyline** |
| Level water | **Shoreline** |

Points, lines, skyline and shoreline work together (**Origin** and **Known Length** only count for lines without them). Each point and line shows how far off it is, and the worst is usually a slip of the mouse.
**Weight** makes the picked point count more or less.
**Refine** says what of the lens is found: **Focal Length**; **Optical Center** for a cropped photo; **Radial Distortion** for a lens that
bends straight lines. Leave the last two off unless many points or a long skyline hold them.

When the text says the land hides much of the water, the camera stands on the wrong side of a rise: start nearer, or give a larger distance.

## Tracing

* **Click**: SAM 2.1 outlines the thing. Shift+click what doesn't belong. **Size** says whether a click means a part or the whole.
* **Box**: drag round the thing.
* **Same Colour**: everything that looks like the clicked places, all over the photo: hundreds of snow patches in a few clicks. Shift+click
  something that only looks like it. **Range** is how unlike it may be.
* **Leave Out** cuts other outlines out of this one. White flowers and dry branches near the camera look like snow: outline the bushes
  with a click or two, then leave them out of the snow, and the lake with its glare too.

**Put on the Land** paints only ground the photo shows. **Fill gaps** closes strips a dip or a bush hides, **Soft edge** fades it inwards, and
**Leave Out What Stands in Front** uses the depth to skip people and trees near the camera. What a photo sees at a flat angle, such as the
far shore of a lake, is less exact than a slope that faces it.

## The models

Clicks, boxes, finding the sky and the depth need the *Photo models* (**Get Photo Models…**, 427 MB, free): SAM 2.1 and Depth Anything V2
Small, both Apache-2.0. They run on this computer's processor and the photo never leaves it. Without them points, lines, Same Colour, a
skyline from an outline named *Sky*, and painting on the land still work.

## Commands

`photo_match`, `photo_info`, `photo_known`, `photo_solve`, `photo_outline`, `photo_remove_outline`, `photo_paint`, `photo_picture`; every
change is one undo step. The photo's points and outlines are kept in a *Camera Match* node wired to the camera, and save
with the scene; the picture itself stays where it is on disk.
