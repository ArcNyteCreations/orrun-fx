# Stones on skin, read from a picture

Read the stones, scales or plates out of a picture and put them on a person: grown in strips over the body, or copied onto the same
places of the face. Each stone is real shape and stays stiff while the skin between them stretches. The skin can be marble too.
Plan and measured results: [plans/stone-hide.md](plans/stone-hide.md).

## In the app
**File > Import Pattern.** Open a picture and drag round the part that has the pattern, then **Read Stones** (a small part takes under a
minute, a whole picture a few; it needs the photo models). Green outlines are sure. Orange ones are guesses from the dark seams alone:
**Keep** the right ones, or **Keep All Guesses**. *Add* outlines what you click, *Remove* drops it, *Join* and *Split* take a line, and
*Draw* is by hand. Every change is saved, and the window has an undo of its own. *A stone is* sets how large a usual one is on a body.

- **Grow in Strips** puts new stones like these on the arms and legs.
- **Copy onto the Face** puts the picture's own stones where the picture has them. Choose *Pin Face* and click the places asked for: the
  eyes, the tip of the nose, the chin; the brow and temples help. What the picture doesn't show is filled in with grown stones.

**Person > Hide** has the rest, except painted and rubbed places and changes to single stones, which are commands only: which pattern, each area with its size, height, gap and edges, the stones' own look, and
**Marble skin**.

## For agents
```python
e.pattern_read("face.png", "abrako", area=[[330, 300], [560, 300], [560, 560], [330, 560]])
e.pattern_edit("abrako", "keep all")
e.character_hide("Mara", "abrako", areas={"forearms": {}, "shins": {"side": "left"}, "brows": {}, "crown": {}})
e.character_hide("Mara", settings={"size": 1.2}, whole={"rough": 0.6}, marble={"amount": 0.9})
e.character_hide("Mara", copies={"places": {"left eye": [612, 325], "right eye": [285, 325], "nose tip": [449, 445], "chin": [447, 715]}})
e.hide_stone("Mara", e.hide_info("Mara")["at"][5], size=1.3)
```
`list_patterns` gives the patterns, the areas, every setting with its usual value, and the limits. Left and right are the person's own.

## Stones placed on a sculpt
A pattern file may also say exactly where stones sit, for a character sculpted elsewhere: `placed` (a list of stones, each with its
place `at`, directions `out` and `along`, 32 radii `r`, `height`, `colour`, and if wanted `lean`, `bend`, `crisp`), `marks` (where that
body's features lie) and `skin` (rows of `x, y, z, red, green, blue`, in linear color). Wear them with `copies={"placed": True}`. On
another body the marks carry them over. The marble setting `own` says how much of the sculpt's own skin color shows.

## Areas
| Area | Where |
| --- | --- |
| `forearms`, `upper arms`, `shoulders`, `hands`, `thighs`, `shins`, `feet` | strips over the outer sides; the undersides stay soft |
| `back`, `neck`, `crown` | down the back, the back and sides of the neck (its front stays soft), the top and back of the head |
| `face` | forehead, temples and cheeks; the eyes, nose, mouth and chin stay soft |
| `brows` | one long hard plate over each eye, its lower edge a blade |
| `painted` | where `painted` spheres `[x, y, z, radius]` say; `rubbed` ones keep stones off anywhere |

The front of the neck and the belly have no area: they stay soft unless painted. The ready areas need our own skeleton; on another body paint them.

## Good to know
- A pattern is a file of its own (`list_patterns` names the folder), not part of the scene. Take it along when you move a scene.
- The stones are one field model at rest. A pose only moves them, so a playing scene bakes nothing again.
- Where a joint folds hard, stones slide along the skin off each other. In the deepest folds of a shoulder a few still touch.
- `marble={"eyes": 1}` paints bright color round the eyes: dark at the lids, orange below, red toward the temples
  (`eye_colour`, `eye_light`, `eye_edge`, `eye_dark`, `eye_size`). `"ember": 1` makes the eyes glow like magma all the way
  through, with no pupil. `"grooves"` darkens the skin between stones (`groove_colour`).
- `vivid` makes the stones' colors stronger, `mixed` lets them differ more from one to the next.
- Stones lie like scales: close to the skin at the front and a little raised behind. `tilt` says how much (0 is flat); it can differ by area.
- Stones grow on skin only, not on clothes that are part of a body.
- `gap` and `even` hold for the area they are given for. Rubbed places keep copied stones and brow plates off too.
- Making a person older or younger takes the pins and painted places along; changes to single stones are dropped, and the answer says so.
- Files for other programs hold the stones as a moving mesh, without those under clothes. Marble and glowing eyes stay in Orrastra.
- Marble is a clean, light skin that light goes far into, with a few tiny painted veins in some places (*Vein cover* says how much of the
  skin has them). There is no new way of drawing skin in it.
