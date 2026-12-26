# Story: one video out of many shots

Put saved scenes, videos, pictures and titles in order, trim them, write over them, add music, and make one video with sound. The plan and
the list of settings against Blender's video sequencer are in [plans/story-video.md](plans/story-video.md).

## Quick start

1. **Render > Story…** opens the window. **Add Shot** takes saved scenes (`.orrun`), videos and pictures; you can also drop files on it.
   **Add This Scene** adds the scene that is open, as it was last saved.
2. Drag a card to change the order. Drag its left or right edge to trim it. **S** splits it at the playhead.
3. **Title** adds a card with words. **Text** writes over the picture and **Subtitle** writes what is said, both from the playhead on.
   **Sound** adds music or an effect.
4. **Card Pictures** renders one small picture for every scene, so you see what is what. **Draft** makes a small, quick film to judge the
   timing. **Make Film** makes the real one.

What you select shows its settings on the right; with nothing selected (**Esc**) they are the whole story's: size, pictures a second, file,
loudness, subtitles. **Space** plays, the arrow keys step one frame, **Ctrl+wheel** zooms the strip, **Home** shows all of it.

A story is a file of its own (`.orrstory`) that names the scenes and files it uses, so changing a scene changes the film. Once it has a file
it saves itself after each change; undo goes back 200 steps until the app closes.

## What renders again, and what doesn't

Rendered scene frames are kept beside the story, in `film.orrstory.frames`. Order, titles, colour, changes between cards, and sound never
render a scene again. Trimming longer renders only the new frames. Changing the scene, its camera on the card, the film's size or its samples
renders that card's frames again. **Stop** keeps what is finished, and the next film goes on from there. The folder can be deleted at any time.

The preview shows final frames where there are any, draft frames where there are not, and says so when a shot has neither.

## Cards

| Card | What it needs | Its own settings |
|---|---|---|
| Shot | a saved scene | first and last frame, camera (empty: the ones it cuts between) |
| Video | a video file | where it starts and ends |
| Picture | a picture file | how long it shows |
| Pictures | numbered pictures, `name_####.png` | first and last number, pictures a second |
| Title | words | font, size, place, colours, background |

All of them can be faded, and left out without being removed. All but titles can be fitted, cropped, moved, turned and mirrored, and coloured
(contrast, white balance, colour balance, curves). Shots, videos and numbered pictures can go faster, slower or backwards, hold their first and last picture,
and change speed on the way (**Speed changes**: `0:0 2:1 3:4` is seconds of the card and seconds of its source).

**Change** says how a card takes over from the one before: cut, crossfade, light crossfade, dip to a colour, wipe, double wipe, iris, clock,
slide or push. During the change both cards show, so the film gets shorter by that much.

**Over time.** Under the settings, pick one and write `0:1 2.5:1.3`: the value 1 at the start of the card, 1.3 after two and a half seconds.
Zoom with a small move like that makes a still picture feel filmed.

## Words

Texts and subtitles stay with a card and move along when it moves, or stay at their moment of the story; the list above their settings
chooses. `[b]`, `[i]`, `[u]` and `[sc]` (small capitals) mark parts of a text. Subtitles go into the picture and into an `.srt` file beside
the film (**Subtitles** in the story's settings); **How Subtitles Look** styles all of them. Lines that characters say in a scene become
subtitles by themselves, where nothing else is written.

## Sound

Scenes bring the lines their characters say (once talking characters are in the app), videos their own sound. A sound can fade, loop, change speed with or without its pitch, go left or right, and
**give way to speech**: it gets quieter while someone speaks. **Loudness** in the story's settings brings the whole film to one level (-14 for
the web, -23 for television).

## Files

`.mp4`, `.mov`, `.mkv` and `.webm`, with the same codecs and quality settings as a rendered animation, or numbered pictures
(`film_####.png`) with a `.wav` beside them. Without a name of your own the film goes beside the story; a file there that Orrastra did not make
is kept, and the film gets another name. A name you give is written over.

## Scripts and agents

`story_new`, `story_add`, `story_text`, `story_sound`, `story_subtitle`, `story_change`, `story_move`, `story_split`, `story_picture` and
`story_export` do what the window does, on the same story; `story_options()` lists every setting. Without the app:

```
orrunfx-shot story film.orrstory
orrunfx-shot story film.orrstory --draft --out look.mp4
```

## What it does less than Blender's sequencer

| | |
|---|---|
| Layers | One picture at a time, two during a change. Putting pictures on top of each other is compositing and stays in Blender. |
| Hue curves | Colour balance, curves and white balance only. |
| Equalizer | Bass, middle and treble, not a drawn curve. |
| Groups of cards | Make a story of the part and add its video as a card. |
| Several at once | The window moves and changes one thing at a time. |
| Cameras side by side | A shot has one camera, or cuts where its scene cuts. |
| 3D films | The left eye only. |
| Old files | No AVI, Ogg or MPEG-2 output, no surround sound. |
