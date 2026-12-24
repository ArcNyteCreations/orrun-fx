# Joining shots into one story video

Arc, 2026-12-23 ("lets do it!" to the feature panel's gap 6). One PR. Today cameras can cut inside one scene only; this puts shots
of several scenes in order, with titles, fades, subtitles and sound, and makes one video.

## Goal

A story is a row of cards: a shot of a scene, a video, a picture, or a title. Someone who has never edited puts cards in order, trims
them, picks how one leads into the next, types a title, and presses one button for a finished video with sound. Changing the
order or shortening a card never renders a frame again.

## Design

- **Its own file.** A story spans scenes, so it is not in one: `film.orrstory`, JSON with a version and its own migrations, paths
  relative to the file. The scene format does not change. A story has its own undo history; a scene's undo never touches it.
- **One table of settings** (`story/options.py`, like `core/render_options.py`): key, label, limits, default, Blender's name, help. The
  checks, the commands, the panel's forms, the guide's tables and the tests all read it. A file holds only what differs from the default.
- **Any number can move over time**: `keys` holds curves per setting ("0:1 3:1.2", seconds from the card's start).
- **Frames are kept.** A scene card's frames are rendered once, at the size the story shows them, into a folder beside the story,
  named after everything that decides the picture (the scene file, the files it names, camera, size, samples). Order, trims, speed,
  titles, colour and sound all work on kept frames; making a card longer renders only the new frames. A draft (small, few samples) has its own.
- **One picture function**, `compose.Composer.frame(i)`: the export, the preview and the tests all read it.
- **Sound is built once.** `audio/mixdown.py` mixes any sounds. What a scene sounds like is the talking clip work's
  `lines_of(scene, frames)`; the words of those lines become subtitles by themselves.
- **Export** runs without a window (`orrunfx-shot story`), and the app runs that as a child process, so its window never freezes.

## Scope

1. Story file, options, layout in time, commands (`story_*`), own undo.
2. Scene frames kept and reused; draft and final.
3. Pictures: fit, move, crop, colour, transitions, fades, speed.
4. Titles, texts over the picture, subtitles (typed, from an .srt or .vtt file, from what characters say; burned in, and as a file).
5. Sound: scene lines, videos' own sound, music and effects; fades, music that gives way to speech, loudness.
6. One video out, or numbered pictures and a WAV.
7. The strip of cards in the app: a window of its own (Render > Story), so it doesn't depend on the layout being rebuilt meanwhile.

## Blender's settings (video sequencer, read from Blender 5.3.1 itself) and ours

| Blender | Here |
|---|---|
| Scene strip: scene, camera, first and last frame, volume | done: scene card, `camera`, `first`, `last`, `volume` |
| Movie, image, image sequence strips; colour strip | done: video and picture cards (`####` for a sequence); a title card without text is a colour |
| Trim, slip, split, duplicate, mute, lock, colour tag, name | done |
| Speed control, retiming keys, freeze frames, frame interpolation, reverse, strobe | done: `speed`, `retime`, `hold_start`, `hold_end`, `blend_frames`, `reverse`, `strobe` |
| Transform: position, scale, rotation, origin, filter; crop; mirror; fit, fill, stretch, original | done |
| Colour: saturation, multiply, opacity; modifiers brightness/contrast, colour balance (lift/gamma/gain), curves, white balance | done |
| Cross, gamma cross, wipe (single, double, iris, clock; angle, blur, direction) | done, and dip to a colour, slide and push |
| Fades (in, out, in and out) | done: `fade_in`, `fade_out`, to any colour, and sound fades |
| Text strip: font, size, bold, italic, colour, line spacing, shadow (colour, angle, offset, blur), outline, box (colour, margin, roundness), position, wrap, alignment, anchor | done, and ways to appear (fade, rise, letter by letter) |
| Subtitle export; subtitles import (add-on) | done, .srt and .vtt both ways, and made from characters' lines |
| Sound strip: volume, pan, offset, pitch correction, speed, mono; modifiers equalizer (three bands here), pitch, echo; crossfade sounds | done, and loops, music under speech, overall loudness |
| Keyframes on strip settings | done for numbers (`keys`) |
| Proxies, prefetch, cache | done differently: drafts, and kept frames |
| Output: format, codec, quality, key frames, 10 bits, sound | done: the render settings' own file options |
| Ripple insert and delete, gaps | cards always close up; an empty title card is a gap |
| Waveforms, thumbnails, markers in the strip | done: pictures and waveforms; card names in place of markers |

What is not here, on purpose (compositing stays in Blender, Arc's choice): blend modes between strips, add/subtract/multiply/colour
mix, alpha over and under, glow, gaussian blur, masks, compositor strips, adjustment layers, mask modifiers, the tone map modifier
(renders have a view transform), undistort and stabilise of tracked clips.

What does less than Blender, to be said in the guide:

| Setting | What is missing |
|---|---|
| Picture in picture | One picture at a time (two in a transition). Layers are Blender's job. |
| Hue curves | Colour balance, curves and white balance only. |
| Equalizer | Three bands, not a drawn curve. |
| Metas | No groups of cards; a finished story is a video, which can be a card in another one. |
| Multicam strip | A scene card has a camera, and cameras cut inside a scene. |
| Selecting several | The window moves and changes one thing at a time. |
| 3D pairs | The left eye. |
| Deinterlace, older containers (AVI, DV, Ogg, MPEG-1/2, Flash), surround sound | not built |

## Out of scope

Compositing. Sound on the scene's own timeline (the talking clip work). A cast that scenes share. Handing the cut to an editor (OTIO).

## Acceptance

1. A story of two scenes, a video, a picture and a title exports to one video whose length is the sum of the cards minus the
   overlaps of transitions, to the frame, and whose sound is as long as the picture (within one frame).
2. Reordering, trimming shorter, titles, colour and sound render no scene frame again; trimming longer renders only the new ones; a
   changed scene file renders again.
3. A crossfade's middle is the mean of both pictures; the gamma cross is the mean in light; each wipe matches a second
   implementation; at 0 and 1 every transition is exactly one of the pictures.
4. With every setting at rest, a card's frame reaches the video function bit for bit as rendered.
5. Speed, reverse, holds and retiming show the frame the formula names, and the sound stays with them.
6. A sound placed at t starts at t within one sample; fades, pan, loops and ducking match their formulas; nothing clips.
7. A line a character says is heard, and its subtitle shown, at the frame it starts on, wherever the card moves.
8. Subtitles survive .srt and .vtt there and back. Letters are placed as the 3D text places them.
9. Every setting has a test that it changes the picture, the sound or the timing.
10. A damaged story file, a missing scene or a missing file is refused by name; the fuzz tests cover the commands.
11. Export stops cleanly, keeps finished frames, and goes on from them.
12. A fresh check against this file, and Arc's look at real app pictures and a short finished story, before merging.
