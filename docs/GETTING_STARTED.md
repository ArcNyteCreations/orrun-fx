# Getting started with Orrastra

From the installer to a finished picture. It takes about 20 minutes, plus the downloads. To test the app harder and report
what breaks, go on to [TRY_IT.md](TRY_IT.md).

## 1. Install

1. On the [Releases page](https://github.com/ArcNyteCreations/orrun-fx/releases) download
   `orrastra-<version>-setup.exe`.
2. Run it. The build is not code-signed yet, so Windows says "Windows protected your PC": choose **More info > Run anyway**.
   It installs for your user only and asks for no administrator password.
3. The last page opens **Components**, the free outside tools Orrastra can use. Download what it marks as required; the
   rest can wait. **Help > Components…** opens it again.

You need Windows 10 or 11. An NVIDIA RTX card with a recent driver is what we test on. Without a graphics card the app
still runs, slowly.

**Coming from a test build?** Install the release over it by hand. Test builds carry the same version number, so
**Help > Check for Updates…** will not offer it to you. Your scenes and settings stay.

## 2. The window

- **Top:** the ☰ menu (File, Edit, Window, Help), the workspaces (Layout, Modeling, Parts, Sculpting, Texturing, Rigging,
  Animation, Simulation, Terrain, Rendering) and the search.
- **Top left of the view:** the mode (Object Mode, Edit Mode, Sculpt Mode and so on).
- **Right:** the Outliner lists what is in the scene. Under it are the settings of what you picked.
- **Bottom:** the Library, Node Editor, Scene Map and Timeline open from here.

| Do | Keys |
| --- | --- |
| Turn, pan and zoom the view | middle-drag, Shift+middle-drag, wheel |
| Add something | Shift+A over the view |
| Move, rotate, scale | G, R, S |
| Edit Mode and back | Tab |
| Play or pause | Space |
| Find any command | Ctrl+K |
| Undo, redo | Ctrl+Z, Ctrl+Shift+Z |

## 3. Your first scene

1. The start card opens with the app. Pick **Dam break**. (**☰ > File > New from Template** has the same scenes.)
2. Press **Space**. Each frame is worked out the first time it plays, so the first pass is slower. The very first
   simulation also prepares the graphics card, which can take a few minutes.
3. Press **Shift+A** over the view and choose **Shape > Cube**. Press **G**, move it, and click to place it.
4. In the cube's settings on the right, open **Physics** and turn on **Collision**, so that simulations hit it.
5. Go back to the first frame (**Shift+Left**) and play again.
6. **Bake** works out the whole range in the background. **Esc** stops it and keeps the frames that are done.

## 4. Save

**Ctrl+S** saves a `.orrun` file. The app also keeps its own recovery copy while you work, and offers it at the next start
if it was closed by a crash.

## 5. Render

1. Press **Z** and pick **Rendered** to see the light and materials while you work.
2. Set the samples on the sidebar's **Render** page, and the size, frame range and output file on its **Output** page.
3. **F12** renders the frame you are on. **Ctrl+F12** renders the animation. **F11** shows the last render.

An `.exr` output keeps every layer for compositing and saves a PNG beside it.

## 6. Take it to another program

**☰ > File > Export** writes the scene (USD, Alembic, glTF, FBX), the simulation (USD), smoke and fire (VDB), hair and textured
meshes. What each format can carry is in [INTERCHANGE.md](INTERCHANGE.md).

## Where next

- **Lesson: Build an Alcove** on the start card teaches modelling with fields.
- [EDIT_MODE.md](EDIT_MODE.md), [SCULPT_MODE.md](SCULPT_MODE.md), [RIG_MODE.md](RIG_MODE.md): every tool and key.
- [CONNECT_AI.md](CONNECT_AI.md): let an AI work in your scene.
- What does not work yet is listed in the notes of each release.
