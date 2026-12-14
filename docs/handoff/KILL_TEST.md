# Kill test on the 4090 (pre-release gate, PRE_RELEASE.md 2.2)

What it proves: when the app **and** its simulation process die mid-bake (a power cut, a driver reset, a crash),
the next launch offers the scene back, and baking again carries on from the bake's last checkpoint instead of
frame 1. CI runs the same steps offscreen on the CPU (`tests/crash/test_kill_app_mid_bake.py`); this run checks
them on the real GPU, the installed app and Windows.

## Before

1. Install the release candidate build (the installer from the release workflow) and start Orrun FX once.
2. Preferences > Save & Load: **Offer Recovery After a Crash** is on (the default).
3. Do not set `ORRUNFX_SIM_PROCESS` (sims play and bake in their own process by default).

## Steps

1. File > New from preset > **Dam Break** (or any shot with fluid), device **cuda:0**. Set the play range end to
   **240**.
2. Press **Bake**. Wait until the timeline bar says *Baking frame 60 / 240* or later. A checkpoint is written
   about every 30 s, so wait **at least 40 s** after the bake starts.
3. Open PowerShell and kill both processes at once:

   ```powershell
   Get-CimInstance Win32_Process |
     Where-Object { $_.Name -like 'orrun*' -or $_.CommandLine -match 'orrunfx' } |
     ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
   ```

   (Task Manager works too: end every *Orrun FX* process, the window and its `--simworker` child.)
4. Check the leftovers: `%LOCALAPPDATA%\orrun-fx\autosave` holds `session-<pid>.json`, `session-<pid>.orc`
   and `session-<pid>.scene.json`.
5. Start Orrun FX again. It asks *"Orrun FX closed unexpectedly last time..."*. Press **Recover**.

## Pass when

- The scene opens (untitled, "recovered (unsaved)") with every object, and the hint line says
  *"Bake carries on from the last checkpoint."*
- The `session-<pid>.orc` of the killed run has moved to the new session's name in the autosave folder.
- Press **Bake** again: the bar starts at the checkpoint frame (60 or later), **not** at frame 1, and runs to 240.
  The done message says 241 frames are baked.
- File > Export > Cache writes all 241 frames; scrub the export in Blender or usdview: no jump at the
  checkpoint frame.

## Also check (same session)

- **Sim crash while playing:** set the environment variable `ORRUNFX_TEST_CRASH_AT=30` in PowerShell, start the
  app from that PowerShell (`& "$env:LOCALAPPDATA\Programs\Orrun FX\Orrun FX.exe"`, or wherever it is
  installed), load Dam Break and press Play. At frame 30 a red toast says *"The simulation crashed at frame 29.
  The app and your scene are fine..."* with a **Log:** path; the file exists in `%LOCALAPPDATA%\orrun-fx\logs`,
  and play carries on from the last checkpoint. Remove the variable afterwards.
- **Cancel:** start a bake, press **Esc**: it stops within a second, says how many frames are baked, and Bake
  again carries on from the checkpoint.
- **UI while cooking:** while a bake or cook runs, drag the timeline, toggle a node's display flag and drag a
  handle. The window never freezes (B16).

Report: pass or fail per line, the checkpoint frame the second bake started from, and the log of any failure.
