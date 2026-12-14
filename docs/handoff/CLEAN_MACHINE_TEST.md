# Clean-machine install test (pre-release gate, PRE_RELEASE.md 2.5)

What it proves: someone who has never had Python, a CUDA toolkit or Blender can download the installer, run it,
and get a working Orrun FX. Without an NVIDIA GPU the app says so plainly and simulates on the CPU, and the
Components window installs the ZOZO cloth solver, which the app then loads.

It runs in three places. The first runs on every installer build; the other two are by hand, once per release
candidate, on the candidate's installer.

## 1. CI, every installer build (automatic)

`.github/workflows/windows-app.yml`, step *Install silently and self-test the installed app*, on a GitHub
Windows runner (no GPU):

- installs the built installer silently, per user;
- runs the installed app's self-test with `PATH` cut down to `System32` and `PYTHONHOME`, `PYTHONPATH`,
  `CUDA_PATH` removed;
- fails unless: every check passes (CPU simulation, the window, voice FX in its own process); the
  `self_contained` check finds no module loaded from outside the app folder (or the downloaded components
  folder); the start screen's "This PC" lines include *No CUDA GPU. You can carry on...*; the notices and
  licence files are installed;
- then downloads ZOZO through the installed app (`--install-components zozo`) and checks the app loads it,
  and uninstalls, checking nothing is left.

The runner still has Python and other tools on disk, so a module the app finds by a full path would slip
past. That is what the sandbox run is for.

## 2. Windows Sandbox, by hand (any Windows 10/11 Pro PC, ~20 minutes, mostly waiting)

Windows Sandbox is a throwaway, truly clean Windows. With its virtual GPU off it also stands in for a PC
without an NVIDIA card.

1. Turn on Windows Sandbox once: Settings > Apps > Optional features > More Windows features > tick
   **Windows Sandbox** > OK, restart.
2. Download the candidate installer from the GitHub release (pre-release `v0.1.0-rc.1`) and check its hash
   against `SHA256SUMS.txt` on the same page.
3. From a checkout (or just the two files in `packaging/cleanmachine/`), in PowerShell:

   ```powershell
   powershell -ExecutionPolicy Bypass -File packaging\cleanmachine\Start-CleanMachineTest.ps1 -Installer $HOME\Downloads\orrunfx-0.1.0-rc.1-setup.exe
   ```

4. The sandbox opens and a PowerShell window inside it works through the automatic part: nothing like Python,
   nvcc or Blender on the machine; silent install; self-test; ZOZO download and load. It prints PASS/FAIL per
   line and **DONE**, then opens Orrun FX.
5. Do the hand checks listed at the end of `%TEMP%\orrunfx-clean-machine\RESULT.md` (start screen wording,
   Components window, 60 CPU frames of a starter scene, the notices shortcut, uninstall) and tick them.
6. Send `RESULT.md` (and the JSON files beside it, if anything failed). Close the sandbox; it forgets
   everything.

SmartScreen does not appear in the silent install; when you run the installer by double-click it will (the
candidate is unsigned, the release notes say so): **More info > Run anyway**.

## 3. The 4090 PC, by hand (GPU path)

Your PC is not clean (it has Python and CUDA), so this run checks the GPU side only: install the same
installer, start it from the Start menu (not a terminal), and check the start screen says **GPU: NVIDIA
GeForce RTX 4090**. Then `orrunfx.exe --self-test %TEMP%\st.json` from the install folder: `simulate_gpu` ran
on `cuda:0` and `self_contained` passed. This rides along with the other 4090 checks (below).

## Owner's batched 4090 / hand checklist (licences and clean machine)

One sitting, on the candidate installer, together with the kill test (KILL_TEST.md) and the 2.6 gates:

- [ ] Windows Sandbox run (section 2) and its hand checks; send `RESULT.md`.
- [ ] 4090 GPU path (section 3): start screen names the 4090, self-test `simulate_gpu` and `self_contained` pass.
- [ ] Voice FX once in the installed app on the 4090 (any creature voice preset on a take): it renders, and
  Task Manager shows a short-lived second `orrunfx.exe` while it does (the voice FX process).
- [ ] Open Start menu > orrun-fx > Third-party notices: the file opens and lists Warp, Qt and pedalboard.

Nothing here needs the owner except running it: no decisions are open.
