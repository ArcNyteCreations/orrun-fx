# Clean-machine install test (pre-release gate, PRE_RELEASE.md 2.5)

What it proves: someone who has never had Python, a CUDA toolkit or Blender can download the installer, run it,
and get a working Orrun FX. Without an NVIDIA GPU the app says so plainly and simulates on the CPU; with one, it
names the GPU and simulates on it. The Components downloader installs the ZOZO cloth solver, which the app then
loads. Everything is automatic; nobody runs anything by hand.

## 1. Every installer build: job `clean-machine` (windows-app.yml)

On a fresh GitHub Windows runner (no GPU), after the `installer` job built and self-tested `orrunfx.exe`:

1. The runner's own Python (tool cache, `C:\Python*`, the Store aliases), any CUDA toolkit and Blender are
   renamed away, `PATH` is cut to Windows' own folders and the Python variables are removed.
2. `packaging/cleanmachine/clean-machine-test.ps1` then checks, one PASS/FAIL line each:
   - nothing like `python`, `py`, `nvcc` or `blender` can be found;
   - silent per-user install to the default folder, `.orrun` association, Steam Audio and uv shipped;
   - `THIRD_PARTY_NOTICES.txt`, `LICENSE.txt`, `LICENSE-CUDA-EXCEPTION.txt` installed; the Start menu
     shortcut *Third-party notices* exists and opens the notices;
   - the installed self-test passes with a **starter scene played 60 frames on the CPU** (`simulate`), the
     window, **voice FX in its own process** (`voice_fx`, a creature voice preset through `--voicefx`) and
     `self_contained` (no module loaded from outside the app folder or the downloaded components);
   - the start screen's "This PC" card says *No CUDA GPU. You can carry on...* (or names the GPU when there
     is one);
   - paused components (the hidden audio models) are not offered;
   - the Components downloader installs ZOZO, the app loads it, and is still self-contained;
   - uninstall removes the app, the downloaded components and the Start menu shortcuts.
3. `RESULT.md` goes to the job summary and, with the self-test reports, to the artifact
   `clean-machine-result`. The job fails if any line fails.

The `release` job needs this job, so a tag cannot publish an installer that failed it.

## 2. The GPU path: the 4090 runner (gpu-tests.yml)

`tests/app/test_entry.py::test_self_test_on_the_gpu_names_it_and_simulates_there` (marker `gpu`) runs in the
GPU job's full suite on the local RTX 4090 runner: the self-test sees CUDA, the start screen's line is
`GPU: <the device's name>`, the self-test's frames run on `cuda:0`, and voice FX still runs in its own process.

## 3. Optional: Windows Sandbox

`packaging/cleanmachine/Start-CleanMachineTest.ps1 -Installer <setup.exe>` runs the same script inside
Windows Sandbox (a throwaway desktop Windows, virtual GPU off) for anyone who wants a second look on a desktop
edition; it needs no input and writes `%TEMP%\orrunfx-clean-machine\result\RESULT.md`. Not a release gate.
