# What has to be true before `0.1.0-rc.1`

As of December 29, 2026. This replaces the December 14 checklist. Code comments that say "PRE_RELEASE 2.x" mean that older
version (`git log -- docs/handoff/PRE_RELEASE.md`).

**The bar (owner, Dec 29):** the active work is finished, the judges' last round included, and scenes carry over to new
versions. "Not breaking save files when we make updates is most important." No new features. Windows only, unsigned.
The photoreal finger close-up is no longer a condition (owner, Dec 29).

## 1. Still open

- [ ] **Scenes carry over.** Scenes saved from build `test-20261229-1f5cfb6` (format 67) on open in the release with nothing
  lost, and a pull request that changes the format converts the version before it. Main has saved a newer format since December 29 (pull request
  799), so no newer build goes to the owner before the conversion is in.
- [ ] **Long scenes open again.** A scene file over 64 MB saved and was then refused. Fixed in the pull request that
  brought this page.
- [ ] **The full cryo bay opens without locking the window.**
- [ ] **The interface round:** the judges' last findings fixed.
- [ ] **Main is green** (issue 807: a test build of the graphics image, and two terrain checks).
- [ ] **One commit passes everything** (section 2).
- [ ] **The release build itself opens the saved scenes** (section 3).

## 2. The full run, on one commit of main

The release job refuses a tag unless `tests`, `gpu-tests` and `ui-stress` passed on that commit. Run these as well:

| Workflow | Where |
| --- | --- |
| `tests`, `ui-stress`, `ui-freezes`, `renderer-tests`, `windows-app` | GitHub's machines |
| `gpu-tests` with `nightly=true`, `vk-viewport`, `slang-render`, `pod-crash-gate` | the 4090 PC, about 6 hours together; ask the owner for a time |

Known before the run: issue 684 lists five simulation tests that failed only on the 4090 on December 23. Each one is fixed
or shown to the owner before the tag. `supply-chain` is red for a Pillow advisory with no fixed version yet (issue 658);
the app does not use the part it is about.

## 3. The scene check on the release build

1. Take the scenes saved by build 1f5cfb6: every start scene, every node type with changed settings, the scenes the test
   suite saves, and the owner's own bay and character files (kept in the project files, not in this public repository).
2. Open each one in the installed release, save it, open it again and compare it with the original.
3. Nothing may be lost, changed or refused. Anything that is stops the tag.

## 4. Done since the December 14 list

Crash safety (simulations in their own process, autosave, recovery, a kill test in CI), versioning and the release job, the
update check, licences and components, the clean-machine install test, our own renderer for the view and for finals, the
unified field in the app, strand hair, motion blur and OpenColorIO, scene composition, and the interface rebuild.

## 5. No longer conditions

The finger close-up and the head-skin judges, characters grown from anatomy (C0 to C6), FR7, the Warp renderer's gates,
project pinning of components, and screenshots in the release notes.

## 6. Known limitations

`packaging/release/known-issues.md` is the one list. The release notes are made from it.
