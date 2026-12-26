# Releases and channels

How Orrastra gets a version, how a release is cut, and which releases the app tells you about. The wider promises
(old scenes always open, LTS) are in [UPGRADE_PATH.md](UPGRADE_PATH.md).

## One version, everywhere

The version lives in one place: `__version__` in `src/orrunfx/__init__.py`, written as SemVer
(`0.1.0-rc.1`). Everything else reads it:

| Where | What it says |
| --- | --- |
| `pyproject.toml` | `dynamic = ["version"]`, read from `__init__.py` by Hatch (wheel metadata spells it the PEP 440 way, `0.1.0rc1`, which is the same version) |
| `orrunfx.exe --version`, the self-test report, Help > About | `Orrastra 0.1.0-rc.1` |
| Installer | `orrastra-0.1.0-rc.1-setup.exe`; Windows file properties show `0.1.0.<run>` (four numbers) and the text version |
| Scene files | `"format": {"app": "0.1.0-rc.1", ...}`: the app that wrote the file (the format number is separate, [SCENE_FORMAT.md](SCENE_FORMAT.md)) |
| Release tag | `v0.1.0-rc.1` |

`tests/test_import.py` checks the package, its metadata, `--version` and the scene writer agree. The release job
refuses a tag that is not `v` + this version, and the build fails if the frozen app's self-test reports another one.
Builds that are not releases (every PR and merge to main) are named `0.1.0-rc.1+ci.<run>`: SemVer build metadata,
so they are the same version and never look newer than the release.

Versions follow SemVer: major = scene format or API break (with migrations), minor = features, patch = fixes.
A pre-release ends in `-rc.N` (or `-beta.N`, `-alpha.N`).

## Channels

| Channel | What is on it | Who follows it |
| --- | --- | --- |
| **preview** | every release, pre-releases included (`v0.1.0-rc.1`, ...) | pre-release builds, by default |
| **stable** | releases not marked pre-release (`v1.0.0`, ...) | stable builds, by default |

Both are GitHub releases of this repository: a pre-release is published with GitHub's "pre-release" flag, a stable
one as "latest". Other tags in the same repository (the ZOZO solver builds, `zozo-...`) are not app releases and
are ignored. A release whose tag and pre-release flag disagree is ignored too.

The first release candidate, `0.1.0-rc.1`, is on the **preview** channel. An LTS line comes with 1.0
([UPGRADE_PATH.md](UPGRADE_PATH.md)).

## The update check

`src/orrunfx/updates.py`. Help > **Check for Updates…** asks GitHub's release list which release is newest on
your channel and, if it is newer than yours, links its release page. The installed app also checks once, a few
seconds after it starts, and says so in the status bar only when there is something new. Nothing is downloaded
or installed; a failed check (offline, rate limited) says it could not check, never "up to date".

Preferences > Add-ons & Components > Updates:

- **Release Channel**: Automatic (the channel this build came from: a pre-release follows preview), Preview,
  Stable, or Off (no check at start; Help > Check for Updates still works when asked).
- **Check for Updates at Start**: on by default. Only the installed app checks at start, never a source
  checkout or the tests. `ORRUNFX_NO_UPDATE_CHECK=1` turns every check off.

## Cutting a release

Pushing the tag is the decision to release; nobody and no agent pushes a `v*` tag without the owner's go.

1. Set the version in `src/orrunfx/__init__.py` (and `uv lock`) in a PR; merge it to main.
2. Run the gates for the candidate on that commit ([GATES.md](GATES.md), [handoff/PRE_RELEASE.md](handoff/PRE_RELEASE.md) 2.6).
3. Tag that main commit and push the tag: `git tag v0.1.0-rc.1 <sha> && git push origin v0.1.0-rc.1`.
4. `.github/workflows/windows-app.yml` runs on the tag. Job **installer**: builds `orrunfx.exe`, self-tests it,
   builds the installer, attests it (build provenance and SBOM, Sigstore), installs it silently, self-tests the
   installed app, downloads ZOZO through it, uninstalls and checks nothing is left. Job **release** (only if all of
   that passed, and only for a tag on main): first checks that the full runs (tests, gpu-tests, ui-stress) passed
   on the tagged commit (`python -m orrunfx.cloud.full_runs check`; a missing one is started on the tag and the job
   fails until it is green, then re-run the job), then checks the files against `SHA256SUMS.txt`, writes the notes and
   publishes the GitHub release with:
   - `orrastra-<version>-setup.exe`
   - `orrunfx-sbom.cdx.json` (what the app froze in, CycloneDX)
   - `orrastra-<version>-setup.exe.provenance.sigstore.json` and `.sbom.sigstore.json` (the attestations)
   - `SHA256SUMS.txt`
5. Check the release page. A bad release is fixed with a new version (`-rc.2`), never by moving a tag.

### Release notes

`packaging/release/notes.py <tag>` writes them from git alone: the squash-merged PRs on main since the previous
`v*` tag, grouped by the area at the start of each PR title ("Gas sim: ...", "UI design: ..."), with links, a
compare link, how to check the download, and (while the installer is unsigned) the SmartScreen note.
Known limitations come from `packaging/release/known-issues.md` (`- #<issue> fixed-by #<PR>: text`); an entry
whose fixing PR is among the release's merged PRs drops out by itself. `CHANGES.md` in `docs/handoff/` is the collaborator log, not the release notes. Run it locally to preview:
`python packaging/release/notes.py HEAD --previous v0.1.0-rc.1`.

### Code signing

On hold for the preview (owner, 2026-12-14): the installer is **not signed**, so SmartScreen warns on first run
("Windows protected your PC" > More info > Run anyway), and the release notes say so. Signing is required before
the first stable release; when it lands, sign in the installer job before the attestations and pass `--signed`
to the notes script.
