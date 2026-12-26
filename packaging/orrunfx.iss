; SPDX-License-Identifier: GPL-3.0-or-later
; Inno Setup script for the Orrastra Windows installer.
;   iscc /DAppVersion=0.1.0-rc.1 /DFileVersion=0.1.0.0 /DSourceDir=dist\orrunfx /DOutputDir=dist packaging\orrunfx.iss
; AppVersion is the app's own version (src/orrunfx/__init__.py, SemVer); FileVersion is the four-number form
; Windows shows in the file's properties. docs/RELEASES.md

#ifndef AppVersion
  #define AppVersion "0.0.0-dev"
#endif
#ifndef FileVersion
  #define FileVersion "0.0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\orrunfx"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

[Setup]
AppId={{6E3B2E1A-5C4F-4F7B-9B1D-0A7C2B9F4E21}
AppName=Orrastra
AppVersion={#AppVersion}
AppVerName=Orrastra {#AppVersion}
AppPublisher=Orrastra contributors
AppPublisherURL=https://github.com/ArcNyteCreations/orrun-fx
DefaultDirName={autopf}\Orrastra
DefaultGroupName=Orrastra
; an update keeps its install folder (AppId is the same) but its shortcuts take the new name
UsePreviousGroup=no
UninstallDisplayIcon={app}\orrunfx.exe
LicenseFile=..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename=orrastra-{#AppVersion}-setup
VersionInfoVersion={#FileVersion}
VersionInfoTextVersion={#AppVersion}
VersionInfoProductTextVersion={#AppVersion}
SetupIconFile=build\orrunfx.ico
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
; per-user install by default (no admin prompt); the dialog offers all-users
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesAssociations=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "assoc"; Description: "Open .orrun scene files with Orrastra"; GroupDescription: "Files:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; the shortcuts of versions before 2026-12-26, when the app was called Orrun FX
Type: files; Name: "{autodesktop}\orrun-fx.lnk"
Type: files; Name: "{autoprograms}\orrun-fx\orrun-fx.lnk"
Type: files; Name: "{autoprograms}\orrun-fx\Third-party notices.lnk"
Type: files; Name: "{autoprograms}\orrun-fx\Uninstall orrun-fx.lnk"
Type: dirifempty; Name: "{autoprograms}\orrun-fx"

[Icons]
Name: "{group}\Orrastra"; Filename: "{app}\orrunfx.exe"
Name: "{group}\Third-party notices"; Filename: "{app}\THIRD_PARTY_NOTICES.txt"
Name: "{group}\Uninstall Orrastra"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Orrastra"; Filename: "{app}\orrunfx.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.orrun"; ValueType: string; ValueName: ""; ValueData: "orrunfx.scene"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\orrunfx.scene"; ValueType: string; ValueName: ""; ValueData: "Orrastra scene"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\orrunfx.scene\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\orrunfx.exe,0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\orrunfx.scene\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\orrunfx.exe"" ""%1"""; Tasks: assoc

[Run]
; the cloth solver and the optional AI models are too big (or not ours) to ship inside setup.exe: this opens
; the components window, which downloads them with a progress bar per tool (docs/COMPONENTS.md)
Filename: "{app}\orrunfx.exe"; Parameters: "--components --then-start"; Description: "Download the cloth solver and other tools, then start Orrastra"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; what the components window downloaded (an updated install still uses the old folder, orrunfx/folders.py)
Type: filesandordirs; Name: "{localappdata}\orrun-fx\components"
Type: filesandordirs; Name: "{localappdata}\Orrastra\components"
