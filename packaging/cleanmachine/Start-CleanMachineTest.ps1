# SPDX-License-Identifier: GPL-3.0-or-later
<#
Clean-machine install test (PRE_RELEASE 2.5, docs/handoff/CLEAN_MACHINE_TEST.md).

Starts Windows Sandbox: a fresh Windows with no Python, no CUDA toolkit, no Blender and no NVIDIA CUDA device.
Inside, clean-machine-inside.ps1 installs the given installer, runs the app's self-test, downloads ZOZO through
the Components window's downloader, checks the app loads it, then opens Orrun FX for the hand checks.
Results land in the shared folder (RESULT.md and the JSON reports), which this script prints at the end.

    powershell -ExecutionPolicy Bypass -File Start-CleanMachineTest.ps1 -Installer C:\Downloads\orrunfx-0.1.0-rc.1-setup.exe

Needs Windows 10/11 Pro, Enterprise or Education with "Windows Sandbox" turned on
(Settings > Apps > Optional features > More Windows features > Windows Sandbox, then restart).
#>
param([Parameter(Mandatory = $true)][string]$Installer)

$ErrorActionPreference = "Stop"
if (-not (Test-Path "$env:SystemRoot\System32\WindowsSandbox.exe")) {
    throw "Windows Sandbox is not turned on: Optional features > More Windows features > Windows Sandbox, then restart."
}
$work = Join-Path $env:TEMP "orrunfx-clean-machine"
Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory $work | Out-Null
Copy-Item $Installer (Join-Path $work "setup.exe")
Copy-Item (Join-Path $PSScriptRoot "clean-machine-inside.ps1") $work

# The sandbox sees $work as C:\clean (writable, so results come back). vGPU off: no GPU at all, like a
# laptop without NVIDIA; networking on, so the Components window can download ZOZO.
@"
<Configuration>
  <VGpu>Disable</VGpu>
  <Networking>Enable</Networking>
  <MappedFolders>
    <MappedFolder><HostFolder>$work</HostFolder><SandboxFolder>C:\clean</SandboxFolder><ReadOnly>false</ReadOnly></MappedFolder>
  </MappedFolders>
  <LogonCommand>
    <Command>powershell -ExecutionPolicy Bypass -NoExit -File C:\clean\clean-machine-inside.ps1</Command>
  </LogonCommand>
</Configuration>
"@ | Set-Content -Encoding UTF8 (Join-Path $work "orrunfx-clean.wsb")

Start-Process (Join-Path $work "orrunfx-clean.wsb")
Write-Host "Windows Sandbox is starting. When the PowerShell window inside it says DONE, do the hand checks"
Write-Host "(docs/handoff/CLEAN_MACHINE_TEST.md), then send $work\RESULT.md and the JSON files next to it."
