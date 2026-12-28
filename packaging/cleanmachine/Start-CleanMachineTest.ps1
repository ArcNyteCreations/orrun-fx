# SPDX-License-Identifier: GPL-3.0-or-later
<#
Clean-machine install test (PRE_RELEASE 2.5, docs/handoff/CLEAN_MACHINE_TEST.md).

Starts Windows Sandbox: a fresh Windows with no Python, no CUDA toolkit, no Blender and no NVIDIA CUDA device.
Inside, clean-machine-test.ps1 (the same script CI runs) does every check and writes RESULT.md and the JSON
reports into the shared folder. CI already runs it on every installer build; this is for a second look on a
real desktop Windows.

    powershell -ExecutionPolicy Bypass -File Start-CleanMachineTest.ps1 -Installer C:\Downloads\orrastra-0.1.0-rc.1-setup.exe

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
Copy-Item (Join-Path $PSScriptRoot "clean-machine-test.ps1") $work

# The sandbox sees $work as C:\clean (writable, so results come back). vGPU off: no GPU at all, like a
# laptop without NVIDIA; networking on, so the Components window can download components.
@"
<Configuration>
  <VGpu>Disable</VGpu>
  <Networking>Enable</Networking>
  <MappedFolders>
    <MappedFolder><HostFolder>$work</HostFolder><SandboxFolder>C:\clean</SandboxFolder><ReadOnly>false</ReadOnly></MappedFolder>
  </MappedFolders>
  <LogonCommand>
    <Command>powershell -ExecutionPolicy Bypass -NoExit -File C:\clean\clean-machine-test.ps1 -Installer C:\clean\setup.exe -Out C:\clean\result</Command>
  </LogonCommand>
</Configuration>
"@ | Set-Content -Encoding UTF8 (Join-Path $work "orrunfx-clean.wsb")

Start-Process (Join-Path $work "orrunfx-clean.wsb")
Write-Host "Windows Sandbox is starting. When the PowerShell window inside it says DONE, the result is in"
Write-Host "$work\result\RESULT.md."
