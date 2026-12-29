"""Temporary, never merged: which of the 4090 suite's failures come back when the tests run alone (rc1)."""
import subprocess
import sys

subprocess.run(["powershell", "-NoProfile", "-Command",
                "Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=(Get-Date).AddHours(-4)} -ErrorAction SilentlyContinue | "
                "Where-Object { $_.ProviderName -match 'nvlddmkm|Display|dxgkrnl' } | Select-Object -First 15 TimeCreated,Id,ProviderName,Message | Format-List"], check=False)
subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[dev]"], check=True)
TESTS = ["tests/rigid/test_solid_settings.py", "tests/gas/test_gas_nodes.py", "tests/destruction/test_destruction_gate.py",
         "tests/solid/test_flesh_tets.py", "tests/cloth/test_layers.py", "tests/simkit/test_vkreplay.py", "tests/flip/test_flood.py",
         "tests/coupling/test_material_in_air.py", "tests/solid/test_hung_pieces.py", "tests/hair/test_fur.py", "tests/mpm/test_open_grid.py",
         "tests/gas/test_flow_map.py", "tests/paint/test_paint_filters.py", "tests/rigid/test_rigid_core.py"]
for t in TESTS:
    print("=====", t, flush=True)
    try:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "--gpu", "-p", "no:cacheprovider", "--tb=short", "--timeout=400", "--timeout-method=thread", "-rfE", t], check=False, timeout=900)
    except subprocess.TimeoutExpired:
        print("over 15 minutes", flush=True)
