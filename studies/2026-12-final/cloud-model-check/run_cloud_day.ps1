# One-click cloud day for the model-vs-measured check. Run from this folder after the four instances are started.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
"== 1/4 node check ==";      powershell -ExecutionPolicy Bypass -File ..\cloud\check_nodes.ps1
"== 2/4 upload + build ==";  python .\deploy.py
"== 3/4 300 runs (resumable; rerun this script if it stops) =="; python .\run.py
"== 4/4 analysis ==";        python .\analyze.py
"CLOUD DAY DONE - results in RESULTS.txt"
