param()
$ErrorActionPreference = "Stop"
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root ".runtime\python"
$env:UV_CACHE_DIR = Join-Path $root ".cache\uv"
$python = Join-Path $root ".venv-forecast\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    & uv venv (Join-Path $root ".venv-forecast") --python 3.12
    if ($LASTEXITCODE -ne 0) { throw "Could not create isolated forecasting environment" }
}
& uv pip install --python $python "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw "Could not install CUDA forecasting runtime" }
& uv pip install --python $python "toto-models==1.0.0" "tirex-2==0.5.0" "chronos-forecasting==2.3.2" "scikit-learn==1.9.1" "pytest==9.2.0" "matplotlib==3.11.2"
if ($LASTEXITCODE -ne 0) { throw "Could not install forecasting libraries" }
& $python -c "import torch; print('torch',torch.__version__,'cuda',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if ($LASTEXITCODE -ne 0) { throw "Forecasting runtime import check failed" }
