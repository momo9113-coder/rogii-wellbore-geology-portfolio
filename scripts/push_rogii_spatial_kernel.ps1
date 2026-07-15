$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Builder = Join-Path $Root "scripts\build_rogii_v005_kernel.py"
$KernelDir = Join-Path $Root "kaggle_kernel_spatial"

python $Builder
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

python -m kaggle kernels push -p $KernelDir
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Dense spatial v005 kernel pushed. Wait for completion before submitting submission.csv."
