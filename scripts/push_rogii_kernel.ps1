$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$KernelDir = Join-Path $Root "kaggle_kernel"

python -m kaggle kernels push -p $KernelDir
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Kernel pushed. Wait for Kaggle to finish running it, then submit the produced submission.csv from the notebook version."

