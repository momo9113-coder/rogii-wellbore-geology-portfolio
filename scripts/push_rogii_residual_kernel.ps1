$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$KernelDir = Join-Path $Root "kaggle_kernel_residual"

python -m kaggle kernels push -p $KernelDir
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Residual v003 kernel pushed. Wait for completion before submitting its submission.csv output."
