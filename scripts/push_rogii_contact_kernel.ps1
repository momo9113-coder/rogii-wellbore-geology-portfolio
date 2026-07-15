$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$KernelDir = Join-Path $Root "kaggle_kernel_contact"
python -m kaggle kernels push -p $KernelDir
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
