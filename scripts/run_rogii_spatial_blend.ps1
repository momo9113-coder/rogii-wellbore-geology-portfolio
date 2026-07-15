$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Script = Join-Path $Root "src\kaggle_portfolio\rogii_spatial_blend.py"

python $Script @args
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
