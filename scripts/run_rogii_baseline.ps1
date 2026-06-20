$ErrorActionPreference = "Stop"

$Competition = "rogii-wellbore-geology-prediction"
$Root = Split-Path -Parent $PSScriptRoot
$DataDir = Join-Path $Root "data/raw/$Competition"
$Output = Join-Path $Root "outputs/submissions/rogii_tvt_input_interpolation.csv"

python src/kaggle_portfolio/rogii_baseline.py --data-dir $DataDir --output $Output
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "ROGII baseline submission written to $Output"
