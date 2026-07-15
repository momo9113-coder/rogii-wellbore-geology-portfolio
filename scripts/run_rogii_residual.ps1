param(
    [ValidateSet("validate", "submit", "both")]
    [string]$Mode = "both",
    [int]$MaxWells = 0,
    [int]$Stride = 5,
    [int]$Folds = 3,
    [int]$Rounds = 600
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$DataDir = Join-Path $Root "data/raw/rogii-wellbore-geology-prediction"
$Output = Join-Path $Root "outputs/submissions/rogii_v003_xgb.csv"
$Report = Join-Path $Root "reports/rogii_residual_validation.json"
$PerWell = Join-Path $Root "reports/rogii_residual_per_well.csv"

$ArgsList = @(
    "src/kaggle_portfolio/rogii_residual.py",
    "--data-dir", $DataDir,
    "--mode", $Mode,
    "--stride", $Stride,
    "--folds", $Folds,
    "--rounds", $Rounds,
    "--report", $Report,
    "--per-well-report", $PerWell,
    "--output", $Output
)

if ($MaxWells -gt 0) {
    $ArgsList += @("--max-wells", $MaxWells)
}

python @ArgsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
