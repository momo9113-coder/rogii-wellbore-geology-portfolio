param(
    [ValidateSet("validate", "submit", "both")]
    [string]$Mode = "both",
    [string]$Method = "pf_all_mean",
    [int]$MaxWells = 0
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$DataDir = Join-Path $Root "data/raw/rogii-wellbore-geology-prediction"
$Output = Join-Path $Root "outputs/submissions/rogii_v002_particle.csv"
$Report = Join-Path $Root "reports/rogii_alignment_validation.json"
$PerWell = Join-Path $Root "reports/rogii_alignment_per_well.csv"

$ArgsList = @(
    "src/kaggle_portfolio/rogii_alignment.py",
    "--data-dir", $DataDir,
    "--mode", $Mode,
    "--method", $Method,
    "--output", $Output,
    "--report", $Report,
    "--per-well-report", $PerWell
)

if ($MaxWells -gt 0) {
    $ArgsList += @("--max-wells", $MaxWells)
}

python @ArgsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
