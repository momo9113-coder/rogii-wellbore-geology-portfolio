param(
    [string]$Output = "outputs/submissions/rogii_v003_contact.csv"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
python src/kaggle_portfolio/rogii_contact.py --data-dir (Join-Path $Root "data/raw/rogii-wellbore-geology-prediction") --output (Join-Path $Root $Output)
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
