param(
    [Parameter(Mandatory=$true)]
    [string]$CompetitionSlug,

    [string]$Target = "",
    [string]$IdColumn = "",
    [int]$Cv = 5
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$DataDir = Join-Path $Root "data/raw/$CompetitionSlug"
$Output = Join-Path $Root "outputs/submissions/${CompetitionSlug}_baseline.csv"

if (-not (Test-Path -LiteralPath $DataDir)) {
    throw "Data directory not found: $DataDir"
}

$ArgsList = @(
    (Join-Path $Root "src/kaggle_portfolio/baseline_tabular.py"),
    "--data-dir", $DataDir,
    "--output", $Output,
    "--cv", $Cv
)

if ($Target -ne "") {
    $ArgsList += @("--target", $Target)
}

if ($IdColumn -ne "") {
    $ArgsList += @("--id-column", $IdColumn)
}

python @ArgsList
Write-Host "Baseline submission written to $Output"

