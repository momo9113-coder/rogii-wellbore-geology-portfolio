$ErrorActionPreference = "Stop"

python -m pip install kaggle

$TokenPath = Join-Path $env:USERPROFILE ".kaggle\kaggle.json"
if (-not (Test-Path -LiteralPath $TokenPath)) {
    Write-Host "Kaggle CLI installed, but token is missing."
    Write-Host "Place kaggle.json at: $TokenPath"
    exit 1
}

python -m kaggle competitions list
