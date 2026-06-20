$ErrorActionPreference = "Stop"

$Competition = "rogii-wellbore-geology-prediction"
$Root = Split-Path -Parent $PSScriptRoot
$DataDir = Join-Path $Root "data/raw/$Competition"

New-Item -ItemType Directory -Path $DataDir -Force | Out-Null

Write-Host "Downloading ROGII files to $DataDir"
Write-Host "If this fails with 403, open the competition page and accept the rules first:"
Write-Host "https://www.kaggle.com/competitions/$Competition"

python -m kaggle competitions download -c $Competition -p $DataDir -o

$ZipFiles = Get-ChildItem -LiteralPath $DataDir -Filter "*.zip" -File
foreach ($Zip in $ZipFiles) {
    Write-Host "Extracting $($Zip.Name)"
    Expand-Archive -LiteralPath $Zip.FullName -DestinationPath $DataDir -Force
}

python scripts/inspect_rogii_data.py --data-dir $DataDir

