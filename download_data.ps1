# Fetch the Credit Card Fraud Detection dataset from Kaggle into data/raw/.
# PowerShell equivalent of download_data.sh, for Windows without Git Bash.
$ErrorActionPreference = "Stop"

$DataDir = "data/raw"
$ZipFile = "$DataDir/creditcardfraud.zip"
$KaggleUrl = "https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud"

if (Test-Path "$DataDir/creditcard.csv") {
    Write-Host "Dataset already present at $DataDir/creditcard.csv - nothing to do."
    exit 0
}

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

Write-Host "Downloading the dataset from Kaggle (~150 MB)..."
# The progress bar makes Invoke-WebRequest an order of magnitude slower.
$previousProgress = $ProgressPreference
$ProgressPreference = "SilentlyContinue"
try {
    Invoke-WebRequest -Uri $KaggleUrl -OutFile $ZipFile
}
finally {
    $ProgressPreference = $previousProgress
}

Write-Host "Extracting..."
Expand-Archive -Path $ZipFile -DestinationPath $DataDir -Force
Remove-Item $ZipFile

if (-not (Test-Path "$DataDir/creditcard.csv")) {
    throw "Archive did not contain creditcard.csv - download it manually from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
}

Write-Host "Done - dataset available at $DataDir/creditcard.csv"
