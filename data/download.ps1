# PowerShell downloader for Windows
# Mirrors data/download.sh behavior
Set-StrictMode -Version Latest
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location (Resolve-Path (Join-Path $scriptDir '..'))
New-Item -ItemType Directory -Path data -Force | Out-Null
New-Item -ItemType Directory -Path data_unsw -Force | Out-Null
Write-Output "Downloading NSL-KDD ..."
try {
    Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt' -OutFile data\KDDTrain+.txt -UseBasicParsing -ErrorAction Stop
    Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt'  -OutFile data\KDDTest+.txt  -UseBasicParsing -ErrorAction Stop
} catch {
    Write-Error "Failed to download NSL-KDD: $($_.Exception.Message)"
}
Write-Output "Downloading UNSW-NB15 ..."
try {
    Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv' -OutFile data_unsw\train.csv -UseBasicParsing -ErrorAction Stop
    Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv' -OutFile data_unsw\test.csv  -UseBasicParsing -ErrorAction Stop
} catch {
    Write-Error "Failed to download UNSW-NB15: $($_.Exception.Message)"
}
Write-Output "Done. Files:" 
Get-ChildItem -Path data\KDDTrain+.txt,data\KDDTest+.txt,data_unsw\train.csv,data_unsw\test.csv -ErrorAction SilentlyContinue | ForEach-Object { Write-Output $_.FullName }
