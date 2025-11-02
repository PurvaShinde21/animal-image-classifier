param(
  [Parameter(Mandatory=$true)][string]$Bucket,
  [string]$Region = "us-east-1",
  [string]$Prefix = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

Push-Location (Resolve-Path "$PSScriptRoot/..")
try {
  if (-not (Test-Path "models/animal_cnn.tflite")) { throw "Missing models/animal_cnn.tflite. Run scripts/train.ps1 first." }
  if (-not (Test-Path "models/labels.json")) { throw "Missing models/labels.json. Run scripts/train.ps1 first." }

  Write-Host "Ensuring bucket s3://$Bucket exists in $Region ..."
  $exists = $false
  try { aws s3 ls "s3://$Bucket" | Out-Null; $exists = $true } catch {}
  if (-not $exists) { aws s3 mb "s3://$Bucket" --region $Region }

  $destTflite = if ($Prefix) { "$Prefix/animal_cnn.tflite" } else { "animal_cnn.tflite" }
  $destLabels = if ($Prefix) { "$Prefix/labels.json" } else { "labels.json" }

  Write-Host "Uploading artifacts..."
  aws s3 cp models/animal_cnn.tflite "s3://$Bucket/$destTflite"
  aws s3 cp models/labels.json "s3://$Bucket/$destLabels"

  Write-Host "Done."
}
finally {
  Pop-Location
}
