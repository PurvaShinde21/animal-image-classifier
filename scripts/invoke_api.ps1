param(
  [Parameter(Mandatory=$true)][string]$ApiUrl,
  [Parameter(Mandatory=$true)][string]$ImagePath
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

if (-not (Test-Path $ImagePath)) { throw "Image not found: $ImagePath" }

# Read and base64-encode image
[byte[]]$bytes = [System.IO.File]::ReadAllBytes((Resolve-Path $ImagePath))
$img64 = [System.Convert]::ToBase64String($bytes)
$body = @{ image_b64 = $img64 } | ConvertTo-Json -Compress

Write-Host "POST $ApiUrl/predict"
$response = Invoke-RestMethod -Method POST -Uri "$ApiUrl/predict" -ContentType 'application/json' -Body $body
$response | ConvertTo-Json -Depth 5
