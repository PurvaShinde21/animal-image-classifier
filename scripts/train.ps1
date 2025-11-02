param(
  [string]$PythonExe = "python",
  [int]$Epochs = 0
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

# Move to repo root
Push-Location (Resolve-Path "$PSScriptRoot/..")

try {
  # Ensure venv
  if (-not (Test-Path ".venv/Scripts/Activate.ps1")) {
    Write-Host "Creating venv and installing dependencies..."
    & $PythonExe -m venv .venv
    . .venv/Scripts/Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
  } else {
    . .venv/Scripts/Activate.ps1
  }

  if ($Epochs -gt 0) { $env:EPOCHS = "$Epochs" }

  Write-Host "Training model..."
  python src/animal_classifier/train.py
}
finally {
  Pop-Location
}
