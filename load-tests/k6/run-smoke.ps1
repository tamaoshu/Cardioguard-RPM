param(
    [string]$BaseUrl = "http://localhost:8080",
    [int]$Vus = 3,
    [string]$Duration = "30s"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$results = Join-Path $root "results"
New-Item -ItemType Directory -Force -Path $results | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$export = Join-Path $results "smoke-$stamp.json"

$env:BASE_URL = $BaseUrl
k6 run `
  --summary-export $export `
  -e "VUS=$Vus" `
  -e "DURATION=$Duration" `
  (Join-Path $PSScriptRoot "scenarios\smoke.js")
