param(
    [string]$ProjectRoot = "",
    [string]$HealthUrl = "",
    [string]$ProductionOrigin = "",
    [switch]$RequireProductionSecurity,
    [switch]$RequireFullDemo,
    [switch]$Json,
    [switch]$FailOnError
)

$ErrorActionPreference = "Stop"

if (-not $ProjectRoot) {
    $ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
}

$preflight = Join-Path $ProjectRoot "code\app_with_analysis\deployment_preflight.py"
if (-not (Test-Path $preflight)) {
    Write-Host "[ERROR] Cannot find deployment_preflight.py at $preflight" -ForegroundColor Red
    exit 1
}

$argsList = @(
    $preflight,
    "--project-root", $ProjectRoot
)

if ($HealthUrl) {
    $argsList += @("--health-url", $HealthUrl)
}
if ($ProductionOrigin) {
    $argsList += @("--production-origin", $ProductionOrigin)
}
if ($RequireProductionSecurity) {
    $argsList += "--require-production-security"
}
if ($RequireFullDemo) {
    $argsList += "--require-full-demo"
}
if ($Json) {
    $argsList += "--json"
}
if ($FailOnError) {
    $argsList += "--fail-on-error"
}

Write-Host "[CHECK] Running remote deployment preflight..." -ForegroundColor Cyan
python @argsList
exit $LASTEXITCODE
