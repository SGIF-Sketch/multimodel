$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
& (Join-Path $root "open_platform.ps1") @args
