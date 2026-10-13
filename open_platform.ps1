param(
    [int[]]$Ports = @(5000),
    [int]$StartupTimeoutSec = 40,
    [switch]$NoBrowser,
    [switch]$NoPortCleanup,
    [switch]$ReuseExisting
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$AppDir = Join-Path $RootDir "code\app_with_analysis"
$LogDir = Join-Path $RootDir "data\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Resolve-PlatformPython {
    # Windows can resolve "python" differently in PowerShell and Start-Process.
    # Resolve an absolute executable and verify the core runtime before launch.
    $candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($env:MULTIMODEL_PYTHON)) {
        $candidates += $env:MULTIMODEL_PYTHON
    }
    else {
        $venvPython = Join-Path $RootDir ".venv\Scripts\python.exe"
        if (Test-Path -LiteralPath $venvPython) { $candidates += $venvPython }
        $launcher = Get-Command py -ErrorAction SilentlyContinue
        if ($launcher) {
            try {
                $resolved = & $launcher.Source -3.10 -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $resolved) { $candidates += "$resolved".Trim() }
            }
            catch { }
        }
        $pathPython = Get-Command python -ErrorAction SilentlyContinue
        if ($pathPython) { $candidates += $pathPython.Source }
    }
    $probe = "import importlib.util,sys; modules=['flask','flask_socketio','brainflow','cv2','mediapipe','numpy','pandas','sklearn','joblib','openpyxl']; sys.exit(0 if all(importlib.util.find_spec(m) for m in modules) else 1)"
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
        try {
            & $candidate -c $probe *> $null
            if ($LASTEXITCODE -eq 0) { return (Resolve-Path -LiteralPath $candidate).Path }
        }
        catch { }
    }
    throw "No Python environment with the project dependencies was found. Install requirements.txt with Python 3.10, or set MULTIMODEL_PYTHON to the configured python.exe path."
}

function Get-PortProcessIds {
    param([int]$Port)

    try {
        @(Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty OwningProcess -Unique)
    }
    catch {
        @()
    }
}

function Test-PortOpen {
    param(
        [int]$Port,
        [int]$TimeoutMs = 500
    )

    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne($TimeoutMs, $false)) {
            return $false
        }
        $client.EndConnect($async)
        return $true
    }
    catch {
        return $false
    }
    finally {
        $client.Close()
    }
}

function Test-PlatformHttp {
    param([int]$Port)

    try {
        $url = "http://127.0.0.1:$Port/"
        $response = Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 3
        return ($response.StatusCode -eq 200 -and $response.Content -match "OpenBCI")
    }
    catch {
        return $false
    }
}

function Test-ProjectProcess {
    param([int]$ProcessId)

    try {
        $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction Stop
        if ($null -eq $processInfo) {
            return $false
        }

        $commandLine = [string]$processInfo.CommandLine
        $executable = [string]$processInfo.ExecutablePath
        $commandLineLower = $commandLine.ToLowerInvariant()
        $executableName = [System.IO.Path]::GetFileName($executable).ToLowerInvariant()
        $rootLower = $RootDir.ToLowerInvariant()
        $appLower = $AppDir.ToLowerInvariant()

        $isPython = $executableName -in @("python.exe", "pythonw.exe")
        $mentionsProject = $commandLineLower.Contains($rootLower) -or $commandLineLower.Contains($appLower)
        $mentionsApp = $commandLineLower.Contains("app.py") -and $commandLineLower.Contains("app_with_analysis")

        return ($isPython -and ($mentionsProject -or $mentionsApp))
    }
    catch {
        return $false
    }
}

function Test-PythonProcess {
    param([int]$ProcessId)

    try {
        $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction Stop
        if ($null -eq $processInfo) {
            return $false
        }
        $executableName = [System.IO.Path]::GetFileName([string]$processInfo.ExecutablePath).ToLowerInvariant()
        return ($executableName -in @("python.exe", "pythonw.exe"))
    }
    catch {
        return $false
    }
}

function Save-PlatformPid {
    param([int]$Port)

    $owner = Get-PortProcessIds -Port $Port | Select-Object -First 1
    if ($owner) {
        Set-Content -Path (Join-Path $LogDir "platform_$Port.pid") -Value $owner -Encoding ASCII
    }
}

function Stop-StaleProjectServerOnPort {
    param([int]$Port)

    if ($NoPortCleanup) {
        return
    }

    if (Test-PlatformHttp -Port $Port) {
        return
    }

    $pidFile = Join-Path $LogDir "platform_$Port.pid"
    $markedIds = @()
    $candidateIds = @()
    if (Test-Path $pidFile) {
        try {
            $markedIds += [int](Get-Content -Path $pidFile -Raw)
            $candidateIds += $markedIds
        }
        catch {
        }
    }
    $candidateIds += Get-PortProcessIds -Port $Port
    $candidateIds = @($candidateIds | Where-Object { $_ -gt 0 } | Select-Object -Unique)

    foreach ($processId in $candidateIds) {
        $ownsPort = (Get-PortProcessIds -Port $Port) -contains $processId
        if (-not $ownsPort) {
            continue
        }

        $fromPidFile = $markedIds -contains $processId
        $safeToStop = (Test-ProjectProcess -ProcessId $processId) -or ($fromPidFile -and (Test-PythonProcess -ProcessId $processId))

        if ($safeToStop) {
            Write-Host "[CLEAN] Stopping stale platform process $processId on port $Port" -ForegroundColor Yellow
            Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 500
        }
    }
}

function Open-PlatformBrowser {
    param([int]$Port)

    $url = "http://127.0.0.1:$Port/"
    Write-Host "[OK] Platform is ready: $url" -ForegroundColor Green
    if (-not $NoBrowser) {
        Start-Process $url
    }
}

if (-not (Test-Path (Join-Path $AppDir "app.py"))) {
    Write-Host "[ERROR] Cannot find app.py under $AppDir" -ForegroundColor Red
    exit 1
}

foreach ($port in $Ports) {
    if (Test-PlatformHttp -Port $port) {
        $pidFile = Join-Path $LogDir "platform_$port.pid"
        $markedIds = @()
        if (Test-Path $pidFile) {
            try {
                $markedIds += [int](Get-Content -Path $pidFile -Raw)
            }
            catch {
            }
        }

        $owners = @(Get-PortProcessIds -Port $port | Where-Object { $_ -gt 0 } | Select-Object -Unique)
        $restartableOwners = @()
        foreach ($processId in $owners) {
            $fromPidFile = $markedIds -contains $processId
            if ((Test-ProjectProcess -ProcessId $processId) -or ($fromPidFile -and (Test-PythonProcess -ProcessId $processId))) {
                $restartableOwners += $processId
            }
        }

        if ((-not $ReuseExisting) -and (-not $NoPortCleanup) -and $restartableOwners.Count -gt 0) {
            foreach ($processId in $restartableOwners) {
                Write-Host "[RESTART] Restarting platform process $processId on port $port" -ForegroundColor Yellow
                Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
            }
            Start-Sleep -Milliseconds 800
            continue
        }
        else {
            Write-Host "[OK] Existing platform service found on port $port" -ForegroundColor Green
            Save-PlatformPid -Port $port
            Open-PlatformBrowser -Port $port
            exit 0
        }
    }
}

foreach ($port in $Ports) {
    Stop-StaleProjectServerOnPort -Port $port
}

$portToUse = $null
foreach ($port in $Ports) {
    if (-not (Test-PortOpen -Port $port)) {
        $portToUse = $port
        break
    }
}

if ($null -eq $portToUse) {
    Write-Host "[ERROR] None of the configured ports are free: $($Ports -join ', ')" -ForegroundColor Red
    Write-Host "Close the old server window or run: Get-NetTCPConnection -LocalPort 5000"
    exit 1
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$stdoutLog = Join-Path $LogDir "platform_$portToUse`_$stamp.stdout.log"
$stderrLog = Join-Path $LogDir "platform_$portToUse`_$stamp.stderr.log"

Write-Host "[START] Starting platform on port $portToUse ..." -ForegroundColor Cyan
$pythonExecutable = Resolve-PlatformPython
Write-Host "[PYTHON] $pythonExecutable" -ForegroundColor Cyan
Write-Host "[LOG] stdout: $stdoutLog"
Write-Host "[LOG] stderr: $stderrLog"

$oldPort = $env:PORT
$oldHost = $env:HOST
$oldPythonUnbuffered = $env:PYTHONUNBUFFERED
$oldProjectRoot = $env:MULTIMODEL_PROJECT_ROOT
$oldBackendDeviceEnabled = $env:BACKEND_DEVICE_ENABLED
$oldPythonUtf8 = $env:PYTHONUTF8
try {
    $env:PORT = "$portToUse"
    $env:HOST = "127.0.0.1"
    $env:PYTHONUNBUFFERED = "1"
    $env:PYTHONUTF8 = "1"
    $env:MULTIMODEL_PROJECT_ROOT = $RootDir
    if ([string]::IsNullOrWhiteSpace($env:BACKEND_DEVICE_ENABLED)) {
        $env:BACKEND_DEVICE_ENABLED = "1"
    }
    $process = Start-Process -FilePath $pythonExecutable `
        -ArgumentList @(('"' + (Join-Path $AppDir "app.py") + '"')) `
        -WorkingDirectory $AppDir `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdoutLog `
        -RedirectStandardError $stderrLog `
        -PassThru
    Set-Content -Path (Join-Path $LogDir "platform_$portToUse.pid") -Value $process.Id -Encoding ASCII
}
finally {
    $env:PORT = $oldPort
    $env:HOST = $oldHost
    $env:PYTHONUNBUFFERED = $oldPythonUnbuffered
    $env:MULTIMODEL_PROJECT_ROOT = $oldProjectRoot
    $env:BACKEND_DEVICE_ENABLED = $oldBackendDeviceEnabled
    $env:PYTHONUTF8 = $oldPythonUtf8
}

$deadline = (Get-Date).AddSeconds($StartupTimeoutSec)
while ((Get-Date) -lt $deadline) {
    if (Test-PlatformHttp -Port $portToUse) {
        Save-PlatformPid -Port $portToUse
        Open-PlatformBrowser -Port $portToUse
        exit 0
    }

    if ($process.HasExited) {
        Write-Host "[ERROR] Platform process exited early. Exit code: $($process.ExitCode)" -ForegroundColor Red
        break
    }

    Start-Sleep -Milliseconds 700
}

Write-Host "[ERROR] Platform did not become ready within $StartupTimeoutSec seconds." -ForegroundColor Red
Write-Host "[DETAIL] Last stderr lines:" -ForegroundColor Yellow
if (Test-Path $stderrLog) {
    Get-Content -Path $stderrLog -Tail 40
}
Write-Host "[DETAIL] Last stdout lines:" -ForegroundColor Yellow
if (Test-Path $stdoutLog) {
    Get-Content -Path $stdoutLog -Tail 40
}
exit 1
