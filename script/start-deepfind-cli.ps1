param(
    [switch]$Restart,
    [switch]$EnableTailscaleServe,
    [switch]$InstallStartup,
    [switch]$RemoveStartup
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$hostAddress = if ($env:DEEPFIND_HOST) { $env:DEEPFIND_HOST } else { "127.0.0.1" }
$port = if ($env:DEEPFIND_PORT) { $env:DEEPFIND_PORT } else { "62000" }
$healthTimeoutSec = if ($env:DEEPFIND_HEALTH_TIMEOUT_SEC) { [int]$env:DEEPFIND_HEALTH_TIMEOUT_SEC } else { 10 }
$startupTimeoutSec = if ($env:DEEPFIND_STARTUP_TIMEOUT_SEC) { [int]$env:DEEPFIND_STARTUP_TIMEOUT_SEC } else { 120 }
$tailscaleTimeoutSec = if ($env:DEEPFIND_TAILSCALE_TIMEOUT_SEC) { [int]$env:DEEPFIND_TAILSCALE_TIMEOUT_SEC } else { 60 }
$stateDir = Join-Path $env:LOCALAPPDATA "DeepFind"
$logDir = Join-Path $stateDir "logs"
$pidFile = Join-Path $stateDir "deepfind-web.pid"
$stdoutLog = Join-Path $logDir "backend.log"
$stderrLog = Join-Path $logDir "backend-error.log"
$taskName = "DeepFind Web"
$powershell = (Get-Command powershell.exe).Source

function Enable-DeepFindTailscaleServe {
    if (-not $EnableTailscaleServe) {
        return
    }

    $tailscaleCommand = Get-Command tailscale.exe -ErrorAction SilentlyContinue
    $tailscale = if ($tailscaleCommand) {
        $tailscaleCommand.Source
    }
    else {
        Join-Path $env:ProgramFiles "Tailscale\tailscale.exe"
    }
    if (-not (Test-Path $tailscale -PathType Leaf)) {
        throw "Tailscale CLI not found. Install Tailscale or start without -EnableTailscaleServe."
    }

    $deadline = [DateTime]::UtcNow.AddSeconds($tailscaleTimeoutSec)
    $lastOutput = $null
    do {
        $lastOutput = & $tailscale serve --bg "--https=$port" $port 2>&1
        if ($LASTEXITCODE -eq 0) {
            Write-Host "Tailscale Serve forwards https://<machine>.<tailnet>.ts.net:$port to http://127.0.0.1:$port."
            return
        }
        Start-Sleep -Seconds 2
    } while ([DateTime]::UtcNow -lt $deadline)

    throw "Failed to configure Tailscale Serve: $($lastOutput -join [Environment]::NewLine)"
}

if ($InstallStartup -and $RemoveStartup) {
    throw "Use either -InstallStartup or -RemoveStartup, not both."
}

if ($RemoveStartup) {
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Host "Removed scheduled task '$taskName'."
    exit 0
}

if ($InstallStartup) {
    $action = New-ScheduledTaskAction `
        -Execute $powershell `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -EnableTailscaleServe" `
        -WorkingDirectory $repoRoot
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
    $settings = New-ScheduledTaskSettingsSet `
        -ExecutionTimeLimit (New-TimeSpan -Days 1) `
        -RestartCount 3 `
        -RestartInterval (New-TimeSpan -Minutes 1)

    Register-ScheduledTask `
        -TaskName $taskName `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Description "Start the DeepFind web backend when the user signs in" `
        -Force | Out-Null

    Start-ScheduledTask -TaskName $taskName
    Write-Host "Registered '$taskName' to start DeepFind at sign-in."
    exit 0
}

if (-not (Test-Path $python -PathType Leaf)) {
    throw "DeepFind virtual environment not found. Run 'uv sync' in $repoRoot first."
}

New-Item -ItemType Directory -Force -Path $stateDir, $logDir | Out-Null

if (Test-Path $pidFile -PathType Leaf) {
    $existingPid = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($existingPid) {
        $existingPid = $existingPid.Trim()
    }
    $existingProcess = if ($existingPid -match "^\d+$") {
        Get-Process -Id $existingPid -ErrorAction SilentlyContinue
    }
    else {
        $null
    }
    if ($existingProcess) {
        # The PID may have been reused by an unrelated process after the backend
        # exited, so verify the command line still points at the backend before
        # treating it as running.
        $existingCommandLine = (Get-CimInstance Win32_Process `
            -Filter "ProcessId=$existingPid" -ErrorAction SilentlyContinue).CommandLine
        if ($existingCommandLine -notmatch 'deepfind\.web_api') {
            Write-Host "Ignoring stale PID file: PID $existingPid is not the DeepFind backend."
            $existingProcess = $null
        }
    }
    if ($existingProcess) {
        if (-not $Restart) {
            Write-Host "DeepFind backend is already running with PID $existingPid."
            Enable-DeepFindTailscaleServe
            exit 0
        }
        Stop-Process -InputObject $existingProcess
        for ($attempt = 0; $attempt -lt 100; $attempt++) {
            if (-not (Get-Process -Id $existingPid -ErrorAction SilentlyContinue)) {
                break
            }
            Start-Sleep -Milliseconds 100
        }
        if (Get-Process -Id $existingPid -ErrorAction SilentlyContinue) {
            throw "DeepFind backend PID $existingPid did not stop."
        }
    }
    Remove-Item $pidFile -Force
}

try {
    $health = Invoke-RestMethod `
        -Uri "http://127.0.0.1:$port/api/health" `
        -TimeoutSec $healthTimeoutSec
    if ($health.ok -eq $true -and $health.service -eq "deepfind-web") {
        if ($Restart) {
            throw "DeepFind is responding on port $port, but its PID is not tracked in $pidFile. Stop that process explicitly before restarting."
        }
        Write-Host "DeepFind backend is already responding at http://127.0.0.1:$port."
        Enable-DeepFindTailscaleServe
        exit 0
    }
}
catch {
}

$backend = Start-Process `
    -FilePath $python `
    -ArgumentList "-m", "deepfind.web_api", "--host", $hostAddress, "--port", $port `
    -WorkingDirectory $repoRoot `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -WindowStyle Hidden `
    -PassThru
$backend.Id | Set-Content $pidFile

$deadline = [DateTime]::UtcNow.AddSeconds($startupTimeoutSec)
while ([DateTime]::UtcNow -lt $deadline) {
    try {
        $health = Invoke-RestMethod `
            -Uri "http://127.0.0.1:$port/api/health" `
            -TimeoutSec $healthTimeoutSec
        if ($health.ok -eq $true -and $health.service -eq "deepfind-web") {
            Write-Host "DeepFind backend started with PID $($backend.Id) at http://${hostAddress}:$port."
            Write-Host "Logs: $stdoutLog and $stderrLog"
            Enable-DeepFindTailscaleServe
            exit 0
        }
    }
    catch {
        $backend.Refresh()
        if ($backend.HasExited) {
            break
        }
    }
    Start-Sleep -Milliseconds 500
}

Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
throw "DeepFind backend failed to start. Check $stdoutLog and $stderrLog."
