param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("start", "stop", "status")]
    [string]$Action,

    [Parameter(Mandatory = $true)]
    [ValidateSet("web")]
    [string]$Service,

    [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RunDir = Join-Path $Root ".run"
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Pythonw = Join-Path $Root ".venv\Scripts\pythonw.exe"
$Launcher = if (Test-Path $Pythonw) { $Pythonw } else { $Python }

$Services = @{
    web = [pscustomobject]@{
        Label   = "Web workbench"
        Script  = "webapp\app.py"
        Port    = 8000
        Health  = "http://127.0.0.1:8000/api/status"
        Url     = "http://127.0.0.1:8000"
        PidFile = Join-Path $RunDir "web.pid"
        Log     = Join-Path $RunDir "web.log"
        ErrLog  = Join-Path $RunDir "web.err.log"
        Wait    = 120
    }
}
$Cfg = $Services[$Service]

function Get-ListenerPid([int]$Port) {
    try {
        $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop |
             Select-Object -First 1
        if ($c) { return [int]$c.OwningProcess }
    } catch {}
    try {
        $line = netstat -ano | Select-String ":$Port\s+.*LISTENING" |
                Select-Object -First 1
        if ($line) {
            $parts = ($line.ToString() -split '\s+') | Where-Object { $_ }
            return [int]$parts[-1]
        }
    } catch {}
    return 0
}

function Read-PidFile([string]$Path) {
    if (-not (Test-Path $Path)) { return 0 }
    $raw = Get-Content $Path -ErrorAction SilentlyContinue | Select-Object -First 1
    $n = 0
    if ([int]::TryParse([string]$raw, [ref]$n)) { return $n }
    return 0
}

function Test-OurProcess([int]$ProcessId, $Config) {
    if ($ProcessId -le 0) { return $false }
    try {
        $p = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -ErrorAction Stop
        if (-not $p) { return $false }
        $cmd = [string]$p.CommandLine
        if ($cmd -and ($cmd -like "*$($Config.Script)*" -or
                       $cmd -like "*webapp*app.py*")) {
            return $true
        }
    } catch {}
    return $false
}

function Show-LogTail([string]$Path) {
    if (Test-Path $Path) {
        Write-Host "---- $Path (tail) ----"
        Get-Content -Tail 20 $Path
        Write-Host "-----------------------"
    }
}

function Test-Health([string]$Url) {
    try {
        Invoke-RestMethod -Uri $Url -TimeoutSec 2 | Out-Null
        return $true
    } catch {
        return $false
    }
}

switch ($Action) {
    "start" {
        if (-not (Test-Path $Launcher)) {
            Write-Host "ERROR: Python not found: $Launcher"
            exit 1
        }

        $oldPid = Read-PidFile $Cfg.PidFile
        if ($oldPid -gt 0 -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
            if (Test-OurProcess $oldPid $Cfg) {
                Write-Host "$($Cfg.Label) is already running (PID $oldPid)."
                if ($OpenBrowser) { Start-Process $Cfg.Url }
                exit 0
            }
            Remove-Item $Cfg.PidFile -ErrorAction SilentlyContinue
        }

        $listenPid = Get-ListenerPid $Cfg.Port
        if ($listenPid -gt 0) {
            Write-Host "ERROR: port $($Cfg.Port) is already in use by PID $listenPid."
            Write-Host "Run the stop script first, or check which process owns the port."
            exit 1
        }

        Remove-Item $Cfg.PidFile -ErrorAction SilentlyContinue
        $env:PYTHONUTF8 = "1"
        $env:PYTHONIOENCODING = "utf-8"

        Write-Host "Starting $($Cfg.Label)..."
        Write-Host "  script : $($Cfg.Script)"
        Write-Host "  port   : $($Cfg.Port)"
        Write-Host "  log    : $($Cfg.ErrLog)"

        try {
            $proc = Start-Process -FilePath $Launcher -ArgumentList @($Cfg.Script) `
                -WorkingDirectory $Root -PassThru -WindowStyle Hidden `
                -RedirectStandardOutput $Cfg.Log -RedirectStandardError $Cfg.ErrLog
        } catch {
            Write-Host "ERROR: failed to start process: $($_.Exception.Message)"
            exit 1
        }
        Set-Content -Path $Cfg.PidFile -Value $proc.Id -Encoding ASCII
        Write-Host "PID $($proc.Id) saved to $($Cfg.PidFile)"

        $deadline = (Get-Date).AddSeconds($Cfg.Wait)
        $nextNotice = (Get-Date)
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Seconds 1
            if (-not (Get-Process -Id $proc.Id -ErrorAction SilentlyContinue)) {
                Write-Host "ERROR: process exited before becoming ready."
                Show-LogTail $Cfg.ErrLog
                Remove-Item $Cfg.PidFile -ErrorAction SilentlyContinue
                exit 1
            }
            if (Test-Health $Cfg.Health) {
                Write-Host "$($Cfg.Label) is ready: $($Cfg.Url)"
                if ($OpenBrowser) {
                    Start-Process $Cfg.Url
                }
                exit 0
            }
            if ((Get-Date) -ge $nextNotice) {
                $left = [int](($deadline - (Get-Date)).TotalSeconds)
                Write-Host "  waiting for health check... ($left s left)"
                $nextNotice = (Get-Date).AddSeconds(10)
            }
        }

        Write-Host "Process started (PID $($proc.Id)) but health check is not ready yet."
        Write-Host "It may still be loading models. Check log: $($Cfg.ErrLog)"
        exit 0
    }

    "stop" {
        $stopped = $false
        $pidFromFile = Read-PidFile $Cfg.PidFile
        if ($pidFromFile -gt 0) {
            if (Get-Process -Id $pidFromFile -ErrorAction SilentlyContinue) {
                if (Test-OurProcess $pidFromFile $Cfg) {
                    & taskkill /PID $pidFromFile /T /F | Out-Null
                    $stopped = $true
                } else {
                    Write-Host "PID $pidFromFile does not look like $($Cfg.Label); skipped."
                }
            }
            Remove-Item $Cfg.PidFile -ErrorAction SilentlyContinue
        }

        if (-not $stopped) {
            $listenPid = Get-ListenerPid $Cfg.Port
            if ($listenPid -gt 0) {
                if (Test-OurProcess $listenPid $Cfg) {
                    & taskkill /PID $listenPid /T /F | Out-Null
                    $stopped = $true
                } else {
                    Write-Host "Port $($Cfg.Port) is used by PID $listenPid, which is not $($Cfg.Label); skipped."
                }
            }
        }

        if ($stopped) {
            Write-Host "$($Cfg.Label) stopped."
        } else {
            Write-Host "$($Cfg.Label) is not running."
        }
    }

    "status" {
        $listenPid = Get-ListenerPid $Cfg.Port
        $filePid = Read-PidFile $Cfg.PidFile
        $alive = $false
        if ($filePid -gt 0 -and (Get-Process -Id $filePid -ErrorAction SilentlyContinue)) {
            $alive = $true
        }
        $healthy = Test-Health $Cfg.Health
        Write-Host "$($Cfg.Label)"
        Write-Host "  port    : $($Cfg.Port)"
        Write-Host "  pid file: $filePid (alive: $alive)"
        Write-Host "  listener: $listenPid"
        Write-Host "  health  : $healthy ($($Cfg.Health))"
        if ($healthy) { exit 0 } else { exit 1 }
    }
}
