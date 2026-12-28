param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("start", "stop", "status", "run")]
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
$Pythonw = Join-Path $Root ".venv\Scripts\pythonw.exe"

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
        ProcessLog = Join-Path $RunDir "web-process.log"
        RunFlag = Join-Path $RunDir "web.enabled"
        Wait    = 120
    }
}
$Cfg = $Services[$Service]
$Account = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$TaskId = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes("$Account|$Root".ToUpperInvariant())).TrimEnd('=').Replace('+', '-').Replace('/', '_')
$TaskName = "EHVision-$Service-$TaskId"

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
        $fullScript = [regex]::Escape((Join-Path $Root $Config.Script))
        if ($cmd -match ('(?:^|\s)"?' + $fullScript + '"?(?:\s|$)')) { return $true }
        # Older launchers passed a relative script path to the project's Python.
        $relativeScript = [regex]::Escape($Config.Script)
        $projectPrefix = $Root.TrimEnd('\') + '\'
        return ([string]$p.ExecutablePath).StartsWith($projectPrefix, [StringComparison]::OrdinalIgnoreCase) -and
               $cmd -match ('(?:^|\s)"?' + $relativeScript + '"?(?:\s|$)')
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

function Write-ProcessLog([string]$Message) {
    Add-Content -LiteralPath $Cfg.ProcessLog -Encoding UTF8 -Value "$(Get-Date -Format o) $Message"
}

switch ($Action) {
    "run" {
        $env:PYTHONUTF8 = "1"
        $env:PYTHONIOENCODING = "utf-8"
        $env:PYTHONFAULTHANDLER = "1"
        $env:PYTHONUNBUFFERED = "1"

        $consecutiveFailures = 0
        while (Test-Path -LiteralPath $Cfg.RunFlag) {
            $listenPid = Get-ListenerPid $Cfg.Port
            if ($listenPid -gt 0) {
                Write-ProcessLog "start blocked: port $($Cfg.Port) in use by PID $listenPid"
                exit 1
            }
            $startedAt = [Diagnostics.Stopwatch]::StartNew()
            try {
                foreach ($path in @($Cfg.Log, $Cfg.ErrLog)) {
                    if (Test-Path -LiteralPath $path) {
                        Move-Item -LiteralPath $path -Destination "$path.previous" -Force
                    }
                }
                $scriptPath = Join-Path $Root $Cfg.Script
                $proc = Start-Process -FilePath $Pythonw -ArgumentList ('"{0}"' -f $scriptPath) `
                    -WorkingDirectory $Root -PassThru -WindowStyle Hidden `
                    -RedirectStandardOutput $Cfg.Log -RedirectStandardError $Cfg.ErrLog
                # Keep the native process handle open so quick exits retain their exit code.
                $null = $proc.Handle
                Set-Content -LiteralPath $Cfg.PidFile -Value $proc.Id -Encoding ASCII
                Write-ProcessLog "started pid=$($proc.Id)"
                $proc.WaitForExit()
                Write-ProcessLog ('pid={0} exited code={1} hex=0x{1:X8}' -f $proc.Id, $proc.ExitCode)
                $proc.Dispose()
            } catch {
                Write-ProcessLog "launcher error: $($_.Exception.Message)"
            } finally {
                Remove-Item -LiteralPath $Cfg.PidFile -ErrorAction SilentlyContinue
            }
            if ($startedAt.Elapsed.TotalSeconds -ge $Cfg.Wait) { $consecutiveFailures = 0 }
            $consecutiveFailures++
            if ($consecutiveFailures -ge 4) {
                Write-ProcessLog 'giving up after four consecutive short runs'
                exit 1
            }
            if (Test-Path -LiteralPath $Cfg.RunFlag) { Start-Sleep -Seconds 5 }
        }
        exit 0
    }

    "start" {
        if (-not (Test-Path -LiteralPath $Pythonw)) {
            Write-Host "ERROR: Python not found: $Pythonw"
            exit 1
        }

        $listenPid = Get-ListenerPid $Cfg.Port
        if ($listenPid -gt 0) {
            if ((Test-OurProcess $listenPid $Cfg) -and (Test-Health $Cfg.Health)) {
                Write-Host "$($Cfg.Label) is already running (PID $listenPid)."
                if ($OpenBrowser) { Start-Process $Cfg.Url }
                exit 0
            }
            if (-not (Test-OurProcess $listenPid $Cfg)) {
                Write-Host "ERROR: port $($Cfg.Port) is already in use by PID $listenPid."
                exit 1
            }
        }

        Write-Host "Starting $($Cfg.Label)..."
        $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if ($listenPid -eq 0 -and (!$task -or $task.State -ne 'Running')) {
            # Launch PowerShell without a console from the GUI interpreter.
            $launch = 'import subprocess,sys; sys.exit(subprocess.call(sys.argv[1:], creationflags=subprocess.CREATE_NO_WINDOW))'
            $powerShell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
            $arguments = '-c "{0}" "{1}" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{2}" -Action run -Service {3}' -f $launch, $powerShell, $PSCommandPath, $Service
            $taskAction = New-ScheduledTaskAction -Execute $Pythonw `
                -Argument $arguments -WorkingDirectory $Root
            $principal = New-ScheduledTaskPrincipal -UserId $Account -LogonType Interactive
            $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
                -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
            Register-ScheduledTask -TaskName $TaskName -Action $taskAction -Principal $principal `
                -Settings $settings -Force | Out-Null
            Set-Content -LiteralPath $Cfg.RunFlag -Value 'enabled' -Encoding ASCII
            Start-ScheduledTask -TaskName $TaskName
        }

        $deadline = (Get-Date).AddSeconds($Cfg.Wait)
        $nextNotice = (Get-Date)
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Seconds 1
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

        Write-Host "ERROR: health check did not succeed within $($Cfg.Wait) seconds."
        Show-LogTail $Cfg.ErrLog
        Show-LogTail $Cfg.ProcessLog
        exit 1
    }

    "stop" {
        Remove-Item -LiteralPath $Cfg.RunFlag -ErrorAction SilentlyContinue
        if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
            Stop-ScheduledTask -TaskName $TaskName
        }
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
        $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Write-Host "$($Cfg.Label)"
        if ($task) { Write-Host "  scheduler: $($task.State)" }
        Write-Host "  port    : $($Cfg.Port)"
        Write-Host "  pid file: $filePid (alive: $alive)"
        Write-Host "  listener: $listenPid"
        Write-Host "  health  : $healthy ($($Cfg.Health))"
        if ($healthy) { exit 0 } else { exit 1 }
    }
}
