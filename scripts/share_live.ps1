<#
Share the real app for a while, for example in an interview:

    powershell -ExecutionPolicy Bypass -File scripts\share_live.ps1

Starts the app on this computer with the question limits on, opens a free Cloudflare tunnel to
it and prints the link. Press Enter to stop both. Anyone with the link can use it until then.
Needs the two keys in .env, and cloudflared: winget install Cloudflare.cloudflared
#>
param([int]$Port = 8765, [int]$PerVisitor = 30, [int]$PerDay = 150)
$ErrorActionPreference = 'Stop'

$root = Split-Path $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw "No .venv here. See Quick start in README.md." }

$found = Get-Command cloudflared -ErrorAction SilentlyContinue
$cloudflared = if ($found) { $found.Source } else { "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe" }
if (-not (Test-Path $cloudflared)) { throw 'cloudflared is missing. Run: winget install Cloudflare.cloudflared' }

$keys = if (Test-Path "$root\.env") { Get-Content "$root\.env" } else { @() }
foreach ($name in 'GEMINI_API_KEY', 'SARVAM_API_KEY') {
    if (-not ($keys -match "^$name=.+")) { throw "$name is missing from .env." }
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $Port is in use. Try: -Port $($Port + 1)"
}

$settings = @{
    LLM_BACKEND = 'gemini'; ASR_ENGINE = 'sarvam'; TTS_ENGINE = 'sarvam'
    QUESTIONS_PER_VISITOR = "$PerVisitor"; QUESTIONS_PER_DAY = "$PerDay"; IDLE_CLOSE_S = '600'
}
$before = @{}
$logs = Join-Path $env:TEMP "grounded-voice-$PID"
New-Item -ItemType Directory -Force $logs | Out-Null
$app = $tunnel = $null

function Wait-Until([scriptblock]$Ready, $Process, [int]$Seconds, [string]$What, [string]$Log) {
    $end = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $end) {
        if ($Process.HasExited) { Get-Content $Log -Tail 15; throw "$What stopped. Its last lines are above." }
        $value = & $Ready
        if ($value) { return $value }
        Start-Sleep -Milliseconds 500
    }
    throw "$What was not ready after $Seconds s. See $Log"
}

try {
    foreach ($name in $settings.Keys) {
        $before[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name, $settings[$name])
    }
    Write-Host 'Starting the app. This takes about half a minute.'
    # Only this computer can reach the port; visitors come through the tunnel.
    $app = Start-Process $python "-m uvicorn app.server:app --host 127.0.0.1 --port $Port" `
        -WorkingDirectory $root -NoNewWindow -PassThru `
        -RedirectStandardOutput "$logs\app.out.log" -RedirectStandardError "$logs\app.log"
    $null = Wait-Until -Process $app -Seconds 180 -What 'The app' -Log "$logs\app.log" -Ready {
        try { (Invoke-WebRequest "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch { $false }
    }

    $tunnel = Start-Process $cloudflared "tunnel --no-autoupdate --url http://127.0.0.1:$Port" `
        -NoNewWindow -PassThru `
        -RedirectStandardOutput "$logs\tunnel.out.log" -RedirectStandardError "$logs\tunnel.log"
    $link = Wait-Until -Process $tunnel -Seconds 60 -What 'The tunnel' -Log "$logs\tunnel.log" -Ready {
        $text = Get-Content "$logs\tunnel.log" -Raw -ErrorAction SilentlyContinue
        if ($text -match 'Registered tunnel connection' -and
            $text -match 'https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com') { $Matches[0] }
    }

    # A name that is opened before it exists stays "not found" for a while, so ask Cloudflare's
    # own name server, which does not remember misses, before showing the link.
    Write-Host 'Waiting for the link to work.'
    $server = try { (Resolve-DnsName trycloudflare.com -Type NS -DnsOnly -ErrorAction Stop | Where-Object NameHost)[0].NameHost } catch { '1.1.1.1' }
    $end = (Get-Date).AddSeconds(60)
    $found = $false
    while (-not $found -and (Get-Date) -lt $end) {
        $found = try { [bool](Resolve-DnsName ([uri]$link).Host -Server $server -Type A -DnsOnly -ErrorAction Stop) } catch { $false }
        if (-not $found) { Start-Sleep -Seconds 1 }
    }

    Write-Host "`n    $link`n" -ForegroundColor Green
    if ($found) { Write-Host 'Live now.' }
    else { Write-Host 'The app is running, but the link could not be checked. Give it a minute before opening it.' }
    Write-Host "Limits: $PerVisitor questions for each visitor and $PerDay in all, a day. Log: $logs\app.log"
    $null = Read-Host 'Press Enter to stop'
}
finally {
    foreach ($process in $tunnel, $app) {
        # /T, because the .venv python starts the real one as a child.
        if ($process -and -not $process.HasExited) { & taskkill.exe /PID $process.Id /T /F | Out-Null }
    }
    foreach ($name in $before.Keys) { [Environment]::SetEnvironmentVariable($name, $before[$name]) }
    Write-Host 'Stopped. The link no longer works.'
}
