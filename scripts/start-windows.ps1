# Open the interactive studio console in WSL. Use -Browser to start directly in the browser.
[CmdletBinding()]
param(
    [switch]$Browser,
    [ValidateNotNullOrEmpty()][string]$Distribution = 'Ubuntu-24.04',
    [ValidateNotNullOrEmpty()][string]$InstallDirectory,
    [ValidateRange(1, 65535)][int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw 'Install WSL 2 and Ubuntu 24.04 before starting the studio. See the Windows setup guide.'
}

# Keep the WSL directory separate from the command so spaces in paths survive PowerShell quoting.
$directory = if ($InstallDirectory) { $InstallDirectory } else { '~' }
$launcher = if ($InstallDirectory) { './run.sh' } else { './.local/share/videostudio/run.sh' }
$wslArgs = @('--distribution', $Distribution, '--cd', $directory, '--exec')
& wsl.exe @wslArgs test -x $launcher
if ($LASTEXITCODE -ne 0) {
    throw "Could not find the studio in WSL distribution '$Distribution'. For a custom install, specify -InstallDirectory with its Linux path."
}

$studioArgs = @('env', 'HOST=127.0.0.1', "PORT=$Port", 'VIDEOSTUDIO_SOFTWARE_ONLY=1', 'VIDEOSTUDIO_CPU_INFERENCE=1', $launcher)
if (-not $Browser) {
    & wsl.exe @wslArgs @studioArgs
    if ($LASTEXITCODE -ne 0) { throw 'The studio console exited with an error.' }
    return
}

$url = "http://localhost:$Port"
$browser = Start-Job -ScriptBlock {
    param($Url)
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        try {
            $health = Invoke-RestMethod -Uri "$Url/api/health" -TimeoutSec 2
            if ($health.service -eq 'videostudio-ai') {
                Start-Process $Url
                return
            }
        } catch {
            # The server may still be starting.
        }
        Start-Sleep -Seconds 1
    }
    Write-Warning "Windows could not reach the studio at $Url."
} -ArgumentList $url

try {
    Write-Host "Studio URL is $url. Press Ctrl+C to stop the server."
    & wsl.exe @wslArgs @studioArgs --serve
    if ($LASTEXITCODE -ne 0) {
        throw 'The studio exited with an error. Read the output above.'
    }
} finally {
    Receive-Job $browser
    Remove-Job $browser -Force
}
