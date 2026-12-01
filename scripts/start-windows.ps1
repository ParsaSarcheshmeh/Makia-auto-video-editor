# Start the default Ubuntu 24.04 WSL installation and open the Windows browser.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw 'Install WSL 2 and Ubuntu 24.04 before starting the studio. See the Windows setup guide.'
}

$distribution = 'Ubuntu-24.04'
& wsl.exe --distribution $distribution --cd '~' --exec test -x ./.local/share/videostudio/run.sh
if ($LASTEXITCODE -ne 0) {
    throw 'Install MakiaAutoVideo in Ubuntu-24.04 at the default location before starting the studio.'
}

$url = 'http://localhost:8000'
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
    & wsl.exe --distribution $distribution --cd '~' --exec env HOST=127.0.0.1 PORT=8000 VIDEOSTUDIO_SOFTWARE_ONLY=1 VIDEOSTUDIO_CPU_INFERENCE=1 ./.local/share/videostudio/run.sh
    if ($LASTEXITCODE -ne 0) {
        throw 'The studio exited with an error. Read the output above.'
    }
} finally {
    Receive-Job $browser
    Remove-Job $browser -Force
}
