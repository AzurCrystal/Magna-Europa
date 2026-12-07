param(
    [string]$Checkpoint = "checkpoints\poland_1939_latest.pt",
    [int]$Port = 8080,
    [int]$PolicyPort = 8090
)

Set-Location $PSScriptRoot
$policyProc = $null
if (Test-Path $Checkpoint) {
    Write-Host "Starting NN Policy Server ($Checkpoint) on port $PolicyPort..." -ForegroundColor Cyan
    $env:PYTHONPATH = "$PSScriptRoot\python"
    $policyProc = Start-Process -FilePath "$PSScriptRoot\.venv\Scripts\python.exe" `
        -ArgumentList @("-m", "me_rl.policy_server", "--scenario", "data\poland_1939.bin", "--checkpoint", $Checkpoint, "--port", "$PolicyPort") `
        -PassThru -NoNewWindow
    Start-Sleep -Seconds 2
} else {
    Write-Host "No checkpoint found at $Checkpoint — running with Rust Fog-of-War Bot fallback." -ForegroundColor Yellow
}

try {
    Write-Host "Starting Rust Sim & Web 2D Client at http://127.0.0.1:$Port ..." -ForegroundColor Green
    & "$PSScriptRoot\target\release\me-server.exe" --scenario "data\poland_1939.bin" --web-dir "web" --port "$Port" --policy-url "http://127.0.0.1:$PolicyPort/act"
} finally {
    if ($policyProc -and -not $policyProc.HasExited) {
        Stop-Process -Id $policyProc.Id -Force
    }
}
