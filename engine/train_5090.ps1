param(
    [int]$Updates = 200,
    [int]$SelfplayStart = 12,
    [int]$BcRounds = 8,
    [int]$NumEnvs = 512,
    [int]$StepHours = 4,
    [int]$RolloutSteps = 32,
    [int]$MinibatchSize = 4096,
    [int]$Epochs = 1,
    [string]$Resume = ""
)

Set-Location $PSScriptRoot
$env:PYTHONPATH = "$PSScriptRoot\python"
$argsList = @(
    "-u", "-m", "me_rl.train_ppo",
    "--scenario", "data\poland_1939.bin",
    "--checkpoint-dir", "checkpoints",
    "--updates", "$Updates",
    "--bc-rounds", "$BcRounds",
    "--selfplay-start", "$SelfplayStart",
    "--num-envs", "$NumEnvs",
    "--step-hours", "$StepHours",
    "--rollout-steps", "$RolloutSteps",
    "--minibatch-size", "$MinibatchSize",
    "--epochs", "$Epochs"
)
if ($Resume -ne "") {
    $argsList += @("--resume", $Resume)
}
& "$PSScriptRoot\.venv\Scripts\python.exe" @argsList
