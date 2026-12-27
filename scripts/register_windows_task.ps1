# 註冊 Windows Task Scheduler 每日台股盤後自動更新與產出決策報告
# 16:45 初版快報（三大法人與外資期貨未平倉已公布）
# 20:45 完整定案（融資融券與借券完整版已公布）
param(
    [string]$ProjectRoot = "C:\Users\user\.gemini\antigravity\scratch\tw-chip-rotation",
    [string]$SyncMode = "live"
)

$ErrorActionPreference = "Stop"
$RunnerScript = Join-Path $ProjectRoot "scripts\run_daily_job.ps1"
if (-not (Test-Path $RunnerScript)) {
    throw "Runner script not found: $RunnerScript"
}

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -RunOnlyIfNetworkAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 20)

$Principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

$Slots = @(
    @{ Name = "TWChipRotation_1645"; Time = "16:45"; Desc = "Daily Taiwan Chip Rotation Post-Market Report (16:45 Initial)" },
    @{ Name = "TWChipRotation_2045"; Time = "20:45"; Desc = "Daily Taiwan Chip Rotation Post-Market Report (20:45 Complete Margin/Short)" }
)

foreach ($Slot in $Slots) {
    $ArgStr = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$RunnerScript`" -ProjectRoot `"$ProjectRoot`" -SyncMode `"$SyncMode`""
    $Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $ArgStr -WorkingDirectory $ProjectRoot
    $Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $Slot.Time
    Register-ScheduledTask -TaskName $Slot.Name -Action $Action -Trigger $Trigger -Settings $Settings -Principal $Principal -Description $Slot.Desc -Force | Out-Null
    Write-Host "Registered scheduled task: $($Slot.Name) at $($Slot.Time) (Mon-Fri)"
}

Get-ScheduledTask -TaskName "TWChipRotation_*" | Select-Object TaskName, State, @{Name="NextRunTime";Expression={(Get-ScheduledTaskInfo -TaskName $_.TaskName).NextRunTime}} | Format-Table -AutoSize
