param(
    [string]$ProjectRoot = "C:\Users\user\.gemini\antigravity\scratch\tw-chip-rotation",
    [string]$SyncMode = "live"
)

$ErrorActionPreference = "Continue"
$LogDir = Join-Path $ProjectRoot "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Today = Get-Date -Format "yyyy-MM-dd"
$LogFile = Join-Path $LogDir "daily_$Today.log"
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Set-Location $ProjectRoot
"=== [$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Starting TW Chip Rotation Daily Job (mode=$SyncMode) ===" | Out-File -FilePath $LogFile -Append -Encoding utf8
& $PythonExe -m tw_chip_rotation.cli run-all --mode $SyncMode --root $ProjectRoot *>> $LogFile
$ExitCode = $LASTEXITCODE
"=== [$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Finished with exit code $ExitCode ===" | Out-File -FilePath $LogFile -Append -Encoding utf8
exit $ExitCode
