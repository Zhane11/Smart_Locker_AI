$ErrorActionPreference = 'Stop'
$TaskName = 'SmartLocker-Pi-Backup'
$HiddenLauncher = Join-Path $PSScriptRoot 'launch_backup_hidden.vbs'
$WScript = Join-Path $env:WINDIR 'System32\wscript.exe'

$TaskRun = '"' + $WScript + '" //B //NoLogo "' + $HiddenLauncher + '"'
$TaskUser = "$env:USERDOMAIN\$env:USERNAME"

# Run only in the current user's interactive session. A 15-minute schedule
# naturally retries after login, network changes, or Tailscale reconnection.
& schtasks.exe /Create /SC MINUTE /MO 15 /TN $TaskName /TR $TaskRun /RU $TaskUser /IT /F
if ($LASTEXITCODE -ne 0) { throw "schtasks failed to register $TaskName (exit $LASTEXITCODE)" }

# Priority 7 = below normal.
# The action is wscript //B + a VBS launcher, so no console window ever appears.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 1) -Priority 7
Set-ScheduledTask -TaskName $TaskName -Settings $settings | Out-Null

& schtasks.exe /Run /TN $TaskName
if ($LASTEXITCODE -ne 0) { throw "Could not start scheduled task $TaskName (exit $LASTEXITCODE)" }
Write-Output "Installed and started scheduled task: $TaskName (every 15 minutes while you are signed in)."
