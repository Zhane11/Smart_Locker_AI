# Cài chương trình trực train (laptop_agent.py) chạy ẩn mỗi khi đăng nhập Windows.
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\registration\install_train_agent.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File training\registration\install_train_agent.ps1 -Remove
# Nhật ký: training\registration\state\agent.log ; log từng lượt train: state\logs\<mã yêu cầu>.log
param([switch]$Remove)
$ErrorActionPreference = 'Stop'
$TaskName = 'SmartLocker-Train-Agent'

if ($Remove) {
    & schtasks.exe /End /TN $TaskName 2>$null | Out-Null
    & schtasks.exe /Delete /TN $TaskName /F
    Write-Output "Đã gỡ tác vụ $TaskName. (Lượt train đang chạy, nếu có, cũng đã dừng.)"
    return
}

$Here = $PSScriptRoot
$PyW = Join-Path $Here '..\objects\venv_train\Scripts\pythonw.exe' | Resolve-Path
$Agent = Join-Path $Here 'laptop_agent.py'
$TaskUser = "$env:USERDOMAIN\$env:USERNAME"

$action = New-ScheduledTaskAction -Execute $PyW -Argument ('"' + $Agent + '"') -WorkingDirectory $Here
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $TaskUser
$principal = New-ScheduledTaskPrincipal -UserId $TaskUser -LogonType Interactive -RunLevel Limited
# không giới hạn thời gian chạy; chết thì Windows mở lại sau 1 phút; chạy cả khi dùng pin
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $TaskName
Write-Output "Đã cài và chạy $TaskName (tự chạy ẩn mỗi lần đăng nhập). Gỡ: thêm -Remove."
