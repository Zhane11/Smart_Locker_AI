param(
    [switch]$InstallTask,
    [switch]$TestNotification
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$BackupRoot = Join-Path $ProjectRoot 'instance\pi_backup'
$ScriptMarker = Join-Path $BackupRoot '.managed-by-smart-locker-backup'
$LogDir = Join-Path $BackupRoot 'logs'
$ArchiveDir = Join-Path $BackupRoot 'archives'
$TaskName = 'SmartLocker-Pi-Backup'
$TargetDatabase = 'smart_locker_pi_backup'
$MarkerTable = '__pi_backup_managed_marker'
$RemotePython = '/home/pi/Smart_Locker_AI/venv/bin/python'
$RemoteHelper = '/home/pi/Smart_Locker_AI/scripts/backup/export_pi_backup.py'
$RemoteArchive = $null
$StageDir = $null
$PendingArchive = $null
$FingerprintFile = Join-Path $BackupRoot 'last_fingerprint.txt'
$KeepAllDays = 30   # daily archives newer than this are all kept; older ones keep one per month
# Windows notification when backups keep failing while the Pi is reachable (a Pi that is
# off is normal and never counts). State lives outside the repo, texts in a UTF-8 file.
$HealthFile = Join-Path $env:LOCALAPPDATA 'SmartLocker\pi_backup_health.json'
$NotifyTextFile = Join-Path $PSScriptRoot 'backup_notify_vi.json'
$NotifyAfterFailures = 3     # 3 runs = about 45 minutes
$NotifyRepeatHours = 24
$Mutex = New-Object System.Threading.Mutex($false, 'Local\SmartLockerPiBackup')

function Write-BackupLog([string]$Message) {
    $line = "$(Get-Date -Format 'dd/MM/yyyy HH:mm:ss') $Message"
    Add-Content -LiteralPath $script:LogFile -Value $line -Encoding UTF8
}

# Returns the daily archives (smart_locker_pi_yyyy-MM-dd.tar.gz) that retention would delete:
# everything dated within $KeepDays days of $Today is kept, and of the older ones only the
# earliest archive of each month is kept. Files with any other name are never touched.
function Get-ArchivesToPrune([string]$Dir, [datetime]$Today, [int]$KeepDays) {
    $cutoff = $Today.Date.AddDays(-$KeepDays)
    $old = foreach ($f in @(Get-ChildItem -LiteralPath $Dir -File -ErrorAction SilentlyContinue)) {
        if ($f.Name -notmatch '^smart_locker_pi_(\d{4}-\d{2}-\d{2})\.tar\.gz$') { continue }
        $d = [datetime]::MinValue
        if (-not [datetime]::TryParseExact($Matches[1], 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture, 'None', [ref]$d)) { continue }
        if ($d -lt $cutoff) { [pscustomobject]@{ File = $f; Date = $d } }
    }
    foreach ($g in @($old | Group-Object { $_.Date.ToString('yyyy-MM') })) {
        @($g.Group | Sort-Object Date | Select-Object -Skip 1) | ForEach-Object { $_.File }
    }
}

function Write-LogSafe([string]$Message) {
    if ($script:LogFile) { try { Write-BackupLog $Message } catch {} }
}

function Get-NotifyText {
    return (Get-Content -LiteralPath $NotifyTextFile -Raw -Encoding UTF8 | ConvertFrom-Json)
}

# Toast via the WinRT API of Windows PowerShell 5.1, shown under the "Windows PowerShell"
# app. Clicking it opens backup.log (protocol activation of a file:/// URI). Never throws.
function Show-BackupToast([string]$Title, [string[]]$Lines) {
    try {
        [void][Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
        [void][Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime]
        $target = if ($script:LogFile -and (Test-Path -LiteralPath $script:LogFile)) { $script:LogFile } else { $BackupRoot }
        $esc = { param($s) [Security.SecurityElement]::Escape([string]$s) }
        $texts = (@($Title) + $Lines | Select-Object -First 3 | ForEach-Object { "<text>$(& $esc $_)</text>" }) -join ''
        $xml = "<toast activationType=`"protocol`" launch=`"$(& $esc ([Uri]$target).AbsoluteUri)`" duration=`"long`"><visual><binding template=`"ToastGeneric`">$texts</binding></visual></toast>"
        $doc = New-Object Windows.Data.Xml.Dom.XmlDocument
        $doc.LoadXml($xml)
        $toast = New-Object Windows.UI.Notifications.ToastNotification $doc
        $appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast)
        return $true
    }
    catch {
        Write-LogSafe "WARNING: could not show Windows notification: $($_.Exception.Message)"
        return $false
    }
}

function Read-Health {
    try {
        if (Test-Path -LiteralPath $HealthFile) {
            $h = Get-Content -LiteralPath $HealthFile -Raw -Encoding UTF8 | ConvertFrom-Json
            return @{ failures = [int]$h.failures; notified = [string]$h.notified; last_error = [string]$h.last_error }
        }
    } catch {}
    return @{ failures = 0; notified = ''; last_error = '' }
}

function Save-Health($h) {
    try {
        New-Item -ItemType Directory -Path (Split-Path $HealthFile) -Force | Out-Null
        Set-Content -LiteralPath $HealthFile -Value ([pscustomobject]$h | ConvertTo-Json) -Encoding UTF8
    } catch { Write-LogSafe "WARNING: could not save $HealthFile : $($_.Exception.Message)" }
}

# A run that reached the Pi and finished (imported, or nothing changed).
function Register-BackupSuccess {
    $h = Read-Health
    if ($h.failures -eq 0) { return }
    if ($h.notified) {
        try {
            $t = Get-NotifyText
            Show-BackupToast $t.tieu_de_hoi_phuc @(($t.noi_dung_hoi_phuc -f (Get-Date -Format 'HH:mm dd/MM/yyyy'), $h.failures)) | Out-Null
        } catch { Write-LogSafe "WARNING: recovery notification failed: $($_.Exception.Message)" }
        Write-LogSafe "Recovered after $($h.failures) failed run(s)."
    }
    Save-Health @{ failures = 0; notified = ''; last_error = '' }
}

# A run that failed. Notifies after $NotifyAfterFailures failures in a row, then at most
# once every $NotifyRepeatHours hours while it keeps failing.
function Register-BackupFailure([string]$Message) {
    $h = Read-Health
    $h.failures++
    $h.last_error = $Message
    $due = $h.failures -ge $NotifyAfterFailures
    if ($due -and $h.notified) {
        $last = [datetime]::MinValue
        if ([datetime]::TryParse($h.notified, [Globalization.CultureInfo]::InvariantCulture, 'RoundtripKind', [ref]$last)) {
            $due = ((Get-Date) - $last).TotalHours -ge $NotifyRepeatHours
        }
    }
    if ($due) {
        try {
            $t = Get-NotifyText
            $kind = @($t.loi | Where-Object { $Message -match $_.match })[0]
            if (Show-BackupToast ($t.tieu_de_loi -f $h.failures) @("$($kind.ten). $($kind.sua)", $t.chan_trang)) {
                $h.notified = (Get-Date).ToString('o')
                Write-LogSafe "Notified the user (Windows notification) after $($h.failures) failed run(s)."
            }
        } catch { Write-LogSafe "WARNING: failure notification failed: $($_.Exception.Message)" }
    }
    Save-Health $h
}

function Read-DotEnv([string]$Path) {
    $values = @{}
    foreach ($line in Get-Content -LiteralPath $Path) {
        if ($line -match '^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
            $name = $Matches[1]
            $value = $Matches[2].Trim()
            if ($value.Length -ge 2 -and (($value[0] -eq '"' -and $value[$value.Length - 1] -eq '"') -or ($value[0] -eq "'" -and $value[$value.Length - 1] -eq "'"))) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            $values[$name] = $value
        }
    }
    return $values
}

function Invoke-NativeCapture([string]$Path, [string[]]$Arguments) {
    $previousPreference = $ErrorActionPreference
    try {
        # Windows PowerShell 5 can turn native stderr (for example a harmless
        # MariaDB TLS warning) into a terminating error when preference is Stop.
        $ErrorActionPreference = 'Continue'
        $output = @(& $Path @Arguments 2>&1)
        $exitCode = $LASTEXITCODE
        return [pscustomobject]@{ Output = $output; ExitCode = $exitCode }
    }
    finally { $ErrorActionPreference = $previousPreference }
}

# SSH options shared by every ssh/scp call. ConnectTimeout only bounds the TCP
# connect; ServerAlive* drops a session whose network went silent (Wi-Fi of the
# Pi drops while Tailscale still looks up). Invoke-NativeTimeout below is the
# hard limit for anything else (8/12/2026: one `ssh pi exit` hung for hours,
# held the mutex, and every later run exited silently).
$SshOpts = @('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=3')

function Invoke-NativeTimeout([string]$Path, [string[]]$Arguments, [int]$TimeoutSec) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Path
    $psi.Arguments = ($Arguments | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join ' '
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.RedirectStandardInput = $true
    $psi.CreateNoWindow = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    $proc.StandardInput.Close()
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    if (-not $proc.WaitForExit($TimeoutSec * 1000)) {
        try { $proc.Kill() } catch {}
        $proc.WaitForExit(5000) | Out-Null
        return [pscustomobject]@{ Output = @("timed out after $TimeoutSec s"); ExitCode = 124 }
    }
    $proc.WaitForExit()
    $text = ($outTask.Result + $errTask.Result) -split "`r?`n" | Where-Object { $_ -ne '' }
    return [pscustomobject]@{ Output = @($text); ExitCode = $proc.ExitCode }
}

try {
    $gotMutex = $false
    try { $gotMutex = $Mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $gotMutex = $true }  # previous run was killed
    if (-not $gotMutex) {
        $busyLog = Join-Path $LogDir 'backup.log'
        if (Test-Path -LiteralPath $LogDir) {
            Add-Content -LiteralPath $busyLog -Value "$(Get-Date -Format 'dd/MM/yyyy HH:mm:ss') Skipped: previous backup run is still running." -Encoding UTF8
        }
        $Mutex = $null
        exit 0
    }

    # Run quietly in the background: Idle CPU priority, i.e. only CPU time nothing else
    # wants. ssh, scp, tar, mysql and cmd started below inherit Idle on Windows. A busy
    # laptop can only make a run slower or make it fail (then nothing is imported and the
    # next run fetches the data again); it can never import a partial snapshot, see the
    # checks before the import below.
    try { (Get-Process -Id $PID).PriorityClass = 'Idle' } catch {}

    if (-not (Test-Path -LiteralPath $BackupRoot)) {
        New-Item -ItemType Directory -Path $BackupRoot -Force | Out-Null
        Set-Content -LiteralPath $ScriptMarker -Value 'managed backup destination v1' -Encoding UTF8
    }
    elseif (-not (Test-Path -LiteralPath $ScriptMarker)) {
        throw "Backup path already exists without this script's marker; refusing to use or overwrite it: $BackupRoot"
    }
    New-Item -ItemType Directory -Path $LogDir, $ArchiveDir -Force | Out-Null
    $script:LogFile = Join-Path $LogDir 'backup.log'

    # Keep the log small: past 1 MB keep only the newest 2000 lines.
    if ((Test-Path -LiteralPath $script:LogFile) -and (Get-Item -LiteralPath $script:LogFile).Length -gt 1MB) {
        $tail = Get-Content -LiteralPath $script:LogFile -Tail 2000 -Encoding UTF8
        Set-Content -LiteralPath $script:LogFile -Value $tail -Encoding UTF8
    }

    # Remove staging folders / pending archives left by a run that was cut off
    # (laptop slept or shut down mid-backup). Only this script's own names,
    # only inside the managed backup folder, only older than 2 hours.
    Get-ChildItem -LiteralPath $BackupRoot -Force -ErrorAction SilentlyContinue |
        Where-Object { ($_.Name -match '^stage_\d{8}_\d{6}$' -or $_.Name -match '^pending_\d{8}_\d{6}\.tar\.gz$') -and $_.LastWriteTime -lt (Get-Date).AddHours(-2) } |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue }

    if ($TestNotification) {
        $t = Get-NotifyText
        if (Show-BackupToast $t.tieu_de_thu @($t.noi_dung_thu)) { Write-Output 'Notification sent.' }
        else { throw 'Could not show the Windows notification (see backup.log).' }
        exit 0
    }

    if ($InstallTask) {
        $installer = Join-Path $PSScriptRoot 'install_backup_task.ps1'
        & (Join-Path $PSHOME 'powershell.exe') -NoProfile -ExecutionPolicy Bypass -File $installer
        if ($LASTEXITCODE -ne 0) { throw 'Could not register the scheduled backup task' }
        Write-BackupLog "Scheduled task installed: $TaskName"
        exit 0
    }

    $localEnv = Join-Path $ProjectRoot '.env'
    if (-not (Test-Path -LiteralPath $localEnv)) { throw "Missing local .env: $localEnv" }
    $config = Read-DotEnv $localEnv
    foreach ($key in @('DB_USER', 'DB_PASSWORD')) {
        if (-not $config.ContainsKey($key) -or [string]::IsNullOrWhiteSpace($config[$key])) {
            throw "Local .env is missing $key; the script will not print or request the password in logs."
        }
    }
    if ($config.ContainsKey('DB_HOST') -and $config['DB_HOST'] -notin @('localhost', '127.0.0.1')) {
        throw 'Local .env DB_HOST is not localhost; refusing to send backup data to another host.'
    }
    $dbPort = if ($config.ContainsKey('DB_PORT') -and $config['DB_PORT']) { $config['DB_PORT'] } else { '3306' }

    $mysql = (Get-Command mysql.exe -ErrorAction Stop).Source
    $ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
    $scp = (Get-Command scp.exe -ErrorAction Stop).Source
    $tar = (Get-Command tar.exe -ErrorAction Stop).Source

    $oldMysqlPwd = $env:MYSQL_PWD
    $env:MYSQL_PWD = $config['DB_PASSWORD']
    try {
        # Skip offline intervals before contacting local MySQL or launching export.
        # The scheduled task still polls every 15 minutes, but a disconnected Pi
        # causes only this short, quiet SSH check and does not start a backup.
        $piCheck = Invoke-NativeTimeout $ssh ($SshOpts + @('pi', 'exit')) 30
        if ($piCheck.ExitCode -ne 0) {
            Write-BackupLog 'Skipped backup: Pi is not reachable over SSH/Tailscale.'
            exit 0
        }

        $mysqlArgs = @('--protocol=TCP', '--host=127.0.0.1', "--port=$dbPort", "--user=$($config['DB_USER'])", '--connect-timeout=5', '--batch', '--skip-column-names')
        $mysqlTest = Invoke-NativeCapture $mysql ($mysqlArgs + @('-e', 'SELECT VERSION()'))
        if ($mysqlTest.ExitCode -ne 0) { throw "Local MySQL authentication/connectivity failed: $($mysqlTest.Output -join ' ')" }

        function Invoke-Sql([string]$Sql, [string]$What) {
            $r = Invoke-NativeCapture $mysql ($mysqlArgs + @('-e', $Sql))
            if ($r.ExitCode -ne 0) { throw "$What failed: $($r.Output -join ' ')" }
            # Callers wrap the result in @(...): PowerShell unrolls a one-element array, and
            # "0"[0] is the character '0', which [int] turns into 48.
            return @($r.Output | ForEach-Object { $_.ToString().Trim() } | Where-Object { $_ -ne '' })
        }
        function Test-Schema([string]$Name) {
            return [int](@(Invoke-Sql "SELECT COUNT(*) FROM information_schema.schemata WHERE schema_name='$Name'" "Inspecting schema $Name")[0]) -gt 0
        }
        # The backup copy, plus a staging schema the new snapshot is imported into and a
        # short-lived schema the previous tables are moved to during the swap. All three
        # carry the marker table; a schema with one of these names but no marker is
        # someone else's and is never touched.
        $StageDatabase = "${TargetDatabase}_new"
        $OldDatabase = "${TargetDatabase}_old"
        foreach ($db in @($TargetDatabase, $StageDatabase, $OldDatabase)) {
            if (Test-Schema $db) {
                $hasMarker = [int](@(Invoke-Sql "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='$db' AND table_name='$MarkerTable'" "Inspecting backup marker in $db")[0])
                if ($hasMarker -eq 0) { throw "Database $db already exists but is not marked as managed by this backup job; refusing to overwrite it." }
            }
        }
        function New-ManagedSchema([string]$Name) {
            Invoke-Sql "DROP DATABASE IF EXISTS ``$Name``; CREATE DATABASE ``$Name`` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci; CREATE TABLE ``$Name``.``$MarkerTable`` (marker VARCHAR(80) PRIMARY KEY); INSERT INTO ``$Name``.``$MarkerTable`` VALUES ('managed-by-smart-locker-backup-v1');" "Preparing schema $Name" | Out-Null
        }
        function Get-AppTables([string]$Name) {
            return @(Invoke-Sql "SELECT table_name FROM information_schema.tables WHERE table_schema='$Name' AND table_name <> '$MarkerTable' ORDER BY table_name" "Listing tables of $Name")
        }

        $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        $remoteArchive = "/tmp/smart_locker_pi_backup_$stamp.tar.gz"
        # Also drop snapshots left on the Pi by earlier runs whose cleanup could not reach it.
        # Fingerprint of the last snapshot imported here: the Pi compares it with the current
        # data and, when nothing changed, answers UNCHANGED without building an archive, so
        # most runs end after a few seconds with nothing downloaded or imported.
        $lastFp = ''
        if (Test-Path -LiteralPath $FingerprintFile) {
            $lastFp = (Get-Content -LiteralPath $FingerprintFile -TotalCount 1).Trim()
            if ($lastFp -notmatch '^[0-9a-f]{32}$') { $lastFp = '' }
        }
        # nice/ionice: lowest CPU and disk priority on the Pi, so the export never competes
        # with the locker service (face recognition, tray camera).
        $exportBase = "find /tmp -maxdepth 1 -name 'smart_locker_pi_backup_*.tar.gz' -mmin +60 -delete 2>/dev/null; nice -n 19 ionice -c 3 $RemotePython $RemoteHelper --output $remoteArchive"
        $remoteCommand = if ($lastFp) { "$exportBase --skip-if $lastFp" } else { $exportBase }
        $sshResult = Invoke-NativeTimeout $ssh ($SshOpts + @('pi', $remoteCommand)) 900
        if ($sshResult.ExitCode -ne 0 -and $lastFp -and (($sshResult.Output -join ' ') -match 'unrecognized arguments')) {
            # The Pi still runs the old helper (no --skip-if): do a full export.
            $sshResult = Invoke-NativeTimeout $ssh ($SshOpts + @('pi', $exportBase)) 900
        }
        if ($sshResult.ExitCode -ne 0) { throw "Pi export failed or Pi/Tailscale is unreachable (exit $($sshResult.ExitCode)): $($sshResult.Output -join ' ')" }
        if (($sshResult.Output -join "`n") -match '(?m)^UNCHANGED [0-9a-f]{32}') {
            Write-BackupLog 'No change on the Pi since the last backup; nothing downloaded or imported.'
            Register-BackupSuccess
            exit 0
        }
        $newFp = ''
        if (($sshResult.Output -join "`n") -match '(?m)^FINGERPRINT ([0-9a-f]{32})') { $newFp = $Matches[1] }
        Write-BackupLog "Pi data changed; exported snapshot to $remoteArchive"
        $RemoteArchive = $remoteArchive

        # The Pi's Wi-Fi often stalls for 10-30 s mid-transfer (8/12/2026: a 9 MB
        # download broke twice in a row). Allow 60 s of silence and retry a few times.
        $PendingArchive = Join-Path $BackupRoot "pending_$stamp.tar.gz"
        $scpOpts = @('-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=6')
        $maxTries = 4
        for ($try = 1; $try -le $maxTries; $try++) {
            Remove-Item -LiteralPath $PendingArchive -Force -ErrorAction SilentlyContinue
            $scpResult = Invoke-NativeTimeout $scp ($scpOpts + @("pi:$remoteArchive", $PendingArchive)) 600
            if ($scpResult.ExitCode -eq 0) { break }
            if ($try -lt $maxTries) {
                Write-BackupLog "Download attempt $try/$maxTries failed ($($scpResult.Output -join ' ')); retrying in 20 s."
                Start-Sleep -Seconds 20
            }
        }
        if ($scpResult.ExitCode -ne 0) { throw "Could not download snapshot from Pi after $maxTries attempts: $($scpResult.Output -join ' ')" }

        $StageDir = Join-Path $BackupRoot "stage_$stamp"
        New-Item -ItemType Directory -Path $StageDir | Out-Null
        $tarResult = Invoke-NativeCapture $tar @('-xzf', $PendingArchive, '-C', $StageDir)
        if ($tarResult.ExitCode -ne 0) { throw "Downloaded archive failed validation/extraction: $($tarResult.Output -join ' ')" }
        $sqlDump = Join-Path $StageDir 'database\smart_locker.sql'
        if (-not (Test-Path -LiteralPath $sqlDump)) { throw 'Snapshot is missing the database dump.' }
        # mariadb-dump writes "-- Dump completed" as its very last line: without it the
        # dump was cut off on the Pi, so do not touch the copy already in MySQL.
        $dumpTail = Get-Content -LiteralPath $sqlDump -Tail 5 -Encoding UTF8
        if (-not ($dumpTail -match '^-- Dump completed')) { throw 'Database dump is incomplete (no "-- Dump completed" line); kept the previous copy in MySQL.' }
        # From here on the MySQL copy is being replaced: forget the old fingerprint first,
        # so a run killed mid-import is redone next time even if the Pi data did not change.
        Remove-Item -LiteralPath $FingerprintFile -Force -ErrorAction SilentlyContinue

        # Import into the staging schema while the previous copy stays readable, then move
        # every table in ONE RENAME TABLE statement (atomic, ~0.2 s for 15 tables, foreign
        # keys follow; tested 9/12/2026). Workbench always sees either the old or the new
        # complete copy, never a missing or half-loaded schema. RENAME TABLE cannot move
        # views or tables with triggers to another schema, and routines/events would stay
        # behind: if the dump ever has those, import straight into the target instead.
        function Import-Dump([string]$Into) {
            New-ManagedSchema $Into
            $importLine = '"{0}" --protocol=TCP --host=127.0.0.1 --port={1} --user="{2}" --default-character-set=utf8mb4 --database={3} < "{4}"' -f $mysql, $dbPort, $config['DB_USER'], $Into, $sqlDump
            $importResult = Invoke-NativeCapture $env:ComSpec @('/d', '/s', '/c', $importLine)
            if ($importResult.ExitCode -ne 0) { throw "Import into $Into failed. $($importResult.Output -join ' ')" }
            $tables = Get-AppTables $Into
            if ($tables.Count -lt 1) { throw "Import completed but no application tables were found in $Into." }
            return $tables
        }
        $newTables = Import-Dump $StageDatabase
        $objQuery = "SELECT (SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='$StageDatabase' AND table_type='VIEW') + (SELECT COUNT(*) FROM information_schema.triggers WHERE trigger_schema='$StageDatabase') + (SELECT COUNT(*) FROM information_schema.routines WHERE routine_schema='$StageDatabase') + (SELECT COUNT(*) FROM information_schema.events WHERE event_schema='$StageDatabase')"
        $objects = [int](@(Invoke-Sql $objQuery "Checking views/triggers/routines")[0])
        if ($objects -gt 0) {
            Write-BackupLog "Snapshot has $objects views/triggers/routines/events: importing straight into $TargetDatabase (it is briefly incomplete during the import)."
            Invoke-Sql "DROP DATABASE IF EXISTS ``$StageDatabase``;" "Dropping staging schema" | Out-Null
            $newTables = Import-Dump $TargetDatabase
        }
        else {
            if (-not (Test-Schema $TargetDatabase)) { New-ManagedSchema $TargetDatabase }
            New-ManagedSchema $OldDatabase
            $moves = @()
            foreach ($t in (Get-AppTables $TargetDatabase)) { $moves += "``$TargetDatabase``.``$t`` TO ``$OldDatabase``.``$t``" }
            foreach ($t in $newTables) { $moves += "``$StageDatabase``.``$t`` TO ``$TargetDatabase``.``$t``" }
            Invoke-Sql ("RENAME TABLE " + ($moves -join ', ')) "Swapping the new snapshot into $TargetDatabase" | Out-Null
            Invoke-Sql "DROP DATABASE IF EXISTS ``$OldDatabase``; DROP DATABASE IF EXISTS ``$StageDatabase``;" "Dropping the previous copy" | Out-Null
        }
        $tableCount = (Get-AppTables $TargetDatabase).Count
        if ($tableCount -ne $newTables.Count) { throw "After the swap $TargetDatabase has $tableCount tables, expected $($newTables.Count)." }

        $latest = Join-Path $BackupRoot 'latest.tar.gz'
        Copy-Item -LiteralPath $PendingArchive -Destination $latest -Force
        $daily = Join-Path $ArchiveDir ("smart_locker_pi_{0}.tar.gz" -f (Get-Date -Format 'yyyy-MM-dd'))
        if (-not (Test-Path -LiteralPath $daily)) { Copy-Item -LiteralPath $PendingArchive -Destination $daily }
        try {
            $pruned = @(Get-ArchivesToPrune $ArchiveDir (Get-Date) $KeepAllDays)
            foreach ($f in $pruned) { Remove-Item -LiteralPath $f.FullName -Force }
            if ($pruned.Count) { Write-BackupLog ("Retention: removed {0} old daily archive(s): {1}" -f $pruned.Count, (($pruned | ForEach-Object Name) -join ', ')) }
        }
        catch { Write-BackupLog "WARNING: archive retention failed (backup itself is fine): $($_.Exception.Message)" }

        if ($newFp) { Set-Content -LiteralPath $FingerprintFile -Value $newFp -Encoding ASCII }
        else { Remove-Item -LiteralPath $FingerprintFile -Force -ErrorAction SilentlyContinue }
        Write-BackupLog "Success. Imported $tableCount tables from Pi into MySQL schema $TargetDatabase; archive=$latest; files/database included."
        Remove-Item -LiteralPath $PendingArchive -Force
        Register-BackupSuccess
    }
    finally {
        if ($null -ne $oldMysqlPwd) { $env:MYSQL_PWD = $oldMysqlPwd } else { Remove-Item Env:MYSQL_PWD -ErrorAction SilentlyContinue }
    }
}
catch {
    if ($script:LogFile) { Write-BackupLog "ERROR: $($_.Exception.Message)" }
    else { Write-Error $_ }
    if (-not $TestNotification -and -not $InstallTask) { Register-BackupFailure $_.Exception.Message }
    exit 1
}
finally {
    if ($RemoteArchive) {
        $sshExe = (Get-Command ssh.exe -ErrorAction SilentlyContinue).Source
        if ($sshExe) { try { Invoke-NativeTimeout $sshExe ($SshOpts + @('pi', "rm -f -- $RemoteArchive")) 30 | Out-Null } catch {} }
    }
    if ($StageDir -and (Test-Path -LiteralPath $StageDir)) {
        $resolvedStage = [IO.Path]::GetFullPath($StageDir)
        $resolvedRoot = [IO.Path]::GetFullPath($BackupRoot) + [IO.Path]::DirectorySeparatorChar
        if ($resolvedStage.StartsWith($resolvedRoot, [StringComparison]::OrdinalIgnoreCase)) {
            Remove-Item -LiteralPath $resolvedStage -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    if ($Mutex) {
        try { $Mutex.ReleaseMutex() } catch {}
        $Mutex.Dispose()
    }
}
