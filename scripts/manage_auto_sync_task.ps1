<#
.SYNOPSIS
  一键管理「四禧丸子语料库」Windows 定时自动同步任务（默认每晚 21:00，关机错过则下次开机自动补跑）
.EXAMPLE
  # 安装/更新定时任务（默认每晚 21:00）
  powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action install

  # 查看计划任务状态 + 缓存库队列状态
  powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action status

  # 立刻手动触发一次计划任务
  powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action run

  # 临时暂停正在运行的同步任务
  powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action pause

  # 卸载定时任务
  powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action uninstall
#>
param(
    [ValidateSet("install", "status", "run", "pause", "uninstall")]
    [string]$Action = "status",
    [string]$Time = "21:00",
    [int]$Limit = 10,
    [string]$TaskName = "SiXiWanZi-AutoSync",
    [switch]$SkipCloudSync
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
$AutoScript = Join-Path $Root "scripts\auto_sync.ps1"
$PauseScript = Join-Path $Root "scripts\pause_auto_sync.ps1"
$MainPy = Join-Path $Root ".venv\Scripts\python.exe"
$CacheDbPath = Join-Path $Root "data\incremental_cache.db"

if ($Action -eq "pause") {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $PauseScript
    exit $LASTEXITCODE
}

if ($Action -eq "install") {
    if (-not (Test-Path $AutoScript)) {
        throw "未找到自动同步脚本: $AutoScript"
    }
    try {
        $triggerTime = [DateTime]::ParseExact($Time, "HH:mm", [System.Globalization.CultureInfo]::InvariantCulture)
    } catch {
        throw "无效的时间格式 '$Time'，请使用 24 小时制 HH:mm（例如 21:00）。"
    }

    $argStr = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$AutoScript`" -Limit $Limit"
    if ($SkipCloudSync) {
        $argStr += " -SkipCloudSync"
    }
    $taskAction = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $argStr -WorkingDirectory $Root
    $taskTrigger = New-ScheduledTaskTrigger -Daily -At $triggerTime
    # 使用当前登录用户交互会话，保证 Windows 桌面 Toast 通知正常弹出，且无需管理员权限
    $taskPrincipal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
    $taskSettings = New-ScheduledTaskSettingsSet `
        -StartWhenAvailable `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Hours 12) `
        -MultipleInstances IgnoreNew

    Register-ScheduledTask `
        -TaskName $TaskName `
        -Action $taskAction `
        -Trigger $taskTrigger `
        -Principal $taskPrincipal `
        -Settings $taskSettings `
        -Description "四禧丸子直播语料库两段式定时自动同步（隔离缓存库 + 错过补跑 + 桌面提醒）" `
        -Force | Out-Null

    Write-Host "[OK] 定时同步任务已安装: $TaskName" -ForegroundColor Green
    Write-Host "     触发时间: 每天 $Time（本地时区 / UTC+8），关机错过则下次开机自动补跑" -ForegroundColor White
    Write-Host "     运行方式: 隐藏命令行窗口 + Windows 右下角桌面通知 + 隔离缓存库 + 自动云端热同步（若已配置 .cloud_sync.env）" -ForegroundColor White
    Write-Host "     临时暂停: powershell -ExecutionPolicy Bypass -File scripts\pause_auto_sync.ps1" -ForegroundColor Gray
    exit 0
}

if ($Action -eq "uninstall") {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -eq $existing) {
        Write-Host "[INFO] 未找到计划任务: $TaskName（无需卸载）" -ForegroundColor Yellow
        exit 0
    }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "[OK] 已卸载计划任务: $TaskName" -ForegroundColor Green
    exit 0
}

if ($Action -eq "run") {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -eq $existing) {
        throw "未找到计划任务 $TaskName，请先执行 -Action install"
    }
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "[OK] 已触发计划任务 $TaskName 后台运行，请留意右下角通知或查看 data\tmp_asr\auto_sync.log" -ForegroundColor Green
    exit 0
}

# status
Write-Host "=== 计划任务状态 ($TaskName) ===" -ForegroundColor Cyan
$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -eq $task) {
    Write-Host "  未安装（运行 -Action install 即可安装每天 $Time 的定时同步任务）" -ForegroundColor Yellow
} else {
    $info = Get-ScheduledTaskInfo -TaskName $TaskName
    Write-Host ("  状态        : {0}" -f $task.State)
    Write-Host ("  下次运行    : {0}" -f $info.NextRunTime)
    Write-Host ("  上次运行    : {0}" -f $info.LastRunTime)
    Write-Host ("  上次退出码  : {0}" -f $info.LastTaskResult)
    Write-Host ("  错过补跑    : {0}" -f $task.Settings.StartWhenAvailable)
}

Write-Host "`n=== 云端自动热同步状态 (.cloud_sync.env) ===" -ForegroundColor Cyan
$CloudEnvFile = Join-Path $Root ".cloud_sync.env"
if (Test-Path $CloudEnvFile) {
    $cloudConf = @{}
    Get-Content $CloudEnvFile -Encoding UTF8 -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_ -match '^\s*([^#=]+?)\s*=\s*(.*)\s*$') {
            $cloudConf[$matches[1].Trim()] = $matches[2].Trim()
        }
    }
    if ($cloudConf["CLOUD_HOST"]) {
        Write-Host ("  自动热同步  : 已启用（每次定时同步收尾自动执行 sync_to_cloud.ps1 -SyncOnly）") -ForegroundColor Green
        Write-Host ("  目标服务器  : {0} ({1})" -f $cloudConf["CLOUD_HOST"], $cloudConf["CLOUD_APP_DIR"])
        Write-Host ("  公开访问址  : {0}" -f $cloudConf["PUBLIC_URL"])
    } else {
        Write-Host "  自动热同步  : 未启用（.cloud_sync.env 缺少 CLOUD_HOST）" -ForegroundColor Yellow
    }
} else {
    Write-Host "  自动热同步  : 未启用（未找到 .cloud_sync.env，仅执行本地主库同步）" -ForegroundColor Yellow
}

Write-Host "`n=== 隔离缓存库队列状态 ($CacheDbPath) ===" -ForegroundColor Cyan
if (Test-Path $MainPy) {
    & $MainPy -m sixiwanzi_corpus.incremental_staging --cache-db $CacheDbPath status
} else {
    Write-Host "  未找到 .venv Python" -ForegroundColor Yellow
}
