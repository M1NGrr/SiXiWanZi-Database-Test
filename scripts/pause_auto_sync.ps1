<#
.SYNOPSIS
  一键临时暂停正在运行的自动同步（当前分 P 落库到缓存库后安全退出并释放 GPU）
.DESCRIPTION
  无需手动恢复：自动同步退出时会自动清理暂停标记，剩余任务将在下一次定时同步时自动合并继续。
#>
param(
    [switch]$NoNotify
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root "data\tmp_asr"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$sentinels = @(
    (Join-Path $LogDir "PAUSE_AUTO_SYNC"),
    (Join-Path $LogDir "PAUSE_QWEN3"),
    (Join-Path $LogDir "PAUSE_SV"),
    (Join-Path $LogDir "PAUSE_SONG")
)

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
foreach ($f in $sentinels) {
    [System.IO.File]::WriteAllText($f, "paused at $ts`n", [System.Text.UTF8Encoding]::new($false))
}

Write-Host "[OK] 已发送临时暂停信号（$ts）。" -ForegroundColor Yellow
Write-Host "     当前正在处理的分 P 落库到缓存库后将立即退出并释放 GPU（主库不受影响）。" -ForegroundColor Gray
Write-Host "     无需手动恢复，未完成任务将在下次定时同步时自动合并继续。" -ForegroundColor Gray

if (-not $NoNotify) {
    try {
        [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
        [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
        $xmlStr = @"
<toast>
  <visual>
    <binding template="ToastGeneric">
      <text>四禧丸子语料库 · 已请求临时暂停</text>
      <text>当前分 P 落库到缓存库后将自动退出并释放 GPU，无需手动恢复。</text>
    </binding>
  </visual>
</toast>
"@
        $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
        $xml.LoadXml($xmlStr)
        $toast = New-Object Windows.UI.Notifications.ToastNotification $xml
        $appId = "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast)
    } catch {}
}
