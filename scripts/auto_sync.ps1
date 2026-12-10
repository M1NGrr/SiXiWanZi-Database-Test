<#
.SYNOPSIS
  四禧丸子直播语料库 · 定时自动同步（隔离缓存库 + 临时暂停 + 桌面提醒 + 云端差量热同步）
.DESCRIPTION
  1. 阶段 1（零 GPU）：比对主库与缓存库，仅将新录播分 P（含同 BV 追加分 P）登记到隔离缓存库 data\incremental_cache.db；
     若无新任务且缓存库无积压，顺手做秒级零 GPU 云端差量检查（同步当天 /debug 人工校对或手动补录）；若云端也已一致则静默退出（不占 GPU、不弹通知）。
  2. 阶段 2（有任务才占 GPU）：弹出「正在占用 GPU」通知，在缓存库内依次完成 Qwen3-ASR-1.7B 转录 ->
     5-Prototype 声纹打分 -> v1.3 词表纠错。
  3. 阶段 3（原子合入）：严格按门禁原子合入主库 data\sixiwanzi_subtitles.db。
  4. 阶段 4（云端热同步，自动按 .cloud_sync.env 启用，可传 -SkipCloudSync 跳过）：调用 scripts\sync_to_cloud.ps1 -SyncOnly -NonInteractive 将主库新增/改动分 P 零停服热同步至云主机。
  5. 临时暂停：运行 scripts\pause_auto_sync.ps1 后，当前分 P 落库到缓存库即优雅退出并自动清理暂停标记，
     无需手动恢复，未完成分 P 自动合并到下一次同步继续处理。
#>
param(
    [int]$Limit = 10,
    [string]$CacheDb = "",
    [switch]$NotifyTest,
    [switch]$DryRun,
    [switch]$NoNotify,
    [switch]$SkipCloudSync
)

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$LogDir = Join-Path $Root "data\tmp_asr"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir "auto_sync.log"

$CacheDbPath = if ($CacheDb) { $CacheDb } else { Join-Path $Root "data\incremental_cache.db" }
$MainPy = Join-Path $Root ".venv\Scripts\python.exe"
$QwenPy = Join-Path $Root ".venv-qwen-asr\Scripts\python.exe"
$SyncCloudScript = Join-Path $Root "scripts\sync_to_cloud.ps1"
$CloudEnvFile = Join-Path $Root ".cloud_sync.env"

$PauseAuto = Join-Path $LogDir "PAUSE_AUTO_SYNC"
$PauseQwen = Join-Path $LogDir "PAUSE_QWEN3"
$PauseSv   = Join-Path $LogDir "PAUSE_SV"
$PauseSong = Join-Path $LogDir "PAUSE_SONG"

function Write-Log([string]$Msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Msg"
    Write-Output $line
    try {
        if ((Test-Path $LogFile) -and ((Get-Item $LogFile).Length -gt 5MB)) {
            $tail = Get-Content $LogFile -Tail 1000 -Encoding UTF8 -ErrorAction SilentlyContinue
            [System.IO.File]::WriteAllLines($LogFile, $tail, [System.Text.UTF8Encoding]::new($false))
        }
        [System.IO.File]::AppendAllText($LogFile, $line + "`n", [System.Text.UTF8Encoding]::new($false))
    } catch {}
}

function Escape-XmlText([string]$Text) {
    if (-not $Text) { return "" }
    return [System.Security.SecurityElement]::Escape($Text)
}

function Send-ToastNotification([string]$Title, [string]$Body) {
    if ($NoNotify) { return }
    try {
        [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
        [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null

        $t = Escape-XmlText $Title
        $b = Escape-XmlText $Body
        $xmlStr = @"
<toast duration="long">
  <visual>
    <binding template="ToastGeneric">
      <text>$t</text>
      <text>$b</text>
    </binding>
  </visual>
</toast>
"@
        $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
        $xml.LoadXml($xmlStr)
        $toast = New-Object Windows.UI.Notifications.ToastNotification $xml
        $appId = "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast)
        return
    } catch {
        Write-Log "[WARN] WinRT Toast 通知失败，尝试托盘气泡兜底: $($_.Exception.Message)"
    }

    try {
        Add-Type -AssemblyName System.Windows.Forms | Out-Null
        Add-Type -AssemblyName System.Drawing | Out-Null
        $ni = New-Object System.Windows.Forms.NotifyIcon
        $ni.Icon = [System.Drawing.SystemIcons]::Information
        $ni.BalloonTipTitle = $Title
        $ni.BalloonTipText = $Body
        $ni.Visible = $true
        $ni.ShowBalloonTip(8000)
        Start-Sleep -Milliseconds 1500
        $ni.Dispose()
    } catch {
        Write-Log "[WARN] 托盘气泡通知也失败: $($_.Exception.Message)"
    }
}

function Clear-PauseSentinels {
    Remove-Item -Force -ErrorAction SilentlyContinue $PauseAuto, $PauseQwen, $PauseSv, $PauseSong
}

function Test-PauseRequested {
    return (Test-Path $PauseAuto) -or (Test-Path $PauseQwen) -or (Test-Path $PauseSv) -or (Test-Path $PauseSong)
}

function Get-CacheStats {
    $raw = & $MainPy -m sixiwanzi_corpus.incremental_staging --cache-db $CacheDbPath status 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $raw) { return $null }
    return (($raw -join "`n") | ConvertFrom-Json)
}

function Invoke-StagingCmd([string[]]$SubArgs) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $MainPy
    $argList = @("-m", "sixiwanzi_corpus.incremental_staging", "--cache-db", $CacheDbPath) + $SubArgs
    $psi.Arguments = (($argList | ForEach-Object {
        if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }) -join " ")
    $psi.WorkingDirectory = $Root
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    $psi.CreateNoWindow = $true

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    $errTask = $proc.StandardError.ReadToEndAsync()
    $outText = $proc.StandardOutput.ReadToEnd()
    $proc.WaitForExit()
    $errText = $errTask.GetAwaiter().GetResult()
    if ($errText -and $errText.Trim()) {
        $normErr = ($errText -replace "`r`n", "`n").TrimEnd("`n") + "`n"
        [System.IO.File]::AppendAllText($LogFile, $normErr, [System.Text.UTF8Encoding]::new($false))
    }
    return @{ ExitCode = [int]$proc.ExitCode; StdOut = $outText }
}

function Get-CloudHostConfigured {
    if (-not (Test-Path $CloudEnvFile)) { return "" }
    $hostVal = ""
    Get-Content $CloudEnvFile -Encoding UTF8 -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_ -match '^\s*CLOUD_HOST\s*=\s*(.*)\s*$') {
            $hostVal = $matches[1].Trim()
        }
    }
    return $hostVal
}

function Invoke-CloudDeltaSync {
    if ($SkipCloudSync) {
        Write-Log "[CLOUD] 已按参数 -SkipCloudSync 跳过云端热同步。"
        return @{ status = "skipped"; parts_applied = 0; subtitles_inserted = 0; delta_size_kb = 0; error = "" }
    }
    $cloudHost = Get-CloudHostConfigured
    if (-not $cloudHost) {
        Write-Log "[CLOUD] 未检测到 .cloud_sync.env 中的 CLOUD_HOST，跳过云端热同步。"
        return @{ status = "skipped"; parts_applied = 0; subtitles_inserted = 0; delta_size_kb = 0; error = "" }
    }
    if (-not (Test-Path $SyncCloudScript)) {
        Write-Log "[WARN] 未找到云同步脚本: $SyncCloudScript"
        return @{ status = "failed"; parts_applied = 0; subtitles_inserted = 0; delta_size_kb = 0; error = "未找到 sync_to_cloud.ps1" }
    }

    Write-Log "==> [4] 执行云端差量热同步 (target=$cloudHost)..."
    $cloudOut = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $SyncCloudScript -SyncOnly -NonInteractive 2>&1 | Out-String
    $cloudExit = $LASTEXITCODE
    if ($cloudOut -and $cloudOut.Trim()) {
        try {
            [System.IO.File]::AppendAllText($LogFile, $cloudOut.TrimEnd() + "`n", [System.Text.UTF8Encoding]::new($false))
        } catch {}
    }

    if ($cloudExit -ne 0) {
        Write-Log "[WARN] 云端差量热同步失败 (exit=$cloudExit)，本地主库未受影响，可稍后手动补跑 scripts\sync_to_cloud.ps1 -SyncOnly。"
        return @{ status = "failed"; parts_applied = 0; subtitles_inserted = 0; delta_size_kb = 0; error = "exit=$cloudExit" }
    }

    $parsed = $null
    foreach ($line in ($cloudOut -split "`r?`n")) {
        if ($line -match '^\[CLOUD_SYNC_JSON\]\s*(\{.*\})\s*$') {
            try {
                $parsed = $matches[1] | ConvertFrom-Json
            } catch {}
        }
    }
    if ($null -ne $parsed) {
        $st = [string]$parsed.status
        $pa = [int]$parsed.parts_applied
        $si = [int]$parsed.subtitles_inserted
        $kb = [double]$parsed.delta_size_kb
        Write-Log ("[CLOUD] 云端热同步完成: status={0}, parts={1}, subtitles={2}, delta_kb={3}" -f $st, $pa, $si, $kb)
        return @{ status = $st; parts_applied = $pa; subtitles_inserted = $si; delta_size_kb = $kb; error = "" }
    }

    Write-Log "[CLOUD] 云端热同步已退出(0)，但未解析到摘要 JSON，按成功处理。"
    return @{ status = "up_to_date"; parts_applied = 0; subtitles_inserted = 0; delta_size_kb = 0; error = "" }
}

if ($NotifyTest) {
    Send-ToastNotification "四禧丸子语料库 · 通知测试" "桌面提醒工作正常：开始占用 GPU、临时暂停、完成与失败均会在此提醒。"
    Write-Output "[OK] 已发送测试通知，请查看 Windows 右下角通知中心。"
    exit 0
}

if (-not (Test-Path $MainPy)) {
    Write-Log "[ERROR] 未找到主环境 Python: $MainPy"
    Send-ToastNotification "四禧丸子语料库 · 自动同步失败" "未找到主虚拟环境 Python，请检查 .venv 配置。"
    exit 1
}

# 单实例互斥锁：防止定时触发与手动触发重入冲突
$mutex = $null
$hasLock = $false
try {
    try {
        $mutex = New-Object System.Threading.Mutex($false, "Global\SiXiWanZiAutoSyncMutex")
    } catch {
        $mutex = New-Object System.Threading.Mutex($false, "Local\SiXiWanZiAutoSyncMutex")
    }
    try {
        $hasLock = $mutex.WaitOne(0, $false)
    } catch [System.Threading.AbandonedMutexException] {
        $hasLock = $true
    }

    if (-not $hasLock) {
        Write-Log "[SKIP] 已有另一个自动同步实例正在运行，本次跳过。"
        exit 0
    }

    $wallStart = Get-Date
    # 每次新同步启动时自动清理上次残留的暂停标记，实现「无需手动恢复，自动合并续跑」
    Clear-PauseSentinels

    Write-Log "============================================================"
    Write-Log "开始两段式增量自动同步 (limit=$Limit, cache_db=$CacheDbPath)"

    # ── 阶段 1：轻检查（零 GPU，仅把新分 P 登记到隔离缓存库） ──
    $stageRun = Invoke-StagingCmd @("stage", "--limit", "$Limit")
    $stageStdOut = $stageRun.StdOut
    $stageExit = $stageRun.ExitCode
    $stageInfo = $null
    try {
        if ($stageStdOut -and $stageStdOut.Trim()) {
            $stageInfo = ($stageStdOut | ConvertFrom-Json)
        }
    } catch {
        Write-Log "[ERROR] 解析阶段 1 输出 JSON 失败: $($_.Exception.Message)"
    }

    $queue = if ($stageInfo -and $stageInfo.queue) { $stageInfo.queue } else { Get-CacheStats }
    if ($null -eq $queue) {
        Write-Log "[ERROR] 阶段 1 失败且无法读取缓存库状态 (exit=$stageExit)。"
        Send-ToastNotification "四禧丸子语料库 · 自动同步失败" "阶段 1 回放列表检查异常，请查看 data\tmp_asr\auto_sync.log。"
        exit 1
    }

    $songQueueNote = if ([int]$queue.pending_song_parts -gt 0) { ", 待歌词补洗=$($queue.pending_song_parts)" } else { "" }
    Write-Log ("阶段 1 完成: 新登记待转录={0}, 短碎片={1}, 失败={2} | 缓存队列: 待转录={3} ({4}h), 待声纹={5}{6}, 待合入={7}" -f `
        ($stageInfo.parts_staged_pending -as [int]), ($stageInfo.parts_staged_short -as [int]), ($stageInfo.parts_failed -as [int]), `
        $queue.pending_asr_parts, $queue.pending_asr_hours, $queue.pending_sv_parts, $songQueueNote, ($queue.ready_to_commit_ok_parts + $queue.ready_to_commit_terminal_parts))

    if ($DryRun) {
        Write-Log "[DRY-RUN] 仅执行阶段 1 队列检查，不启动 GPU 转录与主库合入。"
        exit 0
    }

    # 若阶段 1 出错且缓存库里没有可执行任务，则发失败提醒退出
    if ($stageExit -ne 0 -and (-not $queue.has_gpu_work) -and (-not $queue.has_commit_work)) {
        $errSnippet = if ($stageInfo -and $stageInfo.errors -and $stageInfo.errors.Count -gt 0) { $stageInfo.errors[0] } else { "B 站回放列表拉取失败" }
        Write-Log "[ERROR] 阶段 1 拉取失败且无缓存任务: $errSnippet"
        Send-ToastNotification "四禧丸子语料库 · 自动同步失败" "$errSnippet（详见 auto_sync.log）"
        exit 1
    }

    # 没有任何新录播或积压任务：顺手检查云端是否滞后（如当天在 /debug 人工校对或手动补录）
    if ((-not $queue.has_gpu_work) -and (-not $queue.has_commit_work)) {
        $cloudIdle = Invoke-CloudDeltaSync
        if ($cloudIdle.status -eq "synced") {
            $idleMsg = "本地无新回放，已将主库最新改动热同步上云（+$($cloudIdle.parts_applied) 分 P / +$($cloudIdle.subtitles_inserted) 条字幕）。"
            Write-Log "[OK] $idleMsg"
            Send-ToastNotification "四禧丸子语料库 · 云端热同步完成" $idleMsg
            exit 0
        }
        if ($cloudIdle.status -eq "failed") {
            $idleErr = "本地无新回放，但云端差量热同步失败，可稍后手动运行 scripts\sync_to_cloud.ps1 -SyncOnly。日志: data\tmp_asr\auto_sync.log"
            Write-Log "[FAIL] $idleErr"
            Send-ToastNotification "四禧丸子语料库 · 云端同步异常" $idleErr
            exit 1
        }
        Write-Log "[OK] 未发现新回放或待处理任务，且云端无需同步，静默退出（零 GPU、零通知）。"
        exit 0
    }

    # ── 阶段 2：有任务才启动 GPU（全流程均在隔离缓存库中执行） ──
    $gpuUsed = $false
    $qwenExit = 0
    $svExit = 0
    $songExit = 0
    $normExit = 0

    if ($queue.has_gpu_work) {
        if (-not (Test-Path $QwenPy)) {
            Write-Log "[ERROR] 未找到 Qwen3-ASR 隔离环境 Python: $QwenPy"
            Send-ToastNotification "四禧丸子语料库 · 自动同步失败" "未找到 .venv-qwen-asr 环境，无法启动 GPU 转录。"
            exit 1
        }

        $gpuUsed = $true
        $songStartNote = if ([int]$queue.pending_song_parts -gt 0) { "，待歌词补洗 $($queue.pending_song_parts) 个分 P" } else { "" }
        $startMsg = "待处理：转录 $($queue.pending_asr_parts) 个分 P（约 $($queue.pending_asr_hours)h），声纹 $($queue.pending_sv_parts) 个分 P$songStartNote。如需暂停请运行 pause_auto_sync.ps1。"
        Write-Log "[GPU] $startMsg"
        Send-ToastNotification "四禧丸子语料库 · 正在占用 GPU" $startMsg

        # 2a. Qwen3-ASR-1.7B 转录（仅操作缓存库）
        if ([int]$queue.pending_asr_parts -gt 0) {
            $oldDbEnv = $env:ZJ_DB_PATH
            $env:ZJ_DB_PATH = $CacheDbPath
            $env:PYTORCH_CUDA_ALLOC_CONF = "garbage_collection_threshold:0.6,max_split_size_mb:64"
            try {
                Write-Log "==> [2a] 启动 Qwen3-ASR-1.7B 转录（目标缓存库: $CacheDbPath）..."
                & $QwenPy scripts\qwen3_backfill.py --mode pending --batch-size 36 --max-batch-sec 320 --max-align-tokens 3400 --prefetch 4 --log-file $LogFile
                $qwenExit = $LASTEXITCODE
            } finally {
                if ($null -eq $oldDbEnv) {
                    Remove-Item Env:ZJ_DB_PATH -ErrorAction SilentlyContinue
                } else {
                    $env:ZJ_DB_PATH = $oldDbEnv
                }
            }

            if (Test-PauseRequested) {
                Clear-PauseSentinels
                $rem = Get-CacheStats
                $remCnt = if ($rem) { [int]$rem.pending_asr_parts + [int]$rem.pending_sv_parts } else { 0 }
                $pauseMsg = "转录阶段已临时暂停并释放 GPU，主库未受影响；缓存库剩余 $remCnt 个待处理项，将在下次同步自动继续。"
                Write-Log "[PAUSED] $pauseMsg"
                Send-ToastNotification "四禧丸子语料库 · 已临时暂停（GPU 已释放）" $pauseMsg
                exit 0
            }
        }

        # 2b. 5-Prototype CAM++ 声纹打分（仅操作缓存库）
        $midQueue = Get-CacheStats
        if ($midQueue -and [int]$midQueue.pending_sv_parts -gt 0) {
            Write-Log "==> [2b] 启动 5-Prototype GPU 声纹打分（缓存库待打分 $($midQueue.pending_sv_parts) 个分 P）..."
            $svOut = & $MainPy run.py --db $CacheDbPath score-voiceprints --limit 0 2>&1 | Out-String
            $svExit = $LASTEXITCODE
            if ($svOut.Trim()) {
                [System.IO.File]::AppendAllText($LogFile, $svOut + "`n", [System.Text.UTF8Encoding]::new($false))
            }

            if (Test-PauseRequested) {
                Clear-PauseSentinels
                # 若声纹阶段暂停前已有同时完成转录+声纹的分 P，先做秒级纠错并原子合入主库
                $postPauseQueue = Get-CacheStats
                $committedMsg = ""
                if ($postPauseQueue -and $postPauseQueue.has_commit_work) {
                    if ([int]$postPauseQueue.ready_to_commit_ok_parts -gt 0) {
                        & $MainPy run.py --db $CacheDbPath normalize-corpus 2>&1 | Out-Null
                    }
                    $cRun = Invoke-StagingCmd @("commit")
                    if ($cRun.ExitCode -eq 0 -and $cRun.StdOut -and $cRun.StdOut.Trim()) {
                        $cInfo = ($cRun.StdOut | ConvertFrom-Json)
                        if ([int]$cInfo.committed_ok_parts -gt 0) {
                            $committedMsg = "（已顺手合入已完工分 P $($cInfo.committed_ok_parts) 个）"
                        }
                    }
                }
                $rem = Get-CacheStats
                $remCnt = if ($rem) { [int]$rem.pending_asr_parts + [int]$rem.pending_sv_parts + [int]$rem.pending_song_parts } else { 0 }
                $pauseMsg = "声纹阶段已临时暂停并释放 GPU$committedMsg；缓存库剩余 $remCnt 个待处理项，将在下次同步自动继续。"
                Write-Log "[PAUSED] $pauseMsg"
                Send-ToastNotification "四禧丸子语料库 · 已临时暂停（GPU 已释放）" $pauseMsg
                exit 0
            }
        }

        # 2b-song. 条件兜底：仅当缓存库存在未完成 AST 歌词清洗的 ok 分 P 时补跑（正常 2a 已前置过滤，此处零耗时跳过）
        $postSvQueue = Get-CacheStats
        if ($postSvQueue -and [int]$postSvQueue.pending_song_parts -gt 0) {
            $oldDbEnvSong = $env:ZJ_DB_PATH
            $env:ZJ_DB_PATH = $CacheDbPath
            $env:PYTORCH_CUDA_ALLOC_CONF = "garbage_collection_threshold:0.6,max_split_size_mb:64"
            try {
                Write-Log "==> [2b-song] 检测到缓存库有 $($postSvQueue.pending_song_parts) 个未完成歌词过滤的分 P，启动 AST 兜底清洗..."
                & $QwenPy scripts\clean_corpus_songs.py --limit 0 --prefetch 3 --log-file $LogFile
                $songExit = $LASTEXITCODE
            } finally {
                if ($null -eq $oldDbEnvSong) {
                    Remove-Item Env:ZJ_DB_PATH -ErrorAction SilentlyContinue
                } else {
                    $env:ZJ_DB_PATH = $oldDbEnvSong
                }
            }

            if (Test-PauseRequested) {
                Clear-PauseSentinels
                $postPauseQueue2 = Get-CacheStats
                $committedMsg2 = ""
                if ($postPauseQueue2 -and $postPauseQueue2.has_commit_work) {
                    if ([int]$postPauseQueue2.ready_to_commit_ok_parts -gt 0) {
                        & $MainPy run.py --db $CacheDbPath normalize-corpus 2>&1 | Out-Null
                    }
                    $cRun2 = Invoke-StagingCmd @("commit")
                    if ($cRun2.ExitCode -eq 0 -and $cRun2.StdOut -and $cRun2.StdOut.Trim()) {
                        $cInfo2 = ($cRun2.StdOut | ConvertFrom-Json)
                        if ([int]$cInfo2.committed_ok_parts -gt 0) {
                            $committedMsg2 = "（已顺手合入已完工分 P $($cInfo2.committed_ok_parts) 个）"
                        }
                    }
                }
                $rem2 = Get-CacheStats
                $remCnt2 = if ($rem2) { [int]$rem2.pending_asr_parts + [int]$rem2.pending_sv_parts + [int]$rem2.pending_song_parts } else { 0 }
                $pauseMsg2 = "歌词补洗阶段已临时暂停并释放 GPU$committedMsg2；缓存库剩余 $remCnt2 个待处理项，将在下次同步自动继续。"
                Write-Log "[PAUSED] $pauseMsg2"
                Send-ToastNotification "四禧丸子语料库 · 已临时暂停（GPU 已释放）" $pauseMsg2
                exit 0
            }
        }
    }

    # 2c. 缓存库词表纠错（仅当缓存库存在可合入的 ok 分 P 时执行）
    $preCommitQueue = Get-CacheStats
    if ($preCommitQueue -and [int]$preCommitQueue.ready_to_commit_ok_parts -gt 0) {
        Write-Log "==> [2c] 对缓存库已完工分 P 执行 v1.3 专有名词纠错..."
        $normOut = & $MainPy run.py --db $CacheDbPath normalize-corpus 2>&1 | Out-String
        $normExit = $LASTEXITCODE
        if ($normOut.Trim()) {
            [System.IO.File]::AppendAllText($LogFile, $normOut + "`n", [System.Text.UTF8Encoding]::new($false))
        }
    }

    # ── 阶段 3：严格门禁原子合入主库（仅彻底完工的分 P 写入主库） ──
    $commitInfo = $null
    $commitExit = 0
    if ($preCommitQueue -and $preCommitQueue.has_commit_work) {
        Write-Log "==> [3] 严格门禁原子合入主库..."
        $commitRun = Invoke-StagingCmd @("commit")
        $commitRaw = $commitRun.StdOut
        $commitExit = $commitRun.ExitCode
        try {
            if ($commitRaw -and $commitRaw.Trim()) {
                $commitInfo = ($commitRaw | ConvertFrom-Json)
            }
        } catch {
            Write-Log "[ERROR] 解析合入结果 JSON 失败: $($_.Exception.Message)"
        }
    }

    # ── 阶段 4：云端差量热同步（仅同步已通过门禁合入主库的改动，零停服） ──
    $cloudRes = Invoke-CloudDeltaSync

    $afterQueue = Get-CacheStats
    $elapsedMin = [math]::Round(((Get-Date) - $wallStart).TotalMinutes, 1)
    $okParts = if ($commitInfo) { [int]$commitInfo.committed_ok_parts } else { 0 }
    $termParts = if ($commitInfo) { [int]$commitInfo.committed_terminal_parts } else { 0 }
    $okLines = if ($commitInfo) { [int]$commitInfo.committed_subtitles } else { 0 }
    $remAsr = if ($afterQueue) { [int]$afterQueue.pending_asr_parts } else { 0 }
    $remSv = if ($afterQueue) { [int]$afterQueue.pending_sv_parts } else { 0 }
    $remSong = if ($afterQueue) { [int]$afterQueue.pending_song_parts } else { 0 }

    $cloudSuffix = ""
    if ($cloudRes.status -eq "synced") {
        $cloudSuffix = "，已热同步上云（+$($cloudRes.parts_applied) 分 P）"
    } elseif ($cloudRes.status -eq "up_to_date") {
        $cloudSuffix = "，云端已与本地一致"
    }

    $failReasons = @()
    if ($stageExit -ne 0) { $failReasons += "回放列表检查异常" }
    if ($qwenExit -ne 0) { $failReasons += "Qwen3 转录存在失败分 P" }
    if ($svExit -ne 0) { $failReasons += "声纹打分存在失败分 P" }
    if ($songExit -ne 0) { $failReasons += "歌词兜底清洗存在失败分 P" }
    if ($normExit -ne 0) { $failReasons += "词表纠错返回异常" }
    if ($commitExit -ne 0) { $failReasons += "原子合入主库失败" }
    if ($remAsr -gt 0 -or $remSv -gt 0 -or $remSong -gt 0) { $failReasons += "缓存库仍有未完成项（待转录=$remAsr，待声纹=$remSv，待歌词补洗=$remSong）" }
    if ($cloudRes.status -eq "failed") { $failReasons += "云端差量热同步失败（可稍后补跑 sync_to_cloud.ps1 -SyncOnly）" }

    if ($failReasons.Count -gt 0) {
        $reasonStr = ($failReasons -join "；")
        $body = "$reasonStr。已完成分 P 已入库（+$okParts 分 P / +$okLines 条$cloudSuffix），未完成项安全留在缓存库。日志: data\tmp_asr\auto_sync.log"
        Write-Log "[FAIL] $body"
        Send-ToastNotification "四禧丸子语料库 · 自动同步异常（GPU 已释放）" $body
        exit 1
    }

    $doneMsg = if ($okParts -gt 0) {
        "本次原子合入主库 +$okParts 个分 P（+$okLines 条字幕）$cloudSuffix，耗时 $elapsedMin 分钟，GPU 已释放。"
    } elseif ($termParts -gt 0) {
        "本次同步 $termParts 个无语音/短碎片元信息$cloudSuffix，耗时 $elapsedMin 分钟，GPU 已释放。"
    } elseif ($cloudRes.status -eq "synced") {
        "本次将主库最新改动热同步上云（+$($cloudRes.parts_applied) 分 P / +$($cloudRes.subtitles_inserted) 条字幕），耗时 $elapsedMin 分钟。"
    } else {
        "同步检查完成$cloudSuffix，耗时 $elapsedMin 分钟。"
    }
    Write-Log "[OK] $doneMsg"
    if ($gpuUsed -or $okParts -gt 0 -or $cloudRes.status -eq "synced") {
        Send-ToastNotification "四禧丸子语料库 · 同步完成（GPU 已释放）" $doneMsg
    }
    exit 0
} finally {
    if ($hasLock -and $null -ne $mutex) {
        try { $mutex.ReleaseMutex() } catch {}
    }
    if ($null -ne $mutex) {
        try { $mutex.Dispose() } catch {}
    }
}
