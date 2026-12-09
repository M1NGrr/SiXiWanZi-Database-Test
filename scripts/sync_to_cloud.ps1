param(
    [int]$Limit = 10,
    [int]$ChunkParts = 200,
    [switch]$SkipIngest,
    [switch]$SkipAsr,
    [switch]$SyncOnly,
    [switch]$NonInteractive
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# 锁定所有缓存与临时目录在 E 盘项目内，绝不占用 C 盘
$env:HF_HOME = Join-Path $Root "data\cache\huggingface"
$env:TMP = Join-Path $Root "data\tmp_asr"
$env:TEMP = $env:TMP
New-Item -ItemType Directory -Force -Path $env:HF_HOME, $env:TMP | Out-Null

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "未找到虚拟环境 Python: $Py"
}

# 读取或首次引导配置 .cloud_sync.env（已在 .gitignore 中排除，不上传 GitHub）
$ConfFile = Join-Path $Root ".cloud_sync.env"
$Conf = @{
    CLOUD_HOST    = ""
    CLOUD_APP_DIR = "/opt/sixiwanzi"
    PUBLIC_URL    = ""
    INGEST_LIMIT  = "$Limit"
}
if (Test-Path $ConfFile) {
    Get-Content $ConfFile -Encoding UTF8 | ForEach-Object {
        if ($_ -match '^\s*([^#=]+?)\s*=\s*(.*)\s*$') {
            $Conf[$matches[1].Trim()] = $matches[2].Trim()
        }
    }
}

if (-not $Conf["CLOUD_HOST"]) {
    if ($NonInteractive) {
        throw "非交互模式下未检测到 .cloud_sync.env 中的 CLOUD_HOST 配置。"
    }
    Write-Host "========================================================" -ForegroundColor Cyan
    Write-Host " 首次运行增量同步配置（配置将保存在本地 .cloud_sync.env）" -ForegroundColor Cyan
    Write-Host "========================================================" -ForegroundColor Cyan
    $ip = (Read-Host "请输入你的云服务器公网 IP 或 root@IP（例如 47.xx.xx.xx）").Trim()
    if (-not $ip) { throw "未输入服务器地址，已取消。" }
    if ($ip -notmatch '@') { $ip = "root@$ip" }
    $Conf["CLOUD_HOST"] = $ip
    $lines = @(
        "CLOUD_HOST=$($Conf['CLOUD_HOST'])"
        "CLOUD_APP_DIR=$($Conf['CLOUD_APP_DIR'])"
        "PUBLIC_URL=$($Conf['PUBLIC_URL'])"
        "INGEST_LIMIT=$($Conf['INGEST_LIMIT'])"
    )
    [System.IO.File]::WriteAllLines($ConfFile, $lines, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "[OK] 已保存服务器配置到 $ConfFile`n" -ForegroundColor Green
}

$CloudHost   = $Conf["CLOUD_HOST"]
$CloudAppDir = $Conf["CLOUD_APP_DIR"]
$PublicUrl   = $Conf["PUBLIC_URL"].TrimEnd("/")
if ($PSBoundParameters.ContainsKey("Limit")) {
    $EffLimit = $Limit
} elseif ($Conf["INGEST_LIMIT"]) {
    $EffLimit = [int]$Conf["INGEST_LIMIT"]
} else {
    $EffLimit = 10
}

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host " 四禧丸子直播语料库 · 本地增量更新 & 极速热同步上云" -ForegroundColor Cyan
Write-Host " 目标服务器: $CloudHost ($CloudAppDir)" -ForegroundColor Gray
Write-Host " 公开站点:   $PublicUrl" -ForegroundColor Gray
Write-Host "========================================================`n" -ForegroundColor Cyan

# 同步前先抓一眼公网首页当前数据，方便结束后对比
$BeforeStats = $null
try {
    $BeforeStats = Invoke-RestMethod -Uri "$PublicUrl/api/v1/stats" -TimeoutSec 10
    Write-Host ("[同步前公网首页] 字幕: {0:N0} 条 | 有效分P: {1:N0} | 时间跨度: {2} ~ {3}" -f `
        $BeforeStats.subtitles_total, $BeforeStats.video_parts_ok, $BeforeStats.date_min, $BeforeStats.date_max) -ForegroundColor DarkGray
} catch {
    Write-Host "[提示] 暂未读取到同步前公网统计，继续执行同步..." -ForegroundColor Yellow
}

# ── 第 1 步：本地增量登记新回放 + Qwen3-ASR 转录 + 声纹打分 + 词表纠错 ──
if (-not $SyncOnly -and -not $SkipIngest) {
    Write-Host "`n==> [1/5] 增量拉取 4 位成员最新直播回放元信息（每人检查最近 $EffLimit 场）..." -ForegroundColor Cyan
    & $Py run.py ingest-up all --limit $EffLimit
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[WARN] 抓取阶段返回非零状态（可能是 B 站 Cookie 过期，可运行 python run.py login 续期）" -ForegroundColor Yellow
    }

    if (-not $SkipAsr) {
        $QwenPy = Join-Path $Root ".venv-qwen-asr\Scripts\python.exe"
        if (-not (Test-Path $QwenPy)) {
            throw "未找到 Qwen3-ASR 虚拟环境 Python: $QwenPy"
        }
        $env:PYTORCH_CUDA_ALLOC_CONF = "garbage_collection_threshold:0.6,max_split_size_mb:64"
        Write-Host "`n==> [2/5] 调用本地 GPU Qwen3-ASR-1.7B 转录待处理新分 P..." -ForegroundColor Cyan
        & $QwenPy scripts\qwen3_backfill.py --mode pending

        Write-Host "`n==> [3/5] 为新转录分 P 执行 5-Prototype GPU 声纹打分..." -ForegroundColor Cyan
        & $Py run.py score-voiceprints --limit 0
    } else {
        Write-Host "`n==> [2-3/5] 已按参数跳过本地 Qwen3-ASR 与声纹打分 (-SkipAsr)" -ForegroundColor DarkGray
    }

    Write-Host "`n==> [4/5] 执行专有名词纠错修复与 FTS5 索引优化..." -ForegroundColor Cyan
    & $Py run.py normalize-corpus
    & $Py run.py optimize-db
} else {
    Write-Host "`n==> [1-4/5] 已跳过本地抓取，直接比对并同步本地与云端的差异数据..." -ForegroundColor DarkGray
}

# ── 第 2 步：远程清单比对 + 分批生成并热合并增量补丁包（防低配云主机大包 OOM） ──
Write-Host "`n==> [5/5] 拉取云端数据清单并计算极速增量补丁（单批上限: $ChunkParts 分P）..." -ForegroundColor Cyan
$ManifestFile = Join-Path $Root "data\tmp_asr\remote_manifest.json"
$DeltaFile    = Join-Path $Root "data\tmp_asr\sixiwanzi_delta.json.gz"
Remove-Item -Force -ErrorAction SilentlyContinue $ManifestFile, $DeltaFile

$SshArgs = @()
if ($NonInteractive) {
    $SshArgs = @("-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30")
}

# 先尽力拉取最新脚本（仅拉一次；若 GitHub 偶发波动不阻断已有 sync-manifest 差量同步）
& ssh @SshArgs $CloudHost "cd $CloudAppDir && (git pull --ff-only -q >/dev/null 2>&1 || true)" | Out-Null

$Round = 0
$TotalPartsApplied = 0
$TotalSubsInserted = 0
$TotalDeltaKb = 0.0
$PrevTotalChanged = -1
$LastApplyInfo = $null

while ($true) {
    $Round += 1
    Remove-Item -Force -ErrorAction SilentlyContinue $ManifestFile, $DeltaFile

    $RemoteManifestJson = & ssh @SshArgs $CloudHost "cd $CloudAppDir && .venv/bin/python run.py sync-manifest"
    if ($LASTEXITCODE -ne 0) {
        throw "SSH 拉取云端清单失败，请检查网络连接或服务器密码/密钥。"
    }
    [System.IO.File]::WriteAllText($ManifestFile, ($RemoteManifestJson -join "`n"), (New-Object System.Text.UTF8Encoding($false)))

    $ExportArgs = @("run.py", "export-delta", "--remote-manifest", $ManifestFile, "--out", $DeltaFile)
    if ($ChunkParts -gt 0) {
        $ExportArgs += @("--max-parts", "$ChunkParts")
    }
    $ExportOut = & $Py @ExportArgs
    if ($LASTEXITCODE -ne 0) { throw "本地生成增量补丁失败。" }
    $ExportInfo = ($ExportOut -join "`n") | ConvertFrom-Json

    $TotalChangedNow = [int]$ExportInfo.parts_total_changed
    if ($Round -eq 1) {
        Write-Host ("    本地分P: {0} | 云端分P: {1} | 需同步分P: {2}（新增 {3}，更新 {4}）" -f `
            $ExportInfo.local_parts, $ExportInfo.remote_parts, $TotalChangedNow, `
            $ExportInfo.parts_new, $ExportInfo.parts_updated) -ForegroundColor White

        if ([int]$ExportInfo.parts_changed -eq 0) {
            Remove-Item -Force -ErrorAction SilentlyContinue $ManifestFile, $DeltaFile
            Write-Host "`n[OK] 云端数据库已与本地 100% 一致，无需上传任何数据！" -ForegroundColor Green
            $summaryJson = @{
                status             = "up_to_date"
                parts_applied      = 0
                subtitles_inserted = 0
                delta_size_kb      = 0
                batches            = 0
            } | ConvertTo-Json -Compress
            Write-Output "[CLOUD_SYNC_JSON] $summaryJson"
            exit 0
        }
    } elseif ([int]$ExportInfo.parts_changed -eq 0) {
        break
    }

    if ($PrevTotalChanged -ge 0 -and $TotalChangedNow -ge $PrevTotalChanged) {
        throw "分批增量同步未收敛（上轮剩余 $PrevTotalChanged 分P，本轮仍为 $TotalChangedNow 分P），已中止以防死循环。"
    }
    $PrevTotalChanged = $TotalChangedNow

    # ── 第 3 步：秒传小补丁到云端服务器并 WAL 热写入（零停服） ──
    $BatchTag = if ($ExportInfo.parts_remaining -gt 0 -or $Round -gt 1) { "[批次 $Round | 剩余 $($ExportInfo.parts_remaining) 分P] " } else { "" }
    Write-Host ("`n    {0}正在上传增量补丁 ({1} 分P / {2:N0} 条字幕 / {3} KB) 到 {4} ..." -f `
        $BatchTag, $ExportInfo.parts_changed, $ExportInfo.subtitles_exported, $ExportInfo.delta_size_kb, $CloudHost) -ForegroundColor Cyan
    & scp @SshArgs $DeltaFile "${CloudHost}:/tmp/sixiwanzi_delta.json.gz"
    if ($LASTEXITCODE -ne 0) { throw "SCP 上传补丁失败。" }

    Write-Host ("    {0}正在云端热合并入库并增量更新 FTS5 索引（不中断公网访问）..." -f $BatchTag) -ForegroundColor Cyan
    $ApplyOut = & ssh @SshArgs $CloudHost "cd $CloudAppDir && .venv/bin/python run.py apply-delta /tmp/sixiwanzi_delta.json.gz && rm -f /tmp/sixiwanzi_delta.json.gz"
    if ($LASTEXITCODE -ne 0) { throw "云端合并补丁失败。" }
    $ApplyInfo = ($ApplyOut -join "`n") | ConvertFrom-Json

    $TotalPartsApplied += [int]$ApplyInfo.parts_applied
    $TotalSubsInserted += [int]$ApplyInfo.subtitles_inserted
    $TotalDeltaKb      += [double]$ExportInfo.delta_size_kb
    $LastApplyInfo      = $ApplyInfo

    if ([int]$ExportInfo.parts_remaining -le 0) {
        break
    }
}

Remove-Item -Force -ErrorAction SilentlyContinue $ManifestFile, $DeltaFile

# ── 第 4 步：自动验收公网首页实时统计数据 ──
Write-Host "`n========================================================" -ForegroundColor Green
Write-Host " 增量热同步成功！共 $Round 批，写入 $TotalPartsApplied 个分P / $TotalSubsInserted 条字幕（累计 $([math]::Round($TotalDeltaKb, 2)) KB）" -ForegroundColor Green
try {
    $AfterStats = Invoke-RestMethod -Uri "$PublicUrl/api/v1/stats" -Headers @{ "Cache-Control" = "no-cache" } -TimeoutSec 10
    $deltaSubs = if ($BeforeStats) { $AfterStats.subtitles_total - $BeforeStats.subtitles_total } else { $TotalSubsInserted }
    $deltaParts = if ($BeforeStats) { $AfterStats.video_parts_ok - $BeforeStats.video_parts_ok } else { $TotalPartsApplied }
    $deltaSubsStr = if ($deltaSubs -ge 0) { "+{0:N0}" -f $deltaSubs } else { "{0:N0}" -f $deltaSubs }
    $deltaPartsStr = if ($deltaParts -ge 0) { "+{0:N0}" -f $deltaParts } else { "{0:N0}" -f $deltaParts }
    Write-Host (" 公网首页实时数据 ($PublicUrl)：") -ForegroundColor Green
    Write-Host ("   已收录纠错字幕 : {0:N0} 条（本次 {1}）" -f $AfterStats.subtitles_total, $deltaSubsStr) -ForegroundColor White
    Write-Host ("   覆盖有效分P    : {0:N0} 个分P（本次 {1}）" -f $AfterStats.video_parts_ok, $deltaPartsStr) -ForegroundColor White
    Write-Host ("   收录时间跨度   : {0} ~ {1}" -f $AfterStats.date_min, $AfterStats.date_max) -ForegroundColor White
    Write-Host ("   库最近更新时间 : {0} (UTC)" -f $AfterStats.latest_updated_at) -ForegroundColor White
} catch {
    Write-Host " 云端库统计已更新：$($LastApplyInfo.live_stats | ConvertTo-Json -Compress)" -ForegroundColor White
}
Write-Host "========================================================" -ForegroundColor Green
$summaryJson = @{
    status             = "synced"
    parts_applied      = [int]$TotalPartsApplied
    subtitles_inserted = [int]$TotalSubsInserted
    delta_size_kb      = [math]::Round($TotalDeltaKb, 2)
    batches            = [int]$Round
} | ConvertTo-Json -Compress
Write-Output "[CLOUD_SYNC_JSON] $summaryJson"
