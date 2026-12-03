# 本地增量与运维速查表（OPS Cheatsheet）

> **维护约定（自动同步更新）**：凡在本仓库新增、修改或删除任何本地运维脚本、增量同步逻辑、CLI 子命令或定时任务参数时，**必须同步更新本文件**，确保文档与当前主线代码保持一致。  
> **最后核对基线**：`main` @ `6c19b0b`（2026-12-03）  
> **运行环境前提**：所有命令默认在项目根目录 `C:\Users\M1NG\.t3\projects\project` 的 Windows PowerShell 5.1 中执行（命令串联用 `;`，不使用 `&&`）。

---

## 一、核心脚本与模块总览

| 模块 / 脚本位置 | 核心作用 | 是否写主库 | 是否占 GPU |
| :--- | :--- | :---: | :---: |
| `scripts/manage_auto_sync_task.ps1` | 管理 Windows 定时任务 `SiXiWanZi-AutoSync`（安装 / 改时间 / 查状态 / 立即触发 / 暂停 / 卸载） | 否 | 否 |
| `scripts/auto_sync.ps1` | 两段式增量自动同步主脚本（单实例锁 + 隔离缓存库 + 4 类 Windows 桌面提醒 + 自动清理暂停标记） | 仅完工分 P 原子合入 | 有新任务时占 GPU |
| `scripts/pause_auto_sync.ps1` | 一键临时暂停正在运行的自动同步（当前分 P 落库到缓存库即退，无需手动恢复） | 否 | 释放 GPU |
| `sixiwanzi_corpus/incremental_staging.py` | 隔离缓存库引擎（`stage` 发现登记 / `status` 查队列 / `commit` 严格门禁原子合入主库） | 仅 `commit` 原子写入 | 否 |
| `sixiwanzi_corpus/manual_backfill.py`（`run.py backfill-video`） | 主动补录单个视频（支持民间录播、按投稿时间插入时间轴，一键完成转录 + 声纹 + 纠错 + 优化） | 是（直接补入主库） | 是（除非 `--register-only`） |
| `scripts/run_qwen3_correction.ps1` | 主库手动一键收口流水线（Qwen3-ASR → 声纹 → 词表纠错 → FTS5 优化） | 是 | 是 |
| `sixiwanzi_corpus/cli.py`（`run.py`） | 全功能 CLI 入口（登录、查库、手动抓列表、声纹、纠错、检索、本地 Web 服务等） | 视子命令 | 仅声纹/补录 |
| `scripts/sync_to_cloud.ps1` | 本地追新并差量热同步上云（当前暂缓使用，预留） | 本地+云端 | 可选（`-SyncOnly` 不占） |

---

## 二、日常定时自动同步（主力机制 · 隔离缓存库）

默认已注册 Windows 计划任务 **`SiXiWanZi-AutoSync`**：每晚 **`21:00`（UTC+8）** 隐藏黑框触发，若关机错过则下次开机登录后自动补跑（`StartWhenAvailable = True`）。

### 执行内容说明
1. **阶段 1（零 GPU）**：对比主库 `data\sixiwanzi_subtitles.db`（只读）与缓存库 `data\incremental_cache.db`，扫描 4 位成员最新回放列表（自动发现新场次及同 BV 追加的新分 P），仅将缺失分 P 写入缓存库。无新任务且缓存库无积压时**静默退出（不占 GPU、不弹通知）**。
2. **阶段 2（占 GPU）**：弹出「正在占用 GPU」桌面通知，在缓存库内依次执行 `Qwen3-ASR-1.7B` 转录 → `5-Prototype CAM++` 声纹打分 → `v1.3` 专有名词纠错。
3. **阶段 3（原子合入）**：仅将彻底完工（`ok + asr-qwen3-1.7b + line_count>0 + voiceprint_status='done'`）的分 P 原子合入主库并做 `optimize-db`，同时清理缓存库已合入项；未完成/失败项保留在缓存库不污染主库。完成后弹出结果通知。

### 常用命令（启动 / 状态 / 暂停 / 中止 / 维护）

```powershell
# 【查看状态】查看定时任务状态（下次运行/上次结果）+ 隔离缓存库待处理队列
powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action status

# 【立即启动·后台】通过 Windows 计划任务立刻后台跑一次（隐藏黑框 + 桌面通知）
powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action run

# 【立即启动·前台】直接在当前终端执行并实时看输出（支持自定义检查场数 -Limit）
powershell -ExecutionPolicy Bypass -File scripts\auto_sync.ps1 -Limit 10

# 【仅干跑检查】只执行阶段 1 扫描并登记到缓存库，不占 GPU、不合入主库
powershell -ExecutionPolicy Bypass -File scripts\auto_sync.ps1 -DryRun

# 【测试桌面通知】发送一条测试 Toast 确认右下角通知正常
powershell -ExecutionPolicy Bypass -File scripts\auto_sync.ps1 -NotifyTest

# 【临时暂停·推荐】优雅暂停：当前正在处理的分 P 落库到缓存库后安全退出并释放 GPU
# 无需手动恢复，暂停标记会自动清理，未完成任务将在下次定时同步自动合并继续
powershell -ExecutionPolicy Bypass -File scripts\pause_auto_sync.ps1
# （等价命令）
powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action pause

# 【修改定时时间 / 重新安装任务】（24 小时制 HH:mm，默认 21:00）
powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action install -Time 21:00 -Limit 10

# 【卸载定时任务】停用自动定时同步（不影响本地代码和数据库）
powershell -ExecutionPolicy Bypass -File scripts\manage_auto_sync_task.ps1 -Action uninstall
```

### 紧急强制中止（立刻杀进程释放 GPU）

> 优先使用上面的 `pause_auto_sync.ps1`（约 1~2 分钟优雅落库退出）；若急需秒级释放显存，由于所有中间态都在隔离缓存库中，强杀**不会损坏总转录库**（仅当前未落库的那个分 P 下次需重跑）：

```powershell
# 1. 停止计划任务并查看仍在运行的同步/转录/声纹进程 PID
Stop-ScheduledTask -TaskName "SiXiWanZi-AutoSync" -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'auto_sync|qwen3_backfill|score-voiceprints|backfill-video' } | Select-Object ProcessId, Name, CommandLine | Format-List

# 2. 按查到的 PID 强制结束（把 <PID> 替换为实际数字）
Stop-Process -Id <PID> -Force
```

---

## 三、隔离缓存库手动控制（`sixiwanzi_corpus/incremental_staging.py`）

用于排查积压、手动只跑缓存发现或手动触发原子合入（默认缓存库路径 `data\incremental_cache.db`）：

```powershell
# 查看缓存库队列统计（待转录 / 待声纹 / 待合入数量）
.\.venv\Scripts\python.exe -m sixiwanzi_corpus.incremental_staging status

# 仅执行阶段 1：扫描 B 站最新回放并将主库缺失的新分 P 登记到缓存库（主库零写入）
.\.venv\Scripts\python.exe -m sixiwanzi_corpus.incremental_staging stage --limit 10

# 仅执行阶段 3：将缓存库中已彻底完工的分 P 原子合入主库并清理缓存库
.\.venv\Scripts\python.exe -m sixiwanzi_corpus.incremental_staging commit
```

---

## 四、单视频主动补录（民间录播 / 非官方回放列表）

* **代码位置**：`sixiwanzi_corpus/manual_backfill.py`（CLI：`run.py backfill-video`；私有 API：`POST /api/v1/admin/videos/backfill`，不在前端外显）
* **作用**：添加未进入官方「直播回放」列表的视频（含民间录播组投稿），默认**按 B 站投稿时间插入时间轴**，一键完成登记 → Qwen3-ASR → 5-Prototype 声纹 → 词表纠错 → FTS5 优化，不影响定时增量机制。

```powershell
# 【标准一键补录】支持裸 BV 号或完整 B 站链接（民间录播必须用 --up 指定归属成员：沐霂 / 又一 / 恬豆 / 梨安）
.\.venv\Scripts\python.exe run.py backfill-video "https://www.bilibili.com/video/BV1xxxxxxxxx/" --up 沐霂 --note "民间录播补档"

# 【仅登记不立刻占 GPU】登记为 pending，稍后交给 run_qwen3_correction.ps1 统一转录
.\.venv\Scripts\python.exe run.py backfill-video BV1xxxxxxxxx --up 沐霂 --register-only

# 【进阶选项】只补特定分 P / 手动覆写日期（原投稿日期会保留在 extra_meta）/ 强制重录已有分 P
.\.venv\Scripts\python.exe run.py backfill-video BV1xxxxxxxxx --up 沐霂 --pages 1,2 --pub-date 2026-11-23
.\.venv\Scripts\python.exe run.py backfill-video BV1xxxxxxxxx --up 沐霂 --force
```

---

## 五、主库手动分步命令（备选 / 人工维护）

当不想走隔离缓存库、需要直接对主库 `data\sixiwanzi_subtitles.db` 执行单步操作时使用：

```powershell
# 1. 手动登记官方回放列表新分 P 到主库（已自动支持按总时长增长发现同 BV 追加分 P；--check-new-parts 可强制复检全部 BV）
.\.venv\Scripts\python.exe run.py ingest-up all --limit 10
.\.venv\Scripts\python.exe run.py ingest-bvid BV1xxxxxxxxx --check-new-parts

# 2. 重试此前元信息抓取失败的 BV 号
.\.venv\Scripts\python.exe run.py retry-failed

# 3. 主库一键转录与收口（Qwen3-ASR -> 声纹 -> 纠错 -> FTS5 优化）
powershell -ExecutionPolicy Bypass -File scripts\run_qwen3_correction.ps1 -Mode pending
#   优雅暂停该手动脚本（当前分 P 完成后退出）：
New-Item -ItemType File -Force data\tmp_asr\PAUSE_QWEN3 | Out-Null
#   恢复前手动删除暂停标记：
Remove-Item -Force -ErrorAction SilentlyContinue data\tmp_asr\PAUSE_QWEN3

# 4. 单独执行后处理步骤
.\.venv\Scripts\python.exe run.py score-voiceprints --limit 0     # 仅对未打分分 P 跑 GPU 声纹（暂停：创建 data\tmp_asr\PAUSE_SV）
.\.venv\Scripts\python.exe run.py normalize-corpus                # 按 v1.3 规则做 FTS5 探针纠错（加 --dry-run 仅预览）
.\.venv\Scripts\python.exe run.py optimize-db                     # 压缩 FTS5 索引并截断 WAL

# 5. 软隐藏已失效或不需要展示的视频/分 P（1=恢复可见，0=隐藏）
.\.venv\Scripts\python.exe run.py set-visibility BV1xxxxxxxxx 0
```

---

## 六、登录态、状态诊断与本地服务

```powershell
# 检查 / 扫码续期 B 站 Cookie（拉取音频流建议保持有效登录态）
.\.venv\Scripts\python.exe run.py check-auth
.\.venv\Scripts\python.exe run.py login

# 查看主库统计（体积 / 分 P 数 / 字幕数 / 最新收录录播）
.\.venv\Scripts\python.exe run.py stats

# 查看最近自动同步运行日志（最新 60 行）
Get-Content data\tmp_asr\auto_sync.log -Tail 60 -Encoding UTF8

# 查看 GPU 显存与占用情况
nvidia-smi

# 启动本地 Web 服务（公开检索页: http://127.0.0.1:8000/ ；本地后台校对台: http://127.0.0.1:8000/admin）
.\.venv\Scripts\python.exe run.py serve

# 运行全量自动化单元测试（务必用 .venv Python 的 -m pytest）
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 七、云端热同步（当前暂缓，后续启用参考）

| 脚本位置 | 用途 | 常用命令 |
| :--- | :--- | :--- |
| `scripts/sync_to_cloud.ps1` | 将本地主库新增/改动分 P 差量热同步至云端只读库（零停服） | `powershell -ExecutionPolicy Bypass -File scripts\sync_to_cloud.ps1 -SyncOnly`（仅同步本地已有增量，不重复抓取转录） |
| `scripts/deploy_code_only.ps1` | 仅发布最新代码与公告 `config/announcements.json` 并重启云端服务（不动云端数据库） | `powershell -ExecutionPolicy Bypass -File scripts\deploy_code_only.ps1` |
