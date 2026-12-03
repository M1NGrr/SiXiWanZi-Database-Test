# AGENTS.md — 四禧丸子直播语料库项目协作规范

本文件对本仓库后续所有任务与 Agent 会话默认生效。

---

## 1. 运维速查表自动同步更新（必须遵守）

* **强制联动更新 `OPS_CHEATSHEET.md`**：凡新增、修改或删除任何本地运维脚本（`scripts/*.ps1` / `scripts/*.py`）、增量同步机制（`sixiwanzi_corpus/ingest.py` / `incremental_staging.py` / `manual_backfill.py` / `sync_delta.py`）、CLI 子命令或参数（`sixiwanzi_corpus/cli.py`）、私有运维接口（`backend/routers/admin.py`）或定时任务配置时，**必须同步更新项目根目录的 `OPS_CHEATSHEET.md`**（包括文件位置、作用说明、启动/状态/暂停/中止命令与最新核对基线）。
* **执行运维命令前先查速查表**：当用户要求执行同步、补录、暂停、中止或状态检查等本地操作时，优先以 `OPS_CHEATSHEET.md` 中记录的规范命令为准。

---

## 2. 双 Python 虚拟环境隔离规范

严禁在两个环境之间混装 PyTorch / CUDA / ONNX 依赖：

* **主环境 `.venv`（Python 3.13 + CUDA 12 `onnxruntime-gpu==1.24.4`）**：
  * 用于 `run.py` 全部子命令、CAM++ 声纹打分、词表纠错、隔离缓存库编排、FastAPI 服务与测试。
  * 运行单元测试必须使用：`.\.venv\Scripts\python.exe -m pytest -v`（不要直接调用 `pytest.exe`）。
* **Qwen3-ASR 隔离环境 `.venv-qwen-asr`（Python 3.12 + CUDA 12.8 `torch` + `qwen-asr`）**：
  * 仅用于执行 `scripts\qwen3_backfill.py`。
  * 运行前必须设置：`$env:PYTORCH_CUDA_ALLOC_CONF = "garbage_collection_threshold:0.6,max_split_size_mb:64"`。

---

## 3. 增量机制与架构红线

1. **隔离缓存库保护总库完整性**：
   * 定时/自动增量同步的所有中间态（`pending`、部分转录、未声纹、暂停残留、失败项）必须仅在隔离缓存库 `data/incremental_cache.db` 中执行；
   * 只有通过严格准入门禁（`subtitle_status='ok' + subtitle_lan='asr-qwen3-1.7b' + line_count>0 + voiceprint_status='done'` 及终态无语音元信息）的分 P 才允许原子合入主库 `data/sixiwanzi_subtitles.db`，且绝不覆盖主库已有 `ok` 分 P。
2. **临时暂停零恢复成本**：
   * 自动同步暂停后无需手动恢复操作，`scripts/auto_sync.ps1` 在退出暂停态与下次启动时必须自动清理暂停哨兵，并将剩余任务合并到下一次同步继续。
3. **主动补录入口不外显**：
   * 单视频/民间录播主动补录入口（`run.py backfill-video` 与 `/api/v1/admin/videos/backfill`）仅保留在后端与 CLI，不在公开前端外显，且不干扰官方回放列表增量机制。
4. **不恢复已废止方案**：
   * 不恢复 `faster-whisper` 链路、B 站 `ai-zh` 字幕轨抓取、旧版关键词场景打标（`scene_tagger.py`）、`clip_planner.py` 以及 Windows WDDM 下 Qwen3/声纹双进程分片。
   * 保持现有 SQLite 表兼容列（如 `scene_type` 等）不破坏现役大库结构，保留 `ZJ_*` 环境变量命名兼容。

---

## 4. 安全、开源署名与仓库卫生

1. **严格保留上游 MIT 署名**：不得删除或篡改指向 `https://github.com/RicojrH/zhijiang-database` 与原作者 `@没品人类之一`（`https://space.bilibili.com/396896138`）的致谢、元数据与 `LICENSE`。
2. **严禁提交大文件与敏感凭证**：`.env`、`.cloud_sync.env`、`HANDOVER.md`、`data/*.db*`（含 `incremental_cache.db`）、`data/models/`、`data/cache/`、`data/tmp_asr/` 严禁入库。
3. **公私接口彻底隔离**：云端公网服务必须使用 `backend.app:public_app`（`ZJ_ENABLE_ADMIN=0`），绝不暴露 `/api/v1/admin/*` 与 `/debug` / `/admin`。

---

## 5. 本地 Shell 与 Git 操作规范

* **Shell 环境**：本机为 Windows PowerShell 5.1，不支持 `&&` / `||`，命令串联请使用 `;` 并检查 `$LASTEXITCODE`；多行内联 Python 使用 here-string `@' ... '@ | .\.venv\Scripts\python.exe -`。
* **推送 GitHub**：非交互环境下走本机代理与 `gh` 凭证助手，避免 `git-credential-manager` 卡住：
  ```powershell
  $env:GIT_TERMINAL_PROMPT = "0"
  $env:GCM_INTERACTIVE = "never"
  git -c http.proxy=http://127.0.0.1:7897 -c https.proxy=http://127.0.0.1:7897 -c "credential.helper=" -c "credential.helper=!gh auth git-credential" push origin HEAD
  ```
