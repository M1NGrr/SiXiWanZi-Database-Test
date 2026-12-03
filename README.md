# 四禧丸子直播语料库 — 直播回放 AI 字幕语料库与检索系统

面向二创剪辑师与社区粉丝的四禧丸子直播回放字幕语料库，覆盖 **沐霂、又一、恬豆、梨安** 4 位成员的 B 站直播回放（支持直播回放元信息增量登记、本地 GPU **`Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B`** 统一语音转录、5-Prototype CAM++ 声纹分离、专有名词纠错、同音/数词模糊检索与前后端分离部署）。

- **当前版本**：`v0.4.0`（2026-11-28）
- **维护者**：`M1NG`
- **本仓库地址**：https://github.com/M1NGrr/SiXiWanZi-Database-Test
- **开源协议**：[MIT License](LICENSE)
- **本地运维速查表**：见 [OPS_CHEATSHEET.md](OPS_CHEATSHEET.md)
- **云端部署参考**：见 [DEPLOY.md](DEPLOY.md)

---

## 上游开源致谢（MIT License）

本项目基于开源项目 **[RicojrH/zhijiang-database](https://github.com/RicojrH/zhijiang-database)**（枝江数据库）进行二次配置与适配开发，特此向原作者 **B 站 [`@没品人类之一`](https://space.bilibili.com/396896138)** 致谢！

- 原项目核心架构（SQLite FTS5 中文分词检索、B 站回放增量抓取、GPU Whisper 补录流水线、分级纠错与模糊检索、前后端分离与增量热同步引擎）均源自上游仓库，并完整保留原 MIT 版权声明。
- 本仓库主要完成面向 **四禧丸子（沐霂 / 又一 / 恬豆 / 梨安）** 的数据源配置、Qwen3-ASR-1.7B 统一转录与隔离缓存库定时同步流水线、5-Prototype CAM++ 声纹识别、专有名词纠错与同音词表及前端视觉主题适配。

---

## 覆盖成员与数据源

| 成员 | B 站正式昵称 | UID | 粉丝名 | 应援色 | 回放列表 `series_id` |
| --- | --- | --- | --- | --- | --- |
| **沐霂** | 沐霂是MUMU呀 | `1878154667` | 小沐标 | `#A1D29A` | `2004017` |
| **又一** | 又一充电中 | `1217754423` | 酥酥又 | `#E3BA09` | `1975929` |
| **恬豆** | 恬豆发芽了 | `1660392980` | 恬豆包 | `#A7C9D3` | `1961996` |
| **梨安** | 梨安不迷路 | `1900141897` | 向心梨 | `#E38691` | `2001839` |

> **关于数据库文件**：SQLite 语料库文件体积较大，且 B 站登录 Cookie（`.env`）属于个人敏感凭证，均已加入 `.gitignore`，不包含在 Git 仓库内；请按下方步骤在本地自行抓取构建。

---

## 核心特性

- **前后端彻底分离**：
  - `frontend/`：纯静态响应式公开前端（适配手机 / 平板 / 电脑），按 4 位成员官方应援色区分角色，支持成员多选、声音来源筛选（主播原声 / 无关音轨）、上下双翻页/跳页、前后 25 秒上下文展开、一键复制与直达 B 站原视频时间戳；
  - `backend/`：FastAPI 后端区分 `public_app`（公网纯只读检索接口 `/api/v1/*`，零写操作、零 Cookie 暴露）与 `local_app`（本地运维管理 `/api/v1/admin/*` 与 `/debug` 调试台）。
- **高性能中文全文检索**：SQLite WAL + FTS5 外部内容索引 + 中英混排字符级分词，支持单字、多词 AND、日期与 BV 号过滤。
- **统一 Qwen3-ASR 采集、隔离缓存定时同步与声纹分离闭环**：
  - 直连 4 位成员 B 站「直播回放」列表（`series_id`），增量登记新分 P 元信息（支持同 BV 追加新分 P 自动发现），并提供单视频主动补录后端入口（`run.py backfill-video`）以按投稿时间补录民间录播；
  - 配套隔离缓存库定时同步与桌面提醒脚本（[scripts/auto_sync.ps1](scripts/auto_sync.ps1)、[scripts/manage_auto_sync_task.ps1](scripts/manage_auto_sync_task.ps1)、[scripts/pause_auto_sync.ps1](scripts/pause_auto_sync.ps1)），中间态完全在缓存库流转，仅彻底完工分 P 原子合入主库；
  - 全量录播统一由独立环境本地 GPU **`Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B`** 高速转录（[scripts/run_qwen3_correction.ps1](scripts/run_qwen3_correction.ps1)），结合成员定制热词上下文、NumPy 向量化能量 VAD、两段解耦动态分桶推理、停顿/防拉伸智能断句与 5-Prototype CAM++ 声纹识别，实现高精度中文口语字幕与精准时间戳。
- **专有名词纠错、同音与数词双向模糊搜索**：内置 [config/correction_rules.json](config/correction_rules.json)（v1.3）分级纠错规则、同音/别称扩展词表（如 `四禧丸子`/`小沐标`/`向心梨`/`恬豆包` 等）及中文↔阿拉伯数词双向模糊检索（如 `39%` ↔ `百分之三十九`、`12点` ↔ `十二点`），全局繁转简（`zhconv`）。

---

## 目录结构

```text
├── backend/                     # FastAPI 独立后端（公网只读 public_app / 本地运维 local_app）
│   ├── app.py
│   ├── debug_console.html       # 仅本地运维模式挂载在 /debug
│   └── routers/
│       ├── public.py            # 公网只读 API (/api/v1/*)
│       └── admin.py             # 本地私有运维 API (/api/v1/admin/*)
├── frontend/                    # 独立静态公开前端（可直接托管至 Cloudflare Pages / Nginx / FastAPI）
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── config.js                # 唯一配置入口（API_BASE / 维护者 / 仓库链接）
├── config/
│   ├── up_list.json             # 4 位成员 UID、应援色、粉丝名与「直播回放」列表 ID
│   ├── correction_rules.json    # Tier 1/2 专有名词纠错规则与 Tier 3 同音模糊词表
│   ├── voiceprints.json         # 4 位成员 CAM++ 声纹特征库
│   └── announcements.json       # 站点公告与更新动态（实时生效）
├── sixiwanzi_corpus/            # 核心数据层（检索、抓取、GPU ASR 补录、声纹打分、增量同步）
├── scripts/                     # 本地 GPU 补录、代码部署与云端增量同步脚本
├── tests/
│   └── test_pipeline.py         # 端到端单元测试
├── DEPLOY.md                    # 云端公网部署参考教程
├── requirements.txt             # 核心与云端后端轻量依赖
├── requirements-qwen-asr.txt    # 独立环境本地 GPU Qwen3-ASR-1.7B 转录依赖（Python 3.12 + CUDA 12.8）
└── requirements-sv.txt          # 本地 GPU CAM++ 声纹识别可选依赖
```

---

## 快速开始（本地开发与自建库）

```powershell
# 1. 创建虚拟环境并安装核心依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 初始化数据库 & 扫码登录 B 站（拉取纯音频流与降低风控建议配置登录态）
python run.py init-db
python run.py login

# 3. 增量登记新直播回放元信息（默认检查 4 人各自的「直播回放」列表，--limit 5 先试抓，0 为全量）
python run.py ingest-up all --limit 5

# 4. 在独立 .venv-qwen-asr 环境中一键执行 Qwen3-ASR-1.7B 转录 -> 声纹打分 -> 词表纠错 -> FTS5 优化
powershell -ExecutionPolicy Bypass -File scripts\run_qwen3_correction.ps1 -Mode pending

# （也可按需单独执行后处理步骤）
# python run.py score-voiceprints --limit 0
# python run.py normalize-corpus
# python run.py optimize-db

# 5. 启动本地服务（公开前端: http://127.0.0.1:8000/  本地运维台: http://127.0.0.1:8000/debug）
python run.py serve
```

---

## 反馈与致谢

- 欢迎在 [GitHub Issues](https://github.com/M1NGrr/SiXiWanZi-Database-Test/issues) 反馈错词、Bug 与功能建议。
- 再次感谢上游项目 **[RicojrH/zhijiang-database](https://github.com/RicojrH/zhijiang-database)** 原作者 **B 站 [`@没品人类之一`](https://space.bilibili.com/396896138)** 的开源贡献！
