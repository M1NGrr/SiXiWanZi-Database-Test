# Frontend（独立公开前端目录）

本目录为纯静态公开检索前端，可直接由 FastAPI 托管（`ZJ_SERVE_FRONTEND=1`）或独立部署至 Cloudflare Pages / Vercel / Nginx。

## 对接后端只读 API 契约（`backend/routers/public.py`）

云端部署后端时，使用只读实例启动：

```bash
uvicorn backend.app:public_app --host 0.0.0.0 --port 8000
```

前端仅请求以下 **纯只读 JSON 接口**（完整 OpenAPI Schema 见后端 `/docs` 与 `/openapi.json`）：

| 方法 | 路径 | 用途 |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | 健康检查 |
| `GET` | `/api/v1/members` | 获取 4 位成员应援色、粉丝名与站点元数据 |
| `GET` | `/api/v1/announcements` | 读取实时站点公告与更新动态 |
| `GET` | `/api/v1/stats` | 展示首页语料规模统计（总场次、总字幕条数、成员分布、最新录播） |
| `GET` | `/api/v1/search` | 核心全文检索（`q`, `up_name`, `date_from`, `date_to`, `bvid`, `speaker_source`, `host_only`, `fuzzy`, `context_lines`, `sort`, `limit`, `offset`） |
| `GET` | `/api/v1/videos` | 分页浏览已入库的直播回放列表 |
| `GET` | `/api/v1/videos/{bvid}/subtitles` | 按时间窗口读取某场直播的前后上下文字幕 |

> 说明：`/api/v1/admin/*` 与 `/debug` / `/admin` 仅在本地运维模式开启，云端 `public_app` 下完全不存在，保证公网只读安全。
