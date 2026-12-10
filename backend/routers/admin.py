"""本地私有运维管理 API（登录态配置、合集抓取、单视频主动补录、人工校对与数据库优化）.

重要：仅在本地管理模式（ZJ_ENABLE_ADMIN=1）下挂载，云端对外服务默认完全关闭此路由。
"""

from __future__ import annotations

import base64
import io
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import qrcode
import qrcode.image.svg
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from sixiwanzi_corpus.bilibili_client import BilibiliClient
from sixiwanzi_corpus.config import load_config, save_cookie_to_env
from sixiwanzi_corpus.db import CorpusDB
from sixiwanzi_corpus.ingest import ingest_bvids, ingest_from_up
from sixiwanzi_corpus.manual_backfill import (
    backfill_manual_video,
    extract_bvid,
    parse_override_pub_date,
    precheck_manual_video,
    resolve_staged_backfill,
)
from sixiwanzi_corpus.normalizer import (
    DEFAULT_RULES_PATH,
    add_fuzzy_group,
    append_literal_replace_rule,
    delete_fuzzy_group,
    delete_replace_rule,
    extract_manual_edit_candidates,
    get_correction_rules,
    ignore_edit_candidate,
    preview_literal_replace_rule,
    preview_replace_rule,
    run_corpus_normalization,
    unignore_edit_candidate,
    update_fuzzy_group,
    upsert_replace_rule,
)
from sixiwanzi_corpus.search import build_bilibili_jump_url, format_sec_hms


class VisibilityPatchRequest(BaseModel):
    page: Optional[int] = Field(default=None, description="为空则更新该 BV 号全部分 P")
    is_visible: int = Field(..., ge=0, le=1, description="1=可见，0=隐藏")


class ScenePatchRequest(BaseModel):
    page: Optional[int] = Field(default=None, description="为空则更新该 BV 号全部分 P")
    scene_type: Literal["solo", "group", "unknown"] = Field(..., description="单播(solo) / 团播(group) / 未定(unknown)")
    locked: bool = Field(default=True, description="是否锁定 scene_locked=1 防止后续自动重算覆盖")
    note: str = Field(default="", max_length=200, description="人工标注备注")


class CookieSaveRequest(BaseModel):
    cookie: str = Field(min_length=1, description="B 站 Cookie 字符串或单独的 SESSDATA 值")


class IngestStartRequest(BaseModel):
    target: str = Field(default="all", description="UP 简称（如 沐霂）、UID 或 all")
    limit: int = Field(default=5, ge=0, le=5000, description="每位 UP 抓取条数，0 表示抓取该合集全部")
    since_date: Optional[str] = Field(default=None, description="起始日期 YYYY-MM-DD")
    until_date: Optional[str] = Field(default=None, description="截止日期 YYYY-MM-DD")
    bvids: List[str] = Field(default_factory=list, description="可选：直接指定若干 BV 号抓取")
    force: bool = Field(default=False, description="是否覆盖已入库分 P")
    check_new_parts: bool = Field(default=False, description="是否强制复检远端分 P 列表以发现同 BV 追加的新分 P")


class ManualBackfillPrecheckRequest(BaseModel):
    video: str = Field(..., min_length=6, description="B 站 BV 号或完整视频链接")
    up_name: Optional[str] = Field(
        default=None,
        description="归属成员简称/别名/UID（沐霂/又一/恬豆/梨安；非官方账号投稿的民间录播必填）",
    )
    pages: Optional[List[int]] = Field(default=None, description="可选：仅检查指定分 P 列表")
    pub_date: Optional[str] = Field(
        default=None, description="可选：覆写日期 YYYY-MM-DD（默认按视频投稿时间）"
    )


class ManualBackfillRequest(BaseModel):
    video: str = Field(..., min_length=6, description="B 站 BV 号或完整视频链接")
    up_name: Optional[str] = Field(
        default=None,
        description="归属成员简称/别名/UID（沐霂/又一/恬豆/梨安；非官方账号投稿的民间录播必填）",
    )
    pages: Optional[List[int]] = Field(default=None, description="可选：仅补录指定分 P 列表")
    pub_date: Optional[str] = Field(
        default=None, description="可选：覆写日期 YYYY-MM-DD（默认严格按 B 站视频投稿时间）"
    )
    title: Optional[str] = Field(default=None, description="可选：自定义标题（默认使用 B 站原标题）")
    note: str = Field(default="", max_length=300, description="可选：补录备注")
    register_only: bool = Field(
        default=False, description="True=仅登记为 pending 立即返回；False=后台一键完成隔离暂存转录/查重/声纹/纠错/合入"
    )
    skip_dedup: bool = Field(default=False, description="跳过转录后主库 FTS5 文本重合查重门禁")
    skip_voiceprint: bool = Field(default=False, description="跳过声纹打分")
    skip_normalize: bool = Field(default=False, description="跳过专有名词纠错")
    skip_optimize: bool = Field(default=False, description="跳过 FTS5 索引优化")
    force: bool = Field(default=False, description="是否强制重录已有分 P")


class ManualBackfillResolveRequest(BaseModel):
    action: Literal["commit", "discard"] = Field(
        ..., description="commit=复用暂存转录结果强行声纹入库；discard=放弃并清理暂存（主库零改动）"
    )
    bvid: Optional[str] = Field(default=None, description="可选：显式指定待裁决的 BV 号（默认取当前挂起任务）")


class SubtitleEditRequest(BaseModel):
    content: Optional[str] = Field(default=None, description="修订后的字幕正文（不传则保持不变）")
    speaker_label: Optional[str] = Field(
        default=None,
        pattern="^(unknown|host|mixed|external)$",
        description="修订后的声音来源标签：host | mixed | external | unknown",
    )
    speaker_name: Optional[str] = Field(
        default=None,
        description="修订后的成员名（沐霂/又一/恬豆/梨安），external/unknown 时自动清空",
    )
    note: str = Field(default="", max_length=300, description="可选校对备注")


class BatchSpeakerEditRequest(BaseModel):
    subtitle_ids: List[int] = Field(..., min_length=1, description="要批量修正声音来源的字幕 ID 列表")
    speaker_label: str = Field(
        ...,
        pattern="^(unknown|host|mixed|external)$",
        description="目标声音来源标签：host | mixed | external | unknown",
    )
    speaker_name: Optional[str] = Field(
        default=None,
        description="目标成员名（host/mixed 时必填或按单条 up_name 兜底）",
    )
    note: str = Field(default="", max_length=300, description="可选批量校对备注")


class ResegmentLineItem(BaseModel):
    start_sec: float = Field(..., ge=0.0, description="新字幕起始秒数")
    end_sec: float = Field(..., ge=0.0, description="新字幕结束秒数")
    content: str = Field(..., min_length=1, max_length=1000, description="新字幕正文")
    speaker_label: str = Field(
        default="unknown",
        pattern="^(unknown|host|mixed|external)$",
        description="声音来源标签：host | mixed | external | unknown",
    )
    speaker_name: Optional[str] = Field(
        default=None, description="归属成员名（external/unknown 自动清空）"
    )
    lock_speaker: bool = Field(
        default=True, description="是否同步锁定该句声音来源（speaker_locked=1）"
    )


class ResegmentRequest(BaseModel):
    subtitle_ids: List[int] = Field(..., min_length=1, description="同分 P 内连续相邻的原字幕 ID 列表")
    segments: List[ResegmentLineItem] = Field(
        default_factory=list,
        description="重分后的新字幕列表（传空数组 [] 表示删除所选废句）",
    )
    note: str = Field(default="", max_length=300, description="可选校对备注")


class LiteralRuleRequest(BaseModel):
    wrong_term: str = Field(..., min_length=1, max_length=60, description="ASR 高频误识别错词")
    right_term: str = Field(..., min_length=1, max_length=60, description="规范目标词")
    note: str = Field(default="", max_length=200, description="规则备注")
    apply_corpus: bool = Field(default=True, description="写入规则后是否立即执行全库批量修复")


class ReplaceRuleRequest(BaseModel):
    id: Optional[str] = Field(default=None, max_length=64, description="可选规则 ID（不填则自动生成）")
    tier: int = Field(default=1, ge=1, le=2, description="1=全局/低歧义替换，2=带上下文边界保护正则")
    target: str = Field(..., min_length=1, max_length=80, description="规范目标词")
    pattern: str = Field(..., min_length=1, max_length=500, description="Python 正则匹配表达式")
    fts_probes: List[str] = Field(..., min_length=1, description="用于 FTS5 快速初筛的探针词列表")
    up_names: List[str] = Field(default_factory=list, description="可选：仅对指定成员生效，留空则全员生效")
    min_pub_date: Optional[str] = Field(default=None, description="可选：起始发布日期 YYYY-MM-DD")
    max_pub_date: Optional[str] = Field(default=None, description="可选：截止发布日期 YYYY-MM-DD")
    ignore_case: bool = Field(default=False, description="是否忽略英文大小写")
    note: str = Field(default="", max_length=300, description="规则说明备注")
    apply_corpus: bool = Field(default=False, description="保存规则后是否立即仅对该规则执行全库清洗")


class NormalizeRunRequest(BaseModel):
    dry_run: bool = Field(default=True, description="True=仅预览影响条数与样例，False=实际落库")
    rule_id: Optional[str] = Field(default=None, description="可选：仅针对某一条规则运行清洗")


class FuzzyGroupRequest(BaseModel):
    terms: List[str] = Field(..., min_length=2, description="同音/别称模糊搜索词组（至少 2 个词条）")


class CandidateIgnoreRequest(BaseModel):
    wrong_term: str = Field(..., min_length=1, max_length=60, description="候选原错词")
    right_term: str = Field(..., min_length=1, max_length=60, description="候选目标词")
    reason: str = Field(default="", max_length=200, description="可选忽略原因")


def _normalize_cookie_input(raw: str) -> str:
    text = (raw or "").strip()
    if "=" not in text and text:
        return f"SESSDATA={text}"
    return text


def _make_qr_svg_data_uri(url: str) -> str:
    qr = qrcode.QRCode(box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(image_factory=qrcode.image.svg.SvgPathImage)
    buf = io.BytesIO()
    img.save(buf)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def build_admin_router(db: CorpusDB, *, rules_path: Optional[Path] = None) -> APIRouter:
    router = APIRouter(prefix="/api/v1/admin", tags=["Local Admin API (Private)"])
    eff_rules_path = Path(rules_path) if rules_path else DEFAULT_RULES_PATH

    ingest_lock = threading.Lock()
    ingest_state: Dict[str, Any] = {
        "running": False,
        "current_target": "",
        "logs": [],
        "last_summary": "",
        "last_finished_at": None,
    }

    backfill_lock = threading.Lock()
    backfill_state: Dict[str, Any] = {
        "running": False,
        "bvid": "",
        "stage": "idle",
        "progress": 0,
        "stage_label": "空闲",
        "duplicate_report": None,
        "pending_resolution": None,
        "logs": [],
        "last_result": None,
        "last_error": None,
        "last_finished_at": None,
    }

    def _append_backfill_log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with backfill_lock:
            backfill_state["logs"].append(f"[{ts}] {msg}")
            if len(backfill_state["logs"]) > 500:
                backfill_state["logs"] = backfill_state["logs"][-500:]

    def _set_backfill_stage(stage: str, progress: int, label: str) -> None:
        with backfill_lock:
            backfill_state["stage"] = stage
            backfill_state["progress"] = max(0, min(100, int(progress)))
            backfill_state["stage_label"] = label

    def _append_log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with ingest_lock:
            ingest_state["logs"].append(f"[{ts}] {msg}")
            if len(ingest_state["logs"]) > 500:
                ingest_state["logs"] = ingest_state["logs"][-500:]

    @router.get("/auth/status", summary="检查本地 B 站 Cookie 登录态")
    def auth_status() -> Dict[str, Any]:
        cfg = load_config(db_path=db.db_path)
        if not cfg.bilibili_cookie:
            return {"is_login": False, "uname": "", "mid": 0, "has_sessdata": False}
        try:
            with BilibiliClient(cookie=cfg.bilibili_cookie, delay=0.0, jitter=0.0) as bili:
                return bili.verify_login()
        except Exception as exc:
            return {
                "is_login": False,
                "uname": "",
                "mid": 0,
                "has_sessdata": bool("SESSDATA=" in cfg.bilibili_cookie),
                "error": str(exc),
            }

    @router.post("/auth/cookie", summary="保存手动粘贴的 B 站 Cookie 至 .env")
    def auth_save_cookie(body: CookieSaveRequest) -> Dict[str, Any]:
        cookie_str = _normalize_cookie_input(body.cookie)
        save_cookie_to_env(cookie_str)
        with BilibiliClient(cookie=cookie_str, delay=0.0, jitter=0.0) as bili:
            info = bili.verify_login()
        return {"saved": True, **info}

    @router.post("/auth/qrcode", summary="生成 B 站官方扫码登录二维码")
    def auth_generate_qrcode() -> Dict[str, Any]:
        try:
            qr = BilibiliClient.generate_login_qrcode()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"生成 B 站登录二维码失败: {exc}")
        return {
            "qrcode_key": qr["qrcode_key"],
            "url": qr["url"],
            "qr_svg_data_uri": _make_qr_svg_data_uri(qr["url"]),
        }

    @router.get("/auth/qrcode/poll", summary="轮询 B 站扫码登录状态")
    def auth_poll_qrcode(qrcode_key: str = Query(..., min_length=4)) -> Dict[str, Any]:
        res = BilibiliClient.poll_login_qrcode(qrcode_key)
        code = int(res.get("code", -1))
        status_map = {
            0: "登录成功！Cookie 已自动保存到本地 .env",
            86101: "等待手机 B 站 App 扫码...",
            86090: "已扫码，请在手机上点击确认登录...",
            86038: "二维码已失效，请重新生成",
        }
        if code == 0 and res.get("cookie"):
            save_cookie_to_env(res["cookie"])
        return {
            "code": code,
            "message": res.get("message", ""),
            "status_text": status_map.get(code, res.get("message", "")),
        }

    @router.post("/ingest/start", summary="启动后台增量抓取任务")
    def start_ingest(body: IngestStartRequest) -> Dict[str, Any]:
        with ingest_lock:
            if ingest_state["running"]:
                raise HTTPException(status_code=409, detail="当前已有抓取任务正在运行")
            ingest_state["running"] = True
            ingest_state["logs"] = []
            ingest_state["current_target"] = body.target
            ingest_state["last_summary"] = ""

        def _worker() -> None:
            try:
                cfg = load_config(db_path=db.db_path)
                total_registered = 0
                total_skip = 0
                total_fail = 0

                if body.bvids:
                    _append_log(f"开始按指定 BV 号拉取回放元信息 ({len(body.bvids)} 个)...")
                    s = ingest_bvids(
                        db,
                        cfg,
                        body.bvids,
                        force=body.force,
                        check_new_parts=body.check_new_parts,
                        progress_cb=_append_log,
                    )
                    total_registered += s.parts_registered
                    total_skip += s.parts_skipped
                    total_fail += s.parts_failed
                else:
                    targets = (
                        [m.up_name for m in cfg.members]
                        if body.target.lower() == "all"
                        else [body.target]
                    )
                    eff_limit = None if body.limit == 0 else body.limit
                    for t in targets:
                        with ingest_lock:
                            ingest_state["current_target"] = t
                        s = ingest_from_up(
                            db,
                            cfg,
                            t,
                            limit=eff_limit,
                            source="auto",
                            since_date=body.since_date,
                            until_date=body.until_date,
                            force=body.force,
                            check_new_parts=body.check_new_parts,
                            progress_cb=_append_log,
                        )
                        total_registered += s.parts_registered
                        total_skip += s.parts_skipped
                        total_fail += s.parts_failed

                summary_str = (
                    f"新登记待 Qwen3 转录分P {total_registered}，跳过 {total_skip}，失败 {total_fail}"
                )
                _append_log(f"任务结束：{summary_str}")
                with ingest_lock:
                    ingest_state["last_summary"] = summary_str
            except Exception as exc:
                _append_log(f"抓取任务异常中止：{exc}")
                with ingest_lock:
                    ingest_state["last_summary"] = f"异常: {exc}"
            finally:
                with ingest_lock:
                    ingest_state["running"] = False
                    ingest_state["current_target"] = ""
                    ingest_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "target": body.target, "limit": body.limit}

    @router.get("/ingest/status", summary="查询后台抓取实时进度与日志")
    def ingest_status() -> Dict[str, Any]:
        with ingest_lock:
            return dict(ingest_state)

    @router.post(
        "/videos/backfill/precheck",
        summary="单视频主动补录前置零 GPU 查重预检（比对主库同成员相近日期/时长/标题场次）",
    )
    def manual_backfill_precheck_endpoint(body: ManualBackfillPrecheckRequest) -> Dict[str, Any]:
        cfg = load_config(db_path=db.db_path)
        try:
            bvid = extract_bvid(body.video)
            if body.pub_date:
                parse_override_pub_date(body.pub_date)
            if body.up_name and body.up_name.strip():
                if cfg.resolve_member(body.up_name.strip()) is None:
                    valid = " / ".join(m.up_name for m in cfg.members)
                    raise ValueError(f"无法识别归属成员 {body.up_name!r}，请指定：{valid}")
            return precheck_manual_video(
                db,
                cfg,
                bvid,
                up_name=body.up_name,
                pages_filter=body.pages,
                pub_date_override=body.pub_date,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"拉取视频信息或查重预检失败: {exc}")

    @router.post(
        "/videos/backfill",
        summary="主动补录单个视频（支持民间录播/非回放列表视频，隔离暂存+FTS5查重门禁；仅本地后端私有入口）",
    )
    def manual_backfill_video_endpoint(body: ManualBackfillRequest) -> Dict[str, Any]:
        cfg = load_config(db_path=db.db_path)
        try:
            bvid = extract_bvid(body.video)
            if body.pub_date:
                parse_override_pub_date(body.pub_date)
            if body.up_name and body.up_name.strip():
                if cfg.resolve_member(body.up_name.strip()) is None:
                    valid = " / ".join(m.up_name for m in cfg.members)
                    raise ValueError(f"无法识别归属成员 {body.up_name!r}，请指定：{valid}")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        if body.register_only:
            try:
                return backfill_manual_video(
                    db,
                    cfg,
                    bvid,
                    up_name=body.up_name,
                    pages_filter=body.pages,
                    pub_date_override=body.pub_date,
                    title_override=body.title,
                    note=body.note,
                    register_only=True,
                    force=body.force,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"补录登记失败: {exc}")

        with backfill_lock:
            if backfill_state["running"]:
                raise HTTPException(status_code=409, detail="当前已有主动补录任务正在运行")
            backfill_state["running"] = True
            backfill_state["bvid"] = bvid
            backfill_state["stage"] = "registering"
            backfill_state["progress"] = 5
            backfill_state["stage_label"] = f"正在启动隔离暂存补录 ({bvid})..."
            backfill_state["duplicate_report"] = None
            backfill_state["pending_resolution"] = None
            backfill_state["logs"] = []
            backfill_state["last_result"] = None
            backfill_state["last_error"] = None

        def _bf_worker() -> None:
            try:
                res = backfill_manual_video(
                    db,
                    cfg,
                    bvid,
                    up_name=body.up_name,
                    pages_filter=body.pages,
                    pub_date_override=body.pub_date,
                    title_override=body.title,
                    note=body.note,
                    register_only=False,
                    skip_dedup=body.skip_dedup,
                    skip_voiceprint=body.skip_voiceprint,
                    skip_normalize=body.skip_normalize,
                    skip_optimize=body.skip_optimize,
                    force=body.force,
                    progress_cb=_append_backfill_log,
                    stage_cb=_set_backfill_stage,
                )
                with backfill_lock:
                    backfill_state["last_result"] = res
                    if res.get("status") == "duplicate_blocked":
                        backfill_state["duplicate_report"] = res.get("duplicate_report")
                        backfill_state["pending_resolution"] = {
                            "bvid": res.get("bvid") or bvid,
                            "pages": body.pages,
                            "force": body.force,
                            "skip_voiceprint": body.skip_voiceprint,
                            "skip_normalize": body.skip_normalize,
                            "skip_optimize": body.skip_optimize,
                        }
                    else:
                        backfill_state["duplicate_report"] = None
                        backfill_state["pending_resolution"] = None
            except Exception as exc:
                _append_backfill_log(f"主动补录失败：{exc}")
                with backfill_lock:
                    backfill_state["last_error"] = str(exc)
                    backfill_state["stage"] = "failed"
                    backfill_state["stage_label"] = f"补录失败：{exc}"
            finally:
                with backfill_lock:
                    backfill_state["running"] = False
                    backfill_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        threading.Thread(target=_bf_worker, daemon=True).start()
        return {"started": True, "bvid": bvid, "status_url": "/api/v1/admin/videos/backfill/status"}

    @router.post(
        "/videos/backfill/resolve",
        summary="人工裁决被 FTS5 查重拦截在暂存库的补录任务（discard=放弃清理 / commit=免重跑转录强行入库）",
    )
    def manual_backfill_resolve_endpoint(body: ManualBackfillResolveRequest) -> Dict[str, Any]:
        cfg = load_config(db_path=db.db_path)
        with backfill_lock:
            if backfill_state["running"]:
                raise HTTPException(status_code=409, detail="当前已有主动补录任务正在运行，请稍后")
            pending = dict(backfill_state["pending_resolution"]) if backfill_state.get("pending_resolution") else None

        target_bvid = (body.bvid or "").strip() or (str(pending["bvid"]) if pending else "")
        if not target_bvid:
            raise HTTPException(status_code=400, detail="当前没有待裁决的暂存补录任务")
        try:
            target_bvid = extract_bvid(target_bvid)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        eff_pages = pending.get("pages") if pending else None
        eff_force = bool(pending.get("force", False)) if pending else False
        eff_skip_vp = bool(pending.get("skip_voiceprint", False)) if pending else False
        eff_skip_norm = bool(pending.get("skip_normalize", False)) if pending else False
        eff_skip_opt = bool(pending.get("skip_optimize", False)) if pending else False

        if body.action == "discard":
            try:
                res = resolve_staged_backfill(
                    db,
                    cfg,
                    target_bvid,
                    action="discard",
                    pages_filter=eff_pages,
                    progress_cb=_append_backfill_log,
                    stage_cb=_set_backfill_stage,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            with backfill_lock:
                backfill_state["pending_resolution"] = None
                backfill_state["duplicate_report"] = None
                backfill_state["last_result"] = res
                backfill_state["last_error"] = None
                backfill_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            return res

        # action == "commit"：后台复用暂存字幕执行声纹 + 纠错 + 原子合入主库
        with backfill_lock:
            backfill_state["running"] = True
            backfill_state["bvid"] = target_bvid
            backfill_state["stage"] = "voiceprinting"
            backfill_state["progress"] = 74
            backfill_state["stage_label"] = f"管理员强行入库：复用暂存字幕，启动声纹打分 ({target_bvid})..."
            backfill_state["duplicate_report"] = None
            backfill_state["pending_resolution"] = None
            backfill_state["last_error"] = None

        def _resolve_worker() -> None:
            try:
                res = resolve_staged_backfill(
                    db,
                    cfg,
                    target_bvid,
                    action="commit",
                    pages_filter=eff_pages,
                    skip_voiceprint=eff_skip_vp,
                    skip_normalize=eff_skip_norm,
                    skip_optimize=eff_skip_opt,
                    force=eff_force,
                    progress_cb=_append_backfill_log,
                    stage_cb=_set_backfill_stage,
                )
                with backfill_lock:
                    backfill_state["last_result"] = res
            except Exception as exc:
                _append_backfill_log(f"强行入库失败：{exc}")
                with backfill_lock:
                    backfill_state["last_error"] = str(exc)
                    backfill_state["stage"] = "failed"
                    backfill_state["stage_label"] = f"强行入库失败：{exc}"
            finally:
                with backfill_lock:
                    backfill_state["running"] = False
                    backfill_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        threading.Thread(target=_resolve_worker, daemon=True).start()
        return {
            "started": True,
            "action": "commit",
            "bvid": target_bvid,
            "status_url": "/api/v1/admin/videos/backfill/status",
        }

    @router.get("/videos/backfill/status", summary="查询主动补录后台任务进度、阶段与查重拦截报告")
    def manual_backfill_status() -> Dict[str, Any]:
        with backfill_lock:
            return dict(backfill_state)

    @router.patch("/videos/{bvid}/visibility", summary="设置视频分 P 可见性（1=可见，0=隐藏）")
    def patch_video_visibility(bvid: str, body: VisibilityPatchRequest) -> Dict[str, Any]:
        updated = db.update_visibility(bvid, body.page, body.is_visible)
        if updated == 0:
            raise HTTPException(status_code=404, detail=f"未找到视频记录: {bvid}")
        return {"status": "ok", "bvid": bvid, "page": body.page, "affected_rows": updated}

    @router.patch("/videos/{bvid}/scene", summary="人工修正并锁定视频分 P 的单播/团播标签")
    def patch_video_scene(bvid: str, body: ScenePatchRequest) -> Dict[str, Any]:
        reason = f"manual:{body.note.strip()}" if body.note.strip() else "manual"
        res = db.update_part_scene_type(
            bvid,
            body.page,
            body.scene_type,
            confidence=1.0,
            reason=reason,
            locked=body.locked,
            force_locked=True,
        )
        if res["updated_parts"] == 0 and res["skipped_locked"] == 0:
            raise HTTPException(status_code=404, detail=f"未找到视频记录: {bvid}")
        return {"status": "ok", **res}

    @router.post("/db/optimize", summary="大批量抓取后优化 FTS5 索引与回收 WAL")
    def optimize_db() -> Dict[str, Any]:
        return db.optimize_db()

    @router.patch("/subtitles/{subtitle_id}", summary="人工校对单条字幕正文与/或声音来源")
    def patch_subtitle(subtitle_id: int, body: SubtitleEditRequest) -> Dict[str, Any]:
        if body.content is None and body.speaker_label is None:
            raise HTTPException(status_code=400, detail="请至少修改字幕内容或声音来源之一")
        try:
            res = db.edit_subtitle(
                subtitle_id,
                content=body.content,
                speaker_label=body.speaker_label,
                speaker_name=body.speaker_name,
                note=body.note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        sub = res["subtitle"]
        sub["start_hms"] = format_sec_hms(float(sub["start_sec"]))
        sub["end_hms"] = format_sec_hms(float(sub["end_sec"]))
        sub["jump_url"] = build_bilibili_jump_url(
            str(sub["bvid"]), int(sub["page"]), float(sub["start_sec"])
        )
        return res

    @router.post("/subtitles/batch-speaker", summary="批量修正多条字幕的声音来源并锁定")
    def batch_patch_speaker(body: BatchSpeakerEditRequest) -> Dict[str, Any]:
        try:
            return db.batch_edit_speakers(
                body.subtitle_ids,
                speaker_label=body.speaker_label,
                speaker_name=body.speaker_name,
                note=body.note,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post(
        "/subtitles/resegment",
        summary="选区重分句（支持合并、拆分、移字改界、微调时间戳、同步改声纹与删除废句，可一键回滚）",
    )
    def resegment_subtitles_endpoint(body: ResegmentRequest) -> Dict[str, Any]:
        try:
            res = db.resegment_subtitles(
                body.subtitle_ids,
                [seg.model_dump() for seg in body.segments],
                note=body.note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        for seg in res.get("segments") or []:
            st = float(seg["start_sec"])
            ed = float(seg["end_sec"])
            seg["start_hms"] = format_sec_hms(st)
            seg["end_hms"] = format_sec_hms(ed)
            seg["jump_url"] = build_bilibili_jump_url(str(seg["bvid"]), int(seg["page"]), st)
        return res

    @router.get("/review/candidates", summary="获取集中校对队列（声纹灰色边界 / 混音 / 高分无关音轨 / 场次时间轴）")
    def list_review_candidates(
        mode: str = Query(
            default="uncertain",
            pattern="^(uncertain|mixed|external|timeline|locked)$",
            description="uncertain=灰色边界与混音，mixed=仅含混音，external=高分无关音轨，timeline=按BV时间轴顺序，locked=已人工校对",
        ),
        up_name: Optional[str] = Query(default=None),
        bvid: Optional[str] = Query(default=None),
        page: Optional[int] = Query(default=None, ge=1),
        sim_min: float = Query(default=0.40, ge=-1.0, le=1.0),
        sim_max: float = Query(default=0.56, ge=-1.0, le=1.0),
        start_sec: Optional[float] = Query(default=None, ge=0.0),
        end_sec: Optional[float] = Query(default=None, ge=0.0),
        include_locked: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        try:
            data = db.list_review_candidates(
                mode=mode,
                up_name=up_name,
                bvid=bvid,
                page=page,
                sim_min=sim_min,
                sim_max=sim_max,
                start_sec=start_sec,
                end_sec=end_sec,
                include_locked=include_locked,
                limit=limit,
                offset=offset,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        for it in data["items"]:
            st = float(it["start_sec"])
            ed = float(it["end_sec"])
            it["start_hms"] = format_sec_hms(st)
            it["end_hms"] = format_sec_hms(ed)
            it["jump_url"] = build_bilibili_jump_url(str(it["bvid"]), int(it["page"]), st)
        return data

    @router.get("/edits", summary="查询人工校对审计历史")
    def list_edits(
        bvid: Optional[str] = Query(default=None),
        subtitle_id: Optional[int] = Query(default=None),
        edit_type: Optional[str] = Query(
            default=None, pattern="^(text|speaker|both|resegment|delete|revert)$"
        ),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        data = db.list_subtitle_edits(
            bvid=bvid,
            subtitle_id=subtitle_id,
            edit_type=edit_type,
            limit=limit,
            offset=offset,
        )
        for it in data["items"]:
            st = float(it["start_sec"])
            it["start_hms"] = format_sec_hms(st)
            it["jump_url"] = build_bilibili_jump_url(str(it["bvid"]), int(it["page"]), st)
        return data

    @router.post("/edits/{edit_id}/revert", summary="一键回滚某次人工校对")
    def revert_edit(edit_id: int) -> Dict[str, Any]:
        try:
            return db.revert_subtitle_edit(edit_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/rules", summary="读取当前错词表（自动替换规则 + 同音模糊搜索词组）")
    def list_rules() -> Dict[str, Any]:
        return get_correction_rules(rules_path=eff_rules_path)

    @router.post("/rules/preview-add", summary="预览新增高频错词全局替换规则对当前语料库的影响")
    def preview_add_rule(body: LiteralRuleRequest) -> Dict[str, Any]:
        try:
            return preview_literal_replace_rule(db, body.wrong_term, body.right_term)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/rules/apply-add", summary="沉淀高频错词到 config/correction_rules.json 并可选全库批量修复")
    def apply_add_rule(body: LiteralRuleRequest) -> Dict[str, Any]:
        try:
            rule_res = append_literal_replace_rule(
                body.wrong_term, body.right_term, note=body.note, rules_path=eff_rules_path
            )
            norm_res = (
                run_corpus_normalization(
                    db,
                    dry_run=False,
                    rules_path=eff_rules_path,
                    only_rule_ids=[str(rule_res["rule_id"])] if rule_res.get("rule_id") else None,
                )
                if body.apply_corpus
                else None
            )
            return {"status": "ok", "rule": rule_res, "normalization": norm_res}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/rules/replace/preview", summary="按完整规则（含正则/成员/日期约束）预览全库命中与样例")
    def preview_replace_rule_endpoint(body: ReplaceRuleRequest) -> Dict[str, Any]:
        try:
            return preview_replace_rule(
                db,
                target=body.target,
                pattern=body.pattern,
                fts_probes=body.fts_probes,
                tier=body.tier,
                up_names=body.up_names or None,
                min_pub_date=body.min_pub_date,
                max_pub_date=body.max_pub_date,
                ignore_case=body.ignore_case,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/rules/replace", summary="新建一条完整自动替换规则并可选仅对该规则洗库")
    def create_replace_rule_endpoint(body: ReplaceRuleRequest) -> Dict[str, Any]:
        try:
            res = upsert_replace_rule(
                rule_id=body.id,
                target=body.target,
                pattern=body.pattern,
                fts_probes=body.fts_probes,
                tier=body.tier,
                up_names=body.up_names or None,
                min_pub_date=body.min_pub_date,
                max_pub_date=body.max_pub_date,
                ignore_case=body.ignore_case,
                note=body.note,
                rules_path=eff_rules_path,
            )
            norm_res = (
                run_corpus_normalization(
                    db,
                    dry_run=False,
                    rules_path=eff_rules_path,
                    only_rule_ids=[str(res["rule"]["id"])],
                )
                if body.apply_corpus
                else None
            )
            return {**res, "normalization": norm_res}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.put("/rules/replace/{rule_id}", summary="编辑已有自动替换规则并可选仅对该规则洗库")
    def update_replace_rule_endpoint(rule_id: str, body: ReplaceRuleRequest) -> Dict[str, Any]:
        try:
            res = upsert_replace_rule(
                existing_rule_id=rule_id,
                rule_id=body.id or rule_id,
                target=body.target,
                pattern=body.pattern,
                fts_probes=body.fts_probes,
                tier=body.tier,
                up_names=body.up_names or None,
                min_pub_date=body.min_pub_date,
                max_pub_date=body.max_pub_date,
                ignore_case=body.ignore_case,
                note=body.note,
                rules_path=eff_rules_path,
            )
            norm_res = (
                run_corpus_normalization(
                    db,
                    dry_run=False,
                    rules_path=eff_rules_path,
                    only_rule_ids=[str(res["rule"]["id"])],
                )
                if body.apply_corpus
                else None
            )
            return {**res, "normalization": norm_res}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.delete("/rules/replace/{rule_id}", summary="删除指定 ID 的自动替换规则")
    def delete_replace_rule_endpoint(rule_id: str) -> Dict[str, Any]:
        try:
            return delete_replace_rule(rule_id, rules_path=eff_rules_path)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.post("/rules/normalize", summary="手动触发全库（或单条规则）词表纠错预览/落库")
    def run_normalize_endpoint(body: NormalizeRunRequest) -> Dict[str, Any]:
        return run_corpus_normalization(
            db,
            dry_run=body.dry_run,
            rules_path=eff_rules_path,
            only_rule_ids=[body.rule_id] if body.rule_id else None,
        )

    @router.post("/rules/fuzzy", summary="新增一组 Tier 3 同音/别称模糊搜索词组")
    def create_fuzzy_group_endpoint(body: FuzzyGroupRequest) -> Dict[str, Any]:
        try:
            return add_fuzzy_group(body.terms, rules_path=eff_rules_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.put("/rules/fuzzy/{group_index}", summary="编辑指定索引的 Tier 3 模糊搜索词组")
    def update_fuzzy_group_endpoint(group_index: int, body: FuzzyGroupRequest) -> Dict[str, Any]:
        try:
            return update_fuzzy_group(group_index, body.terms, rules_path=eff_rules_path)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.delete("/rules/fuzzy/{group_index}", summary="删除指定索引的 Tier 3 模糊搜索词组")
    def delete_fuzzy_group_endpoint(group_index: int) -> Dict[str, Any]:
        try:
            return delete_fuzzy_group(group_index, rules_path=eff_rules_path)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.get("/rules/candidates", summary="从人工改字历史自动 diff 提炼高频错词候选池")
    def list_rule_candidates(
        min_edits: int = Query(default=1, ge=1, le=100),
        include_single_char: bool = Query(default=False),
        include_existing: bool = Query(default=False),
        include_ignored: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> Dict[str, Any]:
        return extract_manual_edit_candidates(
            db,
            rules_path=eff_rules_path,
            min_edits=min_edits,
            include_single_char=include_single_char,
            include_existing=include_existing,
            include_ignored=include_ignored,
            count_corpus_hits=True,
            max_candidates=limit,
        )

    @router.post("/rules/candidates/ignore", summary="忽略一对人工改字候选（不再在候选池提醒）")
    def ignore_rule_candidate_endpoint(body: CandidateIgnoreRequest) -> Dict[str, Any]:
        try:
            return ignore_edit_candidate(
                body.wrong_term, body.right_term, reason=body.reason, rules_path=eff_rules_path
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/rules/candidates/unignore", summary="恢复一对被忽略的人工改字候选")
    def unignore_rule_candidate_endpoint(body: CandidateIgnoreRequest) -> Dict[str, Any]:
        try:
            return unignore_edit_candidate(
                body.wrong_term, body.right_term, rules_path=eff_rules_path
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return router
