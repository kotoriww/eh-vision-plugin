"""统一任务中心与复核队列只读聚合层（Batch 4）。

设计原则：
- 只读适配器汇总 4 类任务：识别/重识（scan）、模型训练（train）、全量查重（dup）、数据健康检查（health），
  不重写各自执行引擎。
- 统一状态机：queued / running / stopping / stopped / done / failed。
- 复核队列（Review Queue）严格只读，按 3 桶分类：
  low_conf（低置信）、conflict（纯冲突）、missing_label（全空：非木履且 4 项子属性全未标）。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

from fastapi import HTTPException
from fastapi.responses import JSONResponse

VALID_TASK_KINDS = frozenset({"scan", "train", "dup", "health"})
ACTIVE_STATUSES = frozenset({"queued", "running", "stopping"})
VALID_BUCKETS = frozenset({"low_conf", "conflict", "missing_label"})


def _fmt_ts(ts: Any) -> str:
    if isinstance(ts, str):
        return ts
    try:
        v = float(ts or 0)
        if v <= 0:
            return ""
        return datetime.fromtimestamp(v).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return ""


def _int_val(v: Any, default: int = -1) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _norm_health_status(st: str) -> str:
    return {
        "idle": "idle",
        "running": "running",
        "cancelling": "stopping",
        "cancelled": "stopped",
        "done": "done",
        "error": "failed",
    }.get(st or "", "idle")


def _norm_scan_status(st: str, cancelled: bool) -> str:
    if st == "running":
        return "stopping" if cancelled else "running"
    if st == "cancelled":
        return "stopped"
    if st == "error":
        return "failed"
    if st == "done":
        return "done"
    return "idle"


def _norm_dup_status(st: str) -> str:
    return {
        "idle": "idle",
        "running": "running",
        "done": "done",
        "error": "failed",
    }.get(st or "", "idle")


def register_tasks(app, ctx: Dict[str, Any]):
    get_scan_snap = ctx.get("get_scan_snapshot") or (lambda: None)
    cancel_scan = ctx.get("cancel_scan")
    get_train_snap = ctx.get("get_train_snapshot") or (lambda: None)
    cancel_train = ctx.get("cancel_train")
    get_dup_snap = ctx.get("get_dup_snapshot") or (lambda: None)
    get_health_snap = ctx.get("get_health_snapshot") or (lambda: None)
    cancel_health = ctx.get("cancel_health")
    iter_items = ctx.get("iter_items") or (lambda: [])
    read_pos = ctx.get("read_pos_manifest") or (lambda: {})
    read_neg = ctx.get("read_neg_manifest") or (lambda: {})

    def _collect_tasks() -> List[Dict[str, Any]]:
        tasks: List[Dict[str, Any]] = []

        # 1. 识别 / 历史重识任务
        sc = get_scan_snap()
        if isinstance(sc, dict) and sc.get("id"):
            st = _norm_scan_status(str(sc.get("status") or ""), bool(sc.get("cancelled")))
            if st != "idle":
                mode = str(sc.get("mode") or "scan")
                title = "历史重识任务" if mode == "reprocess" else "图像识别任务"
                tasks.append({
                    "task_id": str(sc["id"]),
                    "kind": "scan",
                    "title": title,
                    "status": st,
                    "stage": str(sc.get("phase") or ""),
                    "processed": int(sc.get("processed") or 0),
                    "total": int(sc.get("total") or sc.get("found") or 0),
                    "started_at": _fmt_ts(sc.get("started")),
                    "finished_at": _fmt_ts(sc.get("finished")),
                    "error": str(sc.get("error") or ""),
                    "can_cancel": st in ("running", "stopping"),
                    "can_retry": st in ("failed", "stopped"),
                    "meta": {"mode": mode},
                    "retry_params": dict(sc.get("retry_params") or {}),
                })

        # 2. 模型训练任务
        tr = get_train_snap()
        if isinstance(tr, dict) and tr.get("status"):
            st = str(tr["status"])
            if st != "idle":
                tname = {"det": "检测器", "gate": "门控", "attr": "属性"}.get(tr.get("target") or "", tr.get("target") or "模型")
                mname = "全量重训" if tr.get("mode") == "retrain" else "增量微调"
                ext_tag = "（终端）" if tr.get("external") else ""
                tasks.append({
                    "task_id": str(tr.get("task_id") or "train"),
                    "kind": "train",
                    "title": f"{mname}{tname}{ext_tag}",
                    "status": st,
                    "stage": f"第 {tr.get('processed', 0)}/{tr.get('total', 0)} 轮" if tr.get("total") else ("运行中" if st == "running" else st),
                    "processed": int(tr.get("processed") or 0),
                    "total": int(tr.get("total") or 0),
                    "started_at": _fmt_ts(tr.get("started")),
                    "finished_at": _fmt_ts(tr.get("finished")),
                    "error": str(tr.get("error") or ""),
                    "can_cancel": st in ("running", "stopping"),
                    "can_retry": st in ("failed", "stopped") and not tr.get("external"),
                    "meta": {"target": tr.get("target") or "", "mode": tr.get("mode") or "finetune", "external": bool(tr.get("external"))},
                    "retry_params": dict(tr.get("retry_params") or {}),
                })

        # 3. 全量查重任务
        dp = get_dup_snap()
        if isinstance(dp, dict):
            st = _norm_dup_status(str(dp.get("status") or ""))
            if st != "idle":
                tasks.append({
                    "task_id": "dup_scan",
                    "kind": "dup",
                    "title": "样本全量查重",
                    "status": st,
                    "stage": f"发现 {dp.get('pair_count', 0)} 对相似/重复" if st == "done" else ("扫描中" if st == "running" else st),
                    "processed": int(dp.get("processed") or 0),
                    "total": int(dp.get("total") or 0),
                    "started_at": "",
                    "finished_at": str(dp.get("finished_at") or ""),
                    "error": str(dp.get("error") or ""),
                    "can_cancel": False,
                    "can_retry": st == "failed",
                    "meta": {"pair_count": int(dp.get("pair_count") or 0)},
                    "retry_params": {},
                })

        # 4. 数据健康检查任务
        hc = get_health_snap()
        if isinstance(hc, dict):
            st = _norm_health_status(str(hc.get("status") or ""))
            if st != "idle":
                tasks.append({
                    "task_id": str(hc.get("job_id") or "health"),
                    "kind": "health",
                    "title": "样本数据健康检查（只读）",
                    "status": st,
                    "stage": str(hc.get("stage") or ""),
                    "processed": int(hc.get("processed") or 0),
                    "total": int(hc.get("total") or 0),
                    "started_at": str(hc.get("started_at") or ""),
                    "finished_at": str(hc.get("finished_at") or ""),
                    "error": str(hc.get("error") or ""),
                    "can_cancel": st in ("running", "stopping"),
                    "can_retry": st in ("failed", "stopped"),
                    "meta": {"content_mode": hc.get("content_mode") or "tiered"},
                    "retry_params": {"content_mode": hc.get("content_mode") or ""},
                })

        return tasks

    @app.get("/api/tasks")
    def tasks_list():
        items = _collect_tasks()
        active_n = sum(1 for x in items if x["status"] in ACTIVE_STATUSES)
        return {"ok": True, "items": items, "total": len(items), "active_count": active_n}

    @app.get("/api/tasks/active")
    def tasks_active():
        items = [x for x in _collect_tasks() if x["status"] in ACTIVE_STATUSES]
        return {"ok": True, "items": items, "active_count": len(items)}

    @app.post("/api/tasks/{kind}/{task_id}/cancel")
    def tasks_cancel(kind: str, task_id: str):
        k = (kind or "").strip().lower()
        if k not in VALID_TASK_KINDS:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"未知任务类型: {kind}"})
        if k == "scan":
            if not callable(cancel_scan):
                return JSONResponse(status_code=400, content={"ok": False, "error": "识别任务不支持取消"})
            return cancel_scan(task_id)
        if k == "train":
            if not callable(cancel_train):
                return JSONResponse(status_code=400, content={"ok": False, "error": "训练任务不支持取消"})
            return cancel_train(task_id)
        if k == "health":
            if not callable(cancel_health):
                return JSONResponse(status_code=400, content={"ok": False, "error": "健康检查不支持取消"})
            return cancel_health(task_id)
        return JSONResponse(status_code=400, content={"ok": False, "error": "全量查重暂不支持中途停止，请等待完成"})

    @app.get("/api/review/queue")
    def review_queue(bucket: str = "low_conf", page: int = 1, page_size: int = 40):
        b = (bucket or "low_conf").strip().lower()
        if b not in VALID_BUCKETS:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"无效的复核分类: {bucket}"})

        buckets: Dict[str, List[Dict[str, Any]]] = {
            "low_conf": [],
            "conflict": [],
            "missing_label": [],
        }

        # 1. 扫描当前打标台识别结果（低置信）
        for it in iter_items() or []:
            if not isinstance(it, dict):
                continue
            uncertain = bool(it.get("uncertain") or it.get("need_review"))
            conf = it.get("conf")
            if conf is None:
                conf = it.get("min_conf")
            try:
                conf_f = float(conf) if conf is not None else 1.0
            except (TypeError, ValueError):
                conf_f = 1.0
            if uncertain or (it.get("has_shoe") and conf_f < 0.75):
                buckets["low_conf"].append({
                    "source": "tag",
                    "kind": "tag",
                    "id": str(it.get("id") or ""),
                    "rel": str(it.get("rel") or it.get("name") or ""),
                    "name": str(it.get("name") or ""),
                    "reason": f"低置信度 ({round(conf_f * 100, 1)}%)" if conf is not None else "待人工复核",
                    "tags": list(it.get("tags") or []),
                })

        # 2. 扫描正样本清单（纯冲突 + 全空）
        pos_data = read_pos() or {}
        for rel, ent in pos_data.items():
            if not isinstance(ent, dict):
                continue
            attr = ent.get("attr_dict") if isinstance(ent.get("attr_dict"), dict) else {}
            h = _int_val(attr.get("h"), -1)
            t = _int_val(attr.get("t"), -1)
            bv = _int_val(attr.get("b"), -1)
            fish = _int_val(attr.get("fish"), -1)
            g = _int_val(attr.get("g"), 0)
            name = rel.rsplit("/", 1)[-1]
            # 纯冲突检查
            conflicts = []
            if bv == 0 and fish == 1:
                conflicts.append("一字带与鱼嘴互斥")
            if g == 1 and any(x >= 0 for x in (h, t, bv, fish)):
                conflicts.append("木履与非跳过子属性并存")
            if conflicts:
                buckets["conflict"].append({
                    "source": "sample",
                    "kind": "pos",
                    "rel": rel,
                    "name": name,
                    "reason": "；".join(conflicts),
                    "tags": list(ent.get("tags") or []),
                })
            # 全空检查（非木履且 4 项子属性全部未标）
            if g != 1 and h < 0 and t < 0 and bv < 0 and fish < 0:
                buckets["missing_label"].append({
                    "source": "sample",
                    "kind": "pos",
                    "rel": rel,
                    "name": name,
                    "reason": "全部子属性未标（跟高 / 透明 / 鞋型 / 鱼嘴）",
                    "tags": list(ent.get("tags") or []),
                })

        counts = {k: len(v) for k, v in buckets.items()}
        rows = buckets[b]
        ps = max(1, min(200, int(page_size or 40)))
        pg = max(1, int(page or 1))
        start = (pg - 1) * ps
        return {
            "ok": True,
            "bucket": b,
            "counts": counts,
            "total": len(rows),
            "page": pg,
            "page_size": ps,
            "items": rows[start:start + ps],
        }
