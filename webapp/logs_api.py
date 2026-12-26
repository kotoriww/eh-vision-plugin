# -*- coding: utf-8 -*-
"""打标台 & 样本管理操作与识别日志模块。

以 JSONL 追加落盘，支持按模块（tag/samples）、类型（archive/scan/copy/undo/
pm/train/sample_edit/sample_boxes/sample_delete/sample_convert/sample_dedup/
system）、级别（info/warn/error）与关键词查询及按当前筛选条件精确清空。
"""
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import HTTPException
from pydantic import BaseModel

MAX_LOG_ENTRIES = 3000
TRIM_THRESHOLD = 3500
MAX_DETAILS_PER_LOG = 50


LogScope = Literal["all", "tag", "samples"]
LogLevel = Literal["all", "warn_error", "info", "warn", "error"]


class ClearLogsReq(BaseModel):
    scope: LogScope
    category: str = ""
    level: LogLevel
    q: str = ""


from state_db import StateDB


class LogStore:
    """基于本地 SQLite（WAL）的结构化操作日志存储。

    - 首次初始化自动幂等迁移旧 activity_logs.jsonl（只读，不删除旧文件）。
    - 保持原有前端返回结构（ts 为可读时间字符串，counts 含 all/tag/samples/warn/error）。
    """

    def __init__(self, log_file: Path, now_str, db: Optional[StateDB] = None):
        self.file = Path(log_file)
        self.now_str = now_str
        self.lock = threading.Lock()
        self._owns_db = db is None
        self.db = db if db is not None else StateDB(self.file.with_suffix(".db"))
        self._migrate_legacy_jsonl()

    def _migrate_legacy_jsonl(self):
        """幂等迁移旧 JSONL（兼容旧格式 ts 为时间字符串的情况）。"""
        from state_db import norm_path_key
        mkey = f"logs:{norm_path_key(self.file)}"
        if self.db.is_migrated(mkey):
            return
        with self.db.transaction() as conn:
            if conn.execute("SELECT 1 FROM migrations WHERE key = ?", (mkey,)).fetchone():
                return
            count = 0
            if self.file.is_file():
                rows = []
                try:
                    with self.file.open("r", encoding="utf-8", errors="replace") as f:
                        for line in f:
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                obj = json.loads(s)
                            except Exception:
                                continue
                            if isinstance(obj, dict):
                                rows.append(obj)
                except OSError:
                    rows = []
                if len(rows) > MAX_LOG_ENTRIES:
                    rows = rows[-MAX_LOG_ENTRIES:]
                batch = []
                base_ts = time.time() - len(rows)
                for idx, rec in enumerate(rows):
                    rid = str(rec.get("id") or f"legacy_{idx}_{uuid.uuid4().hex[:6]}")
                    raw_ts = rec.get("ts")
                    ts_str = str(rec.get("time") or (raw_ts if isinstance(raw_ts, str) else "") or "")
                    ts_num = float(raw_ts) if isinstance(raw_ts, (int, float)) else (base_ts + idx)
                    batch.append((
                        rid,
                        ts_num,
                        ts_str,
                        rec.get("scope") if rec.get("scope") in ("tag", "samples") else "tag",
                        str(rec.get("category") or "other"),
                        rec.get("level") if rec.get("level") in ("info", "warn", "error") else "info",
                        str(rec.get("title") or "")[:200],
                        str(rec.get("summary") or "")[:400],
                        json.dumps(rec.get("stats") if isinstance(rec.get("stats"), dict) else {}, ensure_ascii=False),
                        json.dumps(rec.get("details") if isinstance(rec.get("details"), list) else [], ensure_ascii=False),
                    ))
                if batch:
                    conn.executemany(
                        "INSERT OR IGNORE INTO logs("
                        "id, ts, time, scope, category, level, title, summary, stats_json, details_json"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        batch,
                    )
                    count = len(batch)
            self.db.mark_migrated(mkey, str(self.file), count, conn=conn)

    def add(self, scope: str, category: str, level: str, title: str,
            summary: str = "", stats: Optional[dict] = None,
            details: Optional[list] = None):
        """写入一条结构化日志（线程安全、异常静默，不影响主业务）。"""
        try:
            det_list = []
            if details:
                for d in details:
                    s = str(d or "").strip()
                    if s:
                        det_list.append(s[:300])
                if len(det_list) > MAX_DETAILS_PER_LOG:
                    extra = len(det_list) - MAX_DETAILS_PER_LOG
                    det_list = det_list[:MAX_DETAILS_PER_LOG] + [f"… 其余 {extra} 条已省略"]
            ts_str = self.now_str()
            rec = {
                "id": uuid.uuid4().hex[:10],
                "ts": ts_str,
                "scope": scope if scope in ("tag", "samples") else "tag",
                "category": str(category or "other"),
                "level": level if level in ("info", "warn", "error") else "info",
                "title": str(title or "")[:200],
                "summary": str(summary or "")[:400],
                "stats": stats if isinstance(stats, dict) else {},
                "details": det_list,
            }
            db_entry = dict(rec)
            db_entry["time"] = ts_str
            db_entry["ts"] = time.time()
            with self.lock:
                self.db.add_log(db_entry, max_entries=MAX_LOG_ENTRIES, trim_threshold=TRIM_THRESHOLD)
            return rec
        except Exception:
            return None

    def _read_all_locked(self):
        conn = self.db._connect()
        rows = conn.execute(
            "SELECT id, time, scope, category, level, title, summary, stats_json, details_json "
            "FROM logs ORDER BY seq DESC"
        ).fetchall()
        out = []
        for r in rows:
            try:
                st = json.loads(r["stats_json"])
            except Exception:
                st = {}
            try:
                dt = json.loads(r["details_json"])
            except Exception:
                dt = []
            out.append({
                "id": r["id"],
                "ts": r["time"],
                "scope": r["scope"],
                "category": r["category"],
                "level": r["level"],
                "title": r["title"],
                "summary": r["summary"],
                "stats": st if isinstance(st, dict) else {},
                "details": dt if isinstance(dt, list) else [],
            })
        return out

    @staticmethod
    def _matches(r: dict, scope: str, category: str, level: str, ql: str) -> bool:
        if scope in ("tag", "samples") and r.get("scope") != scope:
            return False
        if category and r.get("category") != category:
            return False
        if level == "warn_error":
            if r.get("level") not in ("warn", "error"):
                return False
        elif level in ("info", "warn", "error") and r.get("level") != level:
            return False
        if ql:
            hay = " ".join([
                str(r.get("title") or ""),
                str(r.get("summary") or ""),
                json.dumps(r.get("stats") or {}, ensure_ascii=False),
                " ".join(str(x) for x in (r.get("details") or [])),
            ]).lower()
            if ql not in hay:
                return False
        return True

    def query(self, scope: str = "all", category: str = "", level: str = "all",
              q: str = "", limit: int = 80, offset: int = 0):
        with self.lock:
            rows = self._read_all_locked()
        counts = {
            "all": len(rows),
            "tag": sum(1 for r in rows if r.get("scope") == "tag"),
            "samples": sum(1 for r in rows if r.get("scope") == "samples"),
            "warn": sum(1 for r in rows if r.get("level") == "warn"),
            "error": sum(1 for r in rows if r.get("level") == "error"),
        }
        ql = (q or "").strip().lower()
        filtered = [r for r in rows if self._matches(r, scope, category, level, ql)]
        lim = max(1, min(300, int(limit or 80)))
        off = max(0, int(offset or 0))
        return {
            "ok": True,
            "total": len(filtered),
            "items": filtered[off:off + lim],
            "counts": counts,
        }

    def clear(self, scope: str = "all", category: str = "", level: str = "all",
              q: str = ""):
        if scope not in ("all", "tag", "samples") or level not in (
                "all", "warn_error", "info", "warn", "error"):
            raise ValueError("无效的日志筛选条件")
        ql = (q or "").strip().lower()
        clear_all = scope == "all" and not category and level == "all" and not ql
        with self.lock:
            if clear_all:
                return self.db.clear_logs("all")
            rows = self._read_all_locked()
            to_remove = [r["id"] for r in rows if self._matches(r, scope, category, level, ql)]
            if to_remove:
                with self.db.transaction() as conn:
                    conn.executemany("DELETE FROM logs WHERE id = ?", [(rid,) for rid in to_remove])
            return len(to_remove)


def register_logs(app, store: LogStore):
    @app.get("/api/logs")
    def get_logs(scope: LogScope = "all", category: str = "", level: LogLevel = "all",
                 q: str = "", limit: int = 80, offset: int = 0):
        return store.query(scope=scope, category=category, level=level,
                           q=q, limit=limit, offset=offset)

    @app.post("/api/logs/clear")
    def clear_logs(req: ClearLogsReq):
        try:
            removed = store.clear(scope=req.scope, category=req.category,
                                  level=req.level, q=req.q)
        except OSError as exc:
            raise HTTPException(status_code=500, detail="无法写入或删除日志文件，清空失败") from exc
        return {"ok": True, "removed": removed}
