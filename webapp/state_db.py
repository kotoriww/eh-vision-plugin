# -*- coding: utf-8 -*-
"""本地 SQLite 状态与样本清单存储引擎（WAL 模式 + ACID 事务）。

覆盖范围：
- 第一步（系统状态元数据）：
  1. settings          -> 替代 settings.json
  2. history_entries   -> 替代 history.json
  3. drafts            -> 替代 drafts.json（支持单条增量 upsert/delete）
  4. logs              -> 替代 activity_logs.jsonl
  5. trash_tx          -> 替代 work/trash/*/tx.json 扫描
  6. experiments       -> 替代 studio_output/experiments/index.json + *.json
  7. releases          -> 替代 studio_output/models/release_history.json
- 第二步（样本清单与验证集切分）：
  8. samples           -> 替代 正样本/tags.json 与 负样本/tags.json（结构化索引 + 完整 JSON 载荷）
  9. val_splits / val_split_history -> 替代 flagship_split.json（训练启动前自动导出只读快照）

迁移安全原则：
- 所有旧 JSON/JSONL 迁移均通过 migrations 表保证幂等、仅执行一次。
- 迁移过程严格只读旧文件，绝不删除或改写任何旧 JSON/JSONL 文件。
"""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS migrations (
    key TEXT PRIMARY KEY,
    source_path TEXT NOT NULL DEFAULT '',
    imported_count INTEGER NOT NULL DEFAULT 0,
    migrated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS history_entries (
    id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    updated_at TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_ts ON history_entries(ts DESC);

CREATE TABLE IF NOT EXISTS drafts (
    draft_key TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS logs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    ts REAL NOT NULL,
    time TEXT NOT NULL,
    scope TEXT NOT NULL,
    category TEXT NOT NULL,
    level TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    stats_json TEXT NOT NULL DEFAULT '{}',
    details_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_logs_scope_seq ON logs(scope, seq DESC);
CREATE INDEX IF NOT EXISTS idx_logs_level_seq ON logs(level, seq DESC);
CREATE INDEX IF NOT EXISTS idx_logs_cat_seq ON logs(category, seq DESC);

CREATE TABLE IF NOT EXISTS trash_tx (
    tx_id TEXT PRIMARY KEY,
    root_key TEXT NOT NULL,
    op TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    created_ts REAL NOT NULL DEFAULT 0,
    expires_ts REAL NOT NULL DEFAULT 0,
    restored INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trash_root_ts ON trash_tx(root_key, created_ts DESC);

CREATE TABLE IF NOT EXISTS experiments (
    exp_id TEXT PRIMARY KEY,
    pool_key TEXT NOT NULL,
    target TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT '',
    created_ts REAL NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exp_pool_target_ts ON experiments(pool_key, target, created_ts DESC);

CREATE TABLE IF NOT EXISTS releases (
    release_id TEXT PRIMARY KEY,
    pool_key TEXT NOT NULL,
    target TEXT NOT NULL DEFAULT '',
    ts REAL NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rel_pool_ts ON releases(pool_key, ts DESC);

CREATE TABLE IF NOT EXISTS samples (
    root_key TEXT NOT NULL,
    kind TEXT NOT NULL,
    norm_rel TEXT NOT NULL,
    rel TEXT NOT NULL,
    h INTEGER NOT NULL DEFAULT -1,
    t INTEGER NOT NULL DEFAULT -1,
    b INTEGER NOT NULL DEFAULT -1,
    fish INTEGER NOT NULL DEFAULT -1,
    g INTEGER NOT NULL DEFAULT -1,
    box_count INTEGER NOT NULL DEFAULT 0,
    box_refined INTEGER NOT NULL DEFAULT 0,
    hard_example INTEGER NOT NULL DEFAULT 0,
    det_hard_example INTEGER NOT NULL DEFAULT 0,
    wrong_pred INTEGER NOT NULL DEFAULT 0,
    has_shoe INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    linked_pos TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL,
    PRIMARY KEY (root_key, kind, norm_rel)
);
CREATE INDEX IF NOT EXISTS idx_samples_kind_rel ON samples(root_key, kind, rel);
CREATE INDEX IF NOT EXISTS idx_samples_linked_pos ON samples(root_key, kind, linked_pos);
CREATE INDEX IF NOT EXISTS idx_samples_attrs ON samples(root_key, kind, h, t, b, fish, g);
CREATE INDEX IF NOT EXISTS idx_samples_flags ON samples(root_key, kind, hard_example, det_hard_example, box_refined);

CREATE TABLE IF NOT EXISTS val_splits (
    split_key TEXT PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 0,
    seed INTEGER NOT NULL DEFAULT 31,
    val_ratio REAL NOT NULL DEFAULT 0.12,
    updated_at TEXT NOT NULL DEFAULT '',
    pos_total INTEGER NOT NULL DEFAULT 0,
    neg_total INTEGER NOT NULL DEFAULT 0,
    source_mtime_ns INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS val_split_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    split_key TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 0,
    at TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_val_hist_key_ver ON val_split_history(split_key, version DESC);
"""


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm_path_key(path: Path | str) -> str:
    try:
        return str(Path(path).resolve()).replace("\\", "/").lower()
    except Exception:
        return str(path).replace("\\", "/").lower()


def norm_rel_key(rel: str) -> str:
    return str(rel or "").replace("\\", "/").lstrip("/").lower()


def _safe_int(val: Any, default: int = -1) -> int:
    try:
        if val is None or val == "":
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".~{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def _sample_row_tuple(root_key: str, kind: str, rel: str, entry: dict) -> tuple:
    attr = entry.get("attr_dict") if isinstance(entry.get("attr_dict"), dict) else {}
    boxes = entry.get("boxes") if isinstance(entry.get("boxes"), list) else []
    default_g = 0 if kind == "pos" else -1
    return (
        root_key,
        kind,
        norm_rel_key(rel),
        str(rel),
        _safe_int(attr.get("h"), -1),
        _safe_int(attr.get("t"), -1),
        _safe_int(attr.get("b"), -1),
        _safe_int(attr.get("fish"), -1),
        _safe_int(attr.get("g"), default_g),
        len(boxes),
        1 if entry.get("box_refined") else 0,
        1 if entry.get("hard_example") else 0,
        1 if entry.get("det_hard_example") else 0,
        1 if entry.get("wrong_pred") else 0,
        1 if entry.get("has_shoe") else 0,
        str(entry.get("reason") or ""),
        str(entry.get("linked_pos") or ""),
        str(entry.get("updated_at") or ""),
        _json_dumps(entry),
    )


class StateDB:
    """线程安全的本地 SQLite 数据库封装（按线程复用连接 + 写锁 + WAL）。"""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self._local = threading.local()
        self._conns: List[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._initialized = False
        self._revs: Dict[Tuple[str, str], int] = {}
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        self._local.conn = conn
        with self._conns_lock:
            self._conns.append(conn)
        return conn

    def _ensure_schema(self) -> None:
        with self._write_lock:
            if self._initialized:
                return
            conn = self._connect()
            conn.executescript(SCHEMA_SQL)
            self._initialized = True

    def close(self) -> None:
        with self._conns_lock:
            conns = list(self._conns)
            self._conns.clear()
        for c in conns:
            try:
                c.close()
            except Exception:
                pass
        if hasattr(self._local, "conn"):
            try:
                delattr(self._local, "conn")
            except Exception:
                pass

    def checkpoint(self, mode: str = "PASSIVE") -> Tuple[int, int, int]:
        """执行 SQLite WAL checkpoint，控制 -wal 日志文件体积。"""
        safe_mode = mode.upper() if str(mode).upper() in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"} else "PASSIVE"
        with self._write_lock:
            conn = self._connect()
            try:
                row = conn.execute(f"PRAGMA wal_checkpoint({safe_mode});").fetchone()
                if row is not None:
                    return (int(row[0]), int(row[1]), int(row[2]))
            except sqlite3.OperationalError:
                pass
        return (0, 0, 0)

    @contextmanager
    def transaction(self):
        with self._write_lock:
            conn = self._connect()
            in_tx = conn.in_transaction
            if not in_tx:
                conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                if not in_tx:
                    conn.execute("COMMIT")
            except Exception:
                if not in_tx and conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                raise

    # ------------------------------------------------------------------
    # Migration tracking
    # ------------------------------------------------------------------
    def is_migrated(self, key: str) -> bool:
        conn = self._connect()
        row = conn.execute("SELECT 1 FROM migrations WHERE key = ?", (key,)).fetchone()
        return row is not None

    def mark_migrated(
        self,
        key: str,
        source_path: str = "",
        imported_count: int = 0,
        conn: Optional[sqlite3.Connection] = None,
    ) -> None:
        sql = (
            "INSERT OR REPLACE INTO migrations(key, source_path, imported_count, migrated_at) "
            "VALUES (?, ?, ?, ?)"
        )
        params = (key, str(source_path or ""), int(imported_count), _now_iso())
        if conn is not None:
            conn.execute(sql, params)
        else:
            with self.transaction() as c:
                c.execute(sql, params)

    def _bump_rev(self, root_key: str, kind: str, conn: sqlite3.Connection) -> int:
        mkey = f"rev:samples:{root_key}:{kind}"
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (mkey,)).fetchone()
        nxt = (int(row["value"]) if row is not None else 0) + 1
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (mkey, str(nxt)))
        self._revs[(root_key, kind)] = nxt
        return nxt

    def get_samples_revision(self, root_key: str, kind: str) -> int:
        cached = self._revs.get((root_key, kind))
        if cached is not None:
            return cached
        conn = self._connect()
        mkey = f"rev:samples:{root_key}:{kind}"
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (mkey,)).fetchone()
        val = int(row["value"]) if row is not None else 0
        self._revs[(root_key, kind)] = val
        return val

    # ------------------------------------------------------------------
    # 1. Settings
    # ------------------------------------------------------------------
    def migrate_settings_json(self, json_path: Path) -> int:
        key = f"settings:{norm_path_key(json_path)}"
        if self.is_migrated(key):
            return 0
        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM migrations WHERE key = ?", (key,)).fetchone():
                return 0
            count = 0
            if Path(json_path).is_file():
                try:
                    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
                except Exception:
                    raw = {}
                if isinstance(raw, dict):
                    now = _now_iso()
                    for k, v in raw.items():
                        conn.execute(
                            "INSERT OR IGNORE INTO settings(key, value_json, updated_at) VALUES (?, ?, ?)",
                            (str(k), _json_dumps(v), now),
                        )
                        count += 1
            self.mark_migrated(key, str(json_path), count, conn=conn)
            return count

    def load_settings(self) -> Dict[str, Any]:
        conn = self._connect()
        rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
        out: Dict[str, Any] = {}
        for r in rows:
            try:
                out[r["key"]] = json.loads(r["value_json"])
            except Exception:
                pass
        return out

    def save_settings(self, data: Dict[str, Any]) -> None:
        now = _now_iso()
        with self.transaction() as conn:
            conn.execute("DELETE FROM settings")
            for k, v in (data or {}).items():
                conn.execute(
                    "INSERT INTO settings(key, value_json, updated_at) VALUES (?, ?, ?)",
                    (str(k), _json_dumps(v), now),
                )

    # ------------------------------------------------------------------
    # 2. Scan History
    # ------------------------------------------------------------------
    def migrate_history_json(self, json_path: Path) -> int:
        key = f"history:{norm_path_key(json_path)}"
        if self.is_migrated(key):
            return 0
        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM migrations WHERE key = ?", (key,)).fetchone():
                return 0
            count = 0
            if Path(json_path).is_file():
                try:
                    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
                except Exception:
                    raw = []
                if isinstance(raw, list):
                    for idx, e in enumerate(raw):
                        if not isinstance(e, dict):
                            continue
                        eid = str(e.get("id") or f"legacy_{idx}_{uuid.uuid4().hex[:6]}")
                        ts = float(e.get("ts") or 0.0)
                        conn.execute(
                            "INSERT OR IGNORE INTO history_entries(id, ts, updated_at, title, mode, payload_json) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (
                                eid,
                                ts,
                                str(e.get("updated_at") or e.get("time") or _now_iso()),
                                str(e.get("title") or e.get("name") or ""),
                                str(e.get("mode") or ""),
                                _json_dumps(e),
                            ),
                        )
                        count += 1
            self.mark_migrated(key, str(json_path), count, conn=conn)
            return count

    def load_history(self) -> List[dict]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT payload_json FROM history_entries ORDER BY ts DESC, rowid ASC"
        ).fetchall()
        out: List[dict] = []
        for r in rows:
            try:
                obj = json.loads(r["payload_json"])
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                pass
        return out

    def save_history(self, entries: List[dict]) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM history_entries")
            for idx, e in enumerate(entries or []):
                if not isinstance(e, dict):
                    continue
                eid = str(e.get("id") or f"h_{idx}_{uuid.uuid4().hex[:6]}")
                ts = float(e.get("ts") or 0.0)
                conn.execute(
                    "INSERT OR REPLACE INTO history_entries(id, ts, updated_at, title, mode, payload_json) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        eid,
                        ts,
                        str(e.get("updated_at") or e.get("time") or _now_iso()),
                        str(e.get("title") or e.get("name") or ""),
                        str(e.get("mode") or ""),
                        _json_dumps(e),
                    ),
                )

    # ------------------------------------------------------------------
    # 3. Tagging Drafts
    # ------------------------------------------------------------------
    def migrate_drafts_json(self, json_path: Path) -> int:
        key = f"drafts:{norm_path_key(json_path)}"
        if self.is_migrated(key):
            return 0
        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM migrations WHERE key = ?", (key,)).fetchone():
                return 0
            count = 0
            if Path(json_path).is_file():
                try:
                    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
                except Exception:
                    raw = {}
                if isinstance(raw, dict):
                    now = _now_iso()
                    rows = []
                    for dk, dv in raw.items():
                        if not isinstance(dv, dict):
                            continue
                        rows.append((str(dk), str(dv.get("updated_at") or now), _json_dumps(dv)))
                    if rows:
                        conn.executemany(
                            "INSERT OR IGNORE INTO drafts(draft_key, updated_at, payload_json) VALUES (?, ?, ?)",
                            rows,
                        )
                        count = len(rows)
            self.mark_migrated(key, str(json_path), count, conn=conn)
            return count

    def load_all_drafts(self) -> Dict[str, dict]:
        conn = self._connect()
        rows = conn.execute("SELECT draft_key, payload_json FROM drafts").fetchall()
        out: Dict[str, dict] = {}
        for r in rows:
            try:
                obj = json.loads(r["payload_json"])
                if isinstance(obj, dict):
                    out[r["draft_key"]] = obj
            except Exception:
                pass
        return out

    def upsert_draft(self, draft_key: str, payload: dict) -> None:
        now = str(payload.get("updated_at") or _now_iso())
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO drafts(draft_key, updated_at, payload_json) VALUES (?, ?, ?)",
                (str(draft_key), now, _json_dumps(payload)),
            )

    def delete_drafts(self, draft_keys: Iterable[str]) -> None:
        keys = [str(k) for k in draft_keys if k]
        if not keys:
            return
        with self.transaction() as conn:
            conn.executemany("DELETE FROM drafts WHERE draft_key = ?", [(k,) for k in keys])

    def replace_all_drafts(self, data: Dict[str, dict]) -> None:
        now = _now_iso()
        with self.transaction() as conn:
            conn.execute("DELETE FROM drafts")
            rows = [
                (str(dk), str(dv.get("updated_at") or now), _json_dumps(dv))
                for dk, dv in (data or {}).items()
                if isinstance(dv, dict)
            ]
            if rows:
                conn.executemany(
                    "INSERT INTO drafts(draft_key, updated_at, payload_json) VALUES (?, ?, ?)",
                    rows,
                )

    # ------------------------------------------------------------------
    # 4. Operation Logs
    # ------------------------------------------------------------------
    def migrate_logs_jsonl(self, jsonl_path: Path, max_entries: int = 3000) -> int:
        key = f"logs:{norm_path_key(jsonl_path)}"
        if self.is_migrated(key):
            return 0
        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM migrations WHERE key = ?", (key,)).fetchone():
                return 0
            count = 0
            if Path(jsonl_path).is_file():
                parsed: List[dict] = []
                try:
                    with Path(jsonl_path).open("r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                obj = json.loads(s)
                            except Exception:
                                continue
                            if isinstance(obj, dict):
                                parsed.append(obj)
                except OSError:
                    parsed = []
                if max_entries > 0 and len(parsed) > max_entries:
                    parsed = parsed[-max_entries:]
                rows = []
                for idx, rec in enumerate(parsed):
                    rid = str(rec.get("id") or f"legacy_log_{idx}_{uuid.uuid4().hex[:6]}")
                    rows.append((
                        rid,
                        float(rec.get("ts") or 0.0),
                        str(rec.get("time") or ""),
                        str(rec.get("scope") or "tag"),
                        str(rec.get("category") or "other"),
                        str(rec.get("level") or "info"),
                        str(rec.get("title") or ""),
                        str(rec.get("summary") or ""),
                        _json_dumps(rec.get("stats") if isinstance(rec.get("stats"), dict) else {}),
                        _json_dumps(rec.get("details") if isinstance(rec.get("details"), list) else []),
                    ))
                if rows:
                    conn.executemany(
                        "INSERT OR IGNORE INTO logs("
                        "id, ts, time, scope, category, level, title, summary, stats_json, details_json"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        rows,
                    )
                    count = len(rows)
            self.mark_migrated(key, str(jsonl_path), count, conn=conn)
            return count

    def add_log(self, entry: dict, max_entries: int = 3000, trim_threshold: int = 3500) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO logs("
                "id, ts, time, scope, category, level, title, summary, stats_json, details_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(entry["id"]),
                    float(entry.get("ts") or 0.0),
                    str(entry.get("time") or ""),
                    str(entry.get("scope") or "tag"),
                    str(entry.get("category") or "other"),
                    str(entry.get("level") or "info"),
                    str(entry.get("title") or ""),
                    str(entry.get("summary") or ""),
                    _json_dumps(entry.get("stats") or {}),
                    _json_dumps(entry.get("details") or []),
                ),
            )
            if trim_threshold > 0 and max_entries > 0:
                cnt = conn.execute("SELECT COUNT(*) FROM logs").fetchone()[0]
                if cnt > trim_threshold:
                    conn.execute(
                        "DELETE FROM logs WHERE seq NOT IN "
                        "(SELECT seq FROM logs ORDER BY seq DESC LIMIT ?)",
                        (int(max_entries),),
                    )

    def query_logs(
        self,
        scope: str = "",
        level: str = "",
        category: str = "",
        q: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> dict:
        conn = self._connect()
        where = []
        params: List[Any] = []
        if scope and scope != "all":
            where.append("scope = ?")
            params.append(scope)
        if level and level != "all":
            where.append("level = ?")
            params.append(level)
        if category and category != "all":
            where.append("category = ?")
            params.append(category)
        if q:
            like = f"%{q.lower()}%"
            where.append("(LOWER(title) LIKE ? OR LOWER(summary) LIKE ? OR LOWER(details_json) LIKE ?)")
            params.extend([like, like, like])
        where_sql = ("WHERE " + " AND ".join(where)) if where else ""

        total = conn.execute(f"SELECT COUNT(*) FROM logs {where_sql}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT id, ts, time, scope, category, level, title, summary, stats_json, details_json "
            f"FROM logs {where_sql} ORDER BY seq DESC LIMIT ? OFFSET ?",
            params + [int(limit), int(offset)],
        ).fetchall()

        # 统计同 scope 下的级别分布
        c_where = "WHERE scope = ?" if (scope and scope != "all") else ""
        c_params = [scope] if (scope and scope != "all") else []
        cnt_rows = conn.execute(
            f"SELECT level, COUNT(*) AS c FROM logs {c_where} GROUP BY level", c_params
        ).fetchall()
        counts = {"all": 0, "info": 0, "warn": 0, "error": 0}
        for cr in cnt_rows:
            lv = cr["level"]
            c = int(cr["c"])
            counts["all"] += c
            if lv in counts:
                counts[lv] = c

        items = []
        for r in rows:
            try:
                stats = json.loads(r["stats_json"])
            except Exception:
                stats = {}
            try:
                details = json.loads(r["details_json"])
            except Exception:
                details = []
            items.append({
                "id": r["id"],
                "ts": r["ts"],
                "time": r["time"],
                "scope": r["scope"],
                "category": r["category"],
                "level": r["level"],
                "title": r["title"],
                "summary": r["summary"],
                "stats": stats,
                "details": details,
            })
        return {"items": items, "total": total, "counts": counts}

    def clear_logs(self, scope: str = "") -> int:
        with self.transaction() as conn:
            if not scope or scope == "all":
                cur = conn.execute("DELETE FROM logs")
            else:
                cur = conn.execute("DELETE FROM logs WHERE scope = ?", (scope,))
            return cur.rowcount

    # ------------------------------------------------------------------
    # 5. Trash Transactions
    # ------------------------------------------------------------------
    def migrate_trash_dir(self, trash_root: Path) -> int:
        rkey = norm_path_key(trash_root)
        mkey = f"trash:{rkey}"
        if self.is_migrated(mkey):
            return 0
        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM migrations WHERE key = ?", (mkey,)).fetchone():
                return 0
            count = 0
            root = Path(trash_root)
            if root.is_dir():
                for child in root.iterdir():
                    if not child.is_dir():
                        continue
                    meta_file = child / "tx.json"
                    if not meta_file.is_file():
                        continue
                    try:
                        tx = json.loads(meta_file.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if not isinstance(tx, dict):
                        continue
                    tid = str(tx.get("tx_id") or child.name)
                    tx["tx_id"] = tid
                    conn.execute(
                        "INSERT OR IGNORE INTO trash_tx("
                        "tx_id, root_key, op, kind, summary, created_ts, expires_ts, restored, payload_json"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            tid,
                            rkey,
                            str(tx.get("op") or ""),
                            str(tx.get("kind") or ""),
                            str(tx.get("summary") or ""),
                            float(tx.get("created_ts") or 0.0),
                            float(tx.get("expires_ts") or 0.0),
                            1 if tx.get("restored") else 0,
                            _json_dumps(tx),
                        ),
                    )
                    count += 1
            self.mark_migrated(mkey, str(trash_root), count, conn=conn)
            return count

    def upsert_trash_tx(self, root_key: str, tx: dict) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO trash_tx("
                "tx_id, root_key, op, kind, summary, created_ts, expires_ts, restored, payload_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(tx["tx_id"]),
                    root_key,
                    str(tx.get("op") or ""),
                    str(tx.get("kind") or ""),
                    str(tx.get("summary") or ""),
                    float(tx.get("created_ts") or 0.0),
                    float(tx.get("expires_ts") or 0.0),
                    1 if tx.get("restored") else 0,
                    _json_dumps(tx),
                ),
            )

    def get_trash_tx(self, root_key: str, tx_id: str) -> Optional[dict]:
        conn = self._connect()
        row = conn.execute(
            "SELECT payload_json FROM trash_tx WHERE root_key = ? AND tx_id = ?",
            (root_key, str(tx_id)),
        ).fetchone()
        if row is None:
            return None
        try:
            obj = json.loads(row["payload_json"])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def list_trash_txs(self, root_key: str) -> List[dict]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT payload_json FROM trash_tx WHERE root_key = ? ORDER BY created_ts DESC",
            (root_key,),
        ).fetchall()
        out: List[dict] = []
        for r in rows:
            try:
                obj = json.loads(r["payload_json"])
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                pass
        return out

    def delete_trash_tx(self, root_key: str, tx_id: str) -> bool:
        with self.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM trash_tx WHERE root_key = ? AND tx_id = ?",
                (root_key, str(tx_id)),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # 6. Experiments & Releases
    # ------------------------------------------------------------------
    def migrate_experiments_dir(self, pool_dir: Path) -> int:
        pkey = norm_path_key(pool_dir)
        mkey = f"experiments:{pkey}"
        if self.is_migrated(mkey):
            return 0
        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM migrations WHERE key = ?", (mkey,)).fetchone():
                return 0
            count = 0
            exp_dir = Path(pool_dir) / "experiments"
            if exp_dir.is_dir():
                for fp in exp_dir.glob("*.json"):
                    if fp.name == "index.json":
                        continue
                    try:
                        rec = json.loads(fp.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    eid = str(rec.get("exp_id") or fp.stem)
                    rec["exp_id"] = eid
                    conn.execute(
                        "INSERT OR IGNORE INTO experiments("
                        "exp_id, pool_key, target, mode, status, created_ts, payload_json"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            eid,
                            pkey,
                            str(rec.get("target") or ""),
                            str(rec.get("mode") or ""),
                            str(rec.get("status") or ""),
                            float(rec.get("created_ts") or 0.0),
                            _json_dumps(rec),
                        ),
                    )
                    count += 1
            self.mark_migrated(mkey, str(exp_dir), count, conn=conn)
            return count

    def migrate_releases_json(self, pool_dir: Path) -> int:
        pkey = norm_path_key(pool_dir)
        mkey = f"releases:{pkey}"
        if self.is_migrated(mkey):
            return 0
        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM migrations WHERE key = ?", (mkey,)).fetchone():
                return 0
            count = 0
            rel_file = Path(pool_dir) / "models" / "release_history.json"
            if rel_file.is_file():
                try:
                    raw = json.loads(rel_file.read_text(encoding="utf-8"))
                except Exception:
                    raw = []
                if isinstance(raw, list):
                    for idx, r in enumerate(raw):
                        if not isinstance(r, dict):
                            continue
                        rid = str(r.get("release_id") or f"legacy_rel_{idx}_{uuid.uuid4().hex[:5]}")
                        r["release_id"] = rid
                        conn.execute(
                            "INSERT OR IGNORE INTO releases("
                            "release_id, pool_key, target, ts, payload_json"
                            ") VALUES (?, ?, ?, ?, ?)",
                            (
                                rid,
                                pkey,
                                str(r.get("target") or ""),
                                float(r.get("ts") or 0.0),
                                _json_dumps(r),
                            ),
                        )
                        count += 1
            self.mark_migrated(mkey, str(rel_file), count, conn=conn)
            return count

    def relocate_training_paths(self, old_work: Path, new_work: Path) -> None:
        """训练目录移动后，把实验、发布和验证集记录归到新路径。"""
        old_pool = norm_path_key(old_work / "studio_output")
        new_pool = norm_path_key(new_work / "studio_output")
        split_rel = Path("studio_cache") / "flagship" / "flagship_split.json"
        old_split = norm_path_key(old_work / split_rel)
        new_split = norm_path_key(new_work / split_rel)
        if old_pool == new_pool:
            return
        with self.transaction() as conn:
            conn.execute("UPDATE experiments SET pool_key = ? WHERE pool_key = ?", (new_pool, old_pool))
            conn.execute("UPDATE releases SET pool_key = ? WHERE pool_key = ?", (new_pool, old_pool))
            moved = conn.execute(
                "UPDATE val_splits SET split_key = ? WHERE split_key = ? "
                "AND NOT EXISTS (SELECT 1 FROM val_splits WHERE split_key = ?)",
                (new_split, old_split, new_split),
            )
            if moved.rowcount:
                conn.execute(
                    "UPDATE val_split_history SET split_key = ? WHERE split_key = ?",
                    (new_split, old_split),
                )

    def upsert_experiment(self, pool_key: str, rec: dict) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO experiments("
                "exp_id, pool_key, target, mode, status, created_ts, payload_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    str(rec["exp_id"]),
                    pool_key,
                    str(rec.get("target") or ""),
                    str(rec.get("mode") or ""),
                    str(rec.get("status") or ""),
                    float(rec.get("created_ts") or 0.0),
                    _json_dumps(rec),
                ),
            )

    def get_experiment(self, pool_key: str, exp_id: str) -> Optional[dict]:
        conn = self._connect()
        row = conn.execute(
            "SELECT payload_json FROM experiments WHERE pool_key = ? AND exp_id = ?",
            (pool_key, str(exp_id)),
        ).fetchone()
        if row is None:
            return None
        try:
            obj = json.loads(row["payload_json"])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def list_experiments(self, pool_key: str, target: str = "", limit: int = 50) -> List[dict]:
        conn = self._connect()
        lim = max(1, min(200, int(limit)))
        if target:
            rows = conn.execute(
                "SELECT payload_json FROM experiments WHERE pool_key = ? AND target = ? "
                "ORDER BY created_ts DESC LIMIT ?",
                (pool_key, str(target), lim),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT payload_json FROM experiments WHERE pool_key = ? "
                "ORDER BY created_ts DESC LIMIT ?",
                (pool_key, lim),
            ).fetchall()
        out: List[dict] = []
        for r in rows:
            try:
                obj = json.loads(r["payload_json"])
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                pass
        return out

    def insert_release(self, pool_key: str, entry: dict) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO releases(release_id, pool_key, target, ts, payload_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    str(entry["release_id"]),
                    pool_key,
                    str(entry.get("target") or ""),
                    float(entry.get("ts") or 0.0),
                    _json_dumps(entry),
                ),
            )

    def list_releases(self, pool_key: str) -> List[dict]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT payload_json FROM releases WHERE pool_key = ? ORDER BY ts DESC",
            (pool_key,),
        ).fetchall()
        out: List[dict] = []
        for r in rows:
            try:
                obj = json.loads(r["payload_json"])
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                pass
        return out

    def get_release(self, pool_key: str, release_id: str) -> Optional[dict]:
        conn = self._connect()
        row = conn.execute(
            "SELECT payload_json FROM releases WHERE pool_key = ? AND release_id = ?",
            (pool_key, str(release_id)),
        ).fetchone()
        if row is None:
            return None
        try:
            obj = json.loads(row["payload_json"])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 7. Samples (Step 2: pos & neg manifests)
    # ------------------------------------------------------------------
    def migrate_samples_json(
        self,
        root: Path,
        kind: str,
        normalizer: Optional[Callable[[dict], Optional[dict]]] = None,
    ) -> int:
        rkey = norm_path_key(root)
        mkey = f"samples:{kind}:{rkey}"
        if self.is_migrated(mkey):
            return 0
        json_path = Path(root) / "tags.json"
        with self.transaction() as conn:
            if conn.execute("SELECT 1 FROM migrations WHERE key = ?", (mkey,)).fetchone():
                return 0
            count = 0
            if json_path.is_file():
                try:
                    raw = json.loads(json_path.read_text(encoding="utf-8"))
                except Exception:
                    raw = {}
                if isinstance(raw, dict):
                    rows = []
                    for rel, ent in raw.items():
                        if not isinstance(ent, dict):
                            continue
                        norm_ent = normalizer(ent) if callable(normalizer) else ent
                        if norm_ent is None:
                            continue
                        rows.append(_sample_row_tuple(rkey, kind, str(rel), norm_ent))
                    if rows:
                        conn.executemany(
                            "INSERT OR IGNORE INTO samples("
                            "root_key, kind, norm_rel, rel, h, t, b, fish, g, box_count, "
                            "box_refined, hard_example, det_hard_example, wrong_pred, has_shoe, "
                            "reason, linked_pos, updated_at, payload_json"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            rows,
                        )
                        count = len(rows)
                        self._bump_rev(rkey, kind, conn)
            self.mark_migrated(mkey, str(json_path), count, conn=conn)
            return count

    def load_samples(self, root: Path, kind: str) -> Dict[str, dict]:
        rkey = norm_path_key(root)
        conn = self._connect()
        rows = conn.execute(
            "SELECT rel, payload_json FROM samples WHERE root_key = ? AND kind = ? "
            "ORDER BY LOWER(rel) ASC",
            (rkey, kind),
        ).fetchall()
        out: Dict[str, dict] = {}
        for r in rows:
            try:
                obj = json.loads(r["payload_json"])
                if isinstance(obj, dict):
                    out[r["rel"]] = obj
            except Exception:
                pass
        return out

    def replace_samples(self, root: Path, kind: str, data: Dict[str, dict]) -> int:
        rkey = norm_path_key(root)
        rows = [
            _sample_row_tuple(rkey, kind, str(rel), ent)
            for rel, ent in (data or {}).items()
            if isinstance(ent, dict)
        ]
        with self.transaction() as conn:
            conn.execute("DELETE FROM samples WHERE root_key = ? AND kind = ?", (rkey, kind))
            if rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO samples("
                    "root_key, kind, norm_rel, rel, h, t, b, fish, g, box_count, "
                    "box_refined, hard_example, det_hard_example, wrong_pred, has_shoe, "
                    "reason, linked_pos, updated_at, payload_json"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
            return self._bump_rev(rkey, kind, conn)

    def apply_sample_changes(
        self,
        root: Path,
        kind: str,
        updates: Sequence[Tuple[str, dict]] = (),
        removals: Sequence[str] = (),
    ) -> int:
        rkey = norm_path_key(root)
        with self.transaction() as conn:
            for rel, ent in updates:
                if not isinstance(ent, dict):
                    continue
                nrel = norm_rel_key(rel)
                existing = conn.execute(
                    "SELECT rel FROM samples WHERE root_key = ? AND kind = ? AND norm_rel = ?",
                    (rkey, kind, nrel),
                ).fetchone()
                use_rel = existing["rel"] if existing is not None else str(rel)
                conn.execute(
                    "INSERT OR REPLACE INTO samples("
                    "root_key, kind, norm_rel, rel, h, t, b, fish, g, box_count, "
                    "box_refined, hard_example, det_hard_example, wrong_pred, has_shoe, "
                    "reason, linked_pos, updated_at, payload_json"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    _sample_row_tuple(rkey, kind, use_rel, ent),
                )
            for rel in removals:
                conn.execute(
                    "DELETE FROM samples WHERE root_key = ? AND kind = ? AND norm_rel = ?",
                    (rkey, kind, norm_rel_key(rel)),
                )
            return self._bump_rev(rkey, kind, conn)

    def export_samples_snapshot(
        self,
        root: Path,
        kind: str,
        json_path: Path,
        csv_path: Optional[Path] = None,
        csv_header: Optional[Sequence[str]] = None,
        csv_row_fn: Optional[Callable[[str, dict], Sequence[Any]]] = None,
    ) -> int:
        """导出只读 JSON（及可选 CSV）快照，供外部训练脚本直接读取。"""
        data = self.load_samples(root, kind)
        ordered = dict(sorted(data.items(), key=lambda kv: kv[0].lower()))
        _atomic_write_text(Path(json_path), json.dumps(ordered, ensure_ascii=False, indent=1))
        if csv_path is not None and csv_header is not None and callable(csv_row_fn):
            buf = io.StringIO()
            wr = csv.writer(buf)
            wr.writerow(csv_header)
            for rel, ent in ordered.items():
                wr.writerow(csv_row_fn(rel, ent))
            _atomic_write_text(Path(csv_path), buf.getvalue())
        return len(ordered)

    # ------------------------------------------------------------------
    # 8. Validation Splits (Step 2: flagship_split.json)
    # ------------------------------------------------------------------
    def _import_split_file_locked(self, conn: sqlite3.Connection, split_file: Path, skey: str) -> Optional[dict]:
        p = Path(split_file)
        if not p.is_file():
            return None
        try:
            st = p.stat()
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        conn.execute(
            "INSERT OR REPLACE INTO val_splits("
            "split_key, version, seed, val_ratio, updated_at, pos_total, neg_total, source_mtime_ns, payload_json"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                skey,
                int(data.get("version") or 0),
                int(data.get("seed") or 31),
                float(data.get("val_ratio") or 0.12),
                str(data.get("updated_at") or ""),
                int(data.get("pos_total") or 0),
                int(data.get("neg_total") or 0),
                int(st.st_mtime_ns),
                _json_dumps(data),
            ),
        )
        conn.execute("DELETE FROM val_split_history WHERE split_key = ?", (skey,))
        hist = data.get("history")
        if isinstance(hist, list):
            for h in hist:
                if isinstance(h, dict):
                    conn.execute(
                        "INSERT INTO val_split_history(split_key, version, at, action, payload_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            skey,
                            int(h.get("version") or 0),
                            str(h.get("at") or ""),
                            str(h.get("action") or h.get("reason") or ""),
                            _json_dumps(h),
                        ),
                    )
        self.mark_migrated(f"val_split:{skey}", str(p), 1, conn=conn)
        return data

    def load_val_split(self, split_file: Path) -> Optional[dict]:
        p = Path(split_file)
        skey = norm_path_key(p)
        conn = self._connect()
        row = conn.execute(
            "SELECT source_mtime_ns, payload_json FROM val_splits WHERE split_key = ?",
            (skey,),
        ).fetchone()
        file_mtime = None
        if p.is_file():
            try:
                file_mtime = int(p.stat().st_mtime_ns)
            except OSError:
                file_mtime = None
        if row is None:
            if file_mtime is None:
                return None
            with self.transaction() as tx_conn:
                return self._import_split_file_locked(tx_conn, p, skey)
        # 若外部（如测试或手工恢复）更新了文件且 mtime 明显变化，自动同步回 SQLite
        if file_mtime is not None and int(row["source_mtime_ns"] or 0) != file_mtime:
            with self.transaction() as tx_conn:
                return self._import_split_file_locked(tx_conn, p, skey)
        try:
            obj = json.loads(row["payload_json"])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def save_val_split(
        self,
        split_file: Path,
        split_data: dict,
        export_json: bool = True,
    ) -> None:
        p = Path(split_file)
        skey = norm_path_key(p)
        if export_json:
            _atomic_write_text(p, json.dumps(split_data, ensure_ascii=False, indent=1))
        try:
            # 记录仍在磁盘上的旧文件版本，避免 SQLite 保存后又导回旧考卷。
            mtime_ns = int(p.stat().st_mtime_ns)
        except OSError:
            mtime_ns = 0
        with self.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO val_splits("
                "split_key, version, seed, val_ratio, updated_at, pos_total, neg_total, source_mtime_ns, payload_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    skey,
                    int(split_data.get("version") or 0),
                    int(split_data.get("seed") or 31),
                    float(split_data.get("val_ratio") or 0.12),
                    str(split_data.get("updated_at") or ""),
                    int(split_data.get("pos_total") or 0),
                    int(split_data.get("neg_total") or 0),
                    mtime_ns,
                    _json_dumps(split_data),
                ),
            )
            conn.execute("DELETE FROM val_split_history WHERE split_key = ?", (skey,))
            hist = split_data.get("history")
            if isinstance(hist, list):
                for h in hist:
                    if isinstance(h, dict):
                        conn.execute(
                            "INSERT INTO val_split_history(split_key, version, at, action, payload_json) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (
                                skey,
                                int(h.get("version") or 0),
                                str(h.get("at") or ""),
                                str(h.get("action") or h.get("reason") or ""),
                                _json_dumps(h),
                            ),
                        )
            self.mark_migrated(f"val_split:{skey}", str(p), 1, conn=conn)
