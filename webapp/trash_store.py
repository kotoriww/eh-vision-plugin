"""样本操作回收站与事务备份引擎（Batch 2）。

设计原则：
- 仅对新发生的写操作（delete / convert / update / boxes）记录事务备份，绝不自动迁移或清理旧库。
- 回收站目录位于 webapp/work/trash/<tx_id>/，默认保留 14 天，过期备份由 Web 定期清理。
- 恢复时在双清单锁（pos_lock -> neg_lock）内先检测冲突：默认 conflict_policy="abort" 拒绝静默覆盖，
  由调用方显式选择 rename（保留两者）/ overwrite（覆盖现有）/ skip（跳过冲突）。
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from cache_maintenance import DAY, prune_cache

DEFAULT_TTL_DAYS = 14
VALID_CONFLICT_POLICIES = frozenset({"abort", "rename", "overwrite", "skip"})


def _safe_rel_path(root: Path, rel: str) -> Path:
    r = str(rel or "").replace("\\", "/").lstrip("/")
    if not r or ".." in Path(r).parts:
        raise ValueError(f"非法相对路径: {rel}")
    p = (root / r).resolve()
    root_res = root.resolve()
    try:
        p.relative_to(root_res)
    except ValueError as e:
        raise ValueError(f"路径越界: {rel}") from e
    return p


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for dirpath, _, filenames in os.walk(path):
        for fn in filenames:
            try:
                total += (Path(dirpath) / fn).stat().st_size
            except OSError:
                pass
    return total


from state_db import StateDB, norm_path_key


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


_ORIG_ATOMIC_WRITE_JSON = _atomic_write_json


def _unique_rel(root: Path, existing_norms: set, rel: str, pos_norm: Callable[[str], str], suffix_tag: str = "restored") -> str:
    p = Path(rel)
    parent = p.parent.as_posix()
    if parent == ".":
        parent = ""
    stem = p.stem
    ext = p.suffix
    idx = 1
    while True:
        cand_name = f"{stem}_{suffix_tag}{idx}{ext}"
        cand_rel = f"{parent}/{cand_name}" if parent else cand_name
        cand_path = _safe_rel_path(root, cand_rel)
        if pos_norm(cand_rel) not in existing_norms and not cand_path.exists():
            return cand_rel
        idx += 1


class TrashStore:
    def __init__(
        self,
        trash_root: Path,
        ttl_days: int = DEFAULT_TTL_DAYS,
        now_fn: Optional[Callable[[], float]] = None,
        db: Optional[StateDB] = None,
    ):
        self.root = Path(trash_root)
        self.root_key = norm_path_key(self.root)
        self.ttl_days = max(1, int(ttl_days))
        self._now_fn = now_fn or time.time
        self._owns_db = db is None
        self.db = db if db is not None else StateDB(self.root / "trash_meta.db")
        self.db.migrate_trash_dir(self.root)

    def _persist_tx(self, tx_dir: Path, tx: dict) -> None:
        if _atomic_write_json is not _ORIG_ATOMIC_WRITE_JSON:
            _atomic_write_json(tx_dir / "tx.json", tx)
        self.db.upsert_trash_tx(self.root_key, tx)

    def _now_ts(self) -> float:
        return float(self._now_fn())

    def _tx_dir(self, tx_id: str) -> Path:
        tid = str(tx_id or "").strip()
        if not tid or "/" in tid or "\\" in tid or ".." in tid:
            raise ValueError(f"非法事务 ID: {tx_id}")
        self.root.mkdir(parents=True, exist_ok=True)
        root = self.root.resolve()
        d = root / tid
        if d.parent != root or d.resolve() != d or d.is_symlink() or d.is_junction():
            raise ValueError(f"非法事务目录: {tx_id}")
        return d

    def create_tx(
        self,
        op: str,
        kind: str,
        summary: str,
        pos_entries: Optional[Dict[str, dict]] = None,
        neg_entries: Optional[Dict[str, dict]] = None,
        backup_files: Optional[List[Dict[str, Any]]] = None,
        moved_files: Optional[List[Dict[str, str]]] = None,
        created_keys: Optional[Dict[str, List[str]]] = None,
        linked_count: int = 0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """创建事务快照并备份待删除/覆盖的磁盘文件。"""
        now_ts = self._now_ts()
        dt = datetime.fromtimestamp(now_ts)
        exp_dt = dt + timedelta(days=self.ttl_days)
        tx_id = f"{dt.strftime('%Y%m%d_%H%M%S')}_{op}_{uuid.uuid4().hex[:6]}"
        tx_dir = self.root / tx_id
        files_dir = tx_dir / "files"
        tx_dir.mkdir(parents=True, exist_ok=True)

        backed_up: List[Dict[str, Any]] = []
        for idx, item in enumerate(backup_files or []):
            src = Path(item["src_path"])
            if not src.is_file():
                continue
            files_dir.mkdir(parents=True, exist_ok=True)
            safe_name = f"{idx:04d}_{src.name}"
            dst = files_dir / safe_name
            shutil.copy2(str(src), str(dst))
            backed_up.append({
                "kind": item["kind"],
                "rel": item["rel"],
                "backup_name": safe_name,
                "size": dst.stat().st_size,
            })

        pos_snap = copy.deepcopy(pos_entries or {})
        neg_snap = copy.deepcopy(neg_entries or {})
        affected = len(pos_snap) + len(neg_snap)
        tx = {
            "tx_id": tx_id,
            "op": op,
            "kind": kind,
            "summary": summary,
            "created_ts": now_ts,
            "created_at": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "expires_ts": exp_dt.timestamp(),
            "expires_at": exp_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "ttl_days": self.ttl_days,
            "restored": False,
            "restored_at": "",
            "affected_count": affected,
            "linked_count": int(linked_count),
            "pos_entries": pos_snap,
            "neg_entries": neg_snap,
            "backed_up_files": backed_up,
            "moved_files": list(moved_files or []),
            "created_keys": {
                "pos": list((created_keys or {}).get("pos") or []),
                "neg": list((created_keys or {}).get("neg") or []),
            },
            "extra": dict(extra or {}),
        }
        self._persist_tx(tx_dir, tx)
        return tx_id

    def read_tx(self, tx_id: str) -> Optional[dict]:
        try:
            tx_dir = self._tx_dir(tx_id)
        except ValueError:
            return None
        data = self.db.get_trash_tx(self.root_key, tx_id)
        if isinstance(data, dict):
            return data
        meta = tx_dir / "tx.json"
        if not meta.is_file():
            return None
        try:
            raw = json.loads(meta.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                raw.setdefault("tx_id", tx_id)
                self.db.upsert_trash_tx(self.root_key, raw)
                return raw
        except Exception:
            pass
        return None

    def list_txs(self, include_restored: bool = False) -> Dict[str, Any]:
        now_ts = self._now_ts()
        items: List[Dict[str, Any]] = []
        total_bytes = 0
        expired_count = 0
        for tx in self.db.list_trash_txs(self.root_key):
            tid = str(tx.get("tx_id") or "")
            if not tid:
                continue
            child = self.root / tid
            sz = _dir_size(child) if child.is_dir() else 0
            total_bytes += sz
            restored = bool(tx.get("restored"))
            if restored and not include_restored:
                continue
            expired = now_ts > float(tx.get("expires_ts") or 0)
            if expired:
                expired_count += 1
            items.append({
                "tx_id": tid,
                "op": tx.get("op") or "",
                "kind": tx.get("kind") or "",
                "summary": tx.get("summary") or "",
                "created_ts": float(tx.get("created_ts") or 0),
                "created_at": tx.get("created_at") or "",
                "expires_at": tx.get("expires_at") or "",
                "expired": expired,
                "restored": restored,
                "restored_at": tx.get("restored_at") or "",
                "affected_count": int(tx.get("affected_count") or 0),
                "linked_count": int(tx.get("linked_count") or 0),
                "file_count": len(tx.get("backed_up_files") or []) + len(tx.get("moved_files") or []),
                "size_bytes": sz,
            })
        items.sort(key=lambda x: x["created_ts"], reverse=True)
        return {
            "ok": True,
            "items": items,
            "total": len(items),
            "expired_count": expired_count,
            "total_bytes": total_bytes,
            "ttl_days": self.ttl_days,
        }

    def delete_tx(self, tx_id: str) -> Dict[str, Any]:
        try:
            tx_dir = self._tx_dir(tx_id)
        except ValueError as e:
            return {"ok": False, "status_code": 400, "error": str(e)}
        existed_db = self.db.get_trash_tx(self.root_key, tx_id) is not None
        if not tx_dir.exists() and not existed_db:
            return {"ok": False, "status_code": 404, "error": "回收站记录不存在"}
        try:
            sz = _dir_size(tx_dir) if tx_dir.exists() else 0
            if tx_dir.exists():
                shutil.rmtree(tx_dir)
        except OSError as e:
            return {"ok": False, "status_code": 423, "error": f"无法清理回收站备份：{e}"}
        if existed_db:
            self.db.delete_trash_tx(self.root_key, tx_id)
        return {"ok": True, "tx_id": tx_id, "freed_bytes": sz}

    def purge_expired(self) -> Dict[str, Any]:
        now_ts = self._now_ts()
        purged: List[str] = []
        freed_bytes = 0
        records = self.db.list_trash_txs(self.root_key)
        protected = set()
        for tx in records:
            tid = str(tx.get("tx_id") or "")
            if not tid:
                continue
            protected.add(self.root / tid)
            if now_ts > float(tx.get("expires_ts") or 0) or bool(tx.get("restored")):
                result = self.delete_tx(tid)
                if result.get("ok"):
                    freed_bytes += result["freed_bytes"]
                    purged.append(tid)
        if self.root.is_dir():
            protected.update(p for p in self.root.iterdir() if (p / "tx.json").is_file())
        _, orphan_bytes = prune_cache(self.root, r"\d{8}_\d{6}_[a-z_]+_[0-9a-f]{6}",
                                      max_age=self.ttl_days * DAY, directories=True,
                                      protected=protected, now=now_ts)
        freed_bytes += orphan_bytes
        return {
            "ok": True,
            "purged_count": len(purged),
            "purged_ids": purged,
            "freed_bytes": freed_bytes,
        }

    def restore_tx(
        self,
        tx_id: str,
        conflict_policy: str,
        pos_root: Path,
        neg_root: Path,
        read_pos: Callable[[], dict],
        write_pos: Callable[[dict], None],
        read_neg: Callable[[], dict],
        write_neg: Callable[[dict], None],
        pos_norm: Callable[[str], str],
        both_locks: Callable[[], Any],
        now_str: Callable[[], str],
    ) -> Dict[str, Any]:
        policy = str(conflict_policy or "abort").strip().lower()
        if policy not in VALID_CONFLICT_POLICIES:
            return {"ok": False, "status_code": 400, "error": f"无效的冲突策略: {policy}"}
        tx = self.read_tx(tx_id)
        if tx is None:
            return {"ok": False, "status_code": 404, "error": "回收站记录不存在"}
        if tx.get("restored"):
            return {"ok": False, "status_code": 400, "error": "该回收站记录已恢复过，请勿重复恢复"}

        tx_dir = self._tx_dir(tx_id)
        files_dir = tx_dir / "files"
        op = tx.get("op") or ""

        with both_locks():
            pos_data = read_pos()
            neg_data = read_neg()
            pos_orig = copy.deepcopy(pos_data)
            neg_orig = copy.deepcopy(neg_data)

            pos_idx = {pos_norm(k): k for k in pos_data}
            neg_idx = {pos_norm(k): k for k in neg_data}

            backup_map: Dict[tuple, dict] = {}
            for bf in tx.get("backed_up_files") or []:
                backup_map[(bf["kind"], pos_norm(bf["rel"]))] = bf

            moved_by_from: Dict[tuple, dict] = {}
            for mv in tx.get("moved_files") or []:
                moved_by_from[(mv["from_kind"], pos_norm(mv["from_rel"]))] = mv

            conflicts: List[Dict[str, Any]] = []
            missing_backups: List[Dict[str, str]] = []

            def _check_target(kind: str, rel: str, entry: dict):
                idx = pos_idx if kind == "pos" else neg_idx
                data = pos_data if kind == "pos" else neg_data
                root = pos_root if kind == "pos" else neg_root
                nrel = pos_norm(rel)
                existing_key = idx.get(nrel)
                bf = backup_map.get((kind, nrel))
                mv = moved_by_from.get((kind, nrel))
                if bf is not None:
                    bpath = files_dir / bf["backup_name"]
                    if not bpath.is_file():
                        missing_backups.append({"kind": kind, "rel": rel, "reason": "备份文件已缺失"})
                if mv is not None:
                    to_root = pos_root if mv["to_kind"] == "pos" else neg_root
                    cur_dst = _safe_rel_path(to_root, mv["to_rel"])
                    if not cur_dst.is_file():
                        missing_backups.append({"kind": kind, "rel": rel, "reason": f"互转后的文件缺失: {mv['to_rel']}"})

                if op in ("delete", "convert"):
                    target_path = _safe_rel_path(root, rel)
                    has_file_conflict = (bf is not None or mv is not None) and target_path.exists()
                    if existing_key is not None or has_file_conflict:
                        conflicts.append({
                            "kind": kind,
                            "rel": rel,
                            "reason": "清单键已存在" if existing_key is not None else "目标磁盘文件已存在",
                            "existing": data.get(existing_key) if existing_key else None,
                            "backup": entry,
                        })
                elif op in ("update", "boxes"):
                    if existing_key is None:
                        conflicts.append({
                            "kind": kind,
                            "rel": rel,
                            "reason": "目标条目已不在清单中",
                            "existing": None,
                            "backup": entry,
                        })
                    else:
                        cur_ent = data.get(existing_key) or {}
                        tx_after = (tx.get("extra") or {}).get("after_updated_at") or ""
                        cur_upd = str(cur_ent.get("updated_at") or "")
                        if tx_after and cur_upd and cur_upd > tx_after:
                            conflicts.append({
                                "kind": kind,
                                "rel": rel,
                                "reason": f"条目在 {cur_upd} 后有更新修改",
                                "existing": cur_ent,
                                "backup": entry,
                            })

            for rel, ent in (tx.get("pos_entries") or {}).items():
                _check_target("pos", rel, ent)
            for rel, ent in (tx.get("neg_entries") or {}).items():
                _check_target("neg", rel, ent)

            # 备份或互转源文件缺失时，非 skip 策略必须中止，绝不修改任何文件或清单
            if missing_backups and policy != "skip":
                return {
                    "ok": False,
                    "status_code": 409,
                    "error": f"检测到 {len(missing_backups)} 项备份或互转源文件缺失，已中止恢复（未修改任何文件或清单）",
                    "conflicts": conflicts,
                    "missing_backups": missing_backups,
                }

            if conflicts and policy == "abort":
                return {
                    "ok": False,
                    "status_code": 409,
                    "error": f"检测到 {len(conflicts)} 项恢复冲突，请选择处理策略（保留两者 / 覆盖现有 / 跳过冲突）",
                    "conflicts": conflicts,
                    "missing_backups": missing_backups,
                }

            conflict_keys = {(c["kind"], pos_norm(c["rel"])) for c in conflicts}
            missing_keys = {(m["kind"], pos_norm(m["rel"])) for m in missing_backups}
            restored_pos = 0
            restored_neg = 0
            restored_pos_keys: set = set()
            restored_neg_keys: set = set()
            renamed: List[Dict[str, str]] = []
            skipped: List[Dict[str, str]] = []
            remaining_items: List[Dict[str, str]] = []
            pos_rel_remap: Dict[str, str] = {}
            rollback_dir = tx_dir / f"_rollback_{uuid.uuid4().hex[:8]}"
            file_ops_undo: List[tuple] = []  # (desc, callable)

            def _stage_preimage(path: Path, tag: str) -> Optional[Path]:
                if not path.is_file():
                    return None
                rollback_dir.mkdir(parents=True, exist_ok=True)
                bak = rollback_dir / f"{len(file_ops_undo):04d}_{tag}_{path.name}"
                shutil.copy2(str(path), str(bak))
                return bak

            def _restore_preimage(dst_p: Path, pre_bak: Optional[Path]) -> None:
                if pre_bak is not None and pre_bak.is_file():
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(pre_bak), str(dst_p))
                elif dst_p.is_file():
                    dst_p.unlink()

            def _undo_move_with_preimage(dst_p: Path, src_p: Path, pre_bak: Optional[Path]) -> None:
                if dst_p.is_file():
                    src_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst_p), str(src_p))
                if pre_bak is not None and pre_bak.is_file():
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(pre_bak), str(dst_p))

            # 先确定哪些条目本次会被跳过（conflict 或 missing），便于精准清理 created_keys
            skip_pos_norms = set()
            skip_neg_norms = set()
            for rel in (tx.get("pos_entries") or {}):
                nr = pos_norm(rel)
                if ("pos", nr) in missing_keys:
                    skip_pos_norms.add(nr)
                elif ("pos", nr) in conflict_keys and policy == "skip":
                    skip_pos_norms.add(nr)
            for rel in (tx.get("neg_entries") or {}):
                nr = pos_norm(rel)
                if ("neg", nr) in missing_keys:
                    skip_neg_norms.add(nr)
                elif ("neg", nr) in conflict_keys and policy == "skip":
                    skip_neg_norms.add(nr)

            # 如果 skip 策略下没有任何可恢复条目，直接返回 409，保持事务未恢复
            recoverable_pos = [r for r in (tx.get("pos_entries") or {}) if pos_norm(r) not in skip_pos_norms]
            recoverable_neg = [r for r in (tx.get("neg_entries") or {}) if pos_norm(r) not in skip_neg_norms]
            if not recoverable_pos and not recoverable_neg:
                rem = []
                for m in missing_backups:
                    rem.append({"kind": m["kind"], "rel": m["rel"], "reason": m["reason"]})
                for c in conflicts:
                    if (c["kind"], pos_norm(c["rel"])) not in missing_keys:
                        rem.append({"kind": c["kind"], "rel": c["rel"], "reason": c["reason"]})
                return {
                    "ok": False,
                    "status_code": 409,
                    "error": "没有可恢复的条目（全部因备份缺失或冲突被跳过），事务保持未恢复状态",
                    "conflicts": conflicts,
                    "missing_backups": missing_backups,
                    "skipped": rem,
                    "remaining_items": rem,
                }

            pos_written = False
            neg_written = False
            try:
                # 1. 若是 convert 或 boxes 新增的键，仅对本次实际恢复的对应条目清理
                created_pos = list((tx.get("created_keys") or {}).get("pos") or [])
                created_neg = list((tx.get("created_keys") or {}).get("neg") or [])
                if op == "convert":
                    restored_created_pos = set()
                    restored_created_neg = set()
                    for mv in tx.get("moved_files") or []:
                        fn = pos_norm(mv["from_rel"])
                        if mv["from_kind"] == "pos" and fn in skip_pos_norms:
                            continue
                        if mv["from_kind"] == "neg" and fn in skip_neg_norms:
                            continue
                        if mv["to_kind"] == "pos":
                            restored_created_pos.add(pos_norm(mv["to_rel"]))
                        else:
                            restored_created_neg.add(pos_norm(mv["to_rel"]))
                    for ck in created_pos:
                        if not (tx.get("moved_files") or []) or pos_norm(ck) in restored_created_pos:
                            k_ex = pos_idx.get(pos_norm(ck))
                            if k_ex is not None:
                                pos_data.pop(k_ex, None)
                    for ck in created_neg:
                        if not (tx.get("moved_files") or []) or pos_norm(ck) in restored_created_neg:
                            k_ex = neg_idx.get(pos_norm(ck))
                            if k_ex is not None:
                                neg_data.pop(k_ex, None)
                elif op == "boxes" and recoverable_pos:
                    for ck in created_neg:
                        k_ex = neg_idx.get(pos_norm(ck))
                        if k_ex is not None:
                            neg_data.pop(k_ex, None)
                            p_ck = _safe_rel_path(neg_root, k_ex)
                            pre_bak = _stage_preimage(p_ck, "created_neg")
                            if p_ck.is_file():
                                p_ck.unlink()
                                file_ops_undo.append((
                                    f"还原新增联动负样本文件 {k_ex}",
                                    lambda d=p_ck, s=pre_bak: _restore_preimage(d, s),
                                ))

                # 2. 先恢复正样本（以便 linked_pos 重映射生效）
                pos_norms = {pos_norm(k) for k in pos_data}
                for rel, ent in (tx.get("pos_entries") or {}).items():
                    nrel = pos_norm(rel)
                    if nrel in skip_pos_norms:
                        reason = next((m["reason"] for m in missing_backups if m["kind"] == "pos" and pos_norm(m["rel"]) == nrel), "冲突跳过")
                        skipped.append({"kind": "pos", "rel": rel, "reason": reason})
                        remaining_items.append({"kind": "pos", "rel": rel, "reason": reason})
                        continue
                    is_conf = ("pos", nrel) in conflict_keys
                    target_rel = rel
                    if is_conf and policy == "rename":
                        target_rel = _unique_rel(pos_root, pos_norms, rel, pos_norm)
                        pos_rel_remap[nrel] = target_rel
                        renamed.append({"kind": "pos", "from": rel, "to": target_rel})
                    elif is_conf and policy == "overwrite":
                        ex_k = pos_idx.get(nrel)
                        if ex_k is not None and ex_k != target_rel:
                            pos_data.pop(ex_k, None)

                    dst_path = _safe_rel_path(pos_root, target_rel)
                    bf = backup_map.get(("pos", nrel))
                    mv = moved_by_from.get(("pos", nrel))
                    if bf is not None:
                        bpath = files_dir / bf["backup_name"]
                        if not bpath.is_file():
                            raise FileNotFoundError(f"正样本备份文件缺失: {rel}")
                        pre_bak = _stage_preimage(dst_path, "pos_pre")
                        dst_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(bpath), str(dst_path))
                        file_ops_undo.append((
                            f"还原正样本文件 {target_rel}",
                            lambda p=dst_path, pb=pre_bak: _restore_preimage(p, pb),
                        ))
                    elif mv is not None:
                        to_root = pos_root if mv["to_kind"] == "pos" else neg_root
                        src_cur = _safe_rel_path(to_root, mv["to_rel"])
                        if not src_cur.is_file():
                            raise FileNotFoundError(f"互转源文件缺失: {mv['to_rel']}")
                        pre_bak = _stage_preimage(dst_path, "pos_mv_pre")
                        dst_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src_cur), str(dst_path))
                        file_ops_undo.append((
                            f"回退正样本互转文件 {target_rel}",
                            lambda a=dst_path, b=src_cur, pb=pre_bak: _undo_move_with_preimage(a, b, pb),
                        ))

                    pos_data[target_rel] = copy.deepcopy(ent)
                    pos_norms.add(pos_norm(target_rel))
                    restored_pos_keys.add(nrel)
                    restored_pos += 1

                # 3. 再恢复负样本（同步更新 linked_pos 重映射）
                neg_norms = {pos_norm(k) for k in neg_data}
                for rel, ent in (tx.get("neg_entries") or {}).items():
                    nrel = pos_norm(rel)
                    if nrel in skip_neg_norms:
                        reason = next((m["reason"] for m in missing_backups if m["kind"] == "neg" and pos_norm(m["rel"]) == nrel), "冲突跳过")
                        skipped.append({"kind": "neg", "rel": rel, "reason": reason})
                        remaining_items.append({"kind": "neg", "rel": rel, "reason": reason})
                        continue
                    is_conf = ("neg", nrel) in conflict_keys
                    target_rel = rel
                    if is_conf and policy == "rename":
                        target_rel = _unique_rel(neg_root, neg_norms, rel, pos_norm)
                        renamed.append({"kind": "neg", "from": rel, "to": target_rel})
                    elif is_conf and policy == "overwrite":
                        ex_k = neg_idx.get(nrel)
                        if ex_k is not None and ex_k != target_rel:
                            neg_data.pop(ex_k, None)

                    dst_path = _safe_rel_path(neg_root, target_rel)
                    bf = backup_map.get(("neg", nrel))
                    mv = moved_by_from.get(("neg", nrel))
                    if bf is not None:
                        bpath = files_dir / bf["backup_name"]
                        if not bpath.is_file():
                            raise FileNotFoundError(f"负样本备份文件缺失: {rel}")
                        pre_bak = _stage_preimage(dst_path, "neg_pre")
                        dst_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(bpath), str(dst_path))
                        file_ops_undo.append((
                            f"还原负样本文件 {target_rel}",
                            lambda p=dst_path, pb=pre_bak: _restore_preimage(p, pb),
                        ))
                    elif mv is not None:
                        to_root = pos_root if mv["to_kind"] == "pos" else neg_root
                        src_cur = _safe_rel_path(to_root, mv["to_rel"])
                        if not src_cur.is_file():
                            raise FileNotFoundError(f"互转源文件缺失: {mv['to_rel']}")
                        pre_bak = _stage_preimage(dst_path, "neg_mv_pre")
                        dst_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src_cur), str(dst_path))
                        file_ops_undo.append((
                            f"回退负样本互转文件 {target_rel}",
                            lambda a=dst_path, b=src_cur, pb=pre_bak: _undo_move_with_preimage(a, b, pb),
                        ))

                    ent_copy = copy.deepcopy(ent)
                    lp = ent_copy.get("linked_pos")
                    if lp and pos_norm(lp) in pos_rel_remap:
                        ent_copy["linked_pos"] = pos_rel_remap[pos_norm(lp)]
                    neg_data[target_rel] = ent_copy
                    neg_norms.add(pos_norm(target_rel))
                    restored_neg_keys.add(nrel)
                    restored_neg += 1

                # 4. 原子写入双清单与事务状态，任一失败全部回滚（含目标原文件与原清单）
                if pos_data != pos_orig:
                    write_pos(pos_data)
                    pos_written = True
                if neg_data != neg_orig:
                    write_neg(neg_data)
                    neg_written = True

                # 5. 事务状态写入纳入同一次提交与回滚（覆盖完整恢复与部分恢复）
                tx_next = copy.deepcopy(tx)
                if remaining_items:
                    tx_next["pos_entries"] = {
                        k: v for k, v in (tx_next.get("pos_entries") or {}).items()
                        if pos_norm(k) not in restored_pos_keys
                    }
                    tx_next["neg_entries"] = {
                        k: v for k, v in (tx_next.get("neg_entries") or {}).items()
                        if pos_norm(k) not in restored_neg_keys
                    }
                    tx_next["backed_up_files"] = [
                        bf for bf in (tx_next.get("backed_up_files") or [])
                        if not ((bf["kind"] == "pos" and pos_norm(bf["rel"]) in restored_pos_keys)
                                or (bf["kind"] == "neg" and pos_norm(bf["rel"]) in restored_neg_keys))
                    ]
                    tx_next["moved_files"] = [
                        mv for mv in (tx_next.get("moved_files") or [])
                        if not ((mv["from_kind"] == "pos" and pos_norm(mv["from_rel"]) in restored_pos_keys)
                                or (mv["from_kind"] == "neg" and pos_norm(mv["from_rel"]) in restored_neg_keys))
                    ]
                    tx_next["affected_count"] = len(tx_next["pos_entries"]) + len(tx_next["neg_entries"])
                    tx_next["restored"] = False
                    tx_next["partial_restored"] = True
                    tx_next["last_partial_restore_at"] = now_str()
                    tx_next["remaining_items"] = remaining_items
                else:
                    tx_next["restored"] = True
                    tx_next["partial_restored"] = False
                    tx_next["restored_at"] = now_str()
                    tx_next["remaining_items"] = []
                tx_next["restore_policy"] = policy
                self._persist_tx(tx_dir, tx_next)
                tx = tx_next
            except Exception as e:
                rollback_errors: List[str] = []
                if neg_written:
                    try:
                        write_neg(neg_orig)
                    except Exception as re_err:
                        rollback_errors.append(f"回滚负样本清单失败: {re_err}")
                if pos_written:
                    try:
                        write_pos(pos_orig)
                    except Exception as re_err:
                        rollback_errors.append(f"回滚正样本清单失败: {re_err}")
                for desc, undo_fn in reversed(file_ops_undo):
                    try:
                        undo_fn()
                    except Exception as re_err:
                        rollback_errors.append(f"{desc}失败: {re_err}")
                if rollback_errors:
                    # 回滚本身失败：保留 rollback_dir 作为补救备份，并明确返回失败细节
                    return {
                        "ok": False,
                        "status_code": 500,
                        "error": f"恢复失败且回滚未完全成功: {e}",
                        "rollback_ok": False,
                        "rollback_errors": rollback_errors,
                        "recovery_backup_dir": str(rollback_dir) if rollback_dir.exists() else "",
                    }
                if rollback_dir.exists():
                    shutil.rmtree(str(rollback_dir), ignore_errors=True)
                return {
                    "ok": False,
                    "status_code": 500,
                    "error": f"恢复失败并已完整回滚: {e}",
                    "rollback_ok": True,
                    "rollback_errors": [],
                }

            if rollback_dir.exists():
                shutil.rmtree(str(rollback_dir), ignore_errors=True)

        return {
            "ok": True,
            "tx_id": tx_id,
            "op": op,
            "policy": policy,
            "restored": bool(tx["restored"]),
            "partial": bool(remaining_items),
            "partial_restored": bool(remaining_items),
            "restored_pos": restored_pos,
            "restored_neg": restored_neg,
            "renamed": renamed,
            "skipped": skipped,
            "remaining_items": remaining_items,
            "missing_backups": missing_backups,
        }
