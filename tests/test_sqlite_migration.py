# -*- coding: utf-8 -*-
"""SQLite 本地数据库迁移与第一步/第二步核心存储回归测试（全量在临时目录运行）。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

WEBAPP_DIR = Path(__file__).resolve().parents[1] / "webapp"
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import logs_api
from experiments_store import ExperimentsStore
from state_db import StateDB, norm_path_key
from trash_store import TrashStore


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def test_step1_system_metadata_migration_and_crud():
    with tempfile.TemporaryDirectory(prefix="eh_sqlite_step1_") as td:
        tmp = Path(td)
        db = StateDB(tmp / "eh_state.db")
        try:
            # 1) settings.json 迁移（只读原文件，不删除）
            settings_f = tmp / "settings.json"
            _write_json(settings_f, {"pos_root": "D:/pos", "compress_max_mb": 2.0})
            assert db.migrate_settings_json(settings_f) == 2
            assert settings_f.exists(), "迁移不得删除原始 settings.json"
            assert db.migrate_settings_json(settings_f) == 0, "重复迁移必须幂等"
            assert db.load_settings()["pos_root"] == "D:/pos"
            db.save_settings({"pos_root": "E:/pos", "compress_max_mb": 1.2})
            assert db.load_settings()["pos_root"] == "E:/pos"

            # 2) history.json 迁移与排序
            history_f = tmp / "history.json"
            _write_json(history_f, [
                {"id": "h1", "ts": 100.0, "label": "old", "items": []},
                {"id": "h2", "ts": 200.0, "label": "new", "items": [{"id": "x"}]},
            ])
            assert db.migrate_history_json(history_f) == 2
            hist = db.load_history()
            assert [h["id"] for h in hist] == ["h2", "h1"]

            # 3) drafts.json 迁移 + 增量更新/删除
            drafts_f = tmp / "drafts.json"
            _write_json(drafts_f, {
                "k1": {"h": "高跟", "boxes": [[1, 2, 3, 4]], "updated_at": "2026-01-01 00:00:00"},
                "k2": {"h": "中跟", "boxes": [], "updated_at": "2026-01-01 00:00:00"},
            })
            assert db.migrate_drafts_json(drafts_f) == 2
            assert set(db.load_all_drafts().keys()) == {"k1", "k2"}
            db.upsert_draft("k3", {"h": "平底", "updated_at": "2026-01-02 00:00:00"})
            db.delete_drafts(["k1"])
            assert set(db.load_all_drafts().keys()) == {"k2", "k3"}

            # 4) LogStore 迁移旧 JSONL + 查询/清空
            log_f = tmp / "activity_logs.jsonl"
            log_f.write_text(
                json.dumps({"id": "l1", "ts": "2026-01-01 10:00:00", "scope": "tag",
                            "category": "scan", "level": "warn", "title": "旧警告"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            ls = logs_api.LogStore(log_f, now_str=lambda: "2026-01-02 12:00:00", db=db)
            ls.add("samples", "delete", "error", "新错误", summary="测试详情")
            q_all = ls.query(scope="all", level="warn_error")
            assert q_all["total"] == 2
            assert q_all["counts"]["tag"] == 1 and q_all["counts"]["samples"] == 1
            assert ls.clear(scope="samples") == 1
            assert ls.query(scope="all")["total"] == 1

            # 5) TrashStore 迁移旧 tx.json + 创建/列表/删除
            trash_root = tmp / "trash"
            legacy_tx_dir = trash_root / "20260101_000000_delete_abc123"
            _write_json(legacy_tx_dir / "tx.json", {
                "tx_id": "20260101_000000_delete_abc123",
                "op": "delete", "kind": "pos", "summary": "旧事务",
                "created_ts": 100.0, "expires_ts": 9999999999.0, "restored": False,
                "affected_count": 1, "pos_entries": {"a.jpg": {}}, "neg_entries": {},
                "backed_up_files": [], "moved_files": [], "created_keys": {"pos": [], "neg": []},
            })
            ts = TrashStore(trash_root, db=db)
            assert ts.read_tx("20260101_000000_delete_abc123")["summary"] == "旧事务"
            new_tid = ts.create_tx(op="update", kind="pos", summary="新事务", pos_entries={"b.jpg": {}})
            assert ts.list_txs()["total"] == 2
            assert ts.delete_tx(new_tid)["ok"] is True
            assert ts.list_txs()["total"] == 1

            # 6) ExperimentsStore 迁移旧实验/发布记录 + CRUD
            pool = tmp / "studio_output"
            _write_json(pool / "experiments" / "exp_old.json", {
                "exp_id": "exp_old", "created_ts": 50.0, "created_at": "2026-01-01 00:00:00",
                "status": "done", "target": "det", "mode": "finetune", "label": "old det",
            })
            _write_json(pool / "models" / "release_history.json", [
                {"release_id": "rel_old", "ts": 60.0, "target": "det", "new_model": "m1.pt"}
            ])
            es = ExperimentsStore(pool, db=db)
            assert es.get_experiment("exp_old")["target"] == "det"
            assert len(es.list_releases()) == 1
            rel = es.record_release("attr", "a0.pt", "a1.pt", "deadbeef", exp_id="exp_old")
            assert es.get_release(rel["release_id"])["new_model"] == "a1.pt"
        finally:
            db.close()


def test_step2_samples_and_val_split_migration_and_snapshot():
    with tempfile.TemporaryDirectory(prefix="eh_sqlite_step2_") as td:
        tmp = Path(td)
        db = StateDB(tmp / "eh_state.db")
        try:
            pos_root = tmp / "pos"
            neg_root = tmp / "neg"
            _write_json(pos_root / "tags.json", {
                "a/1.jpg": {
                    "tags": ["高跟", "细跟", "一字带"],
                    "attr_dict": {"h": 2, "t": 1, "b": 0, "fish": 0, "g": 0},
                    "boxes": [[10, 20, 100, 200]],
                    "box_refined": True, "hard_example": False,
                    "det_hard_example": False, "updated_at": "2026-01-01 00:00:00",
                }
            })
            _write_json(neg_root / "tags.json", {
                "b/2.jpg": {
                    "tags": [], "attr_dict": {"h": -1, "t": -1, "b": -1, "fish": -1, "g": -1},
                    "boxes": [[5, 5, 50, 50]], "wrong_pred": True,
                    "reason": "误检", "linked_pos": "a/1.jpg", "updated_at": "2026-01-01 00:00:00",
                }
            })
            assert db.migrate_samples_json(pos_root, "pos") == 1
            assert db.migrate_samples_json(neg_root, "neg") == 1
            rev0 = db.get_samples_revision(norm_path_key(pos_root), "pos")

            # 增量新增 + 删除，验证 revision 递增与快照导出
            rev1 = db.apply_sample_changes(
                pos_root, "pos",
                updates=[("a/2.jpg", {
                    "tags": ["平底"], "attr_dict": {"h": 0, "t": -1, "b": 1, "fish": 0, "g": 0},
                    "boxes": [[1, 2, 30, 40]], "box_refined": False,
                    "hard_example": True, "det_hard_example": False,
                    "updated_at": "2026-01-02 00:00:00",
                })],
                removals=["a/1.jpg"],
            )
            assert rev1 > rev0
            loaded = db.load_samples(pos_root, "pos")
            assert list(loaded.keys()) == ["a/2.jpg"]

            snap_path = pos_root / "tags_snapshot.json"
            assert db.export_samples_snapshot(pos_root, "pos", snap_path) == 1
            snap_data = json.loads(snap_path.read_text(encoding="utf-8"))
            assert "a/2.jpg" in snap_data and "a/1.jpg" not in snap_data

            # 验证集切分迁移 + 保存 + 历史表记录
            split_f = tmp / "splits" / "flagship_split.json"
            _write_json(split_f, {
                "version": 2, "seed": 31, "val_ratio": 0.12,
                "updated_at": "2026-01-01 00:00:00",
                "pos_val": ["a/1.jpg"], "neg_val": ["b/2.jpg"],
                "pos_total": 10, "neg_total": 10,
                "pos_seen": ["a/1.jpg"], "neg_seen": ["b/2.jpg"],
                "history": [{"version": 2, "at": "2026-01-01 00:00:00", "action": "init"}],
            })
            sp = db.load_val_split(split_f)
            assert sp["version"] == 2
            sp["version"] = 3
            sp["pos_val"] = ["a/2.jpg"]
            sp["history"].append({"version": 3, "at": "2026-01-02 00:00:00", "action": "fill_missing"})
            db.save_val_split(split_f, sp, export_json=True)
            assert db.load_val_split(split_f)["version"] == 3
            assert json.loads(split_f.read_text(encoding="utf-8"))["version"] == 3
        finally:
            db.close()


if __name__ == "__main__":
    test_step1_system_metadata_migration_and_crud()
    test_step2_samples_and_val_split_migration_and_snapshot()
    print("ALL SQLITE MIGRATION TESTS PASSED")
