# -*- coding: utf-8 -*-
"""核验 SQLite (webapp/eh_state.db) 迁移完整性，并在全部核验通过后按需清理旧 JSON/JSONL 文件。

用法：
  1) 仅核验（默认，只读，不删除任何文件）：
     .\.venv\Scripts\python.exe scripts\verify_and_cleanup_json.py
  2) 若发现部分表尚未触发懒迁移，先补齐迁移再核验：
     .\.venv\Scripts\python.exe scripts\verify_and_cleanup_json.py --migrate-missing
  3) 核验全部通过后，删除已废弃的旧 JSON/JSONL 文件（保留查重缓存、active_models.json、flagship_split.json 等仍在用的文件）：
     .\.venv\Scripts\python.exe scripts\verify_and_cleanup_json.py --cleanup
  4) 若连同 正样本/tags.json、负样本/tags.json、tags.csv 也一并清理（训练启动时会自动从 SQLite 重新导出 tags.json）：
     .\.venv\Scripts\python.exe scripts\verify_and_cleanup_json.py --cleanup --include-tags
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEBAPP = ROOT / "webapp"
if str(WEBAPP) not in sys.path:
    sys.path.insert(0, str(WEBAPP))

from state_db import StateDB, norm_path_key


def _read_json(path: Path, default):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0
    cnt = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                cnt += 1
    return cnt


def main():
    ap = argparse.ArgumentParser(description="核验 SQLite 迁移完整性并可选清理旧 JSON")
    ap.add_argument("--migrate-missing", action="store_true", help="对尚未触发懒迁移的表自动执行一次性幂等迁移")
    ap.add_argument("--cleanup", action="store_true", help="全部核验通过后删除已废弃的旧 JSON/JSONL 文件")
    ap.add_argument("--include-tags", action="store_true", help="配合 --cleanup 一并删除 正样本/负样本 下的 tags.json 与 tags.csv")
    args = ap.parse_args()

    db_path = WEBAPP / "eh_state.db"
    if not db_path.is_file():
        print(f"[ERROR] 未找到数据库文件：{db_path}")
        sys.exit(1)

    db = StateDB(db_path)
    try:
        settings_f = WEBAPP / "settings.json"
        history_f = WEBAPP / "history.json"
        drafts_f = WEBAPP / "drafts.json"
        logs_f = WEBAPP / "work" / "activity_logs.jsonl"
        trash_root = WEBAPP / "work" / "trash"

        # 从数据库读取当前配置的样本目录，回退默认目录
        st_data = db.load_settings()
        pos_root = Path(st_data.get("pos_root") or (ROOT / "正样本"))
        neg_root = Path(st_data.get("neg_root") or (ROOT / "负样本"))
        scan3 = ROOT / "scan3"
        legacy_scan3 = ROOT / "训练工作区" / "scan3"
        work = legacy_scan3 if legacy_scan3.is_dir() else scan3
        pool_dir = work / "studio_output"
        split_f = work / "studio_cache" / "flagship" / "flagship_split.json"

        if args.migrate_missing:
            db.migrate_settings_json(settings_f)
            db.migrate_history_json(history_f)
            db.migrate_drafts_json(drafts_f)
            db.migrate_logs_jsonl(logs_f, max_entries=3000)
            db.migrate_trash_dir(trash_root)
            if pool_dir.is_dir():
                db.migrate_experiments_dir(pool_dir)
                db.migrate_releases_json(pool_dir)
            db.migrate_samples_json(pos_root, "pos")
            db.migrate_samples_json(neg_root, "neg")
            if split_f.is_file():
                db.load_val_split(split_f)

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row

        def _cnt(sql: str, params=()) -> int:
            return int(conn.execute(sql, params).fetchone()[0])

        # 统计旧文件条目数
        old_settings = len(_read_json(settings_f, {})) if settings_f.is_file() else 0
        old_history = len(_read_json(history_f, [])) if history_f.is_file() else 0
        old_drafts = len(_read_json(drafts_f, {})) if drafts_f.is_file() else 0
        old_logs = min(_count_jsonl(logs_f), 3000) if logs_f.is_file() else 0
        old_pos = len(_read_json(pos_root / "tags.json", {})) if (pos_root / "tags.json").is_file() else 0
        old_neg = len(_read_json(neg_root / "tags.json", {})) if (neg_root / "tags.json").is_file() else 0
        old_trash = sum(1 for d in trash_root.iterdir() if d.is_dir() and (d / "tx.json").is_file()) if trash_root.is_dir() else 0
        exp_dir = pool_dir / "experiments"
        old_exps = sum(1 for f in exp_dir.glob("*.json") if f.name != "index.json") if exp_dir.is_dir() else 0
        old_rels = len(_read_json(pool_dir / "models" / "release_history.json", [])) if (pool_dir / "models" / "release_history.json").is_file() else 0
        old_split = 1 if split_f.is_file() else 0

        # 统计 SQLite 行数
        db_settings = _cnt("SELECT COUNT(*) FROM settings")
        db_history = _cnt("SELECT COUNT(*) FROM history_entries")
        db_drafts = _cnt("SELECT COUNT(*) FROM drafts")
        db_logs = _cnt("SELECT COUNT(*) FROM logs")
        db_pos = _cnt("SELECT COUNT(*) FROM samples WHERE root_key = ? AND kind = 'pos'", (norm_path_key(pos_root),))
        db_neg = _cnt("SELECT COUNT(*) FROM samples WHERE root_key = ? AND kind = 'neg'", (norm_path_key(neg_root),))
        db_trash = _cnt("SELECT COUNT(*) FROM trash_tx WHERE root_key = ?", (norm_path_key(trash_root),))
        db_exps = _cnt("SELECT COUNT(*) FROM experiments WHERE pool_key = ?", (norm_path_key(pool_dir),))
        db_rels = _cnt("SELECT COUNT(*) FROM releases WHERE pool_key = ?", (norm_path_key(pool_dir),))
        db_split = _cnt("SELECT COUNT(*) FROM val_splits WHERE split_key = ?", (norm_path_key(split_f),))

        checks = [
            ("settings (设置)", old_settings, db_settings, db_settings >= old_settings),
            ("history_entries (扫描历史)", old_history, db_history, db_history >= old_history),
            ("drafts (打标草稿)", old_drafts, db_drafts, db_drafts >= old_drafts),
            ("logs (操作日志)", old_logs, db_logs, db_logs >= old_logs),
            ("trash_tx (回收站事务)", old_trash, db_trash, db_trash >= old_trash),
            ("experiments (训练实验)", old_exps, db_exps, db_exps >= old_exps),
            ("releases (发布历史)", old_rels, db_rels, db_rels >= old_rels),
            ("samples[pos] (正样本清单)", old_pos, db_pos, db_pos >= old_pos),
            ("samples[neg] (负样本清单)", old_neg, db_neg, db_neg >= old_neg),
            ("val_splits (验证集切分)", old_split, db_split, db_split >= old_split),
        ]

        print("=" * 72)
        print(f"数据库：{db_path} ({db_path.stat().st_size / 1024 / 1024:.2f} MB)")
        print("-" * 72)
        print(f"{'模块':<28} {'旧文件条数':>10} {'SQLite 行数':>12} {'状态':>10}")
        print("-" * 72)
        all_ok = True
        for name, old_n, db_n, ok in checks:
            st = "OK" if ok else "未迁/偏少"
            if not ok:
                all_ok = False
            print(f"{name:<28} {old_n:>10} {db_n:>12} {st:>10}")
        print("=" * 72)

        if not all_ok:
            print("\n[提示] 存在尚未触发懒迁移的模块，请先执行补齐迁移：")
            print(r"  .\.venv\Scripts\python.exe scripts\verify_and_cleanup_json.py --migrate-missing")
            sys.exit(2)

        print("\n[OK] 全部 10 项数据均已完整落入 SQLite！")

        if not args.cleanup:
            print("如需清理已废弃的旧 JSON/JSONL 文件，请追加 --cleanup 参数运行。")
            return

        to_delete = []
        for f in (settings_f, history_f, drafts_f, logs_f):
            if f.is_file():
                to_delete.append(f)
        for bak in WEBAPP.glob("history_backup_*.json"):
            if bak.is_file():
                to_delete.append(bak)
        if trash_root.is_dir():
            for child in trash_root.iterdir():
                txf = child / "tx.json"
                if txf.is_file():
                    to_delete.append(txf)
        if exp_dir.is_dir():
            for f in exp_dir.glob("*.json"):
                to_delete.append(f)
        rel_f = pool_dir / "models" / "release_history.json"
        if rel_f.is_file():
            to_delete.append(rel_f)
        if args.include_tags:
            for f in (pos_root / "tags.json", pos_root / "tags.csv", neg_root / "tags.json", neg_root / "tags.csv"):
                if f.is_file():
                    to_delete.append(f)

        freed = 0
        for f in to_delete:
            try:
                sz = f.stat().st_size
                f.unlink()
                freed += sz
                print(f"  [已删除] {f}")
            except OSError as e:
                print(f"  [跳过] {f}: {e}")
        print(f"\n清理完成，共删除 {len(to_delete)} 个旧文件，释放 {freed / 1024 / 1024:.2f} MB。")
        print("已保留仍在使用的文件：sample_dups_cache.json、sample_dups_ignored.json、active_models.json、flagship_split.json。")
    finally:
        db.close()


if __name__ == "__main__":
    main()
