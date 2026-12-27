"""第二批自动化验证脚本（仅在临时目录运行，不触碰任何真实样本、日志或权重）。"""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
WEBAPP = ROOT / "webapp"
for p in (str(ROOT), str(WEBAPP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from webapp import trash_store as ts_mod  # noqa: E402
from webapp.trash_store import TrashStore  # noqa: E402


@contextlib.contextmanager
def _noop_locks():
    yield


def _norm(rel: str) -> str:
    return str(rel or "").replace("\\", "/").strip().lower()


def _now_str() -> str:
    return "2026-12-25 12:00:00"


def test_overwrite_restore_failure_rolls_back_target_and_manifests():
    with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as cleanup:
        tmp = Path(td)
        pos_root = tmp / "pos"
        neg_root = tmp / "neg"
        trash_root = tmp / "trash"
        pos_root.mkdir()
        neg_root.mkdir()

        # 正负样本均被删除并备份到回收站，确保恢复时会依次写入正样本清单与负样本清单
        orig_pos = pos_root / "a.jpg"
        orig_neg = neg_root / "n_del.jpg"
        orig_pos.write_bytes(b"ORIGINAL_DELETED_POS")
        orig_neg.write_bytes(b"ORIGINAL_DELETED_NEG")
        store = TrashStore(trash_root)
        cleanup.callback(store.db.close)
        tx_id = store.create_tx(
            op="delete",
            kind="pos",
            summary="删除 a.jpg 及关联负样本 n_del.jpg",
            pos_entries={"a.jpg": {"h": 8, "t": 1}},
            neg_entries={"n_del.jpg": {"reason": "关联负框", "linked_pos": "a.jpg"}},
            backup_files=[
                {"kind": "pos", "rel": "a.jpg", "src_path": orig_pos},
                {"kind": "neg", "rel": "n_del.jpg", "src_path": orig_neg},
            ],
        )
        orig_pos.unlink()
        orig_neg.unlink()

        # 删除后同路径写入了新文件（覆盖冲突场景）
        orig_pos.write_bytes(b"NEW_EXISTING_BYTES")
        pos_state = {"a.jpg": {"h": 5, "t": 2}}
        neg_state = {"n_keep.jpg": {"hard": True}}
        write_calls = {"pos": 0, "neg": 0}

        def read_pos():
            return json.loads(json.dumps(pos_state))

        def read_neg():
            return json.loads(json.dumps(neg_state))

        def write_pos(d):
            write_calls["pos"] += 1
            pos_state.clear()
            pos_state.update(d)

        def write_neg_fail(_d):
            write_calls["neg"] += 1
            raise OSError("模拟第二份清单写入失败")

        res = store.restore_tx(
            tx_id=tx_id,
            conflict_policy="overwrite",
            pos_root=pos_root,
            neg_root=neg_root,
            read_pos=read_pos,
            write_pos=write_pos,
            read_neg=read_neg,
            write_neg=write_neg_fail,
            pos_norm=_norm,
            both_locks=_noop_locks,
            now_str=_now_str,
        )
        assert write_calls["pos"] == 2, f"应先写入正样本清单再回滚正样本清单: {write_calls}"
        assert write_calls["neg"] == 1, f"必须实际走到第二份清单写入: {write_calls}"
        assert res["ok"] is False, f"应返回失败: {res}"
        assert res.get("rollback_ok") is True, f"回滚应成功: {res}"
        assert orig_pos.read_bytes() == b"NEW_EXISTING_BYTES", "原目标文件字节必须完整还原"
        assert not orig_neg.exists(), "已恢复的新增负样本文件必须回滚删除"
        assert pos_state == {"a.jpg": {"h": 5, "t": 2}}, f"正样本清单应还原: {pos_state}"
        assert neg_state == {"n_keep.jpg": {"hard": True}}, f"负样本清单应还原: {neg_state}"
        tx = store.read_tx(tx_id)
        assert tx is not None and not tx.get("restored"), "事务必须保持未恢复状态"


def test_missing_backup_returns_409_and_skip_commits_remaining():
    with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as cleanup:
        tmp = Path(td)
        pos_root = tmp / "pos"
        neg_root = tmp / "neg"
        trash_root = tmp / "trash"
        pos_root.mkdir()
        neg_root.mkdir()

        f1 = pos_root / "ok.jpg"
        f2 = pos_root / "lost.jpg"
        f1.write_bytes(b"OK_IMG")
        f2.write_bytes(b"LOST_IMG")

        store = TrashStore(trash_root)
        cleanup.callback(store.db.close)
        tx_id = store.create_tx(
            op="delete",
            kind="pos",
            summary="删除两张图",
            pos_entries={
                "ok.jpg": {"h": 7},
                "lost.jpg": {"h": 9},
            },
            backup_files=[
                {"kind": "pos", "rel": "ok.jpg", "src_path": f1},
                {"kind": "pos", "rel": "lost.jpg", "src_path": f2},
            ],
        )
        f1.unlink()
        f2.unlink()

        # 人为删除其中一份备份文件
        tx = store.read_tx(tx_id)
        assert tx is not None
        lost_bf = [bf for bf in tx["backed_up_files"] if bf["rel"] == "lost.jpg"][0]
        (trash_root / tx_id / "files" / lost_bf["backup_name"]).unlink()

        pos_state = {}
        neg_state = {}

        # 1) 默认 abort：返回 409，不改磁盘也不改清单
        res_abort = store.restore_tx(
            tx_id=tx_id,
            conflict_policy="abort",
            pos_root=pos_root,
            neg_root=neg_root,
            read_pos=lambda: dict(pos_state),
            write_pos=lambda d: (pos_state.clear(), pos_state.update(d)),
            read_neg=lambda: dict(neg_state),
            write_neg=lambda d: (neg_state.clear(), neg_state.update(d)),
            pos_norm=_norm,
            both_locks=_noop_locks,
            now_str=_now_str,
        )
        assert res_abort["ok"] is False and res_abort.get("status_code") == 409, res_abort
        assert len(res_abort.get("missing_backups") or []) == 1, res_abort
        assert not f1.exists() and not pos_state, "abort 时不得部分写入"
        assert not store.read_tx(tx_id).get("restored")

        # 2) 显式 skip：仅恢复 ok.jpg，保留 lost.jpg 并核对接口返回值与 tx.json 剩余项
        res_skip = store.restore_tx(
            tx_id=tx_id,
            conflict_policy="skip",
            pos_root=pos_root,
            neg_root=neg_root,
            read_pos=lambda: dict(pos_state),
            write_pos=lambda d: (pos_state.clear(), pos_state.update(d)),
            read_neg=lambda: dict(neg_state),
            write_neg=lambda d: (neg_state.clear(), neg_state.update(d)),
            pos_norm=_norm,
            both_locks=_noop_locks,
            now_str=_now_str,
        )
        assert res_skip["ok"] is True, res_skip
        assert res_skip.get("restored") is False, res_skip
        assert res_skip.get("partial") is True and res_skip.get("partial_restored") is True, res_skip
        assert res_skip.get("restored_pos") == 1, res_skip
        assert len(res_skip.get("remaining_items") or []) == 1, res_skip
        assert res_skip["remaining_items"][0]["rel"] == "lost.jpg"
        assert f1.read_bytes() == b"OK_IMG" and "ok.jpg" in pos_state
        assert not f2.exists() and "lost.jpg" not in pos_state

        tx_after = store.read_tx(tx_id)
        assert tx_after is not None and tx_after.get("restored") is False
        assert tx_after.get("partial_restored") is True
        assert tx_after.get("affected_count") == 1
        assert len(tx_after.get("remaining_items") or []) == 1
        assert tx_after["remaining_items"][0]["rel"] == "lost.jpg"
        assert "lost.jpg" in (tx_after.get("pos_entries") or {})
        assert "ok.jpg" not in (tx_after.get("pos_entries") or {})


def test_tx_json_write_failure_rolls_back_full_and_partial_restore():
    with tempfile.TemporaryDirectory() as td, contextlib.ExitStack() as cleanup:
        tmp = Path(td)
        pos_root = tmp / "pos"
        neg_root = tmp / "neg"
        trash_root = tmp / "trash"
        pos_root.mkdir()
        neg_root.mkdir()
        store = TrashStore(trash_root)
        cleanup.callback(store.db.close)

        # ---- 场景 A：完整恢复写 tx.json 失败 -> 完整回滚文件与清单 ----
        f_full = pos_root / "full.jpg"
        f_full.write_bytes(b"FULL_ORIG")
        tx_full = store.create_tx(
            op="delete",
            kind="pos",
            summary="删除 full.jpg",
            pos_entries={"full.jpg": {"h": 6}},
            backup_files=[{"kind": "pos", "rel": "full.jpg", "src_path": f_full}],
        )
        f_full.unlink()
        pos_state = {}
        neg_state = {}
        with mock.patch.object(ts_mod, "_atomic_write_json", side_effect=OSError("模拟 tx.json 写入失败")):
            res_fail = store.restore_tx(
                tx_id=tx_full,
                conflict_policy="abort",
                pos_root=pos_root,
                neg_root=neg_root,
                read_pos=lambda: dict(pos_state),
                write_pos=lambda d: (pos_state.clear(), pos_state.update(d)),
                read_neg=lambda: dict(neg_state),
                write_neg=lambda d: (neg_state.clear(), neg_state.update(d)),
                pos_norm=_norm,
                both_locks=_noop_locks,
                now_str=_now_str,
            )
        assert res_fail["ok"] is False and res_fail.get("rollback_ok") is True, res_fail
        assert not f_full.exists(), "tx.json 写入失败后必须回滚已恢复文件"
        assert pos_state == {}, "tx.json 写入失败后必须回滚已写入清单"
        assert not store.read_tx(tx_full).get("restored")

        # ---- 场景 B：部分恢复（skip）写 tx.json 失败 -> 完整回滚文件与清单 ----
        f_ok = pos_root / "p_ok.jpg"
        f_miss = pos_root / "p_miss.jpg"
        f_ok.write_bytes(b"P_OK")
        f_miss.write_bytes(b"P_MISS")
        tx_part = store.create_tx(
            op="delete",
            kind="pos",
            summary="部分恢复回滚测试",
            pos_entries={"p_ok.jpg": {"h": 7}, "p_miss.jpg": {"h": 8}},
            backup_files=[
                {"kind": "pos", "rel": "p_ok.jpg", "src_path": f_ok},
                {"kind": "pos", "rel": "p_miss.jpg", "src_path": f_miss},
            ],
        )
        f_ok.unlink()
        f_miss.unlink()
        tx_p_raw = store.read_tx(tx_part)
        miss_bf = [bf for bf in tx_p_raw["backed_up_files"] if bf["rel"] == "p_miss.jpg"][0]
        (trash_root / tx_part / "files" / miss_bf["backup_name"]).unlink()

        with mock.patch.object(ts_mod, "_atomic_write_json", side_effect=OSError("模拟部分恢复 tx.json 失败")):
            res_pfail = store.restore_tx(
                tx_id=tx_part,
                conflict_policy="skip",
                pos_root=pos_root,
                neg_root=neg_root,
                read_pos=lambda: dict(pos_state),
                write_pos=lambda d: (pos_state.clear(), pos_state.update(d)),
                read_neg=lambda: dict(neg_state),
                write_neg=lambda d: (neg_state.clear(), neg_state.update(d)),
                pos_norm=_norm,
                both_locks=_noop_locks,
                now_str=_now_str,
            )
        assert res_pfail["ok"] is False and res_pfail.get("rollback_ok") is True, res_pfail
        assert not f_ok.exists() and pos_state == {}
        tx_p_after = store.read_tx(tx_part)
        assert tx_p_after is not None and not tx_p_after.get("partial_restored")
        assert "p_ok.jpg" in (tx_p_after.get("pos_entries") or {})

        # ---- 场景 C：回滚本身失败 -> 返回具体失败项并保留补救备份目录 ----
        f_full.write_bytes(b"EXISTING_BEFORE_OVERWRITE")
        pos_state = {"full.jpg": {"h": 1}}
        pos_calls = [0]

        def write_pos_fail_on_rollback(d):
            pos_calls[0] += 1
            if pos_calls[0] >= 2:
                raise OSError("模拟回滚正样本清单失败")
            pos_state.clear()
            pos_state.update(d)

        with mock.patch.object(ts_mod, "_atomic_write_json", side_effect=OSError("模拟 tx.json 失败")):
            res_rb_fail = store.restore_tx(
                tx_id=tx_full,
                conflict_policy="overwrite",
                pos_root=pos_root,
                neg_root=neg_root,
                read_pos=lambda: dict(pos_state),
                write_pos=write_pos_fail_on_rollback,
                read_neg=lambda: dict(neg_state),
                write_neg=lambda d: (neg_state.clear(), neg_state.update(d)),
                pos_norm=_norm,
                both_locks=_noop_locks,
                now_str=_now_str,
            )
        assert res_rb_fail["ok"] is False and res_rb_fail.get("rollback_ok") is False, res_rb_fail
        assert len(res_rb_fail.get("rollback_errors") or []) >= 1
        rec_dir = Path(res_rb_fail.get("recovery_backup_dir") or "")
        assert rec_dir.is_dir(), "回滚失败时必须保留补救备份目录"


def test_samples_api_imports_uuid():
    from webapp import samples_api  # noqa: E402
    assert hasattr(samples_api, "uuid"), "samples_api 必须导入 uuid 模块"
    assert len(samples_api.uuid.uuid4().hex) == 32


def main():
    tests = [
        test_overwrite_restore_failure_rolls_back_target_and_manifests,
        test_missing_backup_returns_409_and_skip_commits_remaining,
        test_tx_json_write_failure_rolls_back_full_and_partial_restore,
        test_samples_api_imports_uuid,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nBatch 2 ALL PASSED ({len(tests)}/{len(tests)})")


if __name__ == "__main__":
    main()
