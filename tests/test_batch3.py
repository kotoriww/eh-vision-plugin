"""第三批自动化验证脚本（仅在临时目录运行，不触碰任何真实样本、日志或权重）。"""

from __future__ import annotations

from contextlib import ExitStack, closing
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
WEBAPP = ROOT / "webapp"
SCAN3 = ROOT / "scan3"
for p in (str(ROOT), str(WEBAPP), str(SCAN3)):
    if p not in sys.path:
        sys.path.insert(0, p)

from webapp import experiments_store as es  # noqa: E402
import studio_api  # noqa: E402


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def test_release_verification_and_legacy_report_display():
    with tempfile.TemporaryDirectory() as td, ExitStack() as cleanup:
        tmp = Path(td)
        pool = tmp / "pool"
        models = tmp / "models"
        models.mkdir()
        pos_m = tmp / "pos.json"
        neg_m = tmp / "neg.json"
        split_f = tmp / "split.json"
        _write_json(pos_m, {"a.jpg": {"h": 8}})
        _write_json(neg_m, {"n.jpg": {"hard": False}})
        _write_json(split_f, {"version": "v1", "pos_val": ["a.jpg"], "neg_val": ["n.jpg"]})

        base_pt = models / "base_gate.pt"
        cand_pt = models / "gate_cand.pt"
        base_pt.write_bytes(b"BASE_WEIGHTS")
        cand_pt.write_bytes(b"CAND_WEIGHTS_V1")

        store = es.ExperimentsStore(pool)
        cleanup.callback(store.db.close)
        cfg = {
            "base": base_pt.name,
            "out": cand_pt.name,
            "epochs": 10,
            "lr": 1e-4,
            "batch": 16,
            "imgsz": 224,
        }
        rec = store.create_experiment(
            target="gate",
            mode="finetune",
            cfg=cfg,
            pos_manifest=pos_m,
            neg_manifest=neg_m,
            split_file=split_f,
            models_dir=models,
            root_dir=tmp,
            log_name="train_gate.log",
        )
        exp_id = rec["exp_id"]
        eval_json = tmp / "eval_gate.json"
        raw_eval = {"validated": True, "out_model": cand_pt.name, "f1": 0.95}
        _write_json(eval_json, raw_eval)

        finalized = store.finalize_experiment(
            exp_id=exp_id,
            status="done",
            error="",
            eval_data=raw_eval,
            out_path=cand_pt,
            eval_json_path=eval_json,
        )
        assert finalized is not None
        bound_eval = json.loads(eval_json.read_text(encoding="utf-8"))
        assert bound_eval["exp_id"] == exp_id
        assert bound_eval["out_sha256"] == es.file_sha256(cand_pt)

        # 1) 合法发布应通过
        with mock.patch.object(es, "check_model_compatibility", return_value=(True, "ok")):
            ok, msg, sha = store.verify_candidate_for_release("gate", cand_pt, bound_eval)
            assert ok is True, f"合法发布应通过: {msg}"
            assert sha == es.file_sha256(cand_pt)

            # 2) 错误 exp_id 应拦截
            bad_exp = dict(bound_eval, exp_id="exp_nonexistent")
            ok2, _, _ = store.verify_candidate_for_release("gate", cand_pt, bad_exp)
            assert ok2 is False, "不存在的 exp_id 必须被拦截"

            # 3) 文件名不符应拦截
            bad_name = dict(bound_eval, out_model="other_model.pt")
            ok3, _, _ = store.verify_candidate_for_release("gate", cand_pt, bad_name)
            assert ok3 is False, "候选文件名不一致必须被拦截"

            # 4) 磁盘候选文件被替换应拦截
            cand_pt.write_bytes(b"TAMPERED_WEIGHTS")
            ok4, _, _ = store.verify_candidate_for_release("gate", cand_pt, bound_eval)
            assert ok4 is False, "磁盘文件 SHA-256 变化必须被拦截"

        # 5) 缺字段旧报告展示“未知”且不修改磁盘原报告
        legacy_path = tmp / "legacy_eval.json"
        legacy_raw = {"validated": True, "f1": 0.91}
        _write_json(legacy_path, legacy_raw)
        before_text = legacy_path.read_text(encoding="utf-8")
        formatted = es.format_eval_report(legacy_raw)
        assert formatted is not None
        assert formatted.get("exp_id") == es.UNKNOWN
        assert formatted.get("out_sha256") == es.UNKNOWN
        assert legacy_path.read_text(encoding="utf-8") == before_text, "不得反填磁盘旧报告"


def test_resume_explicit_binding_and_hyperparam_data_checks():
    with tempfile.TemporaryDirectory() as td, ExitStack() as cleanup:
        tmp = Path(td)
        pool = tmp / "pool"
        models = tmp / "models"
        models.mkdir()
        pos_m = tmp / "pos.json"
        neg_m = tmp / "neg.json"
        split_f = tmp / "split.json"
        _write_json(pos_m, {"a.jpg": {"h": 8}, "b.jpg": {"h": 10}})
        _write_json(neg_m, {"n1.jpg": {"hard": False}})
        _write_json(split_f, {"version": "v1", "pos_val": ["a.jpg"], "neg_val": ["n1.jpg"]})

        base_pt = models / "base_gate.pt"
        base_pt.write_bytes(b"BASE_GATE")
        store = es.ExperimentsStore(pool)
        cleanup.callback(store.db.close)

        cfg1 = {"base": base_pt.name, "out": "gate_v1.pt", "epochs": 20, "lr": 1e-4, "batch": 16, "imgsz": 224}
        cfg2 = {"base": base_pt.name, "out": "gate_v2.pt", "epochs": 20, "lr": 5e-4, "batch": 16, "imgsz": 224}
        exp1 = store.create_experiment("gate", "finetune", cfg1, pos_m, neg_m, split_f, models, tmp, "l1.log")
        _exp2 = store.create_experiment("gate", "finetune", cfg2, pos_m, neg_m, split_f, models, tmp, "l2.log")

        # 1) 无绑定旧断点必须阻断并返回“未知／无法验证”，绝不回退到 _exp2
        res_unbound = store.check_resume_compatibility(
            "gate", "finetune", {"available": True, "exp_id": ""}, cfg2, pos_m, neg_m, split_f, models
        )
        assert res_unbound["compatible"] is False and res_unbound["blocking"] is True
        assert res_unbound["exp_id"] == es.UNVERIFIABLE

        # 2) 显式绑定到 exp1，按 cfg1 续训应通过
        rinfo1 = {"available": True, "exp_id": exp1["exp_id"]}
        res_ok = store.check_resume_compatibility(
            "gate", "finetune", rinfo1, cfg1, pos_m, neg_m, split_f, models
        )
        assert res_ok["compatible"] is True and res_ok["blocking"] is False, res_ok

        # 3) lr 变化应阻断
        cfg_lr_diff = dict(cfg1, lr=2e-4)
        res_lr = store.check_resume_compatibility(
            "gate", "finetune", rinfo1, cfg_lr_diff, pos_m, neg_m, split_f, models
        )
        assert res_lr["compatible"] is False, f"lr 变化必须检测为不兼容: {res_lr}"

        # 4) 切分变化应阻断
        _write_json(split_f, {"version": "v2", "pos_val": ["b.jpg"], "neg_val": ["n1.jpg"]})
        res_split = store.check_resume_compatibility(
            "gate", "finetune", rinfo1, cfg1, pos_m, neg_m, split_f, models
        )
        assert res_split["compatible"] is False, f"切分变化必须检测为不兼容: {res_split}"

        # 恢复切分，测试“样本数相同但清单内容变化”
        _write_json(split_f, {"version": "v1", "pos_val": ["a.jpg"], "neg_val": ["n1.jpg"]})
        _write_json(pos_m, {"a.jpg": {"h": 12}, "b.jpg": {"h": 10}})
        res_data = store.check_resume_compatibility(
            "gate", "finetune", rinfo1, cfg1, pos_m, neg_m, split_f, models
        )
        assert res_data["compatible"] is False, f"样本数相同但内容哈希变化必须检测为不兼容: {res_data}"


def test_ckpt_binding_verifies_actual_file_and_handles_early_stop():
    with tempfile.TemporaryDirectory() as td, ExitStack() as cleanup:
        tmp = Path(td)
        pool = tmp / "pool"
        scan3 = tmp / "scan3"
        models = tmp / "models"
        (pool / "eval").mkdir(parents=True, exist_ok=True)
        models.mkdir(parents=True, exist_ok=True)

        pos_m = tmp / "pos.json"
        neg_m = tmp / "neg.json"
        split_f = tmp / "split.json"
        _write_json(pos_m, {"a.jpg": {"h": 8}})
        _write_json(neg_m, {"n1.jpg": {"hard": False}})
        _write_json(split_f, {"version": "v1", "pos_val": ["a.jpg"], "neg_val": ["n1.jpg"]})

        base_pt = models / "base.pt"
        base_pt.write_bytes(b"BASE_WEIGHT")
        store = es.ExperimentsStore(pool)
        cleanup.callback(store.db.close)
        ctx = {"scan3": scan3, "models": models, "root": tmp}

        with mock.patch.object(studio_api, "POOL", pool):
            for target in ("det", "gate", "attr"):
                cfg = {"base": base_pt.name, "out": f"{target}_out.pt", "epochs": 10, "lr": 1e-4}
                exp1 = store.create_experiment(target, "finetune", cfg, pos_m, neg_m, split_f, models, tmp, f"{target}_1.log")
                ckpt_p = studio_api._actual_ckpt_path(ctx, target, mode="finetune")
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                ckpt_p.write_bytes(f"{target}_CKPT_EXP1".encode("utf-8"))

                # 1) 正常保存断点后绑定，可正确读出 exp1
                ok_bind = studio_api._finalize_ckpt_binding(
                    ctx, target, "finetune", exp1["exp_id"], cfg, pre_ckpt_fp=None, is_resume=False
                )
                assert ok_bind is True
                assert studio_api._read_ckpt_binding(ctx, target, mode="finetune") == exp1["exp_id"]

                # 2) 替换断点文件但保留旁边 JSON：必须拒绝识别为原实验，并阻断续训返回“未知／无法验证”
                ckpt_p.write_bytes(f"{target}_REPLACED_FOREIGN_CKPT".encode("utf-8"))
                assert studio_api._read_ckpt_binding(ctx, target, mode="finetune") == ""
                rc_replaced = store.check_resume_compatibility(
                    target, "finetune",
                    {"available": True, "exp_id": studio_api._read_ckpt_binding(ctx, target, mode="finetune")},
                    cfg, pos_m, neg_m, split_f, models,
                )
                assert rc_replaced["compatible"] is False and rc_replaced["blocking"] is True
                assert rc_replaced["exp_id"] == es.UNVERIFIABLE

                # 3) 刚启动新实验即停止且未生成新断点：不得把旧断点标记为新实验
                exp2 = store.create_experiment(target, "finetune", cfg, pos_m, neg_m, split_f, models, tmp, f"{target}_2.log")
                pre_fp = studio_api._ckpt_file_fingerprint(ckpt_p)
                studio_api._clear_ckpt_binding(ctx, target, mode="finetune")
                bound_early = studio_api._finalize_ckpt_binding(
                    ctx, target, "finetune", exp2["exp_id"], cfg, pre_ckpt_fp=pre_fp, is_resume=False
                )
                assert bound_early is False, f"{target} 未生成新断点时不得把旧断点标为新实验"
                assert studio_api._read_ckpt_binding(ctx, target, mode="finetune") == ""
                rc_early = store.check_resume_compatibility(
                    target, "finetune",
                    {"available": True, "exp_id": studio_api._read_ckpt_binding(ctx, target, mode="finetune")},
                    cfg, pos_m, neg_m, split_f, models,
                )
                assert rc_early["compatible"] is False and rc_early["blocking"] is True
                assert rc_early["exp_id"] == es.UNVERIFIABLE


def test_resume_early_stop_preserves_binding_and_updated_ckpt_rebinds():
    with tempfile.TemporaryDirectory() as td, ExitStack() as cleanup:
        tmp = Path(td)
        pool = tmp / "pool"
        scan3 = tmp / "scan3"
        models = tmp / "models"
        (pool / "eval").mkdir(parents=True, exist_ok=True)
        models.mkdir(parents=True, exist_ok=True)

        pos_m = tmp / "pos.json"
        neg_m = tmp / "neg.json"
        split_f = tmp / "split.json"
        _write_json(pos_m, {"a.jpg": {"h": 8}})
        _write_json(neg_m, {"n1.jpg": {"hard": False}})
        _write_json(split_f, {"version": "v1", "pos_val": ["a.jpg"], "neg_val": ["n1.jpg"]})

        base_pt = models / "base.pt"
        base_pt.write_bytes(b"BASE_WEIGHT")
        store = es.ExperimentsStore(pool)
        cleanup.callback(store.db.close)
        ctx = {"scan3": scan3, "models": models, "root": tmp}

        with mock.patch.object(studio_api, "POOL", pool):
            for target in ("det", "gate", "attr"):
                cfg = {"base": base_pt.name, "out": f"{target}_out.pt", "epochs": 10, "lr": 1e-4}
                exp_orig = store.create_experiment(target, "finetune", cfg, pos_m, neg_m, split_f, models, tmp, f"{target}_orig.log")
                ckpt_p = studio_api._actual_ckpt_path(ctx, target, mode="finetune")
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                ckpt_p.write_bytes(f"{target}_CKPT_ORIG".encode("utf-8"))

                assert studio_api._finalize_ckpt_binding(
                    ctx, target, "finetune", exp_orig["exp_id"], cfg, pre_ckpt_fp=None, is_resume=False
                ) is True
                assert studio_api._read_ckpt_binding(ctx, target, mode="finetune") == exp_orig["exp_id"]

                # 1) 续训立即停止、断点未变：不得改绑为新实验，原有效绑定必须保留
                exp_resume_stop = store.create_experiment(target, "finetune", cfg, pos_m, neg_m, split_f, models, tmp, f"{target}_rs.log")
                pre_fp = studio_api._ckpt_file_fingerprint(ckpt_p)
                bound_same = studio_api._finalize_ckpt_binding(
                    ctx, target, "finetune", exp_resume_stop["exp_id"], cfg, pre_ckpt_fp=pre_fp, is_resume=True
                )
                assert bound_same is False, f"{target} 续训未更新断点时不得改绑为新实验"
                assert studio_api._read_ckpt_binding(ctx, target, mode="finetune") == exp_orig["exp_id"]

                # 2) 原绑定缺失或无法验证时，续训立即停止、断点未变：必须保持“未知／无法验证”状态
                studio_api._clear_ckpt_binding(ctx, target, mode="finetune")
                exp_resume_unverified = store.create_experiment(target, "finetune", cfg, pos_m, neg_m, split_f, models, tmp, f"{target}_ru.log")
                bound_unverified = studio_api._finalize_ckpt_binding(
                    ctx, target, "finetune", exp_resume_unverified["exp_id"], cfg, pre_ckpt_fp=pre_fp, is_resume=True
                )
                assert bound_unverified is False
                assert studio_api._read_ckpt_binding(ctx, target, mode="finetune") == ""
                rc_unverified = store.check_resume_compatibility(
                    target, "finetune",
                    {"available": True, "exp_id": studio_api._read_ckpt_binding(ctx, target, mode="finetune")},
                    cfg, pos_m, neg_m, split_f, models,
                )
                assert rc_unverified["compatible"] is False and rc_unverified["blocking"] is True
                assert rc_unverified["exp_id"] == es.UNVERIFIABLE

                # 3) 续训确实更新了断点：新实验绑定生效
                exp_resume_ok = store.create_experiment(target, "finetune", cfg, pos_m, neg_m, split_f, models, tmp, f"{target}_rok.log")
                ckpt_p.write_bytes(f"{target}_CKPT_UPDATED_BY_RESUME".encode("utf-8"))
                bound_updated = studio_api._finalize_ckpt_binding(
                    ctx, target, "finetune", exp_resume_ok["exp_id"], cfg, pre_ckpt_fp=pre_fp, is_resume=True
                )
                assert bound_updated is True, f"{target} 续训更新断点后应写入新实验绑定"
                assert studio_api._read_ckpt_binding(ctx, target, mode="finetune") == exp_resume_ok["exp_id"]


def test_code_version_without_git_command():
    with tempfile.TemporaryDirectory() as td, mock.patch.object(
        es.subprocess, "run", side_effect=FileNotFoundError
    ):
        root = Path(td)
        assert es.detect_code_version(root)["commit"] == es.UNKNOWN
        git_dir = root / ".git"
        branch = git_dir / "refs" / "heads" / "main"
        branch.parent.mkdir(parents=True)
        (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="ascii")
        assert es.detect_code_version(root)["commit"] == es.UNKNOWN
        sha = "abcdef0123456789" * 2 + "abcdef01"
        branch.write_text(sha + "\n", encoding="ascii")
        assert es.detect_code_version(root) == {"commit": sha[:12], "dirty": None}
        branch.unlink()
        (git_dir / "packed-refs").write_text(f"{sha} refs/heads/main\n", encoding="ascii")
        assert es.detect_code_version(root)["commit"] == sha[:12]

        worktree = root / "worktree"
        worktree.mkdir()
        metadata = git_dir / "worktrees" / "worktree"
        metadata.mkdir(parents=True)
        (worktree / ".git").write_text(f"gitdir: {metadata.as_posix()}\n", encoding="utf-8")
        (metadata / "commondir").write_text("../..\n", encoding="ascii")
        (metadata / "HEAD").write_text("ref: refs/heads/main\n", encoding="ascii")
        assert es.detect_code_version(worktree)["commit"] == sha[:12]
        (metadata / "HEAD").write_text(sha + "\n", encoding="ascii")
        assert es.detect_code_version(worktree)["commit"] == sha[:12]


def test_experiment_list_reads_gate_result_from_stored_report():
    with tempfile.TemporaryDirectory() as td, closing(es.StateDB(Path(td) / "test.db")) as db:
        store = es.ExperimentsStore(Path(td), db=db)
        cases = [
            ({"validated": True}, True),
            ({"validated": False, "passed": True}, False),
            ({"passed": True}, True),
            ({"passed": False}, False),
            ({"validated": "unknown"}, None),
            (None, None),
        ]
        for idx, (report, _) in enumerate(cases):
            db.upsert_experiment(store.pool_key, {"exp_id": str(idx), "eval_report": report})
        listed = {row["exp_id"]: row["passed"] for row in store.list_experiments()}
        for idx, (_, expected) in enumerate(cases):
            assert listed[str(idx)] is expected


def main():
    tests = [
        test_release_verification_and_legacy_report_display,
        test_resume_explicit_binding_and_hyperparam_data_checks,
        test_ckpt_binding_verifies_actual_file_and_handles_early_stop,
        test_resume_early_stop_preserves_binding_and_updated_ckpt_rebinds,
        test_code_version_without_git_command,
        test_experiment_list_reads_gate_result_from_stored_report,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nBatch 3 ALL PASSED ({len(tests)}/{len(tests)})")


if __name__ == "__main__":
    main()
