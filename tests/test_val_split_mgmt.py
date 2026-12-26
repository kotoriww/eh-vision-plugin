"""验证集管理与导航归拢自动化验证脚本（仅在临时目录/Mock运行，不触碰真实样本、验证集、权重或服务）。"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCAN3 = ROOT / "训练工作区" / "scan3"
WEBAPP = ROOT / "webapp"
for p in (str(ROOT), str(WEBAPP), str(SCAN3)):
    if p not in sys.path:
        sys.path.insert(0, p)

import health_api  # noqa: E402
import studio_api  # noqa: E402


def _make_img(path: Path, color=(120, 140, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="JPEG")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_temp_env(tmp: Path, n_pos: int = 20, n_neg: int = 20):
    pos_root = tmp / "pos"
    neg_root = tmp / "neg"
    split_file = tmp / "splits" / "flagship_split.json"

    pos_manifest = {}
    for i in range(1, n_pos + 1):
        rel = f"dir_a/pos_{i:03d}.jpg"
        _make_img(pos_root / rel, color=(i * 7 % 255, 100, 150))
        pos_manifest[rel] = {
            "h": 2, "t": 0, "base": 1, "fish": 0, "g": 0,
            "boxes": [[2, 2, 28, 28]], "box_refined": True, "hard_example": False,
        }
    _write_json(pos_root / "tags.json", pos_manifest)

    neg_manifest = {}
    for i in range(1, n_neg + 1):
        rel = f"dir_b/neg_{i:03d}.jpg"
        _make_img(neg_root / rel, color=(150, i * 9 % 255, 80))
        neg_manifest[rel] = {
            "reason": "无鞋", "boxes": [], "hard_example": False,
        }
    _write_json(neg_root / "tags.json", neg_manifest)

    init_split = {
        "seed": 31,
        "val_ratio": 0.2,
        "version": 2,
        "updated_at": "2026-12-24 10:00:00",
        "pos_val": [
            "dir_a/pos_001.jpg",
            "dir_a/pos_002.jpg",
            "dir_a/pos_deleted_1.jpg",
            "dir_a/pos_deleted_2.jpg",
        ],
        "neg_val": [
            "dir_b/neg_001.jpg",
            "dir_b/neg_002.jpg",
            "dir_b/neg_deleted_1.jpg",
        ],
        "pos_total": n_pos,
        "neg_total": n_neg,
        "pos_seen": sorted(pos_manifest.keys()),
        "neg_seen": sorted(neg_manifest.keys()),
        "history": [
            {
                "version": 2,
                "at": "2026-12-24 10:00:00",
                "reason": "init_mock",
                "pos_val": 4,
                "neg_val": 3,
            }
        ],
    }
    _write_json(split_file, init_split)
    return pos_root, neg_root, split_file, pos_manifest, neg_manifest


def _make_client(pos_root: Path, neg_root: Path, split_file: Path, training_flag: list[bool]):
    app = FastAPI()
    logs = []
    ctx = {
        "pos_root": lambda: pos_root,
        "neg_root": lambda: neg_root,
        "models": split_file.parent / "models",
        "reload_pipe": lambda: None,
        "add_log": lambda *a, **kw: logs.append((a, kw)),
    }
    # 仅注册验证集管理路由，避免触发真实环境副作用
    with mock.patch.object(studio_api, "SPLIT_FILE", split_file), \
         mock.patch.object(studio_api, "_POS_ROOT_FN", lambda: pos_root), \
         mock.patch.object(studio_api, "_NEG_ROOT_FN", lambda: neg_root), \
         mock.patch.object(studio_api, "training_active", lambda: training_flag[0]):

        @app.get("/api/studio/split/status")
        def _status():
            return {"ok": True, "split": studio_api._split_info(), "training_active": studio_api.training_active()}

        @app.post("/api/studio/split/preview")
        def _preview(req: dict):
            return studio_api._plan_split_operation(
                action=req["action"],
                scope=req.get("scope", "both"),
                val_ratio=req.get("val_ratio"),
                seed=req.get("seed"),
            )

        @app.post("/api/studio/split/apply")
        def _apply(req: dict):
            if studio_api.training_active():
                from fastapi import HTTPException
                raise HTTPException(status_code=409, detail="训练进行中，不能变更验证集切分")
            return studio_api._apply_split_operation(
                action=req["action"],
                scope=req.get("scope", "both"),
                val_ratio=req.get("val_ratio"),
                seed=req.get("seed"),
                reason=f"manual:{req['action']}",
                add_log=ctx["add_log"],
                expected_digest=req.get("plan_digest"),
            )

        return TestClient(app), logs


def test_navigation_and_health_linkage_markup():
    html = (WEBAPP / "static" / "index.html").read_text(encoding="utf-8")
    health_js = (WEBAPP / "static" / "health.js").read_text(encoding="utf-8")
    studio_js = (WEBAPP / "static" / "studio.js").read_text(encoding="utf-8")

    # 1) 顶部保留同级导航与单一全局任务中心，移除顶部复核队列
    header_m = re.search(r"<header class=\"topbar\">.*?</header>", html, re.S)
    assert header_m, "未找到 topbar"
    header = header_m.group(0)
    for token in ("navTagBtn", "navSamplesBtn", "navLogsBtn", "taskCenterBtn", "trainBtn"):
        assert token in header, f"topbar 缺少 {token}"
    assert "reviewQueueBtn" not in header, "复核队列应移出 topbar 并归拢到样本管理"

    # 2) 样本管理集中健康检查、回收站、复核队列
    samples_m = re.search(r"<section id=\"samplesPage\".*?</section>", html, re.S)
    assert samples_m, "未找到 samplesPage"
    samples_sec = samples_m.group(0)
    for token in ("samplesHealthBtn", "samplesTrashBtn", "reviewQueueBtn"):
        assert token in samples_sec, f"samplesPage 缺少 {token}"

    # 3) 训练控制台集中实验追溯、模型发布、验证集管理
    train_m = re.search(r"<div id=\"trainModal\".*?<section id=\"logsPage\"", html, re.S)
    assert train_m, "未找到 trainModal"
    train_sec = train_m.group(0)
    for token in ("trainExpTabBtn", "trainRelTabBtn", "trainValJumpBtn", "trainValMgmt"):
        assert token in train_sec, f"trainModal 缺少 {token}"
    assert 'id="valSplitPreviewModal"' in html, "缺少验证集变更预览弹窗"

    # 4) 健康检查保持只读，且验证集缺失条目具备去验证集管理联动
    assert "/api/studio/split/apply" not in health_js, "health.js 不得调用写接口"
    assert "hc-go-val-mgmt" in health_js and "ehOpenValSplitManager" in health_js
    assert "window.ehOpenValSplitManager" in studio_js
    for act in ("fill_missing", "rebuild_pos", "rebuild_neg", "rebuild_all"):
        assert act in studio_js, f"studio.js 缺少操作 {act}"


def test_preview_cancel_fill_missing_rebuild_and_history():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pos_root, neg_root, split_file, pos_m, neg_m = _build_temp_env(tmp, n_pos=20, n_neg=20)
        training_flag = [False]

        with mock.patch.object(studio_api, "SPLIT_FILE", split_file), \
             mock.patch.object(studio_api, "_POS_ROOT_FN", lambda: pos_root), \
             mock.patch.object(studio_api, "_NEG_ROOT_FN", lambda: neg_root), \
             mock.patch.object(studio_api, "training_active", lambda: training_flag[0]):

            client, logs = _make_client(pos_root, neg_root, split_file, training_flag)

            # 1) 状态读取：正确统计版本、正负验证数与失效引用数
            st = client.get("/api/studio/split/status").json()
            assert st["ok"] is True
            sp = st["split"]
            assert sp["version"] == 2
            assert sp["pos_val_count"] == 4 and sp["pos_missing_count"] == 2
            assert sp["neg_val_count"] == 3 and sp["neg_missing_count"] == 1
            assert sp["missing_total"] == 3

            # 2) 健康检查只读发现 val_missing_entry，且不改动切分文件
            before_bytes = split_file.read_bytes()
            hc_before = health_api.run_health_check(
                pos_root=pos_root, neg_root=neg_root, split_file=split_file, content_mode="tiered",
            )
            missing_issues = [i for i in hc_before["issues"] if i["issue_type"] == "val_missing_entry"]
            assert len(missing_issues) == 3
            assert {i["detail"]["split_kind"] for i in missing_issues} == {"pos", "neg"}
            assert split_file.read_bytes() == before_bytes, "健康检查不得修改切分文件"

            # 3) 补齐缺失条目预览 + 取消预览（不调用 apply）：磁盘零改动
            prev = client.post("/api/studio/split/preview", json={"action": "fill_missing", "scope": "both"}).json()
            assert prev["ok"] is True
            assert prev["current_version"] == 2 and prev["next_version"] == 3
            assert prev["pos"]["removed_count"] == 2 and prev["pos"]["kept_count"] == 2 and prev["pos"]["added_count"] == 2
            assert prev["neg"]["removed_count"] == 1 and prev["neg"]["kept_count"] == 2 and prev["neg"]["added_count"] == 1
            assert prev["pos"]["shortfall"] == 0 and prev["neg"]["shortfall"] == 0
            assert prev["excluded_from_train"] is True
            assert split_file.read_bytes() == before_bytes, "预览/取消不得修改原切分文件"
            assert list(split_file.parent.glob("*.bak.json")) == [], "预览/取消不得产生备份文件"

            # 4) 确认补齐缺失条目：保留旧切分并生成 v3，且自动排除出训练集
            res_fill = client.post(
                "/api/studio/split/apply",
                json={"action": "fill_missing", "scope": "both", "plan_digest": prev["plan_digest"]},
            ).json()
            assert res_fill["ok"] is True and res_fill["version"] == 3
            assert res_fill["backup"] and (split_file.parent / res_fill["backup"]).read_bytes() == before_bytes
            v3 = json.loads(split_file.read_text(encoding="utf-8"))
            assert v3["version"] == 3
            assert len(v3["pos_val"]) == 4 and len(v3["neg_val"]) == 3
            assert "dir_a/pos_deleted_1.jpg" not in v3["pos_val"]
            assert "dir_b/neg_deleted_1.jpg" not in v3["neg_val"]
            assert set(v3["pos_val"]).issubset(set(pos_m.keys()))
            assert set(v3["neg_val"]).issubset(set(neg_m.keys()))
            # 训练集排除验证
            train_pos = set(pos_m.keys()) - set(v3["pos_val"])
            train_neg = set(neg_m.keys()) - set(v3["neg_val"])
            assert train_pos.isdisjoint(v3["pos_val"]) and len(train_pos) == 16
            assert train_neg.isdisjoint(v3["neg_val"]) and len(train_neg) == 17
            # 健康检查复检：缺失条目清零且无路径重叠
            hc_after = health_api.run_health_check(
                pos_root=pos_root, neg_root=neg_root, split_file=split_file, content_mode="tiered",
            )
            assert [i for i in hc_after["issues"] if i["issue_type"] in ("val_missing_entry", "val_path_overlap")] == []

            # 5) 重建正样本验证集（neg_val 保持不变）
            prev_rp = client.post("/api/studio/split/preview", json={"action": "rebuild_pos"}).json()
            assert prev_rp["pos"]["active"] is True and prev_rp["neg"]["active"] is False
            res_rp = client.post(
                "/api/studio/split/apply",
                json={"action": "rebuild_pos", "plan_digest": prev_rp["plan_digest"]},
            ).json()
            assert res_rp["version"] == 4
            v4 = json.loads(split_file.read_text(encoding="utf-8"))
            assert v4["neg_val"] == v3["neg_val"], "重建正样本验证集不得改动负样本验证集"
            assert len(v4["pos_val"]) == 4  # 20 * 0.2 = 4

            # 6) 重建负样本验证集（pos_val 保持不变）
            prev_rn = client.post("/api/studio/split/preview", json={"action": "rebuild_neg"}).json()
            assert prev_rn["pos"]["active"] is False and prev_rn["neg"]["active"] is True
            res_rn = client.post(
                "/api/studio/split/apply",
                json={"action": "rebuild_neg", "plan_digest": prev_rn["plan_digest"]},
            ).json()
            assert res_rn["version"] == 5
            v5 = json.loads(split_file.read_text(encoding="utf-8"))
            assert v5["pos_val"] == v4["pos_val"], "重建负样本验证集不得改动正样本验证集"
            assert len(v5["neg_val"]) == 4  # 20 * 0.2 = 4

            # 7) 全量重建验证集（正负均重建）
            prev_ra = client.post("/api/studio/split/preview", json={"action": "rebuild_all"}).json()
            res_ra = client.post(
                "/api/studio/split/apply",
                json={"action": "rebuild_all", "plan_digest": prev_ra["plan_digest"]},
            ).json()
            assert res_ra["version"] == 6
            v6 = json.loads(split_file.read_text(encoding="utf-8"))
            assert len(v6["pos_val"]) == 4 and len(v6["neg_val"]) == 4

            # 8) 切分版本记录与旧备份完整性检查
            backups = sorted(p.name for p in split_file.parent.glob("*.bak.json"))
            assert len(backups) == 4, f"应保留 4 份历史备份，实际 {backups}"
            hist_vers = [h["version"] for h in v6["history"]]
            assert hist_vers == [2, 3, 4, 5, 6], f"历史版本记录异常: {hist_vers}"
            assert [h.get("action") for h in v6["history"][1:]] == [
                "fill_missing", "rebuild_pos", "rebuild_neg", "rebuild_all",
            ]
            assert len(logs) == 4

            # 9) 训练中保护：返回 409 且不改动切分文件
            training_flag[0] = True
            v6_bytes = split_file.read_bytes()
            r_blk = client.post("/api/studio/split/apply", json={"action": "rebuild_all"})
            assert r_blk.status_code == 409
            assert split_file.read_bytes() == v6_bytes


def test_fill_missing_shortfall_warning():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 仅 3 张有效正样本，但旧验证集有 1 张有效 + 4 张失效 => 剩余候选池仅 2 张，缺口 2 张
        pos_root, neg_root, split_file, _, _ = _build_temp_env(tmp, n_pos=3, n_neg=3)
        _write_json(split_file, {
            "seed": 31,
            "val_ratio": 0.2,
            "version": 1,
            "pos_val": [
                "dir_a/pos_001.jpg",
                "dir_a/missing_1.jpg",
                "dir_a/missing_2.jpg",
                "dir_a/missing_3.jpg",
                "dir_a/missing_4.jpg",
            ],
            "neg_val": ["dir_b/neg_001.jpg"],
            "pos_total": 3,
            "neg_total": 3,
            "history": [],
        })
        with mock.patch.object(studio_api, "SPLIT_FILE", split_file), \
             mock.patch.object(studio_api, "_POS_ROOT_FN", lambda: pos_root), \
             mock.patch.object(studio_api, "_NEG_ROOT_FN", lambda: neg_root), \
             mock.patch.object(studio_api, "training_active", lambda: False):
            plan = studio_api._plan_split_operation("fill_missing", scope="both")
            assert plan["pos"]["removed_count"] == 4
            assert plan["pos"]["kept_count"] == 1
            assert plan["pos"]["added_count"] == 2
            assert plan["pos"]["shortfall"] == 2
            assert len(plan["shortfalls"]) == 1 and "缺口 2 条" in plan["shortfalls"][0]


def test_apply_rejects_missing_or_stale_preview_digest():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pos_root, neg_root, split_file, pos_m, _ = _build_temp_env(tmp, n_pos=10, n_neg=10)
        _write_json(split_file, {
            "seed": 31,
            "val_ratio": 0.2,
            "version": 2,
            "pos_val": ["dir_a/pos_001.jpg", "dir_a/pos_002.jpg", "dir_a/pos_deleted_1.jpg"],
            "neg_val": ["dir_b/neg_001.jpg"],
            "pos_total": 10,
            "neg_total": 10,
            "history": [],
        })
        training_flag = [False]
        with mock.patch.object(studio_api, "SPLIT_FILE", split_file), \
             mock.patch.object(studio_api, "_POS_ROOT_FN", lambda: pos_root), \
             mock.patch.object(studio_api, "_NEG_ROOT_FN", lambda: neg_root), \
             mock.patch.object(studio_api, "training_active", lambda: training_flag[0]):
            client, _ = _make_client(pos_root, neg_root, split_file, training_flag)
            before_bytes = split_file.read_bytes()

            # 1) 预览显示正库移除 1 条
            prev1 = client.post("/api/studio/split/preview", json={"action": "fill_missing", "scope": "pos"}).json()
            assert prev1["pos"]["removed_count"] == 1
            assert prev1["plan_digest"]

            # 2) 缺少 plan_digest 直接保存必须拒绝
            r_no_digest = client.post("/api/studio/split/apply", json={"action": "fill_missing", "scope": "pos"})
            assert r_no_digest.status_code == 400
            assert split_file.read_bytes() == before_bytes

            # 3) 确认前样本库再删除 1 条仍在验证集里的样本（变为需移除 2 条）
            pos_m.pop("dir_a/pos_002.jpg")
            (pos_root / "dir_a/pos_002.jpg").unlink()
            _write_json(pos_root / "tags.json", pos_m)

            # 用旧预览摘要保存必须返回 409，且不改写切分文件、不产生备份
            r_stale = client.post(
                "/api/studio/split/apply",
                json={"action": "fill_missing", "scope": "pos", "plan_digest": prev1["plan_digest"]},
            )
            assert r_stale.status_code == 409
            assert "重新预览" in str(r_stale.json().get("detail") or "")
            assert split_file.read_bytes() == before_bytes
            assert list(split_file.parent.glob("*.bak.json")) == []

            # 4) 重新预览拿到移除 2 条的新摘要后再确认，保存成功
            prev2 = client.post("/api/studio/split/preview", json={"action": "fill_missing", "scope": "pos"}).json()
            assert prev2["pos"]["removed_count"] == 2
            assert prev2["plan_digest"] != prev1["plan_digest"]
            r_ok = client.post(
                "/api/studio/split/apply",
                json={"action": "fill_missing", "scope": "pos", "plan_digest": prev2["plan_digest"]},
            )
            assert r_ok.status_code == 200
            body = r_ok.json()
            assert body["ok"] is True and body["removed_pos"] == 2 and body["version"] == 3


def main():
    tests = [
        test_navigation_and_health_linkage_markup,
        test_preview_cancel_fill_missing_rebuild_and_history,
        test_fill_missing_shortfall_warning,
        test_apply_rejects_missing_or_stale_preview_digest,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nVal Split Mgmt ALL PASSED ({len(tests)}/{len(tests)})")


if __name__ == "__main__":
    main()
