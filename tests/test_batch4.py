"""第四批自动化验证脚本（仅在内存/临时状态运行，不触碰任何真实样本、日志或权重，不启动真实训练）。"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from webapp import tasks_api  # noqa: E402


def test_tasks_cancel_forwards_task_id_and_rejects_stale_id():
    app = FastAPI()
    state = {
        "train": {"active_id": "train_new_002", "cancelled": False},
        "health": {"active_id": "health_new_002", "cancelled": False},
        "scan": {"active_id": "scan_new_002", "cancelled": False},
    }
    lock = threading.Lock()

    def _make_cancel(kind: str):
        def _cancel(task_id: str):
            with lock:
                cur = state[kind]["active_id"]
                if task_id != cur:
                    raise HTTPException(status_code=409, detail=f"{kind} 任务已切换: {task_id} != {cur}")
                state[kind]["cancelled"] = True
                return {"ok": True, "task_id": cur, "status": "cancelled"}
        return _cancel

    tasks_api.register_tasks(app, {
        "get_scan_snapshot": lambda: {
            "id": state["scan"]["active_id"],
            "status": "running",
            "mode": "dir",
            "path": "C:/demo",
            "hid": "",
            "retry_params": {"mode": "dir", "path": "C:/demo", "hid": ""},
        },
        "cancel_scan": _make_cancel("scan"),
        "get_train_snapshot": lambda: {
            "task_id": state["train"]["active_id"],
            "status": "running",
            "target": "gate",
            "mode": "finetune",
            "retry_params": {
                "target": "gate",
                "mode": "finetune",
                "epochs": 20,
                "close_mosaic_pct": 0.2,
                "lr": 0.0001,
                "resume": False,
            },
        },
        "cancel_train": _make_cancel("train"),
        "get_health_snapshot": lambda: {
            "job_id": state["health"]["active_id"],
            "status": "running",
            "content_mode": "full",
            "retry_params": {"content_mode": "full"},
        },
        "cancel_health": _make_cancel("health"),
        "get_dup_snapshot": lambda: {
            "status": "done",
            "retry_params": {},
        },
        "iter_items": lambda: [],
    })

    client = TestClient(app)

    # 1) 旧 task_id 取消请求均应返回 409，且不触碰当前活跃任务
    for kind in ("train", "health", "scan"):
        r_old = client.post(f"/api/tasks/{kind}/{kind}_old_001/cancel")
        assert r_old.status_code == 409, f"{kind} 旧 ID 应返回 409，实际 {r_old.status_code}: {r_old.text}"
        assert state[kind]["cancelled"] is False, f"{kind} 新任务不得被旧 ID 误停"

    # 2) 当前活跃 task_id 取消请求应返回 200 并成功置取消态
    for kind in ("train", "health", "scan"):
        cur_id = state[kind]["active_id"]
        r_cur = client.post(f"/api/tasks/{kind}/{cur_id}/cancel")
        assert r_cur.status_code == 200, f"{kind} 当前 ID 应返回 200，实际 {r_cur.status_code}: {r_cur.text}"
        assert state[kind]["cancelled"] is True

    # 3) /api/tasks 列表应透出各类任务的 retry_params
    r_list = client.get("/api/tasks")
    assert r_list.status_code == 200, r_list.text
    by_kind = {it["kind"]: it for it in r_list.json()["items"]}
    assert by_kind["train"]["retry_params"]["lr"] == 0.0001
    assert by_kind["health"]["retry_params"]["content_mode"] == "full"
    assert by_kind["scan"]["retry_params"]["mode"] == "dir"
    assert by_kind["dup"]["retry_params"] == {}


def main():
    tests = [
        test_tasks_cancel_forwards_task_id_and_rejects_stale_id,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nBatch 4 ALL PASSED ({len(tests)}/{len(tests)})")


if __name__ == "__main__":
    main()
