# -*- coding: utf-8 -*-
"""Data Studio 后端：增量数据入库、训练触发、日志与热更新。

由 app.py 通过 register_studio(app, ctx) 注册：
- GET  /studio
- POST /api/studio/upload
- GET  /api/studio/scan_items
- GET  /api/studio/scan_info/{iid}
- POST /api/studio/save
- GET  /api/studio/status
- POST /api/studio/train
- POST /api/studio/hot_update
"""
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel

import classify_to_train1 as ct
import pos_manifest as pm
from cache_maintenance import DAY, atomic_cache_write, mark_cache_used, prune_cache
from project_paths import LEGACY_WORK
from experiments_store import (
    ExperimentsStore,
    UNKNOWN,
    UNVERIFIABLE,
    check_model_compatibility,
    file_sha256,
    format_eval_report,
)

POOL = ct.WORK / "studio_output"
SUBS = ("models", "eval", "logs", "experiments")
for _s in SUBS:
    (POOL / _s).mkdir(parents=True, exist_ok=True)

EXP_STORE = ExperimentsStore(POOL)
_STUDIO_HOOKS = {}
_STATE_DB = None
_READ_POS_FN = None
_READ_NEG_FN = None
_EXPORT_POS_FN = None
_EXPORT_NEG_FN = None

POS_ROOT = ct.ROOT / "正样本"
NEG_ROOT = ct.ROOT / "负样本"
POS_MANIFEST = POS_ROOT / "tags.json"
NEG_MANIFEST = NEG_ROOT / "tags.json"
_POS_ROOT_FN = lambda: POS_ROOT
_NEG_ROOT_FN = lambda: NEG_ROOT


def _export_training_snapshots():
    """训练启动前自动将 SQLite 样本清单导出为只读 tags.json 快照供训练脚本读取。"""
    if callable(_EXPORT_POS_FN):
        _EXPORT_POS_FN()
    if callable(_EXPORT_NEG_FN):
        _EXPORT_NEG_FN()


def _pos_root() -> Path:
    return Path(_POS_ROOT_FN())


def _neg_root() -> Path:
    return Path(_NEG_ROOT_FN())


def _pos_manifest() -> Path:
    return _pos_root() / "tags.json"


def _neg_manifest() -> Path:
    return _neg_root() / "tags.json"


SPLIT_FILE = ct.WORK / "studio_cache" / "flagship" / "flagship_split.json"
SPLIT_UPDATE_THRESHOLD = 500
SPLIT_LOCK = threading.Lock()
MANIFEST_LOCK = threading.Lock()
E2E_IMG = (POS_ROOT / "首版模型精修图"
           / "首版模型精修图_[Leghacker] 美腿骇客 新图No.011_0015.jpg")

TARGETS = {
    "gate": {"script": "flagship_finetune_gate.py", "epochs": 10,
             "name": "门控", "arch": "ResNet-50",
             "base": "ns_cnn_v14_unverified.pt"},
    "attr": {"script": "flagship_finetune_attr.py", "epochs": 12,
             "extra": ["--soft-h"], "name": "属性", "arch": "ConvNeXt-Base",
             "base": "attr_cnn_v14_unverified.pt"},
    "det": {"script": "flagship_finetune_det.py", "epochs": 12,
            "name": "检测器", "arch": "YOLO11-L",
            "base": "shoe_det_v4.pt"},
}
DEFAULT_ACTIVE = {"det": "shoe_det_v5_unverified.pt",
                  "gate": "ns_cnn_v14_unverified.pt",
                  "attr": "attr_cnn_v14_ft12_unverified.pt"}

TRAIN = {
    "active": False, "target": "", "mode": "finetune",
    "started": 0.0, "finished": 0.0,
    "log": "", "eval": None, "error": "", "proc": None,
    "base": "", "compare": "", "out": "", "cancelled": False,
    "epochs": 0, "close_mosaic": 0, "close_mosaic_pct": 15.0,
    "queue": [], "queue_idx": 0, "queue_results": [],
}

# 终端（非 Web）启动的训练：进程 PID 判活为主，日志心跳 + 完成标记为辅
EXT = {"active": False, "target": "", "log": "", "started": 0.0,
       "finished": 0.0, "eval": None, "seen": False,
       "pid": 0, "stale": False, "mode": "finetune"}
IGNORED_EXT_LOGS = set()
EXT_FRESH_SEC = 300.0
EXT_STALE_SEC = 1800.0  # 无法确认进程退出时，超过 5 分钟标为疑似卡住，30 分钟内保持占用
_PROC_CACHE = {"ts": 0.0, "ok": False, "procs": []}
_PROC_CACHE_TTL = 5.0
DONE_MARKS = ("FINETUNE_RESULT", "FINETUNE_SAVE")
TRAIN_LOCK = threading.Lock()
TRAIN_EVENT = threading.Event()
TRAIN_EVENT.set()
SAVE_LOCK = threading.Lock()


def _active_names(ctx):
    act = dict(DEFAULT_ACTIVE)
    try:
        data = json.loads((ctx["models"] / "active_models.json").read_text(
            encoding="utf-8"))
        for k in act:
            v = data.get(k)
            if isinstance(v, str) and v and (ctx["models"] / v).exists():
                act[k] = v
    except Exception:
        pass
    for k in list(act):
        if not (ctx["models"] / act[k]).is_file():
            act[k] = ""
    return act


def _next_version_name(models_dir, base_name):
    """按 vN 自增生成下一个权重名，去掉 _unverified/_ftN 等后缀，避开已存在文件。"""
    stem = Path(str(base_name or "")).stem
    if not stem:
        return ""
    m = re.match(r"^(.+?)_v(\d+)(?:_.*)?$", stem)
    if m:
        prefix, n = m.group(1), int(m.group(2)) + 1
    else:
        prefix, n = stem, 2
    while (models_dir / f"{prefix}_v{n}.pt").exists():
        n += 1
    return f"{prefix}_v{n}.pt"


RETRAIN_EPOCHS = {"det": 100, "gate": 30, "attr": 45}
CLOSE_MOSAIC_PCT_DEFAULT = 15.0


def _clamp_cm_pct(pct):
    if pct is None:
        return CLOSE_MOSAIC_PCT_DEFAULT
    return max(0.0, min(50.0, float(pct)))


def _det_close_mosaic(epochs, pct=CLOSE_MOSAIC_PCT_DEFAULT):
    """按指定退火百分比（默认 15%）自动计算关闭 Mosaic 的退火轮次。"""
    ep = max(1, int(epochs))
    p = _clamp_cm_pct(pct)
    if ep <= 1 or p <= 0:
        return 0
    return max(1, min(ep - 1, int(ep * (p / 100.0) + 0.5)))


def _set_cli_arg(extra, flag, value):
    """更新或追加命令行参数 flag value。"""
    out = list(extra or [])
    val = str(value)
    for i in range(len(out) - 1):
        if out[i] == flag:
            out[i + 1] = val
            return out
    out.extend([flag, val])
    return out


def _cfg_label(cfg):
    out = Path(cfg.get("out") or "").stem
    cm = int(cfg.get("close_mosaic") or 0)
    pct = cfg.get("close_mosaic_pct")
    if cm > 0:
        cm_txt = f"/退火{cm}轮({float(pct):g}%)" if pct is not None else f"/退火{cm}轮"
    else:
        cm_txt = ""
    if cfg.get("mode") == "retrain":
        cmp_name = cfg.get("compare") or cfg.get("base") or "当前线上权重"
        src = "ImageNet 从头" if cfg.get("from_imagenet") else (cfg.get("base") or "当前权重")
        return (f"{cfg.get('name', '')} {out} 全量重训"
                f"（{cfg.get('arch', '')} · {src} · 门禁基准 {cmp_name}"
                f" · {cfg.get('epochs')}轮{cm_txt}）").strip()
    return (f"{cfg.get('name', '')} {out} 增量"
            f"（{cfg.get('arch', '')} · {cfg.get('base') or '当前权重'} 起点"
            f" · {cfg.get('epochs')}轮{cm_txt} · workers={cfg.get('workers', 0)}）").strip()


def _train_cfg(ctx, target, mode="finetune", epochs=None, close_mosaic_pct=None, lr=None):
    """构造训练配置：finetune 为增量微调，retrain 与控制台 run_full_v15 参数一致且门禁以线上权重为基准。"""
    cfg = dict(TARGETS[target])
    cfg["mode"] = mode
    cfg["workers"] = 2
    cfg["extra"] = list(cfg.get("extra") or [])
    act = _active_names(ctx)
    online = act.get(target) or cfg.get("base") or ""
    out = _next_version_name(ctx["models"], online) if online else ""
    det_online = act.get("det") or ""

    if mode == "retrain":
        if target == "det":
            cfg["base"] = "yolo11l.pt"
            cfg["compare"] = online
            cfg["out"] = out
            cfg["epochs"] = RETRAIN_EPOCHS["det"]
            cfg["workers"] = 2
            extra = [
                "--batch", "2", "--nbs", "8", "--imgsz", "1280",
                "--lr", "0.001", "--old-hard-copies", "1.5",
                "--neg-ratio", "0.22", "--min-recall", "0.86",
                "--patience", "20", "--close-mosaic", "15",
                "--full-mode", "--strict",
            ]
            if online:
                extra = ["--compare-to", str(ctx["models"] / online), *extra]
            cfg["extra"] = extra
        elif target == "gate":
            cfg["base"] = online
            cfg["compare"] = online
            cfg["out"] = out
            cfg["epochs"] = RETRAIN_EPOCHS["gate"]
            cfg["workers"] = 2
            cfg["from_imagenet"] = True
            extra = [
                "--lr", "0.0001", "--batch", "64",
                "--from-imagenet",
                "--min-balanced-acc", "0.0",
                "--min-pos-recall", "0.99",
                "--thr-min-recall", "0.99",
            ]
            if det_online:
                det_path = str(ctx["models"] / det_online)
                extra += ["--det", det_path, "--e2e-det", det_path]
            if E2E_IMG.exists():
                extra += ["--e2e-image", str(E2E_IMG)]
            cfg["extra"] = extra
        elif target == "attr":
            cfg["base"] = online
            cfg["compare"] = online
            cfg["out"] = out
            cfg["epochs"] = RETRAIN_EPOCHS["attr"]
            cfg["workers"] = 2
            cfg["from_imagenet"] = True
            extra = [
                "--lr", "0.0001", "--warmup", "3", "--min-lr", "0.000001",
                "--batch", "8", "--accum", "2", "--hard-weight", "2.0",
                "--soft-h", "--full-mode", "--acc-tol", "0.0",
                "--head-tol", "0.0", "--from-imagenet",
            ]
            if online:
                extra = ["--compare-to", str(ctx["models"] / online), *extra]
            cfg["extra"] = extra
    else:
        cfg["base"] = online
        cfg["compare"] = online
        cfg["out"] = out
        if target == "gate" and det_online:
            det_path = str(ctx["models"] / det_online)
            cfg["extra"] = [*cfg["extra"], "--det", det_path, "--e2e-det", det_path]

    if epochs is not None:
        ep = max(1, min(500, int(epochs)))
        cfg["epochs"] = ep
    if target == "det":
        pct = _clamp_cm_pct(close_mosaic_pct)
        cm = _det_close_mosaic(cfg["epochs"], pct)
        cfg["close_mosaic_pct"] = pct
        cfg["close_mosaic"] = cm
        cfg["extra"] = _set_cli_arg(cfg["extra"], "--close-mosaic", cm)
    else:
        cfg["close_mosaic_pct"] = 0.0
        cfg["close_mosaic"] = 0
    if lr is not None:
        lr_val = float(lr)
        cfg["lr"] = lr_val
        cfg["extra"] = _set_cli_arg(cfg["extra"], "--lr", f"{lr_val:g}")

    cfg["label"] = _cfg_label(cfg)
    return cfg


def _planned_cfg(ctx, target, mode=None):
    """训练启动后固定当次起点/输出名；热更新完成后清除，回到自动计算。"""
    use_mode = mode or (TRAIN.get("mode") if TRAIN.get("target") == target else "finetune")
    cfg = _train_cfg(ctx, target, mode=use_mode or "finetune")
    if TRAIN.get("target") == target and TRAIN.get("out") and (
            mode is None or mode == TRAIN.get("mode")):
        cfg["base"] = TRAIN.get("base") or cfg["base"]
        cfg["compare"] = TRAIN.get("compare") or cfg.get("compare") or cfg["base"]
        cfg["out"] = TRAIN["out"]
        if TRAIN.get("epochs"):
            cfg["epochs"] = int(TRAIN["epochs"])
        if target == "det":
            pct = _clamp_cm_pct(TRAIN.get("close_mosaic_pct"))
            cfg["close_mosaic_pct"] = pct
            cfg["close_mosaic"] = int(TRAIN.get("close_mosaic") if TRAIN.get("close_mosaic") is not None else _det_close_mosaic(cfg["epochs"], pct))
        cfg["label"] = _cfg_label(cfg)
    return cfg


def _release_candidate(ctx, target, active, expected_model=None):
    """从已完成的评估定位待发布权重，和下一次训练输出名分开。"""
    ev = _read_eval(target)
    if not isinstance(ev, dict) or not ev.get("validated"):
        raise HTTPException(status_code=400, detail="没有已通过验证的候选权重")
    name = str(ev.get("out_model") or "").strip()
    if not name or Path(name).name != name or Path(name).suffix.lower() != ".pt":
        raise HTTPException(status_code=400, detail="评估报告缺少有效的候选权重文件名")
    if expected_model is not None and expected_model != name:
        raise HTTPException(status_code=409, detail="候选权重已变化，请刷新后重新确认")
    if name == active.get(target):
        raise HTTPException(status_code=400, detail="该候选权重已经上线")
    out = ctx["models"] / name
    if out.resolve().parent != ctx["models"].resolve():
        raise HTTPException(status_code=400, detail="候选权重路径无效")
    ok, error, sha = EXP_STORE.verify_candidate_for_release(target, out, ev)
    if not ok:
        raise HTTPException(status_code=400, detail=error)
    return out, ev, sha


def _log_target(name):
    for t in TARGETS:
        if name.startswith(t + "_"):
            return t
    return ""


def _log_done(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 16384))
            txt = f.read().decode("utf-8", errors="replace")
    except Exception:
        return False
    return any(m in txt for m in DONE_MARKS)


def _log_meta(path):
    """读取日志首行 # STUDIO_META {...} 元数据。"""
    if not path:
        return {}
    try:
        with open(path, "rb") as f:
            head = f.read(2048).decode("utf-8", errors="replace")
    except Exception:
        return {}
    first = head.splitlines()[0].strip() if head else ""
    if first.startswith("# STUDIO_META "):
        try:
            data = json.loads(first[len("# STUDIO_META "):])
            return data if isinstance(data, dict) else {}
        except Exception:
            pass
    return {}


def _log_mode(path):
    """优先从日志元数据识别训练模式，其次兼容 retrain/full 文件名与启动特征。"""
    meta = _log_meta(path)
    if meta.get("mode") in ("retrain", "finetune"):
        return meta["mode"]
    if not path:
        return "finetune"
    name = Path(path).name.lower()
    if "retrain" in name or "full" in name:
        return "retrain"
    try:
        with open(path, "rb") as f:
            head = f.read(2048).decode("utf-8", errors="replace")
        if "GATE_INIT from ImageNet" in head or "--from-imagenet" in head or "--full-mode" in head:
            return "retrain"
    except Exception:
        pass
    return "finetune"


def _find_external_train_procs():
    """检测宿主机上非 Web 启动的训练 Python 进程（带 5 秒缓存）。"""
    now = time.time()
    if now - _PROC_CACHE["ts"] < _PROC_CACHE_TTL:
        return _PROC_CACHE["ok"], list(_PROC_CACHE["procs"])
    web_proc = TRAIN.get("proc")
    web_pid = web_proc.pid if (web_proc is not None and web_proc.poll() is None) else 0
    procs = []
    ok = False
    if os.name == "nt":
        ps_cmd = (
            "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" "
            "| Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
        )
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if r.returncode == 0:
                ok = True
                raw = (r.stdout or "").strip()
                items = json.loads(raw) if raw else []
                if isinstance(items, dict):
                    items = [items]
                for it in items:
                    pid = int(it.get("ProcessId") or 0)
                    cmd = str(it.get("CommandLine") or "")
                    if not pid or pid == web_pid or not cmd:
                        continue
                    tgt = ""
                    for k, v in TARGETS.items():
                        if v["script"] in cmd:
                            tgt = k
                            break
                    is_runner = "run_full_v" in cmd
                    if not tgt and not is_runner:
                        continue
                    mode = ("retrain" if (is_runner or "--full-mode" in cmd or "--from-imagenet" in cmd)
                            else "finetune")
                    procs.append({"pid": pid, "target": tgt, "mode": mode,
                                  "priority": 1 if tgt else 0})
        except Exception:
            ok = False
    _PROC_CACHE.update({"ts": now, "ok": ok, "procs": procs})
    return ok, list(procs)


def _pid_alive(pid: int) -> bool:
    """检查指定 PID 的进程是否仍在运行。"""
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            r = subprocess.run(
                ["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=4,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if r.returncode != 0:
                return False
            target = str(int(pid))
            for line in (r.stdout or "").splitlines():
                line = line.strip()
                if not line or not line.startswith('"'):
                    continue
                for row in csv.reader([line]):
                    if len(row) >= 2 and row[1].strip() == target:
                        return True
            return False
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _verify_project_train_pid(pid: int, ctx):
    """实时核验目标 PID 是否确实是本项目训练脚本（不走缓存）。

    返回 (state, detail)：
    - ("ok", cmdline): 校验通过，可安全终止
    - ("exited", ""): 进程已不存在
    - ("deny", reason): 进程存在但不属于本项目训练脚本，拒绝强杀
    """
    if not pid or pid <= 0:
        return "deny", "无效 PID"
    web_proc = TRAIN.get("proc")
    if web_proc is not None and web_proc.poll() is None and web_proc.pid == int(pid):
        return "deny", "该 PID 属于当前 Web 子进程"
    if os.name != "nt":
        return "deny", "当前仅支持 Windows 进程核验"
    ps_cmd = (
        f"Get-CimInstance Win32_Process -Filter \"ProcessId = {int(pid)}\" "
        "| Select-Object ProcessId,Name,ExecutablePath,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception as e:
        return "deny", f"进程核验失败：{e}"
    if r.returncode != 0:
        return "deny", "无法查询进程信息"
    raw = (r.stdout or "").strip()
    if not raw:
        return "exited", ""
    try:
        it = json.loads(raw)
    except Exception:
        return "deny", "解析进程信息失败"
    if isinstance(it, list):
        it = it[0] if it else None
    if not it:
        return "exited", ""
    name = str(it.get("Name") or "").lower()
    exe = str(it.get("ExecutablePath") or "").lower()
    cmd = str(it.get("CommandLine") or "")
    cmd_l = cmd.lower()
    if not name.startswith("python"):
        return "deny", f"进程名不是 Python（{name or '未知'}）"
    hit_script = any(v["script"].lower() in cmd_l for v in TARGETS.values()) or ("run_full_v" in cmd_l)
    if not hit_script:
        return "deny", "命令行未匹配本项目训练脚本"
    root_l = str(ct.ROOT).lower()
    scan3_l = str(ctx["scan3"]).lower()
    in_project = (root_l in cmd_l) or (scan3_l in cmd_l) or (root_l in exe)
    if not in_project:
        return "deny", "未确认该进程属于本项目目录"
    return "ok", cmd


def _scan_external():
    """扫描终端启动的训练任务：优先按真实进程 PID 判活，避免长耗时无日志被误判空闲。"""
    now = time.time()
    web_log = TRAIN.get("log") or ""
    candidates = []
    try:
        logs = list((POOL / "logs").glob("*.log"))
    except Exception:
        logs = []
    for p in logs:
        sp = str(p)
        if sp in IGNORED_EXT_LOGS or (web_log and sp == web_log):
            continue
        tgt = _log_target(p.name)
        if not tgt:
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        if now - mtime > EXT_STALE_SEC:
            continue
        if _log_done(p):
            continue
        candidates.append((mtime, p, tgt))

    proc_ok, procs = _find_external_train_procs()
    if procs:
        procs.sort(key=lambda x: x["priority"], reverse=True)
        pr = procs[0]
        matched = [c for c in candidates if not pr["target"] or c[2] == pr["target"]]
        pick = max(matched, key=lambda x: x[0]) if matched else (
            max(candidates, key=lambda x: x[0]) if candidates else None)
        if pick:
            mtime, p, tgt = pick
            stale = (now - mtime) > EXT_FRESH_SEC
            mode = _log_mode(p)
            log_s = str(p)
        else:
            mtime, tgt, stale, mode, log_s = now, pr["target"], False, pr["mode"], ""
        if not EXT["active"] or EXT["log"] != log_s or EXT.get("pid") != pr["pid"]:
            EXT.update({"active": True, "target": tgt, "log": log_s,
                        "started": mtime, "finished": 0.0,
                        "eval": None, "seen": True,
                        "pid": pr["pid"], "stale": stale, "mode": mode})
        else:
            EXT.update({"active": True, "stale": stale, "mode": mode})
        return EXT

    # 未检测到外部进程：仅当进程检查本身失败时，才退回日志窗口（超过 5 分钟标为疑似卡住，不直接判空闲）
    if not proc_ok and candidates:
        mtime, p, tgt = max(candidates, key=lambda x: x[0])
        stale = (now - mtime) > EXT_FRESH_SEC
        mode = _log_mode(p)
        if not EXT["active"] or EXT["log"] != str(p):
            EXT.update({"active": True, "target": tgt, "log": str(p),
                        "started": mtime, "finished": 0.0,
                        "eval": None, "seen": True,
                        "pid": 0, "stale": stale, "mode": mode})
        else:
            EXT.update({"active": True, "stale": stale, "mode": mode})
        return EXT

    if EXT["active"]:
        EXT["active"] = False
        EXT["pid"] = 0
        EXT["stale"] = False
        EXT["finished"] = now
        ev = _read_eval(EXT["target"]) if EXT["target"] else None
        try:
            ev_m = (POOL / "eval" / f"{EXT['target']}.json").stat().st_mtime
        except OSError:
            ev_m = 0.0
        EXT["eval"] = ev if ev and ev_m >= EXT["started"] - 5 else None
    return EXT


def training_active():
    if TRAIN["active"]:
        return True
    return bool(_scan_external()["active"])


def wait_if_training(timeout=3600):
    """训练占用显卡（含 Web 与外部终端训练）时暂停推理批次（默认最多等 1 小时）。"""
    deadline = time.time() + max(0.0, float(timeout))
    while True:
        if TRAIN["active"]:
            rem = deadline - time.time()
            if rem <= 0:
                return
            TRAIN_EVENT.wait(min(rem, 5.0))
            continue
        if _scan_external()["active"]:
            rem = deadline - time.time()
            if rem <= 0:
                return
            time.sleep(min(rem, 2.0))
            continue
        return


class SaveReq(BaseModel):
    source: str = "upload"          # upload | scan
    id: str
    boxes: list = []
    original_boxes: list = []
    sample_type: str = "normal"     # normal | hard | negative
    labels: dict = {}


class TrainReq(BaseModel):
    target: str
    mode: str = "finetune"  # finetune | retrain
    epochs: int | None = None
    epochs_map: dict[str, int] | None = None
    close_mosaic_pct: float | None = None
    lr: float | None = None
    resume: bool = False
    force_resume: bool = False


class ResumeCheckReq(BaseModel):
    target: str
    mode: str = "finetune"
    epochs: int | None = None
    close_mosaic_pct: float | None = None
    lr: float | None = None


class HotReq(BaseModel):
    target: str
    expected_model: str | None = None


class RollbackReq(BaseModel):
    release_id: str


def _find_upload(uid: str):
    if not re.fullmatch(r"[0-9a-f]{32}", str(uid or "")):
        return None
    updir = (POOL / "uploads").resolve()
    for p in updir.glob(f"{uid}.*"):
        try:
            rp = p.resolve()
            rp.relative_to(updir)
            if rp.is_file() and mark_cache_used(rp):
                return rp
        except ValueError:
            continue
    return None


def prune_studio_uploads():
    root = POOL / "uploads"
    count, freed = prune_cache(root, r"[0-9a-f]{32}\.[a-z0-9]{1,8}", max_age=7 * DAY)
    partial, partial_bytes = prune_cache(root, r"\.[0-9a-f]{32}\.[a-z0-9]{1,8}\.[0-9a-f]{32}\.tmp",
                                        max_age=DAY)
    return count + partial, freed + partial_bytes


def _find_scan(ctx, iid: str):
    for it in ctx["iter_items"]():
        if it.get("id") == iid:
            return it
    return None


def _detect(ctx, im):
    pipe = ctx["get_pipe"]()
    model = getattr(pipe, "shoe_det", None) if pipe is not None else None
    if model is None:
        from ultralytics import YOLO
        model = YOLO(str(ctx["models"] / "shoe_det_基座.pt"))
    r = model(im, verbose=False, conf=0.20, iou=0.45, imgsz=1280)[0]
    dets = []
    if r.boxes is not None:
        for b in r.boxes:
            dets.append({"box": [float(v) for v in b.xyxy[0].tolist()],
                         "conf": float(b.conf)})
    from pipeline_v2 import suppress_contained
    return [{"box": [round(float(v), 1) for v in d["box"]],
             "conf": round(float(d["conf"]), 4)}
            for d in suppress_contained(dets)]


def _clamp(box, w, h):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = sorted((max(0.0, min(x1, w)), max(0.0, min(x2, w))))
    y1, y2 = sorted((max(0.0, min(y1, h)), max(0.0, min(y2, h))))
    return [x1, y1, x2, y2]


def _crop(im, box, margin=0.10):
    x1, y1, x2, y2 = box
    mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
    return im.crop((int(max(0, x1 - mw)), int(max(0, y1 - mh)),
                    int(min(im.width, x2 + mw)), int(min(im.height, y2 + mh))))


def _labels_from_tags(tags):
    got = set(tags or [])
    if "木履" in got:
        return {"h": -1, "t": -1, "base": -1, "fish": -1, "g": 1}
    h = next((i for i, n in enumerate(ct.H_NAMES4) if n in got), -1)
    t = next((i for i, n in enumerate(ct.T_NAMES) if n in got), -1)
    base = next((i for i, n in enumerate(("一字带", "全包", "半包")) if n in got), -1)
    if "鱼嘴" in got:
        fish = 1
    elif base in (0, 1):
        # 一字带/全包：前掌明确可见，视为非鱼嘴
        fish = 0
    else:
        fish = -1
    return {"h": h, "t": t, "base": base, "fish": fish, "g": 0}


def move_labels(mi):
    """把卡片最终勾选转成训练标签；未勾选的维度一律 -1（忽略）。"""
    g = 1 if (mi.g or mi.h == "木履") else 0
    if g:
        return {"h": -1, "t": -1, "base": -1, "fish": -1, "g": 1}
    h = ct.H_NAMES4.index(mi.h) if mi.h in ct.H_NAMES4 else -1
    t = ct.T_NAMES.index(mi.t) if mi.t in ct.T_NAMES else -1
    parts = (mi.c or "").split("+")
    base = next((i for i, n in enumerate(("一字带", "全包", "半包"))
                 if n in parts), -1)
    fish = int(getattr(mi, "fish", -1))
    if fish == -1 and "鱼嘴" in parts:
        fish = 1  # 兼容旧客户端：组合串里带鱼嘴
    if base == 0:
        fish = 0  # 一字带与鱼嘴互斥：自动联动非鱼嘴
    if fish not in (-1, 0, 1):
        fish = -1
    return {"h": h, "t": t, "base": base, "fish": fish, "g": 0}


def _read_root(path):
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _append_entry(path, rel, entry):
    with MANIFEST_LOCK:
        p = Path(path)
        data = _read_root(p)
        data[rel] = entry
        old = p.read_bytes() if p.exists() else None
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                         encoding="utf-8")
        except Exception:
            try:
                if old is None:
                    p.unlink(missing_ok=True)
                else:
                    p.write_bytes(old)
            except Exception:
                pass
            raise


def _manifest_locked(path):
    """检查清单文件是否被占用；返回错误文本或 None。"""
    p = Path(path)
    if not p.exists():
        return None
    try:
        with p.open("a", encoding="utf-8"):
            pass
    except OSError as e:
        return f"{p.name} 被占用或不可写（{e.__class__.__name__}）"
    return None


def _write_manifest(ctx, kind, rel, entry):
    """优先走 app 的统一写入（JSON+CSV 同步）；兜底本地追加。"""
    fn = ctx.get(f"append_{'pos' if kind == 'pos' else 'neg'}_entries")
    if fn is not None:
        err = fn([(rel, entry, None)])
        if err:
            raise HTTPException(status_code=500, detail=f"清单写入失败: {err}")
        return
    _append_entry(POS_MANIFEST if kind == "pos" else NEG_MANIFEST, rel, entry)


def _pos_items():
    pos_root = _pos_root()
    if callable(_READ_POS_FN):
        raw = _READ_POS_FN() or {}
        out = []
        for rel, e in raw.items():
            if not isinstance(e, dict):
                continue
            p = pos_root / rel
            if not p.exists():
                continue
            boxes = [b for b in (e.get("boxes") or []) if isinstance(b, (list, tuple)) and len(b) >= 4]
            out.append({
                "rel": rel,
                "path": p,
                "boxes": boxes,
                "box": boxes[0] if boxes else None,
                "box_refined": bool(e.get("box_refined")),
                "hard_example": bool(e.get("hard_example")),
                "det_hard_example": bool(e.get("det_hard_example")),
                "attr_dict": e.get("attr_dict") or {},
                "tags": e.get("tags") or [],
            })
        return out
    return pm.manifest_items(_pos_manifest(), pos_root)


def _neg_items():
    out = []
    neg_root = _neg_root()
    raw = (_READ_NEG_FN() or {}) if callable(_READ_NEG_FN) else _read_root(_neg_manifest())
    for rel, e in raw.items():
        if not isinstance(e, dict):
            continue
        if not (neg_root / rel).exists():
            continue
        boxes = e.get("boxes")
        n_boxes = len([b for b in boxes if isinstance(b, (list, tuple))]) \
            if isinstance(boxes, list) else 0
        out.append((rel, n_boxes))
    return out


def _counts():
    items = _pos_items()
    pos_total = len(items)
    pos_refined = sum(1 for r in items if r["box_refined"])
    pos_hard = sum(1 for r in items if r["hard_example"])
    pos_boxes = sum(len(r["boxes"]) for r in items)
    pos_main = sum(1 for r in items if r["box"])
    neg = _neg_items()
    neg_total = len(neg)
    neg_boxes = sum(n for _, n in neg)
    return {"pos_total": pos_total, "pos_refined": pos_refined,
            "pos_hard": pos_hard, "neg_total": neg_total,
            "det_images": pos_total, "det_boxes": pos_boxes,
            "gate_pos": pos_boxes, "gate_neg": neg_boxes or neg_total,
            "attr": pos_main, "attr_hard": pos_hard}


def _read_split_raw():
    if _STATE_DB is not None:
        data = _STATE_DB.load_val_split(SPLIT_FILE)
        if isinstance(data, dict):
            return data
    if not SPLIT_FILE.exists():
        return None
    try:
        data = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _save_split_raw(new_split: dict):
    if _STATE_DB is not None:
        _STATE_DB.save_val_split(SPLIT_FILE, new_split, export_json=True)
        return
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_f = SPLIT_FILE.with_name(f"{SPLIT_FILE.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_f.write_text(json.dumps(new_split, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp_f, SPLIT_FILE)


SPLIT_ACTION_LABELS = {
    "fill_missing": "补齐缺失条目",
    "rebuild_pos": "重建正样本验证集",
    "rebuild_neg": "重建负样本验证集",
    "rebuild_all": "全量重建验证集",
}


def _norm_split_rel(rel: str) -> str:
    s = str(rel or "").replace("\\", "/").strip()
    while s.startswith("./"):
        s = s[2:]
    s = s.lstrip("/")
    return s.lower() if os.name == "nt" else s


def _split_analysis(split=None):
    sp = split if isinstance(split, dict) else (_read_split_raw() or {})
    pos_items = _pos_items()
    cur_pos_rels = sorted({r["rel"] for r in pos_items if r.get("rel")})
    cur_neg_rels = sorted({r for r, _ in _neg_items()})
    pos_norm_map = {_norm_split_rel(r): r for r in cur_pos_rels}
    neg_norm_map = {_norm_split_rel(r): r for r in cur_neg_rels}

    def _inspect_side(raw_list, norm_map):
        valid = []
        missing = []
        seen = set()
        for raw_r in (raw_list or []):
            s = str(raw_r or "")
            nr = _norm_split_rel(s)
            if not nr or nr not in norm_map or nr in seen:
                missing.append(s)
                continue
            seen.add(nr)
            valid.append(norm_map[nr])
        return valid, missing

    raw_pos_val = list(sp.get("pos_val") or [])
    raw_neg_val = list(sp.get("neg_val") or [])
    valid_pos, missing_pos = _inspect_side(raw_pos_val, pos_norm_map)
    valid_neg, missing_neg = _inspect_side(raw_neg_val, neg_norm_map)
    return {
        "split": sp,
        "cur_pos_rels": cur_pos_rels,
        "cur_neg_rels": cur_neg_rels,
        "raw_pos_val": raw_pos_val,
        "raw_neg_val": raw_neg_val,
        "valid_pos_val": valid_pos,
        "missing_pos_val": missing_pos,
        "valid_neg_val": valid_neg,
        "missing_neg_val": missing_neg,
    }


def _split_info():
    ana = _split_analysis()
    split = ana["split"]
    cur_pos = len(ana["cur_pos_rels"])
    cur_neg = len(ana["cur_neg_rels"])
    base_pos = int(split.get("pos_total") or 0)
    base_neg = int(split.get("neg_total") or 0)
    delta_pos = max(0, cur_pos - base_pos) if base_pos else cur_pos
    delta_neg = max(0, cur_neg - base_neg) if base_neg else cur_neg
    delta_total = delta_pos + delta_neg
    has_neg_val = bool(ana["raw_neg_val"])
    pos_missing = ana["missing_pos_val"]
    neg_missing = ana["missing_neg_val"]
    hist = list(split.get("history") or [])
    return {
        "exists": SPLIT_FILE.exists(),
        "version": int(split.get("version") or 1),
        "seed": int(split.get("seed") or 31),
        "val_ratio": float(split.get("val_ratio") or 0.12),
        "updated_at": str(split.get("updated_at") or ""),
        "base_pos_total": base_pos,
        "base_neg_total": base_neg,
        "cur_pos_total": cur_pos,
        "cur_neg_total": cur_neg,
        "pos_val_count": len(ana["raw_pos_val"]),
        "neg_val_count": len(ana["raw_neg_val"]),
        "pos_valid_count": len(ana["valid_pos_val"]),
        "neg_valid_count": len(ana["valid_neg_val"]),
        "pos_missing_count": len(pos_missing),
        "neg_missing_count": len(neg_missing),
        "missing_total": len(pos_missing) + len(neg_missing),
        "pos_missing_preview": pos_missing[:20],
        "neg_missing_preview": neg_missing[:20],
        "has_neg_val": has_neg_val,
        "delta_pos": delta_pos,
        "delta_neg": delta_neg,
        "delta_total": delta_total,
        "threshold": SPLIT_UPDATE_THRESHOLD,
        "needs_update": delta_total >= SPLIT_UPDATE_THRESHOLD or not has_neg_val,
        "history": hist[-20:],
    }


def _backup_split_file(old_ver: int) -> str:
    if not SPLIT_FILE.exists():
        return ""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    cand = SPLIT_FILE.with_name(f"flagship_split_v{old_ver}_{ts}.bak.json")
    seq = 1
    while cand.exists():
        cand = SPLIT_FILE.with_name(f"flagship_split_v{old_ver}_{ts}_{seq}.bak.json")
        seq += 1
    shutil.copy2(SPLIT_FILE, cand)
    return cand.name


def _plan_split_operation(action: str, scope: str = "both", val_ratio=None, seed=None):
    if action not in SPLIT_ACTION_LABELS:
        raise HTTPException(status_code=400, detail=f"不支持的验证集操作: {action}")
    if scope not in ("both", "pos", "neg"):
        raise HTTPException(status_code=400, detail=f"不支持的作用域: {scope}")

    ana = _split_analysis()
    old = ana["split"]
    exists = SPLIT_FILE.exists()
    old_ver = int(old.get("version") or 1) if exists else 0
    new_ver = old_ver + 1 if exists else 1
    eff_seed = int(seed if seed is not None else (old.get("seed") or 31))
    eff_ratio = float(val_ratio if val_ratio is not None else (old.get("val_ratio") or 0.12))
    if eff_ratio <= 0 or eff_ratio >= 0.5:
        eff_ratio = 0.12

    eff_scope = scope
    if action == "rebuild_pos":
        eff_scope = "pos"
    elif action == "rebuild_neg":
        eff_scope = "neg"
    elif action == "rebuild_all":
        eff_scope = "both"

    def _plan_side(kind: str, label: str, cur_rels, raw_val, valid_val, missing_val, active: bool, is_rebuild: bool, seed_offset: int):
        cur_set = set(cur_rels)
        if not active:
            kept_list = list(raw_val)
            new_val = list(raw_val)
            new_valid_set = set(valid_val)
            return {
                "active": False,
                "before_count": len(raw_val),
                "valid_before_count": len(valid_val),
                "missing_before_count": len(missing_val),
                "target_count": len(raw_val),
                "after_count": len(new_val),
                "train_after_count": len(cur_set - new_valid_set),
                "removed_count": 0,
                "kept_count": len(kept_list),
                "added_count": 0,
                "shortfall": 0,
                "shortfall_message": "",
                "removed": [],
                "kept": kept_list,
                "added": [],
                "new_val": new_val,
            }

        if not is_rebuild:
            # fill_missing: 移除失效/重复引用，保留有效条目，从当前剩余样本池等量补入
            kept_list = sorted(valid_val)
            kept_set = set(kept_list)
            removed_list = list(missing_val)
            need = len(removed_list)
            pool = [r for r in cur_rels if r not in kept_set]
            rnd = random.Random(eff_seed + new_ver + seed_offset)
            rnd.shuffle(pool)
            take_n = min(need, len(pool))
            added_list = sorted(pool[:take_n])
            new_val = sorted(kept_set.union(added_list))
            target_count = len(kept_list) + need
            shortfall = max(0, need - take_n)
            shortfall_msg = (
                f"{label}候选样本仅剩 {len(pool)} 条，目标补入 {need} 条，存在缺口 {shortfall} 条"
                if shortfall > 0 else ""
            )
        else:
            # rebuild: 从全量有效样本按 val_ratio 重新抽样
            target_count = max(1, int(round(len(cur_rels) * eff_ratio))) if cur_rels else 0
            pool = list(cur_rels)
            rnd = random.Random(eff_seed + new_ver + seed_offset)
            rnd.shuffle(pool)
            new_val = sorted(pool[:target_count])
            new_set = set(new_val)
            valid_set = set(valid_val)
            kept_list = sorted(valid_set.intersection(new_set))
            removed_list = list(missing_val) + sorted(r for r in valid_val if r not in new_set)
            added_list = sorted(new_set - valid_set)
            shortfall = max(0, target_count - len(new_val))
            if not cur_rels:
                shortfall_msg = f"{label}当前无有效样本，重建后验证集为空"
            elif shortfall > 0:
                shortfall_msg = f"{label}有效样本不足，目标 {target_count} 条，实际仅抽得 {len(new_val)} 条（缺口 {shortfall} 条）"
            else:
                shortfall_msg = ""

        return {
            "active": True,
            "before_count": len(raw_val),
            "valid_before_count": len(valid_val),
            "missing_before_count": len(missing_val),
            "target_count": target_count,
            "after_count": len(new_val),
            "train_after_count": len(cur_set - set(new_val)),
            "removed_count": len(removed_list),
            "kept_count": len(kept_list),
            "added_count": len(added_list),
            "shortfall": shortfall,
            "shortfall_message": shortfall_msg,
            "removed": removed_list,
            "kept": kept_list,
            "added": added_list,
            "new_val": new_val,
        }

    is_rebuild = action != "fill_missing"
    pos_plan = _plan_side(
        "pos", "正样本验证集", ana["cur_pos_rels"], ana["raw_pos_val"],
        ana["valid_pos_val"], ana["missing_pos_val"],
        active=(eff_scope in ("both", "pos")), is_rebuild=is_rebuild, seed_offset=0,
    )
    neg_plan = _plan_side(
        "neg", "负样本验证集", ana["cur_neg_rels"], ana["raw_neg_val"],
        ana["valid_neg_val"], ana["missing_neg_val"],
        active=(eff_scope in ("both", "neg")), is_rebuild=is_rebuild, seed_offset=100,
    )

    shortfalls = [m for m in (pos_plan["shortfall_message"], neg_plan["shortfall_message"]) if m]
    has_changes = bool(
        not exists
        or pos_plan["removed_count"]
        or pos_plan["added_count"]
        or neg_plan["removed_count"]
        or neg_plan["added_count"]
    )
    digest_payload = json.dumps(
        {
            "action": action,
            "scope": eff_scope,
            "current_version": old_ver,
            "next_version": new_ver,
            "val_ratio": eff_ratio,
            "seed": eff_seed,
            "cur_pos_total": len(ana["cur_pos_rels"]),
            "cur_neg_total": len(ana["cur_neg_rels"]),
            "pos": {
                "removed": pos_plan["removed"],
                "kept": pos_plan["kept"],
                "added": pos_plan["added"],
                "new_val": pos_plan["new_val"],
            },
            "neg": {
                "removed": neg_plan["removed"],
                "kept": neg_plan["kept"],
                "added": neg_plan["added"],
                "new_val": neg_plan["new_val"],
            },
        },
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    plan_digest = hashlib.sha256(digest_payload).hexdigest()[:16]

    return {
        "ok": True,
        "action": action,
        "action_label": SPLIT_ACTION_LABELS[action],
        "scope": eff_scope,
        "current_version": old_ver,
        "next_version": new_ver,
        "val_ratio": eff_ratio,
        "seed": eff_seed,
        "will_backup_old": exists,
        "excluded_from_train": True,
        "has_changes": has_changes,
        "shortfalls": shortfalls,
        "plan_digest": plan_digest,
        "pos": pos_plan,
        "neg": neg_plan,
        "cur_pos_total": len(ana["cur_pos_rels"]),
        "cur_neg_total": len(ana["cur_neg_rels"]),
    }


def _apply_split_operation(
    action: str,
    scope: str = "both",
    val_ratio=None,
    seed=None,
    reason=None,
    add_log=None,
    expected_digest: str | None = None,
):
    exp_d = str(expected_digest or "").strip()
    if not exp_d:
        raise HTTPException(
            status_code=400,
            detail="缺少预览摘要，请先预览并确认后再保存",
        )
    with SPLIT_LOCK:
        old = _read_split_raw() or {}
        plan = _plan_split_operation(action=action, scope=scope, val_ratio=val_ratio, seed=seed)
        if plan["plan_digest"] != exp_d:
            raise HTTPException(
                status_code=409,
                detail="样本库或验证集在预览后已发生变化，当前结果与预览不一致，请重新预览并确认",
            )
        old_ver = int(plan["current_version"] or 0)
        new_ver = int(plan["next_version"])
        backup_name = _backup_split_file(old_ver) if plan["will_backup_old"] else ""

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ana = _split_analysis(old)
        pos_p = plan["pos"]
        neg_p = plan["neg"]
        history = list(old.get("history") or [])
        history.append({
            "version": new_ver,
            "at": now_str,
            "action": action,
            "action_label": plan["action_label"],
            "scope": plan["scope"],
            "reason": reason or action,
            "removed_pos": pos_p["removed_count"],
            "removed_neg": neg_p["removed_count"],
            "kept_pos": pos_p["kept_count"],
            "kept_neg": neg_p["kept_count"],
            "added_pos": pos_p["added_count"],
            "added_neg": neg_p["added_count"],
            "shortfall_pos": pos_p["shortfall"],
            "shortfall_neg": neg_p["shortfall"],
            "pos_val": pos_p["after_count"],
            "neg_val": neg_p["after_count"],
            "pos_total": len(ana["cur_pos_rels"]),
            "neg_total": len(ana["cur_neg_rels"]),
            "backup": backup_name,
        })
        new_split = {
            "seed": plan["seed"],
            "val_ratio": plan["val_ratio"],
            "version": new_ver,
            "updated_at": now_str,
            "pos_val": pos_p["new_val"],
            "neg_val": neg_p["new_val"],
            "pos_total": len(ana["cur_pos_rels"]),
            "neg_total": len(ana["cur_neg_rels"]),
            "pos_seen": ana["cur_pos_rels"],
            "neg_seen": ana["cur_neg_rels"],
            "history": history[-50:],
        }
        _save_split_raw(new_split)

        if callable(add_log):
            try:
                add_log(
                    "train", "info", f"验证集{plan['action_label']} → v{new_ver}",
                    f"正验证 {pos_p['after_count']}（-{pos_p['removed_count']}/+{pos_p['added_count']}）· "
                    f"负验证 {neg_p['after_count']}（-{neg_p['removed_count']}/+{neg_p['added_count']}）"
                    + (f" · 备份 {backup_name}" if backup_name else ""),
                )
            except Exception:
                pass

        return {
            "ok": True,
            "action": action,
            "action_label": plan["action_label"],
            "scope": plan["scope"],
            "version": new_ver,
            "backup": backup_name,
            "excluded_from_train": True,
            "pos_val_count": pos_p["after_count"],
            "neg_val_count": neg_p["after_count"],
            "removed_pos": pos_p["removed_count"],
            "removed_neg": neg_p["removed_count"],
            "added_pos": pos_p["added_count"],
            "added_neg": neg_p["added_count"],
            "shortfalls": plan["shortfalls"],
            "plan": plan,
            "split": _split_info(),
        }


def _update_split_incremental(reason="manual"):
    with SPLIT_LOCK:
        old = _read_split_raw() or {}
        old_ver = int(old.get("version") or 1)
        new_ver = old_ver + 1 if old else 1
        seed = int(old.get("seed") or 31)
        val_ratio = float(old.get("val_ratio") or 0.12)
        if val_ratio <= 0 or val_ratio >= 0.5:
            val_ratio = 0.12

        pos_items = _pos_items()
        cur_pos_rels = sorted({r["rel"] for r in pos_items if r.get("rel")})
        cur_pos_set = set(cur_pos_rels)
        cur_neg_rels = sorted({r for r, _ in _neg_items()})
        cur_neg_set = set(cur_neg_rels)

        # 备份旧考卷，方便随时回退
        backup_name = ""
        if SPLIT_FILE.exists():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = SPLIT_FILE.with_name(f"flagship_split_v{old_ver}_{ts}.bak.json")
            try:
                shutil.copy2(SPLIT_FILE, backup)
                backup_name = backup.name
            except Exception:
                pass

        # 正样本考卷：保留仍在清单中的旧 pos_val，仅从新增候选池按比例追加
        old_pos_val = [r for r in (old.get("pos_val") or []) if r in cur_pos_set]
        old_pos_val_set = set(old_pos_val)
        old_pos_seen = set(old.get("pos_seen") or [])

        if old_pos_seen:
            pos_pool = [r for r in cur_pos_rels if r not in old_pos_seen and r not in old_pos_val_set]
        else:
            # v1 -> v2 首次迁移：原考卷全部来自 首版模型精修图/，优先从非首版新增图抽取
            pos_pool = [
                r for r in cur_pos_rels
                if r not in old_pos_val_set and not r.startswith("首版模型精修图/")
            ]
            if not pos_pool:
                pos_pool = [r for r in cur_pos_rels if r not in old_pos_val_set]

        rnd_pos = random.Random(seed + new_ver)
        rnd_pos.shuffle(pos_pool)
        add_pos_n = int(round(len(pos_pool) * val_ratio)) if pos_pool else 0
        if pos_pool and add_pos_n == 0 and len(pos_pool) >= 5:
            add_pos_n = 1
        added_pos = sorted(pos_pool[:add_pos_n])
        new_pos_val = sorted(old_pos_val_set.union(added_pos))

        # 负样本考卷：若尚无冻结 neg_val 则按原种子冻结；否则保留旧项并仅从新增池追加
        old_neg_val = [r for r in (old.get("neg_val") or []) if r in cur_neg_set]
        old_neg_val_set = set(old_neg_val)
        old_neg_seen = set(old.get("neg_seen") or [])
        if old_neg_val_set:
            neg_pool = [r for r in cur_neg_rels if r not in old_neg_seen and r not in old_neg_val_set]
            rnd_neg = random.Random(seed + new_ver + 100)
            rnd_neg.shuffle(neg_pool)
            add_neg_n = int(round(len(neg_pool) * val_ratio)) if neg_pool else 0
            if neg_pool and add_neg_n == 0 and len(neg_pool) >= 5:
                add_neg_n = 1
            added_neg = sorted(neg_pool[:add_neg_n])
            new_neg_val = sorted(old_neg_val_set.union(added_neg))
        else:
            neg_pool = list(cur_neg_rels)
            rnd_neg = random.Random(seed)
            rnd_neg.shuffle(neg_pool)
            n_val = max(1, int(round(len(neg_pool) * val_ratio))) if neg_pool else 0
            new_neg_val = sorted(neg_pool[:n_val])
            added_neg = list(new_neg_val)

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        history = list(old.get("history") or [])
        history.append({
            "version": new_ver,
            "at": now_str,
            "reason": reason,
            "added_pos": len(added_pos),
            "added_neg": len(added_neg),
            "pos_val": len(new_pos_val),
            "neg_val": len(new_neg_val),
            "pos_total": len(cur_pos_rels),
            "neg_total": len(cur_neg_rels),
            "backup": backup_name,
        })
        new_split = {
            "seed": seed,
            "val_ratio": val_ratio,
            "version": new_ver,
            "updated_at": now_str,
            "pos_val": new_pos_val,
            "neg_val": new_neg_val,
            "pos_total": len(cur_pos_rels),
            "neg_total": len(cur_neg_rels),
            "pos_seen": cur_pos_rels,
            "neg_seen": cur_neg_rels,
            "history": history[-20:],
        }
        _save_split_raw(new_split)
        return {
            "ok": True,
            "version": new_ver,
            "added_pos": len(added_pos),
            "added_neg": len(added_neg),
            "pos_val_count": len(new_pos_val),
            "neg_val_count": len(new_neg_val),
            "backup": backup_name,
            "split": _split_info(),
        }


def _read_eval(target, *, started=None, expected_out=None):
    p = POOL / "eval" / f"{target}.json"
    try:
        if started is not None and p.stat().st_mtime < started:
            return None
        ev = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(ev, dict):
            return None
        if expected_out is not None and Path(str(ev.get("target_out") or "")).name != expected_out:
            return None
        return ev
    except Exception:
        return None


def _log_tail(path, n=60):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            txt = f.read().decode("utf-8", errors="replace")
        # 过滤 PowerShell 原生命令 stderr 包装噪音（如 expandable_segments
        # 在 Windows 不受支持的 UserWarning 被包成 NativeCommandError）
        noise = ("expandable_segments", "supported on this platform",
                 "torConfig.h", "CategoryInfo", "FullyQualifiedErrorId",
                 "所在位置 行", "RemoteException", "NativeCommandError",
                 "return t.to(")
        lines = [x for x in txt.splitlines()
                 if not any(k in x for k in noise)
                 and not x.lstrip().startswith("+")]
        return "\n".join(lines[-n:])
    except Exception:
        return ""


DET_EPOCH_COLS = {
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50_95",
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "train/box_loss": "box_loss",
    "train/cls_loss": "cls_loss",
    "train/dfl_loss": "dfl_loss",
    "lr/pg0": "lr",
}


def _det_run_name(mode="finetune"):
    return "shoe_det_v5_full" if mode == "retrain" else "shoe_det_v5_finetune"


def _det_run_dir(ctx, mode="finetune"):
    return (ctx.get("scan3_work", ctx["scan3"]) / "studio_cache" / "flagship" / "det_runs"
            / _det_run_name(mode))


def _det_epochs_path(ctx, mode="finetune"):
    return _det_run_dir(ctx, mode=mode) / "results.csv"


def _det_args_epochs(run_dir):
    p = Path(run_dir) / "args.yaml"
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("epochs:"):
                val = s.split(":", 1)[1].strip()
                return int(float(val))
    except Exception:
        pass
    return 0


def _resume_ckpt_path(target, mode="finetune"):
    return POOL / "eval" / f"{target}_last_ckpt_{mode}.pt"


def _actual_ckpt_path(ctx, target, mode="finetune") -> Path:
    if target == "det":
        return _det_run_dir(ctx, mode=mode) / "weights" / "last.pt"
    return _resume_ckpt_path(target, mode=mode)


def _ckpt_file_fingerprint(path: Path) -> dict | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        st = p.stat()
        sha = file_sha256(p)
        if not sha:
            return None
        return {
            "path": str(p.resolve()),
            "name": p.name,
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sha256": sha,
        }
    except OSError:
        return None


def _ckpt_binding_path(ctx, target, mode="finetune") -> Path:
    if target == "det":
        return _det_run_dir(ctx, mode=mode) / "weights" / "last_exp.json"
    return _resume_ckpt_path(target, mode=mode).with_suffix(".exp.json")


def _write_ckpt_binding(ctx, target, mode, exp_id: str, cfg: dict, ckpt_path: Path | None = None, ckpt_fp: dict | None = None) -> bool:
    if not exp_id:
        return False
    actual_p = Path(ckpt_path) if ckpt_path is not None else _actual_ckpt_path(ctx, target, mode=mode)
    fp = ckpt_fp if isinstance(ckpt_fp, dict) and ckpt_fp.get("sha256") else _ckpt_file_fingerprint(actual_p)
    if not fp:
        # 磁盘上尚无实际断点文件时，绝不写入悬空绑定
        _clear_ckpt_binding(ctx, target, mode=mode)
        return False
    bp = _ckpt_binding_path(ctx, target, mode=mode)
    try:
        bp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "exp_id": exp_id,
            "target": target,
            "mode": mode,
            "base": str(cfg.get("base") or ""),
            "out": str(cfg.get("out") or ""),
            "ckpt_path": fp["path"],
            "ckpt_name": fp["name"],
            "ckpt_size": int(fp["size"]),
            "ckpt_mtime_ns": int(fp["mtime_ns"]),
            "ckpt_sha256": str(fp["sha256"]),
            "updated_at": time.time(),
        }
        tmp = bp.with_suffix(bp.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, bp)
        return True
    except Exception:
        return False


def _finalize_ckpt_binding(ctx, target, mode, exp_id: str, cfg: dict, pre_ckpt_fp: dict | None = None, is_resume: bool = False) -> bool:
    """训练结束或停止后，仅当本次训练实际生成/更新了断点文件时才写入对应指纹绑定。"""
    if not exp_id:
        return False
    ckpt_p = _actual_ckpt_path(ctx, target, mode=mode)
    post_fp = _ckpt_file_fingerprint(ckpt_p)
    if not post_fp:
        _clear_ckpt_binding(ctx, target, mode=mode)
        return False
    if isinstance(pre_ckpt_fp, dict):
        # 断点文件内容未变化（SHA-256 与大小均未改变）：说明本次训练未生成或更新断点
        if (post_fp["sha256"] == pre_ckpt_fp.get("sha256")
                and post_fp["size"] == pre_ckpt_fp.get("size")):
            if is_resume:
                # 续训立即停止且断点未变：不得改绑为新实验；保留原有效绑定，原绑定缺失/无法验证时保持无法验证状态
                return False
            # 新训练刚启动即停止且未生成新断点：严禁把旧断点标为新实验
            _clear_ckpt_binding(ctx, target, mode=mode)
            return False
    return _write_ckpt_binding(ctx, target, mode, exp_id, cfg, ckpt_path=ckpt_p, ckpt_fp=post_fp)


def _clear_ckpt_binding(ctx, target, mode) -> None:
    bp = _ckpt_binding_path(ctx, target, mode=mode)
    try:
        if bp.exists():
            bp.unlink()
    except OSError:
        pass


def _read_ckpt_binding(ctx, target, mode="finetune", ckpt_path: Path | None = None) -> str:
    bp = _ckpt_binding_path(ctx, target, mode=mode)
    actual_p = Path(ckpt_path) if ckpt_path is not None else _actual_ckpt_path(ctx, target, mode=mode)
    if not bp.is_file() or not actual_p.is_file():
        return ""
    try:
        data = json.loads(bp.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return ""
        if data.get("target") and data.get("target") != target:
            return ""
        if data.get("mode") and data.get("mode") != mode:
            return ""
        recorded_sha = str(data.get("ckpt_sha256") or "").strip()
        if not recorded_sha:
            # 缺少文件指纹的旧绑定无法验证来源，视为未知／无法验证
            return ""
        st = actual_p.stat()
        recorded_size = data.get("ckpt_size")
        if recorded_size is not None and int(recorded_size) != int(st.st_size):
            return ""
        recorded_name = str(data.get("ckpt_name") or "").strip()
        if recorded_name and recorded_name != actual_p.name:
            return ""
        actual_sha = file_sha256(actual_p)
        if not actual_sha or actual_sha != recorded_sha:
            return ""
        return str(data.get("exp_id") or "").strip()
    except Exception:
        return ""


def _resume_info(ctx, target, mode="finetune"):
    if target == "det":
        run_dir = _det_run_dir(ctx, mode=mode)
        last_pt = run_dir / "weights" / "last.pt"
        scan3_work = ctx.get("scan3_work", ctx["scan3"])
        ds_dir = (scan3_work / "studio_cache" / "flagship"
                  / f"det_ds_{_det_run_name(mode)}")
        data_yaml = ds_dir / "data.yaml"
        if not data_yaml.is_file():
            legacy = (scan3_work / "studio_cache" / "flagship"
                      / "det_v5_finetune" / "data.yaml")
            if legacy.is_file():
                data_yaml = legacy
        if not last_pt.is_file() or not data_yaml.is_file():
            return {"available": False, "epoch": 0, "total": 0, "path": "", "updated_at": 0.0, "exp_id": "", "ckpt_verified": False}
        rows = _det_epochs(ctx, mode=mode, since=0.0)
        ep = int(rows[-1]["epoch"]) if rows else 0
        total = _det_args_epochs(run_dir)
        avail = (0 < ep < total) if total > 0 else (ep > 0)
        try:
            mtime = float(last_pt.stat().st_mtime)
        except OSError:
            mtime = 0.0
        bound_exp_id = _read_ckpt_binding(ctx, target, mode=mode, ckpt_path=last_pt)
        return {"available": bool(avail), "epoch": ep, "total": total,
                "path": str(last_pt), "updated_at": mtime,
                "exp_id": bound_exp_id, "ckpt_verified": bool(bound_exp_id)}
    ckpt = _resume_ckpt_path(target, mode=mode)
    meta_p = ckpt.with_suffix(".json")
    if not ckpt.is_file():
        return {"available": False, "epoch": 0, "total": 0, "path": "", "updated_at": 0.0, "exp_id": "", "ckpt_verified": False}
    ep = total = 0
    updated_at = 0.0
    base_name = out_name = ""
    meta_exp_id = ""
    meta_sha = ""
    try:
        if meta_p.is_file():
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            ep = int(m.get("epoch") or 0)
            total = int(m.get("total") or 0)
            updated_at = float(m.get("updated_at") or 0.0)
            base_name = str(m.get("base") or "")
            out_name = str(m.get("out") or "")
            meta_exp_id = str(m.get("exp_id") or "").strip()
            meta_sha = str(m.get("ckpt_sha256") or "").strip()
    except Exception:
        pass
    if not updated_at:
        try:
            updated_at = float(ckpt.stat().st_mtime)
        except OSError:
            updated_at = 0.0
    bound_exp_id = _read_ckpt_binding(ctx, target, mode=mode, ckpt_path=ckpt)
    if not bound_exp_id and meta_exp_id and meta_sha and file_sha256(ckpt) == meta_sha:
        bound_exp_id = meta_exp_id
    avail = (ep > 0 and (total <= 0 or ep < total))
    return {"available": bool(avail), "epoch": ep, "total": total,
            "path": str(ckpt), "updated_at": updated_at,
            "base": base_name, "out": out_name,
            "exp_id": bound_exp_id, "ckpt_verified": bool(bound_exp_id)}


def _det_epochs(ctx, mode="finetune", since=0.0):
    """读取检测器每轮指标：Ultralytics 训练时实时追加的 results.csv。"""
    p = _det_epochs_path(ctx, mode=mode)
    rows = []
    try:
        if since > 0 and p.stat().st_mtime < since - 2.0:
            return []
        with p.open("r", encoding="utf-8", errors="replace",
                    newline="") as f:
            for rec in csv.DictReader(f):
                try:
                    ep = int(float(rec.get("epoch", "")))
                except (TypeError, ValueError):
                    continue
                row = {"epoch": ep}
                for src, dst in DET_EPOCH_COLS.items():
                    try:
                        val = float(rec.get(src, ""))
                        row[dst] = round(val, 8) if dst == "lr" else round(val, 4)
                    except (TypeError, ValueError):
                        pass
                rows.append(row)
    except OSError:
        pass
    return rows


def _jsonl_epochs(target, since=0.0):
    """读取门控 / 属性训练脚本逐轮写入的指标 JSONL。"""
    p = POOL / "eval" / f"{target}_epochs.jsonl"
    rows = []
    try:
        if since > 0 and p.stat().st_mtime < since - 2.0:
            return []
        for line in p.read_text(encoding="utf-8",
                                errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return rows


def _epoch_rows(ctx, target, mode="finetune", since=0.0):
    if target == "det":
        return _det_epochs(ctx, mode=mode, since=since)
    if target in ("gate", "attr"):
        return _jsonl_epochs(target, since=since)
    return []


def _run_single_step(ctx, target, log_path, eval_json, cfg, release_train=True):
    _export_training_snapshots()
    out_path = ctx["models"] / cfg["out"]
    script = ctx["scan3"] / cfg["script"]
    workers = str(cfg.get("workers", 0))
    mode = cfg.get("mode", "finetune")
    cmd = [str(ctx["venv_python"]), "-u", str(script),
           "--pos", str(_pos_manifest()), "--neg", str(_neg_manifest()),
           "--base", str(ctx["models"] / cfg["base"]),
           "--out", str(out_path), "--eval-json", str(eval_json),
           "--cache", str(ctx.get("scan3_work", ctx["scan3"]) / "studio_cache"),
           "--epochs", str(cfg["epochs"]), "--workers", workers]
    if target == "det":
        cmd.extend(["--run-name", _det_run_name(mode)])
    else:
        cmd.extend(["--ckpt", str(_resume_ckpt_path(target, mode=mode))])
    if cfg.get("resume"):
        cmd.append("--resume")
    cmd.extend(cfg.get("extra") or [])
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    # Windows 不支持 expandable_segments，设置只会产生无效警告，故不注入
    meta = {"mode": mode, "target": target,
            "base": cfg.get("base", ""), "compare": cfg.get("compare", ""),
            "out": cfg.get("out", ""), "epochs": cfg.get("epochs", 0),
            "close_mosaic": cfg.get("close_mosaic", 0),
            "close_mosaic_pct": cfg.get("close_mosaic_pct", 0.0),
            "from_imagenet": bool(cfg.get("from_imagenet", False)),
            "resume": bool(cfg.get("resume", False))}
    was_cancelled = False
    err = ""
    ev_final = None
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            lf.write(f"# STUDIO_META {json.dumps(meta, ensure_ascii=False)}\n")
            lf.flush()
            with TRAIN_LOCK:
                if TRAIN.get("cancelled"):
                    TRAIN["error"] = "已手动取消训练"
                    proc = None
                else:
                    proc = subprocess.Popen(
                        cmd, cwd=str(ctx["scan3"]), env=env,
                        stdout=lf, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    TRAIN["proc"] = proc
            if proc is not None:
                code = proc.wait()
                with TRAIN_LOCK:
                    if TRAIN.get("cancelled"):
                        TRAIN["error"] = "已手动取消训练"
                    elif code != 0:
                        TRAIN["error"] = f"训练进程退出码 {code}"
                    else:
                        TRAIN["eval"] = _read_eval(
                            target, started=TRAIN["started"], expected_out=out_path.name,
                        )
    except Exception as e:
        with TRAIN_LOCK:
            TRAIN["error"] = str(e)
    finally:
        with TRAIN_LOCK:
            was_cancelled = bool(TRAIN.get("cancelled"))
            err = TRAIN.get("error") or ""
            ev_final = TRAIN.get("eval")
            IGNORED_EXT_LOGS.add(str(log_path))
            TRAIN["proc"] = None
            if release_train:
                TRAIN["active"] = False
                TRAIN["cancelled"] = False
                TRAIN["finished"] = time.time()
                TRAIN_EVENT.set()
        exp_id = str(cfg.get("exp_id") or "")
        if exp_id:
            try:
                _finalize_ckpt_binding(
                    ctx, target, mode, exp_id, cfg,
                    pre_ckpt_fp=cfg.get("_pre_ckpt_fp"),
                    is_resume=bool(cfg.get("resume")),
                )
            except Exception:
                pass
            exp_status = "cancelled" if was_cancelled else ("failed" if err else "done")
            try:
                EXP_STORE.finalize_experiment(
                    exp_id=exp_id,
                    status=exp_status,
                    error=err,
                    eval_data=ev_final,
                    out_path=out_path if out_path.is_file() else None,
                    eval_json_path=eval_json if eval_json.is_file() else None,
                )
            except Exception:
                pass
        add_log = ctx.get("add_log")
        if callable(add_log):
            lbl = cfg.get("label") or f"{target}/{mode}"
            lv = "warn" if was_cancelled else ("error" if err else "info")
            title = (f"训练已停止：{lbl}" if was_cancelled
                     else (f"训练失败：{lbl}" if err else f"训练完成：{lbl}"))
            add_log("tag", "train", lv, title,
                    summary=err or f"输出权重：{cfg.get('out') or '-'} · 轮次 {cfg.get('epochs')}",
                    stats={"目标": target, "模式": mode, "轮次": cfg.get("epochs")},
                    details=[f"日志文件：{log_path.name}"] + ([f"实验ID：{exp_id}"] if exp_id else []) + ([err] if err else []))
    return was_cancelled, err, ev_final


def _run_training(ctx, target, log_path, eval_json, cfg):
    _run_single_step(ctx, target, log_path, eval_json, cfg, release_train=True)


def _run_training_queue(ctx, steps, mode):
    title_map = {"det": "检测器", "gate": "门控", "attr": "属性"}
    results = []
    cancelled_all = False
    try:
        for idx, (target, cfg) in enumerate(steps):
            with TRAIN_LOCK:
                if TRAIN.get("cancelled"):
                    cancelled_all = True
                    break
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            tag = "retrain_" if mode == "retrain" else ""
            log_path = POOL / "logs" / f"{target}_{tag}all_{ts}.log"
            eval_json = POOL / "eval" / f"{target}.json"
            _clear_ckpt_binding(ctx, target, mode=mode)
            old_ep = (_det_epochs_path(ctx, mode=mode) if target == "det"
                      else POOL / "eval" / f"{target}_epochs.jsonl")
            try:
                if old_ep.exists():
                    old_ep.unlink()
            except OSError:
                pass
            if target != "det":
                ck_p = _resume_ckpt_path(target, mode=mode)
                for _p in (ck_p, ck_p.with_suffix(".json")):
                    try:
                        if _p.exists():
                            _p.unlink()
                    except OSError:
                        pass
            cfg["_pre_ckpt_fp"] = _ckpt_file_fingerprint(_actual_ckpt_path(ctx, target, mode=mode))
            exp_id = ""
            try:
                exp_rec = EXP_STORE.create_experiment(
                    target=target,
                    mode=mode,
                    cfg=cfg,
                    pos_manifest=_pos_manifest(),
                    neg_manifest=_neg_manifest(),
                    split_file=SPLIT_FILE,
                    models_dir=ctx["models"],
                    root_dir=ctx["root"],
                    log_name=log_path.name,
                )
                exp_id = exp_rec["exp_id"]
                cfg["exp_id"] = exp_id
            except Exception:
                exp_id = ""
            with TRAIN_LOCK:
                if TRAIN.get("cancelled"):
                    cancelled_all = True
                    break
                TRAIN.update({
                    "target": target, "mode": mode, "queue_idx": idx,
                    "started": time.time(), "log": str(log_path), "eval": None,
                    "error": "", "proc": None, "exp_id": exp_id,
                    "base": cfg["base"], "compare": cfg.get("compare", ""),
                    "out": cfg["out"], "epochs": cfg["epochs"],
                    "close_mosaic": cfg.get("close_mosaic", 0),
                    "close_mosaic_pct": cfg.get("close_mosaic_pct", CLOSE_MOSAIC_PCT_DEFAULT),
                    "lr": cfg.get("lr"), "resume": False,
                })
            was_cancelled, err, _ev = _run_single_step(
                ctx, target, log_path, eval_json, cfg, release_train=False
            )
            step_res = {
                "target": target,
                "status": "cancelled" if was_cancelled else ("failed" if err else "done"),
                "error": err,
                "out": cfg["out"],
                "exp_id": exp_id,
            }
            results.append(step_res)
            with TRAIN_LOCK:
                TRAIN["queue_results"] = list(results)
            if was_cancelled:
                cancelled_all = True
                break
    except Exception as e:
        results.append({"target": "", "status": "failed", "error": str(e), "out": "", "exp_id": ""})
    finally:
        failed_items = [r for r in results if r.get("status") == "failed"]
        if cancelled_all:
            final_err = "已手动取消全部训练"
        elif failed_items:
            final_err = "全部训练部分失败：" + "；".join(
                f"{title_map.get(r['target'], r['target'])}({r['error']})" for r in failed_items
            )
        else:
            final_err = ""
        with TRAIN_LOCK:
            TRAIN["queue_results"] = list(results)
            TRAIN["error"] = final_err
            TRAIN["active"] = False
            TRAIN["cancelled"] = False
            TRAIN["finished"] = time.time()
            TRAIN["proc"] = None
            TRAIN_EVENT.set()
        add_log = ctx.get("add_log")
        if callable(add_log):
            mname = "全量重训" if mode == "retrain" else "增量微调"
            done_n = sum(1 for r in results if r.get("status") == "done")
            lv = "warn" if cancelled_all else ("error" if failed_items else "info")
            title = (f"全部{mname}已取消（完成 {done_n}/{len(steps)}）" if cancelled_all
                     else (f"全部{mname}部分失败（完成 {done_n}/{len(steps)}）" if failed_items
                           else f"全部{mname}完成（{done_n}/{len(steps)}）"))
            add_log("tag", "train", lv, title,
                    summary=final_err or "检测器、门控、属性 3 个模型已全部训练完成",
                    stats={"模式": mode, "完成": done_n, "总数": len(steps)},
                    details=[f"{title_map.get(r['target'], r['target'])}：{r['status']}{(' · ' + r['error']) if r.get('error') else ''}" for r in results])


def register_studio(app, ctx):
    global _POS_ROOT_FN, _NEG_ROOT_FN, _STATE_DB, EXP_STORE
    global _READ_POS_FN, _READ_NEG_FN, _EXPORT_POS_FN, _EXPORT_NEG_FN
    if callable(ctx.get("pos_root")):
        _POS_ROOT_FN = ctx["pos_root"]
    if callable(ctx.get("neg_root")):
        _NEG_ROOT_FN = ctx["neg_root"]
    _STATE_DB = ctx.get("state_db")
    _READ_POS_FN = ctx.get("read_pos_manifest")
    _READ_NEG_FN = ctx.get("read_neg_manifest")
    _EXPORT_POS_FN = ctx.get("export_pos_snapshot")
    _EXPORT_NEG_FN = ctx.get("export_neg_snapshot")
    if _STATE_DB is not None:
        if ct.WORK != LEGACY_WORK:
            _STATE_DB.relocate_training_paths(LEGACY_WORK, ct.WORK)
        EXP_STORE = ExperimentsStore(POOL, db=_STATE_DB)

    @app.post("/api/studio/upload")
    async def studio_upload(file: UploadFile = File(...)):
        if training_active():
            raise HTTPException(status_code=503, detail="训练占用显卡中，请稍后")
        suffix = Path(file.filename or "upload.jpg").suffix.lower()
        if suffix not in ct.EXTS:
            suffix = ".jpg"
        uid = uuid.uuid4().hex
        updir = POOL / "uploads"
        updir.mkdir(parents=True, exist_ok=True)
        dst = updir / f"{uid}{suffix}"
        def save(tmp):
            with tmp.open("wb") as f:
                shutil.copyfileobj(file.file, f)
        try:
            atomic_cache_write(dst, save)
            im = ctx["load_rgb"](dst)
            boxes = _detect(ctx, im)
        except Exception:
            dst.unlink(missing_ok=True)
            raise
        return {"ok": True, "id": uid, "url": f"/api/studio/image/{uid}",
                "width": im.width, "height": im.height, "boxes": boxes}

    @app.get("/api/studio/image/{uid}")
    def studio_image(uid: str):
        p = _find_upload(uid)
        if not p:
            raise HTTPException(status_code=404, detail="图片不存在")
        return FileResponse(str(p))

    @app.get("/api/studio/scan_items")
    def studio_scan_items():
        out = []
        for it in reversed(ctx["iter_items"]()):
            res = it.get("result") or {}
            if not (res.get("skip") or res.get("uncertain")):
                continue
            out.append({"id": it["id"], "name": it.get("name", ""),
                        "group": it.get("group", ""),
                        "status": res.get("status", ""),
                        "conf": res.get("conf", 0.0),
                        "tags": res.get("tags") or []})
            if len(out) >= 30:
                break
        return {"ok": True, "items": out}

    @app.get("/api/studio/scan_info/{iid}")
    def studio_scan_info(iid: str):
        if training_active():
            raise HTTPException(status_code=503, detail="训练占用显卡中，请稍后")
        it = _find_scan(ctx, iid)
        if not it:
            raise HTTPException(status_code=404, detail="扫描项不存在")
        im = ctx["load_rgb"](it["path"])
        res = it.get("result") or {}
        tags = res.get("tags") or []
        return {"ok": True, "id": iid, "name": it.get("name", ""),
                "url": f"/api/studio/scan_image/{iid}",
                "width": im.width, "height": im.height,
                "boxes": _detect(ctx, im),
                "sample_type": "negative" if res.get("skip") else "hard",
                "labels": _labels_from_tags(tags)}

    @app.get("/api/studio/scan_image/{iid}")
    def studio_scan_image(iid: str):
        it = _find_scan(ctx, iid)
        if not it:
            raise HTTPException(status_code=404, detail="扫描项不存在")
        return FileResponse(str(it["path"]))

    @app.post("/api/studio/save")
    def studio_save(req: SaveReq):
        if req.sample_type not in ("normal", "hard", "negative"):
            raise HTTPException(status_code=400, detail="未知样本类型")
        if req.source == "scan":
            it = _find_scan(ctx, req.id)
            if not it:
                raise HTTPException(status_code=404, detail="扫描项不存在")
            src = Path(it["path"])
        else:
            src = _find_upload(req.id)
            if not src:
                raise HTTPException(status_code=404, detail="图片不存在")
        im = ctx["load_rgb"](src)
        W, H = im.size
        boxes = [_clamp(b, W, H) for b in req.boxes]
        boxes = [b for b in boxes if b[2] - b[0] >= 4 and b[3] - b[1] >= 4]
        orig = [_clamp(b, W, H) for b in req.original_boxes]
        if req.sample_type != "negative" and not boxes:
            raise HTTPException(status_code=400, detail="正样本至少需要一个鞋框")
        sid = uuid.uuid4().hex
        suffix = src.suffix.lower() if src.suffix.lower() in ct.EXTS else ".jpg"
        now = datetime.now().isoformat(timespec="seconds")

        if req.sample_type == "negative":
            neg_root = _neg_root()
            neg_manifest = _neg_manifest()
            busy = (_manifest_locked(neg_manifest)
                    or _manifest_locked(neg_manifest.with_suffix(".csv")))
            if busy:
                raise HTTPException(status_code=423,
                                    detail=f"负样本清单被占用，已取消保存：{busy}")
            dst = neg_root / "studio" / f"{sid}{suffix}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            try:
                _write_manifest(ctx, "neg", dst.relative_to(neg_root).as_posix(),
                                {"tags": [],
                                 "attr_dict": {"h": -1, "t": -1, "b": -1,
                                               "fish": -1, "g": -1},
                                 "boxes": [[round(v, 1) for v in b]
                                           for b in (orig or boxes)],
                                 "box_refined": False, "hard_example": False,
                                 "wrong_pred": True, "reason": "人工确认",
                                 "updated_at": now})
            except Exception:
                try:
                    dst.unlink()
                except Exception:
                    pass
                raise
            return {"ok": True, "id": sid, "counts": _counts()}

        lab = req.labels or {}
        g = 1 if lab.get("g") else 0
        if g:
            labels = {"h": -1, "t": -1, "b": -1, "fish": 0, "g": 1}
            tags = ["木履", "无视跟高"]
        else:
            h = int(lab.get("h", -1))
            t = int(lab.get("t", -1))
            bi = int(lab.get("base", -1))
            fish = int(lab.get("fish", -1))
            labels = {
                "h": h if 0 <= h < len(ct.H_NAMES4) else -1,
                "t": t if 0 <= t < len(ct.T_NAMES) else -1,
                "b": bi if 0 <= bi < 3 else -1,
                "fish": fish if fish in (-1, 0, 1) else -1, "g": 0}
            # 一字带与鱼嘴互斥：一字带自动联动非鱼嘴
            if labels["b"] == 0:
                labels["fish"] = 0
            if labels["h"] < 0 and labels["t"] < 0 and labels["b"] < 0 \
                    and labels["fish"] != 1:
                raise HTTPException(status_code=400, detail="请至少选择一个属性标签")
            tags = []
            if labels["h"] >= 0:
                tags.append(ct.H_NAMES4[labels["h"]])
            if labels["t"] >= 0:
                tags.append(ct.T_NAMES[labels["t"]])
            if labels["b"] >= 0:
                tags.append(("一字带", "全包", "半包")[labels["b"]])
            if labels["fish"] == 1:
                tags.append("鱼嘴")
        pos_root = _pos_root()
        pos_manifest = _pos_manifest()
        busy = (_manifest_locked(pos_manifest)
                or _manifest_locked(pos_manifest.with_suffix(".csv")))
        if busy:
            raise HTTPException(status_code=423,
                                detail=f"正样本清单被占用，已取消保存：{busy}")
        dst = pos_root / "studio" / f"{sid}{suffix}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        try:
            _write_manifest(ctx, "pos", dst.relative_to(pos_root).as_posix(),
                            {"tags": tags, "attr_dict": labels,
                             "boxes": [[round(v, 1) for v in box] for box in boxes],
                             "box_refined": True,
                             "hard_example": req.sample_type == "hard",
                             "updated_at": now})
        except Exception:
            try:
                dst.unlink()
            except Exception:
                pass
            raise
        return {"ok": True, "id": sid, "counts": _counts()}

    @app.get("/api/studio/status")
    def studio_status():
        ext = _scan_external()
        external = False
        if TRAIN["active"]:
            target = TRAIN["target"]
            tstate = {"active": True, "target": target,
                      "started": TRAIN["started"],
                      "finished": TRAIN["finished"], "error": TRAIN["error"],
                      "log": TRAIN["log"],
                      "eval": None}
        elif ext["active"]:
            external = True
            target = ext["target"]
            tstate = {"active": True, "target": target,
                      "started": ext["started"], "finished": 0.0, "error": "",
                      "log": ext["log"], "eval": None}
        elif ext["seen"] and ext["target"] and \
                ext["finished"] >= TRAIN["finished"]:
            external = True
            target = ext["target"]
            tstate = {"active": False, "target": target,
                      "started": ext["started"],
                      "finished": ext["finished"], "error": "",
                      "log": ext["log"], "eval": ext["eval"]}
        else:
            target = TRAIN["target"]
            tstate = {"active": False, "target": target,
                      "started": TRAIN["started"],
                      "finished": TRAIN["finished"], "error": TRAIN["error"],
                      "log": TRAIN["log"],
                      "eval": TRAIN["eval"]}
        if not external and target == TRAIN.get("target"):
            mode = TRAIN.get("mode") or _log_mode(tstate["log"])
        else:
            mode = ext.get("mode") or _log_mode(tstate["log"])
        label = _planned_cfg(ctx, target, mode=mode)["label"] if target in TARGETS else ""
        q_list = list(TRAIN.get("queue") or []) if not external else []
        q_idx = int(TRAIN.get("queue_idx") or 0) if not external else 0
        q_res = list(TRAIN.get("queue_results") or []) if not external else []
        if q_list and tstate["active"] and label:
            label = f"[全部训练 {min(q_idx + 1, len(q_list))}/{len(q_list)}] {label}"
        ext_pid = int(ext.get("pid") or 0) if external else 0
        ext_stale = bool(ext.get("stale")) if external else False
        if external and label:
            label += f"（终端任务 PID {ext_pid}）" if ext_pid else "（终端任务）"
        active_models = _active_names(ctx)
        candidate_models = {}
        for t in TARGETS:
            try:
                candidate_models[t] = _release_candidate(ctx, t, active_models)[0].name
            except HTTPException:
                continue
        return {"ok": True, "counts": _counts(),
                "training": {"active": tstate["active"], "target": target,
                             "mode": mode,
                             "label": label,
                             "queue": q_list,
                             "queue_idx": q_idx,
                             "queue_results": q_res,
                             "started": tstate["started"],
                             "finished": tstate["finished"],
                             "error": tstate["error"],
                             "external": external,
                             "pid": ext_pid,
                             "stale": ext_stale,
                             "log_name": Path(tstate["log"]).name
                             if tstate["log"] else "",
                             "log": _log_tail(tstate["log"], n=200)
                             if tstate["log"] else "",
                             "epochs": _epoch_rows(
                                 ctx, target, mode=mode,
                                 since=(tstate["started"] if tstate["active"] else 0.0))
                             if target else [],
                             "eval": format_eval_report(tstate["eval"])},
                "candidates": {t: t in candidate_models for t in TARGETS},
                "candidate_models": candidate_models,
                "models": active_models,
                "bases": {t: _planned_cfg(ctx, t)["base"] for t in TARGETS},
                "outputs": {t: _planned_cfg(ctx, t)["out"] for t in TARGETS},
                "arches": {t: TARGETS[t].get("arch", "") for t in TARGETS},
                "resume": {t: {m: _resume_info(ctx, t, mode=m)
                               for m in ("finetune", "retrain")}
                           for t in TARGETS},
                "defaults": {
                    "finetune": {t: TARGETS[t]["epochs"] for t in TARGETS},
                    "retrain": dict(RETRAIN_EPOCHS),
                    "close_mosaic_pct": CLOSE_MOSAIC_PCT_DEFAULT,
                },
                "split": _split_info()}

    @app.post("/api/studio/train")
    def studio_train(req: TrainReq):
        mode = req.mode if req.mode in ("finetune", "retrain") else "finetune"
        if req.target == "all":
            if req.resume:
                raise HTTPException(status_code=400, detail="全部训练不支持断点续训，请单模型续训")
            order = ("det", "gate", "attr")
            title_map = {"det": "检测器", "gate": "门控", "attr": "属性"}
            c = _counts()
            needs = {"gate": c["pos_total"] + c["neg_total"], "attr": c["attr"], "det": c["det_images"]}
            ep_map = req.epochs_map if isinstance(req.epochs_map, dict) else {}
            steps = []
            for t in order:
                if needs[t] <= 0:
                    raise HTTPException(status_code=400, detail=f"{title_map[t]}清单没有可用样本，请先保存样本")
                t_ep = ep_map.get(t, req.epochs)
                cfg = _train_cfg(ctx, t, mode=mode, epochs=t_ep,
                                 close_mosaic_pct=(req.close_mosaic_pct if t == "det" else None),
                                 lr=req.lr)
                cfg["resume"] = False
                if not cfg.get("base") or not (ctx["models"] / cfg["base"]).is_file():
                    raise HTTPException(status_code=400,
                                        detail=f"{title_map[t]}缺少训练底座权重：{cfg.get('base') or '未配置'}")
                if cfg.get("compare") and not (ctx["models"] / cfg["compare"]).is_file():
                    raise HTTPException(status_code=400,
                                        detail=f"{title_map[t]}缺少线上门禁基准权重：{cfg['compare']}")
                steps.append((t, cfg))
            _export_training_snapshots()
            with TRAIN_LOCK:
                if training_active():
                    raise HTTPException(status_code=409,
                                        detail="已有训练任务在运行（含终端任务）")
                TRAIN.update({
                    "active": True, "target": order[0], "mode": mode,
                    "started": time.time(), "finished": 0.0,
                    "log": "", "eval": None, "error": "", "proc": None,
                    "cancelled": False, "exp_id": "",
                    "base": steps[0][1]["base"], "compare": steps[0][1].get("compare", ""),
                    "out": steps[0][1]["out"], "epochs": steps[0][1]["epochs"],
                    "close_mosaic": steps[0][1].get("close_mosaic", 0),
                    "close_mosaic_pct": steps[0][1].get("close_mosaic_pct", CLOSE_MOSAIC_PCT_DEFAULT),
                    "lr": steps[0][1].get("lr"), "resume": False,
                    "queue": list(order), "queue_idx": 0, "queue_results": [],
                })
                TRAIN_EVENT.clear()
            try:
                threading.Thread(target=_run_training_queue,
                                 args=(ctx, steps, mode),
                                 daemon=True).start()
            except Exception as e:
                with TRAIN_LOCK:
                    TRAIN["active"] = False
                    TRAIN["error"] = str(e)
                    TRAIN["queue"] = []
                    TRAIN_EVENT.set()
                raise HTTPException(status_code=500, detail=f"全部训练启动失败: {e}")
            return {
                "ok": True, "target": "all", "mode": mode, "queue": list(order),
                "steps": [{"target": t, "out": cf["out"], "epochs": cf["epochs"],
                           "close_mosaic": cf.get("close_mosaic", 0),
                           "close_mosaic_pct": cf.get("close_mosaic_pct", 0.0)}
                          for t, cf in steps],
            }
        if req.target not in TARGETS:
            raise HTTPException(status_code=400, detail="未知训练目标")
        mode = req.mode if req.mode in ("finetune", "retrain") else "finetune"
        is_resume = bool(req.resume)
        rinfo = _resume_info(ctx, req.target, mode=mode) if is_resume else None
        if is_resume and not (rinfo and rinfo.get("available")):
            raise HTTPException(status_code=400,
                                detail="未找到可用的断点检查点，无法续训")
        c = _counts()
        need = {"gate": c["pos_total"] + c["neg_total"], "attr": c["attr"],
                "det": c["det_images"]}[req.target]
        if need <= 0 and not is_resume:
            raise HTTPException(status_code=400,
                                detail="清单没有可用样本，请先保存样本")
        eval_json = POOL / "eval" / f"{req.target}.json"
        use_epochs = req.epochs
        if is_resume and rinfo and rinfo.get("total"):
            use_epochs = int(rinfo["total"])
        cfg = _train_cfg(ctx, req.target, mode=mode, epochs=use_epochs,
                         close_mosaic_pct=req.close_mosaic_pct, lr=req.lr)
        cfg["resume"] = is_resume
        if is_resume and rinfo:
            if rinfo.get("out"):
                cfg["out"] = rinfo["out"]
            if rinfo.get("base") and (ctx["models"] / rinfo["base"]).is_file():
                cfg["base"] = rinfo["base"]
            cfg["label"] = _cfg_label(cfg) + f" · 续训({rinfo.get('epoch', 0)}/{cfg['epochs']})"
        if not cfg.get("base") or not (ctx["models"] / cfg["base"]).is_file():
            raise HTTPException(status_code=400,
                                detail=f"缺少训练底座权重：{cfg.get('base') or '未配置'}")
        if cfg.get("compare") and not (ctx["models"] / cfg["compare"]).is_file():
            raise HTTPException(status_code=400,
                                detail=f"缺少线上门禁基准权重：{cfg['compare']}")
        _export_training_snapshots()
        if is_resume and not req.force_resume:
            rc = EXP_STORE.check_resume_compatibility(
                target=req.target,
                mode=mode,
                rinfo=rinfo,
                current_cfg=cfg,
                pos_manifest=_pos_manifest(),
                neg_manifest=_neg_manifest(),
                split_file=SPLIT_FILE,
                models_dir=ctx["models"],
            )
            if rc.get("blocking"):
                diff_txt = "；".join(
                    f"{d['label']}({d['expected']} -> {d['actual']})" for d in (rc.get("diffs") or [])
                )
                raise HTTPException(
                    status_code=409,
                    detail=f"续训一致性校验未通过：{diff_txt}",
                )
        exp_id = ""
        with TRAIN_LOCK:
            if training_active():
                raise HTTPException(status_code=409,
                                    detail="已有训练任务在运行（含终端任务）")
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            tag = "retrain_" if mode == "retrain" else ""
            rtag = "resume_" if is_resume else ""
            log_path = POOL / "logs" / f"{req.target}_{tag}{rtag}{ts}.log"
            # 不在启动前删除旧 eval_json，避免中途失败/取消后丢失历史评估状态；
            # 训练结束时由脚本原子写入覆盖。
            if not is_resume:
                _clear_ckpt_binding(ctx, req.target, mode=mode)
                if req.target == "det":
                    old_ep = _det_epochs_path(ctx, mode=mode)
                else:
                    old_ep = POOL / "eval" / f"{req.target}_epochs.jsonl"
                try:
                    if old_ep.exists():
                        old_ep.unlink()
                except OSError:
                    pass
                if req.target != "det":
                    ck_p = _resume_ckpt_path(req.target, mode=mode)
                    for _p in (ck_p, ck_p.with_suffix(".json")):
                        try:
                            if _p.exists():
                                _p.unlink()
                        except OSError:
                            pass
            cfg["_pre_ckpt_fp"] = _ckpt_file_fingerprint(_actual_ckpt_path(ctx, req.target, mode=mode))
            try:
                exp_rec = EXP_STORE.create_experiment(
                    target=req.target,
                    mode=mode,
                    cfg=cfg,
                    pos_manifest=_pos_manifest(),
                    neg_manifest=_neg_manifest(),
                    split_file=SPLIT_FILE,
                    models_dir=ctx["models"],
                    root_dir=ctx["root"],
                    log_name=log_path.name,
                )
                exp_id = exp_rec["exp_id"]
                cfg["exp_id"] = exp_id
            except Exception:
                exp_id = ""
            TRAIN.update({"active": True, "target": req.target, "mode": mode,
                          "started": time.time(), "finished": 0.0,
                          "log": str(log_path), "eval": None,
                          "error": "", "proc": None, "cancelled": False,
                          "exp_id": exp_id,
                          "base": cfg["base"], "compare": cfg.get("compare", ""),
                          "out": cfg["out"],
                          "epochs": cfg["epochs"],
                          "close_mosaic": cfg.get("close_mosaic", 0),
                          "close_mosaic_pct": cfg.get("close_mosaic_pct", CLOSE_MOSAIC_PCT_DEFAULT),
                          "lr": cfg.get("lr"),
                          "resume": is_resume,
                          "queue": [], "queue_idx": 0, "queue_results": []})
            TRAIN_EVENT.clear()
        try:
            threading.Thread(target=_run_training,
                             args=(ctx, req.target, log_path, eval_json, cfg),
                             daemon=True).start()
        except Exception as e:
            with TRAIN_LOCK:
                TRAIN["active"] = False
                TRAIN["error"] = str(e)
                TRAIN_EVENT.set()
            raise HTTPException(status_code=500, detail=f"训练启动失败: {e}")
        return {"ok": True, "target": req.target, "mode": mode, "out": cfg["out"],
                "epochs": cfg["epochs"], "close_mosaic": cfg.get("close_mosaic", 0),
                "close_mosaic_pct": cfg.get("close_mosaic_pct", 0.0),
                "resume": is_resume, "exp_id": exp_id}

    def _current_web_task_id() -> str:
        exp_id = str(TRAIN.get("exp_id") or "").strip()
        if exp_id:
            return exp_id
        return f"train_{TRAIN.get('target') or ''}_{TRAIN.get('mode') or 'finetune'}"

    def _stop_training(expected_task_id: str | None = None):
        proc = None
        web_active = False
        target_tid = ""
        with TRAIN_LOCK:
            if TRAIN["active"]:
                cur_id = _current_web_task_id()
                if expected_task_id is not None and expected_task_id != cur_id:
                    raise HTTPException(
                        status_code=409,
                        detail=f"训练任务已切换或不存在（请求停止 {expected_task_id}，当前活跃任务 {cur_id}），已拒绝误停新任务",
                    )
                web_active = True
                target_tid = cur_id
                TRAIN["cancelled"] = True
                proc = TRAIN.get("proc")
            else:
                ext = _scan_external()
                if ext["active"]:
                    cur_ext_id = f"ext_{ext.get('pid') or 'train'}"
                    if expected_task_id is not None and expected_task_id != cur_ext_id:
                        raise HTTPException(
                            status_code=409,
                            detail=f"训练任务已切换或不存在（请求停止 {expected_task_id}，当前活跃任务 {cur_ext_id}），已拒绝误停新任务",
                        )
                    pid = int(ext.get("pid") or 0)
                    if pid > 0:
                        state, detail = _verify_project_train_pid(pid, ctx)
                        if state == "deny":
                            raise HTTPException(
                                status_code=400,
                                detail=f"PID {pid} 未通过本项目训练进程校验，已拒绝终止：{detail}",
                            )
                        if state == "ok":
                            try:
                                if os.name == "nt":
                                    subprocess.run(
                                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                                        capture_output=True, timeout=15,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                    )
                                else:
                                    os.kill(pid, 9)
                            except Exception as e:
                                raise HTTPException(
                                    status_code=500,
                                    detail=f"终止外部训练进程 PID {pid} 失败：{e}",
                                )
                            deadline = time.time() + 5.0
                            while time.time() < deadline:
                                if not _pid_alive(pid):
                                    break
                                time.sleep(0.25)
                            if _pid_alive(pid):
                                raise HTTPException(
                                    status_code=500,
                                    detail=f"已发送终止指令，但外部进程 PID {pid} 尚未退出，请手动检查",
                                )
                        _PROC_CACHE.update({"ts": 0.0, "ok": False, "procs": []})
                        if ext.get("log"):
                            IGNORED_EXT_LOGS.add(ext["log"])
                        EXT.update({"active": False, "finished": time.time(),
                                    "eval": None, "seen": False, "pid": 0, "stale": False})
                        msg = (f"外部训练进程 PID {pid} 已退出，已释放锁定"
                               if state == "exited"
                               else f"已强制结束外部训练进程 PID {pid} 并释放锁定")
                        return {"ok": True, "kind": "external_killed", "pid": pid, "message": msg}
                    if ext.get("log"):
                        IGNORED_EXT_LOGS.add(ext["log"])
                    EXT.update({"active": False, "finished": time.time(),
                                "eval": None, "seen": False, "pid": 0, "stale": False})
                    return {"ok": True, "kind": "external",
                            "message": "未检测到进程 PID，已解除终端任务占用"}
                if expected_task_id is not None:
                    raise HTTPException(
                        status_code=409,
                        detail=f"目标训练任务 {expected_task_id} 已结束或不存在",
                    )
                return {"ok": True, "kind": "none", "message": "当前没有运行中的训练任务"}
        if web_active:
            kill_err = ""
            if proc is not None:
                if proc.poll() is None:
                    try:
                        if os.name == "nt":
                            res = subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                capture_output=True, text=True, timeout=15,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                            if res.returncode != 0 and proc.poll() is None:
                                kill_err = (res.stderr or res.stdout or f"taskkill exit {res.returncode}").strip()
                                try:
                                    proc.kill()
                                except Exception as ke:
                                    kill_err = f"{kill_err}; kill: {ke}" if kill_err else str(ke)
                        else:
                            proc.terminate()
                            try:
                                proc.wait(timeout=2.0)
                            except Exception:
                                proc.kill()
                    except Exception as e:
                        kill_err = str(e)
                        try:
                            proc.kill()
                        except Exception as ke:
                            kill_err = f"{kill_err}; kill: {ke}" if kill_err else str(ke)
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
                if proc.poll() is None:
                    detail = f"终止训练进程失败，进程 PID {getattr(proc, 'pid', '?')} 尚未退出"
                    if kill_err:
                        detail += f"：{kill_err}"
                    else:
                        detail += "，请手动检查"
                    raise HTTPException(status_code=500, detail=detail)
                TRAIN_EVENT.wait(timeout=3.0)
            else:
                TRAIN_EVENT.wait(timeout=5.0)
                with TRAIN_LOCK:
                    same_task = (_current_web_task_id() == target_tid)
                    still_active = bool(TRAIN["active"]) and same_task
                    late_proc = TRAIN.get("proc") if same_task else None
                if still_active or (late_proc is not None and late_proc.poll() is None):
                    raise HTTPException(
                        status_code=500,
                        detail="已发送停止指令，但训练任务尚未确认退出，请稍后重试或手动检查",
                    )
            return {"ok": True, "kind": "web", "task_id": target_tid, "message": "已停止训练任务"}
        return {"ok": True, "kind": "none", "message": "当前没有运行中的训练任务"}

    @app.post("/api/studio/stop")
    def studio_stop():
        return _stop_training(expected_task_id=None)

    @app.post("/api/studio/hot_update")
    def studio_hot_update(req: HotReq):
        if req.target not in TARGETS:
            raise HTTPException(status_code=400, detail="未知训练目标")
        with TRAIN_LOCK:
            if ctx.get("is_job_running") and ctx["is_job_running"]():
                raise HTTPException(status_code=409,
                                    detail="识别扫描进行中，不能热更新")
            if training_active():
                raise HTTPException(status_code=409,
                                    detail="训练进行中（含终端任务），不能热更新")
            old_act = _active_names(ctx)
            out, ev, actual_sha = _release_candidate(
                ctx, req.target, old_act, expected_model=req.expected_model,
            )
            act = dict(old_act)
            act[req.target] = out.name
            af = ctx["models"] / "active_models.json"
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            try:
                if af.exists():
                    shutil.copy2(af, POOL / "models" / f"active_{ts}.json")
                af.write_text(json.dumps(act, ensure_ascii=False, indent=1),
                              encoding="utf-8")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"写入权重指针失败: {e}")
            try:
                ctx["reload_pipe"]()
            except Exception as e:
                # 新权重加载失败：回滚指针并恢复旧权重，避免重启后仍指向坏模型
                try:
                    af.write_text(json.dumps(old_act, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
                    ctx["reload_pipe"]()
                except Exception:
                    pass
                raise HTTPException(status_code=500, detail=f"热重载失败，已回滚: {e}")
            rel_rec = EXP_STORE.record_release(
                target=req.target,
                prev_model=old_act.get(req.target) or UNKNOWN,
                new_model=out.name,
                new_sha256=actual_sha,
                exp_id=str(ev.get("exp_id") or UNKNOWN),
                action="hot_update",
            )
            # 候选已上线：清除本次训练的固定起点/输出，后续按新线上权重自动递增
            if TRAIN.get("target") == req.target:
                TRAIN["base"] = ""
                TRAIN["compare"] = ""
                TRAIN["out"] = ""
                TRAIN["mode"] = "finetune"
        return {"ok": True, "model": out.name, "active": act,
                "backup": str(POOL / "models"), "release_id": rel_rec["release_id"]}

    # ---------------- Batch 3：实验追溯、续训强校验与发布回滚 ----------------
    @app.get("/api/studio/experiments")
    def studio_experiments(target: str = "", limit: int = 50):
        if target and target not in TARGETS:
            raise HTTPException(status_code=400, detail=f"未知训练目标: {target}")
        return {"ok": True, "items": EXP_STORE.list_experiments(target=target, limit=limit)}

    @app.get("/api/studio/experiments/{exp_id}")
    def studio_experiment_detail(exp_id: str):
        rec = EXP_STORE.get_experiment(exp_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="实验记录不存在")
        return {"ok": True, "item": rec}

    @app.post("/api/studio/resume_check")
    def studio_resume_check(req: ResumeCheckReq):
        if req.target not in TARGETS:
            raise HTTPException(status_code=400, detail="未知训练目标")
        mode = req.mode if req.mode in ("finetune", "retrain") else "finetune"
        rinfo = _resume_info(ctx, req.target, mode=mode)
        use_epochs = req.epochs
        if rinfo and rinfo.get("total"):
            use_epochs = int(rinfo["total"])
        cfg = _train_cfg(ctx, req.target, mode=mode, epochs=use_epochs,
                         close_mosaic_pct=req.close_mosaic_pct, lr=req.lr)
        if rinfo and rinfo.get("base") and (ctx["models"] / rinfo["base"]).is_file():
            cfg["base"] = rinfo["base"]
        return EXP_STORE.check_resume_compatibility(
            target=req.target,
            mode=mode,
            rinfo=rinfo,
            current_cfg=cfg,
            pos_manifest=_pos_manifest(),
            neg_manifest=_neg_manifest(),
            split_file=SPLIT_FILE,
            models_dir=ctx["models"],
        )

    @app.get("/api/studio/releases")
    def studio_releases():
        act = _active_names(ctx)
        rows = EXP_STORE.list_releases()
        for r in rows:
            t = r.get("target") or ""
            nm = r.get("new_model") or ""
            pm_name = r.get("prev_model") or ""
            r["new_exists"] = bool(nm and nm != UNKNOWN and (ctx["models"] / nm).is_file())
            r["prev_exists"] = bool(pm_name and pm_name != UNKNOWN and (ctx["models"] / pm_name).is_file())
            r["is_current"] = bool(t in act and act.get(t) == nm)
        return {"ok": True, "active": act, "items": rows}

    @app.post("/api/studio/rollback")
    def studio_rollback(req: RollbackReq):
        rel = EXP_STORE.get_release(req.release_id)
        if rel is None:
            raise HTTPException(status_code=404, detail="发布记录不存在")
        target = rel.get("target") or ""
        if target not in TARGETS:
            raise HTTPException(status_code=400, detail="发布记录目标无效")
        target_model = rel.get("prev_model") or ""
        if not target_model or target_model == UNKNOWN:
            raise HTTPException(status_code=400, detail="该发布记录缺少可回滚的上一版本模型名（未知）")
        model_path = ctx["models"] / target_model
        compat_ok, compat_err = check_model_compatibility(target, model_path)
        if not compat_ok:
            raise HTTPException(status_code=400, detail=f"回滚目标校验失败：{compat_err}")
        with TRAIN_LOCK:
            if ctx.get("is_job_running") and ctx["is_job_running"]():
                raise HTTPException(status_code=409, detail="识别扫描进行中，不能回滚模型")
            if training_active():
                raise HTTPException(status_code=409, detail="训练进行中，不能回滚模型")
            old_act = _active_names(ctx)
            act = dict(old_act)
            act[target] = target_model
            af = ctx["models"] / "active_models.json"
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            try:
                if af.exists():
                    shutil.copy2(af, POOL / "models" / f"active_{ts}.json")
                af.write_text(json.dumps(act, ensure_ascii=False, indent=1), encoding="utf-8")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"写入权重指针失败: {e}")
            try:
                ctx["reload_pipe"]()
            except Exception as e:
                try:
                    af.write_text(json.dumps(old_act, ensure_ascii=False, indent=1), encoding="utf-8")
                    ctx["reload_pipe"]()
                except Exception:
                    pass
                raise HTTPException(status_code=500, detail=f"回滚重载失败，已恢复原权重: {e}")
            new_rel = EXP_STORE.record_release(
                target=target,
                prev_model=old_act.get(target) or UNKNOWN,
                new_model=target_model,
                new_sha256=file_sha256(model_path) or UNKNOWN,
                exp_id=str(rel.get("exp_id") or UNKNOWN),
                action="rollback",
                note=f"回滚自 {req.release_id}",
            )
        return {"ok": True, "target": target, "model": target_model, "active": act, "release_id": new_rel["release_id"]}

    class SplitManageReq(BaseModel):
        action: str
        scope: str = "both"
        val_ratio: float | None = None
        seed: int | None = None
        plan_digest: str | None = None

    @app.get("/api/studio/split/status")
    def studio_split_status():
        return {"ok": True, "split": _split_info(), "training_active": training_active()}

    @app.post("/api/studio/split/preview")
    def studio_split_preview(req: SplitManageReq):
        return _plan_split_operation(
            action=req.action,
            scope=req.scope,
            val_ratio=req.val_ratio,
            seed=req.seed,
        )

    @app.post("/api/studio/split/apply")
    def studio_split_apply(req: SplitManageReq):
        if training_active():
            raise HTTPException(
                status_code=409,
                detail="训练进行中，不能变更验证集切分，请等待训练结束或停止后再操作",
            )
        return _apply_split_operation(
            action=req.action,
            scope=req.scope,
            val_ratio=req.val_ratio,
            seed=req.seed,
            reason=f"manual:{req.action}",
            add_log=ctx.get("add_log"),
            expected_digest=req.plan_digest,
        )

    @app.post("/api/studio/split/update")
    def studio_split_update():
        if training_active():
            raise HTTPException(
                status_code=409,
                detail="训练进行中，不能更新考卷，请等待训练结束或停止后再操作",
            )
        return _update_split_incremental(reason="manual")

    # ---------------- Batch 4 任务中心只读适配器钩子 ----------------
    def _train_task_snapshot():
        with TRAIN_LOCK:
            active = bool(TRAIN["active"])
            cancelled = bool(TRAIN["cancelled"])
            target = TRAIN.get("target") or ""
            mode = TRAIN.get("mode") or "finetune"
            started = float(TRAIN.get("started") or 0.0)
            finished = float(TRAIN.get("finished") or 0.0)
            err = TRAIN.get("error") or ""
            epochs_total = int(TRAIN.get("epochs") or 0)
            exp_id = TRAIN.get("exp_id") or ""
            cm_pct = TRAIN.get("close_mosaic_pct")
            lr_val = TRAIN.get("lr")
            resume_val = bool(TRAIN.get("resume", False))
        retry_params = {
            "target": target,
            "mode": mode,
            "epochs": epochs_total or None,
            "close_mosaic_pct": cm_pct,
            "lr": lr_val,
            "resume": resume_val,
        } if target else {}
        if active:
            ep_rows = _epoch_rows(ctx, target, mode=mode, since=started) if target else []
            return {
                "task_id": exp_id or f"train_{target}_{mode}",
                "status": "stopping" if cancelled else "running",
                "target": target,
                "mode": mode,
                "processed": len(ep_rows),
                "total": epochs_total,
                "started": started,
                "finished": finished,
                "error": err,
                "external": False,
                "retry_params": retry_params,
            }
        ext = _scan_external()
        if ext.get("active"):
            return {
                "task_id": f"ext_{ext.get('pid') or 'train'}",
                "status": "running",
                "target": ext.get("target") or "",
                "mode": ext.get("mode") or "retrain",
                "processed": 0,
                "total": 0,
                "started": float(ext.get("started") or 0.0),
                "finished": 0.0,
                "error": "",
                "external": True,
                "retry_params": {},
            }
        if started > 0:
            st = "stopped" if "手动取消" in err else ("failed" if err else "done")
            return {
                "task_id": exp_id or f"train_{target}_{mode}",
                "status": st,
                "target": target,
                "mode": mode,
                "processed": epochs_total if st == "done" else 0,
                "total": epochs_total,
                "started": started,
                "finished": finished,
                "error": err,
                "external": False,
                "retry_params": retry_params,
            }
        return None

    _STUDIO_HOOKS["snapshot"] = _train_task_snapshot
    _STUDIO_HOOKS["cancel"] = lambda task_id=None: _stop_training(expected_task_id=task_id)

    # 首次升级自动执行一次（v1 -> v2：增量追加新增正样本并冻结 neg_val）
    try:
        _cur_split = _read_split_raw() or {}
        if SPLIT_FILE.exists() and (
            int(_cur_split.get("version") or 1) < 2
            or not bool(_cur_split.get("neg_val"))
        ):
            _res = _update_split_incremental(reason="auto_v1_to_v2")
            print(
                f"[studio] 考卷已自动增量更新至 v{_res['version']}："
                f"pos_val +{_res['added_pos']}（共 {_res['pos_val_count']}），"
                f"neg_val 冻结 {_res['neg_val_count']}（备份：{_res['backup']}）"
            )
    except Exception as _e:
        print(f"[studio] 自动更新考卷失败：{_e}")
