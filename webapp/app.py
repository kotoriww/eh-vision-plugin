# -*- coding: utf-8 -*-
"""EH 鞋履打标 Web 端：选文件夹/图片/压缩包 → CNN 打标 → 正/负样本移动并更新 json/csv。"""
import base64
import copy
import ctypes
import csv
import hashlib
import hmac
import io
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageFile, ImageOps
from pydantic import BaseModel

ImageFile.LOAD_TRUNCATED_IMAGES = True

# 原生崩溃（0xC0000005 等）时把线程栈打到 stderr，便于定位是哪个 C 扩展
import faulthandler  # noqa: E402

faulthandler.enable()

ROOT = Path(__file__).resolve().parents[1]
SCAN3 = ROOT / "scan3"
sys.path.insert(0, str(SCAN3))

import classify_to_train1 as ct  # noqa: E402
from roi_utils import foot_crop, letterbox  # noqa: E402
from pipeline_v2 import (BAG_ALIGN_ENABLED, align_bag_heel_results,
                          resolve_fish)  # noqa: E402
import traceback  # noqa: E402
import studio_api  # noqa: E402
import samples_api  # noqa: E402
import logs_api  # noqa: E402
import health_api  # noqa: E402
import tasks_api  # noqa: E402

import compression  # noqa: E402
from cache_maintenance import (
    DAY, GIB, atomic_cache_write, mark_cache_used, prune_cache, prune_compression_temps,
)

WEBAPP = Path(__file__).resolve().parent
WORK = WEBAPP / "work"
UPLOAD = WORK / "uploads"
TMP = WORK / "tmp"
THUMBS = WORK / "thumbs"
RECOVERY = WORK / "recovery"
IDLE_IMAGE_CACHE_AGE = 3 * DAY
PM_TEMP_LOCK = threading.Lock()
ACTIVE_PM_TEMP = set()
for d in (UPLOAD, TMP, THUMBS):
    d.mkdir(parents=True, exist_ok=True)


def _thumb_cache_path(path, size):
    """缩略图缓存按源文件路径命名：历史重开、服务重启后仍可直接复用。

    旧实现按每次扫描随机生成的 iid 命名，历史打开会换一批新 iid，
    导致所有缩略图缓存失效并重新从原图（SMB）解码，打开历史极慢。
    """
    key = os.path.normcase(os.path.abspath(str(path)))
    digest = hashlib.sha1(key.encode("utf-8", "surrogatepass")).hexdigest()[:24]
    return THUMBS / f"p{digest}_{size}.jpg"

TEST_MODE = os.environ.get("WEBAPP_TEST") == "1"

from state_db import StateDB, norm_path_key

STATE_DB_F = (WORK / "eh_state_test.db") if TEST_MODE else (WEBAPP / "eh_state.db")
STATE_DB = StateDB(STATE_DB_F)

SETTINGS_F = WEBAPP / "settings.json"
DEFAULT_SETTINGS = {
    "pos_root": str(ROOT / "正样本"),
    "neg_root": str(ROOT / "负样本"),
    "models_dir": str(ROOT / "models"),
    "compress_threshold_mb": 1.5,
    "compress_max_mb": 1.5,
    "api_token": "",
    "neg_reasons": [],
    "auth_username": "admin",
    "auth_password_hash": "",
    "auth_secret": "",
    "auth_token_version": 1,
}


def load_settings():
    s = dict(DEFAULT_SETTINGS)
    try:
        STATE_DB.migrate_settings_json(SETTINGS_F)
        data = STATE_DB.load_settings()
        if isinstance(data, dict):
            for k in s:
                if k in data and data[k] not in (None, ""):
                    s[k] = data[k]
    except Exception:
        pass
    return s


def save_settings(s):
    if TEST_MODE:
        return
    STATE_DB.save_settings(s)


SETTINGS = load_settings()
if TEST_MODE:
    POS_ROOT = WORK / "test_pos"
    NEG_ROOT = WORK / "test_neg"
else:
    POS_ROOT = Path(SETTINGS["pos_root"])
    NEG_ROOT = Path(SETTINGS["neg_root"])
POS_ROOT.mkdir(parents=True, exist_ok=True)
NEG_ROOT.mkdir(parents=True, exist_ok=True)

# 三段式新版：shoe_det + ns_cnn + attr_cnn；权重目录可在设置页切换
# pose 兜底已关闭：无检测框直接判为无鞋/跳过，避免负样本被兜底裁切污染
_models = Path(SETTINGS.get("models_dir") or (ROOT / "models"))
if not _models.is_dir():
    _models = ROOT / "models"
DEFAULT_ACTIVE = {"det": "shoe_det_v5_unverified.pt",
                  "gate": "ns_cnn_v14_unverified.pt",
                  "attr": "attr_cnn_v14_ft12_unverified.pt"}


def _active_models():
    """当前线上权重指针：active_models.json 优先，缺失/无效时回退旗舰默认。"""
    act = dict(DEFAULT_ACTIVE)
    try:
        data = json.loads((_models / "active_models.json").read_text(
            encoding="utf-8"))
        for k in act:
            v = data.get(k)
            if isinstance(v, str) and v and (_models / v).exists():
                act[k] = v
    except Exception:
        pass
    return act


def _active_paths():
    act = _active_models()
    return _models / act["det"], _models / act["gate"], _models / act["attr"]


MODEL_PREFIXES = {"det": ("shoe_det", "det_"),
                  "gate": ("ns_cnn", "ns_gate", "gate_"),
                  "attr": ("attr_cnn", "attr_")}


def _model_kind(name):
    """按文件名前缀判断权重属于检测器/门控/属性。"""
    n = str(name or "").lower()
    for kind, prefixes in MODEL_PREFIXES.items():
        if n.startswith(prefixes):
            return kind
    return ""


PIPE_LOCK = threading.RLock()
PIPE_WARM = threading.Event()


def _load_pipe():
    from pipeline_v2 import PipelineV2
    det, gate, attr = _active_paths()
    return PipelineV2.load(gate, attr, shoe_det_path=det)


def _start_pipe_warmup(pipe):
    """服务启动后后台静默预热，消化 CUDA/cuDNN 首次初始化开销。

    预热线程持有 PIPE_LOCK；首次扫描在 _process_batch 里等 PIPE_WARM，
    因此不会与预热抢卡，也不会出现首批特别慢。
    """
    PIPE_WARM.clear()

    def run():
        t0 = time.time()
        try:
            with PIPE_LOCK:
                pipe.warmup(8)
            print(f"pipe warmup done in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:
            print(f"pipe warmup skipped: {e}", flush=True)
        finally:
            PIPE_WARM.set()

    threading.Thread(target=run, daemon=True, name="pipe-warmup").start()


def _reload_pipe():
    """热更新后重新加载三段式模型（不重启服务），先彻底释放旧显存再加载新权重。"""
    global PIPE, MODEL_NAME
    import gc
    with PIPE_LOCK:
        old = PIPE
        PIPE = None
        del old
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        PIPE = _load_pipe()
        act = _active_models()
        MODEL_NAME = f"{act['det']} + {act['gate']} + {act['attr']}"
    _start_pipe_warmup(PIPE)
    return PIPE


_ACTIVE0 = _active_models()
_missing0 = [f"{k}={_ACTIVE0[k]}" for k in ("det", "gate", "attr")
             if not (_models / _ACTIVE0[k]).exists()]
if _missing0:
    raise RuntimeError(f"缺少三段式激活权重（{_models}）：{', '.join(_missing0)}")
PIPE = _load_pipe()
_start_pipe_warmup(PIPE)
MODEL_NAME = f"{_ACTIVE0['det']} + {_ACTIVE0['gate']} + {_ACTIVE0['attr']}"

ARCHIVE_EXTS = {".zip", ".rar", ".7z"}
MAX_ITEMS = 20_000
BATCH = 12
ITEMS = {}
ITEMS_LOCK = threading.Lock()
JOBS = {}
JOBS_LOCK = threading.Lock()
CURRENT_JOB = None
MAX_HISTORY = 10
HISTORY_F = (WORK / "history_test.json") if TEST_MODE else (WEBAPP / "history.json")
HISTORY_LOCK = threading.Lock()
CURRENT_SESSION = None
DRAFTS_F = (WORK / "drafts_test.json") if TEST_MODE else (WEBAPP / "drafts.json")
DRAFT_LOCK = threading.RLock()
_DRAFT_CACHE = {}
DRAFT_IO_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="draft-io")
_DRAFT_LATEST = None
_DRAFT_VERSION = 0
_DRAFT_LATEST_LOCK = threading.Lock()
LOGS = logs_api.LogStore(
    WORK / ("activity_logs_test.jsonl" if TEST_MODE else "activity_logs.jsonl"),
    now_str=lambda: time.strftime("%Y-%m-%d %H:%M:%S"),
    db=STATE_DB,
)

@asynccontextmanager
async def _lifespan(_app):
    stopped = threading.Event()
    if not TEST_MODE:
        threading.Thread(target=_work_cache_worker, args=(stopped,), daemon=True,
                         name="web-cache-maintenance").start()
    try:
        yield
    finally:
        stopped.set()
        try:
            STATE_DB.checkpoint("TRUNCATE")
        except Exception:
            pass


app = FastAPI(title="EH 鞋履打标工作台", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=str(WEBAPP / "static")), name="static")


@app.middleware("http")
async def _global_error_logger(request: Request, call_next):
    """全局错误兜底：记录所有未捕获 500 异常及关键接口错误（423/500/503）。"""
    path = request.url.path
    scope = "samples" if path.startswith("/api/samples") else "tag"
    try:
        resp = await call_next(request)
    except Exception as exc:
        if not path.startswith("/api/logs"):
            tb_lines = [l.strip() for l in traceback.format_exc().splitlines() if l.strip()][-8:]
            LOGS.add(scope, "system", "error",
                     f"接口未捕获异常：{request.method} {path}",
                     summary=f"{type(exc).__name__}: {exc}",
                     stats={"方法": request.method, "状态码": 500},
                     details=tb_lines)
        raise
    if path.startswith("/api/") and not path.startswith("/api/logs"):
        sc = resp.status_code
        if sc >= 500 or sc == 423:
            lv = "error" if sc >= 500 else "warn"
            LOGS.add(scope, "system", lv,
                     f"接口返回异常（{sc}）：{request.method} {path}",
                     summary="清单被占用/锁定" if sc == 423 else f"HTTP {sc} 服务端错误",
                     stats={"方法": request.method, "状态码": sc, "路径": path})
    return resp


_AUTH_COOKIE_NAME = "eh_session"
_AUTH_SESSION_TTL = 7 * 86400
_AUTH_PBKDF2_ITERS = 600_000
_AUTH_PASSWORD_MIN = 8
_AUTH_FAIL_WINDOW = 300.0
_AUTH_FAIL_MAX = 8
_AUTH_FAILS = {}
_AUTH_LOCK = threading.Lock()


def _auth_username() -> str:
    u = str(SETTINGS.get("auth_username") or "admin").strip()
    return u or "admin"


def _auth_has_password() -> bool:
    return bool(str(SETTINGS.get("auth_password_hash") or "").strip())


def _auth_token_version() -> int:
    try:
        return max(1, int(SETTINGS.get("auth_token_version") or 1))
    except Exception:
        return 1


def _auth_secret() -> str:
    sec = str(SETTINGS.get("auth_secret") or "").strip()
    if not sec:
        sec = secrets.token_hex(32)
        SETTINGS["auth_secret"] = sec
        save_settings(SETTINGS)
    return sec


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _AUTH_PBKDF2_ITERS)
    return f"pbkdf2_sha256${_AUTH_PBKDF2_ITERS}${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters_s, salt_hex, dk_hex = str(stored or "").split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iters = int(iters_s)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
        got = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iters)
        return hmac.compare_digest(got, expected)
    except Exception:
        return False


def _issue_session_token() -> str:
    payload = json.dumps({
        "u": _auth_username(),
        "v": _auth_token_version(),
        "exp": int(time.time()) + _AUTH_SESSION_TTL,
    }, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    body = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    sig = hmac.new(_auth_secret().encode("utf-8"), body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def _verify_session_token(token: str) -> bool:
    secret = SETTINGS.get("auth_secret")
    if not token or len(token) > 1024 or not secret or not _auth_has_password():
        return False
    try:
        body, sig = str(token).split(".", 1)
        expected_sig = hmac.new(
            secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return False
        pad = "=" * (-len(body) % 4)
        data = json.loads(base64.urlsafe_b64decode((body + pad).encode("ascii")).decode("utf-8"))
        if int(data.get("exp") or 0) <= int(time.time()):
            return False
        if int(data.get("v") or 0) != _auth_token_version():
            return False
        if str(data.get("u") or "") != _auth_username():
            return False
        return True
    except Exception:
        return False


def _set_auth_cookie(resp: JSONResponse, request: Request) -> None:
    resp.headers["Cache-Control"] = "no-store"
    resp.set_cookie(
        key=_AUTH_COOKIE_NAME,
        value=_issue_session_token(),
        max_age=_AUTH_SESSION_TTL,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="lax",
        path="/",
    )


def _is_web_authenticated(request: Request) -> bool:
    if TEST_MODE:
        return True
    return _verify_session_token(request.cookies.get(_AUTH_COOKIE_NAME, ""))


def _validate_username(raw: str) -> str:
    u = str(raw or "").strip()
    if not u:
        raise HTTPException(status_code=400, detail="账号不能为空")
    if len(u) > 64 or any(ch.isspace() or ord(ch) < 32 for ch in u):
        raise HTTPException(status_code=400, detail="账号长度需为 1–64 位，且不能包含空格或控制字符")
    return u


def _validate_password(raw: str) -> str:
    p = str(raw or "")
    if len(p) < _AUTH_PASSWORD_MIN:
        raise HTTPException(status_code=400, detail=f"密码至少需要 {_AUTH_PASSWORD_MIN} 位")
    if len(p) > 128:
        raise HTTPException(status_code=400, detail="密码不能超过 128 位")
    return p


@app.middleware("http")
async def _web_auth_guard(request: Request, call_next):
    """单用户 Web 会话鉴权：放行前端壳、/api/auth/*、/api/status 及带 Token 的 /api/pm/*。"""
    path = request.url.path
    if path.startswith("/api/pm/"):
        try:
            verify_pm_token(request.headers.get("authorization", ""))
        except HTTPException as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        return await call_next(request)
    if TEST_MODE:
        return await call_next(request)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        own_origin = f"{request.url.scheme}://{request.url.netloc}"
        if origin and origin.lower() != own_origin.lower():
            return JSONResponse({"detail": "请求来源与当前工作台不一致"}, status_code=403)
    if (
        path in ("/", "/samples", "/logs", "/favicon.ico", "/api/status")
        or path.startswith("/static/")
        or path.startswith("/api/auth/")
    ):
        return await call_next(request)
    if _is_web_authenticated(request):
        return await call_next(request)
    return JSONResponse(
        status_code=401,
        content={
            "detail": "请先登录",
            "auth_required": True,
            "needs_setup": not _auth_has_password(),
        },
    )


class ScanReq(BaseModel):
    path: str


class SettingsReq(BaseModel):
    pos_root: str
    neg_root: str
    compress_threshold_mb: float
    compress_max_mb: float
    # 模型目录与三段式权重：留空表示保持当前
    models_dir: str = ""
    det: str = ""
    gate: str = ""
    attr: str = ""


class ReasonsReq(BaseModel):
    reasons: List[str]


class UndoReq(BaseModel):
    id: str


class MoveItem(BaseModel):
    id: str
    action: str
    h: str = ""
    t: str = ""
    c: str = ""
    # 鱼嘴三态：1=鱼嘴，0=非鱼嘴，-1=未知/遮挡（跳过该头训练）
    fish: int = -1
    g: bool = False
    skip: bool = False
    reason: str = ""
    boxes: List[List[float]] = []
    neg_boxes: List[List[float]] = []
    orig_boxes: List[List[float]] = []
    changed: bool = False
    box_refined: bool = False
    hard_example: bool = False
    det_hard_example: bool = False
    # 批量复制正样本时的“背影/遮挡”防呆：模型原始概率 + 是否启用保护
    base_prob: float = -1.0
    fish_prob: float = -1.0
    guard: bool = False


class MoveReq(BaseModel):
    items: List[MoveItem]
    default_reason: str = ""
    on_conflict: str = "rename"


class DraftItem(BaseModel):
    id: str
    boxes: List[List[float]] = []
    neg_boxes: List[List[float]] = []
    h: str = ""
    t: str = ""
    c: str = ""
    fish: int = -1
    g: bool = False
    box_refined: bool = False
    changed: bool = True


class DraftReq(BaseModel):
    items: List[DraftItem] = []


class HistorySyncReq(BaseModel):
    adjustments: dict = {}
    selected: List[str] = []


class SplitPersonReq(BaseModel):
    id: str
    force: bool = False


class CropPersonReq(BaseModel):
    id: str
    boxes: List[List[float]] = []
    base_w: int = 0
    base_h: int = 0


class UndoSplitReq(BaseModel):
    id: str


def load_rgb(path):
    with Image.open(path) as im:
        im.load()
        return ImageOps.exif_transpose(im).convert("RGB")


SCAN_DRAFT_MIN_SIDE = 1200


def _draft_scale(w, h, min_side=SCAN_DRAFT_MIN_SIDE):
    """选择 1/2、1/4、1/8 解码缩放：缩放后短边仍需 >= min_side，避免细节丢失。"""
    scale = 1
    for s in (2, 4, 8):
        if min(w // s, h // s) >= min_side:
            scale = s
        else:
            break
    return scale


def load_rgb_scan(path):
    """扫描识别专用：JPEG 解码层 draft 降采样，返回 (RGB 图, 原图转正后尺寸)。

    Pillow 的 draft 按 1/2、1/4、1/8 降采样，且目标尺寸不能超过原图。
    这里只在缩放后短边仍 >=1200 时启用，避免 3000×2000 这类图片
    降到 1500×1000 后丢掉鞋跟/鞋型细节。返回原图尺寸用于把检测框
    缩放回原始像素坐标，保证画框/训练标注不偏移。
    """
    with Image.open(path) as im:
        raw_w, raw_h = im.size
        try:
            orient = int(im.getexif().get(0x0112, 1) or 1)
        except Exception:
            orient = 1
        scale = _draft_scale(raw_w, raw_h)
        if scale > 1:
            im.draft("RGB", (max(1, raw_w // scale), max(1, raw_h // scale)))
        im.load()
        if orient in (2, 3, 4, 5, 6, 7, 8):
            im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
    ow, oh = (raw_h, raw_w) if orient in (5, 6, 7, 8) else (raw_w, raw_h)
    return im, (ow, oh)


def safe_name(name: str) -> str:
    name = Path(name).name.strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = name.rstrip(" .")
    return name or "image.jpg"


def safe_component(s: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", s).strip() or "未命名"


def unique_path(folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    if not p.exists():
        return p
    stem, suffix = p.stem, p.suffix
    n = 2
    while (folder / f"{stem}_{n}{suffix}").exists():
        n += 1
    return folder / f"{stem}_{n}{suffix}"


# 大图压缩/裁剪/移动统一串行：17MB 级原图解码+压缩很吃内存，
# 并发执行会成倍放大峰值，且 UI 可能对同一张图重复提交移动。
FILE_OP_LOCK = threading.Lock()


def reserve_dst(folder: Path, name: str) -> Path:
    """在目标目录独占创建占位文件，返回可用路径（同名时自动加序号）。"""
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    n = 2
    while True:
        try:
            fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return p
        except FileExistsError:
            p = folder / f"{Path(name).stem}_{n}{Path(name).suffix}"
            n += 1


def run_batch_copy(pending, threshold_mb, max_mb):
    """进程内轻量并发（最多 4 线程）复制并压缩，返回与 pending 等长的结果列表。

    使用线程池而非进程池，避免 Windows 下重复导入主模块和加载模型；
    控制并发度为 4，兼顾吞吐提速与大图解码内存峰值。
    """
    n = len(pending)
    outcomes = [None] * n
    if n <= 1:
        for i, p in enumerate(pending):
            try:
                dst, cstat = compression.process_copy(
                    str(p["src"]), str(p["target"]), threshold_mb, max_mb)
                outcomes[i] = {"ok": True, "dst": Path(dst), "cstat": cstat}
            except Exception as e:
                outcomes[i] = {"ok": False, "error": str(e)}
        return outcomes

    def _one(idx_p):
        i, p = idx_p
        try:
            dst, cstat = compression.process_copy(
                str(p["src"]), str(p["target"]), threshold_mb, max_mb)
            return i, {"ok": True, "dst": Path(dst), "cstat": cstat}
        except Exception as e:
            return i, {"ok": False, "error": str(e)}

    workers = min(max(4, min(8, os.cpu_count() or 4)), n)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, res in pool.map(_one, enumerate(pending)):
            outcomes[i] = res
    return outcomes


def run_batch_compress(paths, threshold_mb, max_mb):
    """正样本原地保存：并发压缩已归档图片，返回与 paths 等长的 (dst, cstat)。"""
    n = len(paths)
    outcomes = [None] * n
    if n <= 1:
        for i, p in enumerate(paths):
            try:
                outcomes[i] = compression.compress_file(str(p), threshold_mb, max_mb)
            except Exception as e:
                outcomes[i] = (str(p), {"error": str(e)})
        return outcomes

    def _one(idx_p):
        i, p = idx_p
        try:
            return i, compression.compress_file(str(p), threshold_mb, max_mb)
        except Exception as e:
            return i, (str(p), {"error": str(e)})

    workers = min(max(4, min(8, os.cpu_count() or 4)), n)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, res in pool.map(_one, enumerate(paths)):
            outcomes[i] = res
    return outcomes


def remove_pos_keys(keys):
    """批量删除正样本根清单条目（PNG 转 JPG 后旧键需要移除）。"""
    keys = [k for k in keys if k]
    if not keys:
        return None
    with POS_MANIFEST_LOCK:
        try:
            data = read_pos_manifest()
            idx = {_pos_norm(k): k for k in data}
            for k in keys:
                real = idx.get(_pos_norm(k))
                if real:
                    data.pop(real, None)
            write_pos_manifest(data)
            return None
        except Exception as e:
            return str(e)


ARCHIVE_VERSION = "v2"
ARCHIVE_CACHE_PATTERN = r".+_[0-9a-f]{10}"
ARCHIVE_CACHE_MARKERS = (".archive_cache", ".extract_meta_v4.json", f".extracted_{ARCHIVE_VERSION}")


def _clean_rel(name):
    """压缩包内相对路径：去掉绝对/回退段，逐段清洗非法字符。"""
    parts = []
    for part in Path(str(name).replace("\\", "/")).parts:
        if part in ("", ".", "..") or part.startswith("/"):
            continue
        parts.append(safe_component(part))
    return Path(*parts) if parts else None


def _archive_cache_dir(archive: Path) -> Path:
    key = hashlib.md5((str(Path(archive).resolve()) + "|" + ARCHIVE_VERSION)
                      .encode("utf-8", "ignore")).hexdigest()[:10]
    return TMP / f"{Path(archive).stem}_{key}"


def _find_7z():
    """优先查找项目内置 runtime/7z/7z.exe，其次查找系统 7-Zip，用于兼容 RAR5 / 7z 解压。"""
    local_candidates = (
        ROOT / "runtime" / "7z" / "7z.exe",
        ROOT / "runtime" / "7z" / "7za.exe",
        ROOT / "runtime" / "7z.exe",
    )
    for p in local_candidates:
        if p.is_file():
            return str(p)
    found = shutil.which("7z") or shutil.which("7za")
    if found:
        return found
    for p in (r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if Path(p).is_file():
            return p
    return ""


def _force_read_zip_entry(z, info) -> bytes:
    """强制读取 zip 条目：忽略 CRC-32 校验失败，流损坏时也尽可能保留已解码字节。"""
    buf = bytearray()
    try:
        with z.open(info) as f:
            if hasattr(f, "_expected_crc"):
                f._expected_crc = None
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                buf.extend(chunk)
    except Exception:
        pass
    return bytes(buf)


def _decode_console(raw) -> str:
    """兼容 Windows 中文控制台（GB18030/GBK）与 UTF-8 输出解码。"""
    if not raw:
        return ""
    if isinstance(raw, str):
        return raw
    for enc in ("utf-8", "gb18030", "mbcs"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


def _inspect_corrupt_extracted(out: Path, log_text: str = ""):
    """保留 7z/tar 解压出的非空 CRC 异常文件，仅清理 0 字节空文件；返回 (强制保留列表, 空文件跳过列表)。"""
    crc_kept, skipped = [], []
    seen_kept, seen_skip = set(), set()
    for p in list(out.rglob("*")):
        if not p.is_file():
            continue
        try:
            if p.stat().st_size == 0:
                rel = p.relative_to(out).as_posix()
                p.unlink(missing_ok=True)
                if rel not in seen_skip:
                    seen_skip.add(rel)
                    skipped.append(rel)
        except Exception:
            pass
    if log_text:
        pats = (
            r"(?:CRC Failed|Data Error|Headers Error|CRC\s*校验(?:失败|错误)|数据错误)[^:\r\n]*[:：]\s*(.+)",
            r"^\s*(.+?)\s*[-—]\s*(?:CRC\s*(?:Failed|Error|校验(?:失败|错误))|Data Error|数据错误)",
        )
        matched_rels = []
        for pat in pats:
            for m in re.findall(pat, log_text, flags=re.IGNORECASE | re.MULTILINE):
                rel = m.strip().strip('"').replace("\\", "/").lstrip("/")
                if rel:
                    matched_rels.append(rel)
        for rel in matched_rels:
            if rel in seen_skip or rel in seen_kept:
                continue
            cand = out / rel
            if cand.is_file() and cand.stat().st_size > 0:
                seen_kept.add(rel)
                crc_kept.append(rel)
            else:
                seen_skip.add(rel)
                skipped.append(rel)
    return crc_kept, skipped


def _emit_archive_report(aname: str, suf: str, ok_n: int, crc_kept: list,
                         bad_files: list, partial_err: str, warnings=None,
                         from_cache: bool = False):
    crc_n = len(crc_kept)
    fail_n = len(bad_files)
    total_n = ok_n + fail_n
    log_details = ([f"[CRC强制保留] {f}" for f in crc_kept]
                   + [f"[读取失败/跳过] {f}" for f in bad_files])
    if partial_err:
        log_details.append(f"[解压输出] {partial_err}")
    stats = {
        "压缩包": aname,
        "格式": suf.upper().lstrip("."),
        "总数量": total_n,
        "读取成功": ok_n,
        "CRC强制保留": crc_n,
        "读取失败": fail_n,
    }
    cache_tag = "（缓存）" if from_cache else ""
    if crc_kept or bad_files or partial_err:
        LOGS.add("tag", "archive", "warn", f"压缩包存在 CRC/异常{cache_tag}：{aname}",
                 summary=f"总计 {total_n} 张 · 读取成功 {ok_n}（含 CRC 强制保留 {crc_n}）· 读取失败 {fail_n}",
                 stats=stats, details=log_details)
    elif not from_cache:
        LOGS.add("tag", "archive", "info", f"压缩包解压完成：{aname}",
                 summary=f"总计 {total_n} 张 · 全部读取成功",
                 stats=stats)
    if warnings is not None:
        parts = []
        if crc_kept:
            parts.append(f"{crc_n} 个 CRC/校验异常文件已强制解压保留（如 {crc_kept[0]}）")
        if bad_files:
            parts.append(f"跳过 {fail_n} 个空/无法解码文件（如 {bad_files[0]}）")
        if parts:
            warnings.append(f"{aname}: {'；'.join(parts)}，共保留 {ok_n} 张图片")
        elif partial_err:
            warnings.append(
                f"{aname}: 解压存在部分异常，已强制保留解压出的 {ok_n} 张图片")


def extract_archive_entries(archive: Path, out_dir: Path = None, warnings=None,
                            archive_name: str = None):
    """解压并保留包内目录结构；遇 CRC 错误仍强制保留已解压图片，仅跳过完全无法读出数据的 0 字节条目。"""
    archive = Path(archive)
    aname = archive_name or archive.name
    suf = archive.suffix.lower()
    use_cache = out_dir is None
    out = Path(out_dir) if out_dir is not None else _archive_cache_dir(archive)
    marker = out / f".extracted_{ARCHIVE_VERSION}"
    meta_f = out / ".extract_meta_v4.json"
    try:
        st = archive.stat()
        sig = [int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        sig = None
    if use_cache and meta_f.is_file():
        try:
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
        except Exception:
            meta = None
        if isinstance(meta, dict) and (sig is None or meta.get("sig") == sig):
            extracted = sorted([(p, p.relative_to(out).as_posix())
                                for p in out.rglob("*")
                                if p.is_file() and p.suffix.lower() in ct.EXTS and p.stat().st_size > 0])
            _emit_archive_report(
                aname, suf, len(extracted),
                list(meta.get("crc_kept") or []),
                list(meta.get("bad_files") or []),
                str(meta.get("partial_err") or ""),
                warnings=warnings, from_cache=True,
            )
            return extracted
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    if use_cache:
        (out / ARCHIVE_CACHE_MARKERS[0]).touch()
    crc_kept = []
    bad_files = []
    partial_err = ""
    if suf == ".zip":
        import zipfile
        try:
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    if info.is_dir() or Path(info.filename).suffix.lower() not in ct.EXTS:
                        continue
                    rel = _clean_rel(info.filename)
                    if rel is None:
                        continue
                    dst = out / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        data = z.read(info)
                        if not data:
                            bad_files.append(rel)
                            continue
                        dst.write_bytes(data)
                    except Exception:
                        data = _force_read_zip_entry(z, info)
                        if data:
                            dst.write_bytes(data)
                            crc_kept.append(rel)
                        else:
                            dst.unlink(missing_ok=True)
                            bad_files.append(rel)
                        continue
        except Exception as e:
            LOGS.add("tag", "archive", "error", f"ZIP 打开失败：{aname}",
                     summary=str(e),
                     stats={"压缩包": aname, "格式": "ZIP", "总数量": 0, "读取成功": 0, "读取失败": 0},
                     details=[str(e)])
            raise
    else:
        sevenz = _find_7z()
        if sevenz:
            r = subprocess.run(
                [sevenz, "x", "-y", "-sccUTF-8", f"-o{out}", str(archive)],
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if r.returncode != 0:
                err_txt = _decode_console(r.stderr)
                out_txt = _decode_console(r.stdout)
                log_all = err_txt + "\n" + out_txt
                crc_kept, bad_files = _inspect_corrupt_extracted(out, log_all)
                partial_err = (err_txt or out_txt).strip()[:200]
                # 防止单文件异常导致后续文件漏解：枚举包内清单并对未解出的图片逐个补解
                try:
                    rl = subprocess.run(
                        [sevenz, "l", "-slt", "-sccUTF-8", str(archive)],
                        capture_output=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    all_imgs = []
                    for line in _decode_console(rl.stdout).splitlines():
                        if line.startswith("Path = "):
                            rel = line[7:].strip().replace("\\", "/").lstrip("/")
                            if rel and Path(rel).suffix.lower() in ct.EXTS:
                                all_imgs.append(rel)
                    have_ok = {p.relative_to(out).as_posix().lower()
                               for p in out.rglob("*")
                               if p.is_file() and p.stat().st_size > 0}
                    missing = [rel for rel in all_imgs if rel.lower() not in have_ok]
                    still_bad = []
                    for rel in missing[:60]:
                        rr = subprocess.run(
                            [sevenz, "x", "-y", "-sccUTF-8", f"-o{out}", str(archive), rel],
                            capture_output=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                        cand = out / rel
                        if cand.is_file() and cand.stat().st_size > 0:
                            if rr.returncode != 0 and rel not in crc_kept:
                                crc_kept.append(rel)
                        else:
                            if cand.is_file():
                                try:
                                    cand.unlink()
                                except Exception:
                                    pass
                            still_bad.append(rel)
                    if len(missing) > 60:
                        still_bad.extend(missing[60:])
                    bad_files = still_bad
                except Exception:
                    pass
        else:
            r = subprocess.run(
                ["tar", "-xf", str(archive), "-C", str(out)],
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if r.returncode != 0:
                err_txt = _decode_console(r.stderr)
                out_txt = _decode_console(r.stdout)
                crc_kept, bad_files = _inspect_corrupt_extracted(out, err_txt + "\n" + out_txt)
                hint = "（如为 RAR5 压缩包，请安装 7-Zip）" if suf == ".rar" else ""
                partial_err = f"{(err_txt or out_txt).strip()[:200]}{hint}"
    extracted = sorted([(p, p.relative_to(out).as_posix())
                        for p in out.rglob("*")
                        if p.is_file() and p.suffix.lower() in ct.EXTS and p.stat().st_size > 0])
    ok_n = len(extracted)
    crc_n = len(crc_kept)
    fail_n = len(bad_files)
    total_n = ok_n + fail_n
    if partial_err and not extracted:
        log_details = ([f"[CRC强制保留] {f}" for f in crc_kept]
                       + [f"[读取失败/跳过] {f}" for f in bad_files]
                       + [f"[解压输出] {partial_err}"])
        LOGS.add("tag", "archive", "error", f"压缩包解压失败：{aname}",
                 summary=f"总计 {total_n} 张 · 成功 0 · 失败 {fail_n} · {partial_err}",
                 stats={"压缩包": aname, "格式": suf.upper().lstrip("."),
                        "总数量": total_n, "读取成功": 0, "CRC强制保留": crc_n, "读取失败": fail_n},
                 details=log_details)
        raise RuntimeError(f"{suf.upper()} 解压失败: {partial_err}")
    _emit_archive_report(aname, suf, ok_n, crc_kept, bad_files, partial_err,
                         warnings=warnings, from_cache=False)
    if use_cache and extracted:
        marker.write_text("ok", encoding="utf-8")
        try:
            meta_f.write_text(json.dumps({
                "sig": sig,
                "crc_kept": crc_kept,
                "bad_files": bad_files,
                "partial_err": partial_err,
            }, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return extracted


def extract_archive(archive: Path):
    return [p for p, _rel in extract_archive_entries(archive)]


def _strip_seq_suffix(stem: str) -> str:
    """去掉文件名末尾序号：_001 / _012 / (1) 等，用于未分组前缀聚类。"""
    s = stem
    for _ in range(2):
        t = re.sub(r"[\s_\-]*\(\d+\)$", "", s)
        t = re.sub(r"[\s_\-]+\d{1,5}$", "", t)
        if t == s:
            break
        s = t
    return s.strip() or stem


def folder_bag_key(p: Path) -> str:
    """普通目录：父文件夹路径；未分组公共目录按文件名前缀再聚类。"""
    p = Path(p)
    parent = p.parent
    if any(part == "未分组" for part in parent.parts):
        return f"{parent.resolve()}|{_strip_seq_suffix(p.stem)}"
    return str(parent.resolve())


def archive_bag_key(archive: Path, internal_rel: str) -> str:
    """压缩包：完整路径 + 包内最末级子目录；根目录图片只用压缩包路径。"""
    parent = Path(str(internal_rel).replace("\\", "/")).parent
    last = "" if str(parent) in ("", ".") else parent.name
    a = str(Path(archive).resolve())
    return f"{a}|{last}" if last else a


def name_prefix(name: str) -> str:
    """取文件夹 / 压缩包名称前 25 个字符，作为复制时的文件名前缀。"""
    return safe_component(name)[:25]


def collect_folder(path: str, progress=None, should_stop=None):
    root = Path(path)
    if not root.exists() or not root.is_dir():
        raise RuntimeError("文件夹不存在")
    work_root = WORK.resolve()
    entries, archives = [], []
    found = 0
    for dirpath, dirnames, filenames in os.walk(path):
        if should_stop and should_stop():
            return [], []
        if Path(os.path.abspath(dirpath)).is_relative_to(work_root):
            dirnames[:] = []
            continue
        for fn in filenames:
            if should_stop and should_stop():
                return [], []
            suf = os.path.splitext(fn)[1].lower()
            if suf in ct.EXTS:
                p = Path(dirpath) / fn
                entries.append((p, Path(dirpath).name, folder_bag_key(p)))
                found += 1
                if progress and found % 20 == 0:
                    progress(found)
            elif suf in ARCHIVE_EXTS:
                archives.append(Path(dirpath) / fn)
    if progress:
        progress(found)
    root_p = Path(path)
    warnings = []
    for a in archives:
        if should_stop and should_stop():
            return [], []
        try:
            parent_rel = a.parent.relative_to(root_p).as_posix()
        except Exception:
            parent_rel = ""
        if parent_rel == ".":
            parent_rel = ""
        arch_dir = f"{parent_rel}/{a.name}" if parent_rel else a.name
        try:
            for q, rel in extract_archive_entries(a, warnings=warnings):
                entries.append((q, a.stem, archive_bag_key(a, rel), arch_dir))
        except Exception as e:
            warnings.append(f"{a.name}: {e}")
        if progress:
            progress(len(entries))
    seen, out = set(), []
    for entry in sorted(entries, key=lambda x: str(x[0]).lower()):
        key = str(entry[0]).lower()
        if key not in seen:
            seen.add(key); out.append(entry)
    if len(out) > MAX_ITEMS:
        warnings.append(f"图片过多，仅取前 {MAX_ITEMS} 张")
        out = out[:MAX_ITEMS]
    return out, warnings


def _scan_folder_tree(root, items):
    """给扫描项写入相对目录，并返回文件夹树（含压缩包虚拟节点与递归图片数），供前端逐层浏览。"""
    root_p = Path(root) if root is not None else None
    counts = {}
    for it in items:
        rel = str(it.get("dir") or "").strip("/")
        if not rel and root_p is not None:
            try:
                rel = Path(it["path"]).parent.relative_to(root_p).as_posix()
            except Exception:
                rel = ""
        if rel == ".":
            rel = ""
        it["dir"] = rel
        if not rel:
            continue
        parts = rel.split("/")
        for i in range(1, len(parts) + 1):
            key = "/".join(parts[:i])
            counts.setdefault(key, {"total": 0, "direct": 0})["total"] += 1
        counts[rel]["direct"] += 1
    out = []
    for rel, c in counts.items():
        out.append({"rel": rel, "name": rel.rsplit("/", 1)[-1],
                    "depth": rel.count("/") + 1,
                    "total": c["total"], "direct": c["direct"]})
    out.sort(key=lambda x: x["rel"].lower())
    return out


def clear_items():
    with ITEMS_LOCK:
        ITEMS.clear()


def add_items(entries, source):
    out = []
    with ITEMS_LOCK:
        for entry in entries:
            p, group = entry[0], entry[1]
            bag = entry[2] if len(entry) > 2 else ""
            vdir = entry[3] if len(entry) > 3 else ""
            group = safe_component(group) if group else ""
            iid = uuid.uuid4().hex
            it = {"id": iid, "name": p.name, "path": str(p), "source": source,
                  "group": group, "dir": vdir, "bag": bag,
                  "prefix": name_prefix(group) if group else "",
                  "moved": False, "result": None}
            ITEMS[iid] = it
            out.append(it)
    return out


class Job:
    def __init__(self, mode: str):
        self.id = uuid.uuid4().hex
        self.mode = mode
        self.session_id = (CURRENT_SESSION or {}).get("id")
        self.phase = "collecting"
        self.total = 0
        self.found = 0
        self.processed = 0
        self.status = "running"
        self.error = ""
        self.warnings = []
        self.items = []
        self.folders = []
        self.bag_stats = {}
        self.cancelled = False
        self.worker_running = False
        self.t0 = time.time()
        self.elapsed = 0.0
        self.lock = threading.Lock()

    def set_found(self, n: int):
        with self.lock:
            self.found = n

    def set_folders(self, folders):
        with self.lock:
            self.folders = list(folders or [])

    def add_warning(self, w: str):
        with self.lock:
            self.warnings.append(w)

    def begin_processing(self, total: int):
        with self.lock:
            self.phase = "processing"
            self.total = total

    def push(self, results):
        with self.lock:
            self.items.extend(results)
            if len(self.items) > self.processed:
                self.processed = len(self.items)

    def advance(self, n=1):
        """实时推进已识别进度（不等待同组对齐 flush，避免进度条停顿）。"""
        with self.lock:
            self.processed += max(0, int(n))
            if self.total > 0 and self.processed > self.total:
                self.processed = self.total

    def finish(self):
        with self.lock:
            self.elapsed = time.time() - self.t0
            self.status = "cancelled" if self.cancelled else "done"
            self.phase = "done"

    def fail(self, msg: str):
        with self.lock:
            self.elapsed = time.time() - self.t0
            self.status = "error"
            self.error = msg

    def snapshot(self, after: int):
        with self.lock:
            elapsed = (time.time() - self.t0
                       if self.status == "running" else self.elapsed)
            return {"ok": True, "mode": self.mode, "status": self.status,
                    "phase": self.phase, "total": self.total, "found": self.found,
                    "processed": self.processed, "items": self.items[after:],
                    "elapsed": round(max(0.0, elapsed), 1),
                    "folders": list(self.folders),
                    "warnings": list(self.warnings), "error": self.error,
                    "bag_stats": dict(self.bag_stats)}


def create_job(mode: str):
    global CURRENT_JOB
    job = Job(mode)
    with JOBS_LOCK:
        JOBS[job.id] = job
        CURRENT_JOB = job
        if len(JOBS) > 6:
            for jid, j in list(JOBS.items()):
                if j.status != "running" and not j.worker_running:
                    JOBS.pop(jid, None); break
    return job


def load_history(*, strict=False):
    try:
        STATE_DB.migrate_history_json(HISTORY_F)
        return STATE_DB.load_history()
    except Exception:
        if strict:
            raise
        return []


def save_history(entries):
    """通过 SQLite ACID 事务持久化扫描历史。"""
    STATE_DB.save_history(entries)


def history_summary(e):
    items = e.get("items") or []
    moved = sum(1 for x in items if x.get("moved"))
    return {"id": e.get("id"), "time": e.get("time", ""),
            "kind": e.get("kind", "folder"), "source": e.get("source", ""),
            "label": e.get("label", ""), "total": len(items), "moved": moved}


def begin_session(kind: str, source: str, label: str, *, upload_dirs=()):
    global CURRENT_SESSION
    CURRENT_SESSION = {"id": uuid.uuid4().hex, "kind": kind,
                       "source": source, "label": label, "upload_dirs": list(upload_dirs)}


def _split_c(val):
    """鞋型组合串拆成独立标签，例如 一字带+鱼嘴 -> [一字带, 鱼嘴]。"""
    return [p.strip() for p in str(val or "").split("+") if p.strip()]


def _shoe_parts_from_tags(tags):
    """从结果标签中提取鞋型部分（兼容旧历史里 adjust 没记录鞋型的情况）。"""
    keep = {"一字带", "全包", "半包", "鱼嘴"}
    out = []
    for t in tags or []:
        for p in str(t).split("+"):
            p = p.strip().replace("半包(中间镂空)", "半包")
            if p in keep:
                out.append(p)
    return list(dict.fromkeys(out))


def snapshot_items(adjustments, selected=None):
    selected = set(selected or [])
    with ITEMS_LOCK:
        its = list(ITEMS.items())
    out = []
    for iid, it in its:
        res = it.get("result") or {}
        undo = it.get("undo") or {}
        adj = adjustments.get(iid) or {}
        adj_fish = -1
        try:
            adj_fish = int(adj.get("fish", -1))
        except (TypeError, ValueError):
            adj_fish = -1
        if adj_fish not in (-1, 0, 1):
            adj_fish = -1
        out.append({
            "path": it.get("path"),
            "name": it.get("name"),
            "prefix": it.get("prefix", ""),
            "group": it.get("group", ""),
            "result": {"tags": res.get("tags") or [], "conf": res.get("conf", 0),
                       "orig_tags": res.get("orig_tags") or res.get("tags") or [],
                       "orig_g": bool(res.get("orig_g", res.get("g"))),
                       "skip": bool(res.get("skip")),
                       "uncertain": bool(res.get("uncertain")),
                       "g": bool(res.get("g")), "folder": res.get("folder") or "",
                       "boxes": res.get("boxes") or [],
                       "neg_boxes": res.get("neg_boxes") or [],
                       "box_refined": bool(res.get("box_refined")),
                       "pw": res.get("pw") or res.get("w") or 0,
                       "ph": res.get("ph") or 0,
                       "base_prob": res.get("base_prob", -1.0),
                       "fish_prob": res.get("fish_prob", -1.0),
                       "h_review": bool(res.get("h_review")),
                       "review_reason": res.get("review_reason", ""),
                       "skip_reason": res.get("skip_reason", ""),
                       "bag_aligned": bool(res.get("bag_aligned")),
                       "raw_heel_height": res.get("raw_heel_height", ""),
                       "bag_heel_height": res.get("bag_heel_height", ""),
                       "split_ignored": bool(res.get("split_ignored"))},
            "adjust": {"h": adj.get("h", ""), "t": adj.get("t", ""),
                       "c_parts": _split_c(adj.get("c")),
                       "fish": adj_fish} if adj else None,
            "selected": iid in selected,
            "moved": bool(it.get("moved")),
            "dir": it.get("dir", ""),
            "undo": undo or None,
            "split_undo": it.get("split_undo") or None,
        })
    return out


def _history_tag_attr(res):
    """把历史结果标签还原成 h / t / c_parts / g，用于判断用户是否改过标签。"""
    tags = [str(x) for x in (res.get("tags") or [])]
    if res.get("g") or (tags and tags[0] == "木履"):
        return "木履", "", [], True
    h = tags[0] if len(tags) > 0 else ""
    t = tags[1] if len(tags) > 1 else ""
    return h, t, _shoe_parts_from_tags(tags), False


def _history_item_processed(si):
    """已人工改框/改标签、已归档或已存在于正负样本目录的历史项一律保护。"""
    res = si.get("result") or {}
    if si.get("moved") or si.get("undo"):
        return True
    if res.get("box_refined") or res.get("split_ignored") or res.get("neg_boxes"):
        return True
    p = Path(si.get("path") or "")
    if str(p):
        if _rel_key(p, POS_ROOT) or _rel_key(p, NEG_ROOT):
            return True
        d = _find_draft(_draft_index(), p)
        if d and _draft_matches_image(d, p):
            return True
    adj = si.get("adjust") or {}
    if adj:
        h = str(adj.get("h") or "")
        t = str(adj.get("t") or "")
        cp = adj.get("c_parts")
        cp = [str(x) for x in cp] if isinstance(cp, list) else _split_c(adj.get("c"))
        rh, rt, rc, rg = _history_tag_attr(res)
        if (h != rh or t != rt or sorted(cp) != sorted(rc)
                or (h == "木履") != rg):
            return True
    return False


def _dedupe_history_items(items):
    """按原图路径去重历史条目，保留处理状态最完整的副本。"""
    def score(si):
        res = si.get("result") or {}
        return (bool(si.get("moved")), bool(si.get("undo")),
                bool(si.get("selected")), bool(si.get("adjust")),
                bool(res.get("box_refined")),
                len(res.get("tags") or []))
    out = []
    index = {}
    for si in items:
        if not isinstance(si, dict):
            continue
        key = str(si.get("path") or "")
        if not key:
            out.append(si)
            continue
        if key not in index:
            index[key] = len(out)
            out.append(si)
            continue
        i = index[key]
        if score(si) > score(out[i]):
            out[i] = si
        elif si.get("selected") and not out[i].get("selected"):
            out[i]["selected"] = True
    return out


HIST_SAVE_Q = queue.Queue(maxsize=1)
DELETED_HISTORY_IDS = set()
HISTORY_CLEANUP_PENDING = threading.Event()


def _scan_workers_active():
    return any(job.status == "running" or job.worker_running for job in JOBS.values())


def _prune_history_caches(protected, *, max_age):
    return {
        "archive_dirs_removed": prune_cache(TMP, ARCHIVE_CACHE_PATTERN, max_age=0,
                                            protected=protected[TMP], directories=True,
                                            markers=ARCHIVE_CACHE_MARKERS),
        "upload_dirs_removed": prune_cache(UPLOAD, r"[0-9a-f]{32}", max_age=max_age,
                                           protected=protected[UPLOAD], directories=True),
        "split_dirs_removed": prune_cache(SPLIT_ROOT, r".+_[0-9a-f]{8}", max_age=max_age,
                                          protected=protected[SPLIT_ROOT], directories=True),
        "thumbnails_removed": prune_cache(THUMBS, r"(?:p?[0-9a-f]{24,40})(?:_[a-z0-9]+)?\.jpg",
                                          max_age=max_age, max_bytes=2 * GIB,
                                          protected=protected[THUMBS]),
    }


def _flush_history_cache_cleanup():
    if not HISTORY_CLEANUP_PENDING.is_set():
        return {}
    try:
        with FILE_OP_LOCK, JOBS_LOCK, HISTORY_LOCK, DRAFT_LOCK:
            if not HISTORY_CLEANUP_PENDING.is_set() or _scan_workers_active() or HIST_SAVE_Q.unfinished_tasks:
                return {}
            protected = _protected_work_cache_dirs(load_history(strict=True))
            removed = _prune_history_caches(protected, max_age=0)
            HISTORY_CLEANUP_PENDING.clear()
            return {kind: count for kind, (count, _) in removed.items()}
    except Exception as e:
        print(f"history cache cleanup failed: {e}", flush=True)
        return {}


def _history_writer():
    """历史快照单线程落盘：只保留最新一份，连续点击不会堆积 JSON 序列化。"""
    while True:
        job = HIST_SAVE_Q.get()
        try:
            with HISTORY_LOCK:
                if job["id"] in DELETED_HISTORY_IDS:
                    continue
                entries = load_history(strict=True)
                idx = next((i for i, e in enumerate(entries)
                            if e.get("id") == job["id"]), -1)
                if idx >= 0:
                    entries[idx] = job
                else:
                    entries.insert(0, job)
                save_history(entries[:MAX_HISTORY])
                if len(entries) > MAX_HISTORY:
                    HISTORY_CLEANUP_PENDING.set()
        except Exception:
            pass
        finally:
            HIST_SAVE_Q.task_done()
            _flush_history_cache_cleanup()


threading.Thread(target=_history_writer, daemon=True,
                 name="history-writer").start()


def _queue_history_write(session, items):
    """把一次历史写入排入单槽队列；新快照直接顶掉尚未落盘的旧快照。"""
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    with HISTORY_LOCK:
        if session["id"] in DELETED_HISTORY_IDS:
            return
        entries = load_history()
        idx = next((i for i, e in enumerate(entries)
                    if e.get("id") == session["id"]), -1)
        t = entries[idx].get("time", now) if idx >= 0 else now
        job = {"id": session["id"], "time": t,
               "kind": session.get("kind", "folder"),
               "source": session.get("source", ""),
               "label": session.get("label", ""),
               "items": items}
        if session.get("upload_dirs"):
            job["upload_dirs"] = session["upload_dirs"]
        while True:
            try:
                HIST_SAVE_Q.put_nowait(job)
                return
            except queue.Full:
                try:
                    HIST_SAVE_Q.get_nowait()
                    HIST_SAVE_Q.task_done()
                except queue.Empty:
                    pass


def sync_history(adjustments=None, selected=None):
    """把当前 ITEMS 快照写入当前历史条目（无则创建），最多保留 10 条。"""
    session = CURRENT_SESSION
    if not session:
        return False
    items = _dedupe_history_items(snapshot_items(adjustments or {}, selected))
    if not items:
        return False
    _queue_history_write(dict(session), items)
    return True


def _write_history_snapshot(session, items):
    _queue_history_write(dict(session), _dedupe_history_items(items))


def finish_history(job: Job):
    """扫描结束：内存快照同步取，历史 JSON 由单线程队列异步落盘。"""
    if job.cancelled or not CURRENT_SESSION:
        return
    items = snapshot_items({}, None)
    if not items:
        return
    _write_history_snapshot(dict(CURRENT_SESSION), items)


REPROCESS_BATCH = 8


def _load_hist_item(it):
    try:
        return it, load_rgb(it["path"]), None, None, None
    except Exception as e:
        return it, None, None, e, None


def run_reprocess_job(job, hid, todo):
    """后台重识未处理项；只回写历史记录，不动当前工作台。"""
    try:
        updates = {}
        for start in range(0, len(todo), REPROCESS_BATCH):
            if job.cancelled:
                job.finish()
                return
            chunk = todo[start:start + REPROCESS_BATCH]
            temp = []
            for si in chunk:
                p = Path(si.get("path") or "")
                temp.append({"id": uuid.uuid4().hex,
                             "name": si.get("name") or p.name,
                             "path": str(p),
                             "group": si.get("group", ""), "result": None})
            loaded = list(LOAD_POOL.map(_load_hist_item, temp))
            results = _process_batch(loaded, thumbs=False)
            for si, r in zip(chunk, results):
                nr = {k: v for k, v in r.items() if k != "id"}
                nr["box_refined"] = False
                nr["reprocessed_at"] = _now_str()
                key = si.get("path") or ""
                if key:
                    updates[key] = nr
            job.advance(len(results))
        if job.cancelled:
            job.finish()
            LOGS.add("tag", "scan", "warn", f"历史重识已停止（{hid[:8]}）",
                     summary=f"已重识 {len(updates)} / {job.total} 张",
                     stats={"总数量": job.total, "已重识": len(updates)})
            return
        with HISTORY_LOCK:
            entries = load_history()
            idx = next((i for i, e in enumerate(entries)
                        if e.get("id") == hid), -1)
            if idx >= 0:
                ent = entries[idx]
                for si in ent.get("items", []):
                    nr = updates.get(si.get("path") or "")
                    if nr is None or _history_item_processed(si):
                        continue
                    si["result"] = nr
                    si["adjust"] = None
                ent["reprocessed_at"] = _now_str()
                save_history(entries)
        job.finish()
        read_fails = [f"[读取失败] {Path(k).name}: {v.get('error') or '解码失败'}"
                      for k, v in updates.items()
                      if v.get("status") == "读取失败" or v.get("error")]
        LOGS.add("tag", "scan", "warn" if read_fails else "info",
                 f"历史重识完成（{hid[:8]}）",
                 summary=f"总计 {job.total} 张 · 成功 {len(updates) - len(read_fails)} · 读取失败 {len(read_fails)}",
                 stats={"总数量": job.total, "读取成功": len(updates) - len(read_fails),
                        "读取失败": len(read_fails), "耗时(秒)": round(job.elapsed, 1)},
                 details=read_fails)
    except Exception as e:
        job.fail(str(e))
        LOGS.add("tag", "scan", "error", f"历史重识失败（{hid[:8]}）",
                 summary=str(e), details=[str(e)])
    finally:
        job.worker_running = False
        _flush_history_cache_cleanup()


def _sort_items_by_bag(items):
    """按 bag 聚拢，保证同一套图连续处理，便于边扫边对齐。"""
    return sorted(items, key=lambda it: (0 if it.get("bag") else 1,
                                         it.get("bag") or ""))


class BagAligner:
    """按 bag 连续缓冲，凑齐一套图后再对齐并放行结果。"""

    def __init__(self, enabled=None):
        self.enabled = BAG_ALIGN_ENABLED if enabled is None else bool(enabled)
        self.bag = None
        self.buf = []
        self.groups = []

    def feed(self, results):
        if not self.enabled:
            return list(results)
        out = []
        for r in results:
            bag = r.get("bag") or ""
            if not bag:
                out.extend(self.flush())
                out.append(r)
                continue
            if self.bag is None:
                self.bag = bag
            elif bag != self.bag:
                out.extend(self.flush())
                self.bag = bag
            self.buf.append(r)
        return out

    def flush(self):
        if not self.buf:
            return []
        group, self.buf = self.buf, []
        try:
            st = align_bag_heel_results(group)
            if st.get("valid", 0) >= 3:
                self.groups.append(st)
            for r in group:
                if r.get("bag_aligned"):
                    r["folder"] = _folder_from_tags(r.get("tags") or [])
                    r["status"] = f"同组跟高对齐：{r.get('bag_heel_height', '')}"
        except Exception as e:
            print(f"bag align failed: {e}", flush=True)
        return group

    def summary(self):
        return {"enabled": self.enabled,
                "bags": len(self.groups),
                "locked": sum(1 for s in self.groups if s.get("locked")),
                "aligned": sum(int(s.get("aligned", 0)) for s in self.groups),
                "details": self.groups[-100:]}


def _log_scan_job(job: Job, source_label: str, error_msg: str = ""):
    """将识别任务结果汇总写入打标台日志。"""
    with job.lock:
        items = list(job.items)
        warns = list(job.warnings)
        total = job.total or len(items)
        elapsed = round(max(0.0, job.elapsed), 1)
        status = job.status
        bag_aligned = int((job.bag_stats or {}).get("aligned") or 0)
    read_fails = []
    shoe_ok = 0
    skip_no_shoe = 0
    review_n = 0
    for r in items:
        if r.get("status") == "读取失败" or r.get("error"):
            prefix = (r.get("dir") + "/") if r.get("dir") else ""
            read_fails.append(f"[读取失败] {prefix}{r.get('name', '')}: {r.get('error') or '解码失败'}")
        elif r.get("skip"):
            skip_no_shoe += 1
        else:
            shoe_ok += 1
            if r.get("uncertain") or r.get("h_review"):
                review_n += 1
    ok_n = max(0, len(items) - len(read_fails))
    spd = round(len(items) / elapsed, 1) if elapsed > 0 and items else 0.0
    stats = {
        "总数量": total,
        "读取成功": ok_n,
        "有鞋识别": shoe_ok,
        "无鞋跳过": skip_no_shoe,
        "需复核": review_n,
        "读取失败": len(read_fails),
        "耗时(秒)": elapsed,
        "速度(张/秒)": spd,
    }
    if bag_aligned:
        stats["同组对齐"] = bag_aligned
    details = read_fails + [f"[提示] {w}" for w in warns]
    if error_msg:
        details.append(f"[错误] {error_msg}")
        LOGS.add("tag", "scan", "error", f"识别任务失败：{source_label}",
                 summary=error_msg, stats=stats, details=details)
        return
    state_lbl = "已停止" if status == "cancelled" else "完成"
    lv = "warn" if (read_fails or warns or status == "cancelled") else "info"
    LOGS.add("tag", "scan", lv, f"识别任务{state_lbl}：{source_label}",
             summary=(f"总计 {total} 张 · 读取成功 {ok_n}（有鞋 {shoe_ok} / 无鞋 {skip_no_shoe}）"
                      f" · 读取失败 {len(read_fails)} · 耗时 {elapsed}s"),
             stats=stats, details=details)


def run_scan_job(job: Job, path: str):
    try:
        clear_items()
        entries, warnings = collect_folder(
            path, progress=job.set_found, should_stop=lambda: job.cancelled)
        for w in warnings:
            job.add_warning(w)
        if job.cancelled:
            job.finish(); _log_scan_job(job, path); return
        items = add_items(entries, "folder")
        items = _sort_items_by_bag(items)
        try:
            job.set_folders(_scan_folder_tree(Path(path), items))
        except Exception:
            job.set_folders([])
        job.begin_processing(len(items))
        aligner = BagAligner()
        for batch in iter_process(items, on_progress=job.advance):
            if job.cancelled:
                job.finish(); _log_scan_job(job, path); return
            apply_manifest_overlay(batch)
            apply_draft_overlay(batch)
            job.push(aligner.feed(batch))
        job.push(aligner.flush())
        job.bag_stats = aligner.summary()
        job.finish()
        _log_scan_job(job, path)
        finish_history(job)
    except Exception as e:
        job.fail(str(e))
        _log_scan_job(job, path, str(e))
    finally:
        job.worker_running = False
        _flush_history_cache_cleanup()


def run_resume_job(job: Job):
    """从强制停止处恢复：只补跑尚无结果的条目，沿用原进度与已有结果。"""
    try:
        with ITEMS_LOCK:
            items = list(ITEMS.values())
        done = {r.get("id") for r in job.items}
        todo = [it for it in items if it.get("id") not in done]
        job.begin_processing(len(items))
        with job.lock:
            job.processed = len(done)
        if not todo:
            job.finish()
            _log_scan_job(job, "恢复识别")
            finish_history(job)
            return
        for batch in iter_process(todo, on_progress=job.advance):
            if job.cancelled:
                job.finish(); _log_scan_job(job, "恢复识别"); return
            apply_manifest_overlay(batch)
            apply_draft_overlay(batch)
            job.push(batch)
        job.finish()
        _log_scan_job(job, "恢复识别")
        finish_history(job)
    except Exception as e:
        job.fail(str(e))
        _log_scan_job(job, "恢复识别", str(e))
    finally:
        job.worker_running = False
        _flush_history_cache_cleanup()


def run_upload_job(job: Job, saved):
    src_label = ", ".join(p.name for p in saved[:3]) + (f" 等 {len(saved)} 项" if len(saved) > 3 else "")
    try:
        clear_items()
        entries, warnings = [], []
        for dst in saved:
            suf = dst.suffix.lower()
            if suf in ARCHIVE_EXTS:
                try:
                    for q, rel in extract_archive_entries(dst, warnings=warnings):
                        entries.append((q, dst.stem, archive_bag_key(dst, rel), dst.name))
                except Exception as e:
                    warnings.append(f"{dst.name}: {e}")
            elif suf in ct.EXTS:
                entries.append((dst, "", ""))
            else:
                warnings.append(f"{dst.name}: 不支持的格式")
            job.set_found(len(entries))
            if job.cancelled:
                job.finish(); _log_scan_job(job, src_label); return
        seen, out = set(), []
        for entry in entries:
            rp = str(entry[0].resolve())
            if rp not in seen:
                seen.add(rp); out.append(entry)
        if len(out) > MAX_ITEMS:
            warnings.append(f"图片过多，仅取前 {MAX_ITEMS} 张")
            out = out[:MAX_ITEMS]
        for w in warnings:
            job.add_warning(w)
        items = add_items(out, "upload")
        items = _sort_items_by_bag(items)
        try:
            job.set_folders(_scan_folder_tree(None, items))
        except Exception:
            job.set_folders([])
        job.begin_processing(len(items))
        aligner = BagAligner()
        for batch in iter_process(items, on_progress=job.advance):
            if job.cancelled:
                job.finish(); _log_scan_job(job, src_label); return
            apply_manifest_overlay(batch)
            apply_draft_overlay(batch)
            job.push(aligner.feed(batch))
        job.push(aligner.flush())
        job.bag_stats = aligner.summary()
        job.finish()
        _log_scan_job(job, src_label)
        finish_history(job)
    except Exception as e:
        job.fail(str(e))
        _log_scan_job(job, src_label, str(e))
    finally:
        job.worker_running = False
        _flush_history_cache_cleanup()


LOAD_CHUNK = 12
PREFETCH_MAX = 36
LOAD_POOL = ThreadPoolExecutor(max_workers=20)
INFER_BATCH = 12


THUMB_SIZE = 960
THUMB_GPU_BATCH = 8
THUMB_Q = queue.Queue(maxsize=256)
THUMB_LOCK = threading.Lock()
THUMB_PENDING = {}
THUMB_EVENTS = {}


def _thumb_done(iid):
    with THUMB_LOCK:
        n = int(THUMB_PENDING.get(iid, 0)) - 1
        if n <= 0:
            THUMB_PENDING.pop(iid, None)
            ev = THUMB_EVENTS.pop(iid, None)
            if ev is not None:
                ev.set()
        else:
            THUMB_PENDING[iid] = n


def _thumb_writer(worker_id):
    """后台写缩略图：先写临时文件再原子替换，避免前端读到半张图。"""
    while True:
        task = THUMB_Q.get()
        try:
            if task is None:
                return
            thumb, path, iid = task
            atomic_cache_write(path, lambda tmp: thumb.save(tmp, format="JPEG", quality=88))
        except Exception:
            pass
        finally:
            THUMB_Q.task_done()
            if task is not None:
                _thumb_done(task[2])


for _ti in range(2):
    threading.Thread(target=_thumb_writer, args=(_ti,), daemon=True,
                     name=f"thumb-writer-{_ti}").start()


def _queue_thumbs(iid, tasks):
    if not tasks:
        return
    with THUMB_LOCK:
        THUMB_PENDING[iid] = THUMB_PENDING.get(iid, 0) + len(tasks)
        ev = THUMB_EVENTS.get(iid)
        if ev is None:
            ev = threading.Event()
            THUMB_EVENTS[iid] = ev
        ev.clear()
    for thumb, path in tasks:
        THUMB_Q.put((thumb, path, iid))


def _thumb_event(iid):
    with THUMB_LOCK:
        return THUMB_EVENTS.get(iid)


THUMB_GPU_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="thumb-gpu")
_THUMB_GPU_STREAM = None


def _queue_cpu_thumbs(pairs):
    """CPU 兜底：GPU 不可用或显存不足时生成 960 缩略图。"""
    for it, im in pairs:
        try:
            w, h = im.size
            s = min(float(THUMB_SIZE) / w, float(THUMB_SIZE) / h, 1.0)
            thumb = im.copy() if s >= 1.0 else im.resize(
                (max(1, int(w * s)), max(1, int(h * s))),
                Image.Resampling.BILINEAR)
            _queue_thumbs(it["id"],
                          [(thumb, _thumb_cache_path(it["path"], THUMB_SIZE))])
        except Exception:
            pass


def _gpu_thumbs_group(part):
    """统一走 CPU 缩略图：避免交互高峰期 CUDA/PIL 与历史落盘并发导致进程崩溃。"""
    _queue_cpu_thumbs(part)


def _enqueue_gpu_thumbs(loaded):
    """按尺寸分组后提交给后台 GPU 线程，缩放不与推理主线程串行。"""
    pairs = [(row[0], row[1]) for row in loaded if row[1] is not None]
    if not pairs:
        return []
    groups = {}
    for it, im in pairs:
        groups.setdefault(im.size, []).append((it, im))
    futs = []
    for group in groups.values():
        for start in range(0, len(group), THUMB_GPU_BATCH):
            part = group[start:start + THUMB_GPU_BATCH]
            futs.append(THUMB_GPU_POOL.submit(_gpu_thumbs_group, part))
    return futs


def _wait_thumbs(futs):
    for f in futs:
        try:
            f.result()
        except Exception:
            pass


def _load_item_thumb(it, use_draft=True):
    """并行加载图片并预处理门控输入；缩略图改到 GPU 批次里统一生成。"""
    try:
        if use_draft and PIPE is not None:
            im, orig_wh = load_rgb_scan(it["path"])
        else:
            im = load_rgb(it["path"])
            orig_wh = None
    except Exception as e:
        return it, None, None, e, None
    try:
        gx = None if PIPE is not None else ct.cnn_crop(im)
    except Exception:
        gx = None
    return it, im, gx, None, orig_wh


def _load_chunk(chunk, use_draft=True):
    return list(LOAD_POOL.map(lambda it: _load_item_thumb(it, use_draft), chunk))


def _roi_of(pair):
    im, r = pair
    crop = foot_crop(im, r)
    return ct.ATTR_TF(letterbox(crop if crop is not None else im))


def _folder_from_tags(tags):
    """按旧版命名规则生成归档文件夹名（保证正样本移动目录不变）。"""
    got = set(tags)
    if "木履" in got:
        return "木履--无视跟高"
    hh = next((n for n in ct.H_NAMES4 if n in got), "")
    tt = next((n for n in ct.T_NAMES if n in got), "")
    base = next((b for b in ("一字带", "全包", "半包") if b in got), "")
    fish = "鱼嘴" in got
    if not base:
        return f"{hh}---{tt}---鱼嘴" if fish else f"{hh}---{tt}---"
    craw = "半包(中间镂空)" if base == "半包" else base
    return f"{hh}---{tt}---{craw}" + ("+鱼嘴" if fish else "")


def _scale_result_boxes(boxes, im, orig_wh):
    """把 draft 降采样图上的检测框缩放回原图像素坐标。"""
    if not orig_wh or im is None or not boxes:
        return boxes
    ow, oh = float(orig_wh[0]), float(orig_wh[1])
    iw, ih = float(im.width), float(im.height)
    if ow <= 0 or oh <= 0 or (ow == iw and oh == ih):
        return boxes
    sx, sy = ow / iw, oh / ih
    return [[round(float(b[0]) * sx, 1), round(float(b[1]) * sy, 1),
             round(float(b[2]) * sx, 1), round(float(b[3]) * sy, 1)]
            for b in boxes if len(b) == 4]


def _pipe_result(it, im, r, orig_wh=None):
    """把 pipeline 结果映射成旧版字段；检测框统一回原图坐标。"""
    dets = r.get("detections") or []
    all_boxes = _scale_result_boxes(
        [d.get("box") for d in dets if d.get("box")], im, orig_wh)
    if r.get("has_shoe") and dets:
        best = max(dets, key=lambda d: float(d.get("conf", 0)))
        hp = [float(x) for x in (best.get("h_probs") or [])]
        hconf = max(hp) if hp else 0.0
        bb = best.get("box") or [0, 0, 1, 1]
        bw = max(float(bb[2]) - float(bb[0]), 1.0)
        bh = max(float(bb[3]) - float(bb[1]), 1.0)
        tags = r.get("tags") or best.get("tags") or []
        folder = _folder_from_tags(tags)
        review = bool(r.get("h_review"))
        res = {"id": it["id"], "name": it["name"], "group": it.get("group", ""),
               "bag": it.get("bag", ""),
               "tags": tags, "g": bool(best.get("wood")),
               "boxes": all_boxes,
               "skip": False, "uncertain": review,
               "h_review": review,
               "h_probs": hp, "h_conf": round(hconf, 4),
               "h_margin": round(float(best.get("margin", 0)), 4),
               "h_aspect": round(bw / bh, 3),
               "wood": bool(best.get("wood")),
               "box_uncertain": bool(best.get("uncertain")),
               "review_reason": r.get("review_reason", ""),
               "conf": round(float(best.get("conf", 0)), 4),
               "margin": round(float(best.get("margin", 0)), 4),
               "base_prob": float(best.get("base_prob", -1.0)),
               "fish_prob": float(best.get("fish_prob", -1.0)),
               "folder": folder,
               "status": r.get("review_reason") or folder}
    elif r.get("skip_reason"):
        best = max((d for d in dets if d.get("box")),
                   key=lambda d: float(d.get("conf", 0)), default={})
        res = {"id": it["id"], "name": it["name"], "group": it.get("group", ""),
               "bag": it.get("bag", ""),
               "tags": [], "g": False, "boxes": all_boxes,
               "skip": True, "uncertain": False,
               "conf": round(float(best.get("conf", 0)), 4),
               "margin": round(float(best.get("margin", 0)), 4),
               "base_prob": float(best.get("base_prob", -1.0)),
               "fish_prob": float(best.get("fish_prob", -1.0)),
               "folder": "", "status": r["skip_reason"],
               "skip_reason": r["skip_reason"]}
    elif r.get("uncertain_skip"):
        best = max((d for d in dets if d.get("tags")),
                   key=lambda d: float(d.get("conf", 0)), default={})
        res = {"id": it["id"], "name": it["name"], "group": it.get("group", ""),
               "bag": it.get("bag", ""),
               "tags": [], "g": False, "boxes": all_boxes,
               "skip": True, "uncertain": True,
               "conf": round(float(best.get("conf", 0)), 4),
               "margin": round(float(best.get("margin", 0)), 4),
               "base_prob": float(best.get("base_prob", -1.0)),
               "fish_prob": float(best.get("fish_prob", -1.0)),
               "folder": "", "status": "无法准确识别"}
    else:
        pno = min((float(d.get("gate", 1.0)) for d in dets), default=1.0)
        res = {"id": it["id"], "name": it["name"], "group": it.get("group", ""),
               "bag": it.get("bag", ""),
               "tags": [], "g": False, "boxes": all_boxes,
               "skip": True, "uncertain": False,
               "conf": round(pno, 4), "margin": 1.0,
               "folder": "", "status": "无鞋/跳过"}
    if im is not None:
        # 像素宽高用 pw/ph，避免与属性标签字段 h（跟高）冲突被草稿覆盖
        if orig_wh:
            res["pw"], res["ph"] = int(orig_wh[0]), int(orig_wh[1])
        else:
            res["pw"], res["ph"] = im.width, im.height
    it["result"] = res
    return res


def _process_batch_v2(loaded, on_progress=None):
    """三段式结果映射成旧版字段；每 INFER_BATCH 张图做一次跨图批量推理。"""
    out = [None] * len(loaded)
    todo = []
    err_n = 0
    for idx, row in enumerate(loaded):
        it, im, _gx, err = row[:4]
        orig_wh = row[4] if len(row) > 4 else None
        if im is None:
            res = {"id": it["id"], "name": it["name"], "group": it.get("group", ""),
                   "bag": it.get("bag", ""),
                   "tags": [], "g": False,
                   "skip": True, "uncertain": True, "conf": 0.0, "margin": 0.0,
                   "folder": "", "status": "读取失败", "error": str(err)}
            it["result"] = res
            out[idx] = res
            err_n += 1
        else:
            todo.append((idx, it, im, orig_wh))
    if err_n and on_progress:
        on_progress(err_n)

    for start in range(0, len(todo), INFER_BATCH):
        chunk = todo[start:start + INFER_BATCH]
        try:
            rs = PIPE.recognize_batch([x[2] for x in chunk])
            if len(rs) != len(chunk):
                raise RuntimeError(f"批量返回数量不一致: {len(rs)} != {len(chunk)}")
        except Exception as e:
            print(f"batch recognize failed, fallback to single: {e}", flush=True)
            LOGS.add("tag", "scan", "warn", "批量推理异常，已自动回退单张推理",
                     summary=str(e), stats={"批大小": len(chunk)},
                     details=[x[1].get("name", "") for x in chunk])
            rs = [PIPE.recognize(x[2]) for x in chunk]
        for (idx, it, im, orig_wh), r in zip(chunk, rs):
            out[idx] = _pipe_result(it, im, r, orig_wh)
        if on_progress:
            on_progress(len(chunk))
    return out


def _stamp_orig(results):
    """把首次识别标签固化为独立字段，后续复制/修改不再覆盖。"""
    with ITEMS_LOCK:
        for res in results:
            it = ITEMS.get(res.get("id"))
            if it is not None:
                res["dir"] = it.get("dir", "")
            if "orig_tags" not in res:
                res["orig_tags"] = list(res.get("tags") or [])
            if "orig_g" not in res:
                res["orig_g"] = bool(res.get("g"))
    return results


def _process_batch(loaded, thumbs=True, on_progress=None):
    # 首次扫描等待后台预热完成，保证第一批就是满速
    if PIPE is not None:
        PIPE_WARM.wait(timeout=120)
    # 缩略图异步交给 4 线程后台池，不再阻塞推理主循环（THUMB_Q 自带背压）
    if thumbs:
        _enqueue_gpu_thumbs(loaded)
    with PIPE_LOCK:
        if PIPE is None:
            raise RuntimeError("三段式模型未就绪")
        return _stamp_orig(_process_batch_v2(loaded, on_progress=on_progress))


# ---------- 多人照片拆分 / 自由裁剪 ----------
# 本地 COCO 预训练 YOLO（class=0: person），按需懒加载，不占用启动时间
PERSON_DET_F = _models / "yolo11m.pt"
PERSON_LOCK = threading.RLock()
_PERSON_DET = None
SPLIT_ROOT = WORK / "splits"


def detect_persons(im):
    """用本地 COCO YOLO 检测人物，返回原图像素坐标框。"""
    global _PERSON_DET
    with PERSON_LOCK:
        if _PERSON_DET is None:
            if not PERSON_DET_F.exists():
                raise FileNotFoundError("缺少 COCO 预训练模型 models/yolo11m.pt")
            from ultralytics import YOLO
            _PERSON_DET = YOLO(str(PERSON_DET_F))
        res = _PERSON_DET.predict(im, classes=[0], conf=0.25, iou=0.5,
                                  imgsz=1280, verbose=False)[0]
    out = []
    if res.boxes is None:
        return out
    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    for b, c in zip(xyxy, confs):
        x1, y1, x2, y2 = [float(v) for v in b]
        if x2 - x1 < 12 or y2 - y1 < 12:
            continue
        out.append({"box": [x1, y1, x2, y2], "conf": float(c)})
    return out


# YOLO-Pose：用膝/踝关键点收紧拆分边界，避免把旁边一人的鞋裁进来
POSE_SPLIT_F = _models / "pose" / "yolov8n-pose.pt"
POSE_SPLIT_LOCK = threading.RLock()
_POSE_SPLIT = None
SPLIT_TOP_RATIO = 0.03
SPLIT_BOTTOM_RATIO = 0.16


def detect_poses(im):
    """返回每个人物框与 17 个 COCO 关键点（x, y, conf）。"""
    global _POSE_SPLIT
    with POSE_SPLIT_LOCK:
        if _POSE_SPLIT is None:
            if not POSE_SPLIT_F.exists():
                raise FileNotFoundError("缺少姿态模型 models/pose/yolov8n-pose.pt")
            from ultralytics import YOLO
            _POSE_SPLIT = YOLO(str(POSE_SPLIT_F))
        res = _POSE_SPLIT.predict(im, conf=0.25, iou=0.5, imgsz=1280,
                                  verbose=False)[0]
    out = []
    if res.boxes is None or res.keypoints is None:
        return out
    xyxy = res.boxes.xyxy.cpu().numpy()
    kxy = res.keypoints.xy.cpu().numpy()
    kcf = res.keypoints.conf
    kcf = kcf.cpu().numpy() if kcf is not None else np.ones(kxy.shape[:2])
    for b, xy, cf in zip(xyxy, kxy, kcf):
        n = min(17, len(xy))
        out.append({"box": [float(v) for v in b],
                    "kps": [[float(xy[i][0]), float(xy[i][1]), float(cf[i])]
                            for i in range(n)]})
    return out


def _box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1.0)


def _person_plan(person_box, kps):
    """人物框 + 肩/胯/膝/踝关键点：水平用骨点包络，垂直保留整人。"""
    x1, y1, x2, y2 = [float(v) for v in person_box]
    ph = max(1.0, y2 - y1)

    def kp(i):
        if i < len(kps):
            x, y, c = kps[i]
            if c >= 0.30:
                return (float(x), float(y))
        return None

    shoulders = [p for p in (kp(5), kp(6)) if p]
    hips = [p for p in (kp(11), kp(12)) if p]
    knees = [p for p in (kp(13), kp(14)) if p]
    ankles = [p for p in (kp(15), kp(16)) if p]
    pts = shoulders + hips + knees + ankles
    if not pts:
        return None
    # 脚部横向位置：优先脚踝，退化到膝盖，用于相邻人物防串鞋分界
    foot = ankles or knees
    foot_xs = [p[0] for p in foot]
    spans = []
    for grp in (shoulders, hips, knees, ankles):
        if len(grp) >= 2:
            spans.append(max(p[0] for p in grp) - min(p[0] for p in grp))
    kp_span = max(spans) if spans else max(p[0] for p in pts) - min(p[0] for p in pts)
    return {"person": (x1, y1, x2, y2),
            "kp_xmin": min(p[0] for p in pts),
            "kp_xmax": max(p[0] for p in pts),
            "kp_span": max(1.0, kp_span),
            "foot_xmin": min(foot_xs) if foot_xs else None,
            "foot_xmax": max(foot_xs) if foot_xs else None,
            "waist_y": float(min(p[1] for p in hips)) if hips
            else float(y1 + ph * 0.45),
            "ankle_ok": bool(ankles),
            "has_shoe": False,
            "shoes": []}


class SplitManualError(Exception):
    """腿部交叉或关键点无法分离，需转手动自由裁剪。"""


def _foot_bounds(pl):
    """人物脚踝 + 归属鞋框的水平范围，缺失时退化到人物框。"""
    xs = []
    if pl.get("foot_xmin") is not None:
        xs.extend([pl["foot_xmin"], pl["foot_xmax"]])
    for sx1, _sy1, sx2, _sy2 in pl.get("shoes") or []:
        xs.extend([sx1, sx2])
    if not xs:
        px1, _py1, px2, _py2 = pl["person"]
        xs = [px1, px2]
    return min(xs), max(xs)


def _near_left_edge(pl):
    """邻人靠近当前人物的左缘：优先鞋框/脚踝，没有鞋框时用下半身框。"""
    if pl.get("shoes"):
        xs = [s[0] for s in pl["shoes"]]
        if pl.get("foot_xmin") is not None:
            xs.append(pl["foot_xmin"])
        return min(xs)
    return float(pl.get("leg_x1", pl["person"][0]))


def _near_right_edge(pl):
    """邻人靠近当前人物的右缘：优先鞋框/脚踝，没有鞋框时用下半身框。"""
    if pl.get("shoes"):
        xs = [s[2] for s in pl["shoes"]]
        if pl.get("foot_xmax") is not None:
            xs.append(pl["foot_xmax"])
        return max(xs)
    return float(pl.get("leg_x2", pl["person"][2]))


def plan_person_crops(im, persons, poses, shoe_boxes):
    """垂直保留整人；水平默认取整人框+鞋框并集，仅对邻人鞋/脚做中点退让。"""
    # Pose 模型可能把同一人检成上半身/下半身两个实例：先按匹配的人物框分组
    groups = []
    for pose in poses:
        best, best_iou = None, 0.0
        for p in persons:
            v = _box_iou(p["box"], pose["box"])
            if v > best_iou:
                best, best_iou = p, v
        pbox = [float(v) for v in pose["box"]]
        gi = -1
        if best is not None and best_iou >= 0.15:
            for k, g in enumerate(groups):
                if g["person"] is best:
                    gi = k
                    break
        if gi < 0:
            for k, g in enumerate(groups):
                if any(_box_iou(pbox, q["box"]) > 0.5 for q in g["poses"]):
                    gi = k
                    break
        if gi < 0:
            groups.append({
                "person": best if best is not None and best_iou >= 0.15 else None,
                "poses": [pose],
                "person_boxes": ([best] if best is not None and best_iou >= 0.15
                                 else []),
            })
        else:
            groups[gi]["poses"].append(pose)
            if (best is not None and best_iou >= 0.15
                    and best not in groups[gi]["person_boxes"]):
                groups[gi]["person_boxes"].append(best)
    if len(groups) < 2:
        raise SplitManualError
    plans = []
    for g in groups:
        # 同一人的上下半身关键点按置信度合并，补全肩/胯/膝/踝
        merged = {}
        for pose in g["poses"]:
            for i, pt in enumerate(pose["kps"][:17]):
                if i not in merged or float(pt[2]) > float(merged[i][2]):
                    merged[i] = [float(pt[0]), float(pt[1]), float(pt[2])]
        kps = [merged.get(i, [0.0, 0.0, 0.0]) for i in range(17)]
        person_boxes = [[float(v) for v in p["box"]]
                        for p in g["person_boxes"]]
        pose_boxes = [[float(v) for v in pose["box"]] for pose in g["poses"]]
        if person_boxes:
            box = max(person_boxes,
                      key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        else:
            box = pose_boxes[0]
        plan = _person_plan(box, kps)
        if plan is None:
            raise SplitManualError
        # 完整人体范围 = 同一人的 COCO 框 + 上下半身 Pose 框的并集
        parts = person_boxes + pose_boxes
        plan["body_y1"] = min(b[1] for b in parts)
        plan["body_y2"] = max(b[3] for b in parts)
        plan["body_x1"] = min(b[0] for b in parts)
        plan["body_x2"] = max(b[2] for b in parts)
        # 下半身（小腿/脚）水平范围：邻人没检出鞋框时用它做退让参考
        lower = [b for b in parts
                 if (b[1] + b[3]) / 2.0 >= plan["waist_y"]]
        plan["leg_x1"] = min(b[0] for b in lower) if lower else plan["body_x1"]
        plan["leg_x2"] = max(b[2] for b in lower) if lower else plan["body_x2"]
        plans.append(plan)
    plans.sort(key=lambda d: d["person"][0] + d["person"][2])
    # 把鞋履框分配给下半身距离最近的人
    for sb in shoe_boxes or []:
        try:
            sx1, sy1, sx2, sy2 = [float(v) for v in sb]
        except Exception:
            continue
        cx, cy = (sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0
        best, best_d = None, None
        for pl in plans:
            px1, py1, px2, py2 = pl["person"]
            pw = max(px2 - px1, 1.0)
            if cx < px1 - pw * 0.2 or cx > px2 + pw * 0.2:
                continue
            if cy < pl["waist_y"] - (py2 - py1) * 0.25:
                continue
            if pl.get("ankle_ok") and pl.get("foot_xmin") is not None:
                lo, hi = pl["foot_xmin"], pl["foot_xmax"]
                d = 0.0 if lo <= cx <= hi else min(abs(cx - lo), abs(cx - hi))
            else:
                # 脚踝关键点不可靠时，用人物框中心判断归属，避免把邻座的白鞋分给这边
                d = abs(cx - (px1 + px2) / 2.0)
            if best is None or d < best_d:
                best, best_d = pl, d
        if best is None:
            continue
        bpx1, _bpy1, bpx2, _bpy2 = best["person"]
        if best.get("ankle_ok") and best.get("foot_xmin") is not None:
            limit = max(60.0, (best["foot_xmax"] - best["foot_xmin"]) * 1.5)
        else:
            limit = max(120.0, (bpx2 - bpx1) * 0.6)
        if best_d > limit:
            continue
        best["shoes"].append([sx1, sy1, sx2, sy2])
        best["has_shoe"] = True
    # 默认水平边界：完整人体框与本人鞋框的并集，左右各外扩 5%
    for pl in plans:
        shoe_xs = [v for s in pl["shoes"] for v in (s[0], s[2])]
        base_lo = min([pl["body_x1"]] + shoe_xs)
        base_hi = max([pl["body_x2"]] + shoe_xs)
        pad = max((base_hi - base_lo) * 0.05, 8.0)
        pl["base_left"] = max(0.0, base_lo - pad)
        pl["base_right"] = min(float(im.width), base_hi + pad)
    # 仅当默认边界会碰到邻人鞋子/脚踝时，才在本人最外侧骨点/鞋框与邻人脚部边缘
    # 的中点处退让；腿脚严重交叠时转手动裁剪
    for i in range(len(plans) - 1):
        a, b = plans[i], plans[i + 1]
        a_lo, a_hi = _foot_bounds(a)
        b_lo, b_hi = _foot_bounds(b)
        span_a = max(1.0, a_hi - a_lo)
        span_b = max(1.0, b_hi - b_lo)
        overlap = a_hi - b_lo
        if overlap > 0 and overlap / min(span_a, span_b) > 0.75:
            raise SplitManualError
        if (a_lo + a_hi) / 2.0 > (b_lo + b_hi) / 2.0:
            raise SplitManualError
        a_own_right = max([a["kp_xmax"]] + [s[2] for s in a["shoes"]])
        b_own_left = min([b["kp_xmin"]] + [s[0] for s in b["shoes"]])
        b_near_left = _near_left_edge(b)
        a_near_right = _near_right_edge(a)
        if a["base_right"] > b_near_left:
            a["right_limit"] = min(a.get("right_limit", float(im.width)),
                                   (a_own_right + b_near_left) / 2.0)
        if b["base_left"] < a_near_right:
            b["left_limit"] = max(b.get("left_limit", 0.0),
                                  (b_own_left + a_near_right) / 2.0)
    crops = []
    for pl in plans:
        x1, y1, x2, y2 = pl["person"]
        body_y1 = float(pl.get("body_y1", y1))
        body_y2 = float(pl.get("body_y2", y2))
        body_h = max(body_y2 - body_y1, 1.0)
        left = pl["base_left"]
        right = pl["base_right"]
        if "right_limit" in pl:
            right = min(right, pl["right_limit"])
        if "left_limit" in pl:
            left = max(left, pl["left_limit"])
        # 退让后仍不得窄于全身骨骼最大跨度的 1.35 倍；向未受限一侧补足
        min_w = max(40.0, pl["kp_span"] * 1.35)
        if right - left < min_w:
            if "right_limit" not in pl:
                right = min(float(im.width), left + min_w)
            if right - left < min_w and "left_limit" not in pl:
                left = max(0.0, right - min_w)
        if right - left < min_w:
            raise SplitManualError
        # 垂直方向保留整人：头顶外扩 3%，底部取人体与鞋框最大值再外扩 16%
        top = max(0.0, body_y1 - body_h * SPLIT_TOP_RATIO)
        shoe_bottom = max([s[3] for s in pl["shoes"]] or [body_y2])
        bottom_base = max(body_y2, shoe_bottom)
        bottom = min(float(im.height),
                     bottom_base + max(8.0, body_h * SPLIT_BOTTOM_RATIO))
        if bottom - top < max(40.0, body_h * 0.6):
            raise SplitManualError
        crops.append([left, top, right, bottom])
    return crops


def _scan_job_running():
    with JOBS_LOCK:
        return _scan_workers_active()


def _clamp_box(box, im):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(im.width), x2), min(float(im.height), y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return [x1, y1, x2, y2]


def _split_root_for(src):
    key = hashlib.md5(str(src.resolve()).encode("utf-8", "ignore")).hexdigest()[:8]
    return SPLIT_ROOT / f"{safe_component(src.stem)[:40]}_{key}"


def _entry_split_children(si, items):
    """按拆分目录与命名找出历史条目中属于该原图的子图项。"""
    src = Path(str(si.get("path") or ""))
    if not src.name:
        return []
    folder = _split_root_for(src)
    stem = safe_component(src.stem)
    pats = (stem + "_crop", stem + "_p")
    kids = []
    for other in items:
        if other is si:
            continue
        p = Path(str(other.get("path") or ""))
        if not p.name or p.parent != folder:
            continue
        if p.stem.startswith(pats):
            kids.append(other)
    return kids


def _prepare_history_items(items):
    """把拆分子图排回原图之后，并恢复旧记录的撤回信息和分组。"""
    kids_of = {}
    child_ids = set()
    for si in items:
        res = si.get("result") or {}
        if not res.get("split_ignored"):
            continue
        kids = _entry_split_children(si, items)
        if not kids:
            continue
        kids_of[id(si)] = kids
        child_ids.update(id(k) for k in kids)
        if not si.get("split_undo"):
            si["split_undo"] = {
                "result": {},
                "paths": [str(k.get("path")) for k in kids if k.get("path")],
                "legacy": True,
            }
    out = []
    split_roots = {}
    for si in items:
        root = id(si)
        if root in child_ids:
            continue
        pending = [si]
        while pending:
            child = pending.pop()
            out.append(child)
            if root in kids_of:
                split_roots[id(child)] = root
                pending.extend(reversed(kids_of.get(id(child), [])))
    return out, split_roots


def _next_crop_idx(folder, stem, kind):
    pat = re.compile(rf"^{re.escape(stem)}_{kind}(\d+)\.jpg$", re.I)
    n = 0
    if folder.exists():
        for p in folder.iterdir():
            m = pat.match(p.name)
            if m:
                n = max(n, int(m.group(1)))
    return n + 1


def _save_crop(im, box, folder, stem, kind, idx):
    box = _clamp_box(box, im)
    if box is None:
        return None
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        dst = folder / f"{stem}_{kind}{idx}.jpg"
        if not dst.exists():
            break
        idx += 1
    im.crop(tuple(int(round(v)) for v in box)).convert("RGB").save(dst, quality=95)
    return dst


def _recognize_new_items(items):
    """新裁剪子图立即识别；四周留白避免鞋跟/脚尖贴边导致漏检。"""
    loaded = _load_chunk(items, use_draft=False)
    padded = []
    pads = {}
    try:
        for it, im, gx, err, _orig_wh in loaded:
            if im is None or err is not None:
                padded.append((it, im, gx, err, None))
                continue
            w, h = im.size
            pad = max(12, int(max(w, h) * 0.04))
            canvas = Image.new("RGB", (w + pad * 2, h + pad * 2), (255, 255, 255))
            canvas.paste(im, (pad, pad))
            if PIPE is None:
                try:
                    gx = ct.cnn_crop(canvas)
                except Exception:
                    gx = None
            pads[it["id"]] = (pad, w, h)
            padded.append((it, canvas, gx, None, None))
        results = _process_batch(padded, thumbs=False)
        for res in results:
            p = pads.get(res.get("id"))
            if not p:
                continue
            pad, w, h = p
            res["boxes"] = [[
                round(max(0.0, min(w, float(b[0]) - pad)), 1),
                round(max(0.0, min(h, float(b[1]) - pad)), 1),
                round(max(0.0, min(w, float(b[2]) - pad)), 1),
                round(max(0.0, min(h, float(b[3]) - pad)), 1),
            ] for b in (res.get("boxes") or []) if len(b) == 4]
            res["pw"], res["ph"] = w, h
            with ITEMS_LOCK:
                it = ITEMS.get(res.get("id"))
                if it is not None:
                    res["dir"] = it.get("dir", "")
                    if not res.get("group"):
                        res["group"] = it.get("group", "")
                    it["result"] = res
        return results
    except Exception as e:
        print(f"split recognize failed: {e}", flush=True)
        out = []
        for it, im, _gx, _err, _orig_wh in loaded:
            res = {"id": it["id"], "name": it["name"], "group": it.get("group", ""),
                   "tags": [], "g": False, "boxes": [],
                   "skip": True, "uncertain": True, "conf": 0.0, "margin": 0.0,
                   "folder": "", "status": "识别失败", "error": str(e)}
            if im is not None:
                res["pw"], res["ph"] = im.width, im.height
            it["result"] = res
            out.append(res)
        return out


def _insert_split_crops(paths, it):
    group = it.get("group") or Path(it["path"]).stem
    items = add_items([(p, group) for p in paths], "split")
    # 子图沿用原图的相对目录，保证目录浏览时仍归在同一文件夹下
    for child in items:
        child["dir"] = it.get("dir", "")
    # 子图在 ITEMS 顺序中紧跟原图，保证历史保存/重开后位置一致
    child_ids = {x["id"] for x in items}
    anchor_id = it.get("id")
    with ITEMS_LOCK:
        if anchor_id in ITEMS:
            ordered = {}
            for k, v in list(ITEMS.items()):
                if k in child_ids:
                    continue
                ordered[k] = v
                if k == anchor_id:
                    for child in items:
                        if child["id"] in ITEMS:
                            ordered[child["id"]] = ITEMS[child["id"]]
            ITEMS.clear()
            ITEMS.update(ordered)
    return _recognize_new_items(items)


def _mark_split_ignored(it, im=None, crops=None):
    with ITEMS_LOCK:
        prev = dict(it.get("result") or {})
        if prev.get("split_ignored") or prev.get("status") == "已拆分/忽略":
            prev = {}
        res = dict(prev)
        res.update({"tags": [], "g": False, "skip": True, "uncertain": False,
                    "boxes": [], "folder": "", "status": "已拆分/忽略",
                    "skip_reason": "已拆分/忽略", "split_ignored": True,
                    "conf": 1.0, "margin": 1.0,
                    "base_prob": -1.0, "fish_prob": -1.0})
        if im is not None:
            res["pw"], res["ph"] = im.width, im.height
        it["result"] = res
        # 记录本次拆分，供「撤回拆分」恢复原图并删除子图
        it["split_undo"] = {"result": prev,
                            "paths": [str(p) for p in (crops or [])]}
    return res


def iter_process(items, on_progress=None):
    """20 线程读盘 + 36 张解码结果预取队列，掩盖 SMB 小文件往返延迟。

    生产线程用 LOAD_POOL 按 LOAD_CHUNK 一组读取/解码，解码完立即塞进
    PREFETCH_MAX 队列；主线程按 BATCH 消费并推理，每完成一批立即通过
    on_progress 实时推进进度条。
    """
    q = queue.Queue(maxsize=PREFETCH_MAX)
    stop = threading.Event()
    state = {"error": None}

    def producer():
        try:
            for start in range(0, len(items), LOAD_CHUNK):
                if stop.is_set():
                    return
                chunk = items[start:start + LOAD_CHUNK]
                rows = list(LOAD_POOL.map(_load_item_thumb, chunk))
                for row in rows:
                    if stop.is_set():
                        return
                    while not stop.is_set():
                        try:
                            q.put(row, timeout=0.5)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
        except Exception as e:
            state["error"] = e
        finally:
            while not stop.is_set():
                try:
                    q.put(None, timeout=0.5)
                    break
                except queue.Full:
                    continue

    threading.Thread(target=producer, daemon=True, name="scan-prefetch").start()
    batch = []
    try:
        while True:
            row = q.get()
            if row is None:
                break
            batch.append(row)
            if len(batch) >= BATCH:
                studio_api.wait_if_training()
                yield _process_batch(batch, on_progress=on_progress)
                batch = []
        if batch:
            studio_api.wait_if_training()
            yield _process_batch(batch, on_progress=on_progress)
        if state["error"] is not None:
            raise state["error"]
    finally:
        stop.set()


POS_MANIFEST_LOCK = threading.Lock()
NEG_MANIFEST_LOCK = threading.Lock()
POS_HEADER = ["相对路径", "标签", "h", "t", "b", "fish", "g", "框数", "boxes",
              "box_refined", "hard_example", "det_hard_example", "updated_at"]
NEG_HEADER = ["相对路径", "标签", "h", "t", "b", "fish", "g", "框数", "boxes",
              "box_refined", "hard_example", "wrong_pred", "reason", "updated_at"]


def _pos_norm(rel: str) -> str:
    return str(rel).replace("\\", "/").lower()


def _now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _round_boxes(boxes):
    return [[round(float(v), 1) for v in b] for b in (boxes or []) if len(b) == 4]


def _boxes_same(a, b):
    a, b = a or [], b or []
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        for k in range(4):
            if abs(round(float(x[k]), 1) - round(float(y[k]), 1)) > 0.11:
                return False
    return True


def _attr_same(a, b):
    a, b = a or {}, b or {}
    for k in ("h", "t", "b", "fish", "g"):
        try:
            va = int(a.get(k, -1))
        except (TypeError, ValueError):
            va = -1
        try:
            vb = int(b.get(k, -1))
        except (TypeError, ValueError):
            vb = -1
        if va != vb:
            return False
    return True


def _merge_pos_flags(attr, prev, mi, aligned):
    """保存正样本时只增不减地继承难例标记。

    - hard_example：原记录已有 / 本次显式标记 / 属性标签发生变化
    - det_hard_example：原记录已有 / 本次显式标记 / 原始检测 0 框且手动画框
    """
    prev = prev or {}
    label_changed = bool(prev) and not _attr_same(attr, prev.get("attr_dict"))
    hard = (bool(prev.get("hard_example")) or bool(mi.hard_example)
            or label_changed)
    det_hard = bool(aligned) and (
        not (mi.orig_boxes or [])
        or bool(prev.get("det_hard_example"))
        or bool(mi.det_hard_example))
    return hard, det_hard


def _tags_from_attr(attr):
    """按 attr_dict 中 >=0 / ==1 的维度生成标签。"""
    attr = attr or {}
    if int(attr.get("g", 0) or 0) == 1:
        return ["木履"]
    tags = []
    h = int(attr.get("h", -1))
    t = int(attr.get("t", -1))
    b = int(attr.get("b", -1))
    fish = int(attr.get("fish", -1))
    if 0 <= h < len(ct.H_NAMES4):
        tags.append(ct.H_NAMES4[h])
    if 0 <= t < len(ct.T_NAMES):
        tags.append(ct.T_NAMES[t])
    if 0 <= b < len(ct.C_NAMES):
        tags.append(ct.C_NAMES[b])
    if fish == 1:
        tags.append("鱼嘴")
    return tags


def _pos_entry(e):
    if not isinstance(e, dict):
        return None
    if "attr_dict" in e:
        return e
    # 旧版根清单迁移：h/t/base/fish/g + 检测框 → 新 schema
    # 旧 h 为 3 分类（中跟/高跟/恨天高），顺延到 4 分类（低跟/中跟/高跟/恨天高）
    h0 = int(e.get("h", -1))
    h4 = h0 + 1 if 0 <= h0 <= 2 else h0
    attr = {"h": h4, "t": int(e.get("t", -1)),
            "b": int(e.get("base", -1)), "fish": int(e.get("fish", -1)),
            "g": int(e.get("g", 0) or 0)}
    boxes = e.get("检测框") or ([e["主框"]] if e.get("主框") else [])
    return {"tags": _tags_from_attr(attr), "attr_dict": attr,
            "boxes": _round_boxes(boxes), "box_refined": False,
            "hard_example": False,
            "det_hard_example": bool(e.get("det_hard_example", False)),
            "updated_at": str(e.get("updated_at") or "")}


def _pos_csv_row(rel, e):
    attr = e.get("attr_dict") or {}
    return [rel, "|".join(e.get("tags") or []),
            attr.get("h", -1), attr.get("t", -1), attr.get("b", -1),
            attr.get("fish", -1), attr.get("g", 0),
            len(e.get("boxes") or []),
            json.dumps(e.get("boxes") or [], ensure_ascii=False),
            e.get("box_refined", False), e.get("hard_example", False),
            e.get("det_hard_example", False), e.get("updated_at", "")]


def read_pos_manifest():
    STATE_DB.migrate_samples_json(POS_ROOT, "pos", normalizer=_pos_entry)
    raw = STATE_DB.load_samples(POS_ROOT, "pos")
    out = {}
    for rel, e in raw.items():
        ne = _pos_entry(e)
        if ne is not None:
            out[rel] = ne
    return out


def _manifest_lock_error(root):
    """SQLite WAL 模式下不再受 tags.csv 文件锁占用影响。"""
    return None


def write_pos_manifest(data):
    POS_ROOT.mkdir(parents=True, exist_ok=True)
    STATE_DB.migrate_samples_json(POS_ROOT, "pos", normalizer=_pos_entry)
    ordered = dict(sorted(data.items(), key=lambda kv: kv[0].lower()))
    STATE_DB.replace_samples(POS_ROOT, "pos", ordered)
    _invalidate_manifest_cache("pos")


def export_pos_snapshot():
    """训练启动前按需从 SQLite 导出只读正样本 tags.json 快照。"""
    POS_ROOT.mkdir(parents=True, exist_ok=True)
    STATE_DB.migrate_samples_json(POS_ROOT, "pos", normalizer=_pos_entry)
    return STATE_DB.export_samples_snapshot(
        POS_ROOT, "pos", POS_ROOT / "tags.json",
    )


def build_pos_entry(attr, boxes, box_refined, hard_example, det_hard_example=False):
    # 一字带与鱼嘴互斥：一字带自动联动非鱼嘴（fish=0）
    if int(attr.get("b", -1)) == 0:
        attr = dict(attr)
        attr["fish"] = 0
    return {"tags": _tags_from_attr(attr),
            "attr_dict": {"h": int(attr.get("h", -1)),
                          "t": int(attr.get("t", -1)),
                          "b": int(attr.get("b", -1)),
                          "fish": int(attr.get("fish", -1)),
                          "g": int(attr.get("g", 0))},
            "boxes": _round_boxes(boxes), "box_refined": bool(box_refined),
            "hard_example": bool(hard_example),
            "det_hard_example": bool(det_hard_example),
            "updated_at": _now_str()}


def append_pos_entries(updates):
    """一次请求内批量追加/更新正样本根清单。updates: [(rel, entry, prev)]"""
    return apply_pos_entries(updates, ())


def apply_pos_entries(updates, removals=()):
    """更新+删除同一次 SQLite 事务完成，避免 PNG→JPG 后新旧键半更新。"""
    if not updates and not removals:
        return None
    with POS_MANIFEST_LOCK:
        try:
            POS_ROOT.mkdir(parents=True, exist_ok=True)
            STATE_DB.migrate_samples_json(POS_ROOT, "pos", normalizer=_pos_entry)
            STATE_DB.apply_sample_changes(
                POS_ROOT, "pos",
                updates=[(rel, entry) for rel, entry, _prev in (updates or ())],
                removals=list(removals or ()),
            )
            _invalidate_manifest_cache("pos")
            return None
        except Exception as e:
            return str(e)


def _result_snapshot(res):
    if not isinstance(res, dict):
        return None
    return {"boxes": res.get("boxes"),
            "tags": list(res.get("tags") or []),
            "h": res.get("h"), "t": res.get("t"),
            "c": res.get("c"), "g": res.get("g"),
            "box_refined": bool(res.get("box_refined")),
            "bag_aligned": bool(res.get("bag_aligned")),
            "raw_heel_height": res.get("raw_heel_height", ""),
            "bag_heel_height": res.get("bag_heel_height", ""),
            "pw": res.get("pw"), "ph": res.get("ph")}


def _restore_result_snapshot(res, snap):
    if not isinstance(res, dict) or not snap:
        return
    for k, v in snap.items():
        res[k] = list(v) if isinstance(v, list) else v


def restore_pos_entry(rel, prev):
    with POS_MANIFEST_LOCK:
        STATE_DB.migrate_samples_json(POS_ROOT, "pos", normalizer=_pos_entry)
        if prev is None:
            STATE_DB.apply_sample_changes(POS_ROOT, "pos", removals=[rel])
        else:
            STATE_DB.apply_sample_changes(POS_ROOT, "pos", updates=[(rel, prev)])
        _invalidate_manifest_cache("pos")


def _neg_entry(e):
    if not isinstance(e, dict):
        return None
    tags = e.get("tags")
    if not isinstance(tags, list):
        tags = e.get("标签")
        if not isinstance(tags, list):
            tags = e.get("识别到的标签")
    tags = [str(x) for x in tags] if isinstance(tags, list) else []
    attr = {"h": -1, "t": -1, "b": -1, "fish": -1, "g": -1}
    out = {"tags": tags, "attr_dict": attr,
           "boxes": _round_boxes(e.get("boxes")),
           "box_refined": bool(e.get("box_refined", False)),
           "hard_example": bool(e.get("hard_example", False)),
           "wrong_pred": True,
           "reason": str(e.get("reason") or e.get("原因") or ""),
           "updated_at": str(e.get("updated_at") or "")}
    if e.get("has_shoe"):
        out["has_shoe"] = True
    if e.get("linked_pos"):
        out["linked_pos"] = str(e.get("linked_pos"))
    if e.get("added_at"):
        out["added_at"] = str(e.get("added_at"))
    return out


def read_neg_manifest():
    STATE_DB.migrate_samples_json(NEG_ROOT, "neg", normalizer=_neg_entry)
    raw = STATE_DB.load_samples(NEG_ROOT, "neg")
    out = {}
    for rel, e in raw.items():
        ne = _neg_entry(e)
        if ne is not None:
            out[rel] = ne
    return out


def write_neg_manifest(data):
    NEG_ROOT.mkdir(parents=True, exist_ok=True)
    STATE_DB.migrate_samples_json(NEG_ROOT, "neg", normalizer=_neg_entry)
    ordered = dict(sorted(data.items(), key=lambda kv: kv[0].lower()))
    STATE_DB.replace_samples(NEG_ROOT, "neg", ordered)
    _invalidate_manifest_cache("neg")


def export_neg_snapshot():
    """训练启动前按需从 SQLite 导出只读负样本 tags.json 快照。"""
    NEG_ROOT.mkdir(parents=True, exist_ok=True)
    STATE_DB.migrate_samples_json(NEG_ROOT, "neg", normalizer=_neg_entry)
    return STATE_DB.export_samples_snapshot(
        NEG_ROOT, "neg", NEG_ROOT / "tags.json",
    )


def build_neg_entry(tags, reason, boxes, has_shoe=False, linked_pos=""):
    ent = {"tags": [str(t) for t in (tags or [])],
           "attr_dict": {"h": -1, "t": -1, "b": -1, "fish": -1, "g": -1},
           "boxes": _round_boxes(boxes), "box_refined": False,
           "hard_example": False, "wrong_pred": True,
           "reason": str(reason or ""), "updated_at": _now_str()}
    if has_shoe:
        ent["has_shoe"] = True
    if linked_pos:
        ent["linked_pos"] = str(linked_pos)
    return ent


def append_neg_entries(updates):
    """一次请求内批量追加/更新负样本根清单。updates: [(rel, entry, prev)]"""
    return apply_neg_entries(updates, ())


def apply_neg_entries(updates, removals=()):
    """更新+删除同一次 SQLite 事务完成，避免半更新或残留。"""
    if not updates and not removals:
        return None
    with NEG_MANIFEST_LOCK:
        try:
            NEG_ROOT.mkdir(parents=True, exist_ok=True)
            STATE_DB.migrate_samples_json(NEG_ROOT, "neg", normalizer=_neg_entry)
            STATE_DB.apply_sample_changes(
                NEG_ROOT, "neg",
                updates=[(rel, entry) for rel, entry, _prev in (updates or ())],
                removals=list(removals or ()),
            )
            _invalidate_manifest_cache("neg")
            return None
        except Exception as e:
            return str(e)


def restore_neg_entry(rel, prev):
    with NEG_MANIFEST_LOCK:
        STATE_DB.migrate_samples_json(NEG_ROOT, "neg", normalizer=_neg_entry)
        if prev is None:
            STATE_DB.apply_sample_changes(NEG_ROOT, "neg", removals=[rel])
        else:
            STATE_DB.apply_sample_changes(NEG_ROOT, "neg", updates=[(rel, prev)])
        _invalidate_manifest_cache("neg")


_MANIFEST_CACHE = {"pos": {}, "neg": {}}
_MANIFEST_CACHE_LOCK = threading.Lock()


def _invalidate_manifest_cache(kind=None):
    with _MANIFEST_CACHE_LOCK:
        for k in (_MANIFEST_CACHE if kind is None else (kind,)):
            _MANIFEST_CACHE[k] = {}


def _manifest_index(kind, root, fname):
    rkey = norm_path_key(root)
    if kind == "pos":
        STATE_DB.migrate_samples_json(root, "pos", normalizer=_pos_entry)
    else:
        STATE_DB.migrate_samples_json(root, "neg", normalizer=_neg_entry)
    rev = STATE_DB.get_samples_revision(rkey, kind)
    with _MANIFEST_CACHE_LOCK:
        c = _MANIFEST_CACHE.get(kind) or {}
        if c.get("root") == rkey and c.get("rev") == rev:
            return c.get("idx") or {}
    idx = {}
    try:
        data = read_pos_manifest() if kind == "pos" else read_neg_manifest()
    except Exception:
        data = {}
    for rel, e in data.items():
        idx[_pos_norm(rel)] = e
    with _MANIFEST_CACHE_LOCK:
        _MANIFEST_CACHE[kind] = {"root": rkey, "rev": rev, "idx": idx}
    return idx


def _rel_key(p: Path, root: Path):
    try:
        return p.resolve().relative_to(root.resolve()).as_posix().lower()
    except Exception:
        return None


def apply_manifest_overlay(batch):
    """扫描/上传每批结果落库前，用根清单覆盖识别结果，避免重复识别偏差。"""
    if not batch:
        return
    pos_idx = _manifest_index("pos", POS_ROOT, "tags.json")
    neg_idx = _manifest_index("neg", NEG_ROOT, "tags.json")
    with ITEMS_LOCK:
        items = {r.get("id"): ITEMS.get(r.get("id")) for r in batch}
    for res in batch:
        it = items.get(res.get("id"))
        if not it:
            continue
        p = Path(it.get("path") or "")
        rel_pos = _rel_key(p, POS_ROOT)
        if rel_pos:
            res["inplace"] = True
        if pos_idx:
            rel = rel_pos
            e = pos_idx.get(rel) if rel else None
            if e:
                attr = e.get("attr_dict") or {}
                res["boxes"] = _round_boxes(e.get("boxes"))
                if neg_idx and rel:
                    linked_nb = []
                    for _ne in neg_idx.values():
                        if (isinstance(_ne, dict)
                                and _pos_norm(str(_ne.get("linked_pos") or "")) == rel):
                            linked_nb = _round_boxes(_ne.get("boxes"))
                            break
                    res["neg_boxes"] = linked_nb
                res["tags"] = list(e.get("tags") or [])
                res["g"] = int(attr.get("g", 0) or 0) == 1
                res["skip"] = False
                res["uncertain"] = False
                res["from_manifest"] = True
                continue
        if neg_idx:
            rel = _rel_key(p, NEG_ROOT)
            e = neg_idx.get(rel) if rel else None
            if e:
                res["boxes"] = _round_boxes(e.get("boxes"))
                res["tags"] = list(e.get("tags") or [])
                res["skip"] = True
                res["from_manifest"] = True


def read_drafts(*, strict=False):
    with _DRAFT_LATEST_LOCK:
        latest = _DRAFT_LATEST
    if latest is not None:
        return copy.deepcopy(latest)
    try:
        STATE_DB.migrate_drafts_json(DRAFTS_F)
        data = STATE_DB.load_all_drafts()
        return data if isinstance(data, dict) else {}
    except Exception:
        if strict:
            raise
        return {}


def _write_drafts_db(data):
    try:
        STATE_DB.replace_all_drafts(data)
    except Exception as e:
        print(f"draft db write failed: {e}", flush=True)


def _write_draft_deltas_db(upserts, deletes, *, strict=False):
    try:
        with STATE_DB.transaction() as conn:
            if deletes:
                conn.executemany("DELETE FROM drafts WHERE draft_key = ?", [(str(k),) for k in deletes])
            if upserts:
                now = _now_str()
                conn.executemany(
                    "INSERT OR REPLACE INTO drafts(draft_key, updated_at, payload_json) VALUES (?, ?, ?)",
                    [
                        (str(k), str(v.get("updated_at") or now), json.dumps(v, ensure_ascii=False, separators=(",", ":")))
                        for k, v in upserts
                    ],
                )
    except Exception as e:
        if strict:
            raise
        print(f"draft delta db write failed: {e}", flush=True)


def _publish_drafts(snapshot):
    global _DRAFT_LATEST, _DRAFT_VERSION
    with _DRAFT_LATEST_LOCK:
        _DRAFT_LATEST = snapshot
        _DRAFT_VERSION += 1


def write_drafts(data, upserts=None, deletes=None):
    """草稿先更新内存快照，增量或全量落盘到 SQLite。"""
    snapshot = copy.deepcopy(data)
    _publish_drafts(snapshot)
    if upserts is not None or deletes is not None:
        u_copy = [(k, copy.deepcopy(v)) for k, v in (upserts or ())] 
        d_copy = list(deletes or ())
        DRAFT_IO_POOL.submit(_write_draft_deltas_db, u_copy, d_copy)
    else:
        DRAFT_IO_POOL.submit(_write_drafts_db, snapshot)


def _network_drive_map():
    """读取当前用户映射的网络驱动器（仅注册表，无网络请求）。"""
    out = {}
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Network") as root:
            i = 0
            while True:
                try:
                    name = winreg.EnumKey(root, i)
                except OSError:
                    break
                try:
                    with winreg.OpenKey(root, name) as k:
                        remote, _ = winreg.QueryValueEx(k, "RemotePath")
                    if isinstance(remote, str) and remote:
                        out[name.lower() + ":"] = remote.rstrip("\\")
                except OSError:
                    pass
                i += 1
    except Exception:
        pass
    return out


_NET_DRIVES = _network_drive_map()


def _draft_key(p):
    # 只做字符串规范化 + 注册表映射盘换算：Path.resolve() 在 SMB 上会
    # 逐张访问网络，历史打开对上千张图各做一次会把接口拖到几十秒。
    try:
        key = os.path.normcase(os.path.abspath(str(p)))
        drive, rest = os.path.splitdrive(key)
        unc = _NET_DRIVES.get(drive.lower())
        return os.path.normcase(unc + rest) if unc else key
    except Exception:
        return str(p).lower()


def _draft_key_variants(p):
    """主键（映射盘转 UNC）+ 原始盘符键，兼容历史遗留草稿。"""
    keys = [_draft_key(p)]
    try:
        raw = os.path.normcase(os.path.abspath(str(p)))
        if raw not in keys:
            keys.append(raw)
    except Exception:
        pass
    return keys


def _find_draft(idx, p):
    for k in _draft_key_variants(p):
        d = idx.get(k)
        if d is not None:
            return d
    return None


def _image_digest(path):
    with path.open("rb") as image:
        return hashlib.file_digest(image, "sha256").hexdigest()


def _draft_matches_image(draft, path):
    try:
        st = path.stat()
        if int(draft.get("size", -1)) != st.st_size:
            return False
        digest = draft.get("content_sha256")
        if digest:
            return digest == _image_digest(path)
        return int(draft.get("mtime_ns", -1)) == st.st_mtime_ns
    except (OSError, TypeError, ValueError):
        return False


def _draft_index():
    with _DRAFT_LATEST_LOCK:
        ver = _DRAFT_VERSION
    with DRAFT_LOCK:
        c = _DRAFT_CACHE
        if c.get("file") == str(DRAFTS_F) and c.get("version") == ver:
            return c.get("idx") or {}
    idx = read_drafts()
    with DRAFT_LOCK:
        _DRAFT_CACHE.update({"file": str(DRAFTS_F), "version": ver, "idx": idx})
    return idx


def apply_draft_overlay(batch):
    """未归档的源图：用本地标注草稿恢复手工框与标签（文件未变动时）。"""
    if not batch:
        return
    idx = _draft_index()
    if not idx:
        return
    with ITEMS_LOCK:
        items = {r.get("id"): ITEMS.get(r.get("id")) for r in batch}
    for res in batch:
        if res.get("from_manifest") or res.get("moved"):
            continue
        it = items.get(res.get("id"))
        if not it:
            continue
        p = Path(it.get("path") or "")
        # 先查是否有草稿，避免为每个条目都 stat 源文件；
        # SMB 历史动辄上千张，逐张 stat 会带来几十秒的网络往返。
        d = _find_draft(idx, p)
        if not d or not _draft_matches_image(d, p):
            continue
        res["orig_boxes"] = _round_boxes(res.get("boxes"))
        res["orig_neg_boxes"] = _round_boxes(res.get("neg_boxes"))
        if not res.get("orig_tags"):
            res["orig_tags"] = list(res.get("tags") or [])
        if res.get("orig_g") is None:
            res["orig_g"] = bool(res.get("g"))
        if isinstance(d.get("boxes"), list):
            res["boxes"] = _round_boxes(d["boxes"])
        if isinstance(d.get("neg_boxes"), list):
            res["neg_boxes"] = _round_boxes(d["neg_boxes"])
        res["h"] = str(d.get("h") or "")
        res["t"] = str(d.get("t") or "")
        res["c"] = str(d.get("c") or "")
        try:
            res["fish"] = int(d.get("fish", -1))
        except (TypeError, ValueError):
            res["fish"] = -1
        res["g"] = bool(d.get("g"))
        res["box_refined"] = bool(d.get("box_refined"))
        res["draft"] = True


@app.post("/api/draft/save")
def draft_save(req: DraftReq):
    with DRAFT_LOCK:
        data = read_drafts()
        saved = removed = 0
        upserts = []
        deletes = []
        for di in req.items:
            with ITEMS_LOCK:
                it = ITEMS.get(di.id)
            if not it:
                continue
            p = Path(it.get("path") or "")
            keys = _draft_key_variants(p)
            key = keys[0]
            if not di.changed:
                for k in keys:
                    if data.pop(k, None) is not None:
                        removed += 1
                        deletes.append(k)
                continue
            try:
                st = p.stat()
            except OSError:
                for k in keys:
                    if data.pop(k, None) is not None:
                        deletes.append(k)
                continue
            for k in keys[1:]:
                if data.pop(k, None) is not None:
                    deletes.append(k)
            entry = {"mtime_ns": st.st_mtime_ns, "size": st.st_size,
                     "boxes": _round_boxes(di.boxes),
                     "neg_boxes": _round_boxes(di.neg_boxes),
                     "h": di.h, "t": di.t, "c": di.c,
                     "fish": int(di.fish), "g": bool(di.g),
                     "box_refined": bool(di.box_refined),
                     "updated_at": _now_str()}
            data[key] = entry
            upserts.append((key, entry))
            saved += 1
        if upserts or deletes:
            write_drafts(data, upserts=upserts, deletes=deletes)
    return {"ok": True, "saved": saved, "removed": removed, "entries": len(data)}


_STATIC_DIR = WEBAPP / "static"
_STATIC_VER_RE = re.compile(r'(/static/([A-Za-z0-9_.-]+))\?v=[^"\'\s>]+')


def _render_index_html() -> str:
    """按各静态文件实际 mtime 自动注入 ?v= 版本号，避免改完前端后命中浏览器旧缓存。"""
    html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")

    def _stamp(m):
        url_path, fname = m.group(1), m.group(2)
        fp = _STATIC_DIR / fname
        try:
            ver = int(fp.stat().st_mtime)
        except OSError:
            return m.group(0)
        return f"{url_path}?v={ver}"

    return _STATIC_VER_RE.sub(_stamp, html)


@app.get("/", response_class=HTMLResponse)
def index():
    return _render_index_html()


@app.get("/samples", response_class=HTMLResponse)
def samples_page():
    return _render_index_html()


@app.get("/logs", response_class=HTMLResponse)
def logs_page():
    return _render_index_html()


@app.get("/api/status")
def status(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not _is_web_authenticated(request):
        return {"ok": True}
    return {"model": MODEL_NAME, "models": _active_models(),
            "models_dir": str(_models), "device": ct.DEV,
            "pos_root": str(POS_ROOT),
            "neg_root": str(NEG_ROOT), "items": len(ITEMS), "test_mode": TEST_MODE,
            "bag_heel_align": bool(BAG_ALIGN_ENABLED),
            "compress_threshold_mb": SETTINGS["compress_threshold_mb"],
            "compress_max_mb": SETTINGS["compress_max_mb"]}


@app.get("/api/models/list")
def models_list(dir: str = ""):
    """列出模型目录下可用于三段式的权重（按前缀分组）。"""
    d = Path(dir.strip()) if (dir or "").strip() else _models
    if not d.is_dir():
        return {"ok": False, "error": f"模型目录不存在: {d}"}
    groups = {"det": [], "gate": [], "attr": []}
    try:
        files = [p for p in d.glob("*.pt") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    except Exception as e:
        return {"ok": False, "error": f"读取模型目录失败: {e}"}
    for p in files:
        kind = _model_kind(p.name)
        if kind:
            groups[kind].append(p.name)
    active = {}
    try:
        active = json.loads((d / "active_models.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"ok": True, "dir": str(d), "models": groups, "active": active}


class AuthSetupReq(BaseModel):
    username: str = "admin"
    password: str
    confirm_password: str = ""


class AuthLoginReq(BaseModel):
    username: str
    password: str


class AuthCredentialsReq(BaseModel):
    current_password: str
    new_username: str = ""
    new_password: str = ""
    confirm_password: str = ""


@app.get("/api/auth/status")
def auth_status(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    authed = _is_web_authenticated(request)
    needs_setup = (not TEST_MODE) and (not _auth_has_password())
    uname = _auth_username()
    visible_user = uname if (authed or needs_setup or uname == "admin") else ""
    return {
        "ok": True,
        "authenticated": authed,
        "needs_setup": needs_setup,
        "username": visible_user,
        "test_mode": TEST_MODE,
    }


@app.post("/api/auth/setup")
def auth_setup(req: AuthSetupReq, request: Request):
    with _AUTH_LOCK:
        if _auth_has_password():
            raise HTTPException(status_code=403, detail="已设置管理员密码，请直接登录")
        uname = _validate_username(req.username or "admin")
        pwd = _validate_password(req.password)
        if req.confirm_password != pwd:
            raise HTTPException(status_code=400, detail="两次输入的密码不一致")
        auth_settings = {"auth_username": uname, "auth_password_hash": _hash_password(pwd),
                         "auth_token_version": 1, "auth_secret": secrets.token_hex(32)}
        save_settings({**SETTINGS, **auth_settings})
        SETTINGS.update(auth_settings)
        resp = JSONResponse({"ok": True, "username": uname})
        _set_auth_cookie(resp, request)
    return resp


@app.post("/api/auth/login")
def auth_login(req: AuthLoginReq, request: Request):
    if not _auth_has_password():
        raise HTTPException(status_code=400, detail="首次使用请先设置管理员密码")
    ip = (request.client.host if request.client else "") or "unknown"
    with _AUTH_LOCK:
        now = time.monotonic()
        hist = [t for t in _AUTH_FAILS.get(ip, []) if now - t < _AUTH_FAIL_WINDOW]
        if len(hist) >= _AUTH_FAIL_MAX:
            raise HTTPException(status_code=429, detail="登录尝试过于频繁，请稍后再试")
        ok_user = hmac.compare_digest(req.username.strip().encode("utf-8"), _auth_username().encode("utf-8"))
        ok_pwd = len(req.password) <= 128 and _verify_password(req.password, SETTINGS.get("auth_password_hash", ""))
        if not (ok_user and ok_pwd):
            _AUTH_FAILS[ip] = hist + [now]
            raise HTTPException(status_code=401, detail="账号或密码错误")
        _AUTH_FAILS.pop(ip, None)
        resp = JSONResponse({"ok": True, "username": _auth_username()})
        _set_auth_cookie(resp, request)
    return resp


@app.post("/api/auth/logout")
def auth_logout():
    resp = JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})
    resp.delete_cookie(_AUTH_COOKIE_NAME, path="/")
    return resp


@app.post("/api/auth/credentials")
def auth_update_credentials(req: AuthCredentialsReq, request: Request):
    with _AUTH_LOCK:
        if not _is_web_authenticated(request):
            raise HTTPException(status_code=401, detail="请先登录")
        if not _auth_has_password():
            raise HTTPException(status_code=400, detail="尚未初始化管理员密码")
        if len(req.current_password) > 128 or not _verify_password(req.current_password, SETTINGS.get("auth_password_hash", "")):
            raise HTTPException(status_code=401, detail="当前密码错误")
        cur_user = _auth_username()
        target_user = _validate_username(req.new_username) if req.new_username.strip() else cur_user
        username_changed = target_user != cur_user
        password_changed = bool(req.new_password)
        if not username_changed and not password_changed:
            raise HTTPException(status_code=400, detail="请填写新的账号或新密码")
        auth_settings = {"auth_username": target_user, "auth_token_version": _auth_token_version() + 1}
        if password_changed:
            new_pwd = _validate_password(req.new_password)
            if req.confirm_password != new_pwd:
                raise HTTPException(status_code=400, detail="两次输入的新密码不一致")
            auth_settings["auth_password_hash"] = _hash_password(new_pwd)
        save_settings({**SETTINGS, **auth_settings})
        SETTINGS.update(auth_settings)
        resp = JSONResponse({
            "ok": True,
            "username": target_user,
            "username_changed": username_changed,
            "password_changed": password_changed,
        })
        _set_auth_cookie(resp, request)
    return resp


@app.get("/api/settings")
def get_settings():
    return {"ok": True, "pos_root": str(POS_ROOT), "neg_root": str(NEG_ROOT),
            "models_dir": str(_models), "models": _active_models(),
            "model": MODEL_NAME,
            "compress_threshold_mb": SETTINGS["compress_threshold_mb"],
            "compress_max_mb": SETTINGS["compress_max_mb"], "test_mode": TEST_MODE,
            "api_token": SETTINGS.get("api_token", ""),
            "auth_username": _auth_username()}


@app.post("/api/token/generate")
def generate_token():
    """生成/轮换 PM 插件访问 Token，旧 Token 立即失效。"""
    token = secrets.token_urlsafe(32)
    SETTINGS["api_token"] = token
    save_settings(SETTINGS)
    return {"ok": True, "api_token": token}


def verify_pm_token(authorization: str) -> None:
    expected = SETTINGS.get("api_token", "")
    if not expected:
        raise HTTPException(status_code=401, detail="Web 端尚未生成访问 Token")
    got = authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""
    if not got or not secrets.compare_digest(got.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Token 无效")


class PMImageReq(BaseModel):
    image: str


PM_TAG_MAP = {"恨天高": "超高跟"}
PM_LOCK = threading.Lock()


def _pm_categories(res):
    """把 Web 端识别结果转成 LANraragi 标签类别；无法准确识别的图片不参与打标。"""
    if res.get("skip"):
        return []
    tags = res.get("tags") or []
    if "木履" in tags:
        return ["木履"]
    review = bool(res.get("h_review"))
    if res.get("uncertain") and not review:
        return []
    out = []
    for tg in tags:
        if tg in ct.H_NAMES4:
            if review:
                continue  # 跟高待复核：不自动输出跟高，其余类别保留
            out.append(PM_TAG_MAP.get(tg, tg))
        elif tg in ct.C_NAMES:
            out.append(tg)
    return out


@app.post("/api/pm/recognize")
def pm_recognize(req: PMImageReq, authorization: str = Header("")):
    """供 HighHeelCN.pm 调用：识别单张图片，返回标签类别与置信度。"""
    verify_pm_token(authorization)
    if studio_api.training_active():
        raise HTTPException(status_code=503, detail="训练占用显卡中，请稍后")
    b64 = req.image.strip()
    if b64.startswith("data:") and "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64)
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="图片解码失败")
    try:
        gx = ct.cnn_crop(im)
    except Exception:
        gx = None
    with PM_LOCK:
        res = _process_batch([({"id": uuid.uuid4().hex, "name": "pm"}, im, gx, None, None)],
                             thumbs=False)[0]
    return {"ok": True, "categories": _pm_categories(res),
            "confidence": res.get("conf", 0.0),
            "uncertain": bool(res.get("uncertain")),
            "h_review": bool(res.get("h_review")),
            "review_reason": res.get("review_reason", "")}


def _pm_classify_paths(paths):
    """对解包出来的图片分批跑门控 + 属性模型。"""
    results = []
    for i in range(0, len(paths), BATCH):
        studio_api.wait_if_training()
        loaded = []
        for p in paths[i:i + BATCH]:
            meta = {"id": uuid.uuid4().hex, "name": Path(p).name}
            try:
                im = load_rgb(p)
                gx = ct.cnn_crop(im)
                loaded.append((meta, im, gx, None, None))
            except Exception as e:
                loaded.append((meta, None, None, e, None))
        with PM_LOCK:
            results.extend(_process_batch(loaded, thumbs=False))
    return results


def _pm_tags_from_results(results):
    """按档案汇总标签：跟高取最高一档；木履/鱼嘴/一字带独立；半包/全包互斥且需有跟高。"""
    found, analyzed, skipped = {}, 0, 0
    for res in results:
        if res.get("skip"):
            skipped += 1
            continue
        analyzed += 1
        for c in _pm_categories(res):
            found[c] = found.get(c, 0) + 1
    height = ""
    for h in ("超高跟", "高跟", "中跟"):
        if found.get(h):
            height = f"女性:识别{h}"
            break
    tags = []
    if height:
        tags.append(height)
    if found.get("木履"):
        tags.append("女性:识别木履")
    if found.get("鱼嘴"):
        tags.append("女性:识别鱼嘴")
    if found.get("一字带"):
        tags.append("女性:识别一字带")
    # 半包/全包互斥：整档只保留命中更多的一类（平票取全包），且需存在跟高标签
    cover = ""
    if found.get("半包") or found.get("全包"):
        cover = "全包" if found.get("全包", 0) >= found.get("半包", 0) else "半包"
    if height and cover:
        tags.append(f"女性:识别{cover}鞋型")
    return tags, found, analyzed, skipped


@app.post("/api/pm/archive")
def pm_archive(archive: UploadFile = File(...), authorization: str = Header("")):
    """供 HighHeelCN.pm 调用：上传整个压缩包，Web 端解包识别并直接返回 LANraragi 标签。"""
    verify_pm_token(authorization)
    if studio_api.training_active():
        raise HTTPException(status_code=503, detail="训练占用显卡中，请稍后")
    suffix = Path(archive.filename or "").suffix.lower()
    suffix = ".zip" if suffix == ".cbz" else ".rar" if suffix == ".cbr" else suffix
    if suffix not in ARCHIVE_EXTS:
        raise HTTPException(status_code=400, detail="仅支持 zip/rar/7z 压缩包")
    work_dir = TMP / f"pm_{uuid.uuid4().hex}"
    with PM_TEMP_LOCK:
        work_dir.mkdir(parents=True, exist_ok=True)
        ACTIVE_PM_TEMP.add(work_dir)
    dst = work_dir / f"archive{suffix}"
    extract_dir = work_dir / "files"
    try:
        with dst.open("wb") as f:
            while True:
                chunk = archive.file.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        aname = archive.filename or dst.name
        pm_warns = []
        try:
            entries = extract_archive_entries(dst, out_dir=extract_dir,
                                              warnings=pm_warns,
                                              archive_name=aname)
        except Exception as e:
            LOGS.add("tag", "pm", "error", f"PM 插件解压失败：{aname}",
                     summary=str(e), stats={"压缩包": aname})
            raise HTTPException(status_code=400, detail=f"解压失败: {e}")
        if not entries:
            LOGS.add("tag", "pm", "warn", f"PM 插件压缩包无图片：{aname}",
                     summary="压缩包中没有可分析的图片", stats={"压缩包": aname, "总数量": 0})
            raise HTTPException(status_code=400, detail="压缩包中没有可分析的图片")
        groups = {}
        for p, rel in entries:
            groups.setdefault(archive_bag_key(dst, rel), []).append(p)
        results, bag_stats = [], []
        for bag, ps in groups.items():
            rs = _pm_classify_paths(ps)
            for r in rs:
                r["bag"] = bag
            st = align_bag_heel_results(rs)
            for r in rs:
                if r.get("bag_aligned"):
                    r["folder"] = _folder_from_tags(r.get("tags") or [])
                    r["status"] = f"同组跟高对齐：{r.get('bag_heel_height', '')}"
            if st.get("valid", 0) >= 3:
                bag_stats.append(st)
            results.extend(rs)
        tags, found, analyzed, skipped = _pm_tags_from_results(results)
        LOGS.add("tag", "pm", "warn" if pm_warns else "info",
                 f"PM 插件识别完成：{aname}",
                 summary=f"总计 {len(entries)} 张 · 命中 {analyzed} · 跳过 {skipped} · 标签：{' / '.join(tags) or '无'}",
                 stats={"压缩包": aname, "总数量": len(entries), "命中": analyzed, "跳过": skipped},
                 details=pm_warns)
        return {"ok": True, "tags": tags, "hits": found, "total": len(entries),
                "analyzed": analyzed, "skipped": skipped,
                "bag_aligned": sum(int(s.get("aligned", 0))
                                   for s in bag_stats),
                "bag_stats": bag_stats}
    finally:
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        finally:
            with PM_TEMP_LOCK:
                ACTIVE_PM_TEMP.discard(work_dir)


@app.post("/api/settings")
def update_settings(req: SettingsReq):
    global POS_ROOT, NEG_ROOT, SETTINGS, _models
    pos_s, neg_s = req.pos_root.strip(), req.neg_root.strip()
    if not pos_s or not neg_s:
        return {"ok": False, "error": "正/负样本目录不能为空"}
    pos, neg = Path(pos_s), Path(neg_s)
    if str(pos.resolve()).lower() == str(neg.resolve()).lower():
        return {"ok": False, "error": "正样本和负样本不能是同一个目录"}
    try:
        th = float(req.compress_threshold_mb)
        mx = float(req.compress_max_mb)
    except Exception:
        return {"ok": False, "error": "压缩参数必须是数字"}
    if th <= 0 or mx <= 0:
        return {"ok": False, "error": "压缩参数必须大于 0"}
    try:
        pos.mkdir(parents=True, exist_ok=True)
        neg.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return {"ok": False, "error": f"目录不可用: {e}"}
    if not pos.is_dir() or not neg.is_dir():
        return {"ok": False, "error": "目录不可用"}

    # ---- 模型目录与三段式权重 ----
    new_dir = Path(req.models_dir.strip()) if (req.models_dir or "").strip() else _models
    if not new_dir.is_dir():
        return {"ok": False, "error": f"模型目录不存在: {new_dir}"}
    sel = {"det": (req.det or "").strip(), "gate": (req.gate or "").strip(),
           "attr": (req.attr or "").strip()}
    old_models = _models
    old_act = _active_models()
    if any(sel.values()):
        if not all(sel.values()):
            return {"ok": False, "error": "门控/属性/检测器模型都必须选择"}
        for kind, name in sel.items():
            if not (new_dir / name).is_file():
                return {"ok": False, "error": f"模型文件不存在: {name}"}
            if _model_kind(name) and _model_kind(name) != kind:
                return {"ok": False, "error": f"{name} 不是{kind}模型"}
        new_act = sel
    elif new_dir.resolve() != old_models.resolve():
        return {"ok": False, "error": "切换模型目录时必须选择三套模型"}
    else:
        new_act = old_act
    models_changed = (new_dir.resolve() != old_models.resolve()) or new_act != old_act
    if models_changed:
        with JOBS_LOCK:
            running = bool(CURRENT_JOB and CURRENT_JOB.status == "running")
        if running:
            return {"ok": False, "error": "识别进行中，不能切换模型"}
        if studio_api.training_active():
            return {"ok": False, "error": "训练占用显卡中，不能切换模型"}

    old_settings = SETTINGS
    old_pos, old_neg = POS_ROOT, NEG_ROOT
    old_act_f = old_models / "active_models.json"
    old_act_txt = None
    if old_act_f.is_file():
        try:
            old_act_txt = old_act_f.read_text(encoding="utf-8")
        except Exception:
            old_act_txt = None
    new_act_f = new_dir / "active_models.json"
    new_act_old = None
    if new_act_f.is_file() and new_act_f.resolve() != old_act_f.resolve():
        try:
            new_act_old = new_act_f.read_text(encoding="utf-8")
        except Exception:
            new_act_old = None

    SETTINGS = dict(SETTINGS)
    SETTINGS.update({"pos_root": str(pos), "neg_root": str(neg),
                     "models_dir": str(new_dir),
                     "compress_threshold_mb": th, "compress_max_mb": mx})
    save_settings(SETTINGS)
    POS_ROOT, NEG_ROOT = pos, neg
    if models_changed or any(sel.values()):
        try:
            new_act_f.write_text(json.dumps(new_act, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
            _models = new_dir
            STUDIO_CTX["models"] = _models
            if models_changed:
                _reload_pipe()
        except Exception as e:
            # 新权重加载失败：指针、目录、设置全部回滚，并恢复旧模型
            SETTINGS = old_settings
            save_settings(SETTINGS)
            POS_ROOT, NEG_ROOT = old_pos, old_neg
            _models = old_models
            STUDIO_CTX["models"] = old_models
            try:
                if old_act_txt is not None:
                    old_act_f.write_text(old_act_txt, encoding="utf-8")
                elif old_act_f.is_file() and old_models.resolve() == new_dir.resolve():
                    old_act_f.unlink()
                if new_act_old is not None:
                    new_act_f.write_text(new_act_old, encoding="utf-8")
                elif new_dir.resolve() != old_models.resolve() and new_act_f.is_file():
                    new_act_f.unlink()
            except Exception:
                pass
            try:
                _reload_pipe()
            except Exception:
                pass
            LOGS.add("tag", "system", "error", "切换模型失败，已自动回滚",
                     summary=str(e), stats={"模型目录": str(new_dir)}, details=[str(e)])
            return {"ok": False, "error": f"模型加载失败，已回滚: {e}"}
        if models_changed:
            LOGS.add("tag", "system", "info", "线上模型已热重载",
                     summary=MODEL_NAME, stats={"模型目录": str(_models)})
    return {"ok": True, "pos_root": str(POS_ROOT), "neg_root": str(NEG_ROOT),
            "models_dir": str(_models), "models": _active_models(),
            "model": MODEL_NAME,
            "compress_threshold_mb": th, "compress_max_mb": mx,
            "api_token": SETTINGS.get("api_token", "")}


@app.get("/api/reasons")
def get_reasons():
    """负样本原因的预设列表（可在页面上快速配置）。"""
    return {"ok": True, "reasons": SETTINGS.get("neg_reasons") or []}


@app.post("/api/reasons")
def update_reasons(req: ReasonsReq):
    reasons = []
    for r in req.reasons:
        r = (r or "").strip()[:100]
        if r and r not in reasons:
            reasons.append(r)
    SETTINGS["neg_reasons"] = reasons[:30]
    save_settings(SETTINGS)
    return {"ok": True, "reasons": SETTINGS["neg_reasons"]}


@app.get("/api/history")
def history_list():
    with HISTORY_LOCK:
        entries = load_history()
    return {"ok": True, "max": MAX_HISTORY,
            "entries": [history_summary(e) for e in entries]}


@app.post("/api/history/save")
def history_save(req: HistorySyncReq):
    return {"ok": sync_history(req.adjustments, req.selected)}


@app.post("/api/history/open/{hid}")
def history_open(hid: str):
    with FILE_OP_LOCK:
        result = _history_open_impl(hid)
    _flush_history_cache_cleanup()
    return result


def _history_open_impl(hid: str):
    global CURRENT_SESSION
    with HISTORY_LOCK:
        entries = load_history()
    entry = next((e for e in entries if e.get("id") == hid), None)
    if not entry:
        return {"ok": False, "error": "历史记录不存在"}
    if _scan_job_running():
        return {"ok": False, "error": "正在识别中，请稍后再打开历史"}
    clear_items()
    out = []
    items, split_roots = _prepare_history_items(_dedupe_history_items(entry.get("items") or []))
    # 旧历史没有记录相对目录时，按来源根目录从文件路径反推
    src_root = None
    if entry.get("kind", "folder") == "folder" and entry.get("source"):
        try:
            src_root = Path(entry["source"])
        except Exception:
            src_root = None
    # 兼容旧历史快照：若历史里记录了 linked_neg_rel 但缺少 neg_boxes，从负样本清单补回
    neg_manifest_cache = None
    split_groups = {}
    with ITEMS_LOCK:
        for si in items:
            path = si.get("path") or ""
            name = si.get("name") or Path(path).name
            rel_dir = si.get("dir")
            if not isinstance(rel_dir, str) or not rel_dir:
                rel_dir = ""
                if src_root is not None:
                    undo = si.get("undo") or {}
                    # 已归档图片的当前路径在正/负样本里，需用 undo 记录的
                    # 原目录（src_dir）才能还原它属于哪个子文件夹。
                    cands = []
                    if undo.get("src_dir"):
                        cands.append(Path(undo["src_dir"]))
                    cands.append(Path(path).parent)
                    resolved = False
                    for d in cands:
                        try:
                            rel = d.relative_to(src_root).as_posix()
                            rel_dir = "" if rel == "." else rel
                            resolved = True
                            break
                        except Exception:
                            continue
                    if not resolved and undo.get("dst"):
                        dst = Path(undo["dst"])
                        for root in (POS_ROOT, NEG_ROOT):
                            try:
                                rel = dst.parent.relative_to(root).as_posix()
                                rel_dir = "" if rel == "." else rel
                                break
                            except Exception:
                                continue
            res = si.get("result") or {}
            # 历史快照已保存像素宽高，直接使用；只有旧数据缺尺寸时才读原图。
            # 以前逐张 Image.open 会在 SMB 目录上产生数千次网络往返，打开历史极慢。
            pw = int(res.get("pw") or res.get("w") or 0)
            ph = int(res.get("ph") or 0)
            if (not pw or not ph) and res.get("boxes"):
                try:
                    with Image.open(path) as im:
                        if im.width and im.height:
                            res["pw"], res["ph"] = im.width, im.height
                except Exception:
                    pass
            adj = si.get("adjust") or {}
            tags = list(res.get("tags") or [])
            gflag = bool(res.get("g"))
            fish = None
            if adj:
                h = adj.get("h", ""); t = adj.get("t", "")
                cp = adj.get("c_parts")
                if not isinstance(cp, list):
                    # 旧历史：先看 c 组合串；没有记录鞋型时回退到结果标签里的鞋型
                    cp = _split_c(adj.get("c"))
                    if not cp and "c_parts" not in adj:
                        cp = _shoe_parts_from_tags(res.get("tags"))
                raw_fish = adj.get("fish")
                try:
                    fish = int(raw_fish) if raw_fish is not None else None
                except (TypeError, ValueError):
                    fish = None
                if fish not in (0, 1, -1):
                    fish = None
                cp = [p for p in cp if p != "鱼嘴"]
                if fish is None:
                    fish = 1 if "鱼嘴" in (res.get("tags") or []) else -1
                tags = [x for x in [h, t] if x] + cp
                if fish == 1:
                    tags.append("鱼嘴")
                gflag = h == "木履"
                if gflag:
                    tags = ["木履", "无视跟高"]
                    fish = -1
            if fish is None:
                fish = 1 if "鱼嘴" in tags else -1
            # 一字带与鱼嘴互斥：一字带自动联动非鱼嘴
            if "一字带" in tags:
                fish = 0
                tags = [x for x in tags if x != "鱼嘴"]
            undo = si.get("undo") or {}
            neg_boxes = list(res.get("neg_boxes") or [])
            if not neg_boxes and undo.get("linked_neg_rel"):
                if neg_manifest_cache is None:
                    neg_manifest_cache = {_pos_norm(k): v for k, v in read_neg_manifest().items()}
                ne = neg_manifest_cache.get(_pos_norm(undo.get("linked_neg_rel")))
                if isinstance(ne, dict) and ne.get("boxes"):
                    neg_boxes = list(ne.get("boxes") or [])
                    res["neg_boxes"] = neg_boxes
            iid = uuid.uuid4().hex
            split_root = split_roots.get(id(si))
            split_group = None
            if split_root is not None:
                split_group, rel_dir = split_groups.setdefault(split_root, (iid, rel_dir))
            it = {"id": iid, "name": name, "path": path, "source": "history",
                  "prefix": si.get("prefix", ""), "group": si.get("group", ""),
                  "dir": rel_dir, "moved": bool(si.get("moved")), "result": res}
            if undo:
                it["undo"] = undo
            if si.get("split_undo"):
                it["split_undo"] = si["split_undo"]
            ITEMS[iid] = it
            out.append({"id": iid, "name": name, "group": si.get("group", ""),
                        "dir": rel_dir, "split_group": split_group,
                        "skip": bool(res.get("skip")),
                        "uncertain": bool(res.get("uncertain")),
                        "conf": res.get("conf", 0), "g": gflag,
                        "folder": res.get("folder") or "", "tags": tags,
                        "fish": fish,
                        "orig_tags": res.get("orig_tags") or res.get("tags") or [],
                        "orig_g": bool(res.get("orig_g", res.get("g"))),
                        "boxes": res.get("boxes") or [],
                        "neg_boxes": neg_boxes,
                        "box_refined": bool(res.get("box_refined")),
                        "pw": res.get("pw") or res.get("w") or 0,
                        "ph": res.get("ph") or 0,
                        "base_prob": res.get("base_prob", -1.0),
                        "fish_prob": res.get("fish_prob", -1.0),
                        "h_review": bool(res.get("h_review")),
                        "review_reason": res.get("review_reason", ""),
                        "skip_reason": res.get("skip_reason", ""),
                        "bag_aligned": bool(res.get("bag_aligned")),
                        "raw_heel_height": res.get("raw_heel_height", ""),
                        "bag_heel_height": res.get("bag_heel_height", ""),
                        "split_ignored": bool(res.get("split_ignored")),
                        "split_undo": bool(si.get("split_undo")),
                        "selected": bool(si.get("selected")),
                        "moved": bool(si.get("moved")),
                        "action": undo.get("action"),
                        "dest": undo.get("dst", "")})
    # 历史读取时同样叠加本地标注草稿，避免刷新/重启后手动框与标签丢失
    apply_draft_overlay(out)
    CURRENT_SESSION = {"id": entry.get("id"), "kind": entry.get("kind", "folder"),
                       "source": entry.get("source", ""),
                       "label": entry.get("label", ""),
                       "upload_dirs": entry.get("upload_dirs") or []}
    return {"ok": True, "entry": history_summary(entry),
            "source": entry.get("source", ""), "label": entry.get("label", ""),
            "items": out}


@app.post("/api/history/reprocess/{hid}")
def history_reprocess(hid: str):
    with FILE_OP_LOCK:
        return _history_reprocess_impl(hid)


def _history_reprocess_impl(hid: str):
    """保护已处理/已归档项，仅用当前线上模型后台重识未处理项。"""
    if studio_api.training_active():
        return {"ok": False, "error": "训练占用显卡中，请稍后"}
    if _scan_job_running():
        return {"ok": False, "error": "正在识别中，请稍后再试"}
    with HISTORY_LOCK:
        entries = load_history()
    entry = next((e for e in entries if e.get("id") == hid), None)
    if not entry:
        return {"ok": False, "error": "历史记录不存在"}
    items = [si for si in (entry.get("items") or []) if isinstance(si, dict)]
    todo = [si for si in items if not _history_item_processed(si)]
    protected = len(items) - len(todo)
    if not todo:
        return {"ok": True, "job_id": None, "protected": protected,
                "unprocessed": 0}
    job = create_job("reprocess")
    job.retry_params = {"mode": "reprocess", "hid": hid}
    job.begin_processing(len(todo))
    job.worker_running = True
    threading.Thread(target=run_reprocess_job, args=(job, hid, todo),
                     daemon=True).start()
    return {"ok": True, "job_id": job.id, "protected": protected,
            "unprocessed": len(todo)}


@app.post("/api/history/delete/{hid}")
def history_delete(hid: str):
    global CURRENT_JOB, CURRENT_SESSION
    with FILE_OP_LOCK, JOBS_LOCK, HISTORY_LOCK:
        workspace_cleared = bool(CURRENT_SESSION and CURRENT_SESSION.get("id") == hid)
        if workspace_cleared and _scan_workers_active():
            return {"ok": False, "error": "请等待识别任务结束后再删除当前历史"}
        entries = load_history(strict=True)
        left = [e for e in entries if e.get("id") != hid]
        deleted = len(left) != len(entries)
        if deleted:
            save_history(left)
        if workspace_cleared:
            clear_items()
            CURRENT_SESSION = None
            if CURRENT_JOB and CURRENT_JOB.mode in ("scan", "upload"):
                JOBS.pop(CURRENT_JOB.id, None)
                CURRENT_JOB = None
        if deleted or workspace_cleared:
            DELETED_HISTORY_IDS.add(hid)
        # 重复删除也重试清理，处理先前删除后留下的缓存。
        HISTORY_CLEANUP_PENDING.set()
    removed = _flush_history_cache_cleanup()
    return {"ok": True, "workspace_cleared": workspace_cleared, **removed}


@app.get("/api/fs/drives")
def fs_drives():
    """枚举本机盘符，供 Web 文件选择框的“此电脑”视图使用。"""
    drives = []
    try:
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        for i in range(26):
            if not (mask >> i) & 1:
                continue
            letter = chr(ord("A") + i)
            root = f"{letter}:\\"
            try:
                usage = shutil.disk_usage(root)
            except OSError:
                continue
            label = ""
            try:
                buf = ctypes.create_unicode_buffer(261)
                if ctypes.windll.kernel32.GetVolumeInformationW(
                        ctypes.c_wchar_p(root), buf, len(buf),
                        None, None, None, None, 0):
                    label = buf.value.strip()
            except Exception:
                pass
            drives.append({"name": f"{letter}:", "label": label, "path": root,
                           "total": usage.total, "free": usage.free})
    except Exception:
        pass
    return {"ok": True, "drives": drives, "home": str(Path.home())}


@app.get("/api/fs/list")
def fs_list(path: str = ""):
    """列出一级子文件夹（跳过隐藏/系统项）；path 为空时返回用户主目录。"""
    p = Path(path.strip()) if path.strip() else Path.home()
    if re.fullmatch(r"[A-Za-z]:", str(p)):
        p = Path(str(p) + "\\")
    if not p.is_dir():
        return {"ok": False, "error": "not_found", "path": str(p), "dirs": []}
    dirs = []
    try:
        with os.scandir(p) as it:
            for e in it:
                try:
                    if not e.is_dir():
                        continue
                    attrs = getattr(e.stat(), "st_file_attributes", 0)
                    if attrs & 0x2 or attrs & 0x4:  # 隐藏 / 系统
                        continue
                    dirs.append({"name": e.name, "path": e.path})
                except OSError:
                    continue
    except PermissionError:
        return {"ok": False, "error": "denied", "path": str(p), "dirs": []}
    except OSError:
        return {"ok": False, "error": "not_found", "path": str(p), "dirs": []}
    dirs.sort(key=lambda x: x["name"].lower())
    return {"ok": True, "path": str(p),
            "parent": str(p.parent) if p.parent != p else "",
            "dirs": dirs}


@app.post("/api/scan")
def scan(req: ScanReq):
    if studio_api.training_active():
        return {"ok": False, "error": "训练占用显卡中，请稍后"}
    p = Path(req.path)
    if not p.exists() or not p.is_dir():
        return {"ok": False, "error": "文件夹不存在"}
    with FILE_OP_LOCK:
        if _scan_job_running():
            return {"ok": False, "error": "上一批识别尚未结束，请稍后再试"}
        begin_session("folder", req.path, p.name)
        job = create_job("scan")
        job.retry_params = {"mode": "scan", "path": req.path}
        job.worker_running = True
    threading.Thread(target=run_scan_job, args=(job, req.path), daemon=True).start()
    return {"ok": True, "job_id": job.id}


@app.post("/api/upload")
def upload(files: List[UploadFile] = File(...)):
    if studio_api.training_active():
        return {"ok": False, "error": "训练占用显卡中，请稍后"}
    if not files:
        return {"ok": False, "error": "请先选择要上传的文件"}
    with FILE_OP_LOCK:
        if _scan_job_running():
            return {"ok": False, "error": "上一批识别尚未结束，请稍后再试"}
        saved = []
        for uf in files:
            name = safe_name(uf.filename or "upload")
            d = UPLOAD / uuid.uuid4().hex
            d.mkdir(parents=True, exist_ok=True)
            dst = unique_path(d, name)
            with dst.open("wb") as f:
                shutil.copyfileobj(uf.file, f)
            saved.append(dst)
        label = saved[0].name
        if len(saved) > 1:
            label += f" 等 {len(saved)} 个文件"
        begin_session("upload", "", label, upload_dirs=(p.parent.name for p in saved))
        job = create_job("upload")
        job.retry_params = {"mode": "upload"}
        job.worker_running = True
    threading.Thread(target=run_upload_job, args=(job, saved), daemon=True).start()
    return {"ok": True, "job_id": job.id}


@app.get("/api/job/{jid}")
def job_status(jid: str, after: int = 0):
    with JOBS_LOCK:
        job = JOBS.get(jid)
    if not job:
        return {"ok": False, "error": "任务不存在或已过期"}
    return job.snapshot(max(0, after))


@app.post("/api/job/{jid}/stop")
def job_stop(jid: str):
    """请求取消，实际结束状态由后台线程写入。"""
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if not job:
            return {"ok": False, "error": "任务不存在或已过期"}
        with job.lock:
            if job.status == "running":
                job.cancelled = True
                return {"ok": True, "status": "stopping"}
            return {"ok": True, "status": job.status}


@app.post("/api/job/{jid}/resume")
def job_resume(jid: str):
    """恢复被强制停止的识别：保留已有结果，从断点继续跑剩余条目。"""
    global CURRENT_JOB
    if studio_api.training_active():
        return {"ok": False, "error": "训练占用显卡中，请稍后"}
    with JOBS_LOCK:
        job = JOBS.get(jid)
    if not job:
        return {"ok": False, "error": "任务不存在或已过期"}
    if job.mode not in ("scan", "upload"):
        return {"ok": False, "error": "该任务不支持恢复"}
    if job.status == "running" and not job.cancelled:
        return {"ok": True, "job_id": jid}
    if not job.cancelled:
        return {"ok": False, "error": "任务未处于可恢复状态"}
    if not job.items and not job.total:
        return {"ok": False, "error": "该任务尚未产生识别进度，请重新扫描"}
    # 等待上一轮工作线程真正退出，避免两个线程同时处理同一批
    deadline = time.monotonic() + 10.0
    while job.worker_running and time.monotonic() < deadline:
        time.sleep(0.1)
    if job.worker_running:
        return {"ok": False, "error": "任务仍在停止中，请稍后再试"}
    with FILE_OP_LOCK, JOBS_LOCK, job.lock:
        if (JOBS.get(jid) is not job or not CURRENT_SESSION
                or CURRENT_SESSION.get("id") != job.session_id):
            return {"ok": False, "error": "打标台已切换批次，请重新扫描或打开原历史"}
        if job.status == "running":
            return {"ok": True, "job_id": jid}
        if job.status != "cancelled" or _scan_workers_active():
            return {"ok": False, "error": "上一批尚未结束或任务无法恢复"}
        job.cancelled = False
        job.status = "running"
        job.phase = "processing"
        job.error = ""
        job.t0 = time.time()
        job.elapsed = 0.0
        job.worker_running = True
        CURRENT_JOB = job
    threading.Thread(target=run_resume_job, args=(job,), daemon=True).start()
    return {"ok": True, "job_id": jid}


THUMB_GEN_LOCK = threading.Lock()


def _make_thumb_from_src(iid, it, size):
    """按需从原图生成本地缩略图缓存（仅大图查看或缓存缺失时触发）。

    17MB 级原图动辄几十 MP，先在 JPEG DCT 域 draft 到目标的 1~2 倍再解码，
    并串行执行，避免连点大图时并发解码把内存打爆。
    """
    src = Path(it["path"])
    if not src.exists():
        return None
    with THUMB_GEN_LOCK:
        dst = _thumb_cache_path(it["path"], size)
        if dst.exists():
            return dst
        with Image.open(src) as raw:
            w, h = raw.size
            draft = 1
            if raw.format == "JPEG":
                while (draft < 8
                       and max(w // (draft * 2), h // (draft * 2)) >= size):
                    draft *= 2
                if draft > 1:
                    raw.draft("RGB", (max(1, w // draft), max(1, h // draft)))
            raw.load()
            im = ImageOps.exif_transpose(raw)
            im = (im if im is not None else raw).convert("RGB")
            im.thumbnail((size, size), Image.Resampling.BILINEAR)
            atomic_cache_write(dst, lambda tmp: im.save(tmp, format="JPEG", quality=88))
        return dst


def _drop_thumbs(iid=None, path=None):
    """源图被移动/压缩/撤销后清掉旧缓存，下一次请求按新文件重新生成。"""
    names = []
    if iid:
        names += [f"{iid}_{THUMB_SIZE}.jpg", f"{iid}_480.jpg", f"{iid}_full.jpg"]
    if path:
        names += [_thumb_cache_path(path, s).name
                  for s in (THUMB_SIZE, 480, "full")]
    for name in names:
        try:
            (THUMBS / name).unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass


@app.get("/api/thumb/{iid}")
def thumb(iid: str, size: int = THUMB_SIZE):
    """网格/样本/大图/画框统一读本地 960 缓存；缺失时按需生成，480 仅兜底。"""
    with ITEMS_LOCK:
        it = ITEMS.get(iid)
    if not it:
        return HTMLResponse("not found", status_code=404)
    cache = _thumb_cache_path(it["path"], THUMB_SIZE)
    if not cache.exists():
        ev = _thumb_event(iid)
        if ev is not None:
            ev.wait(timeout=10)
    if not cache.exists():
        try:
            cache = _make_thumb_from_src(iid, it, THUMB_SIZE)
        except Exception:
            cache = None
    if cache is None or not mark_cache_used(cache):
        # 旧数据只有 480 时兜底，避免历史条目裂图
        alt = THUMBS / f"{iid}_480.jpg"
        if mark_cache_used(alt):
            return FileResponse(alt, media_type="image/jpeg")
        return HTMLResponse("thumb not ready", status_code=404)
    return FileResponse(cache, media_type="image/jpeg")


@app.get("/api/full/{iid}")
def full(iid: str):
    with ITEMS_LOCK:
        it = ITEMS.get(iid)
    if not it:
        return HTMLResponse("not found", status_code=404)
    src = Path(it["path"])
    if not src.exists():
        return HTMLResponse("not found", status_code=404)
    cache = _thumb_cache_path(it["path"], "full")
    if not mark_cache_used(cache):
        try:
            im = load_rgb(src)
            im.thumbnail((3200, 3200), Image.Resampling.LANCZOS)
            atomic_cache_write(cache, lambda tmp: im.save(tmp, format="JPEG", quality=90))
        except Exception:
            return HTMLResponse("bad image", status_code=400)
    return FileResponse(cache, media_type="image/jpeg")


@app.get("/api/orig/{iid}")
def original(iid: str):
    """画框编辑器专用：返回原始分辨率图片，保证像素坐标零偏移。"""
    with ITEMS_LOCK:
        it = ITEMS.get(iid)
    if not it:
        return HTMLResponse("not found", status_code=404)
    src = Path(it["path"])
    if not src.exists():
        return HTMLResponse("not found", status_code=404)
    return FileResponse(str(src))


@app.post("/api/move")
def move(req: MoveReq):
    with FILE_OP_LOCK:
        with ITEMS_LOCK:
            before = {mi.id: (ITEMS.get(mi.id) or {}).get("path")
                      for mi in req.items}
        res = _move_impl(req)
        # 只有真正执行了复制/原地更新才清缓存；ask 预检和跳过同名不动文件
        if req.on_conflict != "ask":
            results = res.get("results") or []
            by_id = {r.get("id"): r for r in results}
            pos_ok = neg_ok = linked_neg = skipped = failed = 0
            det = []
            for mi in req.items:
                r = by_id.get(mi.id) or {}
                if r.get("skipped"):
                    skipped += 1
                    continue
                if not r.get("ok") or r.get("conflict"):
                    failed += 1
                    det.append(f"[失败] {Path(before.get(mi.id) or mi.id).name}: {r.get('message') or '操作未完成'}")
                    continue
                if mi.action == "positive":
                    pos_ok += 1
                    if r.get("linked_neg_dst"):
                        linked_neg += 1
                else:
                    neg_ok += 1
                old = before.get(mi.id)
                _drop_thumbs(mi.id, old)
                with ITEMS_LOCK:
                    it = ITEMS.get(mi.id)
                new = it.get("path") if it else None
                if new and new != old:
                    _drop_thumbs(None, new)
                det.append(f"[{'正样本' if mi.action == 'positive' else '负样本'}] {Path(new or old or mi.id).name}")
            if pos_ok or neg_ok or failed or skipped:
                lv = "warn" if failed else "info"
                stats = {"请求数": len(req.items), "正样本成功": pos_ok, "负样本成功": neg_ok}
                if linked_neg:
                    stats["联动负样本"] = linked_neg
                if skipped:
                    stats["跳过同名"] = skipped
                if failed:
                    stats["失败"] = failed
                LOGS.add("tag", "copy", lv,
                         f"复制样本：正 {pos_ok} / 负 {neg_ok}" + (f"（失败 {failed}）" if failed else ""),
                         summary=f"共请求 {len(req.items)} 张 · 成功 {pos_ok + neg_ok} · 联动负样本 {linked_neg} · 跳过 {skipped} · 失败 {failed}",
                         stats=stats, details=det)
        return res


def _move_impl(req: MoveReq):
    mode = req.on_conflict if req.on_conflict in ("ask", "overwrite", "skip", "rename") else "rename"
    out = []
    pending = []
    pending_inplace = []
    reserved = set()
    default_neg_reason = (SETTINGS.get("neg_reasons") or [""])[0]
    def _effective_move_action(mi) -> tuple[str, bool]:
        # 统一按框判定归属：有正框进正样本（若同时有负框则在正样本分支同步加负样本）；
        # 只有负框或没有任何框时，默认进负样本
        has_pos = any(len(b) == 4 for b in (mi.boxes or []))
        has_neg = any(len(b) == 4 for b in (mi.neg_boxes or []))
        if mi.action == "auto":
            return ("positive", False) if has_pos else ("negative", False)
        if mi.action == "positive":
            if not has_pos:
                return "negative", bool(has_neg)
            return "positive", False
        return mi.action, False

    need_pos = any(_effective_move_action(mi)[0] == "positive" for mi in req.items)
    need_neg = any(_effective_move_action(mi)[0] == "negative" or bool(mi.neg_boxes) for mi in req.items)
    pos_before = ({_pos_norm(k): v for k, v in read_pos_manifest().items()}
                  if need_pos else {})
    neg_before = ({_pos_norm(k): v for k, v in read_neg_manifest().items()}
                  if need_neg else {})
    pos_updates = []
    neg_updates = []
    # 清单被 Excel 等占用时，先拒绝而不是先复制文件再失败
    pos_busy = _manifest_lock_error(POS_ROOT) if (mode != "ask" and need_pos) else None
    neg_busy = _manifest_lock_error(NEG_ROOT) if (mode != "ask" and need_neg) else None
    for mi in req.items:
        with ITEMS_LOCK:
            it = ITEMS.get(mi.id)
        if not it:
            out.append({"id": mi.id, "ok": False, "message": "条目不存在"}); continue
        src = Path(it["path"])
        if not src.exists():
            out.append({"id": mi.id, "ok": False, "message": "源文件不存在"}); continue
        if mi.action not in ("auto", "positive", "negative"):
            out.append({"id": mi.id, "ok": False, "message": "未知动作"}); continue
        eff_action, redirected_to_neg = _effective_move_action(mi)
        if eff_action == "positive" and pos_busy:
            out.append({"id": mi.id, "ok": False,
                        "message": f"正样本清单被占用，已取消本次操作：{pos_busy}"})
            continue
        if eff_action == "negative" and neg_busy:
            out.append({"id": mi.id, "ok": False,
                        "message": f"负样本清单被占用，已取消本次操作：{neg_busy}"})
            continue
        attr = None
        g = bool(mi.g) or mi.h == "木履"
        c_parts = ["半包" if p.strip() == "半包(中间镂空)" else p.strip()
                   for p in (mi.c or "").split("+") if p.strip()]
        c_bases = [p for p in c_parts if p in ("一字带", "全包", "半包")]
        fish = "鱼嘴" in c_parts
        c_ok = (len(c_bases) <= 1 and bool(c_parts) and len(set(c_parts)) == len(c_parts)
                and all(p in ct.C_NAMES for p in c_parts))
        inplace = False
        if eff_action == "positive":
            lab = studio_api.move_labels(mi)
            attr = {"h": lab["h"], "t": lab["t"], "b": lab["base"],
                    "fish": lab["fish"], "g": lab["g"]}
            # 批量复制正样本的背影/前掌遮挡防呆：仅对未人工修改过标签的图，前掌概率过低时忽略鞋型/鱼嘴 Loss
            if mi.guard and not g and not mi.hard_example:
                if 0.0 <= mi.base_prob < 0.45:
                    attr["b"] = -1
                if 0.0 <= mi.fish_prob < 0.45:
                    attr["fish"] = -1
            # 一字带与鱼嘴互斥：一字带自动联动非鱼嘴（fish=0）
            if attr["b"] == 0:
                attr["fish"] = 0
            tags = _tags_from_attr(attr)
            try:
                src.resolve().relative_to(POS_ROOT.resolve())
                inplace = True
            except Exception:
                inplace = False
            if inplace:
                # 已归档正样本：直接更新原图与根清单，不再复制
                if mode == "ask":
                    out.append({"id": mi.id, "ok": True, "conflict": False,
                                "dest": str(src), "name": src.name, "inplace": True})
                else:
                    pending_inplace.append({"mi": mi, "it": it, "src": src,
                                            "attr": attr, "tags": tags})
                continue
            collection = it.get("group") or it.get("prefix") or "未分组"
            folder = POS_ROOT / safe_component(collection)
            error, reason = "否", ""
        else:
            if g:
                tags = ["木履", "无视跟高"]
            elif c_ok and mi.h and mi.t:
                if c_bases:
                    tags = [mi.h, mi.t, c_bases[0]] + (["鱼嘴"] if fish else [])
                else:
                    tags = [mi.h, mi.t, "鱼嘴"]
            else:
                tags = []
            error = "是"
            reason = (mi.reason or req.default_reason or default_neg_reason).strip()
            folder = NEG_ROOT / safe_component(it.get("group") or "未分组")
        prefix = it.get("prefix") or ""
        dst_name = safe_name(f"{prefix}_{src.name}" if prefix else src.name)
        dst = folder / dst_name
        exists = dst.exists() and dst not in reserved
        if mode == "ask":
            out.append({"id": mi.id, "ok": True, "conflict": exists,
                        "dest": str(dst), "name": dst_name})
            continue
        if exists:
            if mode == "skip":
                out.append({"id": mi.id, "ok": False, "conflict": True,
                            "message": f"已存在同名文件，已跳过：{dst_name}"})
                continue
            if mode == "overwrite":
                try:
                    if dst.is_dir():
                        raise RuntimeError("同名目标是文件夹")
                    dst.unlink()
                except Exception as e:
                    out.append({"id": mi.id, "ok": False,
                                "message": f"覆盖同名文件失败: {e}"}); continue
        try:
            target = reserve_dst(folder, dst_name)
        except Exception as e:
            out.append({"id": mi.id, "ok": False, "message": f"创建目标文件失败: {e}"}); continue
        reserved.add(target)
        pending.append({"mi": mi, "it": it, "src": src, "target": target,
                        "attr": attr, "tags": tags, "err": error, "reason": reason,
                        "action": eff_action, "redirected_to_neg": redirected_to_neg})
    if pending:
        outcomes = run_batch_copy(
            pending,
            float(SETTINGS["compress_threshold_mb"]),
            float(SETTINGS["compress_max_mb"]),
        )
        done = []
        for i, p in enumerate(pending):
            mi = p["mi"]; oc = outcomes[i]
            if not oc["ok"]:
                try:
                    p["target"].unlink()
                except Exception:
                    pass
                out.append({"id": mi.id, "ok": False, "message": f"复制失败: {oc['error']}"})
                continue
            done.append((p, oc["dst"], oc["cstat"]))
        pos_results = []
        neg_results = []
        for p, dst, cstat in done:
            mi = p["mi"]; it = p["it"]
            scale = 1.0
            new_w = new_h = 0
            if cstat and not cstat.get("error"):
                try:
                    scale = float(cstat.get("scale") or 1.0)
                except Exception:
                    scale = 1.0
                try:
                    new_w = int(cstat.get("new_w") or 0)
                    new_h = int(cstat.get("new_h") or 0)
                except Exception:
                    new_w = new_h = 0
            # 复制样本时统一使用当前编辑后的框（负样本也要带上用户刚画/改的框）
            src_boxes = mi.boxes
            aligned = [[round(float(v) * scale, 1) for v in b]
                       for b in (src_boxes or []) if len(b) == 4]
            if cstat and cstat.get("error"):
                message = f"已复制，压缩失败: {cstat['error']}"
            elif cstat:
                message = f"已复制并压缩 {cstat['old_mb']}MB→{cstat['new_mb']}MB"
            else:
                message = "已复制"
            if scale < 1.0:
                message += "（已按比例缩放框）"
            # 记录复制前状态，清单写入失败时整体回滚
            p["old"] = {"path": it["path"], "name": it["name"],
                        "moved": bool(it.get("moved")), "undo": it.get("undo")}
            p["res_snap"] = _result_snapshot(it.get("result"))
            it["path"] = str(dst); it["name"] = dst.name; it["moved"] = True
            it["undo"] = {"src_dir": str(p["src"].parent), "src_name": p["src"].name,
                          "dst": str(dst), "name": dst.name, "action": p["action"]}
            if p["action"] == "positive":
                box_refined = bool(mi.box_refined) or not _boxes_same(mi.boxes, mi.orig_boxes)
                rel = dst.relative_to(POS_ROOT).as_posix()
                prev = pos_before.get(_pos_norm(rel))
                # 难例标记只增不减：原有标记/本次标记/标签变化都保留
                hard, det_hard = _merge_pos_flags(p["attr"], prev, mi, aligned)
                entry = build_pos_entry(p["attr"], aligned, box_refined,
                                        hard, det_hard)
                pos_updates.append((rel, entry, prev))
                it["undo"]["pos_rel"] = rel
                it["undo"]["pos_prev"] = prev
                # 若同时画了正框与负框（红框），同步复制一份副本进负样本库（带 has_shoe + linked_pos 标记）
                neg_boxes_raw = [b for b in (mi.neg_boxes or []) if len(b) == 4]
                aligned_neg = [[round(float(v) * scale, 1) for v in b]
                               for b in neg_boxes_raw]
                if aligned_neg and not neg_busy:
                    try:
                        neg_folder = NEG_ROOT / safe_component(
                            it.get("group") or it.get("prefix") or "未分组")
                        neg_dst = reserve_dst(neg_folder, dst.name)
                        shutil.copy2(dst, neg_dst)
                        neg_rel = neg_dst.relative_to(NEG_ROOT).as_posix()
                        neg_prev = neg_before.get(_pos_norm(neg_rel))
                        neg_reason = (mi.reason or req.default_reason
                                      or default_neg_reason or "同图误检").strip()
                        neg_entry = build_neg_entry([], neg_reason, aligned_neg,
                                                    has_shoe=True, linked_pos=rel)
                        neg_entry["box_refined"] = True
                        neg_entry["added_at"] = _now_str()
                        neg_updates.append((neg_rel, neg_entry, neg_prev))
                        p["linked_neg_dst"] = neg_dst
                        p["linked_neg_rel"] = neg_rel
                        it["undo"]["linked_neg_dst"] = str(neg_dst)
                        it["undo"]["linked_neg_rel"] = neg_rel
                        it["undo"]["linked_neg_prev"] = neg_prev
                        message += "（已同步存负样本副本）"
                    except Exception as _ne:
                        message += f"（负样本副本保存失败: {_ne}）"
                elif aligned_neg and neg_busy:
                    message += "（负样本清单被占用，未同步负副本）"
            else:
                neg_boxes_raw = [b for b in (mi.neg_boxes or []) if len(b) == 4]
                aligned_neg = [[round(float(v) * scale, 1) for v in b]
                               for b in neg_boxes_raw]
                # 复制为负样本时，红框（neg_boxes）与绿框（boxes）均作为负样本框入库，不丢弃红框
                neg_saved_boxes = (aligned + aligned_neg) if aligned_neg else aligned
                entry = build_neg_entry(p["tags"], p["reason"], neg_saved_boxes)
                entry["box_refined"] = (bool(mi.box_refined) or bool(aligned_neg)
                                        or not _boxes_same(mi.boxes, mi.orig_boxes))
                entry["added_at"] = _now_str()
                rel = dst.relative_to(NEG_ROOT).as_posix()
                prev = neg_before.get(_pos_norm(rel))
                neg_updates.append((rel, entry, prev))
                it["undo"]["neg_rel"] = rel
                it["undo"]["neg_prev"] = prev
                if p.get("redirected_to_neg"):
                    message += "（仅有负框，已自动改存负样本并跳过正样本）"
            # 同步内存结果：复制后保存的历史记录/刷新再读取时仍显示编辑后的框与标签
            old_res = it.get("result")
            if isinstance(old_res, dict):
                it.setdefault("undo", {})["res"] = {
                    "boxes": old_res.get("boxes"),
                    "neg_boxes": old_res.get("neg_boxes"),
                    "pre_boxes": [list(b) for b in (mi.boxes or []) if len(b) == 4],
                    "pre_neg_boxes": [list(b) for b in (mi.neg_boxes or []) if len(b) == 4],
                    "tags": list(old_res.get("tags") or []),
                    "h": old_res.get("h"), "t": old_res.get("t"),
                    "c": old_res.get("c"), "g": old_res.get("g"),
                    "box_refined": bool(old_res.get("box_refined")),
                    "pw": old_res.get("pw"), "ph": old_res.get("ph"),
                }
                old_res["boxes"] = aligned
                old_res["neg_boxes"] = aligned_neg
                old_res["tags"] = list(p["tags"] or [])
                old_res["g"] = bool(g)
                old_res["h"] = mi.h
                old_res["t"] = "" if g else mi.t
                old_res["c"] = "" if g else mi.c
                old_res["box_refined"] = bool(mi.box_refined) or \
                    not _boxes_same(mi.boxes, mi.orig_boxes)
                # 压缩可能缩小了图片：同步结果里的像素宽高，供列表缩略图换算框坐标
                if new_w and new_h:
                    old_res["pw"], old_res["ph"] = new_w, new_h
            res = {"id": mi.id, "ok": True, "dest": str(dst), "name": dst.name,
                   "action": p["action"], "redirected_to_neg": bool(p.get("redirected_to_neg")),
                   "tags": p["tags"], "message": message, "compressed": cstat,
                   "boxes": aligned, "neg_boxes": aligned_neg, "scale": scale,
                   "pw": new_w or (int(old_res.get("pw") or 0)
                                   if isinstance(old_res, dict) else 0),
                   "ph": new_h or (int(old_res.get("ph") or 0)
                                   if isinstance(old_res, dict) else 0)}
            out.append(res)
            p["res"] = res
            if p["action"] == "positive":
                pos_results.append(res)
            else:
                neg_results.append(res)

        def _rollback_copies(action, err):
            rolled_neg_rels = set()
            for p, dst, _cstat in done:
                if p["action"] != action:
                    continue
                files_to_clean = {Path(dst), Path(p["target"])}
                if p.get("linked_neg_dst"):
                    files_to_clean.add(Path(p["linked_neg_dst"]))
                if p.get("linked_neg_rel"):
                    rolled_neg_rels.add(p["linked_neg_rel"])
                for f in files_to_clean:
                    try:
                        if f.is_file():
                            f.unlink()
                    except Exception:
                        pass
                it = p["it"]
                old = p.get("old") or {}
                it["path"] = old.get("path", str(p["src"]))
                it["name"] = old.get("name", p["src"].name)
                it["moved"] = bool(old.get("moved", False))
                if old.get("undo") is None:
                    it.pop("undo", None)
                else:
                    it["undo"] = old["undo"]
                _restore_result_snapshot(it.get("result"), p.get("res_snap"))
                res = p.get("res")
                if isinstance(res, dict):
                    res["ok"] = False
                    res["message"] = f"清单被占用，已回滚本次复制：{err}"
            return rolled_neg_rels

        pos_err = append_pos_entries(pos_updates)
        if pos_err:
            rolled_neg_rels = _rollback_copies("positive", pos_err)
            if rolled_neg_rels:
                neg_updates = [u for u in neg_updates if u[0] not in rolled_neg_rels]
        neg_err = append_neg_entries(neg_updates)
        if neg_err:
            _rollback_copies("negative", neg_err)
            # 若负样本清单写失败，同时清理正样本附带生成的关联负副本文件与 undo 指针
            for p, _dst, _cstat in done:
                if p["action"] == "positive" and p.get("linked_neg_dst"):
                    try:
                        nf = Path(p["linked_neg_dst"])
                        if nf.is_file():
                            nf.unlink()
                    except Exception:
                        pass
                    undo = p["it"].get("undo")
                    if isinstance(undo, dict):
                        undo.pop("linked_neg_dst", None)
                        undo.pop("linked_neg_rel", None)
                        undo.pop("linked_neg_prev", None)
                    res = p.get("res")
                    if isinstance(res, dict):
                        res["message"] = f"{res.get('message', '')}（负样本清单被占用，负副本已回滚）"
    if pending_inplace:
        # 原地压缩会覆盖原图，先备份；清单写失败时原图与原状态一起回滚
        backup_dir = RECOVERY / f"inplace_{uuid.uuid4().hex[:8]}"
        rollback_failed = False
        active = []
        for p in pending_inplace:
            src = p["src"]
            try:
                backup_dir.mkdir(parents=True, exist_ok=True)
                bak = backup_dir / f"{len(active):03d}{src.suffix.lower() or '.img'}"
                shutil.copy2(src, bak)
                p["backup"] = bak
                active.append(p)
            except Exception as e:
                out.append({"id": p["mi"].id, "ok": False,
                            "message": f"保存前备份失败，已取消本次保存：{e}"})
        inplace_results = []
        removals = []
        updates = []
        if active:
            paths = [p["src"] for p in active]
            comp = run_batch_compress(paths, float(SETTINGS["compress_threshold_mb"]),
                                      float(SETTINGS["compress_max_mb"]))
            for i, p in enumerate(active):
                mi = p["mi"]; it = p["it"]; src = p["src"]
                dst, cstat = comp[i]
                dst = Path(dst)
                scale = 1.0
                new_w = new_h = 0
                if cstat and not cstat.get("error"):
                    try:
                        scale = float(cstat.get("scale") or 1.0)
                    except Exception:
                        scale = 1.0
                    try:
                        new_w = int(cstat.get("new_w") or 0)
                        new_h = int(cstat.get("new_h") or 0)
                    except Exception:
                        new_w = new_h = 0
                aligned = [[round(float(v) * scale, 1) for v in b]
                           for b in (mi.boxes or []) if len(b) == 4]
                if cstat and cstat.get("error"):
                    message = f"已保存修改，压缩失败: {cstat['error']}"
                elif cstat:
                    message = f"已保存修改并压缩 {cstat['old_mb']}MB→{cstat['new_mb']}MB"
                else:
                    message = "已保存修改"
                if scale < 1.0:
                    message += "（已按比例缩放框）"
                box_refined = bool(mi.box_refined) or not _boxes_same(mi.boxes, mi.orig_boxes)
                rel_old = src.resolve().relative_to(POS_ROOT.resolve()).as_posix()
                rel_new = dst.resolve().relative_to(POS_ROOT.resolve()).as_posix()
                prev = pos_before.get(_pos_norm(rel_old))
                # 难例标记只增不减：原有标记/本次标记/标签变化都保留
                hard, det_hard = _merge_pos_flags(p["attr"], prev, mi, aligned)
                entry = build_pos_entry(p["attr"], aligned, box_refined,
                                        hard, det_hard)
                updates.append((rel_new, entry, prev))
                if _pos_norm(rel_new) != _pos_norm(rel_old):
                    removals.append(rel_old)
                p["old"] = {"path": it["path"], "name": it["name"],
                            "moved": bool(it.get("moved")), "undo": it.get("undo")}
                p["res_snap"] = _result_snapshot(it.get("result"))
                p["dst"] = dst
                p["rel_old"] = rel_old
                p["rel_new"] = rel_new
                p["aligned_neg"] = [[round(float(v) * scale, 1) for v in b]
                                    for b in (mi.neg_boxes or []) if len(b) == 4]
                it["path"] = str(dst); it["name"] = dst.name; it["moved"] = True
                it.pop("undo", None)
                old_res = it.get("result")
                if isinstance(old_res, dict):
                    old_res["boxes"] = aligned
                    old_res["neg_boxes"] = p["aligned_neg"]
                    old_res["tags"] = list(p["tags"] or [])
                    old_res["g"] = bool(g)
                    old_res["h"] = mi.h
                    old_res["t"] = "" if g else mi.t
                    old_res["c"] = "" if g else mi.c
                    old_res["box_refined"] = box_refined
                    if new_w and new_h:
                        old_res["pw"], old_res["ph"] = new_w, new_h
                res = {"id": mi.id, "ok": True, "dest": str(dst), "name": dst.name,
                       "action": "positive", "redirected_to_neg": False,
                       "tags": p["tags"], "message": message, "compressed": cstat,
                       "boxes": aligned, "neg_boxes": p["aligned_neg"], "scale": scale,
                       "updated": True, "inplace": True,
                       "pw": new_w or (int(old_res.get("pw") or 0)
                                       if isinstance(old_res, dict) else 0),
                       "ph": new_h or (int(old_res.get("ph") or 0)
                                       if isinstance(old_res, dict) else 0)}
                out.append(res)
                p["res"] = res
                inplace_results.append(res)
            err = apply_pos_entries(updates, removals)
            if err:
                for p in active:
                    src = p["src"]; dst = Path(p.get("dst") or src)
                    bak = p.get("backup")
                    try:
                        if bak is not None and bak.exists():
                            src.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(bak, src)
                    except Exception as e:
                        rollback_failed = True
                        print(f"inplace restore failed; backup retained at {bak}: {e}", flush=True)
                    if _pos_norm(str(dst)) != _pos_norm(str(src)):
                        try:
                            dst.unlink(missing_ok=True)
                        except Exception:
                            pass
                    it = p["it"]
                    old = p.get("old") or {}
                    it["path"] = old.get("path", str(src))
                    it["name"] = old.get("name", src.name)
                    it["moved"] = bool(old.get("moved", False))
                    if old.get("undo") is None:
                        it.pop("undo", None)
                    else:
                        it["undo"] = old["undo"]
                    _restore_result_snapshot(it.get("result"), p.get("res_snap"))
                    res = p.get("res")
                    if isinstance(res, dict):
                        res["ok"] = False
                        res["message"] = (f"清单被占用，部分原图恢复失败，备份在 {backup_dir}：{err}"
                                          if rollback_failed else f"清单被占用，已回滚本次保存：{err}")
            else:
                # 原地保存正样本时，同步处理红框新增/更新以及清空红框后的旧关联负副本清理
                cur_neg = read_neg_manifest()
                need_inplace_neg = []
                for p in active:
                    match_keys = {_pos_norm(p["rel_old"]), _pos_norm(p["rel_new"])}
                    hits = [
                        (nk, nv) for nk, nv in cur_neg.items()
                        if isinstance(nv, dict)
                        and _pos_norm(str(nv.get("linked_pos") or "")) in match_keys
                    ]
                    p["linked_hits"] = hits
                    if p.get("aligned_neg") or hits:
                        need_inplace_neg.append(p)
                if need_inplace_neg:
                    inplace_neg_busy = neg_busy or _manifest_lock_error(NEG_ROOT)
                    if inplace_neg_busy:
                        for p in need_inplace_neg:
                            res = p.get("res")
                            if isinstance(res, dict):
                                tip = ("（负样本清单被占用，未同步负副本）"
                                       if p.get("aligned_neg")
                                       else "（负样本清单被占用，旧负副本未清理）")
                                res["message"] = f"{res.get('message', '')}{tip}"
                    else:
                        neg_root_res = NEG_ROOT.resolve()
                        inplace_neg_updates = []
                        inplace_neg_removals = []
                        created_neg_files = []
                        overwritten_neg_backups = []
                        stale_neg_files = []
                        synced_ps = []
                        cleared_ps = []
                        for p in need_inplace_neg:
                            mi = p["mi"]; it = p["it"]; dst = Path(p["dst"])
                            rel_new = p["rel_new"]
                            aligned_neg = p.get("aligned_neg") or []
                            linked_hits = p.get("linked_hits") or []
                            if aligned_neg:
                                existing_rel = None
                                existing_val = None
                                for nk, nv in linked_hits:
                                    cand = (NEG_ROOT / nk).resolve()
                                    try:
                                        cand.relative_to(neg_root_res)
                                    except ValueError:
                                        continue
                                    if cand.is_file():
                                        existing_rel = nk
                                        existing_val = nv
                                        break
                                try:
                                    if existing_rel:
                                        neg_rel = existing_rel
                                        neg_dst = (NEG_ROOT / existing_rel).resolve()
                                        nbak = backup_dir / f"neg_{len(overwritten_neg_backups):03d}{neg_dst.suffix.lower() or '.img'}"
                                        backup_dir.mkdir(parents=True, exist_ok=True)
                                        shutil.copy2(neg_dst, nbak)
                                        overwritten_neg_backups.append((nbak, neg_dst))
                                        if dst.is_file():
                                            shutil.copy2(dst, neg_dst)
                                        neg_prev = existing_val
                                    else:
                                        neg_folder = NEG_ROOT / safe_component(
                                            it.get("group") or it.get("prefix") or "未分组")
                                        neg_dst = reserve_dst(neg_folder, dst.name)
                                        shutil.copy2(dst, neg_dst)
                                        neg_rel = neg_dst.relative_to(NEG_ROOT).as_posix()
                                        neg_prev = neg_before.get(_pos_norm(neg_rel))
                                        created_neg_files.append(neg_dst)
                                    prev_reason = (existing_val.get("reason")
                                                   if isinstance(existing_val, dict) else "")
                                    neg_reason = (mi.reason or req.default_reason
                                                  or prev_reason or default_neg_reason
                                                  or "同图误检").strip()
                                    neg_entry = build_neg_entry([], neg_reason, aligned_neg,
                                                                has_shoe=True, linked_pos=rel_new)
                                    neg_entry["box_refined"] = True
                                    neg_entry["added_at"] = (
                                        (existing_val.get("added_at") if isinstance(existing_val, dict) else "")
                                        or _now_str()
                                    )
                                    inplace_neg_updates.append((neg_rel, neg_entry, neg_prev))
                                    for nk, _nv in linked_hits:
                                        if _pos_norm(nk) != _pos_norm(neg_rel):
                                            inplace_neg_removals.append(nk)
                                            stale_neg_files.append(NEG_ROOT / nk)
                                    synced_ps.append(p)
                                except Exception as _ne:
                                    res = p.get("res")
                                    if isinstance(res, dict):
                                        res["message"] = f"{res.get('message', '')}（负样本副本保存失败: {_ne}）"
                            else:
                                for nk, _nv in linked_hits:
                                    inplace_neg_removals.append(nk)
                                    stale_neg_files.append(NEG_ROOT / nk)
                                cleared_ps.append(p)
                        if inplace_neg_updates or inplace_neg_removals:
                            neg_err2 = apply_neg_entries(inplace_neg_updates, inplace_neg_removals)
                            if neg_err2:
                                for nf in created_neg_files:
                                    try:
                                        if nf.is_file():
                                            nf.unlink()
                                    except Exception:
                                        pass
                                for nbak, ndst in overwritten_neg_backups:
                                    try:
                                        if nbak.exists():
                                            shutil.copy2(nbak, ndst)
                                    except Exception:
                                        pass
                                for p in synced_ps:
                                    res = p.get("res")
                                    if isinstance(res, dict):
                                        res["message"] = f"{res.get('message', '')}（负样本清单被占用，负副本未写入）"
                                for p in cleared_ps:
                                    res = p.get("res")
                                    if isinstance(res, dict):
                                        res["message"] = f"{res.get('message', '')}（负样本清单被占用，旧负副本未清理）"
                            else:
                                for sf in stale_neg_files:
                                    try:
                                        sf_res = sf.resolve()
                                        sf_res.relative_to(neg_root_res)
                                        if sf_res.is_file():
                                            sf_res.unlink()
                                    except Exception:
                                        pass
                                for p in synced_ps:
                                    res = p.get("res")
                                    if isinstance(res, dict):
                                        res["message"] = f"{res.get('message', '')}（已同步存负样本副本）"
                                for p in cleared_ps:
                                    res = p.get("res")
                                    if isinstance(res, dict):
                                        res["message"] = f"{res.get('message', '')}（已清理旧负样本副本）"
        if not rollback_failed:
            shutil.rmtree(backup_dir, ignore_errors=True)
    return {"ok": True, "results": out}


def _split_guard(it):
    """拆分/裁剪前的公共校验，返回错误文本或 None。"""
    if studio_api.training_active():
        return "训练占用显卡中，请稍后"
    if _scan_job_running():
        return "正在识别中，请稍后再拆分"
    if not it:
        return "条目不存在"
    if it.get("moved"):
        return "该图已归档，不能拆分"
    if not Path(it["path"]).exists():
        return "源文件不存在"
    return None


@app.post("/api/person/split")
def person_split(req: SplitPersonReq):
    with FILE_OP_LOCK:
        return _person_split_impl(req)


def _person_split_impl(req: SplitPersonReq):
    """自动拆分：无鞋先跳过省算力；有鞋时用 Pose 膝/踝关键点收紧边界防串鞋。"""
    with ITEMS_LOCK:
        it = ITEMS.get(req.id)
    err = _split_guard(it)
    if err:
        return {"ok": False, "error": err}
    first = it.get("result") or {}
    shoes = [b for b in (first.get("boxes") or [])
             if isinstance(b, list) and len(b) == 4]
    if (first.get("skip") or not shoes) and not req.force:
        return {"ok": False, "skipped": True,
                "error": "未检测到鞋履，跳过拆分"}
    src = Path(it["path"])
    try:
        im = load_rgb(src)
        persons = detect_persons(im)
    except Exception as e:
        return {"ok": False, "error": f"人物检测失败: {e}"}
    if len(persons) < 2:
        return {"ok": False,
                "error": ("人物距离过近，建议使用大图手动自由裁剪"
                          if len(persons) == 1
                          else "未检测到人物，建议使用大图手动自由裁剪")}
    try:
        poses = detect_poses(im)
        crops = plan_person_crops(im, persons, poses, shoes)
    except SplitManualError:
        return {"ok": False,
                "error": "两人腿部交叉或关键点无法分离，请在大图弹窗按住 Shift 手动自由裁剪"}
    except Exception as e:
        return {"ok": False, "error": f"姿态分析失败: {e}"}
    if not crops:
        return {"ok": False, "error": "没有可裁剪的人物区域"}
    folder = _split_root_for(src)
    stem = safe_component(src.stem)
    paths = []
    for k, box in enumerate(crops, 1):
        p = _save_crop(im, box, folder, stem, "p", k)
        if p is not None:
            paths.append(p)
    if not paths:
        return {"ok": False, "error": "没有可裁剪的人物区域"}
    results = _insert_split_crops(paths, it)
    original = _mark_split_ignored(it, im, paths)
    return {"ok": True, "count": len(results), "items": results,
            "original": original,
            "message": f"已按腿脚边界拆出 {len(results)} 张单人图并完成鞋履识别"}


@app.post("/api/person/crop")
def person_crop(req: CropPersonReq):
    with FILE_OP_LOCK:
        return _person_crop_impl(req)


def _person_crop_impl(req: CropPersonReq):
    """按手动蓝色裁剪框生成独立子图，可一次提交多个框。"""
    with ITEMS_LOCK:
        it = ITEMS.get(req.id)
    err = _split_guard(it)
    if err:
        return {"ok": False, "error": err}
    src = Path(it["path"])
    try:
        im = load_rgb(src)
    except Exception as e:
        return {"ok": False, "error": f"图片读取失败: {e}"}
    folder = _split_root_for(src)
    stem = safe_component(src.stem)
    idx = _next_crop_idx(folder, stem, "crop")
    paths = []
    sx = (im.width / req.base_w) if (req.base_w > 0 and req.base_w != im.width) else 1.0
    sy = (im.height / req.base_h) if (req.base_h > 0 and req.base_h != im.height) else 1.0
    for b in req.boxes[:20]:
        if len(b) != 4:
            continue
        sb = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
        p = _save_crop(im, sb, folder, stem, "crop", idx)
        if p is not None:
            paths.append(p)
            idx += 1
    if not paths:
        return {"ok": False, "error": "裁剪区域太小，请重新拉框"}
    results = _insert_split_crops(paths, it)
    original = _mark_split_ignored(it, im, paths)
    return {"ok": True, "count": len(results), "items": results,
            "original": original,
            "message": f"已生成 {len(results)} 张独立子图并完成鞋履识别"}


@app.post("/api/person/undo_split")
def person_undo_split(req: UndoSplitReq):
    with FILE_OP_LOCK:
        return _person_undo_split_impl(req)


def _person_undo_split_impl(req: UndoSplitReq):
    """撤回拆分：恢复原图识别结果，移除子图并删除裁剪文件。"""
    if studio_api.training_active():
        return {"ok": False, "error": "训练占用显卡中，请稍后"}
    if _scan_job_running():
        return {"ok": False, "error": "正在识别中，请稍后再试"}
    with ITEMS_LOCK:
        it = ITEMS.get(req.id)
        if not it:
            return {"ok": False, "error": "条目不存在"}
        u = it.get("split_undo") or {}
        if not u:
            return {"ok": False, "error": "该图片没有可撤回的拆分"}
        paths = {str(p) for p in (u.get("paths") or []) if p}
        children = [c for c in ITEMS.values()
                    if str(c.get("path") or "") in paths]
        if any(c.get("moved") for c in children):
            return {"ok": False, "error": "拆出的子图已归档，不能撤回拆分"}
        if any((c.get("result") or {}).get("split_ignored") for c in children):
            return {"ok": False, "error": "拆出的子图已被再次拆分，不能撤回"}
        prev = dict(u.get("result") or {})
        if prev.get("split_ignored") or prev.get("status") == "已拆分/忽略":
            prev = {}
        else:
            prev.pop("split_ignored", None)
            if prev.get("skip_reason") == "已拆分/忽略":
                prev["skip_reason"] = ""
        it["result"] = prev
        it.pop("split_undo", None)
        removed = []
        for c in children:
            ITEMS.pop(c.get("id"), None)
            removed.append(c.get("id"))
    # 清理子图文件、缩略图缓存和草稿
    for p in paths:
        try:
            Path(p).unlink()
        except OSError:
            pass
        _drop_thumbs(None, p)
    for cid in removed:
        for name in (f"{cid}_480.jpg", f"{cid}_960.jpg", f"{cid}.jpg"):
            try:
                (THUMBS / name).unlink()
            except OSError:
                pass
    if paths:
        with DRAFT_LOCK:
            data = read_drafts()
            del_keys = []
            for p in paths:
                for k in _draft_key_variants(p):
                    if data.pop(k, None) is not None:
                        del_keys.append(k)
            if del_keys:
                write_drafts(data, deletes=del_keys)
    # 撤回拆分后始终用当前模型重新识别原图，确保标签/检测框与状态全部刷新
    fresh = None
    try:
        results = _recognize_new_items([it])
        if results:
            fresh = dict(results[0] or {})
            fresh.pop("split_ignored", None)
            if fresh.get("status") == "已拆分/忽略":
                fresh["status"] = ""
            if fresh.get("skip_reason") == "已拆分/忽略":
                fresh["skip_reason"] = ""
            with ITEMS_LOCK:
                it["result"] = fresh
    except Exception as e:
        print(f"undo split recognize failed: {e}", flush=True)
    out = fresh if fresh else prev
    return {"ok": True, "removed": removed, "original": out,
            "re_recognized": bool(fresh)}


@app.post("/api/undo")
def undo(req: UndoReq):
    with FILE_OP_LOCK:
        with ITEMS_LOCK:
            it = ITEMS.get(req.id)
            dst = (it.get("undo") or {}).get("dst") if it else None
            act = (it.get("undo") or {}).get("action") if it else ""
            linked = bool((it.get("undo") or {}).get("linked_neg_dst")) if it else False
            nm = (it.get("name") or Path(dst).name) if (it or dst) else req.id
        res = _undo_impl(req)
        _drop_thumbs(req.id)
        _drop_thumbs(None, dst)
        with ITEMS_LOCK:
            it = ITEMS.get(req.id)
        if it:
            _drop_thumbs(None, it.get("path"))
        if res.get("ok"):
            lbl = "正+负样本" if (act == "positive" and linked) else ("正样本" if act == "positive" else "负样本")
            warn = res.get("warning") or ""
            LOGS.add("tag", "undo", "warn" if warn else "info",
                     f"撤销复制（{lbl}）：{nm}",
                     summary=warn or f"已撤回 {nm} 的归档记录与文件",
                     stats={"类型": lbl, "成功": 1},
                     details=[warn] if warn else [f"还原目标：{dst or nm}"])
        else:
            LOGS.add("tag", "undo", "warn", f"撤销复制失败：{nm}",
                     summary=res.get("error") or "撤销失败",
                     stats={"失败": 1})
        return res


def _undo_impl(req: UndoReq):
    with ITEMS_LOCK:
        it = ITEMS.get(req.id)
    if not it or not it.get("moved") or not it.get("undo"):
        return {"ok": False, "error": "该图片没有可撤销的复制"}
    u = it["undo"]
    cur = Path(u["dst"])
    if not cur.exists():
        return {"ok": False, "error": "目标文件不存在，无法撤销"}
    try:
        cur.unlink()
    except Exception as e:
        return {"ok": False, "error": f"撤销复制失败: {e}"}
    warning = ""
    if u.get("action") == "positive" and "pos_rel" in u:
        try:
            restore_pos_entry(u["pos_rel"], u.get("pos_prev"))
        except Exception as e:
            warning = f"正样本清单还原失败: {e}"
        if u.get("linked_neg_dst"):
            try:
                lp = Path(u["linked_neg_dst"])
                if lp.is_file():
                    lp.unlink()
            except Exception as e:
                warning = (warning + "; " if warning else "") + f"负样本副本删除失败: {e}"
        if "linked_neg_rel" in u:
            try:
                restore_neg_entry(u["linked_neg_rel"], u.get("linked_neg_prev"))
            except Exception as e:
                warning = (warning + "; " if warning else "") + f"负样本清单还原失败: {e}"
    elif u.get("action") == "negative" and "neg_rel" in u:
        try:
            restore_neg_entry(u["neg_rel"], u.get("neg_prev"))
        except Exception as e:
            warning = f"负样本清单还原失败: {e}"
    action = u.get("action")
    src = Path(u["src_dir"]) / u["src_name"]
    prev_res = u.get("res")
    res_obj = it.get("result")
    if isinstance(prev_res, dict) and isinstance(res_obj, dict):
        for k in ("tags", "h", "t", "c", "g", "box_refined", "pw", "ph"):
            if k in prev_res:
                res_obj[k] = prev_res[k]
        # 撤销复制只撤回“复制与压缩”，保留复制前用户手工编辑的正/负框，不回退成最初 AI 框
        if "pre_boxes" in prev_res:
            res_obj["boxes"] = prev_res["pre_boxes"]
        elif "boxes" in prev_res:
            res_obj["boxes"] = prev_res["boxes"]
        if "pre_neg_boxes" in prev_res:
            res_obj["neg_boxes"] = prev_res["pre_neg_boxes"]
        elif "neg_boxes" in prev_res:
            res_obj["neg_boxes"] = prev_res["neg_boxes"]
    it["path"] = str(src)
    it["name"] = src.name
    it["moved"] = False
    it.pop("undo", None)
    ret = {"ok": True, "path": str(src), "name": src.name, "action": action,
           "warning": warning, "message": "已撤销复制"}
    if isinstance(res_obj, dict):
        ret["pw"] = int(res_obj.get("pw") or 0)
        ret["ph"] = int(res_obj.get("ph") or 0)
        if "boxes" in res_obj:
            ret["boxes"] = res_obj.get("boxes") or []
        if "neg_boxes" in res_obj:
            ret["neg_boxes"] = res_obj.get("neg_boxes") or []
    return ret


@app.post("/api/clear")
def clear():
    global CURRENT_SESSION
    with FILE_OP_LOCK:
        with JOBS_LOCK:
            job = CURRENT_JOB
            if job and job.status == "running":
                job.cancelled = True
        deadline = time.monotonic() + 5.0
        while _scan_job_running() and time.monotonic() < deadline:
            time.sleep(0.1)
        if _scan_job_running():
            return {"ok": False, "error": "已请求停止，识别线程退出后可清空打标台"}
        clear_items()
        CURRENT_SESSION = None
    _flush_history_cache_cleanup()
    return {"ok": True}


def _items_snapshot():
    with ITEMS_LOCK:
        return list(ITEMS.values())


STUDIO_CTX = {
    "root": ROOT,
    "webapp": WEBAPP,
    "scan3": SCAN3,
    "scan3_work": ct.WORK,
    "models": _models,
    "state_db": STATE_DB,
    "pos_root": lambda: POS_ROOT,
    "neg_root": lambda: NEG_ROOT,
    "read_pos_manifest": read_pos_manifest,
    "read_neg_manifest": read_neg_manifest,
    "export_pos_snapshot": export_pos_snapshot,
    "export_neg_snapshot": export_neg_snapshot,
    "load_rgb": load_rgb,
    "get_pipe": lambda: PIPE,
    "reload_pipe": _reload_pipe,
    "is_job_running": _scan_job_running,
    "iter_items": _items_snapshot,
    "venv_python": ROOT / ".venv" / "Scripts" / "python.exe",
    "append_pos_entries": append_pos_entries,
    "append_neg_entries": append_neg_entries,
    "add_log": LOGS.add,
}
studio_api.register_studio(app, STUDIO_CTX)
logs_api.register_logs(app, LOGS)

_purge_sample_trash = samples_api.register_samples(app, {
    # POS_ROOT / NEG_ROOT 可被设置页热切换，用 lambda 取当前值
    "pos_root": lambda: POS_ROOT,
    "neg_root": lambda: NEG_ROOT,
    "webapp": WEBAPP,
    "state_db": STATE_DB,
    "read_pos_manifest": read_pos_manifest,
    "write_pos_manifest": write_pos_manifest,
    "read_neg_manifest": read_neg_manifest,
    "write_neg_manifest": write_neg_manifest,
    "build_pos_entry": build_pos_entry,
    "build_neg_entry": build_neg_entry,
    "pos_lock": POS_MANIFEST_LOCK,
    "neg_lock": NEG_MANIFEST_LOCK,
    "pos_norm": _pos_norm,
    "now_str": _now_str,
    "tags_from_attr": _tags_from_attr,
    "h_names": ct.H_NAMES4,
    "t_names": ct.T_NAMES,
    "c_names": ct.C_NAMES,
    "add_log": LOGS.add,
})

health_api.register_health(app, {
    "pos_root": lambda: POS_ROOT,
    "neg_root": lambda: NEG_ROOT,
    "read_pos_manifest": read_pos_manifest,
    "read_neg_manifest": read_neg_manifest,
    "split_file": lambda: studio_api.SPLIT_FILE,
    "read_split": studio_api._read_split_raw,
    "is_training_active": studio_api.training_active,
    "is_job_running": _scan_job_running,
    "now_str": _now_str,
    "add_log": LOGS.add,
})


def _scan_task_snapshot():
    with JOBS_LOCK:
        job = CURRENT_JOB
    if job is None:
        return None
    with job.lock:
        return {
            "id": job.id,
            "mode": job.mode,
            "status": job.status,
            "phase": job.phase,
            "processed": job.processed,
            "total": job.total,
            "found": job.found,
            "cancelled": job.cancelled,
            "error": job.error,
            "started": job.t0,
            "finished": (job.t0 + job.elapsed) if job.elapsed else 0.0,
            "retry_params": dict(getattr(job, "retry_params", {}) or {}),
        }


def _cancel_scan_task(task_id: str):
    with JOBS_LOCK:
        job = CURRENT_JOB
        if job is None or (task_id and job.id != task_id):
            cur_id = job.id if job is not None else "无"
            raise HTTPException(
                status_code=409,
                detail=f"识别任务已切换或不存在（请求停止 {task_id}，当前活跃任务 {cur_id}），已拒绝误停新任务",
            )
        with job.lock:
            if job.status != "running":
                raise HTTPException(status_code=409, detail=f"识别任务 {job.id} 已结束（状态：{job.status}）")
            job.cancelled = True
            target_jid = job.id
    deadline = time.time() + 5.0
    while time.time() < deadline:
        with job.lock:
            if job.status != "running" and not job.worker_running:
                break
        time.sleep(0.1)
    with job.lock:
        still_running = job.status == "running" or job.worker_running
    if still_running:
        raise HTTPException(status_code=500, detail="已发送停止指令，但识别线程尚未确认退出，请稍后重试")
    return {"ok": True, "task_id": target_jid, "status": "stopped", "message": "识别任务已确认停止"}


tasks_api.register_tasks(app, {
    "get_scan_snapshot": _scan_task_snapshot,
    "cancel_scan": _cancel_scan_task,
    "get_train_snapshot": lambda: studio_api._STUDIO_HOOKS.get("snapshot", lambda: None)(),
    "cancel_train": lambda task_id=None: studio_api._STUDIO_HOOKS.get("cancel", lambda _tid=None: {"ok": True})(task_id),
    "get_dup_snapshot": lambda: samples_api._DUP_HOOKS.get("snapshot", lambda: None)(),
    "get_health_snapshot": lambda: health_api._HEALTH_HOOKS.get("snapshot", lambda: None)(),
    "cancel_health": lambda task_id=None: health_api._HEALTH_HOOKS.get("cancel", lambda _tid=None: {"ok": True})(task_id),
    "iter_items": _items_snapshot,
    "read_pos_manifest": read_pos_manifest,
    "read_neg_manifest": read_neg_manifest,
})


def _preserve_archive_drafts(protected_dirs, tmp_key):
    """回收解压图前将仍有效的旧草稿改为按图片内容匹配。"""
    if not TMP.is_dir():
        return
    idle_dirs = {cache for cache in TMP.iterdir()
                 if cache not in protected_dirs and re.fullmatch(ARCHIVE_CACHE_PATTERN, cache.name, re.I)
                 and cache.is_dir() and not cache.is_symlink() and not cache.is_junction()
                 and any((cache / marker).is_file() for marker in ARCHIVE_CACHE_MARKERS)}
    if not idle_dirs:
        return
    data = read_drafts(strict=True)
    upserts = []
    for raw, draft in data.items():
        if draft.get("content_sha256"):
            continue
        path = Path(_draft_key(raw))
        if not path.is_relative_to(tmp_key):
            continue
        rel = path.relative_to(tmp_key)
        if len(rel.parts) < 2:
            continue
        cache = TMP / rel.parts[0]
        if cache not in idle_dirs:
            continue
        image = TMP / rel
        try:
            if not image.resolve().is_relative_to(cache):
                continue
            st = image.stat()
            if int(draft.get("mtime_ns", -1)) != st.st_mtime_ns or int(draft.get("size", -1)) != st.st_size:
                continue
            digest = _image_digest(image)
            current = image.stat()
            if (current.st_size, current.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
                protected_dirs.add(cache)
                continue
        except (FileNotFoundError, TypeError, ValueError):
            continue
        except OSError:
            protected_dirs.add(cache)
            continue
        draft["content_sha256"] = digest
        upserts.append((raw, draft))
    if upserts:
        # 与待写草稿顺序落盘，再允许删除旧的解压文件。
        DRAFT_IO_POOL.submit(_write_draft_deltas_db, upserts, (), strict=True).result()
        _publish_drafts(data)


def _protected_work_cache_dirs(entries):
    """收集历史、当前卡片和撤销来源仍在使用的缓存。"""
    normalized = {base: Path(_draft_key(base)) for base in (TMP, UPLOAD, SPLIT_ROOT)}
    protected = {base: set() for base in (TMP, UPLOAD, SPLIT_ROOT, THUMBS)}

    def protect(raw):
        if not raw:
            return
        path = Path(_draft_key(raw))
        for base, key in normalized.items():
            if path.is_relative_to(key):
                rel = path.relative_to(key)
                if rel.parts:
                    protected[base].add(base / rel.parts[0])
                break

    def protect_items(items):
        for item in items:
            if not isinstance(item, dict):
                continue
            path = item.get("path")
            protect(path)
            if path:
                protected[THUMBS].update(_thumb_cache_path(path, size) for size in (THUMB_SIZE, 480, "full"))
            if item.get("id"):
                protected[THUMBS].add(THUMBS / f"{item['id']}_480.jpg")
            undo = item.get("undo")
            if isinstance(undo, dict):
                protect(undo.get("src_dir"))
            split = item.get("split_undo")
            if isinstance(split, dict):
                for path in split.get("paths") or []:
                    protect(path)

    def protect_uploads(entry):
        for name in entry.get("upload_dirs") or ():
            if isinstance(name, str) and re.fullmatch(r"[0-9a-f]{32}", name):
                protected[UPLOAD].add(UPLOAD / name)

    for entry in entries:
        protect_uploads(entry)
        protect_items(entry.get("items") or ())
    with ITEMS_LOCK:
        if ITEMS:
            protect_uploads(CURRENT_SESSION or {})
        protect_items(ITEMS.values())

    # 兼容尚未记录上传目录的旧历史，通过解压图反查压缩包原件。
    if protected[TMP]:
        for batch in UPLOAD.iterdir():
            if (batch in protected[UPLOAD] or not re.fullmatch(r"[0-9a-f]{32}", batch.name)
                    or not batch.is_dir() or batch.is_symlink() or batch.is_junction()):
                continue
            if any(p.suffix.lower() in ARCHIVE_EXTS and _archive_cache_dir(p) in protected[TMP]
                   for p in batch.iterdir() if p.is_file()):
                protected[UPLOAD].add(batch)
    _preserve_archive_drafts(protected[TMP], normalized[TMP])
    return protected


def _prune_work_sources():
    with FILE_OP_LOCK, JOBS_LOCK, HISTORY_LOCK, DRAFT_LOCK:
        if _scan_workers_active() or HIST_SAVE_Q.unfinished_tasks:
            return []
        protected = _protected_work_cache_dirs(load_history(strict=True))
        with PM_TEMP_LOCK:
            active_pm = set(ACTIVE_PM_TEMP)
        max_age = 0 if HISTORY_CLEANUP_PENDING.is_set() else IDLE_IMAGE_CACHE_AGE
        counts = list(_prune_history_caches(protected, max_age=max_age).values())
        HISTORY_CLEANUP_PENDING.clear()
        counts.append(prune_cache(TMP, r"pm_[0-9a-f]{32}", max_age=DAY,
                                  protected=active_pm, directories=True))
        counts.extend(prune_compression_temps(p) for p in (POS_ROOT, NEG_ROOT)
                      if p.resolve().is_relative_to(ROOT))
        return counts


def _maintain_work_caches():
    sample_thumbs = WORK / "sample_thumbs"
    counts = [prune_cache(sample_thumbs, r"[0-9a-f]{40}\.jpg", max_age=IDLE_IMAGE_CACHE_AGE,
                          max_bytes=GIB // 2)]
    for root in (THUMBS, sample_thumbs):
        counts.append(prune_cache(root, r"[.a-z0-9_-]+\.tmp", max_age=DAY))
    counts.append(prune_cache(WORK, r"\.?(?:sample_dups_cache|health_img_cache)\.json\.[0-9a-f]+\.tmp",
                              max_age=DAY))
    counts.append(prune_cache(WORK, r"(?:sample_dups_cache|health_img_cache)\.json", max_age=30 * DAY))
    counts.append(studio_api.prune_studio_uploads())
    counts.extend(_prune_work_sources())
    removed = sum(n for n, _ in counts)
    if removed:
        LOGS.add("tag", "system", "info", "已清理 Web 缓存",
                 summary=f"清理 {removed} 个文件或目录 · 释放 {sum(b for _, b in counts) / 2**20:.1f} MiB")


def _checkpoint_state_db():
    STATE_DB.checkpoint("PASSIVE")


def _work_cache_worker(stopped):
    while not stopped.is_set():
        for maintenance in (_maintain_work_caches, _purge_sample_trash, _checkpoint_state_db):
            try:
                maintenance()
            except Exception as e:
                print(f"web cache maintenance failed ({maintenance.__name__}): {e}", flush=True)
        stopped.wait(900)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
