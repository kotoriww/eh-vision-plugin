# -*- coding: utf-8 -*-
"""旗舰属性模型 attr_cnn_v10：ConvNeXt-Base 双流 + Pose 解剖比例尺。

- 流 A：单鞋精标框 384×384 letterbox
- 流 B：以鞋框底部为基准向上 2.2 倍高度的上下文（脚踝/小腿）256×256
- 几何特征：YOLO-Pose 膝盖/脚踝比例、框高宽比、脚踝到鞋底高度等（9 维 + 有效掩码）
- h 头：CE + 序数回归混合损失；-1 维度自动跳过
- hard_example 2.5 倍采样，稀有类均衡
- 45 epochs，lr=8e-5 预热 + 余弦退火，AMP
- 保存 models/attr_cnn_v10.pt
"""
import argparse
import hashlib
import io
import json
import math
import os
import random
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import ConvNeXt_Base_Weights, convnext_base
from ultralytics import YOLO

import classify_to_train1 as ct
import pos_manifest as pm
from pipeline_v2 import crop_det
from roi_utils import letterbox

ROOT = ct.ROOT
POS = ROOT / "正样本"
MODELS = ROOT / "models"
WORK = ct.WORK / "studio_cache" / "flagship"
SPLIT_F = WORK / "flagship_split.json"
ATTR_DIR = WORK / "attr_v10"
ATTR_SMOKE_DIR = WORK / "attr_v10_smoke"
ATTR_CACHE_FILE = ".dataset_cache.json"
ATTR_CACHE_SCHEMA = "attr_cache_v2"
SIZE_A = 384
SIZE_B = 256
THUMB_A = 512
THUMB_B = 384
JPEG_QUALITY = 92
POSE_IMGSZ = 1280
POSE_CONF = 0.25
POSE_KPT_CONF = 0.20
POSE_BATCH_DEFAULT = 4
POSE_DIM = 9
NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
SEED = 31
H_LABELS = list(ct.H_NAMES4)


def log(*a, **k):
    k.setdefault("flush", True)
    print(*a, **k)


def load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_rgb(p):
    with Image.open(p) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def squash(v, n, default=-1):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return default
    return v if 0 <= v < n else default


def context_crop(im, box):
    """鞋框底部为基准向上 2.2 倍高度，包含脚踝/小腿。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(x2 - x1, 4.0)
    bh = max(y2 - y1, 4.0)
    cx = (x1 + x2) / 2
    h = bh * 2.2
    w = max(bw * 1.8, h * 0.75)
    bottom = min(float(im.height), y2 + bh * 0.06)
    top = bottom - h
    left = cx - w / 2
    right = cx + w / 2
    if left < 0:
        right -= left
        left = 0
    if right > im.width:
        left -= right - im.width
        right = im.width
    left = max(0.0, left)
    top = max(0.0, top)
    right = min(float(im.width), right)
    bottom = min(float(im.height), bottom)
    if right - left < 8 or bottom - top < 8:
        return crop_det(im, box)
    return im.crop((int(left), int(top), int(right), int(bottom)))


def clip01(v):
    return float(max(0.0, min(1.0, v)))


def pose_features(box, im_w, im_h, persons):
    """9 维几何特征，第 0 维为有效掩码；无骨骼时全零。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    cx = (x1 + x2) / 2
    best = None
    best_score = 1e9
    for p in persons:
        ankles = p.get("ankles") or []
        if not ankles:
            continue
        ax, ay, ac = min(ankles, key=lambda t: abs(t[0] - cx))
        score = abs(ax - cx) / bw + 0.3 * abs(ay - y2) / bh
        if score < best_score:
            best_score = score
            best = (p, ax, ay, ac)
    if best is None:
        return [0.0] * POSE_DIM
    p, ax, ay, ac = best
    knees = p.get("knees") or []
    kx = ky = 0.0
    if knees:
        kx, ky, _ = min(knees, key=lambda t: abs(t[1] - ay))
    calf = math.hypot(ax - kx, ay - ky) if knees else 0.0
    person_h = max(p.get("h", 0.0), 1.0)
    pitch = abs(ax - kx) / max(abs(ay - ky), 1.0) if knees else 0.0
    feats = [
        1.0,
        clip01(ac),
        float(np.clip((y2 - ay) / bh, -2.0, 3.0)),
        float(np.clip(calf / person_h, 0.0, 1.0)),
        float(np.clip(bh / person_h, 0.0, 1.0)),
        float(np.clip(bh / bw, 0.0, 5.0)),
        float(np.clip(pitch, 0.0, 2.0)),
        clip01(y2 / max(im_h, 1.0)),
        float(np.clip((bw * bh) / max(im_w * im_h, 1.0) * 100.0, 0.0, 20.0)),
    ]
    return feats


def extract_persons(res):
    out = []
    if res is None or res.keypoints is None or res.keypoints.xy is None:
        return out
    xy = res.keypoints.xy.cpu().numpy()
    cf = res.keypoints.conf
    cf = cf.cpu().numpy() if cf is not None else np.ones(xy.shape[:2])
    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
    for i in range(len(xy)):
        ankles = [(float(xy[i][j][0]), float(xy[i][j][1]), float(cf[i][j]))
                  for j in (15, 16) if cf[i][j] > POSE_KPT_CONF]
        knees = [(float(xy[i][j][0]), float(xy[i][j][1]), float(cf[i][j]))
                 for j in (13, 14) if cf[i][j] > POSE_KPT_CONF]
        h = float(boxes[i][3] - boxes[i][1]) if len(boxes) > i else 0.0
        out.append({"ankles": ankles, "knees": knees, "h": h})
    return out


def _build_workers(workers=None) -> int:
    if workers is not None:
        return max(1, min(8, int(workers)))
    cpu = os.cpu_count() or 4
    return max(1, min(8, cpu))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_jpeg_bytes(im, quality=JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _atomic_write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def attr_dataset_dir(smoke=False, dataset_dir=None) -> Path:
    if dataset_dir:
        return Path(dataset_dir)
    return ATTR_SMOKE_DIR if smoke else ATTR_DIR


def attr_input_fingerprint(pos, rels, val_rels, pose_path, *, smoke=False,
                           pose_batch=POSE_BATCH_DEFAULT):
    """属性数据集完整输入指纹：原图状态、标注/画框、验证集成员、Pose 权重 SHA-256 与裁剪规则。"""
    val_set = set(val_rels or ())
    entries = []
    for rel in rels:
        e = pos.get(rel)
        if not isinstance(e, dict):
            continue
        src = POS / rel
        try:
            st = src.stat()
            sz, mt = st.st_size, st.st_mtime_ns
        except OSError:
            sz, mt = None, None
        boxes = e.get("boxes") or []
        norm_boxes = [[round(float(v), 4) for v in b] for b in boxes if len(b) == 4]
        entries.append([
            str(rel), sz, mt, norm_boxes,
            e.get("attr_dict") or {},
            bool(e.get("hard_example")),
            rel in val_set,
        ])
    payload = {
        "schema": ATTR_CACHE_SCHEMA,
        "data_source": pm.TRAIN_DATA_SOURCE,
        "smoke": bool(smoke),
        "pos_root": str(POS.resolve()),
        "pose_sha256": _file_sha256(Path(pose_path)),
        "pose_params": {
            "imgsz": POSE_IMGSZ,
            "conf": POSE_CONF,
            "batch": pose_batch,
            "kpt_conf": POSE_KPT_CONF,
            "pose_dim": POSE_DIM,
        },
        "crop_rules": {
            "size_a": SIZE_A,
            "size_b": SIZE_B,
            "thumb_a": THUMB_A,
            "thumb_b": THUMB_B,
            "jpeg_quality": JPEG_QUALITY,
            "context_h_mult": 2.2,
            "min_crop_px": 12,
        },
        "val_rels": sorted(str(r) for r in val_set if r in pos),
        "entries": entries,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def attr_files_fingerprint(dataset_dir: Path, train, val) -> str:
    """校验 A/B 裁剪图，并将分组、标注与姿态特征纳入指纹。"""
    dataset_dir = Path(dataset_dir).resolve()
    digest = hashlib.sha256()
    digest.update(json.dumps([train, val], ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8"))
    seen = set()
    for it in [*train, *val]:
        if not isinstance(it, dict):
            raise ValueError("属性样本元数据格式无效")
        for key, stream in (("pathA", "a"), ("pathB", "b")):
            p = Path(it[key]).resolve()
            if p.parent != dataset_dir / "images" / stream or not p.is_file():
                raise OSError(f"缺少属性裁剪缓存文件：{p}")
            st = p.stat()
            if st.st_size <= 0:
                raise OSError(f"属性裁剪缓存文件为空：{p}")
            rel_p = p.relative_to(dataset_dir).as_posix()
            if rel_p in seen:
                raise ValueError(f"属性裁剪图重复引用：{p}")
            seen.add(rel_p)
            row = (rel_p, st.st_size, st.st_mtime_ns)
            digest.update(json.dumps(row, separators=(",", ":")).encode("utf-8") + b"\n")
    if not seen:
        raise OSError("属性裁剪缓存为空")
    return digest.hexdigest()


def inspect_attr_cache(smoke=False, dataset_dir=None, *, for_resume=False):
    """只读检查磁盘上属性缓存（meta.json + .dataset_cache.json + 全部 A/B 裁剪图）。"""
    root = attr_dataset_dir(smoke=smoke, dataset_dir=dataset_dir)
    meta_f = root / "meta.json"
    cache_f = root / ATTR_CACHE_FILE
    try:
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            return {"valid": False, "reason": "invalid_meta"}
        if bool(meta.get("smoke")) != bool(smoke):
            return {"valid": False, "reason": "smoke_mismatch"}
        if int(meta.get("pose_error_count", 0) or 0) > 0:
            if not for_resume:
                return {"valid": False, "reason": "pose_errors_pending"}
            # 新任务重试 Pose 异常；续训必须使用断点实际训练过的同一份数据。
            cache = {"inputs": meta.get("dataset_inputs_fp"), "files": meta.get("dataset_files_fp")}
        else:
            cache = json.loads(cache_f.read_text(encoding="utf-8"))
            if not isinstance(cache, dict) or cache.get("schema") != ATTR_CACHE_SCHEMA:
                return {"valid": False, "reason": "schema_mismatch"}
        train_items = meta.get("train") or []
        val_items = meta.get("val") or []
        if not train_items or not val_items:
            return {"valid": False, "reason": "empty_split"}
        if not isinstance(train_items, list) or not isinstance(val_items, list):
            return {"valid": False, "reason": "invalid_split"}
        files_fp = attr_files_fingerprint(root, train_items, val_items)
        if cache.get("files") != files_fp:
            return {"valid": False, "reason": "files_mismatch"}
        inputs_fp = str(cache.get("inputs") or "")
        if not inputs_fp:
            return {"valid": False, "reason": "missing_inputs_fp"}
        return {
            "valid": True,
            "dataset_dir": root,
            "meta": meta,
            "inputs_fingerprint": inputs_fp,
            "files_fingerprint": files_fp,
            "cache_version": f"{inputs_fp}:{files_fp}",
            "counts": {"train": len(train_items), "val": len(val_items)},
        }
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {"valid": False, "reason": str(e)}


def _attr_crop_worker(job):
    """工作线程执行 EXIF 转正、A/B 双流裁切、缩放、JPEG 编码与 Pose 几何特征计算。"""
    rel, src, boxes, h, t, b, fish, g, hard_example, persons = job
    try:
        im = load_rgb(src)
    except Exception:
        return "bad_image", [], 0, 0
    im_w, im_h = im.width, im.height
    out = []
    bad_box = 0
    tiny = 0
    for bi, box in enumerate(boxes):
        try:
            a = crop_det(im, box)
            bb = context_crop(im, box)
        except Exception:
            bad_box += 1
            continue
        if a.width < 12 or a.height < 12 or bb.width < 12 or bb.height < 12:
            tiny += 1
            continue
        a.thumbnail((THUMB_A, THUMB_A), Image.Resampling.LANCZOS)
        bb.thumbnail((THUMB_B, THUMB_B), Image.Resampling.LANCZOS)
        jpg_a = _encode_jpeg_bytes(a, quality=JPEG_QUALITY)
        jpg_b = _encode_jpeg_bytes(bb, quality=JPEG_QUALITY)
        feats = pose_features(box, im_w, im_h, persons)
        out.append((jpg_a, jpg_b, {
            "rel": rel, "box_index": bi, "h": h, "t": t, "b": b,
            "fish": fish, "g": g, "pose": feats,
            "hard_example": hard_example,
        }))
    return "ok", out, bad_box, tiny


def build_data(rebuild=False, smoke=False, db_path=None,
               pose_batch=POSE_BATCH_DEFAULT, workers=None, dataset_dir=None):
    t_start = time.monotonic()
    root = attr_dataset_dir(smoke=smoke, dataset_dir=dataset_dir)
    if root.resolve() != root.parent.resolve() / root.name:
        raise RuntimeError(f"属性缓存目录无效：{root}")
    meta_f = root / "meta.json"
    pose_path = MODELS / "pose" / "yolov8n-pose.pt"
    if not pose_path.exists():
        raise SystemExit(f"缺少 Pose 权重 {pose_path}")
    pos = pm.load_manifest_or_db(POS / "tags.json", "pos", db_path=db_path)
    split = pm.load_split_or_db(SPLIT_F, db_path=db_path)
    val_rels = set(split.get("pos_val") or [])
    if not val_rels:
        raise SystemExit("缺少固定验证集切分（val_splits / flagship_split.json）")
    rels = list(pos.keys())
    if smoke:
        val_pick = [r for r in rels if r in val_rels][:8]
        tr_pick = [r for r in rels if r not in val_rels][:16]
        rels = tr_pick + val_pick
    p_batch = max(1, int(pose_batch or POSE_BATCH_DEFAULT))
    inputs_fp = attr_input_fingerprint(pos, rels, val_rels, pose_path, smoke=smoke, pose_batch=p_batch)
    stamp = f"{pm.TRAIN_DATA_SOURCE}|{ATTR_CACHE_SCHEMA}|{inputs_fp}"

    if not rebuild:
        cached = inspect_attr_cache(smoke=smoke, dataset_dir=root)
        if cached.get("valid") and cached.get("inputs_fingerprint") == inputs_fp:
            old = cached["meta"]
            old["dataset_fingerprint"] = cached["cache_version"]
            old["dataset_inputs_fp"] = cached["inputs_fingerprint"]
            old["dataset_files_fp"] = cached["files_fingerprint"]
            old["cache_reused"] = True
            log(f"ATTR_DATASET_REUSE train={len(old['train'])} val={len(old['val'])} "
                f"pose_valid={old.get('valid_pose', 0)} fp={inputs_fp[:12]} "
                f"elapsed={time.monotonic() - t_start:.1f}s")
            return old

    if root.exists():
        shutil.rmtree(root)
    (root / "images" / "a").mkdir(parents=True)
    (root / "images" / "b").mkdir(parents=True)

    skipped = Counter()
    records = []
    for rel in rels:
        e = pos.get(rel)
        if not isinstance(e, dict):
            continue
        boxes = e.get("boxes") or []
        if not boxes:
            skipped["no_box"] += 1
            continue
        ad = e.get("attr_dict") or {}
        g = 1 if int(ad.get("g", 0) or 0) == 1 else 0
        if g == 1:
            h = t = b = fish = -1
        else:
            h = squash(ad.get("h"), 4)
            t = squash(ad.get("t"), 2)
            b = squash(ad.get("b"), 3)
            fish = int(ad.get("fish", -1))
            fish = fish if fish in (-1, 0, 1) else -1
        if g == 0 and h < 0 and t < 0 and b < 0 and fish < 0:
            skipped["all_unknown"] += 1
            continue
        src = POS / rel
        if not src.exists():
            skipped["missing"] += 1
            continue
        records.append((rel, src, boxes, h, t, b, fish, g, bool(e.get("hard_example"))))

    # 阶段 1：单 YOLO-Pose 实例集中小批量推理
    pose_t0 = time.monotonic()
    persons_by_idx = [[] for _ in range(len(records))]
    pose_errors = []
    pose_valid_imgs = 0
    log(f"ATTR_POSE_START total={len(records)} batch={p_batch}")
    pose_model = YOLO(str(pose_path))
    try:
        for bs in range(0, len(records), p_batch):
            sub = records[bs:bs + p_batch]
            paths = [str(r[1]) for r in sub]
            try:
                results = pose_model.predict(
                    paths, imgsz=POSE_IMGSZ, conf=POSE_CONF,
                    batch=p_batch, verbose=False,
                )
                if len(results) != len(sub):
                    raise RuntimeError(f"pose batch result mismatch: {len(results)} != {len(sub)}")
                for offset, res in enumerate(results):
                    persons = extract_persons(res)
                    persons_by_idx[bs + offset] = persons
                    if persons:
                        pose_valid_imgs += 1
            except Exception:
                for offset, rec in enumerate(sub):
                    try:
                        res = pose_model.predict(
                            [str(rec[1])], imgsz=POSE_IMGSZ, conf=POSE_CONF,
                            verbose=False,
                        )[0]
                        persons = extract_persons(res)
                        persons_by_idx[bs + offset] = persons
                        if persons:
                            pose_valid_imgs += 1
                    except Exception as err:
                        persons_by_idx[bs + offset] = []
                        pose_errors.append({"rel": rec[0], "error": str(err)})
                        log(f"ATTR_POSE_FAIL rel={rec[0]} err={err}")
            done = bs + len(sub)
            if done % 128 == 0 or done == len(records):
                log(f"ATTR_POSE_PROGRESS processed={done}/{len(records)} "
                    f"pose_imgs={pose_valid_imgs} failed={len(pose_errors)} "
                    f"elapsed={time.monotonic() - pose_t0:.1f}s")
    finally:
        del pose_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 阶段 2：CPU 多线程并行 EXIF 转正 + 双流 A/B 裁图缩放 + JPEG 编码，主线程按原顺序写盘
    crop_t0 = time.monotonic()
    n_workers = _build_workers(workers)
    items = []
    jobs = [
        (rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[6], rec[7], rec[8], persons_by_idx[i])
        for i, rec in enumerate(records)
    ]
    chunk = 64
    log(f"ATTR_CROP_START total={len(jobs)} workers={n_workers}")
    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="attr-crop") as pool:
        for cs in range(0, len(jobs), chunk):
            sub = jobs[cs:cs + chunk]
            for status, out_list, bad_box, tiny in pool.map(_attr_crop_worker, sub):
                if status == "bad_image":
                    skipped["bad_image"] += 1
                    continue
                if bad_box:
                    skipped["bad_box"] += bad_box
                if tiny:
                    skipped["tiny"] += tiny
                for jpg_a, jpg_b, info in out_list:
                    stem = f"x{len(items):06d}"
                    pa = root / "images" / "a" / f"{stem}.jpg"
                    pb = root / "images" / "b" / f"{stem}.jpg"
                    pa.write_bytes(jpg_a)
                    pb.write_bytes(jpg_b)
                    info["pathA"] = str(pa)
                    info["pathB"] = str(pb)
                    items.append(info)
            done = cs + len(sub)
            if done % 256 == 0 or done == len(jobs):
                log(f"ATTR_CROP_PROGRESS processed={done}/{len(jobs)} items={len(items)} "
                    f"bad_image={skipped['bad_image']} elapsed={time.monotonic() - crop_t0:.1f}s")

    if not items:
        raise SystemExit("没有可用属性样本")
    train = [x for x in items if x["rel"] not in val_rels]
    val = [x for x in items if x["rel"] in val_rels]
    if not train or not val:
        raise SystemExit("属性训练/验证集为空")
    valid_pose = sum(1 for x in items if x["pose"][0] > 0)
    after_fp = attr_input_fingerprint(pos, rels, val_rels, pose_path, smoke=smoke, pose_batch=p_batch)
    if after_fp != inputs_fp:
        raise RuntimeError("构建属性数据集期间原图或 Pose 权重发生变化，请重新启动属性训练")
    files_fp = attr_files_fingerprint(root, train, val)
    cache_version = f"{inputs_fp}:{files_fp}"
    meta = {"stamp": stamp, "smoke": bool(smoke),
            "total": len(items), "train": train, "val": val,
            "skipped": dict(skipped), "valid_pose": valid_pose,
            "pose_error_count": len(pose_errors),
            "pose_errors": pose_errors[:50],
            "dataset_fingerprint": cache_version,
            "dataset_inputs_fp": inputs_fp,
            "dataset_files_fp": files_fp,
            "cache_reused": False,
            "counts": {k: dict(Counter(x[k] for x in items))
                       for k in ("h", "t", "b", "fish", "g")},
            "hard_total": sum(1 for x in items if x["hard_example"]),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _atomic_write_json(meta_f, meta)
    if not pose_errors:
        _atomic_write_json(root / ATTR_CACHE_FILE, {
            "schema": ATTR_CACHE_SCHEMA,
            "data_source": pm.TRAIN_DATA_SOURCE,
            "smoke": bool(smoke),
            "stamp": stamp,
            "inputs": inputs_fp,
            "files": files_fp,
            "cache_version": cache_version,
            "counts": {"train": len(train), "val": len(val)},
            "built_at": meta["built_at"],
        })
    else:
        log(f"ATTR_CACHE_SKIP_PUBLISH pose_errors={len(pose_errors)} 下次运行将自动重试 Pose 异常样本")
    log(f"ATTR_DATA total={len(items)} train={len(train)} val={len(val)} "
        f"pose_valid={valid_pose} pose_errors={len(pose_errors)} "
        f"skipped={dict(skipped)} elapsed={time.monotonic() - t_start:.1f}s")
    return meta


class AttrSet(Dataset):
    def __init__(self, items, train):
        self.items = items
        self.train = train
        self.jitter = transforms.ColorJitter(0.08, 0.08, 0.08)
        self.tf = transforms.Compose([transforms.ToTensor(),
                                      transforms.Normalize(*NORM)])

    def __len__(self):
        return len(self.items)

    def _sync_geom(self, a, b):
        """对双流图像同步施加水平翻转、颜色抖动与仿射参数，避免鞋与小腿错位。"""
        from torchvision.transforms import functional as TF
        if random.random() < 0.5:
            a = ImageOps.mirror(a)
            b = ImageOps.mirror(b)
        fn_idx, b_f, c_f, s_f, h_f = transforms.ColorJitter.get_params(
            self.jitter.brightness, self.jitter.contrast,
            self.jitter.saturation, self.jitter.hue)
        for fn_id in fn_idx:
            if fn_id == 0 and b_f is not None:
                a = TF.adjust_brightness(a, b_f)
                b = TF.adjust_brightness(b, b_f)
            elif fn_id == 1 and c_f is not None:
                a = TF.adjust_contrast(a, c_f)
                b = TF.adjust_contrast(b, c_f)
            elif fn_id == 2 and s_f is not None:
                a = TF.adjust_saturation(a, s_f)
                b = TF.adjust_saturation(b, s_f)
            elif fn_id == 3 and h_f is not None:
                a = TF.adjust_hue(a, h_f)
                b = TF.adjust_hue(b, h_f)
        angle = random.uniform(-5.0, 5.0)
        scale = random.uniform(0.9, 1.1)
        shear = (random.uniform(-3.0, 3.0), random.uniform(-3.0, 3.0))
        tx_r = random.uniform(-0.03, 0.03)
        ty_r = random.uniform(-0.03, 0.03)
        a = TF.affine(a, angle=angle,
                      translate=(int(round(tx_r * a.width)), int(round(ty_r * a.height))),
                      scale=scale, shear=shear)
        b = TF.affine(b, angle=angle,
                      translate=(int(round(tx_r * b.width)), int(round(ty_r * b.height))),
                      scale=scale, shear=shear)
        return a, b

    def __getitem__(self, i):
        it = self.items[i]
        with Image.open(it["pathA"]) as im:
            a = im.convert("RGB")
        with Image.open(it["pathB"]) as im:
            b = im.convert("RGB")
        if self.train:
            a, b = self._sync_geom(a, b)
        xa = self.tf(letterbox(a, SIZE_A))
        xb = self.tf(letterbox(b, SIZE_B))
        y = torch.tensor([it["h"], it["t"], it["b"], it["fish"], it["g"]],
                         dtype=torch.long)
        return xa, xb, torch.tensor(it["pose"], dtype=torch.float32), y


def make_sampler(items, hard_weight=2.5):
    n = len(items)
    counts = {k: Counter(x[k] for x in items if x[k] >= 0) for k in
              ("h", "t", "b", "fish", "g")}
    weights = []
    for it in items:
        if it["g"] == 1:
            vals = [counts["g"].get(1, 0)]
        else:
            vals = [counts[k].get(it[k], 0) for k in ("h", "t", "b", "fish")
                    if it[k] >= 0]
        rarity = max((1.0 / math.sqrt(max(v, 1) / n)) for v in vals) if vals else 1.0
        w = min(6.0, max(0.5, rarity))
        if it["hard_example"]:
            w *= hard_weight
        weights.append(w)
    return WeightedRandomSampler(weights, num_samples=n, replacement=True)


class DualPoseAttrNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = ConvNeXt_Base_Weights.IMAGENET1K_V1 if pretrained else None
        ma = convnext_base(weights=w)
        mb = convnext_base(weights=w)
        self.back_a = nn.Sequential(*list(ma.children())[:-1])
        self.back_b = nn.Sequential(*list(mb.children())[:-1])
        self.pose_mlp = nn.Sequential(nn.Linear(POSE_DIM, 64), nn.GELU(),
                                      nn.Linear(64, 64))
        self.fuse = nn.Sequential(nn.LayerNorm(1024 * 2 + 64), nn.Dropout(0.2),
                                  nn.Linear(1024 * 2 + 64, 1024), nn.GELU())
        self.head_h = nn.Linear(1024, 4)
        self.head_t = nn.Linear(1024, 2)
        self.head_c = nn.Linear(1024, 4)
        self.head_g = nn.Linear(1024, 1)

    def _run(self, backbone, x):
        x = backbone[0](x)
        x = backbone[1](x)
        return torch.flatten(x, 1)

    def forward(self, xa, xb, pose):
        fa = self._run(self.back_a, xa)
        fb = self._run(self.back_b, xb)
        fp = self.pose_mlp(pose)
        f = self.fuse(torch.cat([fa, fb, fp], dim=1))
        return self.head_h(f), self.head_t(f), self.head_c(f), self.head_g(f).squeeze(1)


def evaluate(model, items, tag="", batch=16, *, amp_dtype=torch.float16, workers=2):
    if not items:
        return {"tag_ok": 0, "total": 0, "tag_acc": 0.0, "heads": {}}
    model.eval()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*NORM)])
    ph, pt, pb, pf, pg = [], [], [], [], []
    use_amp = torch.cuda.is_available()

    def _load_one(it):
        with Image.open(it["pathA"]) as im:
            xa = tf(letterbox(im.convert("RGB"), SIZE_A))
        with Image.open(it["pathB"]) as im:
            xb = tf(letterbox(im.convert("RGB"), SIZE_B))
        return xa, xb, torch.tensor(it["pose"], dtype=torch.float32)

    def _run_batch(loaded):
        xas, xbs, ps = zip(*loaded)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            h, t, c, g = model(torch.stack(xas).to(ct.DEV),
                               torch.stack(xbs).to(ct.DEV),
                               torch.stack(ps).to(ct.DEV))
        ph.append(torch.softmax(h.float(), 1).cpu().numpy())
        pt.append(torch.softmax(t.float(), 1).cpu().numpy())
        pb.append(torch.softmax(c.float()[:, :3], 1).cpu().numpy())
        pf.append(torch.sigmoid(c.float()[:, 3]).cpu().numpy())
        pg.append(torch.sigmoid(g.float()).cpu().numpy())

    n_workers = max(0, int(workers))
    chunks = [items[s:s + batch] for s in range(0, len(items), batch)]
    with torch.inference_mode():
        if n_workers <= 0:
            for chunk in chunks:
                _run_batch([_load_one(it) for it in chunk])
        else:
            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="attr-val") as pool:
                cur_futs = [pool.submit(_load_one, it) for it in chunks[0]]
                for idx in range(len(chunks)):
                    loaded = [f.result() for f in cur_futs]
                    if idx + 1 < len(chunks):
                        cur_futs = [pool.submit(_load_one, it) for it in chunks[idx + 1]]
                    _run_batch(loaded)
    ph, pt, pb, pf, pg = map(np.concatenate, (ph, pt, pb, pf, pg))
    heads = {k: [0, 0] for k in ("h", "t", "b", "fish", "g")}
    conf = {"h": np.zeros((4, 4), int), "t": np.zeros((2, 2), int),
            "b": np.zeros((3, 3), int), "fish": np.zeros((2, 2), int),
            "g": np.zeros((2, 2), int)}
    ok = n = 0
    for k, it in enumerate(items):
        good = True
        if it["g"] == 1:
            pred = int(pg[k] >= 0.5)
            heads["g"][1] += 1
            heads["g"][0] += int(pred == 1)
            conf["g"][1, pred] += 1
            ok += int(pred == 1)
            n += 1
            continue
        hi, ti, bi = int(ph[k].argmax()), int(pt[k].argmax()), int(pb[k].argmax())
        fi = int(pf[k] >= 0.5)
        if it["h"] >= 0:
            heads["h"][1] += 1
            heads["h"][0] += int(hi == it["h"])
            conf["h"][it["h"], hi] += 1
            good &= hi == it["h"]
        if it["t"] >= 0:
            heads["t"][1] += 1
            heads["t"][0] += int(ti == it["t"])
            conf["t"][it["t"], ti] += 1
            good &= ti == it["t"]
        if it["b"] >= 0:
            heads["b"][1] += 1
            heads["b"][0] += int(bi == it["b"])
            conf["b"][it["b"], bi] += 1
            good &= bi == it["b"]
        if it["fish"] >= 0:
            heads["fish"][1] += 1
            heads["fish"][0] += int(fi == it["fish"])
            conf["fish"][it["fish"], fi] += 1
            good &= fi == it["fish"]
        if it["g"] >= 0:
            pred = int(pg[k] >= 0.5)
            heads["g"][1] += 1
            heads["g"][0] += int(pred == 0)
            conf["g"][0, pred] += 1
        if it["h"] < 0 and it["t"] < 0 and it["b"] < 0 and it["fish"] < 0:
            continue
        ok += int(good)
        n += 1
    m = {"tag_ok": ok, "total": n, "tag_acc": round(ok / max(n, 1), 4),
         "heads": {k: {"ok": a, "n": b, "acc": round(a / max(b, 1), 4)}
                   for k, (a, b) in heads.items()},
         "confusion": {k: v.tolist() for k, v in conf.items()}}
    log(f"VAL {tag} tag={ok}/{n} acc={m['tag_acc']:.4f} "
        + " ".join(f"{k}={v['acc']:.3f}({v['n']})" for k, v in m["heads"].items()))
    return m


def ordinal_soft_h(y, k=4, p_true=0.85):
    """跟高有序软标签：真值 p_true，相邻类均分剩余概率，跨度>=2 保持 0。"""
    y = y.long()
    n = y.numel()
    tgt = torch.zeros(n, k, device=y.device, dtype=torch.float32)
    idx = torch.arange(n, device=y.device)
    tgt[idx, y] = p_true
    left = y > 0
    right = y < k - 1
    cnt = left.long() + right.long()          # 边界类 1 个邻居，内部类 2 个
    share = (1.0 - p_true) / cnt.clamp(min=1).float()
    tgt[idx[left], y[left] - 1] = share[left]
    tgt[idx[right], y[right] + 1] = share[right]
    return tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--soft-h", action="store_true",
                    help="跟高分支启用有序软标签（真值0.85，相邻均分），输出 v11")
    args = ap.parse_args()
    args.workers = int(args.workers)
    if args.workers <= 0:
        raise SystemExit("--workers 必须为正整数（常规训练启用 persistent_workers，默认 2）")
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    WORK.mkdir(parents=True, exist_ok=True)
    meta = build_data(rebuild=args.rebuild, smoke=args.smoke)
    train_items, val_items = meta["train"], meta["val"]
    if args.smoke:
        train_items = train_items[:48]
        val_items = val_items[:24]
        args.epochs = 1
        args.batch = min(args.batch, 2)
        args.accum = 1
    model = DualPoseAttrNet(pretrained=True)
    log(f"MODEL convnext_base_dualpose params="
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    model = model.to(ct.DEV)
    if args.dry_run:
        log("DRY-RUN OK")
        return
    sampler = make_sampler(train_items)
    dl = DataLoader(AttrSet(train_items, True), batch_size=args.batch,
                    sampler=sampler, num_workers=args.workers, pin_memory=True,
                    drop_last=True, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm_ep = min(2, max(0, args.epochs - 1))
    if warm_ep > 0:
        warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1,
                                                 total_iters=warm_ep)
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs - warm_ep)
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt, [warm, cos], milestones=[warm_ep])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = best_state = None
    best_ep = 0
    history = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = n = 0
        pending = 0
        opt.zero_grad(set_to_none=True)
        for step, (xa, xb, pose, y) in enumerate(dl):
            xa = xa.to(ct.DEV, non_blocking=True)
            xb = xb.to(ct.DEV, non_blocking=True)
            pose = pose.to(ct.DEV, non_blocking=True)
            y = y.to(ct.DEV, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                h, t, c, g = model(xa, xb, pose)
                mh, mt, mb = y[:, 0] >= 0, y[:, 1] >= 0, y[:, 2] >= 0
                if mh.any():
                    if args.soft_h:
                        tgt = ordinal_soft_h(y[mh, 0])
                        logp = torch.log_softmax(h[mh].float(), 1)
                        lh = -(tgt * logp).sum(1).mean()
                    else:
                        lh = nn.functional.cross_entropy(
                            h[mh], y[mh, 0], reduction="mean", label_smoothing=0.02)
                    prob = torch.softmax(h[mh].float(), 1)
                    dist = torch.arange(4, device=prob.device).float()
                    ordl = (prob * (dist.unsqueeze(0) - y[mh, 0].unsqueeze(1)).abs()).sum(1)
                    lh = lh + 0.3 * ordl.mean()
                else:
                    lh = h.sum() * 0
                lt = nn.functional.cross_entropy(t[mt], y[mt, 1], reduction="none",
                                                 label_smoothing=0.02)
                lt = lt.sum() / mt.sum().clamp(min=1)
                lb = nn.functional.cross_entropy(c[:, :3][mb], y[mb, 2],
                                                 reduction="none",
                                                 label_smoothing=0.02)
                lb = lb.sum() / mb.sum().clamp(min=1)
                fish = nn.functional.binary_cross_entropy_with_logits(
                    c[:, 3], y[:, 3].float(), reduction="none")
                fmask = ((y[:, 4] == 0) & (y[:, 3] >= 0)).float()
                lf = (fish * fmask).sum() / fmask.sum().clamp(min=1)
                lg = nn.functional.binary_cross_entropy_with_logits(
                    g, y[:, 4].float())
                loss = (lh + lt + lb + lf + lg) / args.accum
            scaler.scale(loss).backward()
            pending += 1
            if pending % args.accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                pending = 0
            tot += float(loss.detach()) * args.accum * len(xa)
            n += len(xa)
        if pending:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        sched.step()
        m = evaluate(model, val_items, f"ep{ep}")
        log(f"EPOCH {ep}/{args.epochs} loss={tot / max(n, 1):.4f} "
            f"lr={opt.param_groups[0]['lr']:.2e} elapsed={time.time() - t0:.0f}s")
        history.append({"epoch": ep, "loss": round(tot / max(n, 1), 4),
                        "val": m})
        if best is None or (m["tag_acc"], m["tag_ok"]) > best:
            best = (m["tag_acc"], m["tag_ok"])
            best_ep = ep
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            log(f"  BEST ep{ep} tag_acc={m['tag_acc']:.4f}")
    del dl
    if best_state is None:
        best_state = model.state_dict()
    model.load_state_dict(best_state)
    final = evaluate(model, val_items, "best")

    # v9 对照（只读）
    v9_eval = None
    try:
        from pipeline_v2 import ConvNextAttrNet
        old = ConvNextAttrNet(pretrained=False, h_classes=4)
        old.load_state_dict(torch.load(MODELS / "attr_cnn_v9.pt",
                                       map_location="cpu",
                                       weights_only=False)["model"])
        old = old.to(ct.DEV)

        def eval_v9(items):
            tf = transforms.Compose([transforms.ToTensor(),
                                     transforms.Normalize(*NORM)])
            ph, pt, pb, pf, pg = [], [], [], [], []
            with torch.inference_mode():
                for s in range(0, len(items), 48):
                    xs = []
                    for it in items[s:s + 48]:
                        with Image.open(it["pathA"]) as im:
                            xs.append(tf(letterbox(im.convert("RGB"), SIZE_A)))
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                        h, t, c, g = old(torch.stack(xs).to(ct.DEV))
                    ph.append(torch.softmax(h.float(), 1).cpu().numpy())
                    pt.append(torch.softmax(t.float(), 1).cpu().numpy())
                    pb.append(torch.softmax(c.float()[:, :3], 1).cpu().numpy())
                    pf.append(torch.sigmoid(c.float()[:, 3]).cpu().numpy())
                    pg.append(torch.sigmoid(g.float()).cpu().numpy())
            ph, pt, pb, pf, pg = map(np.concatenate, (ph, pt, pb, pf, pg))
            heads = {k: [0, 0] for k in ("h", "t", "b", "fish", "g")}
            ok = n = 0
            conf = {"h": np.zeros((4, 4), int)}
            for k, it in enumerate(items):
                good = True
                if it["g"] == 1:
                    pred = int(pg[k] >= 0.5)
                    heads["g"][1] += 1
                    heads["g"][0] += int(pred == 1)
                    ok += int(pred == 1)
                    n += 1
                    continue
                hi, ti, bi = int(ph[k].argmax()), int(pt[k].argmax()), int(pb[k].argmax())
                fi = int(pf[k] >= 0.5)
                if it["h"] >= 0:
                    heads["h"][1] += 1
                    heads["h"][0] += int(hi == it["h"])
                    conf["h"][it["h"], hi] += 1
                    good &= hi == it["h"]
                if it["t"] >= 0:
                    heads["t"][1] += 1
                    heads["t"][0] += int(ti == it["t"])
                    good &= ti == it["t"]
                if it["b"] >= 0:
                    heads["b"][1] += 1
                    heads["b"][0] += int(bi == it["b"])
                    good &= bi == it["b"]
                if it["fish"] >= 0:
                    heads["fish"][1] += 1
                    heads["fish"][0] += int(fi == it["fish"])
                    good &= fi == it["fish"]
                if it["g"] >= 0:
                    pred = int(pg[k] >= 0.5)
                    heads["g"][1] += 1
                    heads["g"][0] += int(pred == 0)
                if it["h"] < 0 and it["t"] < 0 and it["b"] < 0 and it["fish"] < 0:
                    continue
                ok += int(good)
                n += 1
            return {"tag_ok": ok, "total": n, "tag_acc": round(ok / max(n, 1), 4),
                    "heads": {k: {"ok": a, "n": b, "acc": round(a / max(b, 1), 4)}
                              for k, (a, b) in heads.items()},
                    "confusion": {k: v.tolist() for k, v in conf.items()}}
        v9_eval = eval_v9(val_items)
        log(f"VAL v9 tag={v9_eval['tag_ok']}/{v9_eval['total']} "
            f"acc={v9_eval['tag_acc']:.4f}")
    except Exception as e:
        v9_eval = {"error": str(e)}

    v10_ref = None
    if args.soft_h:
        try:
            v10_ref = json.loads((WORK / "report_attr_v10.json").read_text(
                encoding="utf-8")).get("final")
        except Exception:
            v10_ref = None
        log(f"V10_REF {json.dumps(v10_ref, ensure_ascii=False)}")

    tag = "attr_cnn_v11" if args.soft_h else "attr_cnn_v10"
    if args.smoke:
        out = WORK / f"{tag}_smoke.pt"
    else:
        out = MODELS / f"{tag}.pt"
    torch.save({"model": best_state, "arch": "convnext_base_dualpose",
                "input": "dual384-256", "pose_dim": POSE_DIM, "h_classes": 4,
                "labels": {"h": H_LABELS, "t": list(ct.T_NAMES),
                           "c": list(ct.C_NAMES)},
                "c_mode": "base3+fish",
                "thresholds": {"conf": 0.5, "margin": 0.05, "g": 0.5, "fish": 0.5},
                "trained_from": "imagenet-official", "best_epoch": best_ep,
                "soft_h": bool(args.soft_h)}, out)
    peak = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2) if torch.cuda.is_available() else 0
    report = {"target": "attr", "weights": str(out),
              "init": "ImageNet official convnext_base x2 + pose MLP",
              "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
              "accum": args.accum, "seed": SEED, "best_epoch": best_ep,
              "best": list(best), "final": final, "v9_same_val": v9_eval,
              "soft_h": bool(args.soft_h), "v10_same_val": v10_ref,
              "data": {"total": meta["total"], "train": len(train_items),
                       "val": len(val_items), "valid_pose": meta.get("valid_pose"),
                       "counts": meta["counts"], "hard_total": meta["hard_total"]},
              "peak_gpu_gb": peak, "history": history,
              "elapsed_min": round((time.time() - t0) / 60, 1),
              "split": str(SPLIT_F)}
    (WORK / f"report_attr_{'v11' if args.soft_h else 'v10'}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log("ATTR_V11_REPORT" if args.soft_h else "ATTR_V10_REPORT", json.dumps(
        {"best_epoch": best_ep, "best": best, "final": final,
         "v9": v9_eval, "v10": v10_ref, "peak": peak,
         "elapsed_min": report["elapsed_min"]}, ensure_ascii=False))
    log("SAVED", out)


if __name__ == "__main__":
    main()
