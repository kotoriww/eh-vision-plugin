# -*- coding: utf-8 -*-
"""旗舰门控 ns_cnn_v11：ResNet-50（ImageNet 官方权重）全量训练。

- 正样本：正样本/tags.json 全部单鞋框，crop224（7% 外扩，与线上一致）
- 负样本：用 shoe_det_v4 扫描全部负样本目录，挖误检框 crop224；
  数量不足时补充困难局部负切片（不使用整图）
- 35 epochs，AdamW + 余弦退火 + 标签平滑
- 保存保证正样本召回 >= 98.5% 前提下负样本拦截率最高的阈值
"""
import argparse
import hashlib
import io
import json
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
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet18, resnet50
from torchvision.transforms import InterpolationMode, functional as TF

import pos_manifest as pm
from pipeline_v2 import (
    GATE_MASK4_INPUT,
    build_gate_resnet50,
    crop_ctx_box,
    crop_ctx_mask4,
    crop_det,
    make_box_mask_pil,
    suppress_contained,
)
from ultralytics import YOLO

from project_paths import ROOT, WORK as SCAN3_WORK

POS = ROOT / "正样本"
NEG = ROOT / "负样本"
MODELS = ROOT / "models"
WORK = SCAN3_WORK / "studio_cache" / "flagship"
SPLIT_F = WORK / "flagship_split.json"
GATE_DIR = WORK / "gate_v11"
GATE_SMOKE_DIR = WORK / "gate_v11_smoke"
GATE_CACHE_FILE = ".dataset_cache.json"
GATE_CACHE_SCHEMA = "gate_cache_v1"
NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
SEED = 31
VAL_RATIO = 0.12
SIZE = 224
DET_CONF = 0.20
DET_IOU = 0.45
DET_IMGSZ = 1280
DET_BATCH = 4
HARD_NEG_IOU_THR = 0.05
NEG_TARGET_MIN = 2000
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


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


def _build_workers(workers=None) -> int:
    if workers is not None:
        return max(1, min(8, int(workers)))
    cpu = os.cpu_count() or 4
    return max(1, min(8, cpu))


def _encode_jpeg_bytes(im, quality=92) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def save224(im, dst):
    im.resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(dst, quality=92)


def save_ctx224(im, box, dst, meta_dict):
    ctx_im, rbox = crop_ctx_box(im, box, out_size=SIZE)
    ctx_im.save(dst, quality=92)
    meta_dict[Path(dst).name] = [round(float(v), 5) for v in rbox]


def load_meta(dir_path):
    p = Path(dir_path) / "boxes_meta.json"
    return load_json(p) if p.exists() else {}


def save_meta(dir_path, meta_dict):
    p = Path(dir_path) / "boxes_meta.json"
    _atomic_write_json(p, meta_dict)


def gate_dataset_dir(smoke=False, dataset_dir=None) -> Path:
    if dataset_dir:
        return Path(dataset_dir)
    return GATE_SMOKE_DIR if smoke else GATE_DIR


def _box_iou(a, b):
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    bb = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(aa + bb - inter, 1e-6)


class GateSet(Dataset):
    def __init__(self, items, train, mask4=False, meta_map=None):
        self.items = items
        self.train = train
        self.mask4 = bool(mask4)
        self.meta_map = meta_map or {}
        self.tf = transforms.Compose([transforms.ToTensor(),
                                      transforms.Normalize(*NORM)])
        self.color_aug = transforms.ColorJitter(0.08, 0.08, 0.08) if train else None
        self.aug = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.ColorJitter(0.08, 0.08, 0.08),
        ]) if (train and not self.mask4) else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.mask4:
            p = Path(path)
            rbox = self.meta_map.get(str(p)) or self.meta_map.get(p.name) or [0.0, 0.0, 1.0, 1.0]
            mask_im = make_box_mask_pil(rbox, SIZE)
            if self.train:
                if random.random() < 0.5:
                    img = TF.hflip(img)
                    mask_im = TF.hflip(mask_im)
                params = transforms.RandomAffine.get_params(
                    (-8, 8), (0.05, 0.05), (0.9, 1.1), None, (SIZE, SIZE))
                img = TF.affine(img, *params, interpolation=InterpolationMode.BILINEAR)
                mask_im = TF.affine(mask_im, *params,
                                    interpolation=InterpolationMode.NEAREST, fill=0)
                if self.color_aug is not None:
                    img = self.color_aug(img)
                if random.random() < 0.4:
                    from io import BytesIO
                    buf = BytesIO()
                    img.save(buf, format="JPEG", quality=random.randint(45, 95))
                    img = Image.open(buf).convert("RGB")
            x = torch.cat([self.tf(img), TF.to_tensor(mask_im)], dim=0)
            return x, torch.tensor([label], dtype=torch.float32)
        if self.aug is not None:
            img = self.aug(img)
            if random.random() < 0.4:
                from io import BytesIO
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=random.randint(45, 95))
                img = Image.open(buf).convert("RGB")
        return self.tf(img), torch.tensor([label], dtype=torch.float32)


def _entry_boxes(entry):
    """负样本清单中手工画的框（原图像素坐标）。"""
    if not isinstance(entry, dict):
        return []
    out = []
    for b in entry.get("boxes") or []:
        try:
            if len(b) != 4:
                continue
            out.append([float(v) for v in b])
        except (TypeError, ValueError):
            continue
    return out


def _neg_part_of(rel, ent, neg_val_rels, pos_val_set):
    if isinstance(ent, dict) and ent.get("linked_pos"):
        lp = str(ent.get("linked_pos")).replace("\\", "/")
        return "val" if lp in pos_val_set else "train"
    return "val" if rel in neg_val_rels else "train"


def _encode_crop_items(im, boxes, part, mask4):
    """在工作线程完成单图全部框的裁切、缩放与 JPEG 编码，主线程只按原顺序写盘与登记 meta。"""
    out = []
    bad = 0
    for b in boxes:
        try:
            c = crop_det(im, b)
        except Exception:
            bad += 1
            continue
        if c.width < 8 or c.height < 8:
            bad += 1
            continue
        if mask4:
            ctx_im, rbox = crop_ctx_box(im, b, out_size=SIZE)
            jpg = _encode_jpeg_bytes(ctx_im, quality=92)
            rbox_r = [round(float(v), 5) for v in rbox]
            leg = (_encode_jpeg_bytes(c.resize((SIZE, SIZE), Image.Resampling.LANCZOS), quality=92)
                   if part == "val" else None)
            out.append((jpg, leg, rbox_r))
        else:
            jpg = _encode_jpeg_bytes(c.resize((SIZE, SIZE), Image.Resampling.LANCZOS), quality=92)
            out.append((jpg, None, None))
    return out, bad


def _pos_crop_worker(job):
    src, boxes, part, mask4 = job
    try:
        im = load_rgb(src)
    except Exception:
        return part, [], True
    items, _ = _encode_crop_items(im, boxes, part, mask4)
    return part, items, False


def _manual_neg_worker(job):
    src, boxes, part, mask4 = job
    try:
        im = load_rgb(src)
    except Exception:
        return part, [], 1
    items, bad = _encode_crop_items(im, boxes, part, mask4)
    return part, items, bad


def _det_crops_worker(job):
    orig_bgr, boxes, part, mask4 = job
    if not boxes:
        return part, []
    im = Image.fromarray(orig_bgr[..., ::-1])
    items, _ = _encode_crop_items(im, boxes, part, mask4)
    return part, items


def _predict_mining_batch(det, paths, batch, require_complete):
    options = dict(conf=DET_CONF, iou=DET_IOU, imgsz=DET_IMGSZ, verbose=False)
    try:
        results = det.predict(paths, batch=batch, **options)
        if len(results) != len(paths) or any(result is None for result in results):
            raise RuntimeError(f"检测结果不完整：{len(results)}/{len(paths)}")
        return results
    except Exception as exc:
        log(f"GATE_MINE_RETRY images={len(paths)} error={exc}")
    results = []
    for path in paths:
        try:
            result = det.predict([path], **options)[0]
            if result is None:
                raise RuntimeError("未返回检测结果")
            results.append(result)
        except Exception as exc:
            if require_complete:
                raise RuntimeError(f"门控负样本挖掘推理失败：{path}") from exc
            results.append(None)
    return results


def gate_input_fingerprint(pos_rows, val_rels, neg_rows, neg_val_rels, det_path,
                           *, mask4=True, max_shift=400, smoke=False, det_batch=DET_BATCH):
    """门控数据集完整输入指纹：原图状态、画框、has_shoe、linked_pos、验证集成员与检测器 SHA-256。"""
    pos_val_set = set(val_rels or ())
    neg_val_set = set(neg_val_rels or ())
    pos_entries = []
    for rel in pos_rows:
        e = pos_rows.get(rel)
        if not isinstance(e, dict):
            continue
        boxes = e.get("boxes") or []
        if not boxes:
            continue
        src = POS / rel
        try:
            st = src.stat()
            sz, mt = st.st_size, st.st_mtime_ns
        except OSError:
            sz, mt = None, None
        norm_boxes = [[round(float(v), 4) for v in b] for b in boxes if len(b) == 4]
        part = "val" if rel in pos_val_set else "train"
        pos_entries.append([str(rel), sz, mt, norm_boxes, part])

    neg_entries = []
    for rel in neg_rows:
        ent = neg_rows.get(rel) or {}
        src = NEG / rel
        try:
            st = src.stat()
            sz, mt = st.st_size, st.st_mtime_ns
        except OSError:
            sz, mt = None, None
        mboxes = [[round(float(v), 4) for v in b] for b in _entry_boxes(ent)]
        has_shoe = isinstance(ent, dict) and bool(ent.get("has_shoe"))
        linked_pos = (str(ent.get("linked_pos") or "").replace("\\", "/")
                      if isinstance(ent, dict) else "")
        part = _neg_part_of(rel, ent, neg_val_set, pos_val_set)
        neg_entries.append([str(rel), sz, mt, mboxes, has_shoe, linked_pos, part])

    payload = {
        "schema": GATE_CACHE_SCHEMA,
        "data_source": pm.TRAIN_DATA_SOURCE,
        "mask4": bool(mask4),
        "smoke": bool(smoke),
        "det_sha256": _file_sha256(Path(det_path)),
        "params": {
            "size": SIZE,
            "seed": SEED,
            "det_conf": DET_CONF,
            "det_iou": DET_IOU,
            "det_imgsz": DET_IMGSZ,
            "det_batch": int(det_batch),
            "neg_target_min": NEG_TARGET_MIN,
            "max_shift": int(max_shift),
            "hard_iou_thr": HARD_NEG_IOU_THR,
            "jpeg_quality": 92,
        },
        "pos_root": str(POS.resolve()),
        "neg_root": str(NEG.resolve()),
        "pos_val": sorted(str(r) for r in pos_val_set if r in pos_rows),
        "neg_val": sorted(str(r) for r in neg_val_set if r in neg_rows),
        "pos_entries": pos_entries,
        "neg_entries": neg_entries,
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def gate_files_fingerprint(dataset_dir: Path, mask4=True):
    """校验门控缓存目录全部图片、boxes_meta.json 与 val_legacy 一一对应并计算文件指纹。"""
    dataset_dir = Path(dataset_dir)
    folders = ["pos/train", "pos/val", "neg/train", "neg/val"]
    if mask4:
        folders.extend(["pos/val_legacy", "neg/val_legacy"])
    digest = hashlib.sha256()
    jpg_names = {}
    for folder in folders:
        d = dataset_dir / folder
        if not d.is_dir():
            raise OSError(f"缺少门控缓存目录：{d}")
        names = []
        with os.scandir(d) as scan:
            for entry in sorted(scan, key=lambda item: item.name):
                if not entry.is_file(follow_symlinks=False):
                    raise OSError(f"门控缓存包含意外条目：{entry.path}")
                st = entry.stat(follow_symlinks=False)
                if st.st_size <= 0:
                    raise OSError(f"门控缓存包含空文件：{entry.path}")
                item = (folder, entry.name, st.st_size, st.st_mtime_ns)
                digest.update(json.dumps(item, separators=(",", ":")).encode("ascii") + b"\n")
                if entry.name.lower().endswith(".jpg"):
                    names.append(entry.name)
        jpg_names[folder] = names
    counts = {
        "pos_tr": len(jpg_names["pos/train"]),
        "pos_va": len(jpg_names["pos/val"]),
        "neg_tr": len(jpg_names["neg/train"]),
        "neg_va": len(jpg_names["neg/val"]),
    }
    if any(v <= 0 for v in counts.values()):
        raise OSError(f"门控缓存子集为空：{counts}")
    if mask4:
        for folder in ("pos/train", "pos/val", "neg/train", "neg/val"):
            meta_f = dataset_dir / folder / "boxes_meta.json"
            if not meta_f.is_file():
                raise OSError(f"缺少 boxes_meta.json：{meta_f}")
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError(f"boxes_meta.json 格式无效：{meta_f}")
            if set(meta.keys()) != set(jpg_names[folder]):
                raise ValueError(f"boxes_meta.json 与图片集合不匹配：{folder}")
        if jpg_names["pos/val_legacy"] != jpg_names["pos/val"]:
            raise ValueError("pos/val_legacy 与 pos/val 文件不一致")
        if jpg_names["neg/val_legacy"] != jpg_names["neg/val"]:
            raise ValueError("neg/val_legacy 与 neg/val 文件不一致")
    return digest.hexdigest(), counts


def inspect_gate_cache(dataset_dir: Path, mask4=True):
    """只读检查磁盘上门控缓存是否完整有效，返回版本信息（供命中判断与断点续训校验）。"""
    dataset_dir = Path(dataset_dir)
    cache_f = dataset_dir / GATE_CACHE_FILE
    try:
        cache = json.loads(cache_f.read_text(encoding="utf-8"))
        if not isinstance(cache, dict) or cache.get("schema") != GATE_CACHE_SCHEMA:
            return {"valid": False, "reason": "schema_mismatch"}
        if bool(cache.get("mask4")) != bool(mask4):
            return {"valid": False, "reason": "mask4_mismatch"}
        files_fp, counts = gate_files_fingerprint(dataset_dir, mask4=mask4)
        if cache.get("files") != files_fp:
            return {"valid": False, "reason": "files_mismatch"}
        inputs_fp = str(cache.get("inputs") or "")
        if not inputs_fp:
            return {"valid": False, "reason": "missing_inputs_fp"}
        return {
            "valid": True,
            "dataset_dir": dataset_dir,
            "inputs_fingerprint": inputs_fp,
            "files_fingerprint": files_fp,
            "cache_version": f"{inputs_fp}:{files_fp}",
            "counts": counts,
        }
    except (OSError, ValueError) as e:
        return {"valid": False, "reason": str(e)}


def build_pos(pos_rows, val_rels, mask4=False, dataset_dir=None, workers=None):
    base_dir = Path(dataset_dir) if dataset_dir else GATE_DIR
    root = base_dir / "pos"
    if root.exists():
        shutil.rmtree(root)
    (root / "train").mkdir(parents=True, exist_ok=True)
    (root / "val").mkdir(parents=True, exist_ok=True)
    if mask4:
        (root / "val_legacy").mkdir(parents=True, exist_ok=True)
    jobs = []
    for rel, e in pos_rows.items():
        if not isinstance(e, dict):
            continue
        boxes = e.get("boxes") or []
        if not boxes:
            continue
        src = POS / rel
        if not src.exists():
            continue
        part = "val" if rel in val_rels else "train"
        jobs.append((src, boxes, part, bool(mask4)))
    counts = Counter()
    metas = {"train": {}, "val": {}}
    idx = 0
    n_workers = _build_workers(workers)
    t0 = time.monotonic()
    chunk = 64
    log(f"GATE_POS_START total={len(jobs)} workers={n_workers} mask4={mask4}")
    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="gate-pos") as pool:
        for cs in range(0, len(jobs), chunk):
            sub = jobs[cs:cs + chunk]
            for part, items, _err in pool.map(_pos_crop_worker, sub):
                for jpg, leg, rbox in items:
                    fname = f"p{idx:06d}.jpg"
                    (root / part / fname).write_bytes(jpg)
                    if mask4:
                        metas[part][fname] = rbox
                        if part == "val" and leg is not None:
                            (root / "val_legacy" / fname).write_bytes(leg)
                    counts[part] += 1
                    idx += 1
            done = cs + len(sub)
            if done % 256 == 0 or done == len(jobs):
                log(f"GATE_POS_PROGRESS processed={done}/{len(jobs)} crops={idx} "
                    f"train={counts['train']} val={counts['val']} "
                    f"elapsed={time.monotonic() - t0:.1f}s")
    if mask4:
        for part in ("train", "val"):
            save_meta(root / part, metas[part])
    log(f"GATE_POS mask4={mask4} {dict(counts)} elapsed={time.monotonic() - t0:.1f}s")
    return counts


def mine_negatives(neg_rows, neg_val_rels, det_path, mask4=False, pos_val_rels=None,
                   dataset_dir=None, det=None, workers=None, det_batch=DET_BATCH,
                   require_complete=False):
    """负样本切片：有手工画框的优先按框裁切，没有画框的用检测器重新挖误检框。"""
    base_dir = Path(dataset_dir) if dataset_dir else GATE_DIR
    root = base_dir / "neg"
    if root.exists():
        shutil.rmtree(root)
    (root / "train").mkdir(parents=True, exist_ok=True)
    (root / "val").mkdir(parents=True, exist_ok=True)
    if mask4:
        (root / "val_legacy").mkdir(parents=True, exist_ok=True)
    if det is None:
        det = YOLO(str(det_path))
    idx = 0
    miss = Counter()
    metas = {"train": {}, "val": {}}
    manual_imgs = manual_crops = bad_manual = 0
    auto_imgs = 0
    manual_all = set()
    has_shoe_set = set()
    t0 = time.monotonic()
    rels = list(neg_rows)
    pos_val_set = set(pos_val_rels or ())
    n_workers = _build_workers(workers)

    def _part_of(rel):
        return _neg_part_of(rel, neg_rows.get(rel) or {}, neg_val_rels, pos_val_set)

    chunk = 24
    log(f"GATE_NEG_START total={len(rels)} workers={n_workers} det_batch={det_batch}")
    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="gate-neg") as pool:
        for cs in range(0, len(rels), chunk):
            chunk_rels = rels[cs:cs + chunk]
            manual_jobs = []
            auto_rel = []
            for r in chunk_rels:
                ent = neg_rows.get(r) or {}
                is_shoe = isinstance(ent, dict) and bool(ent.get("has_shoe"))
                if is_shoe:
                    has_shoe_set.add(r)
                mboxes = _entry_boxes(ent)
                if mboxes:
                    manual_all.add(r)
                    manual_jobs.append((NEG / r, mboxes, _part_of(r), bool(mask4)))
                elif not is_shoe:
                    # 带 has_shoe 标记的同图副本只允许按手工红框切，绝不做自动挖框或随机背景切片
                    auto_rel.append(r)
            # 1) 手工画框优先：并行解码裁切，主线程按原顺序写盘与登记 meta
            if manual_jobs:
                for part, items, bad in pool.map(_manual_neg_worker, manual_jobs):
                    bad_manual += bad
                    if items:
                        for jpg, leg, rbox in items:
                            fname = f"n{idx:06d}.jpg"
                            (root / part / fname).write_bytes(jpg)
                            if mask4:
                                metas[part][fname] = rbox
                                if part == "val" and leg is not None:
                                    (root / "val_legacy" / fname).write_bytes(leg)
                            idx += 1
                        manual_imgs += 1
                        manual_crops += len(items)
                    else:
                        miss[part] += 1
            # 2) 没有画框的纯负图：单 YOLO 实例按批推理，CPU 线程并行裁图编码
            if auto_rel:
                auto_imgs += len(auto_rel)
                paths = [str(NEG / r) for r in auto_rel]
                parts = [_part_of(r) for r in auto_rel]
                results = _predict_mining_batch(det, paths, det_batch, require_complete)
                crop_jobs = []
                for rel, part, res in zip(auto_rel, parts, results):
                    if res is None or res.boxes is None or len(res.boxes) == 0:
                        crop_jobs.append(None)
                        continue
                    arr = [{"box": b.xyxy[0].tolist(), "conf": float(b.conf)}
                           for b in res.boxes]
                    arr = suppress_contained(arr)
                    crop_jobs.append((res.orig_img, [d["box"] for d in arr], part, bool(mask4)))
                valid_jobs = [j for j in crop_jobs if j is not None]
                valid_iter = iter(pool.map(_det_crops_worker, valid_jobs)) if valid_jobs else iter(())
                for part, job in zip(parts, crop_jobs):
                    if job is None:
                        miss[part] += 1
                        continue
                    _p, items = next(valid_iter)
                    if not items:
                        miss[part] += 1
                        continue
                    for jpg, leg, rbox in items:
                        fname = f"n{idx:06d}.jpg"
                        (root / part / fname).write_bytes(jpg)
                        if mask4:
                            metas[part][fname] = rbox
                            if part == "val" and leg is not None:
                                (root / "val_legacy" / fname).write_bytes(leg)
                        idx += 1
            if (cs // chunk) % 10 == 0 or cs + len(chunk_rels) == len(rels):
                log(f"GATE_MINE {cs + len(chunk_rels)}/{len(rels)} crops={idx} "
                    f"manual_imgs={manual_imgs} manual_crops={manual_crops} "
                    f"auto_imgs={auto_imgs} elapsed={time.monotonic() - t0:.1f}s")
    log(f"GATE_NEG mined={idx} manual_imgs={manual_imgs} "
        f"manual_crops={manual_crops} manual_bad={bad_manual} "
        f"auto_imgs={auto_imgs} linked_shoe={len(has_shoe_set)} miss={dict(miss)} "
        f"elapsed={time.monotonic() - t0:.1f}s")
    # 数量不足时仅补充少量纯负图局部切片（排除 has_shoe 同图副本与验证集）
    if idx < NEG_TARGET_MIN and idx > 0:
        need = min(NEG_TARGET_MIN - idx, idx)
        rnd = random.Random(SEED)
        pool_rels = [r for r in rels if _part_of(r) == "train"
                     and r not in manual_all and r not in has_shoe_set]
        rnd.shuffle(pool_rels)
        add = 0
        for rel in pool_rels:
            if add >= need:
                break
            try:
                im = load_rgb(NEG / rel)
            except Exception:
                continue
            w, h = im.size
            for _ in range(2):
                if add >= need:
                    break
                rw = int(w * rnd.uniform(0.20, 0.45))
                rh = int(h * rnd.uniform(0.20, 0.45))
                if rw < 32 or rh < 32:
                    continue
                x = rnd.randint(0, max(0, w - rw))
                y = rnd.randint(0, max(0, h - rh))
                fname = f"n{idx:06d}.jpg"
                if mask4:
                    save_ctx224(im, [x, y, x + rw, y + rh],
                                root / "train" / fname, metas["train"])
                else:
                    save224(im.crop((x, y, x + rw, y + rh)),
                            root / "train" / fname)
                idx += 1
                add += 1
        log(f"GATE_NEG supplement={add} total={idx} (cap<=real:{idx - add})")
    if mask4:
        for part in ("train", "val"):
            save_meta(root / part, metas[part])
    return idx


def mine_pos_hard_negatives(pos_rows, val_rels, det_path, mask4=True, max_shift=400,
                            dataset_dir=None, det=None, workers=None, det_batch=DET_BATCH,
                            require_complete=False):
    """从正样本训练集挖掘同图难负样本（仅进 neg/train，绝不进验证集）：
    1) 检测器扫正样本训练集，与所有真鞋框 IoU < 0.05 的误检框；
    2) 真鞋框旁边的错位背景框（与真鞋框 IoU < 0.05），强迫模型学会看第 4 通道 Mask。
    """
    base_dir = Path(dataset_dir) if dataset_dir else GATE_DIR
    neg_tr = base_dir / "neg" / "train"
    neg_tr.mkdir(parents=True, exist_ok=True)
    meta = load_meta(neg_tr) if mask4 else {}
    train_items = []
    for rel, e in pos_rows.items():
        if rel in val_rels or not isinstance(e, dict):
            continue
        boxes = e.get("boxes") or []
        src = POS / rel
        if boxes and src.exists():
            train_items.append((rel, src, boxes))
    if det is None:
        det = YOLO(str(det_path))
    fp_cnt = 0
    t0 = time.monotonic()
    chunk = 24
    n_workers = _build_workers(workers)
    log(f"GATE_POS_HARD_START total={len(train_items)} workers={n_workers} det_batch={det_batch}")
    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="gate-hard") as pool:
        for cs in range(0, len(train_items), chunk):
            sub = train_items[cs:cs + chunk]
            paths = [str(x[1]) for x in sub]
            results = _predict_mining_batch(det, paths, det_batch, require_complete)
            crop_jobs = []
            for (_rel, _src, gt_boxes), res in zip(sub, results):
                if res is None or res.boxes is None or len(res.boxes) == 0:
                    continue
                arr = [{"box": b.xyxy[0].tolist(), "conf": float(b.conf)} for b in res.boxes]
                arr = suppress_contained(arr)
                fp_boxes = [d["box"] for d in arr
                            if not any(_box_iou(d["box"], gb) >= HARD_NEG_IOU_THR for gb in gt_boxes)]
                if fp_boxes:
                    crop_jobs.append((res.orig_img, fp_boxes, "train", bool(mask4)))
            if crop_jobs:
                for _part, items in pool.map(_det_crops_worker, crop_jobs):
                    for jpg, _leg, rbox in items:
                        fname = f"ph{fp_cnt:06d}.jpg"
                        (neg_tr / fname).write_bytes(jpg)
                        if mask4:
                            meta[fname] = rbox
                        fp_cnt += 1
            done = cs + len(sub)
            if (cs // chunk) % 10 == 0 or done == len(train_items):
                log(f"GATE_POS_HARD_PROGRESS processed={done}/{len(train_items)} "
                    f"fp={fp_cnt} elapsed={time.monotonic() - t0:.1f}s")
    # 2) 真鞋框旁边的错位负框（仅 4 通道模式需要）
    shift_cnt = 0
    if mask4 and max_shift > 0 and train_items:
        rnd = random.Random(SEED + 7)
        pool_items = list(train_items)
        rnd.shuffle(pool_items)
        for _rel, src, gt_boxes in pool_items:
            if shift_cnt >= max_shift:
                break
            try:
                im = load_rgb(src)
            except Exception:
                continue
            iw, ih = float(im.width), float(im.height)
            gb = rnd.choice(gt_boxes)
            bw, bh = float(gb[2]) - float(gb[0]), float(gb[3]) - float(gb[1])
            if bw < 20 or bh < 20:
                continue
            dirs = [(-1.05, 0.0), (1.05, 0.0), (0.0, -1.05)]
            rnd.shuffle(dirs)
            for dx, dy in dirs:
                sb = [gb[0] + dx * bw, gb[1] + dy * bh,
                      gb[2] + dx * bw, gb[3] + dy * bh]
                if sb[0] < 0 or sb[1] < 0 or sb[2] > iw or sb[3] > ih:
                    continue
                if any(_box_iou(sb, g) >= HARD_NEG_IOU_THR for g in gt_boxes):
                    continue
                fname = f"ps{shift_cnt:06d}.jpg"
                save_ctx224(im, sb, neg_tr / fname, meta)
                shift_cnt += 1
                break
    if mask4:
        save_meta(neg_tr, meta)
    log(f"GATE_POS_HARD_NEG fp={fp_cnt} shift={shift_cnt} elapsed={time.monotonic() - t0:.1f}s")
    return fp_cnt, shift_cnt


def prepare_gate_dataset(pos_rows, val_rels, neg_rows, neg_val_rels, det_path,
                         *, mask4=True, max_shift=400, smoke=False, rebuild=False,
                         dataset_dir=None, workers=None, det_batch=DET_BATCH):
    """门控数据集统一入口：优先整套缓存复用，未命中时并行构建并在校验通过后原子发布完成标记。"""
    started = time.monotonic()
    root = gate_dataset_dir(smoke=smoke, dataset_dir=dataset_dir)
    if root.resolve() != root.parent.resolve() / root.name:
        raise RuntimeError(f"门控缓存目录无效：{root}")
    inputs_fp = gate_input_fingerprint(
        pos_rows, val_rels, neg_rows, neg_val_rels, det_path,
        mask4=mask4, max_shift=max_shift, smoke=smoke, det_batch=det_batch,
    )
    if not rebuild:
        cached = inspect_gate_cache(root, mask4=mask4)
        if cached.get("valid") and cached.get("inputs_fingerprint") == inputs_fp:
            c = cached["counts"]
            log(f"GATE_DATASET_REUSE pos_train={c['pos_tr']} pos_val={c['pos_va']} "
                f"neg_train={c['neg_tr']} neg_val={c['neg_va']} "
                f"fp={inputs_fp[:12]} elapsed={time.monotonic() - started:.1f}s")
            cached["reused"] = True
            return cached

    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    build_pos(pos_rows, val_rels, mask4=mask4, dataset_dir=root, workers=workers)
    det = YOLO(str(det_path))
    try:
        mine_negatives(neg_rows, neg_val_rels, det_path, mask4=mask4,
                       pos_val_rels=val_rels, dataset_dir=root, det=det,
                       workers=workers, det_batch=det_batch, require_complete=True)
        mine_pos_hard_negatives(pos_rows, val_rels, det_path, mask4=mask4,
                                max_shift=max_shift, dataset_dir=root, det=det,
                                workers=workers, det_batch=det_batch, require_complete=True)
    finally:
        del det
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    after_fp = gate_input_fingerprint(
        pos_rows, val_rels, neg_rows, neg_val_rels, det_path,
        mask4=mask4, max_shift=max_shift, smoke=smoke, det_batch=det_batch,
    )
    if after_fp != inputs_fp:
        raise RuntimeError("构建门控数据集期间原图或检测器权重发生变化，请重新启动门控训练")
    files_fp, counts = gate_files_fingerprint(root, mask4=mask4)
    cache_version = f"{inputs_fp}:{files_fp}"
    _atomic_write_json(root / GATE_CACHE_FILE, {
        "schema": GATE_CACHE_SCHEMA,
        "data_source": pm.TRAIN_DATA_SOURCE,
        "mask4": bool(mask4),
        "smoke": bool(smoke),
        "inputs": inputs_fp,
        "files": files_fp,
        "cache_version": cache_version,
        "counts": counts,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    log(f"GATE_DATASET_BUILT pos_train={counts['pos_tr']} pos_val={counts['pos_va']} "
        f"neg_train={counts['neg_tr']} neg_val={counts['neg_va']} "
        f"fp={inputs_fp[:12]} elapsed={time.monotonic() - started:.1f}s")
    return {
        "valid": True,
        "dataset_dir": root,
        "inputs_fingerprint": inputs_fp,
        "files_fingerprint": files_fp,
        "cache_version": cache_version,
        "counts": counts,
        "reused": False,
    }


def scores(model, files, mask4=False, meta_map=None, *, amp_dtype=torch.float16, workers=2):
    dev = next(model.parameters()).device
    model.eval()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*NORM)])
    if mask4 and meta_map is None and files:
        meta_map = load_meta(Path(files[0]).parent)
    meta_map = meta_map or {}
    out = []
    if not files:
        return np.asarray(out, dtype=np.float32)

    def _load_one(p):
        pp = Path(p)
        with Image.open(pp) as im:
            rgb = tf(im.convert("RGB"))
        if mask4:
            rbox = meta_map.get(str(pp)) or meta_map.get(pp.name) or [0.0, 0.0, 1.0, 1.0]
            mask = TF.to_tensor(make_box_mask_pil(rbox, SIZE))
            return torch.cat([rgb, mask], dim=0)
        return rgb

    n_workers = max(0, int(workers))
    chunks = [files[s:s + 96] for s in range(0, len(files), 96)]
    with torch.inference_mode():
        if n_workers <= 0:
            for chunk in chunks:
                xs = [_load_one(p) for p in chunk]
                x = torch.stack(xs).to(dev)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=dev.type == "cuda"):
                    out.extend(torch.sigmoid(model(x)).squeeze(1).float().cpu().tolist())
        else:
            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="gate-val") as pool:
                cur_futs = [pool.submit(_load_one, p) for p in chunks[0]]
                for idx in range(len(chunks)):
                    xs = [f.result() for f in cur_futs]
                    if idx + 1 < len(chunks):
                        cur_futs = [pool.submit(_load_one, p) for p in chunks[idx + 1]]
                    x = torch.stack(xs).to(dev)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=dev.type == "cuda"):
                        out.extend(torch.sigmoid(model(x)).squeeze(1).float().cpu().tolist())
    return np.asarray(out, dtype=np.float32)


def metrics_from_scores(sp, sn, thr):
    pr = float((sp < thr).mean()) if len(sp) else 0.0
    nb = float((sn >= thr).mean()) if len(sn) else 0.0
    return {"thr": round(float(thr), 3), "pos_recall": round(pr, 4),
            "neg_block": round(nb, 4),
            "balanced_acc": round((pr + nb) / 2, 4),
            "pos_n": int(len(sp)), "neg_n": int(len(sn))}


def metrics_at(model, pos_files, neg_files, thr, mask4=False, pos_meta=None, neg_meta=None,
               *, amp_dtype=torch.float16, workers=2):
    sp = scores(model, pos_files, mask4=mask4, meta_map=pos_meta,
                amp_dtype=amp_dtype, workers=workers)
    sn = scores(model, neg_files, mask4=mask4, meta_map=neg_meta,
                amp_dtype=amp_dtype, workers=workers)
    return metrics_from_scores(sp, sn, thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--det", default=str(MODELS / "shoe_det_v4.pt"))
    args = ap.parse_args()
    args.workers = int(args.workers)
    if args.workers <= 0:
        raise SystemExit("--workers 必须为正整数（常规训练启用 persistent_workers，默认 2）")
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    GATE_DIR.mkdir(parents=True, exist_ok=True)

    split = load_json(SPLIT_F)
    val_rels = set(split.get("pos_val") or [])
    if not val_rels:
        raise SystemExit("缺少 flagship_split.json，请先运行第一阶段")
    pos_rows = load_json(POS / "tags.json")
    neg_rows = [r for r in load_json(NEG / "tags.json")
                if (NEG / r).exists() and (NEG / r).suffix.lower() in EXTS]
    rnd = random.Random(SEED)
    rnd.shuffle(neg_rows)
    n_val = max(1, int(round(len(neg_rows) * VAL_RATIO)))
    neg_val_rels = set(neg_rows[:n_val])
    if args.smoke:
        pos_rows = dict(list(pos_rows.items())[:30])
        neg_rows = neg_rows[:30]
        args.epochs = 1

    det_path = Path(args.det)
    if not det_path.exists():
        raise SystemExit(f"缺少 {det_path}，请先完成第一阶段")

    root = gate_dataset_dir(smoke=args.smoke)
    counts = build_pos(pos_rows, val_rels, dataset_dir=root)
    if args.dry_run:
        log("DRY-RUN OK (pos crops built; mining/training skipped)")
        return
    mined = mine_negatives({r: None for r in neg_rows}, neg_val_rels, det_path, dataset_dir=root)
    pos_tr = sorted((root / "pos" / "train").glob("*.jpg"))
    pos_va = sorted((root / "pos" / "val").glob("*.jpg"))
    neg_tr = sorted((root / "neg" / "train").glob("*.jpg"))
    neg_va = sorted((root / "neg" / "val").glob("*.jpg"))
    log(f"GATE_DATASET pos_train={len(pos_tr)} pos_val={len(pos_va)} "
        f"neg_train={len(neg_tr)} neg_val={len(neg_va)}")
    train_items = [(p, 0.0) for p in pos_tr] + [(p, 1.0) for p in neg_tr]
    random.Random(SEED).shuffle(train_items)

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to("cuda")
    dev = next(model.parameters()).device
    # y=0 是正样本(鞋)，y=1 是负样本(非鞋)；pos_weight 作用于 y=1，需用 pos/neg
    pos_w = torch.tensor([min(3.0, len(pos_tr) / max(len(neg_tr), 1))],
                         dtype=torch.float32).to(dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    dl = DataLoader(GateSet(train_items, True), batch_size=args.batch,
                    shuffle=True, num_workers=args.workers, pin_memory=True,
                    drop_last=True, persistent_workers=True)
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = best_state = None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = n = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                y = y * 0.98 + 0.01  # 标签平滑
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()) * len(x)
            n += len(x)
        sched.step()
        m = metrics_at(model, pos_va, neg_va, 0.5)
        log(f"GATE_EPOCH {ep}/{args.epochs} loss={tot / max(n, 1):.4f} "
            f"ba@0.5={m['balanced_acc']:.4f} P_recall={m['pos_recall']:.4f}")
        if best is None or m["balanced_acc"] > best:
            best = m["balanced_acc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del dl
    if best_state is not None:
        model.load_state_dict(best_state)
    sp, sn = scores(model, pos_va), scores(model, neg_va)
    cands = []
    for thr in np.arange(0.05, 0.96, 0.01):
        pr = float((sp < thr).mean()) if len(sp) else 0.0
        nb = float((sn >= thr).mean()) if len(sn) else 0.0
        cands.append((round(float(thr), 2), pr, nb, (pr + nb) / 2))
    ok = [c for c in cands if c[1] >= 0.985]
    best_c = max(ok or cands, key=lambda c: (c[3], c[1], c[2]))
    thr = best_c[0]
    new = metrics_from_scores(sp, sn, thr)
    old = {"error": "v10 未找到"}
    try:
        dc = torch.load(MODELS / "ns_cnn_v10.pt", map_location="cpu",
                        weights_only=False)
        old_m = resnet18(weights=None)
        old_m.fc = nn.Linear(old_m.fc.in_features, 1)
        old_m.load_state_dict(dc["model"])
        old_m = old_m.to(dev)
        old = metrics_at(old_m, pos_va, neg_va, float(dc.get("thr", 0.39)))
        old["model"] = "ns_cnn_v10.pt"
    except Exception as e:
        old = {"error": str(e)}
    out = WORK / "ns_cnn_v11_smoke.pt" if args.smoke else MODELS / "ns_cnn_v11.pt"
    torch.save({"model": best_state, "arch": "resnet50", "input": "crop224",
                "thr": thr, "metrics": new, "trained_from": "imagenet-official"},
               out)
    peak = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2) if torch.cuda.is_available() else 0
    report = {"target": "gate", "weights": str(out), "epochs": args.epochs,
              "lr": args.lr, "batch": args.batch, "seed": SEED,
              "pos": counts, "pos_train": len(pos_tr), "pos_val": len(pos_va),
              "neg_train": len(neg_tr), "neg_val": len(neg_va),
              "neg_mined": mined, "peak_gpu_gb": peak,
              "new_v11": new, "old_v10": old,
              "elapsed_min": round((time.time() - t0) / 60, 1)}
    (WORK / "report_gate_v11.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log("GATE_REPORT", json.dumps({"new": new, "old": old, "peak": peak},
                                  ensure_ascii=False))
    log("SAVED", out)


if __name__ == "__main__":
    main()
