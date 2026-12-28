# -*- coding: utf-8 -*-
"""旗舰门控 ns_cnn_v11：ResNet-50（ImageNet 官方权重）全量训练。

- 正样本：正样本/tags.json 全部单鞋框，crop224（7% 外扩，与线上一致）
- 负样本：用 shoe_det_v4 扫描全部负样本目录，挖误检框 crop224；
  数量不足时补充困难局部负切片（不使用整图）
- 35 epochs，AdamW + 余弦退火 + 标签平滑
- 保存保证正样本召回 >= 98.5% 前提下负样本拦截率最高的阈值
"""
import argparse
import json
import random
import shutil
import time
from collections import Counter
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
NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
SEED = 31
VAL_RATIO = 0.12
SIZE = 224
DET_CONF = 0.20
DET_IOU = 0.45
DET_IMGSZ = 1280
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
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta_dict, ensure_ascii=False), encoding="utf-8")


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


def build_pos(pos_rows, val_rels, mask4=False):
    root = GATE_DIR / "pos"
    if root.exists():
        shutil.rmtree(root)
    counts = Counter()
    metas = {"train": {}, "val": {}}
    idx = 0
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
        try:
            im = load_rgb(src)
        except Exception:
            continue
        for b in boxes:
            try:
                c = crop_det(im, b)
            except Exception:
                continue
            if c.width < 8 or c.height < 8:
                continue
            (root / part).mkdir(parents=True, exist_ok=True)
            fname = f"p{idx:06d}.jpg"
            if mask4:
                save_ctx224(im, b, root / part / fname, metas[part])
                if part == "val":
                    (root / "val_legacy").mkdir(parents=True, exist_ok=True)
                    save224(c, root / "val_legacy" / fname)
            else:
                save224(c, root / part / fname)
            counts[part] += 1
            idx += 1
    if mask4:
        for part in ("train", "val"):
            save_meta(root / part, metas[part])
    log(f"GATE_POS mask4={mask4} {dict(counts)}")
    return counts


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


def mine_negatives(neg_rows, neg_val_rels, det_path, mask4=False, pos_val_rels=None):
    """负样本切片：有手工画框的优先按框裁切，没有画框的用检测器重新挖误检框。"""
    root = GATE_DIR / "neg"
    if root.exists():
        shutil.rmtree(root)
    (root / "train").mkdir(parents=True, exist_ok=True)
    (root / "val").mkdir(parents=True, exist_ok=True)
    if mask4:
        (root / "val_legacy").mkdir(parents=True, exist_ok=True)
    det = YOLO(str(det_path))
    idx = 0
    miss = Counter()
    metas = {"train": {}, "val": {}}
    manual_imgs = manual_crops = bad_manual = 0
    auto_imgs = 0
    manual_all = set()
    has_shoe_set = set()
    t0 = time.time()
    rels = list(neg_rows)
    pos_val_set = set(pos_val_rels or ())

    def _part_of(rel):
        ent = neg_rows.get(rel) or {}
        if isinstance(ent, dict) and ent.get("linked_pos"):
            lp = str(ent.get("linked_pos")).replace("\\", "/")
            return "val" if lp in pos_val_set else "train"
        return "val" if rel in neg_val_rels else "train"

    chunk = 24
    for cs in range(0, len(rels), chunk):
        chunk_rels = rels[cs:cs + chunk]
        manual_rel = []
        auto_rel = []
        for r in chunk_rels:
            ent = neg_rows.get(r) or {}
            is_shoe = isinstance(ent, dict) and bool(ent.get("has_shoe"))
            if is_shoe:
                has_shoe_set.add(r)
            if _entry_boxes(ent):
                manual_all.add(r)
                manual_rel.append(r)
            elif not is_shoe:
                # 带 has_shoe 标记的同图副本只允许按手工红框切，绝不做自动挖框或随机背景切片
                auto_rel.append(r)
        # 1) 手工画框优先：直接按用户框裁负切片
        for rel in manual_rel:
            part = _part_of(rel)
            try:
                img = load_rgb(NEG / rel)
            except Exception:
                bad_manual += 1
                continue
            got = 0
            for b in _entry_boxes(neg_rows.get(rel) or {}):
                try:
                    c = crop_det(img, b)
                except Exception:
                    bad_manual += 1
                    continue
                if c.width < 8 or c.height < 8:
                    bad_manual += 1
                    continue
                fname = f"n{idx:06d}.jpg"
                if mask4:
                    save_ctx224(img, b, root / part / fname, metas[part])
                    if part == "val":
                        save224(c, root / "val_legacy" / fname)
                else:
                    save224(c, root / part / fname)
                idx += 1
                got += 1
            if got:
                manual_imgs += 1
                manual_crops += got
            else:
                miss[part] += 1
        # 2) 没有画框的纯负图：沿用检测器误检挖掘
        if auto_rel:
            auto_imgs += len(auto_rel)
            paths = [str(NEG / r) for r in auto_rel]
            parts = [_part_of(r) for r in auto_rel]
            try:
                results = det.predict(paths, conf=DET_CONF, iou=DET_IOU,
                                      imgsz=DET_IMGSZ, batch=4, verbose=False)
            except Exception as e:
                log(f"GATE_MINE_RETRY {cs} {e}")
                results = []
                for p in paths:
                    try:
                        results.append(det.predict([p], conf=DET_CONF, iou=DET_IOU,
                                                   imgsz=DET_IMGSZ, verbose=False)[0])
                    except Exception:
                        results.append(None)
            for rel, part, res in zip(auto_rel, parts, results):
                if res is None:
                    miss[part] += 1
                    continue
                boxes = res.boxes
                if boxes is None or len(boxes) == 0:
                    miss[part] += 1
                    continue
                arr = [{"box": b.xyxy[0].tolist(), "conf": float(b.conf)}
                       for b in boxes]
                arr = suppress_contained(arr)
                img = Image.fromarray(res.orig_img[..., ::-1])
                for d in arr:
                    try:
                        c = crop_det(img, d["box"])
                    except Exception:
                        continue
                    if c.width < 8 or c.height < 8:
                        continue
                    fname = f"n{idx:06d}.jpg"
                    if mask4:
                        save_ctx224(img, d["box"], root / part / fname, metas[part])
                        if part == "val":
                            save224(c, root / "val_legacy" / fname)
                    else:
                        save224(c, root / part / fname)
                    idx += 1
        if (cs // chunk) % 20 == 0:
            log(f"GATE_MINE {cs + len(chunk_rels)}/{len(rels)} crops={idx} "
                f"manual_imgs={manual_imgs} manual_crops={manual_crops} "
                f"auto_imgs={auto_imgs} {time.time() - t0:.0f}s")
    log(f"GATE_NEG mined={idx} manual_imgs={manual_imgs} "
        f"manual_crops={manual_crops} manual_bad={bad_manual} "
        f"auto_imgs={auto_imgs} linked_shoe={len(has_shoe_set)} miss={dict(miss)} "
        f"elapsed={(time.time() - t0) / 60:.1f}min")
    # 数量不足时仅补充少量纯负图局部切片（排除 has_shoe 同图副本与验证集）
    if idx < NEG_TARGET_MIN and idx > 0:
        need = min(NEG_TARGET_MIN - idx, idx)
        rnd = random.Random(SEED)
        pool = [r for r in rels if _part_of(r) == "train"
                and r not in manual_all and r not in has_shoe_set]
        rnd.shuffle(pool)
        add = 0
        for rel in pool:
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


def mine_pos_hard_negatives(pos_rows, val_rels, det_path, mask4=True, max_shift=400):
    """从正样本训练集挖掘同图难负样本（仅进 neg/train，绝不进验证集）：
    1) 检测器扫正样本训练集，与所有真鞋框 IoU < 0.05 的误检框；
    2) 真鞋框旁边的错位背景框（与真鞋框 IoU < 0.05），强迫模型学会看第 4 通道 Mask。
    """
    neg_tr = GATE_DIR / "neg" / "train"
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
    det = YOLO(str(det_path))
    fp_cnt = 0
    t0 = time.time()
    chunk = 24
    for cs in range(0, len(train_items), chunk):
        sub = train_items[cs:cs + chunk]
        paths = [str(x[1]) for x in sub]
        try:
            results = det.predict(paths, conf=DET_CONF, iou=DET_IOU,
                                  imgsz=DET_IMGSZ, batch=4, verbose=False)
        except Exception:
            results = []
            for p in paths:
                try:
                    results.append(det.predict([p], conf=DET_CONF, iou=DET_IOU,
                                               imgsz=DET_IMGSZ, verbose=False)[0])
                except Exception:
                    results.append(None)
        for (_rel, _src, gt_boxes), res in zip(sub, results):
            if res is None or res.boxes is None or len(res.boxes) == 0:
                continue
            arr = [{"box": b.xyxy[0].tolist(), "conf": float(b.conf)} for b in res.boxes]
            arr = suppress_contained(arr)
            img = None
            for d in arr:
                pb = d["box"]
                if any(_box_iou(pb, gb) >= 0.05 for gb in gt_boxes):
                    continue
                if img is None:
                    img = Image.fromarray(res.orig_img[..., ::-1])
                c = crop_det(img, pb)
                if c.width < 8 or c.height < 8:
                    continue
                fname = f"ph{fp_cnt:06d}.jpg"
                if mask4:
                    save_ctx224(img, pb, neg_tr / fname, meta)
                else:
                    save224(c, neg_tr / fname)
                fp_cnt += 1
    # 2) 真鞋框旁边的错位负框（仅 4 通道模式需要）
    shift_cnt = 0
    if mask4 and max_shift > 0 and train_items:
        rnd = random.Random(SEED + 7)
        pool = list(train_items)
        rnd.shuffle(pool)
        for _rel, src, gt_boxes in pool:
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
                if any(_box_iou(sb, g) >= 0.05 for g in gt_boxes):
                    continue
                fname = f"ps{shift_cnt:06d}.jpg"
                save_ctx224(im, sb, neg_tr / fname, meta)
                shift_cnt += 1
                break
    if mask4:
        save_meta(neg_tr, meta)
    log(f"GATE_POS_HARD_NEG fp={fp_cnt} shift={shift_cnt} elapsed={(time.time() - t0) / 60:.1f}min")
    return fp_cnt, shift_cnt


def scores(model, files, mask4=False, meta_map=None, *, amp_dtype=torch.float16):
    dev = next(model.parameters()).device
    model.eval()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*NORM)])
    if mask4 and meta_map is None and files:
        meta_map = load_meta(Path(files[0]).parent)
    meta_map = meta_map or {}
    out = []
    with torch.inference_mode():
        for s in range(0, len(files), 96):
            xs = []
            for p in files[s:s + 96]:
                pp = Path(p)
                with Image.open(pp) as im:
                    rgb = tf(im.convert("RGB"))
                if mask4:
                    rbox = meta_map.get(str(pp)) or meta_map.get(pp.name) or [0.0, 0.0, 1.0, 1.0]
                    mask = TF.to_tensor(make_box_mask_pil(rbox, SIZE))
                    xs.append(torch.cat([rgb, mask], dim=0))
                else:
                    xs.append(rgb)
            x = torch.stack(xs).to(dev)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=dev.type == "cuda"):
                out.extend(torch.sigmoid(model(x)).squeeze(1).float().cpu().tolist())
    return np.asarray(out, dtype=np.float32)


def metrics_at(model, pos_files, neg_files, thr, mask4=False, pos_meta=None, neg_meta=None,
               *, amp_dtype=torch.float16):
    sp = scores(model, pos_files, mask4=mask4, meta_map=pos_meta, amp_dtype=amp_dtype)
    sn = scores(model, neg_files, mask4=mask4, meta_map=neg_meta, amp_dtype=amp_dtype)
    pr = float((sp < thr).mean()) if len(sp) else 0.0
    nb = float((sn >= thr).mean()) if len(sn) else 0.0
    return {"thr": round(float(thr), 3), "pos_recall": round(pr, 4),
            "neg_block": round(nb, 4),
            "balanced_acc": round((pr + nb) / 2, 4),
            "pos_n": int(len(sp)), "neg_n": int(len(sn))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--det", default=str(MODELS / "shoe_det_v4.pt"))
    args = ap.parse_args()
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

    counts = build_pos(pos_rows, val_rels)
    if args.dry_run:
        log("DRY-RUN OK (pos crops built; mining/training skipped)")
        return
    mined = mine_negatives({r: None for r in neg_rows}, neg_val_rels, det_path)

    root = GATE_DIR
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
                    drop_last=True)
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
    new = metrics_at(model, pos_va, neg_va, thr)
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
