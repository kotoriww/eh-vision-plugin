# -*- coding: utf-8 -*-
"""旗舰检测器 shoe_det_v4：YOLO11l 从官方 COCO 权重全量训练。

- 正样本：正样本/tags.json 全部精标图（按原图 88/12 划分，split 与下游共用）
- det_hard_example：训练集 2 倍重采样
- 负样本：约 22% 背景图
- imgsz=1280, batch=2 + nbs=8（等效 batch8 梯度累积）, AMP, 100 epochs,
  close_mosaic=15，保存最优到 models/shoe_det_v4.pt
"""
import argparse
import gc
import json
import random
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(r"H:\EH视觉识别插件")
SCAN3 = Path(__file__).resolve().parent
POS = ROOT / "正样本"
NEG = ROOT / "负样本"
MODELS = ROOT / "models"
WORK = SCAN3 / "studio_cache" / "flagship"
DET_DS = WORK / "det"
SPLIT_F = WORK / "flagship_split.json"
SEED = 31
VAL_RATIO = 0.12
NEG_RATIO = 0.22
MAX_SIDE = 1920
JPEG_Q = 95
YOLO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def log(*args, **kwargs):
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--nbs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--resume", action="store_true", help="从 last.pt 断点续训")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="仅 1 轮并限制数据量，用于接口自检")
    args = ap.parse_args()
    torch.set_num_threads(4)
    random.seed(SEED)
    WORK.mkdir(parents=True, exist_ok=True)

    pos = load_json(POS / "tags.json")
    neg = load_json(NEG / "tags.json")
    pos_rows = []
    for rel, e in pos.items():
        if not isinstance(e, dict):
            continue
        boxes = e.get("boxes") or []
        if not boxes:
            continue
        p = POS / rel
        if not p.exists():
            continue
        pos_rows.append({"rel": rel, "path": str(p), "boxes": boxes,
                         "det_hard": bool(e.get("det_hard_example"))})
    neg_rows = []
    for rel in neg:
        p = NEG / rel
        if p.exists() and p.suffix.lower() in YOLO_EXTS:
            neg_rows.append({"rel": rel, "path": str(p)})
    log(f"POS_IMAGES={len(pos_rows)} POS_BOXES={sum(len(x['boxes']) for x in pos_rows)} "
        f"NEG_IMAGES={len(neg_rows)} DET_HARD={sum(1 for x in pos_rows if x['det_hard'])}")

    # 固定按原图划分 88/12（所有阶段共用）
    if SPLIT_F.exists() and not args.rebuild:
        split = load_json(SPLIT_F)
        val_rels = set(split.get("pos_val") or [])
    else:
        rels = sorted({x["rel"] for x in pos_rows})
        rnd = random.Random(SEED)
        rnd.shuffle(rels)
        n_val = max(1, int(round(len(rels) * VAL_RATIO)))
        val_rels = set(rels[:n_val])
        split = {"seed": SEED, "val_ratio": VAL_RATIO, "pos_val": sorted(val_rels),
                 "pos_total": len(rels), "neg_total": len(neg_rows)}
        SPLIT_F.write_text(json.dumps(split, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    log(f"SPLIT pos_val={len(val_rels)} / {len(pos_rows)}")
    if args.smoke:
        pos_rows = pos_rows[:24]
        neg_rows = neg_rows[:12]

    # 重新构建 YOLO 数据集
    if DET_DS.exists():
        shutil.rmtree(DET_DS)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (DET_DS / sub).mkdir(parents=True, exist_ok=True)

    def yolo_lines(boxes, w, h):
        out = []
        for b in boxes:
            try:
                x1, y1, x2, y2 = [float(v) for v in b]
            except Exception:
                continue
            x1, x2 = sorted((max(0.0, min(x1, w)), max(0.0, min(x2, w))))
            y1, y2 = sorted((max(0.0, min(y1, h)), max(0.0, min(y2, h))))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            out.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                       f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        return out

    from PIL import Image, ImageOps

    def load_resized(src, with_dims=False):
        """EXIF 转正 + RGB + 最长边限制。

        JPEG 先用 draft 在解码阶段降采样以节省内存；标签归一化始终使用
        EXIF 转正后的原始显示尺寸（draft/缩放不改变归一化坐标）。
        """
        with Image.open(src) as im0:
            ow, oh = im0.size
            orient = im0.getexif().get(274, 1)
            im0.draft("RGB", (MAX_SIDE, MAX_SIDE))
            im = ImageOps.exif_transpose(im0).convert("RGB")
            w, h = im.size
            if max(w, h) > MAX_SIDE:
                s = MAX_SIDE / max(w, h)
                im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))),
                               Image.Resampling.LANCZOS)
            aw, ah = (oh, ow) if orient in (5, 6, 7, 8) else (ow, oh)
            return (im, aw, ah) if with_dims else im

    def save_jpeg(im, dst):
        for _ in range(2):
            try:
                im.save(dst, format="JPEG", quality=JPEG_Q, subsampling=0)
                return None
            except Exception as ex:
                err = f"{type(ex).__name__}: {ex}"
        return err

    idx = hard_dup = 0
    failed = []
    for row in pos_rows:
        part = "val" if row["rel"] in val_rels else "train"
        im = lines = err = None
        for _ in range(2):
            try:
                im, aw, ah = load_resized(row["path"], with_dims=True)
                lines = yolo_lines(row["boxes"], aw, ah)
                break
            except Exception as ex:
                im = None
                err = f"{type(ex).__name__}: {ex}"
        if im is None or not lines:
            failed.append((row["rel"], err or "empty_labels"))
            continue
        dup = 2 if (part == "train" and row["det_hard"] and not args.smoke) else 1
        for k in range(dup):
            stem = f"p{idx:06d}"
            serr = save_jpeg(im, DET_DS / "images" / part / f"{stem}.jpg")
            if serr:
                failed.append((row["rel"], "save:" + serr))
                break
            (DET_DS / "labels" / part / f"{stem}.txt").write_text(
                "".join(lines), encoding="utf-8")
            idx += 1
            hard_dup += int(k > 0)
        if idx and idx % 400 < dup:
            log(f"  pos built {idx} ...")
        if idx % 200 == 0:
            gc.collect()
    pos_cnt = idx
    expected_pos = sum(1 if (args.smoke or x["rel"] in val_rels or not x["det_hard"])
                       else 2 for x in pos_rows)
    if failed or pos_cnt != expected_pos:
        for rel, why in failed[:20]:
            log(f"  POS_FAIL {rel} :: {why}")
        raise RuntimeError(f"正样本构建不完整: built={pos_cnt} expected={expected_pos} "
                           f"failed={len(failed)}")

    # 负样本：先按 88/12 划分，训练集按 22% 目标比例抽取
    rnd = random.Random(SEED)
    negs = list(neg_rows)
    rnd.shuffle(negs)
    n_neg_val = max(1, int(round(len(negs) * VAL_RATIO)))
    neg_val = negs[:n_neg_val]
    neg_train_pool = negs[n_neg_val:]
    target_neg = int(round(pos_cnt * NEG_RATIO / (1.0 - NEG_RATIO)))
    if args.smoke:
        target_neg = min(6, len(neg_train_pool))
    neg_train = neg_train_pool[:min(target_neg, len(neg_train_pool))]
    nidx = 0
    neg_failed = 0
    for row, part in ([(x, "train") for x in neg_train] +
                      [(x, "val") for x in neg_val]):
        stem = f"n{nidx:06d}"
        try:
            im = load_resized(row["path"])
        except Exception as ex:
            neg_failed += 1
            log(f"  NEG_FAIL {row['rel']} :: {type(ex).__name__}: {ex}")
            continue
        serr = save_jpeg(im, DET_DS / "images" / part / f"{stem}.jpg")
        if serr:
            neg_failed += 1
            log(f"  NEG_FAIL {row['rel']} :: save:{serr}")
            continue
        (DET_DS / "labels" / part / f"{stem}.txt").write_text("", encoding="utf-8")
        nidx += 1
    log(f"DET_DATASET pos_train_images={pos_cnt - sum(1 for x in pos_rows if x['rel'] in val_rels)} "
        f"hard_dup={hard_dup} neg_train={len(neg_train)} neg_val={len(neg_val)} "
        f"neg_failed={neg_failed} "
        f"neg_ratio={len(neg_train) / max(pos_cnt + len(neg_train), 1):.3f}")

    (DET_DS / "data.yaml").write_text(
        f"path: {DET_DS.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"nc: 1\nnames: ['shoe']\n", encoding="utf-8")
    report_base = {"split": str(SPLIT_F), "pos_images": len(pos_rows),
                   "pos_boxes": sum(len(x["boxes"]) for x in pos_rows),
                   "neg_images": len(neg_rows), "pos_train_images": pos_cnt,
                   "hard_resampled": hard_dup, "neg_train": len(neg_train),
                   "neg_val": len(neg_val), "epochs": args.epochs,
                   "batch": args.batch, "nbs": args.nbs, "imgsz": args.imgsz,
                   "seed": SEED}
    if args.dry_run:
        log("DRY-RUN OK", json.dumps(report_base, ensure_ascii=False))
        return

    # 训练
    t0 = time.time()
    last_ckpt = WORK / "det_runs" / "shoe_det_v4" / "weights" / "last.pt"
    resumed = False
    if args.resume and not args.smoke and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        done_ep = int(ck.get("epoch", -1)) + 1
        if done_ep < args.epochs:
            log(f"RESUME_FROM {last_ckpt} done_epoch={done_ep}")
            model = YOLO(str(last_ckpt))
            model.train(resume=True)
            resumed = True
        else:
            log(f"RESUME_SKIP already finished done_epoch={done_ep}")
    if not resumed:
        model = YOLO(str(MODELS / "yolo11l.pt"))
        epochs = 1 if args.smoke else args.epochs
        model.train(
            data=str(DET_DS / "data.yaml"), epochs=epochs, imgsz=args.imgsz,
            batch=args.batch, nbs=args.nbs, device=0, workers=args.workers, amp=True,
            cache=False, project=str(WORK / "det_runs"),
            name="shoe_det_v4_smoke" if args.smoke else "shoe_det_v4",
            exist_ok=True, patience=epochs, seed=SEED, optimizer="AdamW",
            lr0=5e-4, lrf=0.01, cos_lr=True, warmup_epochs=min(3, epochs),
            close_mosaic=min(15, max(0, epochs // 3)), mosaic=1.0, scale=0.5,
            translate=0.1, fliplr=0.5, degrees=10, shear=2.0, perspective=0.0005,
            hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, val=True, plots=False, verbose=True,
            resume=False,
        )
    best = Path(model.trainer.best)
    elapsed = (time.time() - t0) / 60
    peak = 0
    if torch.cuda.is_available():
        peak = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
    log(f"DET_TRAIN_DONE best={best} elapsed={elapsed:.1f}min peak={peak}GB")

    def det_val(weights):
        m = YOLO(str(weights)).val(data=str(DET_DS / "data.yaml"), imgsz=args.imgsz,
                                   batch=args.batch, conf=0.001, iou=0.6,
                                   workers=0, verbose=False, plots=False)
        return {"mAP50": round(float(m.box.map50), 4),
                "mAP50_95": round(float(m.box.map), 4),
                "precision": round(float(m.box.mp), 4),
                "recall": round(float(m.box.mr), 4)}

    out = MODELS / "shoe_det_v4.pt"
    if args.smoke:
        out = WORK / "shoe_det_v4_smoke.pt"
    shutil.copy2(best, out)
    new = det_val(out)
    old = det_val(MODELS / "shoe_det_v3.pt")
    report = dict(report_base)
    report.update({"weights": str(out), "best": str(best),
                   "elapsed_min": round(elapsed, 1), "peak_gpu_gb": peak,
                   "resumed": resumed, "new_v4": new, "old_v3": old})
    (WORK / "report_det_v4.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log("DET_REPORT", json.dumps({"new_v4": new, "old_v3": old,
                                  "peak_gpu_gb": peak}, ensure_ascii=False))
    log("SAVED", out)


if __name__ == "__main__":
    main()
