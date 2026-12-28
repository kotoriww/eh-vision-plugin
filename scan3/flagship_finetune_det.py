# -*- coding: utf-8 -*-
"""使用 Web 样本清单微调或重训检测器，按留出集 mAP 和召回率验收。"""
import argparse
import gc
import json
import random
import shutil
import time
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageOps
from ultralytics import YOLO

import flagship_det_v4 as fd
from model_cleanup import prune_models
from pos_manifest import DETECTOR_DATA_SOURCE_FILE, TRAIN_DATA_SOURCE, checkpoint_uses_sample_manifests
from project_paths import LEGACY_WORK, SCAN3

EXTS = fd.YOLO_EXTS
MAX_SIDE = fd.MAX_SIDE


def log(*a, **k):
    k.setdefault("flush", True)
    print(*a, **k)


def relocate_resume_dataset(data_yaml: Path) -> None:
    if not data_yaml.is_relative_to(SCAN3):
        return
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("path"):
        return
    legacy_dataset = LEGACY_WORK / data_yaml.parent.relative_to(SCAN3)
    if Path(data["path"]) != legacy_dataset:
        return
    data.pop("path")
    tmp = data_yaml.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tmp.replace(data_yaml)


def load_resized(src, with_dims=False):
    """EXIF 转正 + RGB + 最长边限制（与 v4 完全一致的标签归一化口径）。"""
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
            im.save(dst, format="JPEG", quality=fd.JPEG_Q, subsampling=0)
            return None
        except Exception as ex:
            err = f"{type(ex).__name__}: {ex}"
    return err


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


def collect_rows(pos_manifest):
    """读取正样本清单及其检测难例标记。"""
    pos_rows = []
    stats = {"no_box": 0, "missing": 0, "no_box_rels": []}
    for rel, e in fd.load_json(Path(pos_manifest)).items():
        if not isinstance(e, dict):
            continue
        boxes = e.get("boxes") or []
        if not boxes:
            stats["no_box"] += 1
            stats["no_box_rels"].append(str(rel))
            continue
        p = fd.POS / rel
        if not p.exists():
            stats["missing"] += 1
            continue
        pos_rows.append({"rel": rel, "path": str(p), "boxes": boxes,
                         "det_hard": bool(e.get("det_hard_example"))})
    return pos_rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", required=True)
    ap.add_argument("--neg", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-json", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--nbs", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--old-hard-copies", type=float, default=1.5,
                    help="清单中检测难例的过采样倍数（支持小数，如 1.2）")
    ap.add_argument("--min-map50", type=float, default=0.0,
                    help="留出集 mAP50 下限；0 表示沿用旧门禁")
    ap.add_argument("--allow-map50-tie", action="store_true",
                    help="允许 mAP50 与起点持平（默认必须严格提升）")
    ap.add_argument("--compare-to", default="",
                    help="门禁对比的现役权重（默认与 base 相同）")
    ap.add_argument("--min-recall", type=float, default=0.0,
                    help="召回率绝对下限（如 0.86）；>0 时按 mAP50≥对比基线 且 recall≥该值")
    ap.add_argument("--neg-ratio", type=float, default=fd.NEG_RATIO,
                    help="纯背景负样本占训练集比例")
    ap.add_argument("--patience", type=int, default=-1,
                    help="早停轮数；-1 表示等于总轮数（不早停）")
    ap.add_argument("--close-mosaic", type=int, default=-1,
                    help="最后 N 轮关闭 mosaic；-1 表示按总轮数自动")
    ap.add_argument("--full-mode", action="store_true",
                    help="标识全量重训模式")
    ap.add_argument("--strict", action="store_true",
                    help="构建强校验：清单缺文件/无框/负样本构建失败必须为 0")
    ap.add_argument("--build-only", action="store_true",
                    help="只构建数据集并做校验，不进入训练")
    ap.add_argument("--run-name", default="shoe_det_v5_full",
                    help="Ultralytics 输出子目录名（用于区分全量重训与增量微调断点）")
    ap.add_argument("--resume", action="store_true",
                    help="从 det_runs/<run-name>/weights/last.pt 断点续训（跳过重建数据集）")
    args = ap.parse_args()
    args.workers = max(0, int(args.workers))

    torch.set_num_threads(4)
    random.seed(fd.SEED)
    fd.POS = Path(args.pos).parent
    fd.WORK.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)
    if not base.exists():
        raise SystemExit(f"缺少起点权重 {base}")
    compare_to = Path(args.compare_to) if args.compare_to else base
    if not compare_to.exists():
        raise SystemExit(f"缺少对比权重 {compare_to}")

    split = fd.load_json(fd.SPLIT_F)
    val_rels = set(split.get("pos_val") or [])
    if not val_rels:
        raise SystemExit("缺少 flagship_split.json")
    pos_rows, pos_stats = collect_rows(args.pos)
    log(f"DET_POS_STATS rows={len(pos_rows)} no_box={pos_stats['no_box']} "
        f"missing={pos_stats['missing']}")
    if pos_stats["no_box"]:
        # 无框条目无法参与检测训练，显式列出而不是静默跳过
        log(f"DET_POS_NO_BOX_EXCLUDED {pos_stats['no_box_rels'][:10]}")
    if args.strict and pos_stats["missing"]:
        raise SystemExit(f"正样本构建校验失败: {pos_stats}")
    if not pos_rows:
        raise SystemExit("没有可用正样本")
    old_hard_rows = sorted((x for x in pos_rows if x["det_hard"]), key=lambda x: x["rel"])
    copies = max(1.0, float(args.old_hard_copies))
    base_extra = int(copies) - 1
    frac_extra = copies - int(copies)
    old_hard_dup = {}
    for x in old_hard_rows:
        if base_extra > 0:
            old_hard_dup[x["rel"]] = base_extra
    extra_n = int(round(len(old_hard_rows) * frac_extra))
    if extra_n > 0:
        for x in random.Random(fd.SEED).sample(
                old_hard_rows, min(extra_n, len(old_hard_rows))):
            old_hard_dup[x["rel"]] = old_hard_dup.get(x["rel"], 0) + 1
    old_hard_extra = sum(old_hard_dup.values())
    neg_root = Path(args.neg).parent
    neg_manifest = fd.load_json(Path(args.neg))
    neg_rows = [{"rel": r, "path": str(neg_root / r)}
                for r, e in (neg_manifest.items() if isinstance(neg_manifest, dict) else [])
                if not (isinstance(e, dict) and e.get("has_shoe"))
                and (neg_root / r).exists()
                and (neg_root / r).suffix.lower() in EXTS]
    log(f"DET_FINETUNE_POS images={len(pos_rows)} "
        f"boxes={sum(len(x['boxes']) for x in pos_rows)} "
        f"det_hard={sum(1 for x in pos_rows if x['det_hard'])} "
        f"hard_extra={old_hard_extra} neg={len(neg_rows)}")

    def row_copies(row, part):
        return 1 + (old_hard_dup.get(row["rel"], 0) if part == "train" else 0)

    run_name = str(args.run_name or "shoe_det_v5_full").strip() or "shoe_det_v5_full"
    run_dir = fd.WORK / "det_runs" / run_name
    last_pt = run_dir / "weights" / "last.pt"
    ds = fd.WORK / f"det_ds_{run_name}"
    if args.resume:
        if not last_pt.exists():
            raise SystemExit(f"断点续训失败：缺少 {last_pt}")
        if not (ds / "data.yaml").exists():
            raise SystemExit(f"断点续训失败：缺少 {ds / 'data.yaml'}")
        if not checkpoint_uses_sample_manifests(last_pt, ds):
            raise SystemExit("旧断点无法确认只使用样本清单，请重新开始检测器训练")
        relocate_resume_dataset(ds / "data.yaml")
        pos_cnt = len(list((ds / "images" / "train").glob("p*.jpg")))
        neg_train_copies = len(list((ds / "images" / "train").glob("n*.jpg")))
        neg_val = list((ds / "images" / "val").glob("n*.jpg"))
        hard_dup = 0
        neg_train = []
        log(f"DET_RESUME last={last_pt} data={ds / 'data.yaml'} "
            f"pos_train={pos_cnt} neg_train={neg_train_copies} neg_val={len(neg_val)}")
    else:
        if ds.exists():
            shutil.rmtree(ds)
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (ds / sub).mkdir(parents=True, exist_ok=True)

        idx = hard_dup = 0
        pos_train_cnt = 0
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
            # 只对训练集里明确标记为检测难例的照片做过采样。
            dup = row_copies(row, part)
            for k in range(dup):
                stem = f"p{idx:06d}"
                serr = save_jpeg(im, ds / "images" / part / f"{stem}.jpg")
                if serr:
                    failed.append((row["rel"], "save:" + serr))
                    break
                (ds / "labels" / part / f"{stem}.txt").write_text(
                    "".join(lines), encoding="utf-8")
                idx += 1
                hard_dup += int(k > 0)
                if part == "train":
                    pos_train_cnt += 1
            if idx and idx % 400 < dup:
                log(f"  pos built {idx} ...")
            if idx % 200 == 0:
                gc.collect()
        pos_cnt = idx
        expected_pos = sum(row_copies(x, "val" if x["rel"] in val_rels else "train")
                           for x in pos_rows)
        if failed or pos_cnt != expected_pos:
            for rel, why in failed[:20]:
                log(f"  POS_FAIL {rel} :: {why}")
            raise RuntimeError(f"正样本构建不完整: built={pos_cnt} "
                               f"expected={expected_pos} failed={len(failed)}")

        rnd = random.Random(fd.SEED)
        frozen_neg_val = set(split.get("neg_val") or [])
        if frozen_neg_val:
            neg_val = [x for x in neg_rows if x["rel"] in frozen_neg_val]
            neg_train_pool = [x for x in neg_rows if x["rel"] not in frozen_neg_val]
            rnd.shuffle(neg_train_pool)
            log(f"DET_NEG_VAL_FROZEN total={len(neg_rows)} val={len(neg_val)}")
        else:
            rnd.shuffle(neg_rows)
            n_neg_val = max(1, int(round(len(neg_rows) * fd.VAL_RATIO)))
            neg_val = neg_rows[:n_neg_val]
            neg_train_pool = neg_rows[n_neg_val:]
        neg_ratio = max(0.0, min(0.95, float(args.neg_ratio)))
        target_neg = int(round(pos_train_cnt * neg_ratio
                               / (1.0 - neg_ratio))) if neg_ratio > 0 else 0
        neg_train = neg_train_pool[:target_neg]
        plan = [(row, "train") for row in neg_train] + [(row, "val") for row in neg_val]
        nidx = 0
        neg_failed = 0
        for row, part in plan:
            try:
                im = load_resized(row["path"])
            except Exception as ex:
                neg_failed += 1
                log(f"  NEG_FAIL {row['rel']} :: {type(ex).__name__}: {ex}")
                continue
            serr = save_jpeg(im, ds / "images" / part / f"n{nidx:06d}.jpg")
            if serr:
                neg_failed += 1
                log(f"  NEG_FAIL {row['rel']} :: save:{serr}")
                continue
            (ds / "labels" / part / f"n{nidx:06d}.txt").write_text(
                "", encoding="utf-8")
            nidx += 1
        neg_train_copies = len(neg_train)
        neg_share = neg_train_copies / max(1, pos_train_cnt + neg_train_copies)
        log(f"DET_FINETUNE_DATASET pos_images={pos_cnt} pos_train={pos_train_cnt} "
            f"hard_dup={hard_dup} neg_train={neg_train_copies} "
            f"neg_share={neg_share:.3f} neg_val={len(neg_val)} neg_failed={neg_failed}")
        if args.strict and neg_failed:
            raise RuntimeError(f"负样本构建失败 {neg_failed} 张，已中止")
        if args.build_only:
            log("DET_BUILD_ONLY done")
            return

        (ds / "data.yaml").write_text(
            "train: images/train\nval: images/val\nnc: 1\nnames: ['shoe']\n",
            encoding="utf-8")
        (ds / DETECTOR_DATA_SOURCE_FILE).write_text(TRAIN_DATA_SOURCE, encoding="utf-8")

    def det_val(weights):
        m = YOLO(str(weights)).val(data=str(ds / "data.yaml"),
                                   imgsz=args.imgsz, batch=args.batch,
                                   conf=0.001, iou=0.6, workers=0,
                                   verbose=False, plots=False)
        return {"mAP50": round(float(m.box.map50), 4),
                "mAP50_95": round(float(m.box.map), 4),
                "precision": round(float(m.box.mp), 4),
                "recall": round(float(m.box.mr), 4)}

    old = det_val(compare_to)
    log(f"DET_FINETUNE_OLD {json.dumps(old, ensure_ascii=False)} compare_to={compare_to.name}")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    t0 = time.time()
    patience = args.epochs if args.patience < 0 else args.patience
    close_mosaic = (min(3, max(0, args.epochs // 3))
                    if args.close_mosaic < 0 else args.close_mosaic)
    if args.resume:
        model = YOLO(str(last_pt))
        model.train(resume=True, data=str(ds / "data.yaml"), save_dir=str(run_dir))
    else:
        model = YOLO(str(base))
        model.train(
            data=str(ds / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz,
            batch=args.batch, nbs=args.nbs, device=0, workers=args.workers, amp=True,
            cache=False, project=str(fd.WORK / "det_runs"),
            name=run_name, exist_ok=True,
            patience=patience, seed=fd.SEED, optimizer="AdamW",
            lr0=args.lr, lrf=0.05, cos_lr=True, warmup_epochs=1,
            close_mosaic=close_mosaic,
            mosaic=1.0, scale=0.5, translate=0.1, fliplr=0.5, degrees=10,
            shear=2.0, perspective=0.0005, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
            val=True, plots=False, verbose=True, resume=False,
        )
    best = Path(model.trainer.best)
    if not best.exists():
        alt_best = run_dir / "weights" / "best.pt"
        if alt_best.exists():
            best = alt_best
    new = det_val(best)
    log(f"DET_FINETUNE_NEW {json.dumps(new, ensure_ascii=False)}")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if args.min_recall > 0:
        map_ok = (new["mAP50"] >= old["mAP50"]
                  and new["recall"] >= args.min_recall)
    elif args.min_map50 > 0:
        map_ok = new["mAP50"] >= args.min_map50
    else:
        map_ok = ((new["mAP50"] >= old["mAP50"]
                   if args.allow_map50_tie else new["mAP50"] > old["mAP50"])
                  and new["mAP50_95"] >= old["mAP50_95"] - 0.005
                  and new["recall"] >= old["recall"] - 0.005)
    validated = bool(map_ok)
    if args.min_recall > 0:
        reason = (f"mAP50={new['mAP50']:.4f} vs {old['mAP50']:.4f}；"
                  f"Recall={new['recall']:.4f} vs 门槛 {args.min_recall:.2f}")
    elif args.min_map50 > 0:
        reason = (f"mAP50={new['mAP50']:.4f} "
                  f"{'≥' if map_ok else '<'} 门槛 {args.min_map50:.4f}")
    else:
        cmp_text = "优于或持平" if args.allow_map50_tie else "超过"
        reason = (f"检测 mAP50 {cmp_text} 基线且其余指标未明显回退，允许热更新"
                  if validated else "未超过基线或指标明显回退，保留现役不动")

    # 未达到留出集门槛时仅保存未验证候选权重。
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if validated:
        saved = out
    else:
        saved = out.with_name(f"{out.stem}_unverified{out.suffix}")
    shutil.copy2(best, saved)
    log(f"DET_FINETUNE_SAVE validated={validated} saved={saved} out={out}")
    try:
        log("MODEL_CLEANUP", json.dumps(prune_models(), ensure_ascii=False))
    except Exception as e:
        log(f"MODEL_CLEANUP_SKIP {e}")

    result = {"target": "det", "base": str(base),
              "compare_to": str(compare_to),
              "weights": str(saved),
              "target_out": str(out), "saved_to_out": bool(validated),
              "epochs": args.epochs, "lr": args.lr, "workers": args.workers,
              "cache": False, "old": old, "new": new,
              "validated": bool(validated), "reason": reason,
              "map50_gate": args.min_map50, "min_recall": args.min_recall,
              "map_ok": bool(map_ok), "full_mode": bool(args.full_mode),
              "patience": patience, "close_mosaic": close_mosaic,
              "pos_stats": pos_stats,
              "data": {"pos_images": len(pos_rows), "pos_train_images": pos_cnt,
                       "hard_duplicates": hard_dup,
                       "old_hard": len(old_hard_rows),
                       "old_hard_copies": args.old_hard_copies,
                       "old_hard_extra": old_hard_extra,
                       "neg_train": (len(neg_train) if neg_train else neg_train_copies),
                       "neg_train_copies": neg_train_copies,
                       "neg_val": len(neg_val)},
              "elapsed_min": round((time.time() - t0) / 60, 1)}
    ep = Path(args.eval_json)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    log("DET_FINETUNE_RESULT",
        json.dumps({"old": old, "new": new, "validated": validated,
                    "saved": str(saved)},
                   ensure_ascii=False))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
