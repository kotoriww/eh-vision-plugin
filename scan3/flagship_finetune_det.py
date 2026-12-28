# -*- coding: utf-8 -*-
"""使用 Web 样本清单微调或重训检测器，按留出集 mAP 和召回率验收。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import partial
import gc
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageOps
from ultralytics import YOLO
import ultralytics.engine.validator as _u_val
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

import flagship_det_v4 as fd
from model_cleanup import prune_models
import pos_manifest as pm
from pos_manifest import DETECTOR_DATA_SOURCE_FILE, TRAIN_DATA_SOURCE, checkpoint_uses_sample_manifests
from project_paths import LEGACY_WORK, SCAN3

EXTS = fd.YOLO_EXTS
MAX_SIDE = fd.MAX_SIDE
DATASET_YAML = "train: images/train\nval: images/val\nnc: 1\nnames: ['shoe']\n"
DATASET_CACHE_FILE = "build_fingerprint.json"


def log(*a, **k):
    k.setdefault("flush", True)
    print(*a, **k)


class BF16DetectionValidator(DetectionValidator):
    """训练期每轮验证统一走 BF16，避免 Ultralytics 默认回落到 FP16 引发验证溢出。"""

    def _use_bf16(self, device=None) -> bool:
        dev = device if device is not None else getattr(self, "device", None)
        dev_type = getattr(dev, "type", str(dev or "")).split(":", 1)[0]
        return (getattr(self, "training", False)
                and getattr(self.args, "amp", None) == "bf16"
                and dev_type == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_bf16_supported(including_emulation=False))

    def preprocess(self, batch):
        if self._use_bf16():
            batch = self.preprocess_targets(batch)
            batch["img"] = batch["img"].to(self.device, non_blocking=True)
            batch["img"] = batch["img"].bfloat16().div_(255)
            return batch
        return super().preprocess(batch)

    def __call__(self, trainer=None, model=None):
        if (trainer is not None
                and getattr(self.args, "amp", None) == "bf16"
                and getattr(trainer.device, "type", "") == "cuda"
                and torch.cuda.is_available()
                and torch.cuda.is_bf16_supported(including_emulation=False)):
            orig_autocast = _u_val.autocast

            def _bf16_autocast(enabled, device="cuda"):
                if enabled is True:
                    return orig_autocast(torch.bfloat16, device=device)
                return orig_autocast(enabled, device=device)

            _u_val.autocast = _bf16_autocast
            try:
                return super().__call__(trainer=trainer, model=model)
            finally:
                _u_val.autocast = orig_autocast
        return super().__call__(trainer=trainer, model=model)


class DetectorTrainer(DetectionTrainer):
    def preprocess_batch(self, batch):
        self.batch_number += 1
        self.batch_files = batch.get("im_file", ())
        self.batch_box_count = len(batch["cls"])
        return super().preprocess_batch(batch)

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return BF16DetectionValidator(
            self.test_loader, save_dir=self.save_dir,
            args=copy(self.args), _callbacks=self.callbacks,
        )


def reset_batch_number(trainer):
    trainer.batch_number = 0


def log_nonfinite(message, **details):
    log("DET_NONFINITE", json.dumps(
        {"message": message, **details}, ensure_ascii=False, allow_nan=False))


def check_resume_optimizer(checkpoint):
    optimizer = (checkpoint or {}).get("optimizer") or {}
    for param, state in optimizer.get("state", {}).items():
        for slot, value in state.items():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                if not torch.isfinite(value).all().item():
                    message = "检测器断点的优化器状态包含 NaN/Inf，请从起点权重重新训练"
                    log_nonfinite(message, phase="resume", parameter=str(param), slot=slot)
                    raise RuntimeError(message)


def check_training_loss(trainer):
    loss = trainer.loss
    if loss is not None and not torch.isfinite(loss).all().item():
        epoch = trainer.epoch + 1
        batch_number = trainer.batch_number
        message = f"检测器第 {epoch} 轮第 {batch_number} 批损失包含 NaN/Inf，训练已中止"
        scaler = trainer.scaler
        log_nonfinite(
            message, phase="train", epoch=epoch, batch=batch_number,
            loss=f"{float(loss):.7g}",
            loss_items={name: f"{float(value):.7g}" for name, value in
                        trainer.label_loss_items(trainer.loss_items).items()},
            amp=trainer.args.amp if trainer.amp else False,
            grad_scale=f"{scaler.get_scale():.7g}" if scaler.is_enabled() else None,
            lr=[f"{float(group['lr']):.7g}" for group in trainer.optimizer.param_groups],
            box_count=trainer.batch_box_count,
            batch_images=[Path(name).name for name in trainer.batch_files],
        )
        raise FloatingPointError(message)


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


def build_sample(dataset, job):
    src, part, boxes, stems = job
    for _ in range(2 if boxes is not None else 1):
        try:
            im, aw, ah = load_resized(src, with_dims=True)
            break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    else:
        return error
    labels = "".join(yolo_lines(boxes, aw, ah)) if boxes is not None else ""
    if boxes is not None and not labels:
        return "empty_labels"
    images = dataset / "images" / part
    first = images / f"{stems[0]}.jpg"
    with im:
        error = save_jpeg(im, first)
    if error:
        first.unlink(missing_ok=True)
        return f"save:{error}"
    for stem in stems[1:]:
        shutil.copyfile(first, images / f"{stem}.jpg")
    for stem in stems:
        (dataset / "labels" / part / f"{stem}.txt").write_text(labels, encoding="utf-8")
    return None


def build_fingerprint(jobs):
    # 转码或框坐标规则变更时递增版本，旧数据集会重新构建。
    digest = hashlib.sha256(f"v1|{MAX_SIDE}|{fd.JPEG_Q}|{DATASET_YAML}".encode("utf-8"))
    for src, part, boxes, stems in jobs:
        stat = Path(src).stat()
        item = (os.path.abspath(src), stat.st_size, stat.st_mtime_ns, part, boxes, stems)
        digest.update(json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def dataset_files_fingerprint(dataset):
    digest = hashlib.sha256()
    for folder in ("images/train", "images/val", "labels/train", "labels/val"):
        with os.scandir(dataset / folder) as scan:
            for entry in sorted(scan, key=lambda item: item.name):
                if not entry.is_file(follow_symlinks=False):
                    raise OSError(f"训练缓存包含意外条目：{entry.path}")
                stat = entry.stat(follow_symlinks=False)
                item = (folder, entry.name, stat.st_size, stat.st_mtime_ns)
                digest.update(json.dumps(item, separators=(",", ":")).encode("ascii") + b"\n")
    return digest.hexdigest()


def dataset_cache_matches(dataset, fingerprint):
    try:
        cache = json.loads((dataset / DATASET_CACHE_FILE).read_text(encoding="utf-8"))
        return (isinstance(cache, dict)
                and cache.get("inputs") == fingerprint
                and (dataset / "data.yaml").read_text(encoding="utf-8") == DATASET_YAML
                and (dataset / DETECTOR_DATA_SOURCE_FILE).read_text(encoding="utf-8") == TRAIN_DATA_SOURCE
                and cache.get("files") == dataset_files_fingerprint(dataset))
    except (OSError, ValueError):
        return False


def prepare_dataset(dataset, args, pos_jobs, neg_jobs, pos_train_count, neg_val_count):
    if dataset.resolve() != dataset.parent.resolve() / dataset.name:
        raise RuntimeError(f"检测器缓存目录无效：{dataset}")
    started = time.monotonic()
    jobs = pos_jobs + neg_jobs
    pos_count = sum(len(stems) for _, _, _, stems in pos_jobs)
    hard_dup = pos_count - len(pos_jobs)
    neg_train_count = len(neg_jobs) - neg_val_count
    neg_failed = 0
    try:
        fingerprint = build_fingerprint(jobs)
    except OSError:
        # 保留原有的单张图片失败信息，而不是在指纹读取时提前退出。
        fingerprint = None
    if fingerprint and dataset_cache_matches(dataset, fingerprint):
        # 新训练仍需要新的断点，复用图片不等于继续使用旧训练状态。
        if not args.build_only:
            (dataset / DETECTOR_DATA_SOURCE_FILE).touch()
        log(f"DET_DATASET_REUSE images={pos_count + len(neg_jobs)} elapsed={time.monotonic()-started:.1f}s")
    else:
        if dataset.exists():
            shutil.rmtree(dataset)
        for folder in ("images/train", "images/val", "labels/train", "labels/val"):
            (dataset / folder).mkdir(parents=True, exist_ok=True)

        workers = min(8, os.cpu_count() or 1)
        log(f"DET_POS_BUILD_START total={len(pos_jobs)} workers={workers}")
        build = partial(build_sample, dataset)
        failed = []
        written = 0
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="det-build") as pool:
            for done, (job, error) in enumerate(zip(pos_jobs, pool.map(build, pos_jobs)), 1):
                if error:
                    failed.append((job[0], error))
                else:
                    written += len(job[3])
                if done % 400 == 0 or done == len(pos_jobs):
                    log(f"  pos built {written}/{pos_count} · sources={done}/{len(pos_jobs)} "
                        f"failed={len(failed)} elapsed={time.monotonic()-started:.1f}s")
            if failed:
                for src, why in failed[:20]:
                    log(f"  POS_FAIL {src} :: {why}")
                raise RuntimeError(f"正样本构建不完整: built={written} "
                                   f"expected={pos_count} failed={len(failed)}")

            if neg_jobs:
                log(f"DET_NEG_BUILD_START train={neg_train_count} val={neg_val_count}")
            for done, (job, error) in enumerate(zip(neg_jobs, pool.map(build, neg_jobs)), 1):
                if error:
                    neg_failed += 1
                    log(f"  NEG_FAIL {job[0]} :: {error}")
                if done % 200 == 0 or done == len(neg_jobs):
                    log(f"DET_NEG_BUILD_PROGRESS {done}/{len(neg_jobs)} "
                        f"written={done-neg_failed} failed={neg_failed}")
        if args.strict and neg_failed:
            raise RuntimeError(f"负样本构建失败 {neg_failed} 张，已中止")
        if fingerprint and not neg_failed and build_fingerprint(jobs) != fingerprint:
            raise RuntimeError("构建数据集期间原图发生变化，请重新启动检测器训练")
        (dataset / "data.yaml").write_text(DATASET_YAML, encoding="utf-8")
        if fingerprint and not neg_failed:
            cache = {"inputs": fingerprint, "files": dataset_files_fingerprint(dataset)}
            (dataset / DATASET_CACHE_FILE).write_text(json.dumps(cache), encoding="utf-8")
        (dataset / DETECTOR_DATA_SOURCE_FILE).write_text(TRAIN_DATA_SOURCE, encoding="utf-8")

    neg_share = neg_train_count / max(1, pos_train_count + neg_train_count)
    log(f"DET_FINETUNE_DATASET pos_images={pos_count} pos_train={pos_train_count} "
        f"hard_dup={hard_dup} neg_train={neg_train_count} neg_share={neg_share:.3f} "
        f"neg_val={neg_val_count} neg_failed={neg_failed}")
    return pos_count, hard_dup


def collect_rows(pos_manifest, db_path=""):
    """读取正样本清单及其检测难例标记（优先 SQLite）。"""
    pos_rows = []
    stats = {"no_box": 0, "missing": 0, "no_box_rels": []}
    for rel, e in pm.load_manifest_or_db(pos_manifest, "pos", db_path=db_path).items():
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
    ap.add_argument("--db", default="", help="SQLite 状态库路径（默认 webapp/eh_state.db）")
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

    split = pm.load_split_or_db(fd.SPLIT_F, db_path=args.db)
    val_rels = set(split.get("pos_val") or [])
    if not val_rels:
        raise SystemExit("缺少固定验证集切分（val_splits / flagship_split.json）")
    pos_rows, pos_stats = collect_rows(args.pos, db_path=args.db)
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
    neg_manifest = pm.load_manifest_or_db(args.neg, "neg", db_path=args.db)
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
    if Path(run_name).name != run_name or run_name in (".", ".."):
        raise SystemExit("检测器运行目录名称无效")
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
        model = YOLO(str(last_pt))
        check_resume_optimizer(model.ckpt)
        relocate_resume_dataset(ds / "data.yaml")
        pos_cnt = len(list((ds / "images" / "train").glob("p*.jpg")))
        neg_train_copies = len(list((ds / "images" / "train").glob("n*.jpg")))
        neg_val = list((ds / "images" / "val").glob("n*.jpg"))
        hard_dup = 0
        neg_train = []
        log(f"DET_RESUME last={last_pt} data={ds / 'data.yaml'} "
            f"pos_train={pos_cnt} neg_train={neg_train_copies} neg_val={len(neg_val)}")
    else:
        pos_jobs = []
        idx = 0
        pos_train_cnt = 0
        for row in pos_rows:
            part = "val" if row["rel"] in val_rels else "train"
            dup = row_copies(row, part)
            stems = tuple(f"p{i:06d}" for i in range(idx, idx + dup))
            pos_jobs.append((row["path"], part, row["boxes"], stems))
            idx += dup
            if part == "train":
                pos_train_cnt += dup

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
        neg_jobs = [(row["path"], part, None, (f"n{idx:06d}",))
                    for idx, (row, part) in enumerate(plan)]
        pos_cnt, hard_dup = prepare_dataset(ds, args, pos_jobs, neg_jobs, pos_train_cnt, len(neg_val))
        neg_train_copies = len(neg_train)
        if args.build_only:
            log("DET_BUILD_ONLY done")
            return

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
    if not args.resume:
        model = YOLO(str(base))
    model.add_callback("on_train_epoch_start", reset_batch_number)
    model.add_callback("on_train_batch_end", check_training_loss)
    if args.resume:
        model.train(trainer=DetectorTrainer, resume=True,
                    data=str(ds / "data.yaml"), save_dir=str(run_dir))
    else:
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        amp_mode = "bf16" if use_bf16 else True
        model.train(
            trainer=DetectorTrainer, data=str(ds / "data.yaml"), epochs=args.epochs, imgsz=args.imgsz,
            batch=args.batch, nbs=args.nbs, device=0, workers=args.workers, amp=amp_mode,
            cache=False, project=str(fd.WORK / "det_runs"),
            name=run_name, exist_ok=True,
            patience=patience, seed=fd.SEED, optimizer="AdamW",
            lr0=args.lr, lrf=0.05, cos_lr=True, warmup_epochs=1, warmup_bias_lr=0.0,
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
