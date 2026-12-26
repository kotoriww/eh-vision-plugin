# -*- coding: utf-8 -*-
"""检测器 v5 增量微调：从 shoe_det_v4.pt 出发做定向过采样。

- 新增难例（--new-hard-list）：默认 4× 过采样
- 老 det_hard_example：约 1.5× 过采样（隔张复制，避免被新难例稀释）
- 指定水龙头纯负样本（--focus-neg）：默认 4× 过采样，并强制进训练集
- 历史 box_refined 正常样本永不参与过采样
- cache=False, workers=0，强制单进程
- 双项验收：留出集 mAP50 >= --min-map50，且水龙头原图自检仅剩左侧真鞋框
"""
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


def load_new_hard(path):
    """读取新增难例清单：JSON 数组，或每行一个相对路径。"""
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"新增难例清单不存在: {p}")
    txt = p.read_text(encoding="utf-8")
    try:
        data = json.loads(txt)
        items = data if isinstance(data, list) else (data.get("items") or [])
    except Exception:
        items = [x.strip() for x in txt.splitlines() if x.strip()]
    return {str(x).replace("\\", "/") for x in items}


def load_focus_files(path):
    """定向负样本：目录 / JSON 列表 / 单图，返回绝对路径列表。"""
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    if p.is_dir():
        return sorted(x for x in p.iterdir()
                      if x.is_file() and x.suffix.lower() in EXTS)
    if p.suffix.lower() == ".json":
        data = fd.load_json(p)
        items = data if isinstance(data, list) else (data.get("items") or [])
        out = []
        for x in items:
            q = Path(str(x))
            if not q.is_absolute():
                q = p.parent / q
            if q.exists():
                out.append(q)
        return out
    if p.suffix.lower() in EXTS:
        return [p]
    return []


def collect_rows(pos_manifest, new_hard_set=None):
    """正样本行 + hard_cases 修正框；标记新增难例供过采样。"""
    new_hard_set = new_hard_set or set()
    pos_rows = []
    stats = {"no_box": 0, "missing": 0, "no_box_rels": []}
    by_path = {}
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
        rel_n = str(rel).replace("\\", "/")
        row = {"rel": rel, "path": str(p), "boxes": boxes,
               "det_hard": bool(e.get("det_hard_example")), "hard": False,
               "new_hard": rel_n in new_hard_set}
        pos_rows.append(row)
        try:
            by_path[str(p.resolve()).lower()] = row
        except Exception:
            pass
    hf = fd.WORK / "hard_cases" / "labels.json"
    hard_items = (fd.load_json(hf) or {}).get("items") or []
    hard_added = hard_matched = 0
    for hc in hard_items:
        cand = None
        for s in (hc.get("image"), hc.get("source")):
            if not s:
                continue
            p = Path(str(s))
            if not p.is_absolute():
                p = hf.parent / p
            if p.exists():
                cand = p
                break
        if cand is None:
            continue
        row = by_path.get(str(cand.resolve()).lower())
        if row is not None:
            row["det_hard"] = True
            row["new_hard"] = True
            hard_matched += 1
            continue
        boxes = hc.get("boxes") or []
        if not boxes:
            continue
        pos_rows.append({"rel": f"hard_cases/{hc.get('id') or hard_added}",
                         "path": str(cand), "boxes": boxes,
                         "det_hard": True, "hard": True, "new_hard": True})
        hard_added += 1
    log(f"DET_HARD_CASES added={hard_added} matched={hard_matched}")
    return pos_rows, stats, hard_added, hard_matched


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
    ap.add_argument("--new-hard-list", default="",
                    help="新增难例清单（JSON 数组或逐行相对路径）")
    ap.add_argument("--new-hard-copies", type=int, default=4,
                    help="新增难例过采样倍数")
    ap.add_argument("--new-neg-list", default="",
                    help="新增负样本清单（JSON 数组或逐行相对路径）")
    ap.add_argument("--new-neg-copies", type=int, default=3,
                    help="新增负样本过采样倍数")
    ap.add_argument("--old-hard-copies", type=float, default=1.5,
                    help="老 det_hard 过采样倍数（支持小数，如 1.2）")
    ap.add_argument("--focus-neg", default="",
                    help="水龙头等定向负样本目录 / JSON 列表 / 单图")
    ap.add_argument("--focus-neg-copies", type=int, default=4,
                    help="定向负样本过采样倍数")
    ap.add_argument("--faucet-image", default="",
                    help="水龙头误检自检原图")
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
                    help="全量重训：全部普通样本 1×, det_hard 1.5×, 关闭新增难例/负样本过采样")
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
    new_hard_set = load_new_hard(args.new_hard_list)
    pos_rows, pos_stats, hard_added, hard_matched = collect_rows(
        args.pos, new_hard_set)
    log(f"DET_POS_STATS rows={len(pos_rows)} no_box={pos_stats['no_box']} "
        f"missing={pos_stats['missing']} hard_added={hard_added} "
        f"hard_matched={hard_matched}")
    if pos_stats["no_box"]:
        # 无框条目无法参与检测训练，显式列出而不是静默跳过
        log(f"DET_POS_NO_BOX_EXCLUDED {pos_stats['no_box_rels'][:10]}")
    if args.strict and pos_stats["missing"]:
        raise SystemExit(f"正样本构建校验失败: {pos_stats}")
    if not pos_rows:
        raise SystemExit("没有可用正样本")
    pos_rel_set = {str(x["rel"]).replace("\\", "/") for x in pos_rows}
    missing_new = sorted(new_hard_set - pos_rel_set)
    if missing_new:
        log(f"DET_NEW_HARD_MISSING {len(missing_new)} {missing_new[:5]}")
    if args.full_mode:
        # 全量重训：全部 det_hard_example 按 1.5×，新增难例不再额外过采样
        old_hard_rows = sorted([x for x in pos_rows if x["det_hard"]],
                               key=lambda x: x["rel"])
    else:
        old_hard_rows = sorted(
            [x for x in pos_rows if x["det_hard"] and not x["new_hard"]],
            key=lambda x: x["rel"])
    # 老 det_hard 支持小数倍过采样：1.2× = 全部保留 + 20% 图片再复制一次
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
    new_neg_set = load_new_hard(args.new_neg_list)
    neg_root = Path(args.neg).parent
    neg_manifest = fd.load_json(Path(args.neg))
    neg_rows = [{"rel": r, "path": str(neg_root / r)}
                for r, e in (neg_manifest.items() if isinstance(neg_manifest, dict) else [])
                if not (isinstance(e, dict) and e.get("has_shoe"))
                and (neg_root / r).exists()
                and (neg_root / r).suffix.lower() in EXTS]
    focus_rel = str(args.focus_neg or "").replace("\\", "/").strip()
    focus_rows = []
    if focus_rel:
        focus_rows = [x for x in neg_rows
                      if str(x["rel"]).replace("\\", "/") == focus_rel
                      or Path(x["rel"]).name == Path(focus_rel).name]
        if not focus_rows:
            # 支持直接传水龙头切片目录 / JSON / 单图（不在负样本清单里）
            focus_rows = [{"rel": str(fp), "path": str(fp)}
                          for fp in load_focus_files(args.focus_neg)]
        if not focus_rows:
            raise SystemExit(f"找不到定向负样本: {focus_rel}")
    focus_set = {x["rel"] for x in focus_rows}
    new_neg_rows = [x for x in neg_rows
                    if x["rel"] in new_neg_set and x["rel"] not in focus_set]
    missing_new_neg = sorted(new_neg_set - {x["rel"] for x in neg_rows})
    if missing_new_neg:
        log(f"DET_NEW_NEG_MISSING {len(missing_new_neg)} "
            f"{missing_new_neg[:5]}")
    log(f"DET_FINETUNE_POS images={len(pos_rows)} "
        f"boxes={sum(len(x['boxes']) for x in pos_rows)} "
        f"det_hard={sum(1 for x in pos_rows if x['det_hard'])} "
        f"new_hard={sum(1 for x in pos_rows if x['new_hard'])} "
        f"old_hard={len(old_hard_rows)} old_hard_extra={old_hard_extra} "
        f"neg={len(neg_rows)} new_neg={len(new_neg_rows)} "
        f"focus_neg={focus_rel or '-'} focus_files={len(focus_rows)}")

    def row_copies(row, part):
        if part != "train":
            return 1
        if args.full_mode:
            if row["det_hard"]:
                return 1 + old_hard_dup.get(row["rel"], 0)
            return 1
        if row.get("new_hard"):
            return max(1, int(round(args.new_hard_copies)))
        if row["det_hard"]:
            extra = old_hard_dup.get(row["rel"], 0)
            if extra:
                return 1 + extra
        return 1

    run_name = str(args.run_name or "shoe_det_v5_full").strip() or "shoe_det_v5_full"
    run_dir = fd.WORK / "det_runs" / run_name
    last_pt = run_dir / "weights" / "last.pt"
    ds = fd.WORK / f"det_ds_{run_name}"
    if args.resume and not (ds / "data.yaml").exists():
        legacy_ds = fd.WORK / "det_v5_finetune"
        if (legacy_ds / "data.yaml").exists():
            ds = legacy_ds
    if args.resume:
        if not last_pt.exists():
            raise SystemExit(f"断点续训失败：缺少 {last_pt}")
        if not (ds / "data.yaml").exists():
            raise SystemExit(f"断点续训失败：缺少 {ds / 'data.yaml'}")
        relocate_resume_dataset(ds / "data.yaml")
        pos_cnt = len(list((ds / "images" / "train").glob("p*.jpg")))
        neg_train_copies = len(list((ds / "images" / "train").glob("n*.jpg")))
        neg_val = list((ds / "images" / "val").glob("n*.jpg"))
        hard_dup = 0
        neg_train = []
        focus_copies = 0
        new_neg_copies = 0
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
            # 新增难例 4×；老 det_hard 约 1.5×；box_refined 正常样本不参与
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
        # 定向负样本 / 新增负样本强制进训练集，绝不进验证集
        new_neg_rel_set = {x["rel"] for x in new_neg_rows}
        negs = [x for x in neg_rows
                if x["rel"] not in focus_set and x["rel"] not in new_neg_rel_set]
        frozen_neg_val = set(split.get("neg_val") or [])
        if frozen_neg_val:
            neg_val = [x for x in negs if x["rel"] in frozen_neg_val]
            neg_train_pool = [x for x in negs if x["rel"] not in frozen_neg_val]
            rnd.shuffle(neg_train_pool)
            log(f"DET_NEG_VAL_FROZEN total={len(negs)} val={len(neg_val)}")
        else:
            rnd.shuffle(negs)
            n_neg_val = max(1, int(round(len(negs) * fd.VAL_RATIO)))
            neg_val = negs[:n_neg_val]
            neg_train_pool = negs[n_neg_val:]
        neg_ratio = max(0.0, min(0.95, float(args.neg_ratio)))
        target_neg = int(round(pos_train_cnt * neg_ratio
                               / (1.0 - neg_ratio))) if neg_ratio > 0 else 0
        focus_copies = max(1, int(args.focus_neg_copies)) if focus_rows else 0
        focus_total = len(focus_rows) * focus_copies
        new_neg_copies = (max(1, int(args.new_neg_copies))
                          if new_neg_rows else 0)
        new_neg_total = len(new_neg_rows) * new_neg_copies
        neg_train_others = neg_train_pool[:max(0, target_neg - focus_total - new_neg_total)]
        neg_train = focus_rows + new_neg_rows + neg_train_others
        copy_by_rel = {x["rel"]: focus_copies for x in focus_rows}
        for x in new_neg_rows:
            copy_by_rel[x["rel"]] = new_neg_copies
        plan = [(x, "train", copy_by_rel.get(x["rel"], 1))
                for x in neg_train]
        plan += [(x, "val", 1) for x in neg_val]
        nidx = 0
        neg_failed = 0
        for row, part, copies in plan:
            try:
                im = load_resized(row["path"])
            except Exception as ex:
                neg_failed += 1
                log(f"  NEG_FAIL {row['rel']} :: {type(ex).__name__}: {ex}")
                continue
            for _ in range(copies):
                serr = save_jpeg(im, ds / "images" / part / f"n{nidx:06d}.jpg")
                if serr:
                    neg_failed += 1
                    log(f"  NEG_FAIL {row['rel']} :: save:{serr}")
                    break
                (ds / "labels" / part / f"n{nidx:06d}.txt").write_text(
                    "", encoding="utf-8")
                nidx += 1
        neg_train_copies = sum(c for _x, part, c in plan if part == "train")
        neg_share = neg_train_copies / max(1, pos_train_cnt + neg_train_copies)
        log(f"DET_FINETUNE_DATASET pos_images={pos_cnt} pos_train={pos_train_cnt} "
            f"hard_dup={hard_dup} neg_train={len(neg_train)}({neg_train_copies} copies) "
            f"neg_share={neg_share:.3f} neg_val={len(neg_val)} "
            f"focus_neg={focus_rel or '-'} "
            f"focus_copies={focus_copies} new_neg={len(new_neg_rows)} "
            f"new_neg_copies={new_neg_copies} neg_failed={neg_failed}")
        if args.strict and neg_failed:
            raise RuntimeError(f"负样本构建失败 {neg_failed} 张，已中止")
        if args.build_only:
            log("DET_BUILD_ONLY done")
            return

        (ds / "data.yaml").write_text(
            "train: images/train\nval: images/val\nnc: 1\nnames: ['shoe']\n",
            encoding="utf-8")

    def det_val(weights):
        m = YOLO(str(weights)).val(data=str(ds / "data.yaml"),
                                   imgsz=args.imgsz, batch=args.batch,
                                   conf=0.001, iou=0.6, workers=0,
                                   verbose=False, plots=False)
        return {"mAP50": round(float(m.box.map50), 4),
                "mAP50_95": round(float(m.box.map), 4),
                "precision": round(float(m.box.mp), 4),
                "recall": round(float(m.box.mr), 4)}

    def faucet_check(weights):
        """右侧水龙头误检自检：右侧 0 框且左侧仅 1 个真鞋框。"""
        if not args.faucet_image:
            return {"enabled": False, "passed": True}
        p = Path(args.faucet_image)
        if not p.exists():
            return {"enabled": True, "passed": False, "error": "missing",
                    "image": str(p)}
        m = YOLO(str(weights))
        r = m.predict([str(p)], conf=0.20, iou=0.45, imgsz=args.imgsz,
                      verbose=False)[0]
        W = int(r.orig_img.shape[1])
        dets = []
        if r.boxes is not None:
            for b in r.boxes:
                dets.append({"box": [round(float(v), 1)
                                     for v in b.xyxy[0].tolist()],
                             "conf": round(float(b.conf), 4)})
        try:
            from pipeline_v2 import suppress_contained
            dets = suppress_contained(dets)
        except Exception as e:
            log(f"FAUCET_SUPPRESS_SKIP {e}")
        left = [d for d in dets
                if (d["box"][0] + d["box"][2]) / 2 <= W * 0.5]
        right = [d for d in dets
                 if (d["box"][0] + d["box"][2]) / 2 > W * 0.5]
        passed = len(right) == 0 and len(left) == 1
        return {"enabled": True, "passed": bool(passed), "image": str(p),
                "width": W, "left_count": len(left), "right_count": len(right),
                "left": left, "right": right}

    old = det_val(compare_to)
    log(f"DET_FINETUNE_OLD {json.dumps(old, ensure_ascii=False)} compare_to={compare_to.name}")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    old_faucet = faucet_check(compare_to)
    log(f"DET_FAUCET_OLD {json.dumps(old_faucet, ensure_ascii=False)}")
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
    new_faucet = faucet_check(best)
    log(f"DET_FAUCET_NEW {json.dumps(new_faucet, ensure_ascii=False)}")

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
    faucet_ok = (not new_faucet.get("enabled")) or \
        bool(new_faucet.get("passed"))
    validated = bool(map_ok and faucet_ok)
    if args.min_recall > 0:
        reason = (f"mAP50={new['mAP50']:.4f} vs {old['mAP50']:.4f}；"
                  f"Recall={new['recall']:.4f} vs 门槛 {args.min_recall:.2f}；"
                  f"水龙头自检 {'通过' if faucet_ok else '未通过'}")
    elif args.min_map50 > 0:
        reason = (f"mAP50={new['mAP50']:.4f} "
                  f"{'≥' if map_ok else '<'} 门槛 {args.min_map50:.4f}；"
                  f"水龙头自检 {'通过' if faucet_ok else '未通过'}")
    else:
        cmp_text = "优于或持平" if args.allow_map50_tie else "超过"
        reason = (f"检测 mAP50 {cmp_text} 基线且其余指标未明显回退，允许热更新"
                  if validated else "未超过基线或指标明显回退，保留现役不动")

    # 未通过双项验收时绝不覆盖现役 out，只留 _unverified 供排查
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
              "faucet": {"old": old_faucet, "new": new_faucet},
              "data": {"pos_images": len(pos_rows), "pos_train_images": pos_cnt,
                       "hard_duplicates": hard_dup,
                       "new_hard": sum(1 for x in pos_rows if x["new_hard"]),
                       "new_hard_copies": args.new_hard_copies,
                       "old_hard": len(old_hard_rows),
                       "old_hard_copies": args.old_hard_copies,
                       "old_hard_extra": old_hard_extra,
                       "new_neg": len(new_neg_rows),
                       "new_neg_copies": new_neg_copies,
                       "neg_train": (len(neg_train) if neg_train else neg_train_copies),
                       "neg_train_copies": neg_train_copies,
                       "neg_val": len(neg_val), "focus_neg": focus_rel,
                       "focus_neg_files": len(focus_rows),
                       "focus_neg_copies": focus_copies},
              "elapsed_min": round((time.time() - t0) / 60, 1)}
    ep = Path(args.eval_json)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    log("DET_FINETUNE_RESULT",
        json.dumps({"old": old, "new": new, "validated": validated,
                    "faucet_new": new_faucet, "saved": str(saved)},
                   ensure_ascii=False))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
