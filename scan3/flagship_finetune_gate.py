# -*- coding: utf-8 -*-
"""门控 v12 增量微调：从 ns_cnn_v11.pt 出发，hard_cases + 最新负样本。

- 正样本：正样本/tags.json + hard_cases/labels.json 修正框（仅进训练集）
- 负样本：shoe_det_v4 扫描负样本清单挖误检框（与 v11 一致）
- 小学习率（默认 2e-5）微调 10 轮，强制 workers=0
- 输出 ns_cnn_v12.pt + 面板 eval JSON（old/new + validated）
"""
import argparse
import gc
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import flagship_gate_v11 as fg
from model_cleanup import prune_models


def log(*a, **k):
    k.setdefault("flush", True)
    print(*a, **k)


def load_focus_neg(path):
    """定向负样本：目录、JSON 列表或单张图片。"""
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    if p.is_dir():
        return sorted([x for x in p.iterdir()
                       if x.is_file() and x.suffix.lower() in fg.EXTS])
    if p.suffix.lower() == ".json":
        data = fg.load_json(p)
        items = data if isinstance(data, list) else (data.get("items") or [])
        out = []
        for x in items:
            q = Path(str(x))
            if not q.is_absolute():
                q = p.parent / q
            if q.exists():
                out.append(q)
        return out
    return [p]


def add_hard_cases(mask4=True):
    """把 hard_cases 修正框裁成门控正样本，仅加入训练集。"""
    hf = fg.WORK / "hard_cases" / "labels.json"
    items = (fg.load_json(hf) or {}).get("items") or []
    added = 0
    skipped = 0
    root = fg.GATE_DIR / "pos" / "train"
    root.mkdir(parents=True, exist_ok=True)
    meta = fg.load_meta(root) if mask4 else {}
    for hc in items:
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
            skipped += 1
            continue
        try:
            im = fg.load_rgb(cand)
        except Exception:
            skipped += 1
            continue
        for b in hc.get("boxes") or []:
            try:
                c = fg.crop_det(im, b)
            except Exception:
                continue
            if c.width < 8 or c.height < 8:
                continue
            fname = f"h{added:06d}.jpg"
            if mask4:
                fg.save_ctx224(im, b, root / fname, meta)
            else:
                fg.save224(c, root / fname)
            added += 1
    if mask4:
        fg.save_meta(root, meta)
    log(f"GATE_HARD_CASES added={added} skipped={skipped}")
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", required=True)
    ap.add_argument("--neg", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-json", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--focus-neg", default="",
                    help="水龙头等定向负样本目录 / JSON 列表 / 单图")
    ap.add_argument("--focus-neg-copies", type=int, default=8,
                    help="定向负样本重复采样次数")
    ap.add_argument("--e2e-image", default="",
                    help="端到端水龙头拒识自检原图")
    ap.add_argument("--det", default=str(fg.MODELS / "shoe_det_v4.pt"),
                    help="挖负样本使用的检测器")
    ap.add_argument("--e2e-det", default=str(fg.MODELS / "shoe_det_v4.pt"),
                    help="端到端自检使用的检测器")
    ap.add_argument("--from-imagenet", action="store_true",
                    help="从 ImageNet 预训练 ResNet-50 重新训练（不加载 base 权重）")
    ap.add_argument("--min-balanced-acc", type=float, default=0.0,
                    help="平衡准确率绝对下限（如 0.975）")
    ap.add_argument("--min-pos-recall", type=float, default=0.0,
                    help="正样本召回绝对下限（如 0.99）")
    ap.add_argument("--thr-min-recall", type=float, default=0.985,
                    help="阈值扫描时要求的最低正样本召回")
    ap.add_argument("--resume", action="store_true",
                    help="从断点检查点恢复训练（跳过重建数据集）")
    ap.add_argument("--ckpt", default="",
                    help="断点检查点路径（默认保存在 eval JSON 同目录）")
    args = ap.parse_args()
    args.workers = max(0, int(args.workers))

    # 阶段1人工复核闸门：存在暂停标记时立即退出，等待确认使用 v4 还是 v5
    hold = fg.WORK / "gate_hold.flag"
    if hold.exists():
        log(f"GATE_HOLD {hold} 已暂停：等待人工复核阶段1检测器结果")
        raise SystemExit(3)

    torch.set_num_threads(4)
    random.seed(fg.SEED)
    np.random.seed(fg.SEED)
    torch.manual_seed(fg.SEED)
    fg.POS = Path(args.pos).parent
    fg.GATE_DIR.mkdir(parents=True, exist_ok=True)

    split = fg.load_json(fg.SPLIT_F)
    val_rels = set(split.get("pos_val") or [])
    if not val_rels:
        raise SystemExit("缺少 flagship_split.json")
    pos_rows = fg.load_json(Path(args.pos))
    neg_root = Path(args.neg).parent
    neg_manifest = fg.load_json(Path(args.neg))
    neg_rows = [r for r in neg_manifest
                if (neg_root / r).exists()
                and (neg_root / r).suffix.lower() in fg.EXTS]
    frozen_neg_val = set(split.get("neg_val") or [])
    if frozen_neg_val:
        neg_val_rels = {r for r in neg_rows if r in frozen_neg_val}
        log(f"GATE_NEG_VAL_FROZEN total={len(neg_rows)} val={len(neg_val_rels)}")
    else:
        rnd = random.Random(fg.SEED)
        rnd.shuffle(neg_rows)
        n_val = max(1, int(round(len(neg_rows) * fg.VAL_RATIO)))
        neg_val_rels = set(neg_rows[:n_val])

    base = Path(args.base)
    if not base.exists():
        raise SystemExit(f"缺少起点权重 {base}")
    det_path = Path(args.det)
    if not det_path.exists():
        raise SystemExit(f"缺少检测器 {det_path}，无法挖负样本")

    mode_tag = "retrain" if args.from_imagenet else "finetune"
    ckpt_path = Path(args.ckpt) if args.ckpt else (
        Path(args.eval_json).with_name(f"gate_last_ckpt_{mode_tag}.pt")
    )
    ckpt_meta_path = ckpt_path.with_suffix(".json")
    root = fg.GATE_DIR
    focus_files = load_focus_neg(args.focus_neg)
    focus_added = 0
    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"断点续训失败：缺少 {ckpt_path}")
        log(f"GATE_RESUME ckpt={ckpt_path} 跳过重建数据集")
    else:
        fg.build_pos(pos_rows, val_rels, mask4=True)
        add_hard_cases(mask4=True)
        # 传入清单条目：有手工画框的负样本优先按框裁切，没有画框的用检测器重挖
        fg.mine_negatives({r: (neg_manifest.get(r) or {}) for r in neg_rows},
                          neg_val_rels, det_path, mask4=True, pos_val_rels=val_rels)
        # 同图难负样本：正样本训练集中的低IoU误检框 + 真鞋旁错位框
        fg.mine_pos_hard_negatives(pos_rows, val_rels, det_path, mask4=True, max_shift=400)

        # 定向水龙头负样本：与正常负样本/推理保持一致的 2x 上下文 + 4 通道框掩码分布，仅进训练集
        focus_copies = max(1, int(args.focus_neg_copies)) if focus_files else 0
        focus_meta = fg.load_meta(root / "neg" / "train") if focus_files else None
        focus_det_boxes = 0
        focus_fallback_imgs = 0
        if focus_files:
            focus_det = fg.YOLO(str(det_path))
            try:
                for fp in focus_files:
                    try:
                        fim = fg.load_rgb(fp)
                    except Exception:
                        continue
                    src_im = fim
                    boxes = []
                    try:
                        res = focus_det.predict(
                            [str(fp)], conf=fg.DET_CONF, iou=fg.DET_IOU,
                            imgsz=fg.DET_IMGSZ, verbose=False)[0]
                        if res is not None and res.boxes is not None and len(res.boxes) > 0:
                            det_im = fg.Image.fromarray(res.orig_img[..., ::-1])
                            arr = [{"box": b.xyxy[0].tolist(), "conf": float(b.conf)}
                                   for b in res.boxes]
                            arr = fg.suppress_contained(arr)
                            for d in arr:
                                try:
                                    c = fg.crop_det(det_im, d["box"])
                                except Exception:
                                    continue
                                if c.width >= 8 and c.height >= 8:
                                    boxes.append(d["box"])
                            if boxes:
                                src_im = det_im
                    except Exception as e:
                        log(f"GATE_FOCUS_DET_FALLBACK {fp.name}: {e}")
                    if boxes:
                        focus_det_boxes += len(boxes)
                    else:
                        # 检测器未检出框（或输入已是局部裁切图）时，使用中心 0.5×0.5 框配合 2x 上下文，
                        # 保留整图视觉信息的同时与正常 save_ctx224 的中心框掩码分布一致，避免全 1 掩码捷径
                        w, h = src_im.size
                        boxes = [[0.25 * w, 0.25 * h, 0.75 * w, 0.75 * h]]
                        focus_fallback_imgs += 1
                    for b in boxes:
                        for _ in range(focus_copies):
                            fname = f"f{focus_added:06d}.jpg"
                            fg.save_ctx224(src_im, b, root / "neg" / "train" / fname, focus_meta)
                            focus_added += 1
            finally:
                del focus_det
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if focus_meta is not None and focus_added:
            fg.save_meta(root / "neg" / "train", focus_meta)
        log(f"GATE_FOCUS_NEG files={len(focus_files)} det_boxes={focus_det_boxes} "
            f"fallback_imgs={focus_fallback_imgs} copies={focus_added} "
            f"per_file={focus_copies}")
    pos_tr = sorted((root / "pos" / "train").glob("*.jpg"))
    pos_va = sorted((root / "pos" / "val").glob("*.jpg"))
    neg_tr = sorted((root / "neg" / "train").glob("*.jpg"))
    neg_va = sorted((root / "neg" / "val").glob("*.jpg"))
    if not pos_tr or not pos_va or not neg_tr or not neg_va:
        raise SystemExit("门控数据集为空")
    pos_tr_meta_raw = fg.load_meta(root / "pos" / "train")
    neg_tr_meta_raw = fg.load_meta(root / "neg" / "train")
    pos_va_meta = fg.load_meta(root / "pos" / "val")
    neg_va_meta = fg.load_meta(root / "neg" / "val")
    train_meta = {}
    for p in pos_tr:
        if p.name in pos_tr_meta_raw:
            train_meta[str(p)] = pos_tr_meta_raw[p.name]
    for p in neg_tr:
        if p.name in neg_tr_meta_raw:
            train_meta[str(p)] = neg_tr_meta_raw[p.name]
    log(f"GATE_FINETUNE_DATASET pos_train={len(pos_tr)} pos_val={len(pos_va)} "
        f"neg_train={len(neg_tr)} neg_val={len(neg_va)} mask4=True")
    train_items = [(p, 0.0) for p in pos_tr] + [(p, 1.0) for p in neg_tr]
    random.Random(fg.SEED).shuffle(train_items)

    ck = torch.load(base, map_location="cpu", weights_only=False)
    if ck.get("arch") not in (None, "resnet50"):
        raise SystemExit(f"起点权重架构不匹配: {ck.get('arch')}")
    # 现役基线指标（按基线原生输入格式在同批验证框上同台对比）
    old_thr = float(ck.get("thr", 0.36))
    base_input = ck.get("input", "crop224")
    base_is_mask4 = (base_input == fg.GATE_MASK4_INPUT)
    base_model = fg.build_gate_resnet50(in_ch=(4 if base_is_mask4 else 3), weights=None)
    base_model.load_state_dict(ck["model"])
    base_model = base_model.to("cuda")
    if base_is_mask4:
        old = fg.metrics_at(base_model, pos_va, neg_va, old_thr,
                            mask4=True, pos_meta=pos_va_meta, neg_meta=neg_va_meta)
    else:
        pos_va_leg = sorted((root / "pos" / "val_legacy").glob("*.jpg")) or pos_va
        neg_va_leg = sorted((root / "neg" / "val_legacy").glob("*.jpg")) or neg_va
        old = fg.metrics_at(base_model, pos_va_leg, neg_va_leg, old_thr, mask4=False)
    old["model"] = base.name
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.from_imagenet:
        from torchvision.models import ResNet50_Weights
        model = fg.build_gate_resnet50(in_ch=4, weights=ResNet50_Weights.IMAGENET1K_V2)
        log("GATE_INIT from ImageNet ResNet-50 (IMAGENET1K_V2, 4ch Box-Mask)")
    else:
        model = fg.build_gate_resnet50(in_ch=4, weights=None)
        sd = dict(ck["model"])
        if not base_is_mask4 and "conv1.weight" in sd and sd["conv1.weight"].shape[1] == 3:
            w3 = sd["conv1.weight"]
            w4 = torch.zeros((w3.shape[0], 4, w3.shape[2], w3.shape[3]), dtype=w3.dtype)
            w4[:, :3].copy_(w3)
            sd["conv1.weight"] = w4
            log("GATE_INIT upgraded 3ch base -> 4ch Box-Mask")
        model.load_state_dict(sd)
    model = model.to("cuda")
    dev = next(model.parameters()).device
    del ck
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 注意：train_items 中 y=0 是正样本(鞋)，y=1 是负样本(非鞋)；
    # 用 WeightedRandomSampler 将每批正负比例拉到约 2:1，避免 pos_weight 叠加导致概率漂移
    neg_sample_w = max(1.0, min(12.0, (len(pos_tr) / max(len(neg_tr), 1)) * 0.5))
    sample_weights = [neg_sample_w if y > 0.5 else 1.0 for _, y in train_items]
    sampler = torch.utils.data.WeightedRandomSampler(
        sample_weights, num_samples=len(train_items), replacement=True)
    neg_w = 1.0
    log(f"GATE_SAMPLER neg_sample_w={neg_sample_w:.4f} neg_pos_weight={neg_w:.4f} "
        f"(pos_tr={len(pos_tr)}, neg_tr={len(neg_tr)})")
    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    dl = fg.DataLoader(fg.GateSet(train_items, True, mask4=True, meta_map=train_meta),
                       batch_size=args.batch, sampler=sampler,
                       num_workers=args.workers, pin_memory=True, drop_last=True)
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = best_state = None
    start_ep = 1
    total_epochs = args.epochs
    epoch_f = Path(args.eval_json).with_name(
        Path(args.eval_json).stem + "_epochs.jsonl")
    sel_metric_ver = "best_ba_strict_0.05_0.80_wrs2to1_mask4"
    cur_data_counts = {"pos_tr": len(pos_tr), "pos_va": len(pos_va),
                       "neg_tr": len(neg_tr), "neg_va": len(neg_va)}
    if args.resume:
        rck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ck_metric = rck.get("sel_metric")
        ck_w = rck.get("neg_pos_weight")
        ck_det = rck.get("det_name")
        ck_counts = rck.get("data_counts")
        if ck_metric != sel_metric_ver:
            raise SystemExit(f"断点续训已中止：检查点选模口径不一致 ({ck_metric} != {sel_metric_ver})，请重新开始训练")
        if ck_w is None or abs(float(ck_w) - neg_w) > 1e-3:
            raise SystemExit(f"断点续训已中止：检查点 neg_pos_weight 不一致 ({ck_w} != {neg_w:.4f})，请重新开始训练")
        if ck_det and ck_det != det_path.name:
            raise SystemExit(f"断点续训已中止：检查点检测器不一致 ({ck_det} != {det_path.name})，请重新开始训练")
        if ck_counts and ck_counts != cur_data_counts:
            raise SystemExit(f"断点续训已中止：检查点数据集规模不一致 ({ck_counts} != {cur_data_counts})，请重新开始训练")
        model.load_state_dict(rck["model"])
        opt.load_state_dict(rck["optimizer"])
        sched.load_state_dict(rck["scheduler"])
        if "scaler" in rck:
            try:
                scaler.load_state_dict(rck["scaler"])
            except Exception:
                pass
        best = rck.get("best")
        best_state = rck.get("best_state")
        total_epochs = int(rck.get("total_epochs") or args.epochs)
        start_ep = int(rck.get("epoch", 0)) + 1
        args.epochs = total_epochs
        log(f"GATE_RESUME_LOADED start_ep={start_ep}/{total_epochs} best={best}")
    else:
        try:
            epoch_f.parent.mkdir(parents=True, exist_ok=True)
            epoch_f.write_text("", encoding="utf-8")
        except OSError:
            pass
    t0 = time.time()
    for ep in range(start_ep, total_epochs + 1):
        model.train()
        tot = n = 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                y = y * 0.98 + 0.01
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()) * len(x)
            n += len(x)
        sched.step()
        sp_e = fg.scores(model, pos_va, mask4=True, meta_map=pos_va_meta)
        sn_e = fg.scores(model, neg_va, mask4=True, meta_map=neg_va_meta)
        pr50 = float((sp_e < 0.5).mean()) if len(sp_e) else 0.0
        nb50 = float((sn_e >= 0.5).mean()) if len(sn_e) else 0.0
        ba50 = (pr50 + nb50) / 2
        e_cands = []
        for _t in np.arange(0.05, 0.96, 0.01):
            _pr = float((sp_e < _t).mean()) if len(sp_e) else 0.0
            _nb = float((sn_e >= _t).mean()) if len(sn_e) else 0.0
            e_cands.append((round(float(_t), 2), _pr, _nb, (_pr + _nb) / 2))
        e_ok_80 = [c for c in e_cands if c[1] >= args.thr_min_recall and c[0] <= 0.80]
        e_ok = e_ok_80 or [c for c in e_cands if c[1] >= args.thr_min_recall]
        e_best = max(e_ok or e_cands, key=lambda c: (c[3], c[1], c[2]))
        if e_ok_80:
            sel_score = e_best[3]
        elif e_ok:
            sel_score = e_best[3] * 0.95
        else:
            sel_score = ba50 * 0.8
        row = {"epoch": ep, "total": total_epochs,
               "loss": round(tot / max(n, 1), 4),
               "lr": float(opt.param_groups[0]["lr"]),
               "pos_recall": round(pr50, 4),
               "neg_block": round(nb50, 4),
               "balanced_acc": round(ba50, 4),
               "best_thr": e_best[0],
               "best_ba": round(e_best[3], 4)}
        log(f"GATE_FINETUNE_EPOCH {ep}/{total_epochs} "
            f"loss={row['loss']:.4f} "
            f"lr={row['lr']:.2e} "
            f"ba@0.5={row['balanced_acc']:.4f} "
            f"P_recall={row['pos_recall']:.4f} "
            f"N_block={row['neg_block']:.4f} "
            f"best_ba={row['best_ba']:.4f}@{row['best_thr']:.2f}")
        try:
            with epoch_f.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass
        if best is None or sel_score > best:
            best = sel_score
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        try:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ck = ckpt_path.with_suffix(".pt.tmp")
            torch.save({
                "arch": "resnet50",
                "epoch": ep,
                "total_epochs": total_epochs,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "best": best,
                "best_state": best_state,
                "mode": mode_tag,
                "base": base.name,
                "out": Path(args.out).name,
                "sel_metric": sel_metric_ver,
                "neg_pos_weight": round(float(neg_w), 6),
                "det_name": det_path.name,
                "data_counts": cur_data_counts,
                "updated_at": time.time(),
            }, tmp_ck)
            tmp_ck.replace(ckpt_path)
            ckpt_meta_path.write_text(json.dumps({
                "epoch": ep, "total": total_epochs,
                "mode": mode_tag, "base": base.name,
                "out": Path(args.out).name, "updated_at": time.time(),
            }, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            log(f"GATE_CKPT_SAVE_SKIP {e}")
    if best_state is not None:
        model.load_state_dict(best_state)
    sp = fg.scores(model, pos_va, mask4=True, meta_map=pos_va_meta)
    sn = fg.scores(model, neg_va, mask4=True, meta_map=neg_va_meta)
    cands = []
    for thr in np.arange(0.05, 0.96, 0.01):
        pr = float((sp < thr).mean()) if len(sp) else 0.0
        nb = float((sn >= thr).mean()) if len(sn) else 0.0
        cands.append((round(float(thr), 2), pr, nb, (pr + nb) / 2))
    ok = [c for c in cands if c[1] >= args.thr_min_recall and c[0] <= 0.80]
    if not ok:
        ok = [c for c in cands if c[1] >= args.thr_min_recall]
    best_c = max(ok or cands, key=lambda c: (c[3], c[1], c[2]))
    thr = best_c[0]
    new = fg.metrics_at(model, pos_va, neg_va, thr,
                        mask4=True, pos_meta=pos_va_meta, neg_meta=neg_va_meta)

    def load_gate(weights):
        w_ck = torch.load(weights, map_location="cpu", weights_only=False)
        g_in = w_ck.get("input", "crop224")
        g = fg.build_gate_resnet50(
            in_ch=(4 if g_in == fg.GATE_MASK4_INPUT else 3), weights=None)
        g.load_state_dict(w_ck["model"])
        g = g.to("cuda")
        return g, float(w_ck.get("thr", 0.36)), g_in

    def e2e_gate(gate_model, gate_thr, tag, gate_input="crop224"):
        """v4 检测 → 门控逐框打分：右侧水龙头必须全部被拒，左侧真鞋保留 1。"""
        if not args.e2e_image:
            return {"enabled": False, "passed": True}
        p = Path(args.e2e_image)
        if not p.exists():
            return {"enabled": True, "passed": False, "error": "missing",
                    "image": str(p)}
        det = fg.YOLO(str(Path(args.e2e_det)))
        res = det.predict([str(p)], conf=0.20, iou=0.45, imgsz=1280,
                          verbose=False)[0]
        W = int(res.orig_img.shape[1])
        dets = []
        if res.boxes is not None:
            for b in res.boxes:
                dets.append({"box": [float(v) for v in b.xyxy[0].tolist()],
                             "conf": float(b.conf)})
        dets = fg.suppress_contained(dets)
        im = fg.Image.fromarray(res.orig_img[..., ::-1])
        use_m4 = (gate_input == fg.GATE_MASK4_INPUT)
        kept = []
        with tempfile.TemporaryDirectory() as td:
            files, meta, m_map = [], [], {}
            for i, d in enumerate(dets):
                try:
                    c = fg.crop_det(im, d["box"])
                except Exception:
                    continue
                fp = Path(td) / f"c{i}.jpg"
                if use_m4:
                    fg.save_ctx224(im, d["box"], fp, m_map)
                else:
                    fg.save224(c, fp)
                files.append(fp)
                meta.append(d)
            sc = fg.scores(gate_model, files, mask4=use_m4, meta_map=m_map) if files else []
            for d, s in zip(meta, sc):
                keep = float(s) < gate_thr
                cx = (d["box"][0] + d["box"][2]) / 2
                item = {"box": [round(v, 1) for v in d["box"]],
                        "det_conf": round(d["conf"], 4),
                        "gate": round(float(s), 4),
                        "kept": bool(keep),
                        "side": "L" if cx <= W * 0.5 else "R"}
                if keep:
                    kept.append(item)
        left = [x for x in kept if x["side"] == "L"]
        right = [x for x in kept if x["side"] == "R"]
        passed = len(right) == 0 and len(left) == 1
        return {"enabled": True, "tag": tag, "image": str(p), "width": W,
                "threshold": gate_thr, "detections": len(dets),
                "kept": kept, "left_kept": len(left),
                "right_kept": len(right), "passed": bool(passed)}

    old_model, old_gate_thr, old_gate_input = load_gate(base)
    e2e_old = e2e_gate(old_model, old_gate_thr, "base", old_gate_input)
    log(f"GATE_E2E_OLD {json.dumps(e2e_old, ensure_ascii=False)}")
    del old_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    e2e_new = e2e_gate(model, thr, "new", fg.GATE_MASK4_INPUT)
    log(f"GATE_E2E_NEW {json.dumps(e2e_new, ensure_ascii=False)}")

    old_flat = {"pos_recall": old["pos_recall"],
                "neg_block": old["neg_block"],
                "balanced_acc": old["balanced_acc"]}
    new_flat = {"pos_recall": new["pos_recall"],
                "neg_block": new["neg_block"],
                "balanced_acc": new["balanced_acc"]}
    req_recall = args.min_pos_recall if args.min_pos_recall > 0 else 0.985
    metric_ok = (new_flat["pos_recall"] >= req_recall
                 and new_flat["balanced_acc"] >= old_flat["balanced_acc"] - 0.005
                 and (args.min_balanced_acc <= 0
                      or new_flat["balanced_acc"] >= args.min_balanced_acc))
    e2e_ok = (not e2e_new.get("enabled")) or bool(e2e_new.get("passed"))
    validated = bool(metric_ok and e2e_ok)
    reason = (f"留出集 {'通过' if metric_ok else '未通过'}"
              f"（BA={new_flat['balanced_acc']:.4f}，"
              f"召回={new_flat['pos_recall']:.4f}）；"
              f"水龙头端到端 {'通过' if e2e_ok else '未通过'}")

    # 未通过时绝不覆盖现役 out，保留 _unverified 供排查
    if best_state is None:
        best_state = {k: v.detach().cpu().clone()
                      for k, v in model.state_dict().items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = out if validated else out.with_name(
        f"{out.stem}_unverified{out.suffix}")
    torch.save({"model": best_state, "arch": "resnet50", "input": fg.GATE_MASK4_INPUT,
                "thr": thr, "metrics": new, "trained_from": base.name}, saved)
    log(f"GATE_FINETUNE_SAVE validated={validated} saved={saved} out={out}")
    for _p in (ckpt_path, ckpt_meta_path):
        try:
            if _p.exists():
                _p.unlink()
        except OSError:
            pass
    try:
        log("MODEL_CLEANUP", json.dumps(prune_models(), ensure_ascii=False))
    except Exception as e:
        log(f"MODEL_CLEANUP_SKIP {e}")

    result = {"target": "gate", "base": str(base), "weights": str(saved),
              "target_out": str(out), "saved_to_out": bool(validated),
              "epochs": args.epochs, "lr": args.lr, "workers": args.workers,
              "from_imagenet": bool(args.from_imagenet),
              "det": str(det_path), "e2e_det": str(args.e2e_det),
              "min_balanced_acc": args.min_balanced_acc,
              "min_pos_recall": args.min_pos_recall,
              "thr": thr, "old": old_flat, "new": new_flat,
              "validated": validated, "reason": reason,
              "metric_ok": bool(metric_ok), "e2e_ok": bool(e2e_ok),
              "e2e": {"old": e2e_old, "new": e2e_new},
              "data": {"pos_train": len(pos_tr), "pos_val": len(pos_va),
                       "neg_train": len(neg_tr), "neg_val": len(neg_va),
                       "focus_neg_files": len(focus_files),
                       "focus_neg_copies": focus_added},
              "elapsed_min": round((time.time() - t0) / 60, 1)}
    ep = Path(args.eval_json)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    log("GATE_FINETUNE_RESULT",
        json.dumps({"old": old_flat, "new": new_flat, "thr": thr,
                    "validated": validated, "e2e_new": e2e_new,
                    "saved": str(saved)}, ensure_ascii=False))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
