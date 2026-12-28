# -*- coding: utf-8 -*-
"""使用 Web 正负样本清单微调或重训门控，按固定留出集指标验收。"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import flagship_gate_v11 as fg
from model_cleanup import prune_models
import pos_manifest as pm
from pos_manifest import TRAIN_DATA_SOURCE, checkpoint_uses_sample_manifests


def log(*a, **k):
    k.setdefault("flush", True)
    print(*a, **k)


def log_nonfinite(message, **details):
    log("GATE_NONFINITE", json.dumps(
        {"message": message, **details}, ensure_ascii=False, allow_nan=False))


def _is_fused_adamw_ckpt(rck) -> bool:
    if not isinstance(rck, dict):
        return False
    mode = rck.get("optimizer_mode")
    if isinstance(mode, str) and mode == "fused":
        return True
    if rck.get("fused_adamw") is True:
        return True
    opt_state = rck.get("optimizer")
    if isinstance(opt_state, dict):
        groups = opt_state.get("param_groups")
        if isinstance(groups, list) and any(
            isinstance(g, dict) and bool(g.get("fused", False)) for g in groups
        ):
            return True
    return False


def _default_det_path() -> str:
    act = fg.MODELS / "active_models.json"
    if act.is_file():
        try:
            name = str(json.loads(act.read_text(encoding="utf-8")).get("det") or "").strip()
            if name:
                return str(fg.MODELS / name)
        except Exception:
            pass
    return str(fg.MODELS / "shoe_det_v7.pt")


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
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2,
                    help="训练与验证读盘工作线程数（须为正整数，默认 2）")
    ap.add_argument("--det", default=_default_det_path(),
                    help="挖负样本使用的检测器")
    # 旧的训练启动器仍可能传入已废弃的自检参数。
    ap.add_argument("--e2e-image", help=argparse.SUPPRESS)
    ap.add_argument("--e2e-det", help=argparse.SUPPRESS)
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
    ap.add_argument("--build-only", action="store_true",
                    help="只构建/复用数据集并做校验，不进入训练")
    ap.add_argument("--rebuild", action="store_true",
                    help="强制重建门控数据集缓存")
    ap.add_argument("--smoke", action="store_true",
                    help="使用独立 smoke 缓存目录做小样本验证")
    args = ap.parse_args()
    args.workers = int(args.workers)
    if args.workers <= 0:
        raise SystemExit("--workers 必须为正整数（常规训练启用 persistent_workers，默认 2）")

    torch.set_num_threads(4)
    random.seed(fg.SEED)
    np.random.seed(fg.SEED)
    torch.manual_seed(fg.SEED)
    fg.POS = Path(args.pos).parent
    neg_root = Path(args.neg).parent
    fg.NEG = neg_root
    root = fg.gate_dataset_dir(smoke=args.smoke)
    root.mkdir(parents=True, exist_ok=True)

    split = pm.load_split_or_db(fg.SPLIT_F, db_path=args.db)
    val_rels = set(split.get("pos_val") or [])
    if not val_rels:
        raise SystemExit("缺少固定验证集切分（val_splits / flagship_split.json）")
    pos_rows = pm.load_manifest_or_db(args.pos, "pos", db_path=args.db)
    neg_manifest = pm.load_manifest_or_db(args.neg, "neg", db_path=args.db)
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
    if args.smoke:
        pos_val_pick = [r for r in pos_rows if r in val_rels][:8]
        pos_tr_pick = [r for r in pos_rows if r not in val_rels][:24]
        pos_rows = {r: pos_rows[r] for r in (pos_tr_pick + pos_val_pick)}
        neg_val_pick = [r for r in neg_rows if r in neg_val_rels][:8]
        neg_tr_pick = [r for r in neg_rows if r not in neg_val_rels][:24]
        neg_rows = neg_tr_pick + neg_val_pick
        neg_val_rels = {r for r in neg_rows if r in neg_val_rels}
        args.epochs = min(args.epochs, 1)
    neg_map = {r: (neg_manifest.get(r) or {}) for r in neg_rows}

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
    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"断点续训失败：缺少 {ckpt_path}")
        if not checkpoint_uses_sample_manifests(ckpt_path):
            raise SystemExit("旧断点无法确认只使用样本清单，请重新开始门控训练")
        rck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if _is_fused_adamw_ckpt(rck):
            raise SystemExit("断点续训已中止：检测到旧版 fused AdamW 实验断点，现已统一使用标准 AdamW，请从底座权重开启新任务")
        if rck.get("data_source") != TRAIN_DATA_SOURCE:
            raise SystemExit("断点数据来源不匹配，请重新开始门控训练")
        if rck.get("det_name") and rck["det_name"] != det_path.name:
            raise SystemExit(f"断点续训已中止：检查点检测器不一致 ({rck['det_name']} != {det_path.name})，请重新开始训练")
        cache_info = fg.inspect_gate_cache(root, mask4=True)
        ck_ds_fp = rck.get("dataset_fingerprint")
        if ck_ds_fp:
            if not cache_info.get("valid"):
                raise SystemExit(f"断点续训已中止：当前门控数据集缓存不完整 ({cache_info.get('reason')})，请重新开始训练")
            if cache_info.get("cache_version") != ck_ds_fp:
                raise SystemExit("断点续训已中止：检查点数据集缓存指纹与当前缓存不一致，请重新开始训练")
        log(f"GATE_RESUME ckpt={ckpt_path} cache_valid={cache_info.get('valid')} 跳过重建数据集")
    else:
        cache_info = fg.prepare_gate_dataset(
            pos_rows, val_rels, neg_map, neg_val_rels, det_path,
            mask4=True, max_shift=(40 if args.smoke else 400),
            smoke=args.smoke, rebuild=args.rebuild, dataset_dir=root,
        )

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
        f"neg_train={len(neg_tr)} neg_val={len(neg_va)} mask4=True "
        f"cache_reused={bool(cache_info.get('reused'))}")
    if args.build_only:
        log(f"GATE_BUILD_ONLY_DONE dir={root} cache_version={cache_info.get('cache_version', '')[:25]}")
        return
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
    use_amp = torch.cuda.is_available()
    use_bf16 = use_amp and torch.cuda.is_bf16_supported(including_emulation=False)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if base_is_mask4:
        old = fg.metrics_at(base_model, pos_va, neg_va, old_thr,
                            mask4=True, pos_meta=pos_va_meta, neg_meta=neg_va_meta,
                            amp_dtype=amp_dtype, workers=args.workers)
    else:
        pos_va_leg = sorted((root / "pos" / "val_legacy").glob("*.jpg")) or pos_va
        neg_va_leg = sorted((root / "neg" / "val_legacy").glob("*.jpg")) or neg_va
        old = fg.metrics_at(base_model, pos_va_leg, neg_va_leg, old_thr,
                            mask4=False, amp_dtype=amp_dtype, workers=args.workers)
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
                       num_workers=args.workers, pin_memory=True, drop_last=True,
                       persistent_workers=True)
    amp_label = ("bf16" if amp_dtype == torch.bfloat16 else "fp16") if use_amp else False
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    best = best_state = None
    start_ep = 1
    total_epochs = args.epochs
    epoch_f = Path(args.eval_json).with_name(
        Path(args.eval_json).stem + "_epochs.jsonl")
    sel_metric_ver = "best_ba_strict_0.05_0.80_wrs2to1_mask4"
    cur_data_counts = {"pos_tr": len(pos_tr), "pos_va": len(pos_va),
                       "neg_tr": len(neg_tr), "neg_va": len(neg_va)}
    if args.resume:
        ck_metric = rck.get("sel_metric")
        ck_w = rck.get("neg_pos_weight")
        ck_counts = rck.get("data_counts")
        if ck_metric != sel_metric_ver:
            raise SystemExit(f"断点续训已中止：检查点选模口径不一致 ({ck_metric} != {sel_metric_ver})，请重新开始训练")
        if ck_w is None or abs(float(ck_w) - neg_w) > 1e-3:
            raise SystemExit(f"断点续训已中止：检查点 neg_pos_weight 不一致 ({ck_w} != {neg_w:.4f})，请重新开始训练")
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
    log(f"GATE_AMP mode={amp_label} workers={args.workers} persistent_workers=True")
    t0 = time.time()
    for ep in range(start_ep, total_epochs + 1):
        model.train()
        tot = n = 0
        for batch_i, (x, y) in enumerate(dl, 1):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                y = y * 0.98 + 0.01
                loss = crit(model(x), y)
            if not torch.isfinite(loss).all().item():
                message = f"门控第 {ep} 轮第 {batch_i} 批损失包含 NaN/Inf，训练已中止"
                log_nonfinite(
                    message, phase="train", epoch=ep, batch=batch_i,
                    loss=f"{float(loss.detach()):.7g}", amp=amp_label,
                    grad_scale=f"{scaler.get_scale():.7g}" if scaler.is_enabled() else None,
                    lr=[f"{float(g['lr']):.7g}" for g in opt.param_groups],
                )
                raise FloatingPointError(message)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach()) * len(x)
            n += len(x)
        sched.step()
        sp_e = fg.scores(model, pos_va, mask4=True, meta_map=pos_va_meta, amp_dtype=amp_dtype, workers=args.workers)
        sn_e = fg.scores(model, neg_va, mask4=True, meta_map=neg_va_meta, amp_dtype=amp_dtype, workers=args.workers)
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
                "dataset_fingerprint": cache_info.get("cache_version", ""),
                "dataset_inputs_fp": cache_info.get("inputs_fingerprint", ""),
                "dataset_files_fp": cache_info.get("files_fingerprint", ""),
                "data_source": TRAIN_DATA_SOURCE,
                "updated_at": time.time(),
            }, tmp_ck)
            tmp_ck.replace(ckpt_path)
            ckpt_meta_path.write_text(json.dumps({
                "epoch": ep, "total": total_epochs,
                "data_source": TRAIN_DATA_SOURCE,
                "dataset_fingerprint": cache_info.get("cache_version", ""),
                "mode": mode_tag, "base": base.name,
                "out": Path(args.out).name, "updated_at": time.time(),
            }, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            log(f"GATE_CKPT_SAVE_SKIP {e}")
    del dl
    if best_state is not None:
        model.load_state_dict(best_state)
    sp = fg.scores(model, pos_va, mask4=True, meta_map=pos_va_meta, amp_dtype=amp_dtype, workers=args.workers)
    sn = fg.scores(model, neg_va, mask4=True, meta_map=neg_va_meta, amp_dtype=amp_dtype, workers=args.workers)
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
    new = fg.metrics_from_scores(sp, sn, thr)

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
    validated = bool(metric_ok)
    reason = (f"留出集 {'通过' if metric_ok else '未通过'}"
              f"（BA={new_flat['balanced_acc']:.4f}，"
              f"召回={new_flat['pos_recall']:.4f}）")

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
              "persistent_workers": True,
              "from_imagenet": bool(args.from_imagenet),
              "det": str(det_path),
              "min_balanced_acc": args.min_balanced_acc,
              "min_pos_recall": args.min_pos_recall,
              "thr": thr, "old": old_flat, "new": new_flat,
              "validated": validated, "reason": reason,
              "metric_ok": bool(metric_ok),
              "data": {"pos_train": len(pos_tr), "pos_val": len(pos_va),
                       "neg_train": len(neg_tr), "neg_val": len(neg_va)},
              "elapsed_min": round((time.time() - t0) / 60, 1)}
    ep = Path(args.eval_json)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    log("GATE_FINETUNE_RESULT",
        json.dumps({"old": old_flat, "new": new_flat, "thr": thr,
                    "validated": validated,
                    "saved": str(saved)}, ensure_ascii=False))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
