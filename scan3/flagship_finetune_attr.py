# -*- coding: utf-8 -*-
"""属性 v12 增量微调：从 attr_cnn_v11.pt 出发，soft-h + hard_cases 2.5×。

- 数据：flagship_attr_v10.build_data（自动合并 hard_cases/labels.json，
  已有图片只提升 hard_example，不重复建档）
- 训练：全部参数小学习率（默认 2e-5）微调 15 轮，启用 --soft-h 有序软标签
- 安全：强制 workers=0，避免多进程把内存打爆
- 输出：attr_cnn_v12.pt + 面板 eval JSON（old/new + validated）
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

import classify_to_train1 as ct
import flagship_attr_v10 as fa
from model_cleanup import prune_models

HEADS = ("h", "t", "b", "fish", "g")


def log(*a, **k):
    k.setdefault("flush", True)
    print(*a, **k)


def load_rel_list(path):
    """读取新增样本清单：JSON 数组或逐行相对路径。"""
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"新增样本清单不存在: {p}")
    txt = p.read_text(encoding="utf-8")
    try:
        data = json.loads(txt)
        items = data if isinstance(data, list) else (data.get("items") or [])
    except Exception:
        items = [x.strip() for x in txt.splitlines() if x.strip()]
    return {str(x).replace("\\", "/") for x in items}


def flat_metrics(m):
    heads = m.get("heads") or {}
    out = {"tag_acc": float(m.get("tag_acc", 0.0))}
    for k in HEADS:
        out[f"{k}_acc"] = float((heads.get(k) or {}).get("acc", 0.0))
    return out


def train(args):
    torch.set_num_threads(4)
    import random
    import numpy as np
    random.seed(fa.SEED)
    np.random.seed(fa.SEED)
    torch.manual_seed(fa.SEED)

    base = Path(args.base)
    if not base.exists():
        raise SystemExit(f"缺少起点权重 {base}")
    ck = torch.load(base, map_location="cpu", weights_only=False)
    if ck.get("arch") not in (None, "convnext_base_dualpose"):
        raise SystemExit(f"起点权重架构不匹配: {ck.get('arch')}")
    thresholds = ck.get("thresholds", {"conf": 0.5, "margin": 0.05,
                                       "g": 0.5, "fish": 0.5})

    meta = fa.build_data(rebuild=False, smoke=False)
    train_items, val_items = meta["train"], meta["val"]
    if not train_items or not val_items:
        raise SystemExit("属性训练/验证集为空")
    if args.full_mode:
        new_set = set()
    else:
        new_set = load_rel_list(args.new_pos_list)
    new_hit = sum(1 for it in train_items
                  if str(it.get("rel") or "").replace("\\", "/") in new_set)
    log(f"ATTR_FINETUNE_DATA train={len(train_items)} val={len(val_items)} "
        f"hard_total={meta.get('hard_total')} "
        f"hard_cases={meta.get('hard_cases')} "
        f"skipped={meta.get('skipped')} "
        f"new_pos={len(new_set)} new_hit={new_hit} "
        f"new_w={args.new_pos_weight} hard_w={args.hard_weight} "
        f"full_mode={args.full_mode}")
    if not args.full_mode and new_set and not new_hit:
        raise SystemExit("新增正样本清单没有命中任何训练条目")

    compare_path = Path(args.compare_to) if args.compare_to else base
    if not compare_path.exists():
        raise SystemExit(f"缺少对比基线权重 {compare_path}")
    compare_ck = ck if compare_path == base else torch.load(
        compare_path, map_location="cpu", weights_only=False)

    # 同台基线单独建模型评估，绝不影响待训练模型
    base_model = fa.DualPoseAttrNet(pretrained=False)
    base_model.load_state_dict(compare_ck["model"])
    base_model = base_model.to(ct.DEV)
    old_eval = fa.evaluate(base_model, val_items, "base")
    old_flat = flat_metrics(old_eval)
    del base_model
    if compare_ck is not ck:
        del compare_ck
    log(f"ATTR_BASELINE compare_to={compare_path.name} "
        f"tag_acc={old_flat['tag_acc']:.4f}")

    if args.from_imagenet:
        log("ATTR_INIT_FROM_IMAGENET ConvNeXt-Base IMAGENET1K_V1，5 个分类头随机初始化")
        model = fa.DualPoseAttrNet(pretrained=True).to(ct.DEV)
    else:
        model = fa.DualPoseAttrNet(pretrained=False)
        model.load_state_dict(ck["model"])
        model = model.to(ct.DEV)
        log(f"ATTR_INIT_FROM_CKPT {base.name}")
    del ck
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sampler = fa.make_sampler(train_items, hard_weight=args.hard_weight,
                              new_set=new_set,
                              new_weight=args.new_pos_weight)
    dl = torch.utils.data.DataLoader(
        fa.AttrSet(train_items, True), batch_size=args.batch, sampler=sampler,
        num_workers=args.workers, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm_ep = (min(args.warmup, max(0, args.epochs - 1))
               if args.warmup >= 0 else min(2, max(0, args.epochs - 1)))
    eta_min = max(0.0, args.min_lr)
    if warm_ep > 0:
        warm = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1,
                                                 total_iters=warm_ep)
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, args.epochs - warm_ep), eta_min=eta_min)
        sched = torch.optim.lr_scheduler.SequentialLR(
            opt, [warm, cos], milestones=[warm_ep])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, args.epochs), eta_min=eta_min)
    log(f"ATTR_SCHED lr={args.lr} warmup={warm_ep} epochs={args.epochs} "
        f"eta_min={eta_min} from_imagenet={args.from_imagenet}")
    mode_tag = "retrain" if args.from_imagenet else "finetune"
    ckpt_path = Path(args.ckpt) if args.ckpt else (
        Path(args.eval_json).with_name(f"attr_last_ckpt_{mode_tag}.pt")
    )
    ckpt_meta_path = ckpt_path.with_suffix(".json")
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = best_state = None
    best_ep = 0
    start_ep = 1
    total_epochs = args.epochs
    epoch_f = Path(args.eval_json).with_name(
        Path(args.eval_json).stem + "_epochs.jsonl")
    cur_data_counts = {"train": len(train_items), "val": len(val_items)}
    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"断点续训失败：缺少 {ckpt_path}")
        rck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ck_mode = rck.get("mode")
        ck_base = rck.get("base")
        ck_counts = rck.get("data_counts")
        if ck_mode and ck_mode != mode_tag:
            raise SystemExit(f"断点续训已中止：检查点模式不一致 ({ck_mode} != {mode_tag})，请重新开始训练")
        if ck_base and ck_base != base.name:
            raise SystemExit(f"断点续训已中止：检查点起点权重不一致 ({ck_base} != {base.name})，请重新开始训练")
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
        best_ep = int(rck.get("best_ep", 0))
        best_state = rck.get("best_state")
        total_epochs = int(rck.get("total_epochs") or args.epochs)
        start_ep = int(rck.get("epoch", 0)) + 1
        args.epochs = total_epochs
        log(f"ATTR_RESUME_LOADED start_ep={start_ep}/{total_epochs} best={best} best_ep={best_ep}")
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
        pending = 0
        opt.zero_grad(set_to_none=True)
        for xa, xb, pose, y in dl:
            xa = xa.to(ct.DEV, non_blocking=True)
            xb = xb.to(ct.DEV, non_blocking=True)
            pose = pose.to(ct.DEV, non_blocking=True)
            y = y.to(ct.DEV, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                h, t, c, g = model(xa, xb, pose)
                mh, mt, mb = y[:, 0] >= 0, y[:, 1] >= 0, y[:, 2] >= 0
                if mh.any():
                    if args.soft_h:
                        tgt = fa.ordinal_soft_h(y[mh, 0])
                        logp = torch.log_softmax(h[mh].float(), 1)
                        lh = -(tgt * logp).sum(1).mean()
                        prob = torch.softmax(h[mh].float(), 1)
                        dist = torch.arange(4, device=prob.device).float()
                        ordl = (prob * (dist.unsqueeze(0)
                                        - y[mh, 0].unsqueeze(1)).abs()).sum(1)
                        lh = lh + 0.3 * ordl.mean()
                    else:
                        lh = nn.functional.cross_entropy(
                            h[mh], y[mh, 0], label_smoothing=0.02)
                else:
                    lh = h.sum() * 0
                lt = nn.functional.cross_entropy(
                    t[mt], y[mt, 1], reduction="none", label_smoothing=0.02)
                lt = lt.sum() / mt.sum().clamp(min=1)
                lb = nn.functional.cross_entropy(
                    c[:, :3][mb], y[mb, 2], reduction="none",
                    label_smoothing=0.02)
                lb = lb.sum() / mb.sum().clamp(min=1)
                fmask = (y[:, 4] == 0) & (y[:, 3] >= 0)
                if fmask.any():
                    lf = nn.functional.binary_cross_entropy_with_logits(
                        c[fmask, 3], y[fmask, 3].float())
                else:
                    lf = c[:, 3].sum() * 0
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
        m = fa.evaluate(model, val_items, f"ep{ep}")
        flat = flat_metrics(m)
        row = {"epoch": ep, "total": total_epochs,
               "loss": round(tot / max(n, 1), 4),
               "lr": float(opt.param_groups[0]["lr"]),
               **{k: round(float(v), 4) for k, v in flat.items()}}
        log(f"ATTR_FINETUNE_EPOCH {ep}/{total_epochs} "
            f"loss={row['loss']:.4f} "
            f"tag_acc={row['tag_acc']:.4f} "
            f"lr={row['lr']:.2e} "
            f"elapsed={time.time() - t0:.0f}s")
        try:
            with epoch_f.open("a", encoding="utf-8") as ef:
                ef.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass
        if best is None or (m["tag_acc"], m["tag_ok"]) > best:
            best = (m["tag_acc"], m["tag_ok"])
            best_ep = ep
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            log(f"  BEST ep{ep} tag_acc={m['tag_acc']:.4f}")
        try:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ck = ckpt_path.with_suffix(".pt.tmp")
            torch.save({
                "arch": "convnext_base_dualpose",
                "epoch": ep,
                "total_epochs": total_epochs,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "best": best,
                "best_ep": best_ep,
                "best_state": best_state,
                "thresholds": thresholds,
                "mode": mode_tag,
                "base": base.name,
                "out": Path(args.out).name,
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
            log(f"ATTR_CKPT_SAVE_SKIP {e}")
    if best_state is None:
        best_state = {k: v.detach().cpu().clone()
                      for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    final = fa.evaluate(model, val_items, "best")
    new_flat = flat_metrics(final)

    tol = args.acc_tol
    validated = new_flat["tag_acc"] >= old_flat["tag_acc"] - tol
    reasons = []
    for k in HEADS:
        no = (old_eval.get("heads") or {}).get(k) or {}
        nn_ = (final.get("heads") or {}).get(k) or {}
        if no.get("n", 0) >= 20 and nn_.get("n", 0) >= 20:
            if nn_.get("acc", 0.0) < no.get("acc", 0.0) - args.head_tol:
                validated = False
                reasons.append(f"{k} 下降超过 {args.head_tol * 100:.1f}%")
    if new_flat["tag_acc"] < old_flat["tag_acc"] - tol:
        reasons.append(f"整体标签准确率下降超过 {tol * 100:.1f}%")
    if validated:
        reasons.append("关键指标未退化，允许热更新")

    # 未通过验证时绝不覆盖现役 out，只留 _unverified 供排查
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if validated:
        saved = out
    elif args.unverified_out:
        saved = Path(args.unverified_out)
        saved.parent.mkdir(parents=True, exist_ok=True)
    else:
        saved = out.with_name(f"{out.stem}_unverified{out.suffix}")
    torch.save({"model": best_state, "arch": "convnext_base_dualpose",
                "input": "dual384-256", "pose_dim": fa.POSE_DIM, "h_classes": 4,
                "labels": {"h": fa.H_LABELS, "t": list(ct.T_NAMES),
                           "c": list(ct.C_NAMES)},
                "c_mode": "base3+fish",
                "thresholds": thresholds,
                "trained_from": ("imagenet" if args.from_imagenet
                                 else base.name), "best_epoch": best_ep,
                "soft_h": bool(args.soft_h)}, saved)
    log("SAVED", saved, "validated=", validated)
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

    elapsed = round((time.time() - t0) / 60, 1)
    result = {"target": "attr", "base": str(base),
              "compare_to": str(compare_path), "weights": str(saved),
              "target_out": str(out), "saved_to_out": bool(validated),
              "epochs": args.epochs, "lr": args.lr,
              "from_imagenet": bool(args.from_imagenet),
              "warmup": int(args.warmup), "min_lr": float(args.min_lr),
              "head_tol": float(args.head_tol),
              "soft_h": bool(args.soft_h), "workers": args.workers, "best_epoch": best_ep,
              "full_mode": bool(args.full_mode), "acc_tol": args.acc_tol,
              "old": old_flat, "new": new_flat,
              "validated": bool(validated),
              "reason": "；".join(reasons),
              "data": {"train": len(train_items), "val": len(val_items),
                       "hard_total": meta.get("hard_total"),
                       "hard_cases": meta.get("hard_cases"),
                       "new_pos": len(new_set), "new_hit": new_hit,
                       "new_pos_weight": args.new_pos_weight,
                       "hard_weight": args.hard_weight},
              "elapsed_min": elapsed}
    ep = Path(args.eval_json)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    log("ATTR_FINETUNE_RESULT",
        json.dumps({"old": old_flat, "new": new_flat,
                    "validated": validated, "reason": result["reason"]},
                   ensure_ascii=False))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", required=True)
    ap.add_argument("--neg", default="")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-json", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--new-pos-list", default="",
                    help="新增正样本清单（JSON 数组或逐行相对路径）")
    ap.add_argument("--new-pos-weight", type=float, default=3.0,
                    help="新增正样本采样权重")
    ap.add_argument("--hard-weight", type=float, default=1.5,
                    help="老 hard_example 采样权重")
    ap.add_argument("--soft-h", action="store_true",
                    help="启用跟高有序软标签（默认开启）")
    ap.add_argument("--no-soft-h", action="store_false", dest="soft_h")
    ap.add_argument("--acc-tol", type=float, default=0.005,
                    help="整体标签准确率允许的下降幅度（0 表示不允许下降）")
    ap.add_argument("--full-mode", action="store_true",
                    help="全量精调：不要求新增清单，普通样本 1×、hard_example 按 hard_weight")
    ap.add_argument("--from-imagenet", action="store_true",
                    help="从官方 ImageNet ConvNeXt-Base 底座从头训练（不加载 base 权重）")
    ap.add_argument("--warmup", type=int, default=-1,
                    help="线性 warmup 轮数；-1 表示沿用旧逻辑（最多 2 轮）")
    ap.add_argument("--min-lr", type=float, default=0.0,
                    help="余弦退火最低学习率（如 1e-6）")
    ap.add_argument("--head-tol", type=float, default=0.01,
                    help="单个分类头允许的最大退化幅度（0 表示不允许退化）")
    ap.add_argument("--compare-to", default="",
                    help="门禁对比基线权重；默认与 --base 相同")
    ap.add_argument("--unverified-out", default="",
                    help="未通过门禁时的保存路径；默认在 out 旁加 _unverified")
    ap.add_argument("--resume", action="store_true",
                    help="从断点检查点恢复训练")
    ap.add_argument("--ckpt", default="",
                    help="断点检查点路径（默认保存在 eval JSON 同目录）")
    ap.set_defaults(soft_h=True)
    args = ap.parse_args()
    args.workers = max(0, int(args.workers))
    # 桥接在途 v14 编排器：其内存中仍是旧阶段3参数（18轮增量微调），
    # 用一次性策略文件把本轮覆盖为 ImageNet 底座 45 轮从头训练。
    pol_f = (Path(__file__).resolve().parent / "studio_cache" / "flagship"
             / "attr_v14_scratch_policy.json")
    if pol_f.exists() and Path(args.out).name == "attr_cnn_v14.pt":
        try:
            pol = json.loads(pol_f.read_text(encoding="utf-8"))
        except Exception:
            pol = {}
        args.from_imagenet = True
        args.full_mode = True
        args.epochs = int(pol.get("epochs", 45))
        args.lr = float(pol.get("lr", 1e-4))
        args.warmup = int(pol.get("warmup", 3))
        args.min_lr = float(pol.get("min_lr", 1e-6))
        args.hard_weight = float(pol.get("hard_weight", 2.0))
        args.head_tol = float(pol.get("head_tol", 0.0))
        log(f"ATTR_POLICY_OVERRIDE file={pol_f} epochs={args.epochs} "
            f"lr={args.lr} warmup={args.warmup} min_lr={args.min_lr} "
            f"hard_w={args.hard_weight} head_tol={args.head_tol}")
    if not args.soft_h:
        log("WARN 属性增量默认启用 soft-h；本次显式关闭")
    # 面板传入的是根清单路径；让数据构建与清单保持一致
    fa.POS = Path(args.pos).parent
    train(args)


if __name__ == "__main__":
    main()
