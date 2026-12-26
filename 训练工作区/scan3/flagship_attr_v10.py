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
import json
import math
import random
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import ConvNeXt_Base_Weights, convnext_base
from ultralytics import YOLO

import classify_to_train1 as ct
import pos_manifest as pm
from pipeline_v2 import crop_det
from roi_utils import letterbox

ROOT = ct.ROOT
SCAN3 = Path(__file__).resolve().parent
POS = ROOT / "正样本"
MODELS = ROOT / "models"
WORK = SCAN3 / "studio_cache" / "flagship"
SPLIT_F = WORK / "flagship_split.json"
ATTR_DIR = WORK / "attr_v10"
SIZE_A = 384
SIZE_B = 256
POSE_DIM = 9
NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
SEED = 31
H_LABELS = list(ct.H_NAMES4)
HARD_F = WORK / "hard_cases" / "labels.json"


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
                  for j in (15, 16) if cf[i][j] > 0.20]
        knees = [(float(xy[i][j][0]), float(xy[i][j][1]), float(cf[i][j]))
                 for j in (13, 14) if cf[i][j] > 0.20]
        h = float(boxes[i][3] - boxes[i][1]) if len(boxes) > i else 0.0
        out.append({"ankles": ankles, "knees": knees, "h": h})
    return out


def build_data(rebuild=False, smoke=False):
    meta_f = ATTR_DIR / "meta.json"
    pos = load_json(POS / "tags.json")
    split = load_json(SPLIT_F)
    val_rels = set(split.get("pos_val") or [])
    if not val_rels:
        raise SystemExit("缺少 flagship_split.json")
    stamp_parts = []
    for _fp in (POS / "tags.json", HARD_F, SPLIT_F):
        try:
            _st = _fp.stat()
            stamp_parts.append(f"{_st.st_mtime_ns}:{_st.st_size}")
        except OSError:
            stamp_parts.append("missing")
    stamp = "|".join(stamp_parts)
    if meta_f.exists() and not rebuild and not smoke:
        old = load_json(meta_f)
        if (old.get("stamp") == stamp and old.get("smoke") is False
                and old.get("train") and old.get("val")
                and Path(old["train"][0]["pathA"]).exists()):
            log(f"CACHE train={len(old['train'])} val={len(old['val'])}")
            return old
    if ATTR_DIR.exists():
        shutil.rmtree(ATTR_DIR)
    (ATTR_DIR / "images" / "a").mkdir(parents=True)
    (ATTR_DIR / "images" / "b").mkdir(parents=True)
    pose_model = YOLO(str(MODELS / "pose" / "yolov8n-pose.pt"))
    items = []
    skipped = Counter()
    rels = list(pos.keys())
    if smoke:
        rels = rels[:16]
    # 错题微调库：按原图路径去重；已入库的只提升 hard_example，不重复建档
    hard_items = []
    try:
        hard_items = (load_json(HARD_F) or {}).get("items") or []
    except Exception:
        hard_items = []
    pos_paths = {}
    for rel in pos:
        try:
            pos_paths[str((POS / rel).resolve()).lower()] = rel
        except Exception:
            pass
    force_hard = set()
    pending_hard = []
    for hc in hard_items:
        cand = None
        for s in (hc.get("image"), hc.get("source")):
            if not s:
                continue
            p = Path(str(s))
            if not p.is_absolute():
                p = HARD_F.parent / p
            if p.exists():
                cand = p
                break
        if cand is None:
            continue
        match = pos_paths.get(str(cand.resolve()).lower())
        if match:
            force_hard.add(match)
        else:
            pending_hard.append((hc, cand))
    log(f"ATTR_HARD_CASES pending={len(pending_hard)} force_hard={len(force_hard)}")
    for ri, rel in enumerate(rels):
        e = pos.get(rel)
        if not isinstance(e, dict):
            continue
        boxes = e.get("boxes") or []
        if not boxes:
            skipped["no_box"] += 1
            continue
        g = 1 if int((e.get("attr_dict") or {}).get("g", 0) or 0) == 1 else 0
        ad = e.get("attr_dict") or {}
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
            continue
        try:
            im = load_rgb(src)
        except Exception:
            skipped["bad_image"] += 1
            continue
        try:
            pres = pose_model.predict(str(src), imgsz=1280, conf=0.25,
                                      verbose=False)[0]
            persons = extract_persons(pres)
        except Exception:
            persons = []
        for bi, box in enumerate(boxes):
            try:
                a = crop_det(im, box)
                bb = context_crop(im, box)
            except Exception:
                skipped["bad_box"] += 1
                continue
            if a.width < 12 or a.height < 12 or bb.width < 12 or bb.height < 12:
                skipped["tiny"] += 1
                continue
            stem = f"x{len(items):06d}"
            a.thumbnail((512, 512), Image.Resampling.LANCZOS)
            bb.thumbnail((384, 384), Image.Resampling.LANCZOS)
            a.save(ATTR_DIR / "images" / "a" / f"{stem}.jpg", quality=92)
            bb.save(ATTR_DIR / "images" / "b" / f"{stem}.jpg", quality=92)
            feats = pose_features(box, im.width, im.height, persons)
            items.append({"pathA": str(ATTR_DIR / "images" / "a" / f"{stem}.jpg"),
                          "pathB": str(ATTR_DIR / "images" / "b" / f"{stem}.jpg"),
                          "rel": rel, "box_index": bi, "h": h, "t": t, "b": b,
                          "fish": fish, "g": g, "pose": feats,
                          "hard_example": bool(e.get("hard_example")) or (rel in force_hard)})
        if (ri + 1) % 100 == 0:
            log(f"ATTR_BUILD {ri + 1}/{len(rels)} items={len(items)}")
    hard_added = 0
    for hc, src in pending_hard:
        ad = hc.get("corrected") or {}
        g = 1 if int(ad.get("g", 0) or 0) == 1 else 0
        if g == 1:
            h = t = b = fish = -1
        else:
            h = squash(ad.get("h"), 4)
            t = squash(ad.get("t"), 2)
            b = squash(ad.get("b"), 3)
            fish = int(ad.get("fish", -1))
            fish = fish if fish in (-1, 0, 1) else -1
        boxes = hc.get("boxes") or []
        if not boxes:
            skipped["hard_no_box"] += 1
            continue
        try:
            im = load_rgb(src)
        except Exception:
            skipped["hard_bad_image"] += 1
            continue
        try:
            pres = pose_model.predict(str(src), imgsz=1280, conf=0.25,
                                      verbose=False)[0]
            persons = extract_persons(pres)
        except Exception:
            persons = []
        rel = f"hard_cases/{hc.get('id') or src.stem}"
        got = 0
        for bi, box in enumerate(boxes):
            try:
                a = crop_det(im, box)
                bb = context_crop(im, box)
            except Exception:
                skipped["hard_bad_box"] += 1
                continue
            if a.width < 12 or a.height < 12 or bb.width < 12 or bb.height < 12:
                skipped["hard_tiny"] += 1
                continue
            stem = f"x{len(items):06d}"
            a.thumbnail((512, 512), Image.Resampling.LANCZOS)
            bb.thumbnail((384, 384), Image.Resampling.LANCZOS)
            a.save(ATTR_DIR / "images" / "a" / f"{stem}.jpg", quality=92)
            bb.save(ATTR_DIR / "images" / "b" / f"{stem}.jpg", quality=92)
            feats = pose_features(box, im.width, im.height, persons)
            items.append({"pathA": str(ATTR_DIR / "images" / "a" / f"{stem}.jpg"),
                          "pathB": str(ATTR_DIR / "images" / "b" / f"{stem}.jpg"),
                          "rel": rel, "box_index": bi, "h": h, "t": t, "b": b,
                          "fish": fish, "g": g, "pose": feats,
                          "hard_example": True})
            got += 1
        if got:
            hard_added += 1
            log(f"ATTR_HARD_ADD {rel} boxes={got}")
    if hard_added or force_hard:
        log(f"ATTR_HARD_DONE added_images={hard_added} force_hard={len(force_hard)}")
    if not items:
        raise SystemExit("没有可用属性样本")
    train = [x for x in items if x["rel"] not in val_rels]
    val = [x for x in items if x["rel"] in val_rels]
    valid_pose = sum(1 for x in items if x["pose"][0] > 0)
    meta = {"stamp": stamp, "smoke": bool(smoke),
            "total": len(items), "train": train, "val": val,
            "skipped": dict(skipped), "valid_pose": valid_pose,
            "counts": {k: dict(Counter(x[k] for x in items))
                       for k in ("h", "t", "b", "fish", "g")},
            "hard_total": sum(1 for x in items if x["hard_example"]),
            "hard_cases": hard_added, "hard_forced": len(force_hard),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta_f.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    log(f"ATTR_DATA total={len(items)} train={len(train)} val={len(val)} "
        f"pose_valid={valid_pose} skipped={dict(skipped)}")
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


def make_sampler(items, hard_weight=2.5, new_set=None, new_weight=3.0):
    new_set = new_set or set()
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
        # 新增样本优先按新增权重；其余老 hard_example 用老权重
        if it.get("rel") in new_set:
            w *= new_weight
        elif it["hard_example"]:
            w *= hard_weight
        if it["h"] == 0:
            w *= 1.5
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
        feats = backbone[0]
        if self.training and torch.is_grad_enabled():
            for i, layer in enumerate(feats):
                if i == 0 or not x.requires_grad:
                    x = layer(x)
                else:
                    x = checkpoint(layer, x, use_reentrant=False)
        else:
            x = feats(x)
        x = backbone[1](x)
        return torch.flatten(x, 1)

    def forward(self, xa, xb, pose):
        fa = self._run(self.back_a, xa)
        fb = self._run(self.back_b, xb)
        fp = self.pose_mlp(pose)
        f = self.fuse(torch.cat([fa, fb, fp], dim=1))
        return self.head_h(f), self.head_t(f), self.head_c(f), self.head_g(f).squeeze(1)


def evaluate(model, items, tag="", batch=16):
    if not items:
        return {"tag_ok": 0, "total": 0, "tag_acc": 0.0, "heads": {}}
    model.eval()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*NORM)])
    ph, pt, pb, pf, pg = [], [], [], [], []
    use_amp = torch.cuda.is_available()
    with torch.inference_mode():
        for s in range(0, len(items), batch):
            xas, xbs, ps = [], [], []
            for it in items[s:s + batch]:
                with Image.open(it["pathA"]) as im:
                    xas.append(tf(letterbox(im.convert("RGB"), SIZE_A)))
                with Image.open(it["pathB"]) as im:
                    xbs.append(tf(letterbox(im.convert("RGB"), SIZE_B)))
                ps.append(torch.tensor(it["pose"], dtype=torch.float32))
            with torch.amp.autocast("cuda", enabled=use_amp):
                h, t, c, g = model(torch.stack(xas).to(ct.DEV),
                                   torch.stack(xbs).to(ct.DEV),
                                   torch.stack(ps).to(ct.DEV))
            ph.append(torch.softmax(h.float(), 1).cpu().numpy())
            pt.append(torch.softmax(t.float(), 1).cpu().numpy())
            pb.append(torch.softmax(c.float()[:, :3], 1).cpu().numpy())
            pf.append(torch.sigmoid(c.float()[:, 3]).cpu().numpy())
            pg.append(torch.sigmoid(g.float()).cpu().numpy())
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
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--soft-h", action="store_true",
                    help="跟高分支启用有序软标签（真值0.85，相邻均分），输出 v11")
    args = ap.parse_args()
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
                    drop_last=True)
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
