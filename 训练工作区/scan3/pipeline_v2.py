# -*- coding: utf-8 -*-
"""三段式识别流水线 v2（独立模块，暂不接入生产）。

1) YOLO 鞋检测：整图定位并裁切（不依赖人体姿态）；
2) 门控：ResNet-18 在检测裁切图上判断是否真的有鞋；
3) 属性：ResNet-18 / ConvNeXt-Tiny 输出 跟高 / 透明 / 鞋型 / 木履。

检测不到框时直接返回无鞋（pose 兜底已关闭，避免兜底裁切把负样本误判成有鞋）。
"""
import json
import os
import random
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(r"H:\EH视觉识别插件")
SCAN3 = ROOT / "训练工作区" / "scan3"
if str(SCAN3) not in sys.path:
    sys.path.insert(0, str(SCAN3))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from torchvision import transforms  # noqa: E402
from torchvision.models import convnext_base, convnext_tiny, resnet18, resnet50  # noqa: E402

import classify_to_train1 as ct  # noqa: E402
from roi_utils import letterbox  # noqa: E402

DEV = ct.DEV
DEV_ARG = "cuda:0" if DEV == "cuda" else "cpu"
# 推理优化：实测 cudnn.benchmark 在可变 batch 形状下会反复自调优（全量集慢 3 倍），
# FP16 在该模型组合上反而更慢，因此默认关闭；两者都可用环境变量单独开启。
USE_CUDNN_BENCH = os.environ.get("PIPELINE_CUDNN_BENCH", "0") != "0"
torch.backends.cudnn.benchmark = USE_CUDNN_BENCH
USE_FP16 = os.environ.get("PIPELINE_FP16", "0") != "0"
DET_CONF = 0.20
DET_IOU = 0.45
CONTAIN_RATIO = 0.75
DET_IMGSZ = 1280
BOX_MARGIN = 0.07
GATE_THR = 0.30
SIZE = 384
SIZE_CTX = 256
# 业务后处理：过滤远景极小鞋框；属性置信度不足时跳过不输出
MIN_BOX_SIDE = 32
MIN_AREA_RATIO = 0.002
ATTR_CONF_MIN = 0.65
# 一字带与鱼嘴互斥：鱼嘴概率需超过该阈值且明显高于一字带，才允许推翻鞋型
FISH_THR = 0.60            # 鱼嘴输出阈值（收紧，减少误报）
FISH_NEG_THR = 0.30        # 低于该值显式输出“非鱼嘴”标签
FISH_OVERRIDE_THR = 0.75
FISH_OVERRIDE_MARGIN = 0.20
# 跟高专用仲裁：多框概率加权融合 + 灰区复核（回归通过后启用）
HEEL_ARBITRATION = True
HEEL_REVIEW_MARGIN = 0.05
HEEL_REVIEW_HIGH_P = 0.45
EXTS = ct.EXTS

# ---- 同组图集（Bag）跟高主锚点投票对齐 ----
BAG_ALIGN_ENABLED = os.environ.get(
    "EH_BAG_HEEL_ALIGN", "1").strip().lower() not in {"0", "false", "off", "no"}
BAG_MIN_IMAGES = 3
BAG_ANCHOR_MAX = 30
BAG_ANCHOR_MIN = 5
BAG_ANCHOR_RATIO = 0.15
BAG_VOTE_MIN = 0.60
BAG_OVERRIDE_CONF = 0.75
BAG_OVERRIDE_MARGIN = 0.25
BAG_LOW_HEEL_PROTECT = 0.85


def _h_probs_margin(r):
    ph = [float(x) for x in (r.get("h_probs") or [])]
    if len(ph) != 4:
        return None, 0.0, 0.0
    top1 = int(np.argmax(ph))
    order = np.sort(ph)
    return top1, float(ph[top1]), float(order[-1] - order[-2])


def align_bag_heel_results(results):
    """同一图集内按清晰侧拍锚点投票对齐跟高；原地修改并返回统计。

    结果需包含：tags / h_probs / h_aspect / h_review / uncertain /
    box_uncertain / g / skip / bag / from_manifest / draft。
    """
    stats = {"bag": "", "images": len(results or []), "valid": 0,
             "anchors": 0, "bag_heel_height": "", "vote_ratio": 0.0,
             "locked": False, "aligned": 0, "skipped_wood": 0,
             "skipped_low_heel": 0, "skipped_confident": 0}
    if not results or not BAG_ALIGN_ENABLED:
        return stats
    stats["bag"] = str(results[0].get("bag") or "")
    valid = [r for r in results
             if not r.get("skip") and r.get("tags")
             and isinstance(r.get("h_probs"), (list, tuple))
             and len(r["h_probs"]) == 4]
    stats["valid"] = len(valid)
    if len(valid) < BAG_MIN_IMAGES:
        return stats

    cands = []
    for r in valid:
        if r.get("from_manifest") or r.get("draft"):
            continue
        tags = [str(x) for x in (r.get("tags") or [])]
        if r.get("g") or "木履" in tags:
            continue
        if r.get("h_review") or r.get("uncertain") or r.get("box_uncertain"):
            continue
        top1, conf, margin = _h_probs_margin(r)
        if top1 is None:
            continue
        heel = tags[0] if tags and tags[0] in ct.H_NAMES4 else ct.H_NAMES4[top1]
        aspect = float(r.get("h_aspect") or 1.0)
        aspect_w = min(2.5, max(0.5, aspect))
        cands.append((conf * margin * aspect_w, heel))
    if not cands:
        return stats
    cands.sort(key=lambda x: x[0], reverse=True)
    # 锚点数量按有效有鞋图片总数的 15% 抽取：至少 5 张、最多 30 张；
    # 有效图不足 5 张时全部参与投票（候选不足则用全部候选）。
    n_valid = len(valid)
    if n_valid < BAG_ANCHOR_MIN:
        n_anchor = n_valid
    else:
        n_anchor = min(BAG_ANCHOR_MAX,
                       max(BAG_ANCHOR_MIN,
                           int(n_valid * BAG_ANCHOR_RATIO + 0.5)))
    n_anchor = min(n_anchor, len(cands))
    votes = {}
    for _score, heel in cands[:n_anchor]:
        votes[heel] = votes.get(heel, 0) + 1
    bag_h, cnt = max(votes.items(), key=lambda kv: kv[1])
    ratio = cnt / n_anchor
    stats.update({"anchors": n_anchor, "vote_ratio": round(ratio, 4)})
    if ratio < BAG_VOTE_MIN:
        return stats
    stats["bag_heel_height"] = bag_h
    # 基准是低跟时不向上覆盖，避免把高跟图集或换鞋场景带偏
    if bag_h == "低跟":
        return stats
    stats["locked"] = True

    for r in valid:
        tags = [str(x) for x in (r.get("tags") or [])]
        if r.get("from_manifest") or r.get("draft"):
            continue
        if r.get("g") or "木履" in tags:
            stats["skipped_wood"] += 1
            continue
        top1, conf, margin = _h_probs_margin(r)
        if top1 is None:
            continue
        ph = [float(x) for x in r["h_probs"]]
        if ph[0] >= BAG_LOW_HEEL_PROTECT:
            stats["skipped_low_heel"] += 1
            continue
        cur = tags[0] if tags and tags[0] in ct.H_NAMES4 else ""
        cur = cur or ct.H_NAMES4[top1]
        if cur == bag_h:
            continue
        if not (r.get("h_review") or conf < BAG_OVERRIDE_CONF
                or margin < BAG_OVERRIDE_MARGIN):
            stats["skipped_confident"] += 1
            continue
        r["raw_heel_height"] = cur
        if tags and tags[0] in ct.H_NAMES4:
            tags[0] = bag_h
        else:
            tags.insert(0, bag_h)
        r["tags"] = tags
        r["bag_aligned"] = True
        r["bag_heel_height"] = bag_h
        r["h_review"] = False
        r["uncertain"] = False
        r["review_reason"] = ""
        stats["aligned"] += 1
    return stats


def resolve_fish(bi, pb, pf):
    """鞋型与鱼嘴互斥后处理（仅一字带与鱼嘴互斥）。

    bi 为鞋型索引（0 一字带 / 1 全包 / 2 半包），pb 为前三类概率，pf 为鱼嘴概率。
    鱼嘴概率需 >= 0.60 才输出；b=一字带时默认抑制鱼嘴，仅当 p(鱼嘴) > 0.75
    且显著高于 p(一字带) 时，才把鞋型修正为半包并保留鱼嘴（前掌露趾+后跟露空）。
    b=全包/半包时允许鱼嘴共存。返回 (鞋型索引, 是否输出鱼嘴)。
    """
    fish = bool(float(pf) >= FISH_THR)
    bi = int(bi)
    if bi == 0:
        if fish and float(pf) > FISH_OVERRIDE_THR and \
                (float(pf) - float(pb[0])) >= FISH_OVERRIDE_MARGIN:
            bi = 2
        else:
            fish = False  # 一字带与鱼嘴互斥
    return bi, fish

GATE_TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def to_upright_rgb(im):
    """已转正的 RGB 图直接复用，避免每次推理都做全图 EXIF 转正/颜色拷贝。"""
    if im.mode == "RGB":
        try:
            orient = int(im.getexif().get(0x0112, 1) or 1)
        except Exception:
            orient = 1
        if orient in (0, 1):
            return im
    return ImageOps.exif_transpose(im).convert("RGB")


def crop224(im):
    """门控输入（crop224）：整块检测裁切直接 resize 224。"""
    return GATE_TF(im.resize((224, 224), Image.Resampling.LANCZOS))


GATE_CTX_SCALE = 2.0
GATE_MASK4_INPUT = "ctx20_mask4_224"


def build_gate_resnet50(in_ch=3, weights=None):
    """构建门控 ResNet-50；in_ch=4 时将首层扩展为 4 通道（RGB + Box-Mask）。"""
    g = resnet50(weights=weights)
    if in_ch == 4:
        old = g.conv1
        new = nn.Conv2d(4, old.out_channels, kernel_size=old.kernel_size,
                        stride=old.stride, padding=old.padding,
                        bias=(old.bias is not None))
        with torch.no_grad():
            new.weight[:, :3].copy_(old.weight)
            new.weight[:, 3:].zero_()
            if old.bias is not None and new.bias is not None:
                new.bias.copy_(old.bias)
        g.conv1 = new
    g.fc = nn.Linear(g.fc.in_features, 1)
    return g


def crop_det(im, box, margin=BOX_MARGIN):
    """检测框外扩 margin 后裁切。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(0.0, x1 - mw), max(0.0, y1 - mh)
    x2, y2 = min(float(im.width), x2 + mw), min(float(im.height), y2 + mh)
    return im.crop((x1, y1, x2, y2))


def crop_ctx_box(im, box, scale=GATE_CTX_SCALE, out_size=224):
    """以检测框为中心取 scale 倍上下文区域并缩放到 out_size，同时返回框在切片内的归一化坐标。"""
    iw, ih = float(im.width), float(im.height)
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = max(0.0, min(iw, x1)), max(0.0, min(iw, x2))
    y1, y2 = max(0.0, min(ih, y1)), max(0.0, min(ih, y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    cw, ch = bw * scale, bh * scale
    cx1, cy1 = max(0.0, cx - cw / 2.0), max(0.0, cy - ch / 2.0)
    cx2, cy2 = min(iw, cx + cw / 2.0), min(ih, cy + ch / 2.0)
    if cx2 - cx1 < 4.0:
        cx1, cx2 = max(0.0, cx - 2.0), min(iw, cx + 2.0)
    if cy2 - cy1 < 4.0:
        cy1, cy2 = max(0.0, cy - 2.0), min(ih, cy + 2.0)
    ctx_im = im.crop((cx1, cy1, cx2, cy2)).resize(
        (out_size, out_size), Image.Resampling.LANCZOS)
    span_w = max(cx2 - cx1, 1.0)
    span_h = max(cy2 - cy1, 1.0)
    rbox = [
        clip01((x1 - cx1) / span_w),
        clip01((y1 - cy1) / span_h),
        clip01((x2 - cx1) / span_w),
        clip01((y2 - cy1) / span_h),
    ]
    return ctx_im, rbox


def make_box_mask_pil(rbox, size=224):
    """根据归一化框坐标生成单通道二值掩码图（框内=255，框外=0）。"""
    arr = np.zeros((size, size), dtype=np.uint8)
    rx1, ry1, rx2, ry2 = [clip01(float(v)) for v in (rbox or [0.0, 0.0, 1.0, 1.0])]
    x1 = max(0, min(size - 1, int(round(rx1 * size))))
    y1 = max(0, min(size - 1, int(round(ry1 * size))))
    x2 = max(x1 + 1, min(size, int(round(rx2 * size))))
    y2 = max(y1 + 1, min(size, int(round(ry2 * size))))
    arr[y1:y2, x1:x2] = 255
    return Image.fromarray(arr, mode="L")


def crop_ctx_mask4(im, box, scale=GATE_CTX_SCALE, out_size=224):
    """4 通道门控输入：[3 RGB + 1 Box-Mask, out_size, out_size]。"""
    ctx_im, rbox = crop_ctx_box(im, box, scale=scale, out_size=out_size)
    rgb = GATE_TF(ctx_im)
    mask_im = make_box_mask_pil(rbox, size=out_size)
    mask = transforms.functional.to_tensor(mask_im)
    return torch.cat([rgb, mask], dim=0)


def context_crop(im, box):
    """鞋框底部为基准向上 2.2 倍高度，包含脚踝/小腿的上下文切片。"""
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
    """9 维 Pose 几何特征（第 0 维为有效掩码）；无骨骼时全零。"""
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
        return [0.0] * 9
    p, ax, ay, ac = best
    knees = p.get("knees") or []
    kx = ky = 0.0
    if knees:
        kx, ky, _ = min(knees, key=lambda t: abs(t[1] - ay))
    calf = float(np.hypot(ax - kx, ay - ky)) if knees else 0.0
    person_h = max(p.get("h", 0.0), 1.0)
    pitch = abs(ax - kx) / max(abs(ay - ky), 1.0) if knees else 0.0
    return [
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


class ConvNextBaseDualPoseNet(nn.Module):
    """ConvNeXt-Base 双流 + Pose 9 维 MLP 融合属性模型（attr_cnn_v10）。"""

    def __init__(self):
        super().__init__()
        a = convnext_base(weights=None)
        b = convnext_base(weights=None)
        self.back_a = nn.Sequential(*list(a.children())[:-1])
        self.back_b = nn.Sequential(*list(b.children())[:-1])
        self.pose_mlp = nn.Sequential(nn.Linear(9, 64), nn.GELU(),
                                      nn.Linear(64, 64))
        self.fuse = nn.Sequential(nn.LayerNorm(1024 * 2 + 64), nn.Dropout(0.2),
                                  nn.Linear(1024 * 2 + 64, 1024), nn.GELU())
        self.head_h = nn.Linear(1024, 4)
        self.head_t = nn.Linear(1024, 2)
        self.head_c = nn.Linear(1024, 4)
        self.head_g = nn.Linear(1024, 1)

    def forward(self, xa, xb, pose):
        fa = self.back_a(xa).flatten(1)
        fb = self.back_b(xb).flatten(1)
        fp = self.pose_mlp(pose)
        f = self.fuse(torch.cat([fa, fb, fp], dim=1))
        return self.head_h(f), self.head_t(f), self.head_c(f), self.head_g(f).squeeze(1)


def suppress_contained(dets, ratio=CONTAIN_RATIO):
    """丢弃被更高置信度大框包含 >=ratio 面积的小框（嵌套半截框）。

    dets: [{"box": [x1,y1,x2,y2], "conf": float}, ...]
    """
    keep = []
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        area = max((x2 - x1) * (y2 - y1), 1.0)
        drop = False
        for o in dets:
            if o is d or o["conf"] <= d["conf"]:
                continue
            ox1, oy1, ox2, oy2 = o["box"]
            oarea = (ox2 - ox1) * (oy2 - oy1)
            if oarea <= area:
                continue
            iw = min(x2, ox2) - max(x1, ox1)
            ih = min(y2, oy2) - max(y1, oy1)
            if iw > 0 and ih > 0 and (iw * ih) / area >= ratio:
                drop = True
                break
        if not drop:
            keep.append(d)
    return keep


class ConvNextAttrNet(nn.Module):
    """ConvNeXt-Tiny 属性模型：backbone 768 维 + 与 AttrNet 相同的四个头。"""

    def __init__(self, pretrained=False, h_classes=3):
        super().__init__()
        m = convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.head_h = nn.Linear(768, h_classes)
        self.head_t = nn.Linear(768, 2)
        self.head_c = nn.Linear(768, 4)
        self.head_g = nn.Linear(768, 1)

    def forward(self, x):
        f = self.backbone(x).flatten(1)
        return self.head_h(f), self.head_t(f), self.head_c(f), self.head_g(f).squeeze(1)


class PipelineV2:
    def __init__(self, gate, gate_input, gate_thr, attr, attr_arch, aconf, amargin,
                 shoe_det=None, pose=None, det_conf=DET_CONF,
                 h_classes=3, h_names=None, fp16=None):
        self.gate = gate
        self.gate_input = gate_input
        self.gate_thr = gate_thr
        self.attr = attr
        self.attr_arch = attr_arch
        self.aconf = aconf
        self.amargin = amargin
        self.shoe_det = shoe_det
        self.pose = pose
        self.det_conf = det_conf
        self.fp16 = USE_FP16 if fp16 is None else bool(fp16)
        self.dualpose = attr_arch == "convnext_base_dualpose"
        self.heel_arbitration = HEEL_ARBITRATION
        self.h_classes = int(h_classes)
        if h_names is None:
            h_names = ct.H_NAMES4 if self.h_classes == 4 else ct.H_NAMES
        self.h_names = list(h_names)[:self.h_classes]

    @classmethod
    def load(cls, gate_path, attr_path, shoe_det_path=None, pose_path=None,
             fp16=None):
        """加载模型；gate/attr 缺失直接报错，shoe_det/pose 可选。"""
        gate_path, attr_path = Path(gate_path), Path(attr_path)
        for p in (gate_path, attr_path):
            if not p.exists():
                raise FileNotFoundError(f"模型缺失: {p}")
        dc = torch.load(gate_path, map_location="cpu", weights_only=False)
        garch = dc.get("arch", "resnet18")
        gate_input = dc.get("input", "bottom60-224")
        if garch == "resnet50":
            gate = build_gate_resnet50(
                in_ch=(4 if gate_input == GATE_MASK4_INPUT else 3),
                weights=None)
        else:
            gate = resnet18(weights=None)
            gate.fc = nn.Linear(gate.fc.in_features, 1)
        gate.load_state_dict(dc["model"])
        gate = gate.to(DEV).eval()
        gate_thr = float(dc.get("thr", GATE_THR))
        da = torch.load(attr_path, map_location="cpu", weights_only=False)
        arch = da.get("arch", "resnet18")
        if arch == "convnext_base_dualpose":
            attr = ConvNextBaseDualPoseNet()
            h_classes = 4
        elif arch == "convnext_tiny":
            h_classes = int(da.get("h_classes", 3))
            attr = ConvNextAttrNet(h_classes=h_classes)
        elif arch == "resnet18":
            attr = ct.AttrNet()
            h_classes = 3
        else:
            raise ValueError(f"未知属性模型 arch: {arch}")
        attr.load_state_dict(da["model"])
        attr = attr.to(DEV).eval()
        h_names = (da.get("labels") or {}).get("h")
        if not isinstance(h_names, list) or len(h_names) != h_classes:
            h_names = ct.H_NAMES4 if h_classes == 4 else ct.H_NAMES
        th = da.get("thresholds", {})
        aconf = max(float(th.get("conf", 0.5)), ATTR_CONF_MIN)
        amargin = float(th.get("margin", 0.05))

        det = None
        if shoe_det_path is not None and Path(shoe_det_path).exists():
            from ultralytics import YOLO
            det = YOLO(str(shoe_det_path))
        pose = None
        if pose_path is not None and Path(pose_path).exists():
            from ultralytics import YOLO
            pose = YOLO(str(pose_path))
        if pose is None and arch == "convnext_base_dualpose":
            dp = ROOT / "models" / "pose" / "yolov8n-pose.pt"
            if dp.exists():
                from ultralytics import YOLO
                pose = YOLO(str(dp))
        print(f"pipeline_v2 ready gate_input={gate_input} attr_arch={arch} "
              f"h_classes={h_classes} det={'yes' if det else 'no'} "
              f"pose={'yes' if pose else 'no'}", flush=True)
        return cls(gate, gate_input, gate_thr, attr, arch, aconf, amargin, det, pose,
                   h_classes=h_classes, h_names=h_names, fp16=fp16)

    def _amp(self):
        if self.fp16 and DEV == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def warmup(self, batch=8):
        """预热常见 batch 形状，避免 cudnn.benchmark 在真实扫描首批长时间自调优。"""
        if not torch.cuda.is_available():
            return
        try:
            dummy = Image.new("RGB", (1280, 1280), (127, 127, 127))
            if self.shoe_det is not None:
                self.shoe_det([dummy], verbose=False, conf=self.det_conf,
                              iou=DET_IOU, imgsz=DET_IMGSZ, device=DEV_ARG,
                              quantize=16 if self.fp16 else None)
            if self.pose is not None:
                self.pose([dummy], imgsz=1280, conf=0.25, verbose=False,
                          device=DEV_ARG,
                          quantize=16 if self.fp16 else None)
            crop = Image.new("RGB", (640, 640), (127, 127, 127))
            n = batch * 2
            gx = torch.stack([self._gate_x(crop) for _ in range(n)]).to(DEV)
            with torch.inference_mode(), self._amp():
                self.gate(gx)
            if self.dualpose:
                xa = torch.rand(n, 3, SIZE, SIZE, device=DEV)
                xb = torch.rand(n, 3, SIZE_CTX, SIZE_CTX, device=DEV)
                ps = torch.rand(n, 9, device=DEV)
                with torch.inference_mode(), self._amp():
                    self.attr(xa, xb, ps)
            else:
                rois = torch.rand(n, 3, SIZE, SIZE, device=DEV)
                with torch.inference_mode(), self._amp():
                    self.attr(rois)
            torch.cuda.synchronize()
        except Exception as e:
            print(f"pipeline warmup skipped: {e}", flush=True)

    def _gate_x(self, crop, full_im=None, box=None):
        if self.gate_input == GATE_MASK4_INPUT:
            if full_im is not None and box is not None:
                return crop_ctx_mask4(full_im, box)
            return crop_ctx_mask4(crop, [0.0, 0.0, float(crop.width), float(crop.height)])
        if self.gate_input == "crop224":
            return crop224(crop)
        return ct.cnn_crop(crop)

    def _labels(self, ph, pt, pb, pf, pg):
        """由属性输出生成标签；pb 为鞋型前 3 类概率，pf 为鱼嘴概率，pg 为木履概率。"""
        if pg >= 0.5:
            return (["木履", "无视跟高"], float(pg), 1.0, False, True,
                    float(pg), -1.0, -1.0, False)
        hi, ti, bi = int(ph.argmax()), int(pt.argmax()), int(pb.argmax())
        bi, fish = resolve_fish(bi, pb, pf)
        hh, tt, base = self.h_names[hi], ct.T_NAMES[ti], ct.C_NAMES[bi]
        labels = [base] + (["鱼嘴"] if fish else
                           (["非鱼嘴"] if float(pf) < FISH_NEG_THR else []))
        tags = [hh, tt] + labels
        base_conf = float(pb[bi])
        fish_prob = float(pf)
        conf = max(float(ph[hi]), base_conf)
        hs = np.sort(ph)[::-1]
        margin = float(hs[0] - hs[1])
        # 总置信度/跟高间隔按 0.65 兜底；鞋型头维持 0.50，避免高置信鞋被误跳过
        uncertain = conf < self.aconf or margin < self.amargin or base_conf < 0.50
        low_heel = (self.h_classes == 4 and hh == "低跟"
                    and float(ph[hi]) > 0.60)
        return (tags, conf, margin, uncertain, False, float(pg), base_conf,
                fish_prob, low_heel)

    @staticmethod
    def _parse_pose(r):
        """把单张图的 Pose 结果解析成膝盖/脚踝/人体框高。"""
        if r is None or r.keypoints is None or r.keypoints.xy is None:
            return []
        xy = r.keypoints.xy.cpu().numpy()
        cf = r.keypoints.conf
        cf = cf.cpu().numpy() if cf is not None else np.ones(xy.shape[:2])
        bx = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
        out = []
        for i in range(len(xy)):
            ankles = [(float(xy[i][j][0]), float(xy[i][j][1]), float(cf[i][j]))
                      for j in (15, 16) if cf[i][j] > 0.20]
            knees = [(float(xy[i][j][0]), float(xy[i][j][1]), float(cf[i][j]))
                     for j in (13, 14) if cf[i][j] > 0.20]
            h = float(bx[i][3] - bx[i][1]) if len(bx) > i else 0.0
            out.append({"ankles": ankles, "knees": knees, "h": h})
        return out

    def _pose_persons(self, im):
        """单张 Pose 推理，保持与旧版一致的 rect letterbox 几何特征。"""
        if self.pose is None:
            return []
        try:
            r = self.pose(im, imgsz=1280, conf=0.25, verbose=False,
                          device=DEV_ARG,
                          quantize=16 if self.fp16 else None)[0]
        except Exception:
            return []
        return self._parse_pose(r)

    def _pose_persons_batch(self, im_pairs):
        """同尺寸分桶批量 Pose 推理：保持与单张一致的 rect letterbox，同时减少 GPU 调用开销。"""
        out = {}
        if self.pose is None or not im_pairs:
            return out
        size_groups = {}
        for i, im in im_pairs:
            size_groups.setdefault(im.size, []).append((i, im))
        for group in size_groups.values():
            if len(group) == 1:
                i, im = group[0]
                out[i] = self._pose_persons(im)
                continue
            try:
                rs = self.pose([im for _, im in group], imgsz=1280, conf=0.25,
                               verbose=False, device=DEV_ARG,
                               quantize=16 if self.fp16 else None)
                if len(rs) != len(group):
                    raise RuntimeError("pose batch len mismatch")
                for (i, _im), r in zip(group, rs):
                    out[i] = self._parse_pose(r)
            except Exception:
                for i, im in group:
                    out[i] = self._pose_persons(im)
        return out

    @staticmethod
    def _box_ok(box, im):
        """过滤远景极小鞋框：宽高均 <32px，或面积占比 <0.2%。"""
        w, h = box[2] - box[0], box[3] - box[1]
        if w < MIN_BOX_SIDE and h < MIN_BOX_SIDE:
            return False
        return (w * h) / max(float(im.width * im.height), 1.0) >= MIN_AREA_RATIO

    def _final(self, dets):
        """多框聚合：其他属性取综合置信度最高的非 uncertain 框；跟高单独仲裁。

        跟高专用仲裁（heel_arbitration 开启时）：对通过门控的所有框按
        (1 - 门控无鞋概率) × sqrt(框面积) 加权融合 4 类跟高分布；融合 margin
        < 0.05，或 P(高跟) >= 0.45 且未达 top1，或任一单框满足该条件时，
        标记“跟高待复核”。返回 (tags, has_shoe, uncertain_skip, h_info)。
        """
        tagged = [d for d in dets if d.get("tags_box")]
        confident = [d for d in tagged if not d["uncertain"]]
        h_info = {"h_review": False, "h_margin": None, "p_high": None,
                  "h_fused": None}
        if not confident:
            return [], False, bool(tagged), h_info
        best = max(confident, key=lambda d: d["conf"])
        tags = list(best["tags_box"])
        hs = [d for d in tagged if d.get("h_probs")]
        if not self.heel_arbitration or not hs:
            return tags, True, False, h_info
        w = []
        for d in hs:
            area = max((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]), 1.0)
            gate_shoe = max(0.0, 1.0 - float(d.get("gate", 0.0)))
            w.append(gate_shoe * area ** 0.5)
        wsum = sum(w) or 1.0
        fused = np.zeros(4, dtype=np.float64)
        for wi, d in zip(w, hs):
            fused += wi * np.asarray(d["h_probs"], dtype=np.float64)
        fused /= wsum
        order = np.argsort(fused)[::-1]
        top1, top2 = int(order[0]), int(order[1])
        margin = float(fused[top1] - fused[top2])
        p_high = float(fused[2])
        per_box = [(float(d["h_probs"][2]), int(np.argmax(d["h_probs"]))) for d in hs]
        gray = (margin < HEEL_REVIEW_MARGIN
                or (top1 != 2 and p_high >= HEEL_REVIEW_HIGH_P)
                or any(ph >= HEEL_REVIEW_HIGH_P and top != 2 for ph, top in per_box))
        if tags:
            tags[0] = self.h_names[top1]
        h_info = {"h_review": bool(gray), "h_margin": round(margin, 4),
                  "p_high": round(p_high, 4),
                  "h_fused": [round(float(x), 4) for x in fused]}
        return tags, True, False, h_info

    @staticmethod
    def _empty_result(raw_n):
        return {"has_shoe": False, "detections": [], "tags": [], "fallback": False,
                "small_filtered": int(raw_n), "uncertain_skip": False}

    def recognize_batch(self, images):
        """跨图真批量推理：一次 YOLO 检测 + 一次门控 + 一次 Pose + 一次属性。

        与逐张 recognize 的结果字段完全一致；返回与 images 等长的列表。
        """
        n = len(images)
        if n == 0:
            return []
        ims = [to_upright_rgb(im) for im in images]

        # 1) 检测：按 (w, h) 同尺寸分桶批量推理，保持与单张完全一致的 rect letterbox；
        #    仅同尺寸图片合并进同一批，避免混合尺寸改变检测框
        raw_per = [[] for _ in range(n)]
        if self.shoe_det is not None:
            size_groups = {}
            for i, im in enumerate(ims):
                size_groups.setdefault(im.size, []).append(i)
            for idxs in size_groups.values():
                sub = [ims[i] for i in idxs]
                try:
                    rs = self.shoe_det(sub, verbose=False, conf=self.det_conf,
                                       iou=DET_IOU, imgsz=DET_IMGSZ, device=DEV_ARG,
                                       quantize=16 if self.fp16 else None)
                    if len(rs) != len(idxs):
                        raise RuntimeError("det batch len mismatch")
                except Exception:
                    rs = [self.shoe_det(im, verbose=False, conf=self.det_conf,
                                        iou=DET_IOU, imgsz=DET_IMGSZ, device=DEV_ARG,
                                        quantize=16 if self.fp16 else None)[0]
                          for im in sub]
                for i, r in zip(idxs, rs):
                    if r.boxes is None:
                        continue
                    for b in r.boxes:
                        raw_per[i].append({"box": [float(v) for v in b.xyxy[0].tolist()],
                                           "conf": float(b.conf)})

        # 2) 逐图过滤 + 裁框，所有图的框合并成一个大 batch
        boxes_per = []
        results = [None] * n
        for i, im in enumerate(ims):
            raw = suppress_contained(raw_per[i])
            boxes = [d["box"] for d in raw if self._box_ok(d["box"], im)]
            boxes_per.append((raw, boxes))
            if not boxes:
                # pose 兜底已关闭：无检测框直接判为无鞋/跳过
                results[i] = self._empty_result(len(raw))

        entries = []  # (图索引, 框索引, 裁切图)
        for i, (_raw, boxes) in enumerate(boxes_per):
            for j, b in enumerate(boxes):
                entries.append((i, j, crop_det(ims[i], b)))
        if not entries:
            return results

        # 3) 门控：所有图的候选框一次前向
        gate_x = torch.stack([
            self._gate_x(e[2], ims[e[0]], boxes_per[e[0]][1][e[1]])
            for e in entries
        ]).to(DEV, non_blocking=True)
        with torch.inference_mode(), self._amp():
            pnos = torch.sigmoid(self.gate(gate_x)).squeeze(1)
        pnos = pnos.float().cpu().numpy()

        dets_per = []
        for _raw, boxes in boxes_per:
            dets_per.append([
                {"box": [round(float(v), 2) for v in b],
                 "gate": 0.0, "tags": [], "conf": 0.0,
                 "margin": 0.0, "uncertain": False, "wood": False, "g": 0.0}
                for b in boxes])
        for k, (i, j, _c) in enumerate(entries):
            dets_per[i][j]["gate"] = round(float(pnos[k]), 4)

        passed = [k for k in range(len(entries)) if float(pnos[k]) < self.gate_thr]
        if passed:
            # 4) Pose：同尺寸分桶批量推理，保持与单张一致的几何特征
            persons_map = {}
            if self.dualpose:
                need_pose = [(i, ims[i]) for i in sorted({entries[k][0] for k in passed})]
                persons_map = self._pose_persons_batch(need_pose)

                # 5) 属性双流：所有图的所有通过框合并成一个 Tensor batch
                xa = torch.stack([ct.ATTR_TF(letterbox(entries[k][2], SIZE))
                                  for k in passed]).to(DEV, non_blocking=True)
                xb = torch.stack([
                    ct.ATTR_TF(letterbox(
                        context_crop(ims[entries[k][0]],
                                     boxes_per[entries[k][0]][1][entries[k][1]]),
                        SIZE_CTX))
                    for k in passed]).to(DEV, non_blocking=True)
                ps = torch.tensor([
                    pose_features(
                        boxes_per[entries[k][0]][1][entries[k][1]],
                        ims[entries[k][0]].width, ims[entries[k][0]].height,
                        persons_map.get(entries[k][0], []))
                    for k in passed], dtype=torch.float32).to(DEV, non_blocking=True)
                with torch.inference_mode(), self._amp():
                    h, t, c, g = self.attr(xa, xb, ps)
            else:
                rois = torch.stack([ct.ATTR_TF(letterbox(entries[k][2], SIZE))
                                    for k in passed]).to(DEV, non_blocking=True)
                with torch.inference_mode(), self._amp():
                    h, t, c, g = self.attr(rois)

            with torch.inference_mode():
                ph_l = torch.softmax(h.float(), 1).cpu().numpy()
                pt_l = torch.softmax(t.float(), 1).cpu().numpy()
                pb_l = torch.softmax(c.float()[:, :3], 1).cpu().numpy()
                pf_l = torch.sigmoid(c.float()[:, 3]).cpu().numpy()
                pg_l = torch.sigmoid(g.float()).cpu().numpy()
            for j, k in enumerate(passed):
                tags, conf, margin, unc, wood, pg, bp, fp, low = self._labels(
                    ph_l[j], pt_l[j], pb_l[j], float(pf_l[j]), float(pg_l[j]))
                i, bi, _c = entries[k]
                dets_per[i][bi].update({
                    "tags": tags, "tags_box": list(tags),
                    "h_probs": [round(float(x), 4) for x in ph_l[j]],
                    "b_idx": int(pb_l[j].argmax()),
                    "conf": round(conf, 4),
                    "margin": round(margin, 4), "uncertain": bool(unc),
                    "wood": bool(wood), "g": round(pg, 4),
                    "base_prob": round(float(bp), 4),
                    "fish_prob": round(float(fp), 4),
                    "low_heel": bool(low)})

        # 6) 逐图聚合，保持与单张 recognize 完全相同的返回结构
        for i, (raw, boxes) in enumerate(boxes_per):
            if results[i] is not None:
                continue
            # 最终输出只保留通过门控的检测框；被门控拒绝的水龙头/背景框不再返回
            kept = [d for d in dets_per[i] if d.get("tags_box")]
            # 4 分类模型：任一单鞋判为低跟且 p(低跟)>0.60，整图跳过
            if any(d.get("low_heel") for d in kept):
                results[i] = {"has_shoe": False, "detections": kept, "tags": [],
                              "fallback": False,
                              "small_filtered": len(raw) - len(boxes),
                              "uncertain_skip": False,
                              "skip_reason": "低跟/平底--自动排除"}
                continue
            tags, has, unc_skip, h_info = self._final(kept)
            results[i] = {"has_shoe": has, "detections": kept, "tags": tags,
                          "fallback": False,
                          "small_filtered": len(raw) - len(boxes),
                          "uncertain_skip": unc_skip,
                          "h_review": bool(h_info.get("h_review")),
                          "h_margin": h_info.get("h_margin"),
                          "p_high": h_info.get("p_high"),
                          "review_reason": "跟高待复核" if h_info.get("h_review") else ""}
        return results

    def recognize(self, im):
        return self.recognize_batch([im])[0]



def main():
    gate_f = ROOT / "models" / "ns_cnn_基座.pt"
    attr_f = ROOT / "models" / "attr_cnn_v9.pt"
    det_f = ROOT / "models" / "shoe_det_基座.pt"
    if not gate_f.exists() or not attr_f.exists():
        print(f"SKIP 缺少门控/属性模型: {gate_f} {attr_f}", flush=True)
        return
    pipe = PipelineV2.load(gate_f, attr_f,
                           shoe_det_path=det_f if det_f.exists() else None)
    if not det_f.exists():
        print(f"SKIP 鞋检测模型不存在（{det_f.name}），仅测试回退逻辑", flush=True)
    pos = ROOT / "正样本"
    files = [p for p in pos.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    if not files:
        print(f"SKIP 正样本为空: {pos}", flush=True)
        return
    random.seed(0)
    for p in random.sample(files, min(3, len(files))):
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            res = pipe.recognize(im)
        print(p, flush=True)
        print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
