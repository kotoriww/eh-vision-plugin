# -*- coding: utf-8 -*-
"""CNN 全链路：给 测试识别压缩包1 内全部图片打 tag，按 带tag的结构 规范输出到 训练3。
链路：ResNet-18 无鞋门控 → YOLO-Pose 脚部 ROI → ResNet-18 属性模型（跟高/透明/鞋型/木履）。
输出文件名 = 缓存名（解压时已加压缩包名前15字符--前缀）原样沿用。
"""
import io
import json
import os
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import resnet18

from roi_utils import foot_crop, letterbox

SRC = Path(r"H:\EH视觉识别插件\测试识别压缩包1")
DST = Path(os.environ.get("TRAIN3_DST", r"H:\EH视觉识别插件\训练3"))
WORK = Path(r"H:\EH视觉识别插件\训练工作区\scan3")
ROOT = Path(r"H:\EH视觉识别插件")
CNN_F = ROOT / "models" / "ns_cnn_v6.pt"
ATTR_F = ROOT / "models" / "attr_cnn_v4.pt"
GATE_THR = 0.55
H_NAMES = ["中跟", "高跟", "恨天高"]
# 打标清单/4 分类训练使用：0 低跟、1 中跟、2 高跟、3 恨天高
H_NAMES4 = ["低跟", "中跟", "高跟", "恨天高"]
T_NAMES = ["非透明", "透明"]
C_NAMES = ["一字带", "全包", "半包", "鱼嘴"]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# 标签特征规范：人工定义，训练时作为标注/校验提示使用（CNN 输入仍只有图像）
TAG_FEATURES = {
    "中跟": {
        "高度cm": [5, 8],
        "检索词": ["中跟鞋", "5cm中跟", "6cm中跟", "7cm单鞋", "通勤中跟"],
        "视觉特征": [
            "足弓倾斜坡度平缓，脚背到鞋头角度自然",
            "鞋跟呈中短柱状，跟长明显短于鞋头长度，视觉重心稳健",
            "前脚掌贴地无防水台，单层薄鞋底",
            "常见粗跟、方跟或适中细跟",
        ],
        "排除": ["平底", "3cm猫跟", "厚防水台", "坡跟"],
    },
    "高跟": {
        "高度cm": [8, 11],
        "检索词": ["高跟鞋", "8cm高跟", "10cm细高跟", "尖头高跟单鞋", "酒杯跟"],
        "视觉特征": [
            "足弓明显陡峭，前掌与后跟落差大",
            "鞋跟修长纤细，跟高接近或超过前脚掌鞋面长度",
            "后跟杯显著高于前掌鞋头",
            "前底轻薄或仅有极薄内防水台",
        ],
        "排除": ["厚重防水台", "厚底松糕", "中低跟"],
    },
    "恨天高": {
        "高度cm": [11, 20],
        "检索词": ["恨天高", "12cm超高跟", "14cm防水台高跟鞋", "超厚底高跟", "夜店超高跟"],
        "视觉特征": [
            "前脚掌带明显加厚防水台（通常 2cm–5cm 以上）",
            "足部倾斜角度近乎垂直，陡坡造型",
            "超长细跟或超粗厚跟，与前厚底形成双高支撑",
            "双层防水台或垫高鞋头设计",
        ],
        "排除": ["单层薄底", "普通高跟", "平底松糕鞋"],
    },
    "鱼嘴": {
        "检索词": ["鱼嘴鞋", "露趾鱼嘴", "鱼嘴高跟鞋", "前镂空单鞋"],
        "视觉特征": [
            "鞋头最前端有圆形或椭圆形小开口",
            "仅露出大脚趾或前 1-3 根脚趾，其余脚趾仍被鞋头包住",
            "前脚掌左右两侧鞋面完整包裹，区别于全露趾凉鞋",
        ],
        "排除": ["全露趾凉鞋", "全封闭尖头/圆头"],
    },
    "一字带": {
        "检索词": ["一字带凉鞋", "一字扣带高跟", "细带凉鞋", "露脚背一字带"],
        "视觉特征": [
            "脚趾上方仅一条横向细带或窄带",
            "脚背、足弓及脚面大面积裸露",
            "脚踝处通常有细一字扣带，后跟敞开或仅带后跟片",
        ],
        "排除": ["包头鞋面", "侧面鞋帮", "罗马交叉绑带"],
    },
    "半包": {
        "检索词": ["侧空单鞋", "中空高跟鞋", "半包单鞋", "前后包中空鞋", "两段式单鞋"],
        "视觉特征": [
            "前包脚趾、后包后跟，前后两端有完整鞋面与后跟杯",
            "足弓处与鞋身中间两侧完全镂空，侧面呈凹字形或前后分离",
            "前鞋面与后跟在足弓腰部断开，仅靠鞋底与鞋跟连接",
        ],
        "排除": ["全包侧围", "后空包头凉鞋（穆勒鞋/玛丽珍后空）", "一字带"],
    },
    "全包": {
        "检索词": ["全包单鞋", "浅口单鞋", "包头包跟高跟鞋", "职业工作单鞋", "船鞋"],
        "视觉特征": [
            "鞋头到后跟为连续完整的整片鞋面，无断裂或分段",
            "后跟全封闭，两侧鞋帮完整包覆足弓",
            "鞋身表面、侧面及后跟无镂空、开孔或露肤设计",
        ],
        "排除": ["侧空", "后空", "鱼嘴开口", "脚踝绑带"],
    },
}

# 训练/标注必须遵守的规则（写入训练报告，供数据校验）
TAG_RULES = [
    "跟高整档取命中的最高一档；木履无视跟高",
    "鞋型基础类三选一：一字带 / 全包 / 半包",
    "鱼嘴独立于基础鞋型，可与一字带/全包/半包任意组合",
    "鱼嘴仅在鞋头前端小开口、只露出 1-3 根脚趾时成立",
    "全包要求鞋头到后跟连续整片鞋面，无侧空/后空/开口",
]

CNN_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
CNN_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def cnn_crop(im):
    """门控输入：底部 60% → 256 → 中心裁 224（与训练一致）。"""
    w, h = im.size
    v = im.crop((0, int(h * 0.4), w, h)).resize((256, 256), Image.Resampling.LANCZOS)
    v = v.crop((16, 16, 240, 240))
    a = np.asarray(v, dtype=np.float32) / 255.0
    a = (a - CNN_MEAN) / CNN_STD
    return torch.from_numpy(a).permute(2, 0, 1)


class AttrNet(nn.Module):
    def __init__(self):
        super().__init__()
        m = resnet18(weights=None)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.head_h = nn.Linear(512, 3)
        self.head_t = nn.Linear(512, 2)
        self.head_c = nn.Linear(512, 4)
        self.head_g = nn.Linear(512, 1)

    def forward(self, x):
        f = self.backbone(x).flatten(1)
        return self.head_h(f), self.head_t(f), self.head_c(f), self.head_g(f).squeeze(1)


ATTR_TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_models():
    from ultralytics import YOLO
    dc = torch.load(CNN_F, map_location="cpu", weights_only=False)
    gate = resnet18(weights=None)
    gate.fc = nn.Linear(gate.fc.in_features, 1)
    gate.load_state_dict(dc["model"])
    gate = gate.to(DEV).eval()
    gate_thr = GATE_THR
    da = torch.load(ATTR_F, map_location="cpu", weights_only=False)
    attr = AttrNet()
    attr.load_state_dict(da["model"])
    attr = attr.to(DEV).eval()
    th = da.get("thresholds", {})
    aconf = float(th.get("conf", 0.5))
    amargin = float(th.get("margin", 0.05))
    pose = YOLO(str(ROOT / "models" / "pose" / "yolov8n-pose.pt"))
    print(f"cnn ready gate_thr={gate_thr} attr_conf={aconf} attr_margin={amargin}", flush=True)
    return gate, gate_thr, attr, aconf, amargin, pose


CACHE = WORK / "test_extract"


def ensure_cache(arc):
    """解压到持久缓存（只解一次，后续运行直接读缓存，不删）。"""
    d = CACHE / arc.stem
    marker = d / ".extracted"
    if marker.exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    pre = arc.stem[:15] + "--"
    if arc.suffix.lower() == ".zip":
        with zipfile.ZipFile(arc) as z:
            for info in z.infolist():
                if info.is_dir() or Path(info.filename).suffix.lower() not in EXTS:
                    continue
                try:
                    data = z.read(info)
                except Exception as e:
                    print(f"SKIP bad member {arc.name}/{info.filename}: {e}", flush=True)
                    continue
                base = pre + Path(info.filename).name
                dst = d / base
                k = 2
                while dst.exists():
                    dst = d / f"{Path(base).stem}_{k}{Path(base).suffix}"
                    k += 1
                dst.write_bytes(data)
    elif arc.suffix.lower() == ".rar":
        r = subprocess.run(["tar", "-xf", str(arc), "-C", str(d)], capture_output=True)
        if r.returncode != 0:
            print(f"RAR FAIL {arc.name}: {r.stderr[:200]}", flush=True)
        for f in sorted(d.rglob("*")):
            if f.is_file() and f.suffix.lower() in EXTS and not f.name.startswith(pre):
                base = pre + f.name
                dst = f.with_name(base)
                k = 2
                while dst.exists():
                    dst = f.with_name(f"{Path(base).stem}_{k}{Path(base).suffix}")
                    k += 1
                f.rename(dst)
    marker.write_text("ok", encoding="utf-8")
    return d


def cached_test_images():
    out = []
    for arc in sorted([p for p in SRC.iterdir() if p.suffix.lower() in (".zip", ".rar")]):
        d = ensure_cache(arc)
        out += [f for f in sorted(d.rglob("*")) if f.is_file() and f.suffix.lower() in EXTS]
    return out


def iter_archive(arc):
    """yield (member_name, bytes)，读持久缓存。"""
    d = ensure_cache(arc)
    for f in sorted(d.rglob("*")):
        if f.is_file() and f.suffix.lower() in EXTS:
            yield f.name, f.read_bytes()


def main():
    torch.set_num_threads(4)
    gate, gate_thr, attr, aconf, amargin, pose = load_models()
    DST.mkdir(parents=True, exist_ok=True)
    tags = {}
    cand = {}
    stats = {}
    total = lowconf = skipped = 0
    pred_log = []
    state_f = WORK / "train3_state.json"
    state = json.loads(state_f.read_text(encoding="utf-8")) if state_f.exists() else {"done": []}
    if DST.exists():
        for d in sorted(DST.iterdir()):
            if not d.is_dir() or d.name in ("已tag未识别", "预筛误跳过", "无法准确识别"):
                continue
            tj = d / "tags.json"
            if tj.exists():
                tags[d.name] = json.loads(tj.read_text(encoding="utf-8"))
            stats[d.name] = len([f for f in d.iterdir() if f.suffix.lower() in EXTS])
        total = sum(stats.values())
        print(f"resume: {len(state['done'])} arcs done, {total} imgs existing", flush=True)
    t0 = time.time()
    arcs = sorted([p for p in SRC.iterdir() if p.suffix.lower() in (".zip", ".rar")])
    for ai, arc in enumerate(arcs):
        if arc.name in state["done"]:
            continue
        batch = []
        n_arc = 0

        def flush(batch):
            nonlocal total, lowconf, skipped
            if not batch:
                return 0

            def dec(nd):
                name, data = nd
                try:
                    im = Image.open(io.BytesIO(data))
                    im.load()
                    return (name, data, ImageOps.exif_transpose(im).convert("RGB"))
                except Exception:
                    return None

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=8) as ex:
                decs = [d for d in ex.map(dec, batch) if d]
            if not decs:
                return 0
            # 1) 无鞋门控（CNN）
            with ThreadPoolExecutor(max_workers=8) as ex:
                sqc = list(ex.map(cnn_crop, [im for _, _, im in decs]))
            with torch.inference_mode():
                outs = []
                for q in range(0, len(sqc), 128):
                    outs.append(torch.sigmoid(
                        gate(torch.stack(sqc[q:q + 128]).to(DEV))).squeeze(1).cpu().numpy())
                pnos = np.concatenate(outs)
            keep = []
            for k, d in enumerate(decs):
                if float(pnos[k]) >= gate_thr:
                    skipped += 1
                    pred_log.append([d[0], "跳过-无鞋"])
                else:
                    keep.append(d)
            if not keep:
                return 0
            ok = [(n, d) for n, d, _ in keep]
            ims = [im for _, _, im in keep]
            # 2) 姿态 → 脚部 ROI（与训练一致；失败回退整图）
            results = pose(ims, verbose=False, conf=0.35, imgsz=640)
            rois = []
            for im, r in zip(ims, results):
                crop = foot_crop(im, r)
                rois.append(ATTR_TF(letterbox(crop if crop is not None else im)))
            # 3) CNN 属性
            ph_l, pt_l, pc_l, pg_l = [], [], [], []
            with torch.inference_mode():
                for q in range(0, len(rois), 32):
                    h, t, c, g = attr(torch.stack(rois[q:q + 32]).to(DEV))
                    ph_l.append(torch.softmax(h.float(), 1).cpu().numpy())
                    pt_l.append(torch.softmax(t.float(), 1).cpu().numpy())
                    pc_l.append(torch.softmax(c.float(), 1).cpu().numpy())
                    pg_l.append(torch.sigmoid(g.float()).cpu().numpy())
            ph = np.concatenate(ph_l); pt = np.concatenate(pt_l)
            pc = np.concatenate(pc_l); pg = np.concatenate(pg_l)
            for j, (name, data) in enumerate(ok):
                if float(pg[j]) >= 0.5:
                    folder, tg = "木履--无视跟高", ["木履", "无视跟高"]
                    conf, margin = float(pg[j]), 1.0
                    pred = ["木履", "无视跟高"]
                else:
                    hi, ti, ci = int(ph[j].argmax()), int(pt[j].argmax()), int(pc[j].argmax())
                    hh, ttn, cc = H_NAMES[hi], T_NAMES[ti], C_NAMES[ci]
                    craw = "半包(中间镂空)" if cc == "半包" else cc
                    folder, tg = f"{hh}---{ttn}---{craw}", [hh, ttn, craw]
                    conf = max(float(ph[j][hi]), float(pc[j][ci]))
                    hs = np.sort(ph[j])[::-1]
                    margin = float(hs[0] - hs[1])
                    pred = [hh, ttn, craw]
                if tg is not None and (conf < aconf or margin < amargin):
                    folder, tg = "无法准确识别", None
                pred_log.append([name, folder])
                d = DST / folder
                d.mkdir(parents=True, exist_ok=True)
                dst = d / name
                k = 2
                while dst.exists():
                    dst = d / f"{Path(name).stem}_{k}{Path(name).suffix}"
                    k += 1
                dst.write_bytes(data)
                if tg is not None:
                    tags.setdefault(folder, {})[dst.name] = tg
                else:
                    cand[dst.name] = {"pred": pred, "conf": round(conf, 3),
                                      "margin": round(margin, 3)}
                stats[folder] = stats.get(folder, 0) + 1
                total += 1
                if conf < aconf:
                    lowconf += 1
            return len(ok)

        for name, data in iter_archive(arc):
            batch.append((name, data))
            if len(batch) >= 64:
                n_arc += flush(batch) or 0
                batch = []
        n_arc += flush(batch) or 0
        state["done"].append(arc.name)
        state_f.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        print(f"[{ai+1}/{len(arcs)}] {arc.name}: {n_arc} imgs, total={total} "
              f"{round(time.time()-t0)}s", flush=True)
    for folder, tg in tags.items():
        d = DST / folder
        (d / "tags.json").write_text(json.dumps(tg, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = ["文件名,标签"] + [f"{n},{'|'.join(t)}" for n, t in tg.items()]
        (d / "tags.csv").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    if cand:
        d = DST / "无法准确识别"
        d.mkdir(parents=True, exist_ok=True)
        (d / "候选tag.json").write_text(json.dumps(cand, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"total": total, "skipped_no_shoe": skipped, "lowconf": lowconf,
              "uncertain": len(cand), "folders": stats}
    (WORK / "train3_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (WORK / "prefilter_skipped.json").write_text("[]", encoding="utf-8")
    (WORK / "predictions_pure.json").write_text(json.dumps(pred_log, ensure_ascii=False), encoding="utf-8")
    print("DONE", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
