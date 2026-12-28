# -*- coding: utf-8 -*-
"""正样本清单（正样本/tags.json）读取工具。

优先使用清单中的标签；清单没有该图片时才回退到文件夹名解析，
这样正样本目录可以按作品集/压缩包自由整理。
"""
import json
from pathlib import Path

import classify_to_train1 as ct

POS_ROOT = ct.ROOT / "正样本"
MANIFEST_F = POS_ROOT / "tags.json"
H = ct.H_NAMES4
T = ct.T_NAMES
BASE = ["一字带", "全包", "半包"]
TRAIN_DATA_SOURCE = "sample_manifests"
DETECTOR_DATA_SOURCE_FILE = "data_source.txt"


def checkpoint_uses_sample_manifests(checkpoint: Path, dataset: Path | None = None) -> bool:
    """校验断点可确认来自当前样本清单训练流程。"""
    try:
        if dataset is not None:
            marker = dataset / DETECTOR_DATA_SOURCE_FILE
            return (marker.read_text(encoding="utf-8").strip() == TRAIN_DATA_SOURCE
                    and marker.stat().st_mtime_ns <= checkpoint.stat().st_mtime_ns)
        if not checkpoint.is_file():
            return False
        meta = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
        return isinstance(meta, dict) and meta.get("data_source") == TRAIN_DATA_SOURCE
    except (OSError, ValueError):
        return False


def parse_folder(name: str):
    """从旧属性文件夹名解析标签（兼容兜底）。"""
    g = 1 if name.startswith("木履") else 0
    parts = [p.replace("半包(中间镂空)", "半包") for p in name.split("---")]
    tokens = []
    for p in parts:
        tokens += [x for x in p.split("+") if x]
    hs = [p for p in tokens if p in H]
    if g == 0 and not hs:
        hs = [x for x in H if x in name]
    ts = [p for p in tokens if p in T]
    bases = [p for p in tokens if p in BASE]
    h = H.index(max(hs, key=H.index)) if (g == 0 and hs) else -1
    t = T.index(ts[0]) if g == 0 and len(ts) == 1 else -1
    base = BASE.index(bases[0]) if g == 0 and len(bases) == 1 else -1
    fish = 1 if (g == 0 and "鱼嘴" in tokens) else 0
    return h, t, base, fish, g


def rel_key(path) -> str:
    return Path(path).resolve().relative_to(POS_ROOT.resolve()).as_posix()


def norm_key(k: str) -> str:
    return str(k).replace("\\", "/").lower()


def load_manifest(path=None):
    p = Path(path) if path else MANIFEST_F
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, dict):
                out[norm_key(k)] = v
    return out


def lookup(manifest, src):
    try:
        return manifest.get(norm_key(rel_key(src)))
    except Exception:
        return None


def labels_from_entry(e):
    """兼容新结构 attr_dict 与旧结构 h/t/base/fish/g。"""
    try:
        ad = e.get("attr_dict")
        if isinstance(ad, dict):
            return (int(ad.get("h", -1)), int(ad.get("t", -1)),
                    int(ad.get("b", -1)), int(ad.get("fish", -1)),
                    int(ad.get("g", 0)))
        return (int(e.get("h", -1)), int(e.get("t", -1)),
                int(e.get("base", -1)), int(e.get("fish", -1)),
                int(e.get("g", 0)))
    except Exception:
        return (-1, -1, -1, -1, 0)


def tags_from_entry(e):
    t = e.get("tags")
    if isinstance(t, list):
        return [str(x) for x in t]
    t = e.get("标签")
    return [str(x) for x in t] if isinstance(t, list) else []


def boxes_from_entry(e):
    for key in ("boxes", "检测框"):
        b = e.get(key)
        if isinstance(b, list) and b:
            return [[float(v) for v in x] for x in b if isinstance(x, (list, tuple))]
    main = e.get("主框")
    if isinstance(main, list) and len(main) == 4:
        return [[float(v) for v in main]]
    return []


def main_box_from_entry(e):
    boxes = boxes_from_entry(e)
    if not boxes:
        return []
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def is_box_refined(e):
    return bool(e.get("box_refined", False))


def is_hard_example(e):
    return bool(e.get("hard_example", False))


def labels_for(src, folder: str, manifest=None):
    """清单优先；不在清单中才回退文件夹名。manifest 传 {} 则强制回退。"""
    if manifest is None:
        manifest = load_manifest()
    e = lookup(manifest, src)
    if e is not None:
        return labels_from_entry(e)
    return parse_folder(folder)


def manifest_items(path=None, pos_root=None):
    """按清单枚举现存正样本；主框已含检测外扩，可直接裁切。"""
    p = Path(path) if path else MANIFEST_F
    root = Path(pos_root) if pos_root else POS_ROOT
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    out = []
    if not isinstance(raw, dict):
        return out
    for rel, e in raw.items():
        if not isinstance(e, dict):
            continue
        src = root / rel
        if not src.exists():
            continue
        main = main_box_from_entry(e)
        h, t, base, fish, g = labels_from_entry(e)
        out.append({"src": str(src), "rel": rel,
                    "box": main, "boxes": boxes_from_entry(e),
                    "tags": tags_from_entry(e),
                    "box_refined": is_box_refined(e),
                    "hard_example": is_hard_example(e),
                    "det_hard_example": bool(e.get("det_hard_example", False)),
                    "h": h, "t": t, "base": base, "fish": fish, "g": g})
    return out


def main_rows(meta):
    """每张源图取面积最大的主框（与属性训练保持一致）。"""
    best = {}
    for r in meta.get("pos", []):
        x1, y1, x2, y2 = r["box"]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if r["src"] not in best or area > best[r["src"]][0]:
            best[r["src"]] = (area, r)
    return [v[1] for v in best.values()]
