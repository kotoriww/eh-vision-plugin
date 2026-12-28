# -*- coding: utf-8 -*-
"""正样本清单（正样本/tags.json）读取工具。

优先使用清单中的标签；清单没有该图片时才回退到文件夹名解析，
这样正样本目录可以按作品集/压缩包自由整理。
"""
import json
import os
import sqlite3
from pathlib import Path

import classify_to_train1 as ct

POS_ROOT = ct.ROOT / "正样本"
MANIFEST_F = POS_ROOT / "tags.json"
DEFAULT_DB = ct.ROOT / "webapp" / "eh_state.db"
H = ct.H_NAMES4
T = ct.T_NAMES
BASE = ["一字带", "全包", "半包"]
TRAIN_DATA_SOURCE = "sample_manifests"
DETECTOR_DATA_SOURCE_FILE = "data_source.txt"


def _norm_db_path_key(path) -> str:
    try:
        return str(Path(path).resolve()).replace("\\", "/").lower()
    except Exception:
        return str(path).replace("\\", "/").lower()


def resolve_db_path(db_path=None) -> Path:
    raw = str(db_path or "").strip() or os.environ.get("EH_STATE_DB", "").strip()
    return Path(raw) if raw else DEFAULT_DB


def _open_ro_db(db_path=None):
    p = resolve_db_path(db_path)
    if not p.is_file():
        return None
    try:
        uri = p.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn
    except Exception:
        return None


def load_samples_from_db(root, kind: str, db_path=None):
    """从 SQLite samples 表只读加载正/负样本清单；无数据库时返回 None。"""
    conn = _open_ro_db(db_path)
    if conn is None:
        return None
    try:
        rkey = _norm_db_path_key(root)
        rows = conn.execute(
            "SELECT rel, payload_json FROM samples WHERE root_key = ? AND kind = ? ORDER BY norm_rel",
            (rkey, str(kind)),
        ).fetchall()
        if not rows and conn.execute(
            "SELECT 1 FROM migrations WHERE key IN (?, ?)",
            (f"samples:{kind}:{rkey}", f"rev:samples:{rkey}:{kind}"),
        ).fetchone() is None:
            return None
        out = {}
        for row in rows:
            try:
                obj = json.loads(row["payload_json"])
                if isinstance(obj, dict):
                    out[str(row["rel"])] = obj
            except Exception:
                continue
        return dict(sorted(out.items(), key=lambda item: item[0].lower()))
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()


def load_split_from_db(split_file, db_path=None):
    """从 SQLite val_splits 表只读加载固定验证集切分；无记录时返回 None。"""
    conn = _open_ro_db(db_path)
    if conn is None:
        return None
    try:
        skey = _norm_db_path_key(split_file)
        row = conn.execute(
            "SELECT payload_json FROM val_splits WHERE split_key = ?",
            (skey,),
        ).fetchone()
        if row is None:
            return None
        obj = json.loads(row["payload_json"])
        return obj if isinstance(obj, dict) else None
    except (sqlite3.OperationalError, ValueError):
        return None
    finally:
        conn.close()


def load_manifest_or_db(manifest_or_root, kind: str, db_path=None) -> dict:
    """优先从 SQLite 读取样本清单；仅在无数据库文件时回退读取 JSON。"""
    p = Path(manifest_or_root)
    root = p.parent if p.suffix.lower() == ".json" else p
    db_data = load_samples_from_db(root, kind, db_path=db_path)
    if db_data is not None:
        return db_data
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}
    return {}


def load_split_or_db(split_file, db_path=None) -> dict:
    """优先从 SQLite 读取固定验证集；仅在库中无记录时回退读取 flagship_split.json。"""
    db_data = load_split_from_db(split_file, db_path=db_path)
    if isinstance(db_data, dict):
        return db_data
    p = Path(split_file)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}
    return {}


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
