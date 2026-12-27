# -*- coding: utf-8 -*-
"""模型版本清理：每个系列仅保留最新 N 个，保护现役与基座权重。

系列：shoe_det_v* / ns_cnn_v* / attr_cnn_v*
保护：active_models.json 中现役权重、*基座*.pt、yolo*.pt 等非版本文件。
"""
import json
import re
from pathlib import Path

from project_paths import ROOT, WORK

MODELS = ROOT / "models"
FAMILIES = {
    "shoe_det": re.compile(r"^shoe_det_v\d+.*\.pt$"),
    "ns_cnn": re.compile(r"^ns_cnn_v\d+.*\.pt$"),
    "attr_cnn": re.compile(r"^attr_cnn_v\d+.*\.pt$"),
}
KEEP = 3


EVAL_DIR = WORK / "studio_output" / "eval"
BACKUP_MODELS_DIR = WORK / "studio_output" / "models"


def active_names():
    try:
        d = json.loads((MODELS / "active_models.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RuntimeError("无法读取现役权重配置，已跳过权重清理") from e
    if not isinstance(d, dict) or any(
            not isinstance(d.get(k), str) or not (MODELS / d[k]).is_file()
            for k in ("det", "gate", "attr")):
        raise RuntimeError("现役权重配置缺少有效权重，已跳过权重清理")
    return {Path(d[k]).name for k in ("det", "gate", "attr")}


def protected_names(active):
    """保护现役权重、验证通过待热更新的候选权重以及最近一次回滚备份指针。"""
    names = set(active)
    try:
        for ep in EVAL_DIR.glob("*.json"):
            try:
                ev = json.loads(ep.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(ev, dict) and ev.get("validated"):
                for k in ("weights", "target_out", "base", "compare_to"):
                    v = ev.get(k)
                    if v:
                        names.add(Path(str(v)).name)
    except Exception:
        pass
    try:
        baks = sorted(BACKUP_MODELS_DIR.glob("active_*.json"),
                      key=lambda p: p.stat().st_mtime, reverse=True)
        if baks:
            bd = json.loads(baks[0].read_text(encoding="utf-8"))
            if isinstance(bd, dict):
                names.update(str(v) for v in bd.values() if v)
    except Exception:
        pass
    return names


def prune_models(keep=KEEP, dry_run=False):
    if keep < 0:
        raise ValueError("保留数量不能小于 0")
    active = active_names()
    protected = protected_names(active)
    kept, deleted = {}, []
    for fam, pat in FAMILIES.items():
        files = [p for p in MODELS.iterdir()
                 if p.is_file() and pat.match(p.name)]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        keep_files = files[:keep]
        keep_names = {p.name for p in keep_files}
        for p in files[keep:]:
            if p.name in protected or p.name in keep_names:
                keep_names.add(p.name)
                continue
            if not dry_run:
                p.unlink()
            deleted.append(p.name)
        kept[fam] = sorted(keep_names)
    return {"kept": kept, "deleted": deleted, "active": sorted(active),
            "protected": sorted(protected)}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=KEEP)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    print(json.dumps(prune_models(args.keep, args.dry_run),
                     ensure_ascii=False, indent=1))
