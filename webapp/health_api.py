# -*- coding: utf-8 -*-
"""只读数据健康检查 MVP（严禁修改清单、图像、验证集或任何样本数据）。

检查项与口径：
1. 缺图 (missing_image, error)：清单条目路径非法或对应图片文件不存在。
2. 坏图 (corrupt_image, error)：文件 0 字节，或 PIL 打开/校验/解码失败，或尺寸 <= 0。
3. 框异常：
   - box_non_finite (error)：框非 4 元素数值，或包含 NaN / Inf / 非数字。
   - box_degenerate (error)：x2 <= x1 或 y2 <= y1，或宽/高 < 1px。
   - box_out_of_bounds (error/warn)：坐标超出 [0, w]×[0, h]（超出 >2px 为 error，1~2px 为 warn）。
4. 非法标签 (invalid_label, error/warn)：
   - attr_dict 类型非法或字段值越界（h∈{-1..3}, t∈{-1..1}, b∈{-1..2}, fish∈{-1..1}, g∈{-1..1}）。
   - 属性互斥冲突（一字带 b==0 且鱼嘴 fish==1，或木履 g==1 同时携带其他属性）记为 warn。
5. linked_pos 关联异常：
   - linked_pos_orphan (error)：负样本 linked_pos 指向的正样本在正样本清单中不存在。
   - linked_pos_duplicate (warn)：多条负样本指向同一个正样本 linked_pos。
6. 训练/验证集重叠：
   - val_missing_entry (warn)：验证集列表中的相对路径不在清单中或文件缺失。
   - val_path_overlap (error)：验证集与训练集指向同一真实解析路径，或验证集同库内存在重复路径（跨正负库仅同名相对路径不按路径重叠误报，交由内容哈希或 linked_pos 校验）。
   - val_content_overlap (error)：分级内容查重（默认 tiered：Tier1 仅比 st_size -> Tier2 首尾 64KB 快哈希 -> Tier3 全文件 SHA-256 精确确认），避免默认全库重哈希。
"""
import csv
import hashlib
import io
import json
import math
import os
import re
import stat
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from cache_maintenance import atomic_cache_write, mark_cache_used

from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import BaseModel

VALID_CONTENT_MODES = frozenset({"tiered", "full"})
VALID_SEVERITIES = frozenset({"all", "error", "warn", "info"})
VALID_KINDS = frozenset({"all", "pos", "neg", "val"})
_HEALTH_HOOKS = {}

ISSUE_LABELS = {
    "missing_image": "缺图",
    "corrupt_image": "坏图",
    "box_non_finite": "非有限框",
    "box_degenerate": "退化框",
    "box_out_of_bounds": "越界框",
    "invalid_label": "非法标签",
    "linked_pos_orphan": "linked_pos 孤儿",
    "linked_pos_duplicate": "linked_pos 重复关联",
    "val_missing_entry": "验证集缺失条目",
    "val_path_overlap": "验证集同路径重叠",
    "val_content_overlap": "验证集同图内容重叠",
}

CHUNK_HEAD_TAIL = 65536  # Tier2 首尾抽样字节数（64KB）
MAX_WORKERS = min(8, max(4, os.cpu_count() or 4))  # Pillow 解码释放 GIL，4~8 线程可显著提速


class HealthStartReq(BaseModel):
    content_mode: str = "tiered"  # tiered | full


def _norm_rel(rel: str) -> str:
    return str(rel or "").replace("\\", "/").strip().lower()


def _resolve_under_root(root: Path, rel: str, root_resolved: Optional[Path] = None):
    """只读路径安全解析，返回 (Path | None, error_reason)。"""
    s = str(rel or "").replace("\\", "/").strip()
    if not s:
        return None, "清单键为空路径"
    if s.startswith("/") or re.match(r"^[A-Za-z]:", s) or s.startswith("//"):
        return None, f"非法绝对路径: {s}"
    if any(part in ("..", ".") for part in s.split("/") if part):
        return None, f"非法相对路径（含 .. 或 .）: {s}"
    try:
        root_r = root_resolved if root_resolved is not None else root.resolve()
        p = (root_r / s).resolve()
        p.relative_to(root_r)
        if p == root_r:
            return None, f"非法路径指向根目录: {s}"
        return p, ""
    except Exception as e:
        return None, f"路径解析失败: {e}"


def _read_raw_manifest(manifest_path: Path):
    """只读方式读取原始 tags.json，不做任何写回或自动字段清洗。"""
    if not manifest_path.exists():
        return {}, None
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}, f"清单根节点不是 JSON 对象: {manifest_path.name}"
        return raw, None
    except Exception as e:
        return {}, f"清单 JSON 解析失败: {e}"


def _inspect_image(path: Path, fsize: Optional[int] = None):
    """只读检查图片完整性与 EXIF 校正后尺寸（单次打开+完整解码，避免 verify+load 重复解码）。

    返回 (size_tuple | None, file_size, err_msg)。
    """
    if fsize is None:
        try:
            st = path.stat()
            fsize = int(st.st_size)
        except OSError as e:
            return None, 0, f"无法读取文件状态: {e}"
    if fsize <= 0:
        return None, 0, "图片文件为空（0 字节）"
    try:
        if path.suffix.lower() == ".png":
            with Image.open(path) as im_v:
                im_v.verify()
        with Image.open(path) as im:
            w, h = im.size
            orientation = 1
            try:
                orientation = int(im.getexif().get(0x0112, 1) or 1)
            except Exception:
                orientation = 1
            im.load()
        if orientation in (5, 6, 7, 8):
            w, h = h, w
        if not w or not h or w <= 0 or h <= 0:
            return None, fsize, f"图片尺寸异常: {w}x{h}"
        return (int(w), int(h)), fsize, ""
    except Exception as e:
        return None, fsize, f"图片损坏或无法解码: {e}"


def _quick_hash(path: Path, fsize: int) -> str:
    """Tier2 快速指纹：size + 前 64KB + 后 64KB 的 SHA-256。"""
    h = hashlib.sha256()
    h.update(str(fsize).encode("ascii"))
    h.update(b":")
    with path.open("rb") as f:
        if fsize <= CHUNK_HEAD_TAIL * 2:
            h.update(f.read())
        else:
            h.update(f.read(CHUNK_HEAD_TAIL))
            f.seek(max(0, fsize - CHUNK_HEAD_TAIL))
            h.update(f.read(CHUNK_HEAD_TAIL))
    return h.hexdigest()


def _full_sha256(path: Path) -> str:
    """Tier3 全文件精确 SHA-256。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(262144)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _is_strict_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_boxes(kind: str, rel: str, abs_path: str, boxes_raw, img_size):
    """检查 boxes 中的非有限、退化与越界框。"""
    issues = []
    if boxes_raw is None:
        return issues
    if not isinstance(boxes_raw, list):
        issues.append({
            "severity": "error",
            "issue_type": "box_non_finite",
            "kind": kind,
            "rel": rel,
            "path": abs_path,
            "message": f"boxes 字段不是列表（实际类型: {type(boxes_raw).__name__}）",
            "detail": {"raw_type": type(boxes_raw).__name__},
        })
        return issues
    for idx, b in enumerate(boxes_raw):
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            issues.append({
                "severity": "error",
                "issue_type": "box_non_finite",
                "kind": kind,
                "rel": rel,
                "path": abs_path,
                "message": f"第 {idx + 1} 个框格式非法（需为 4 坐标）",
                "detail": {"box_index": idx, "box": repr(b)[:120]},
            })
            continue
        coords = []
        non_finite = False
        for v in b:
            if isinstance(v, bool):
                non_finite = True
                break
            try:
                fv = float(v)
            except (TypeError, ValueError):
                non_finite = True
                break
            if not math.isfinite(fv):
                non_finite = True
                break
            coords.append(fv)
        if non_finite:
            issues.append({
                "severity": "error",
                "issue_type": "box_non_finite",
                "kind": kind,
                "rel": rel,
                "path": abs_path,
                "message": f"第 {idx + 1} 个框包含 NaN / Inf 或非数字坐标",
                "detail": {"box_index": idx, "box": [str(x) for x in b]},
            })
            continue
        x1, y1, x2, y2 = coords
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0 or bw < 1.0 or bh < 1.0:
            issues.append({
                "severity": "error",
                "issue_type": "box_degenerate",
                "kind": kind,
                "rel": rel,
                "path": abs_path,
                "message": f"第 {idx + 1} 个框退化（宽={bw:.1f}, 高={bh:.1f}）",
                "detail": {"box_index": idx, "box": coords},
            })
        if img_size is not None:
            w, h = img_size
            over = max(-x1, -y1, x2 - w, y2 - h)
            if over > 1.0:
                sev = "error" if over > 2.0 else "warn"
                issues.append({
                    "severity": sev,
                    "issue_type": "box_out_of_bounds",
                    "kind": kind,
                    "rel": rel,
                    "path": abs_path,
                    "message": f"第 {idx + 1} 个框越界（框 [{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}]，图 {w}×{h}）",
                    "detail": {"box_index": idx, "box": coords, "image_size": [w, h], "overshoot_px": round(over, 2)},
                })
    return issues


def _check_labels(kind: str, rel: str, abs_path: str, entry: dict):
    """检查 attr_dict 类型、取值范围与互斥约束。"""
    issues = []
    attr = entry.get("attr_dict")
    if attr is None:
        if kind == "pos":
            issues.append({
                "severity": "error",
                "issue_type": "invalid_label",
                "kind": kind,
                "rel": rel,
                "path": abs_path,
                "message": "正样本缺少 attr_dict 字段",
                "detail": {},
            })
        return issues
    if not isinstance(attr, dict):
        issues.append({
            "severity": "error",
            "issue_type": "invalid_label",
            "kind": kind,
            "rel": rel,
            "path": abs_path,
            "message": f"attr_dict 类型非法（实际: {type(attr).__name__}）",
            "detail": {},
        })
        return issues

    bounds = {
        "h": (-1, 3),
        "t": (-1, 1),
        "b": (-1, 2),
        "fish": (-1, 1),
        "g": (-1, 1),
    }
    bad_fields = []
    parsed = {}
    for k, (lo, hi) in bounds.items():
        if k not in attr:
            if kind == "pos" and k in ("h", "t", "b", "g"):
                bad_fields.append(f"缺少 {k}")
            parsed[k] = -1
            continue
        v = attr[k]
        if not _is_strict_int(v) or v < lo or v > hi:
            bad_fields.append(f"{k}={v!r}（允许 {lo}..{hi}）")
            parsed[k] = None
        else:
            parsed[k] = v

    if bad_fields:
        issues.append({
            "severity": "error",
            "issue_type": "invalid_label",
            "kind": kind,
            "rel": rel,
            "path": abs_path,
            "message": "标签字段非法：" + "；".join(bad_fields),
            "detail": {"attr_dict": attr},
        })
        return issues

    if kind == "pos":
        if parsed["b"] == 0 and parsed["fish"] == 1:
            issues.append({
                "severity": "warn",
                "issue_type": "invalid_label",
                "kind": kind,
                "rel": rel,
                "path": abs_path,
                "message": "属性冲突：一字带（b=0）与鱼嘴（fish=1）互斥",
                "detail": {"attr_dict": attr},
            })
        if parsed["g"] == 1 and any(parsed[k] not in (-1, None) for k in ("h", "t", "b", "fish")):
            issues.append({
                "severity": "warn",
                "issue_type": "invalid_label",
                "kind": kind,
                "rel": rel,
                "path": abs_path,
                "message": "属性冲突：木履（g=1）同时携带非跳过子属性",
                "detail": {"attr_dict": attr},
            })
    return issues


def _load_img_cache(cache_file: Optional[Path]) -> dict:
    if cache_file is None or not mark_cache_used(cache_file):
        return {}
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_img_cache(cache_file: Optional[Path], cache: dict) -> None:
    if cache_file is None:
        return
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        atomic_cache_write(cache_file, lambda tmp: tmp.write_text(
            json.dumps(cache, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"))
    except Exception:
        pass


def run_health_check_sync(
    pos_root: Path,
    neg_root: Path,
    split_file: Optional[Path] = None,
    content_mode: str = "tiered",
    cancel_event: Optional[threading.Event] = None,
    progress_cb=None,
    read_pos_manifest=None,
    read_neg_manifest=None,
    read_split=None,
    cache_file: Optional[Path] = None,
):
    """纯只读健康检查核心引擎（可直接被单元测试或后台线程调用）。"""
    if content_mode not in VALID_CONTENT_MODES:
        raise ValueError(f"无效的 content_mode: {content_mode!r}")

    t0 = time.time()
    cancelled = lambda: bool(cancel_event is not None and cancel_event.is_set())

    def _emit(stage: str, processed: int, total: int):
        if callable(progress_cb):
            progress_cb(stage, processed, total)

    issues = []
    _emit("读取清单", 0, 0)

    if callable(read_pos_manifest):
        try:
            pos_raw = read_pos_manifest() or {}
            pos_err = None
        except Exception as e:
            pos_raw, pos_err = {}, f"读取正样本清单失败: {e}"
    else:
        pos_raw, pos_err = _read_raw_manifest(pos_root / "tags.json")
    if callable(read_neg_manifest):
        try:
            neg_raw = read_neg_manifest() or {}
            neg_err = None
        except Exception as e:
            neg_raw, neg_err = {}, f"读取负样本清单失败: {e}"
    else:
        neg_raw, neg_err = _read_raw_manifest(neg_root / "tags.json")
    if pos_err:
        issues.append({
            "severity": "error", "issue_type": "invalid_label", "kind": "pos",
            "rel": "tags.json", "path": str(pos_root / "tags.json"),
            "message": pos_err, "detail": {},
        })
    if neg_err:
        issues.append({
            "severity": "error", "issue_type": "invalid_label", "kind": "neg",
            "rel": "tags.json", "path": str(neg_root / "tags.json"),
            "message": neg_err, "detail": {},
        })

    if cancelled():
        return {"status": "cancelled", "issues": [], "summary": {}}

    entries = []
    for rel, ent in pos_raw.items():
        entries.append(("pos", str(rel), ent))
    for rel, ent in neg_raw.items():
        entries.append(("neg", str(rel), ent))

    total_entries = len(entries)
    _emit("检查图像与标注", 0, total_entries)

    # 记录通过文件检查的样本元信息（用于重叠检测）
    valid_files = {}  # (kind, norm_rel) -> dict(kind, rel, norm, path, resolved, size)
    pos_norm_map = {}  # norm_rel -> raw_rel

    for rel in pos_raw.keys():
        pos_norm_map[_norm_rel(rel)] = str(rel)

    pos_root_r = pos_root.resolve()
    neg_root_r = neg_root.resolve()
    img_cache_old = _load_img_cache(cache_file)
    img_cache_new = {}
    cache_lock = threading.Lock()
    cache_hits = 0
    cache_misses = 0

    def _check_one(item):
        nonlocal cache_hits, cache_misses
        if cancelled():
            return None
        kind, rel, ent = item
        root = pos_root if kind == "pos" else neg_root
        root_r = pos_root_r if kind == "pos" else neg_root_r
        local_issues = []
        p, path_err = _resolve_under_root(root, rel, root_resolved=root_r)
        abs_str = str(p) if p is not None else str(root / rel)

        if not isinstance(ent, dict):
            local_issues.append({
                "severity": "error", "issue_type": "invalid_label",
                "kind": kind, "rel": rel, "path": abs_str,
                "message": "清单条目不是 JSON 对象", "detail": {},
            })
            return local_issues, None

        img_size = None
        file_info = None
        if path_err:
            local_issues.append({
                "severity": "error", "issue_type": "missing_image",
                "kind": kind, "rel": rel, "path": abs_str,
                "message": path_err, "detail": {},
            })
        else:
            try:
                st = p.stat()
                is_reg = stat.S_ISREG(st.st_mode)
            except OSError:
                st = None
                is_reg = False
            if not is_reg or st is None:
                local_issues.append({
                    "severity": "error", "issue_type": "missing_image",
                    "kind": kind, "rel": rel, "path": abs_str,
                    "message": "清单引用的图片文件不存在", "detail": {},
                })
            else:
                fsize = int(st.st_size)
                mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
                resolved_key = abs_str.lower()
                cached = img_cache_old.get(resolved_key)
                if (isinstance(cached, list) and len(cached) == 4
                        and cached[0] == fsize and cached[1] == mtime_ns and fsize > 0):
                    img_size = (int(cached[2]), int(cached[3]))
                    img_err = ""
                    with cache_lock:
                        img_cache_new[resolved_key] = cached
                        cache_hits += 1
                else:
                    img_size, fsize, img_err = _inspect_image(p, fsize=fsize)
                    with cache_lock:
                        cache_misses += 1
                        if not img_err and img_size is not None:
                            img_cache_new[resolved_key] = [fsize, mtime_ns, img_size[0], img_size[1]]
                if img_err:
                    local_issues.append({
                        "severity": "error", "issue_type": "corrupt_image",
                        "kind": kind, "rel": rel, "path": abs_str,
                        "message": img_err, "detail": {"size": fsize},
                    })
                else:
                    file_info = {
                        "kind": kind,
                        "rel": rel,
                        "norm": _norm_rel(rel),
                        "path": p,
                        "resolved": resolved_key,
                        "size": fsize,
                    }

        local_issues.extend(_check_boxes(kind, rel, abs_str, ent.get("boxes"), img_size))
        local_issues.extend(_check_labels(kind, rel, abs_str, ent))
        return local_issues, file_info

    processed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for res in pool.map(_check_one, entries):
            if cancelled():
                return {"status": "cancelled", "issues": [], "summary": {}}
            processed += 1
            if res is not None:
                loc_issues, finfo = res
                issues.extend(loc_issues)
                if finfo is not None:
                    valid_files[(finfo["kind"], finfo["norm"])] = finfo
            if processed % 40 == 0 or processed == total_entries:
                _emit("检查图像与标注", processed, total_entries)
    if cache_file is not None and not cancelled() and (cache_misses > 0 or len(img_cache_new) != len(img_cache_old)):
        _save_img_cache(cache_file, img_cache_new)

    if cancelled():
        return {"status": "cancelled", "issues": [], "summary": {}}

    # ---- 检查 linked_pos 孤儿与重复关联 ----
    _emit("检查 linked_pos 关联", total_entries, total_entries)
    linked_groups = {}  # norm_pos -> list of (neg_rel, raw_linked_pos)
    for neg_rel, ent in neg_raw.items():
        if not isinstance(ent, dict):
            continue
        lp = str(ent.get("linked_pos") or "").strip()
        if not lp:
            continue
        nlp = _norm_rel(lp)
        abs_neg = str((neg_root / neg_rel))
        if nlp not in pos_norm_map:
            issues.append({
                "severity": "error",
                "issue_type": "linked_pos_orphan",
                "kind": "neg",
                "rel": str(neg_rel),
                "path": abs_neg,
                "message": f"linked_pos 指向的正样本不存在：{lp}",
                "detail": {"linked_pos": lp},
            })
        else:
            linked_groups.setdefault(nlp, []).append((str(neg_rel), lp))

    for nlp, grp in linked_groups.items():
        if len(grp) > 1:
            pos_rel = pos_norm_map[nlp]
            neg_rels = [g[0] for g in grp]
            for neg_rel, lp in grp:
                issues.append({
                    "severity": "warn",
                    "issue_type": "linked_pos_duplicate",
                    "kind": "neg",
                    "rel": neg_rel,
                    "path": str(neg_root / neg_rel),
                    "message": f"多条负样本（{len(grp)} 条）重复关联到同一正样本：{pos_rel}",
                    "detail": {"linked_pos": pos_rel, "duplicates": neg_rels},
                })

    if cancelled():
        return {"status": "cancelled", "issues": [], "summary": {}}

    # ---- 检查训练/验证集同路径与分级同图内容重叠 ----
    _emit("检查训练/验证集重叠", total_entries, total_entries)
    val_stats = {
        "split_exists": False,
        "pos_val_count": 0,
        "neg_val_count": 0,
        "tier1_size_hits": 0,
        "tier2_quick_hashed": 0,
        "tier3_full_hashed": 0,
        "content_mode": content_mode,
    }
    split_data = None
    if callable(read_split):
        try:
            raw_sp = read_split()
            if isinstance(raw_sp, dict):
                split_data = raw_sp
                val_stats["split_exists"] = True
        except Exception as e:
            issues.append({
                "severity": "error",
                "issue_type": "val_missing_entry",
                "kind": "val",
                "rel": "val_splits",
                "path": "eh_state.db",
                "message": f"验证集切分读取失败：{e}",
                "detail": {},
            })
    if split_data is None and split_file is not None and split_file.exists():
        try:
            raw_sp = json.loads(split_file.read_text(encoding="utf-8"))
            if isinstance(raw_sp, dict):
                split_data = raw_sp
                val_stats["split_exists"] = True
        except Exception as e:
            issues.append({
                "severity": "error",
                "issue_type": "val_missing_entry",
                "kind": "val",
                "rel": split_file.name,
                "path": str(split_file),
                "message": f"验证集切分文件解析失败：{e}",
                "detail": {},
            })

    if split_data is not None:
        raw_pos_val = list(split_data.get("pos_val") or [])
        raw_neg_val = list(split_data.get("neg_val") or [])
        val_stats["pos_val_count"] = len(raw_pos_val)
        val_stats["neg_val_count"] = len(raw_neg_val)

        val_norms = {"pos": set(), "neg": set()}
        for vkind, raw_list in (("pos", raw_pos_val), ("neg", raw_neg_val)):
            seen_v = {}
            manifest_map = pos_raw if vkind == "pos" else neg_raw
            manifest_norms = {_norm_rel(k): str(k) for k in manifest_map.keys()}
            root = pos_root if vkind == "pos" else neg_root
            for raw_r in raw_list:
                nr = _norm_rel(raw_r)
                if nr in seen_v:
                    issues.append({
                        "severity": "error",
                        "issue_type": "val_path_overlap",
                        "kind": vkind,
                        "rel": str(raw_r),
                        "path": str(root / str(raw_r)),
                        "message": f"验证集内部存在重复路径：{raw_r}（与 {seen_v[nr]} 规范化后相同）",
                        "detail": {"other": seen_v[nr]},
                    })
                else:
                    seen_v[nr] = str(raw_r)
                val_norms[vkind].add(nr)
                if nr not in manifest_norms:
                    issues.append({
                        "severity": "warn",
                        "issue_type": "val_missing_entry",
                        "kind": vkind,
                        "rel": str(raw_r),
                        "path": str(root / str(raw_r)),
                        "message": f"验证集条目不在当前{'正' if vkind == 'pos' else '负'}样本清单中",
                        "detail": {"split_kind": vkind},
                    })

        # 划分 train vs val 文件对象
        # 与门控训练（flagship_gate_v11.py）口径对齐：带 linked_pos 的同图负样本实际跟随关联正样本同进 train/val，
        # 且检测器训练（flagship_finetune_det.py）会跳过 has_shoe=True 的同图负样本，不按独立 neg_val 误报跨集重叠。
        val_files = []
        train_files = []
        for (kind, norm), finfo in valid_files.items():
            if kind == "neg":
                ent = neg_raw.get(finfo["rel"])
                lp = ent.get("linked_pos") if isinstance(ent, dict) else None
                if lp:
                    is_val = _norm_rel(lp) in val_norms["pos"]
                else:
                    is_val = norm in val_norms["neg"]
            else:
                is_val = norm in val_norms[kind]
            if is_val:
                val_files.append(finfo)
            else:
                train_files.append(finfo)

        # 1) 同路径重叠：仅当训练集与验证集指向同一物理 resolved 路径时判定
        # （跨 pos/neg 根目录仅相对路径同名可能是不同照片，不按相对路径误判，交由分级内容哈希或 linked_pos 校验）
        val_by_resolved = {}
        for vf in val_files:
            val_by_resolved.setdefault(vf["resolved"], []).append(vf)

        path_overlap_pairs = set()
        for tf in train_files:
            if cancelled():
                return {"status": "cancelled", "issues": [], "summary": {}}
            for vf in val_by_resolved.get(tf["resolved"], []):
                pk = (tf["kind"], tf["norm"], vf["kind"], vf["norm"])
                if pk in path_overlap_pairs:
                    continue
                path_overlap_pairs.add(pk)
                issues.append({
                    "severity": "error",
                    "issue_type": "val_path_overlap",
                    "kind": tf["kind"],
                    "rel": tf["rel"],
                    "path": str(tf["path"]),
                    "message": f"训练集样本与验证集指向同一文件：{vf['kind']}:{vf['rel']}",
                    "detail": {"val_kind": vf["kind"], "val_rel": vf["rel"], "match": "resolved_path"},
                })

        # 2) 同图内容重叠（分级：Tier1 st_size -> Tier2 首尾 64KB -> Tier3 全文件 SHA-256）
        val_by_size = {}
        for vf in val_files:
            val_by_size.setdefault(vf["size"], []).append(vf)

        quick_cache = {}
        full_cache = {}

        def _get_quick(finfo):
            k = (finfo["kind"], finfo["norm"])
            if k not in quick_cache:
                quick_cache[k] = _quick_hash(finfo["path"], finfo["size"])
                val_stats["tier2_quick_hashed"] += 1
            return quick_cache[k]

        def _get_full(finfo):
            k = (finfo["kind"], finfo["norm"])
            if k not in full_cache:
                full_cache[k] = _full_sha256(finfo["path"])
                val_stats["tier3_full_hashed"] += 1
            return full_cache[k]

        if content_mode == "full":
            # 用户显式选择全量哈希：先对全部 val 与 train 算 SHA-256
            val_by_sha = {}
            for vf in val_files:
                if cancelled():
                    return {"status": "cancelled", "issues": [], "summary": {}}
                try:
                    sha = _get_full(vf)
                except OSError:
                    continue
                val_by_sha.setdefault(sha, []).append(vf)
            for tf in train_files:
                if cancelled():
                    return {"status": "cancelled", "issues": [], "summary": {}}
                try:
                    sha = _get_full(tf)
                except OSError:
                    continue
                for vf in val_by_sha.get(sha, []):
                    pk = (tf["kind"], tf["norm"], vf["kind"], vf["norm"])
                    if pk in path_overlap_pairs:
                        continue
                    issues.append({
                        "severity": "error",
                        "issue_type": "val_content_overlap",
                        "kind": tf["kind"],
                        "rel": tf["rel"],
                        "path": str(tf["path"]),
                        "message": f"训练集样本与验证集图像内容完全相同（SHA-256 一致）：{vf['kind']}:{vf['rel']}",
                        "detail": {"val_kind": vf["kind"], "val_rel": vf["rel"], "sha256": sha[:16], "mode": "full"},
                    })
        else:
            # 默认 tiered：仅当 train 文件大小命中 val 大小集合时才读首尾，再命中才做全量 SHA-256
            for tf in train_files:
                if cancelled():
                    return {"status": "cancelled", "issues": [], "summary": {}}
                cands = val_by_size.get(tf["size"])
                if not cands:
                    continue
                val_stats["tier1_size_hits"] += 1
                try:
                    tq = _get_quick(tf)
                except OSError:
                    continue
                for vf in cands:
                    pk = (tf["kind"], tf["norm"], vf["kind"], vf["norm"])
                    if pk in path_overlap_pairs:
                        continue
                    try:
                        vq = _get_quick(vf)
                    except OSError:
                        continue
                    if tq != vq:
                        continue
                    try:
                        ts = _get_full(tf)
                        vs = _get_full(vf)
                    except OSError:
                        continue
                    if ts == vs:
                        issues.append({
                            "severity": "error",
                            "issue_type": "val_content_overlap",
                            "kind": tf["kind"],
                            "rel": tf["rel"],
                            "path": str(tf["path"]),
                            "message": f"训练集样本与验证集图像内容完全相同（SHA-256 一致）：{vf['kind']}:{vf['rel']}",
                            "detail": {"val_kind": vf["kind"], "val_rel": vf["rel"], "sha256": ts[:16], "mode": "tiered"},
                        })

    # 汇总统计
    sev_order = {"error": 0, "warn": 1, "info": 2}
    issues.sort(key=lambda x: (sev_order.get(x["severity"], 9), x["issue_type"], x["kind"], x["rel"]))
    by_sev = {"error": 0, "warn": 0, "info": 0}
    by_type = {}
    for it in issues:
        s = it["severity"]
        by_sev[s] = by_sev.get(s, 0) + 1
        t = it["issue_type"]
        by_type[t] = by_type.get(t, 0) + 1

    elapsed = round(time.time() - t0, 2)
    summary = {
        "pos_total": len(pos_raw),
        "neg_total": len(neg_raw),
        "checked_total": total_entries,
        "issue_total": len(issues),
        "by_severity": by_sev,
        "by_type": by_type,
        "val_stats": val_stats,
        "elapsed_sec": elapsed,
        "read_only": True,
    }
    return {"status": "done", "issues": issues, "summary": summary}


def register_health(app, ctx):
    pos_root_fn = ctx["pos_root"]
    neg_root_fn = ctx["neg_root"]
    split_file_fn = ctx.get("split_file")
    is_training_active = ctx.get("is_training_active") or (lambda: False)
    is_job_running = ctx.get("is_job_running") or (lambda: False)
    now_str = ctx.get("now_str") or (lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    add_log = ctx.get("add_log") or (lambda *a, **kw: None)

    lock = threading.Lock()
    state = {
        "job_id": "",
        "status": "idle",  # idle | running | cancelling | cancelled | done | error
        "stage": "",
        "processed": 0,
        "total": 0,
        "content_mode": "tiered",
        "started_at": "",
        "finished_at": "",
        "error": "",
        "summary": {},
        "issues": [],
        "cancel_event": None,
        "done_event": threading.Event(),
    }
    state["done_event"].set()

    def _filter_issues(items, severity="all", issue_type="", kind="all", q=""):
        out = items
        if severity and severity != "all":
            out = [x for x in out if x.get("severity") == severity]
        if issue_type:
            out = [x for x in out if x.get("issue_type") == issue_type]
        if kind and kind != "all":
            out = [x for x in out if x.get("kind") == kind]
        ql = (q or "").strip().lower()
        if ql:
            out = [
                x for x in out
                if ql in str(x.get("rel") or "").lower()
                or ql in str(x.get("message") or "").lower()
                or ql in str(x.get("path") or "").lower()
            ]
        return out

    def _worker(job_id: str, content_mode: str, cancel_ev: threading.Event, done_ev: threading.Event):
        def _prog(stage, processed, total):
            with lock:
                if state["job_id"] == job_id:
                    state["stage"] = stage
                    state["processed"] = processed
                    state["total"] = total

        try:
            sf = split_file_fn() if callable(split_file_fn) else None
            cache_path = Path(__file__).resolve().parent / "work" / "health_img_cache.json"
            res = run_health_check_sync(
                pos_root=Path(pos_root_fn()),
                neg_root=Path(neg_root_fn()),
                split_file=Path(sf) if sf else None,
                content_mode=content_mode,
                cancel_event=cancel_ev,
                progress_cb=_prog,
                read_pos_manifest=ctx.get("read_pos_manifest"),
                read_neg_manifest=ctx.get("read_neg_manifest"),
                read_split=ctx.get("read_split"),
                cache_file=cache_path,
            )
            with lock:
                if state["job_id"] == job_id:
                    if res["status"] == "cancelled" or cancel_ev.is_set():
                        state["status"] = "cancelled"
                        state["stage"] = "已停止"
                        state["finished_at"] = now_str()
                    else:
                        state["status"] = "done"
                        state["stage"] = "检查完成"
                        state["summary"] = res["summary"]
                        state["issues"] = res["issues"]
                        state["finished_at"] = now_str()
            if res["status"] == "done":
                sm = res["summary"]
                err_n = sm.get("by_severity", {}).get("error", 0)
                warn_n = sm.get("by_severity", {}).get("warn", 0)
                lv = "error" if err_n else ("warn" if warn_n else "info")
                add_log(
                    "samples", "sample_health", lv,
                    f"数据健康检查完成：错误 {err_n} / 警告 {warn_n}",
                    summary=f"共检查 {sm.get('checked_total', 0)} 条（正 {sm.get('pos_total', 0)} / 负 {sm.get('neg_total', 0)}）· 耗时 {sm.get('elapsed_sec', 0)}s",
                    stats={"检查总数": sm.get("checked_total", 0), "错误": err_n, "警告": warn_n},
                )
        except Exception as e:
            with lock:
                if state["job_id"] == job_id:
                    state["status"] = "error"
                    state["stage"] = "检查失败"
                    state["error"] = str(e)
                    state["finished_at"] = now_str()
            add_log("samples", "sample_health", "error", "数据健康检查失败", summary=str(e))
        finally:
            done_ev.set()

    @app.post("/api/samples/health/start")
    def samples_health_start(req: HealthStartReq = HealthStartReq()):
        mode = (req.content_mode or "tiered").strip().lower()
        if mode not in VALID_CONTENT_MODES:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"无效的检查模式: {mode}"})
        if is_training_active() or is_job_running():
            return JSONResponse(
                status_code=409,
                content={"ok": False, "error": "当前正在进行训练或识别任务，为避免高 IO / 资源争抢，请等待完成后再运行健康检查"},
            )
        with lock:
            if state["status"] in ("running", "cancelling"):
                return {
                    "ok": True,
                    "already_running": True,
                    "job_id": state["job_id"],
                    "status": state["status"],
                    "stage": state["stage"],
                    "processed": state["processed"],
                    "total": state["total"],
                }
            job_id = uuid.uuid4().hex[:12]
            cancel_ev = threading.Event()
            done_ev = threading.Event()
            state.update({
                "job_id": job_id,
                "status": "running",
                "stage": "准备检查…",
                "processed": 0,
                "total": 0,
                "content_mode": mode,
                "started_at": now_str(),
                "finished_at": "",
                "error": "",
                "summary": {},
                "issues": [],
                "cancel_event": cancel_ev,
                "done_event": done_ev,
            })
        threading.Thread(
            target=_worker,
            args=(job_id, mode, cancel_ev, done_ev),
            daemon=True,
            name=f"sample-health-{job_id}",
        ).start()
        return {"ok": True, "already_running": False, "job_id": job_id, "status": "running", "content_mode": mode}

    @app.get("/api/samples/health/status")
    def samples_health_status(
        severity: str = "all",
        issue_type: str = "",
        kind: str = "all",
        q: str = "",
        offset: int = 0,
        limit: int = 100,
    ):
        if severity not in VALID_SEVERITIES:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"无效的严重度: {severity}"})
        if kind not in VALID_KINDS:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"无效的样本库类型: {kind}"})
        with lock:
            snap = {
                "ok": True,
                "job_id": state["job_id"],
                "status": state["status"],
                "stage": state["stage"],
                "processed": state["processed"],
                "total": state["total"],
                "content_mode": state["content_mode"],
                "started_at": state["started_at"],
                "finished_at": state["finished_at"],
                "error": state["error"],
                "summary": state["summary"],
                "issue_labels": ISSUE_LABELS,
            }
            all_issues = list(state["issues"])
        filtered = _filter_issues(all_issues, severity=severity, issue_type=issue_type, kind=kind, q=q)
        lim = max(1, min(500, int(limit or 100)))
        off = max(0, int(offset or 0))
        snap["filtered_total"] = len(filtered)
        snap["issues"] = filtered[off:off + lim]
        return snap

    def _cancel_health(expected_job_id: Optional[str] = None):
        with lock:
            cur_job_id = str(state["job_id"] or "")
            if state["status"] not in ("running", "cancelling"):
                if expected_job_id is not None:
                    raise HTTPException(
                        status_code=409,
                        detail=f"健康检查任务 {expected_job_id} 已结束或不存在",
                    )
                return {"ok": True, "status": state["status"], "message": "当前没有运行中的健康检查"}
            if expected_job_id is not None and expected_job_id != cur_job_id:
                raise HTTPException(
                    status_code=409,
                    detail=f"健康检查任务已切换（请求停止 {expected_job_id}，当前活跃任务 {cur_job_id}），已拒绝误停新任务",
                )
            state["status"] = "cancelling"
            state["stage"] = "正在停止…"
            cancel_ev = state["cancel_event"]
            done_ev = state["done_event"]
            target_job_id = cur_job_id
        if cancel_ev is not None:
            cancel_ev.set()
        exited = done_ev.wait(timeout=5.0)
        if not exited:
            raise HTTPException(status_code=500, detail="已发送停止请求，但健康检查线程尚未退出，请稍后重试")
        with lock:
            final_status = state["status"] if state["job_id"] == target_job_id else "cancelled"
        return {"ok": True, "job_id": target_job_id, "status": final_status, "message": "健康检查已确认停止"}

    @app.post("/api/samples/health/cancel")
    def samples_health_cancel():
        return _cancel_health(expected_job_id=None)

    @app.get("/api/samples/health/export")
    def samples_health_export(
        format: str = "json",
        severity: str = "all",
        issue_type: str = "",
        kind: str = "all",
        q: str = "",
    ):
        fmt = (format or "json").strip().lower()
        if fmt not in ("json", "csv"):
            return JSONResponse(status_code=400, content={"ok": False, "error": "仅支持 json 或 csv 导出"})
        if severity not in VALID_SEVERITIES:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"无效的严重度: {severity}"})
        if kind not in VALID_KINDS:
            return JSONResponse(status_code=400, content={"ok": False, "error": f"无效的样本库类型: {kind}"})
        with lock:
            if state["status"] != "done":
                return JSONResponse(status_code=400, content={"ok": False, "error": "仅允许导出已完成检查的报告"})
            summary = dict(state["summary"])
            finished_at = state["finished_at"]
            content_mode = state["content_mode"]
            all_issues = list(state["issues"])
        filtered = _filter_issues(all_issues, severity=severity, issue_type=issue_type, kind=kind, q=q)
        ts = time.strftime("%Y%m%d_%H%M%S")
        if fmt == "json":
            payload = {
                "read_only": True,
                "exported_at": now_str(),
                "finished_at": finished_at,
                "content_mode": content_mode,
                "filters": {"severity": severity, "issue_type": issue_type, "kind": kind, "q": q},
                "summary": summary,
                "filtered_total": len(filtered),
                "issues": filtered,
            }
            body = json.dumps(payload, ensure_ascii=False, indent=2)
            return Response(
                content=body.encode("utf-8"),
                media_type="application/json; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="health_report_{ts}.json"'},
            )
        buf = io.StringIO()
        wr = csv.writer(buf)
        wr.writerow(["severity", "issue_type", "issue_label", "kind", "rel", "path", "message"])
        for it in filtered:
            itype = it.get("issue_type", "")
            wr.writerow([
                it.get("severity", ""),
                itype,
                ISSUE_LABELS.get(itype, itype),
                it.get("kind", ""),
                it.get("rel", ""),
                it.get("path", ""),
                it.get("message", ""),
            ])
        csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="health_report_{ts}.csv"'},
        )

    # ---------------- Batch 4 任务中心只读适配器钩子 ----------------
    def _health_snapshot():
        with lock:
            return {
                "job_id": state["job_id"],
                "status": state["status"],
                "stage": state["stage"],
                "processed": state["processed"],
                "total": state["total"],
                "content_mode": state["content_mode"],
                "started_at": state["started_at"],
                "finished_at": state["finished_at"],
                "error": state["error"],
            }

    _HEALTH_HOOKS["snapshot"] = _health_snapshot
    _HEALTH_HOOKS["cancel"] = lambda task_id=None: _cancel_health(expected_job_id=task_id)
    _HEALTH_HOOKS["restart"] = lambda mode="tiered": samples_health_start(HealthStartReq(content_mode=mode))
