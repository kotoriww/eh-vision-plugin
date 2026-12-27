# -*- coding: utf-8 -*-
"""样本管理接口：浏览 / 筛选 / 编辑 / 删除 / 正负样本互转。

所有写操作都同时更新 tags.json 与 tags.csv（复用 app.py 的 read_/write_ 函数），
条目结构沿用 build_pos_entry / build_neg_entry，并保留未编辑字段。
"""
import base64
import copy
import hashlib
import json
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import HTTPException
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps
from pydantic import BaseModel

from cache_maintenance import atomic_cache_write, mark_cache_used
from trash_store import TrashStore

_DUP_HOOKS = {}

DEFAULT_PAGE_SIZE = 60
MAX_PAGE_SIZE = 200
IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".gif"}
_MANIFEST_CACHE = {}
_MANIFEST_CACHE_LOCK = threading.Lock()
_DIM_CACHE = {}
_DIM_CACHE_LOCK = threading.Lock()
_TS_CACHE = {}
_TS_CACHE_LOCK = threading.Lock()
_TS_TTL = 60.0


def _file_ts(p: Path) -> float:
    """文件加入时间：Windows 取创建时间，取不到则退回修改时间（带 60s 缓存）。"""
    key = str(p)
    now = time.time()
    with _TS_CACHE_LOCK:
        hit = _TS_CACHE.get(key)
    if hit and now - hit[1] < _TS_TTL:
        return hit[0]
    try:
        st = p.stat()
        ts = getattr(st, "st_birthtime", None) or st.st_ctime
        if not ts or ts <= 0:
            ts = st.st_mtime
    except OSError:
        ts = 0.0
    with _TS_CACHE_LOCK:
        if len(_TS_CACHE) > 50000:
            _TS_CACHE.clear()
        _TS_CACHE[key] = (float(ts), now)
    return float(ts)


class UpdateReq(BaseModel):
    kind: str
    rels: List[str]
    attr: Optional[dict] = None
    hard_example: Optional[bool] = None
    det_hard_example: Optional[bool] = None
    reason: Optional[str] = None


class DeleteReq(BaseModel):
    kind: str
    rels: List[str]
    delete_file: bool = False


class ConvertReq(BaseModel):
    kind: str
    rels: List[str]
    to: str
    reason: str = ""


class RestoreReq(BaseModel):
    conflict_policy: str = "abort"


class BoxesReq(BaseModel):
    kind: str
    rel: str
    boxes: List[List[float]] = []
    neg_boxes: Optional[List[List[float]]] = None
    attr: Optional[dict] = None
    box_refined: Optional[bool] = None
    hard_example: Optional[bool] = None


def _int(v, default=-1):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _to_int(v):
    if v is None:
        return None
    s = str(v).strip()
    if s == "":
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _to_bool(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("", "all"):
        return None
    if s in ("1", "true", "yes"):
        return True
    if s in ("0", "false", "no"):
        return False
    return None


def _match_box_count(count: int, spec: str) -> bool:
    v = (spec or "").strip()
    if not v:
        return True
    if v == "any":
        return count >= 1
    if v.endswith("+"):
        low = _to_int(v[:-1])
        return True if low is None else count >= low
    exact = _to_int(v)
    return True if exact is None else count == exact


def _safe_path(root: Path, rel: str) -> Path:
    """把清单相对路径解析到 root 之内，拒绝绝对路径与 ../ 穿越。"""
    rel = str(rel or "").replace("\\", "/").strip()
    if not rel:
        raise HTTPException(status_code=400, detail="缺少相对路径")
    if rel.startswith("/") or re.match(r"^[A-Za-z]:", rel) or rel.startswith("//"):
        raise HTTPException(status_code=400, detail="非法相对路径")
    if any(part in ("..", ".") for part in rel.split("/") if part):
        raise HTTPException(status_code=400, detail="非法相对路径")
    root_r = root.resolve()
    p = (root_r / rel).resolve()
    try:
        p.relative_to(root_r)
    except ValueError:
        raise HTTPException(status_code=400, detail="路径越界")
    if p == root_r:
        raise HTTPException(status_code=400, detail="非法相对路径")
    return p


def _image_size(p: Path):
    """只读图片头获取 (宽, 高)；按 EXIF 方向换算成浏览器实际显示尺寸，带缓存。"""
    try:
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    with _DIM_CACHE_LOCK:
        if key in _DIM_CACHE:
            return _DIM_CACHE[key]
    size = None
    try:
        with Image.open(p) as im:
            w, h = im.size
            orientation = 1
            try:
                orientation = int(im.getexif().get(0x0112, 1) or 1)
            except Exception:
                orientation = 1
        if orientation in (5, 6, 7, 8):
            w, h = h, w
        if w and h:
            size = (int(w), int(h))
    except Exception:
        size = None
    with _DIM_CACHE_LOCK:
        if len(_DIM_CACHE) > 4000:
            _DIM_CACHE.clear()
        _DIM_CACHE[key] = size
    return size


def _unique_dst(dst: Path) -> Path:
    if not dst.exists():
        return dst
    stem, suffix = dst.stem, dst.suffix
    n = 2
    while (dst.parent / f"{stem}_{n}{suffix}").exists():
        n += 1
    return dst.parent / f"{stem}_{n}{suffix}"


def register_samples(app, ctx):
    pos_root = ctx["pos_root"]          # callable -> Path
    neg_root = ctx["neg_root"]          # callable -> Path
    webapp = ctx["webapp"]              # Path
    read_pos_manifest = ctx["read_pos_manifest"]
    write_pos_manifest = ctx["write_pos_manifest"]
    read_neg_manifest = ctx["read_neg_manifest"]
    write_neg_manifest = ctx["write_neg_manifest"]
    build_pos_entry = ctx["build_pos_entry"]
    build_neg_entry = ctx["build_neg_entry"]
    pos_lock = ctx["pos_lock"]
    neg_lock = ctx["neg_lock"]
    pos_norm = ctx["pos_norm"]
    now_str = ctx["now_str"]
    tags_from_attr = ctx["tags_from_attr"]
    h_names = list(ctx["h_names"])
    t_names = list(ctx["t_names"])
    c_names = list(ctx["c_names"])
    add_log = ctx.get("add_log") or (lambda *a, **kw: None)
    thumb_dir = webapp / "work" / "sample_thumbs"
    searches = OrderedDict()
    search_lock = threading.Lock()

    def _root(kind):
        if kind == "pos":
            return pos_root()
        if kind == "neg":
            return neg_root()
        raise HTTPException(status_code=400, detail="kind 只能是 pos 或 neg")

    def _read(kind):
        return read_pos_manifest() if kind == "pos" else read_neg_manifest()

    def _write(kind, data):
        try:
            if kind == "pos":
                write_pos_manifest(data)
            else:
                write_neg_manifest(data)
        except HTTPException:
            raise
        except Exception as e:
            label = "正样本" if kind == "pos" else "负样本"
            raise HTTPException(
                status_code=423,
                detail=f"{label}清单被占用或不可写，未保存：{e}")

    state_db = ctx.get("state_db")

    def _cached_manifest(kind):
        root = _root(kind)
        if state_db is not None:
            from state_db import norm_path_key
            key = (str(root), "db", state_db.get_samples_revision(norm_path_key(root), kind))
        else:
            f = root / "tags.json"
            try:
                st = f.stat()
                key = (str(root), st.st_mtime_ns, st.st_size)
            except OSError:
                key = (str(root), None, None)
        with _MANIFEST_CACHE_LOCK:
            c = _MANIFEST_CACHE.get(kind)
            if c and c.get("key") == key:
                return c["data"]
        data = _read(kind)
        with _MANIFEST_CACHE_LOCK:
            _MANIFEST_CACHE[kind] = {"key": key, "data": data}
        return data

    def _summary(kind, rel, e):
        attr = e.get("attr_dict") or {}
        tags = e.get("tags")
        return {
            "rel": rel,
            "name": rel.rsplit("/", 1)[-1],
            "dir": rel.rsplit("/", 1)[0] if "/" in rel else "",
            "tags": [str(x) for x in tags] if isinstance(tags, list) else [],
            "attr": {"h": _int(attr.get("h")), "t": _int(attr.get("t")),
                     "b": _int(attr.get("b")), "fish": _int(attr.get("fish")),
                     "g": _int(attr.get("g"), 0 if kind == "pos" else -1)},
            "hard_example": bool(e.get("hard_example")),
            "det_hard_example": bool(e.get("det_hard_example")),
            "box_refined": bool(e.get("box_refined")),
            "reason": str(e.get("reason") or ""),
            "updated_at": str(e.get("updated_at") or ""),
            "box_count": len(e.get("boxes") or []),
        }

    def _attr_from_tags(tags):
        tags = [str(x) for x in (tags or [])]
        g = 1 if "木履" in tags else 0
        h = t = b = fish = -1
        base_names = c_names[:3]          # 鞋型只取 一字带/全包/半包，鱼嘴单独标记
        for name in tags:
            if h < 0 and name in h_names:
                h = h_names.index(name)
            elif t < 0 and name in t_names:
                t = t_names.index(name)
            elif b < 0 and name in base_names:
                b = base_names.index(name)
            if name == "鱼嘴":
                fish = 1
        return {"h": h, "t": t, "b": b, "fish": fish, "g": g}

    trash_store = TrashStore(webapp / "work" / "trash", db=state_db)
    trash_actions_lock = threading.Lock()

    @contextmanager
    def _both_locks():
        # 固定顺序加锁，避免正负互转相互死锁
        with pos_lock:
            with neg_lock:
                yield

    @app.get("/api/samples/list")
    def samples_list(kind: str = "pos", page: int = 1, page_size: int = DEFAULT_PAGE_SIZE,
                     q: str = "", h: str = "", t: str = "", b: str = "",
                     fish: str = "", g: str = "", hard: str = "", det_hard: str = "",
                     reason: str = "", path: str = "", boxes: str = "",
                     neg_boxes: str = "", dir: str = "", flat: str = "", search: str = ""):
        root = _root(kind)
        data = _cached_manifest(kind)
        saved_rels = None
        if search and search != "new":
            with search_lock:
                saved = searches.get(search)
                if saved is None or saved[:2] != (kind, root):
                    raise HTTPException(status_code=409, detail="搜索结果已失效，请重新搜索")
                searches.move_to_end(search)
                saved_rels = saved[2]
        cur_dir_parts = [p for p in str(dir or "").replace("\\", "/").split("/")
                         if p and p not in (".", "..")]
        cur_dir = "/".join(cur_dir_parts)
        is_flat = str(flat or "").strip().lower() in ("1", "true", "yes")
        neg_linked_map = {}
        if kind == "pos":
            for _nr, _ne in _cached_manifest("neg").items():
                if isinstance(_ne, dict) and _ne.get("linked_pos"):
                    neg_linked_map[pos_norm(_ne.get("linked_pos"))] = _ne.get("boxes") or []
        flt = {
            "q": (q or "").strip(),
            "h": _to_int(h), "t": _to_int(t), "b": _to_int(b),
            "fish": _to_int(fish), "g": _to_int(g),
            "hard": _to_bool(hard), "det_hard": _to_bool(det_hard),
            "reason": (reason or "").strip(), "path": (path or "").strip(),
            "boxes": (boxes or "").strip(),
            "neg_boxes": (neg_boxes or "").strip(),
        }
        rows = [] if saved_rels is None else [(rel, data[rel]) for rel in saved_rels if rel in data]
        for rel, e in data.items() if saved_rels is None else ():
            low = rel.lower()
            if flt["q"] and flt["q"].lower() not in low:
                continue
            if flt["boxes"] and not _match_box_count(len(e.get("boxes") or []), flt["boxes"]):
                continue
            if kind == "pos" and flt["neg_boxes"]:
                nc = len(neg_linked_map.get(pos_norm(rel)) or [])
                if not _match_box_count(nc, flt["neg_boxes"]):
                    continue
            attr = e.get("attr_dict") or {}
            if kind == "pos":
                # 木履不参与“跳过特征”(-1)筛选：木履本身无跟高/透明/鞋型/鱼嘴
                if _int(attr.get("g"), 0) == 1 and any(
                        flt[k] == -1 for k in ("h", "t", "b", "fish")):
                    continue
                if any(flt[k] is not None and _int(attr.get(k)) != flt[k]
                       for k in ("h", "t", "b", "fish", "g")):
                    continue
                if flt["hard"] is not None and bool(e.get("hard_example")) != flt["hard"]:
                    continue
                if flt["det_hard"] is not None and bool(e.get("det_hard_example")) != flt["det_hard"]:
                    continue
            else:
                if flt["reason"] and str(e.get("reason") or "") != flt["reason"]:
                    continue
                if flt["path"] and flt["path"].lower() not in low:
                    continue
                if flt["hard"] is not None and bool(e.get("hard_example")) != flt["hard"]:
                    continue
            rows.append((rel, e))

        def _sort_key(item):
            rel, entry = item
            added = str(entry.get("added_at") or "").strip()
            if added:
                try:
                    return time.mktime(time.strptime(added, "%Y-%m-%d %H:%M:%S")), rel.lower()
                except (ValueError, OverflowError, OSError):
                    pass
            ts = _file_ts(root / rel)
            if ts <= 0:
                updated = str(entry.get("updated_at") or "").strip()
                try:
                    ts = time.mktime(time.strptime(updated, "%Y-%m-%d %H:%M:%S"))
                except (ValueError, OverflowError, OSError):
                    ts = 0.0
            return ts, rel.lower()

        if search == "new":
            rows.sort(key=_sort_key, reverse=True)
            search = uuid.uuid4().hex
            # 固定成员和顺序，翻页时仍从清单读取这些图片的最新标注。
            with search_lock:
                searches[search] = (kind, root, tuple(rel for rel, _ in rows))
                if len(searches) > 32:
                    searches.popitem(last=False)

        matched_total = len(rows)
        folder_counts = {}
        if is_flat:
            if cur_dir:
                prefix = cur_dir + "/"
                target_rows = [(r, e) for r, e in rows
                               if r.replace("\\", "/").startswith(prefix)]
            else:
                target_rows = rows
        else:
            target_rows = []
            prefix = (cur_dir + "/") if cur_dir else ""
            for rel, e in rows:
                norm_rel = rel.replace("\\", "/")
                if prefix:
                    if not norm_rel.startswith(prefix):
                        continue
                    rest = norm_rel[len(prefix):]
                else:
                    rest = norm_rel
                if "/" in rest:
                    sub = rest.split("/", 1)[0]
                    folder_counts[sub] = folder_counts.get(sub, 0) + 1
                else:
                    target_rows.append((rel, e))

        folders = [
            {"name": name,
             "dir": f"{cur_dir}/{name}" if cur_dir else name,
             "count": cnt}
            for name, cnt in sorted(folder_counts.items(), key=lambda kv: kv[0].lower())
        ]

        if not search:
            target_rows.sort(key=_sort_key, reverse=True)

        total = len(target_rows)
        size = max(1, min(MAX_PAGE_SIZE, page_size or DEFAULT_PAGE_SIZE))
        pages = max(1, (total + size - 1) // size)
        cur = max(1, min(pages, page))
        # neg_linked_map 已在筛选阶段构建，这里直接复用
        start = (cur - 1) * size
        items = []
        for rel, e in target_rows[start:start + size]:
            it = _summary(kind, rel, e)
            boxes_raw = e.get("boxes") or []
            p = None
            try:
                p = _safe_path(root, rel)
            except Exception:
                p = None
            exists = bool(p is not None and p.is_file())
            it["exists"] = exists
            dim = _image_size(p) if exists else None
            it["w"], it["h"] = (dim[0], dim[1]) if dim else (0, 0)
            norm = []
            if exists and boxes_raw and dim:
                bw, bh = dim
                for b in boxes_raw:
                    if not isinstance(b, (list, tuple)) or len(b) < 4:
                        continue
                    try:
                        x1, y1, x2, y2 = (float(b[0]), float(b[1]),
                                          float(b[2]), float(b[3]))
                    except (TypeError, ValueError):
                        continue
                    norm.append([
                        round(min(max(x1 / bw, 0.0), 1.0), 5),
                        round(min(max(y1 / bh, 0.0), 1.0), 5),
                        round(min(max(x2 / bw, 0.0), 1.0), 5),
                        round(min(max(y2 / bh, 0.0), 1.0), 5),
                    ])
            it["boxes_norm"] = norm
            if kind == "pos":
                neg_raw = neg_linked_map.get(pos_norm(rel)) or []
                neg_norm = []
                if exists and neg_raw and dim:
                    bw, bh = dim
                    for b in neg_raw:
                        if not isinstance(b, (list, tuple)) or len(b) < 4:
                            continue
                        try:
                            x1, y1, x2, y2 = (float(b[0]), float(b[1]),
                                              float(b[2]), float(b[3]))
                        except (TypeError, ValueError):
                            continue
                        neg_norm.append([
                            round(min(max(x1 / bw, 0.0), 1.0), 5),
                            round(min(max(y1 / bh, 0.0), 1.0), 5),
                            round(min(max(x2 / bw, 0.0), 1.0), 5),
                            round(min(max(y2 / bh, 0.0), 1.0), 5),
                        ])
                it["neg_boxes_norm"] = neg_norm
            items.append(it)

        box_max = 0
        for e in data.values():
            n = len(e.get("boxes") or [])
            if n > box_max:
                box_max = n

        reasons = []
        if kind == "neg":
            reasons = sorted({str(e.get("reason") or "") for e in data.values()} - {""})

        pos_total = len(data) if kind == "pos" else len(_cached_manifest("pos"))
        neg_total = len(data) if kind == "neg" else len(_cached_manifest("neg"))
        return {
            "ok": True, "kind": kind, "dir": cur_dir, "flat": is_flat,
            "search": search,
            "folders": folders, "folder_total": len(folders),
            "matched_total": matched_total,
            "total": total, "page": cur, "pages": pages,
            "page_size": size, "items": items, "reasons": reasons,
            "box_max": box_max,
            "pos_total": pos_total, "neg_total": neg_total,
        }

    def _thumb_path(p: Path, st):
        key = hashlib.sha1(("v3|" + str(p).lower() + str(st.st_mtime_ns)
                            + str(st.st_size)).encode("utf-8")).hexdigest()
        return thumb_dir / (key + ".jpg")

    def _thumb(p: Path):
        try:
            out = _thumb_path(p, p.stat())
        except OSError:
            return None
        if mark_cache_used(out):
            return out
        try:
            thumb_dir.mkdir(parents=True, exist_ok=True)
            with Image.open(p) as im:
                w, h = im.size
                draft = 1
                if im.format == "JPEG":
                    while (draft < 8
                           and max(w // (draft * 2), h // (draft * 2)) >= 960):
                        draft *= 2
                    if draft > 1:
                        im.draft("RGB", (max(1, w // draft), max(1, h // draft)))
                im.load()
                im = ImageOps.exif_transpose(im)
                im.thumbnail((960, 960))
                atomic_cache_write(out, lambda tmp: im.convert("RGB").save(tmp, "JPEG", quality=86, optimize=True))
            return out
        except Exception:
            return None

    @app.get("/api/samples/img")
    def samples_img(kind: str, rel: str, thumb: int = 0):
        p = _safe_path(_root(kind), rel)
        if p.suffix.lower() not in IMAGE_EXTS:
            raise HTTPException(status_code=400, detail="不是图片文件")
        if not p.is_file():
            raise HTTPException(status_code=404, detail="文件不存在")
        if thumb:
            tp = _thumb(p)
            if tp is not None:
                return FileResponse(str(tp), media_type="image/jpeg")
        return FileResponse(str(p))

    @app.post("/api/samples/update")
    def samples_update(req: UpdateReq):
        kind = req.kind
        _root(kind)
        if not req.rels:
            return {"ok": True, "updated": 0, "missing": [], "failed_items": [], "tx_id": ""}
        lock = pos_lock if kind == "pos" else neg_lock
        updated = 0
        missing = []
        failed_items = []
        orig_entries = {}
        summaries = []
        after_ts = now_str()
        with lock:
            data = _read(kind)
            idx = {pos_norm(k): k for k in data}
            for rel in req.rels:
                key = idx.get(pos_norm(rel))
                if key is None:
                    missing.append(rel)
                    failed_items.append({"rel": rel, "code": "missing", "error": "清单中未找到该条目", "retryable": False})
                    continue
                orig_entries[key] = copy.deepcopy(data[key])
                entry = dict(data[key])
                if kind == "pos" and isinstance(req.attr, dict):
                    attr = dict(entry.get("attr_dict") or {})
                    for k in ("h", "t", "b", "fish", "g"):
                        if k in req.attr and req.attr[k] is not None:
                            attr[k] = _int(req.attr[k], -1 if k != "g" else 0)
                    # 一字带与鱼嘴互斥：一字带自动联动非鱼嘴（fish=0）
                    if _int(attr.get("b")) == 0:
                        attr["fish"] = 0
                    entry["attr_dict"] = attr
                    entry["tags"] = tags_from_attr(attr)
                if req.hard_example is not None:
                    entry["hard_example"] = bool(req.hard_example)
                if req.det_hard_example is not None and kind == "pos":
                    entry["det_hard_example"] = bool(req.det_hard_example)
                if req.reason is not None and kind == "neg":
                    entry["reason"] = str(req.reason)
                entry["updated_at"] = after_ts
                data[key] = entry
                summaries.append(_summary(kind, key, entry))
                updated += 1
            if updated:
                _write(kind, data)
        tx_id = ""
        if updated and orig_entries:
            klbl = "正样本" if kind == "pos" else "负样本"
            try:
                tx_id = trash_store.create_tx(
                    op="update",
                    kind=kind,
                    summary=f"覆盖编辑{klbl}标签（{updated} 条）",
                    pos_entries=orig_entries if kind == "pos" else {},
                    neg_entries=orig_entries if kind == "neg" else {},
                    extra={"after_updated_at": after_ts},
                )
            except Exception:
                tx_id = ""
        if updated or missing:
            klbl = "正样本" if kind == "pos" else "负样本"
            add_log("samples", "sample_edit", "warn" if missing else "info",
                    f"编辑{klbl}标签：{updated} 张",
                    summary=f"更新 {updated} 条" + (f" · 未找到 {len(missing)} 条" if missing else ""),
                    stats={"样本库": klbl, "更新成功": updated, "缺失": len(missing)},
                    details=list(req.rels[:40]))
        return {"ok": True, "updated": updated, "missing": missing,
                "failed_items": failed_items, "tx_id": tx_id, "items": summaries}

    @app.post("/api/samples/boxes")
    def samples_boxes(req: BoxesReq):
        """保存样本画框（可选同时保存标签），重新生成 tags 并同步 csv；使用统一双锁保证关联副本一致。"""
        kind = req.kind
        _root(kind)
        need_both = (kind == "pos" and req.neg_boxes is not None)
        lock_ctx = _both_locks() if need_both else (pos_lock if kind == "pos" else neg_lock)
        after_ts = now_str()
        neg_copy_rel = ""
        neg_box_count = 0
        orig_pos = {}
        orig_neg = {}
        created_neg = []
        backup_files = []
        stale_files = []
        with lock_ctx:
            data = _read(kind)
            data_orig = copy.deepcopy(data)
            idx = {pos_norm(k): k for k in data}
            key = idx.get(pos_norm(req.rel))
            if key is None:
                return {"ok": True, "updated": 0, "missing": [req.rel], "tx_id": ""}
            if kind == "pos":
                orig_pos[key] = copy.deepcopy(data[key])
            else:
                orig_neg[key] = copy.deepcopy(data[key])
            entry = dict(data[key])
            boxes = []
            for b in req.boxes or []:
                if not isinstance(b, (list, tuple)) or len(b) < 4:
                    continue
                try:
                    x1, y1, x2, y2 = (float(b[0]), float(b[1]),
                                      float(b[2]), float(b[3]))
                except (TypeError, ValueError):
                    continue
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1
                boxes.append([round(x1, 1), round(y1, 1),
                              round(x2, 1), round(y2, 1)])
            entry["boxes"] = boxes
            if kind == "pos" and isinstance(req.attr, dict):
                attr = dict(entry.get("attr_dict") or {})
                for k in ("h", "t", "b", "fish", "g"):
                    if k in req.attr and req.attr[k] is not None:
                        attr[k] = _int(req.attr[k], -1 if k != "g" else 0)
                if _int(attr.get("b")) == 0:
                    attr["fish"] = 0
                entry["attr_dict"] = attr
                entry["tags"] = tags_from_attr(attr)
            if req.box_refined is not None:
                entry["box_refined"] = bool(req.box_refined)
            if req.hard_example is not None:
                entry["hard_example"] = bool(req.hard_example)
            entry["updated_at"] = after_ts
            data[key] = entry

            ndata = None
            ndata_orig = None
            new_neg_file_created = None
            if need_both:
                neg_boxes = []
                for b in req.neg_boxes or []:
                    if not isinstance(b, (list, tuple)) or len(b) < 4:
                        continue
                    try:
                        x1, y1, x2, y2 = (float(b[0]), float(b[1]),
                                          float(b[2]), float(b[3]))
                    except (TypeError, ValueError):
                        continue
                    if x2 < x1:
                        x1, x2 = x2, x1
                    if y2 < y1:
                        y1, y2 = y2, y1
                    neg_boxes.append([round(x1, 1), round(y1, 1),
                                      round(x2, 1), round(y2, 1)])
                neg_root = _root("neg")
                ndata = _read("neg")
                ndata_orig = copy.deepcopy(ndata)
                norm_key = pos_norm(key)
                if neg_boxes:
                    pos_src = _safe_path(_root("pos"), key)
                    existing_rel = None
                    for nr, ne in ndata.items():
                        if isinstance(ne, dict) and pos_norm(ne.get("linked_pos") or "") == norm_key:
                            existing_rel = nr
                            break
                    if existing_rel is not None:
                        orig_neg[existing_rel] = copy.deepcopy(ndata[existing_rel])
                        neg_rel = existing_rel
                        dst_path = _safe_path(neg_root, neg_rel)
                        if not dst_path.is_file() and pos_src.is_file():
                            dst_path.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(pos_src, dst_path)
                            new_neg_file_created = dst_path
                        nent = dict(ndata[existing_rel])
                        nent["boxes"] = neg_boxes
                        nent["has_shoe"] = True
                        nent["linked_pos"] = key
                        nent["updated_at"] = after_ts
                    else:
                        rel_p = Path(key)
                        dst_dir = neg_root / rel_p.parent if str(rel_p.parent) not in ("", ".") else neg_root
                        dst_dir.mkdir(parents=True, exist_ok=True)
                        dst_path = dst_dir / rel_p.name
                        if dst_path.exists():
                            idx_n = 1
                            while True:
                                cand = dst_dir / f"{rel_p.stem}_neg{idx_n}{rel_p.suffix}"
                                if not cand.exists():
                                    dst_path = cand
                                    break
                                idx_n += 1
                        if pos_src.is_file():
                            shutil.copy2(pos_src, dst_path)
                            new_neg_file_created = dst_path
                        neg_rel = dst_path.relative_to(neg_root).as_posix()
                        created_neg.append(neg_rel)
                        nent = {
                            "tags": [],
                            "attr_dict": {"h": -1, "t": -1, "b": -1, "fish": -1, "g": -1},
                            "boxes": neg_boxes,
                            "box_refined": True,
                            "hard_example": False,
                            "wrong_pred": True,
                            "has_shoe": True,
                            "linked_pos": key,
                            "reason": "同图误检",
                            "updated_at": after_ts,
                        }
                    ndata[neg_rel] = nent
                    neg_copy_rel = neg_rel
                    neg_box_count = len(neg_boxes)
                else:
                    stale_keys = [
                        nr for nr, ne in ndata.items()
                        if isinstance(ne, dict)
                        and pos_norm(ne.get("linked_pos") or "") == norm_key
                    ]
                    for nr in stale_keys:
                        orig_neg[nr] = copy.deepcopy(ndata[nr])
                        ndata.pop(nr, None)
                        stale_files.append(nr)
                        p = _safe_path(neg_root, nr)
                        if p.is_file():
                            backup_files.append({"kind": "neg", "rel": nr, "src_path": p})

            # 先写事务备份再原子提交双清单，任一环节失败回滚
            tx_id = ""
            klbl = "正样本" if kind == "pos" else "负样本"
            try:
                tx_id = trash_store.create_tx(
                    op="boxes",
                    kind=kind,
                    summary=f"覆盖{klbl}画框：{Path(req.rel).name}",
                    pos_entries=orig_pos,
                    neg_entries=orig_neg,
                    backup_files=backup_files,
                    created_keys={"pos": [], "neg": created_neg},
                    linked_count=len(orig_neg) + len(created_neg),
                    extra={"after_updated_at": after_ts},
                )
            except Exception as e:
                if new_neg_file_created is not None and new_neg_file_created.is_file():
                    try:
                        new_neg_file_created.unlink()
                    except Exception:
                        pass
                raise HTTPException(status_code=500, detail=f"创建回收站备份失败，已中止保存画框：{e}")

            first_written = False
            try:
                _write(kind, data)
                first_written = True
                if need_both and ndata is not None and ndata != ndata_orig:
                    _write("neg", ndata)
            except Exception as e:
                if first_written:
                    try:
                        _write(kind, data_orig)
                    except Exception:
                        pass
                if new_neg_file_created is not None and new_neg_file_created.is_file():
                    try:
                        new_neg_file_created.unlink()
                    except Exception:
                        pass
                if tx_id:
                    trash_store.delete_tx(tx_id)
                raise HTTPException(status_code=423, detail=f"保存画框失败并已回滚：{e}")
        if stale_files:
            neg_root = _root("neg")
            for nr in stale_files:
                try:
                    p = _safe_path(neg_root, nr)
                    if p.is_file():
                        p.unlink()
                except Exception:
                    pass
        add_log("samples", "sample_boxes", "info",
                f"保存{klbl}画框：{Path(req.rel).name}",
                summary=(f"正框 {len(boxes)} · 负框 {neg_box_count}"
                         + (f" · 联动负样本 {neg_copy_rel}" if neg_copy_rel else "")),
                stats={"样本库": klbl, "正框数": len(boxes), "负框数": neg_box_count},
                details=[req.rel] + ([f"联动负样本：{neg_copy_rel}"] if neg_copy_rel else []))
        return {"ok": True, "updated": 1, "missing": [],
                "box_count": len(boxes),
                "neg_copy_rel": neg_copy_rel,
                "neg_box_count": neg_box_count,
                "tx_id": tx_id}

    @app.post("/api/samples/delete")
    def samples_delete(req: DeleteReq):
        kind = req.kind
        root = _root(kind)
        if not req.rels:
            return {"ok": True, "removed": 0, "files_deleted": 0, "missing": [],
                    "failed_items": [], "tx_id": ""}
        removed = 0
        files_deleted = 0
        missing = []
        failed_items = []
        gone = []
        linked_neg_gone = []
        pos_snap = {}
        neg_snap = {}
        backup_files = []
        tx_id = ""
        stage_dir = webapp / "work" / "recovery" / f"del_stage_{uuid.uuid4().hex[:8]}"
        staged_restore_pairs = []  # (orig_path, staged_path)
        stage_restore_failed = False

        def _restore_staged(pairs):
            nonlocal stage_restore_failed
            for orig_p, st_p in reversed(pairs):
                try:
                    if st_p.is_file():
                        orig_p.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(st_p), str(orig_p))
                except Exception as e:
                    stage_restore_failed = True
                    print(f"sample file restore failed; backup retained at {st_p}: {e}", flush=True)

        try:
            if kind == "pos":
                neg_root = _root("neg")
                with _both_locks():
                    data = _read("pos")
                    data_orig = copy.deepcopy(data)
                    ndata = _read("neg")
                    idx = {pos_norm(k): k for k in data}
                    for rel in req.rels:
                        key = idx.get(pos_norm(rel))
                        if key is None:
                            missing.append(rel)
                            failed_items.append({"rel": rel, "code": "missing", "error": "清单中未找到该条目", "retryable": False})
                            continue
                        nkey = pos_norm(key)
                        item_linked = [
                            nr for nr, ne in ndata.items()
                            if isinstance(ne, dict) and pos_norm(ne.get("linked_pos") or "") == nkey
                        ]
                        item_staged = []
                        item_backups = []
                        item_unlinked = 0
                        if req.delete_file:
                            try:
                                p_pos = _safe_path(root, key)
                                if p_pos.is_file():
                                    stage_dir.mkdir(parents=True, exist_ok=True)
                                    st_p = stage_dir / f"{len(staged_restore_pairs) + len(item_staged):04d}_{p_pos.name}"
                                    shutil.copy2(str(p_pos), str(st_p))
                                    p_pos.unlink()
                                    item_staged.append((p_pos, st_p))
                                    item_backups.append({"kind": "pos", "rel": key, "src_path": st_p})
                                    item_unlinked += 1
                                for nr in item_linked:
                                    p_neg = _safe_path(neg_root, nr)
                                    if p_neg.is_file():
                                        stage_dir.mkdir(parents=True, exist_ok=True)
                                        st_n = stage_dir / f"{len(staged_restore_pairs) + len(item_staged):04d}_{p_neg.name}"
                                        shutil.copy2(str(p_neg), str(st_n))
                                        p_neg.unlink()
                                        item_staged.append((p_neg, st_n))
                                        item_backups.append({"kind": "neg", "rel": nr, "src_path": st_n})
                                        item_unlinked += 1
                            except Exception as e:
                                # 本条目或其联动副本删文件失败：回滚本条目已删文件，保留清单与联动副本一致以便后续重试
                                _restore_staged(item_staged)
                                failed_items.append({
                                    "rel": key,
                                    "code": "unlink_failed",
                                    "error": f"磁盘文件删除失败: {e}",
                                    "retryable": True,
                                })
                                continue
                        # 文件处理成功（或仅删清单）：提交到待写入清单快照
                        pos_snap[key] = copy.deepcopy(data[key])
                        data.pop(key, None)
                        gone.append(key)
                        for nr in item_linked:
                            if nr in ndata:
                                neg_snap[nr] = copy.deepcopy(ndata[nr])
                                ndata.pop(nr, None)
                                linked_neg_gone.append(nr)
                        staged_restore_pairs.extend(item_staged)
                        backup_files.extend(item_backups)
                        files_deleted += item_unlinked
                        removed += 1

                    if removed:
                        try:
                            tx_id = trash_store.create_tx(
                                op="delete",
                                kind="pos",
                                summary=f"删除正样本 {removed} 条" + ("（含磁盘文件）" if req.delete_file else "（仅清单）"),
                                pos_entries=pos_snap,
                                neg_entries=neg_snap,
                                backup_files=backup_files,
                                linked_count=len(linked_neg_gone),
                                extra={"delete_file": bool(req.delete_file)},
                            )
                        except Exception as e:
                            _restore_staged(staged_restore_pairs)
                            raise HTTPException(status_code=500, detail=f"创建回收站备份失败，已中止删除并还原文件：{e}")
                        pos_written = False
                        try:
                            _write("pos", data)
                            pos_written = True
                            if linked_neg_gone:
                                _write("neg", ndata)
                        except Exception as e:
                            if pos_written:
                                try:
                                    _write("pos", data_orig)
                                except Exception:
                                    pass
                            _restore_staged(staged_restore_pairs)
                            if tx_id:
                                trash_store.delete_tx(tx_id)
                            raise HTTPException(status_code=423, detail=f"清单被占用，已回滚删除并还原文件：{e}")
            else:
                with neg_lock:
                    data = _read(kind)
                    idx = {pos_norm(k): k for k in data}
                    for rel in req.rels:
                        key = idx.get(pos_norm(rel))
                        if key is None:
                            missing.append(rel)
                            failed_items.append({"rel": rel, "code": "missing", "error": "清单中未找到该条目", "retryable": False})
                            continue
                        item_staged = []
                        item_backups = []
                        item_unlinked = 0
                        if req.delete_file:
                            try:
                                p_neg = _safe_path(root, key)
                                if p_neg.is_file():
                                    stage_dir.mkdir(parents=True, exist_ok=True)
                                    st_n = stage_dir / f"{len(staged_restore_pairs):04d}_{p_neg.name}"
                                    shutil.copy2(str(p_neg), str(st_n))
                                    p_neg.unlink()
                                    item_staged.append((p_neg, st_n))
                                    item_backups.append({"kind": "neg", "rel": key, "src_path": st_n})
                                    item_unlinked += 1
                            except Exception as e:
                                _restore_staged(item_staged)
                                failed_items.append({
                                    "rel": key,
                                    "code": "unlink_failed",
                                    "error": f"磁盘文件删除失败: {e}",
                                    "retryable": True,
                                })
                                continue
                        neg_snap[key] = copy.deepcopy(data[key])
                        data.pop(key, None)
                        gone.append(key)
                        staged_restore_pairs.extend(item_staged)
                        backup_files.extend(item_backups)
                        files_deleted += item_unlinked
                        removed += 1
                    if removed:
                        try:
                            tx_id = trash_store.create_tx(
                                op="delete",
                                kind="neg",
                                summary=f"删除负样本 {removed} 条" + ("（含磁盘文件）" if req.delete_file else "（仅清单）"),
                                neg_entries=neg_snap,
                                backup_files=backup_files,
                                extra={"delete_file": bool(req.delete_file)},
                            )
                        except Exception as e:
                            _restore_staged(staged_restore_pairs)
                            raise HTTPException(status_code=500, detail=f"创建回收站备份失败，已中止删除并还原文件：{e}")
                        try:
                            _write(kind, data)
                        except Exception as e:
                            _restore_staged(staged_restore_pairs)
                            if tx_id:
                                trash_store.delete_tx(tx_id)
                            raise HTTPException(status_code=423, detail=f"清单被占用，已回滚删除并还原文件：{e}")
            for original, staged in staged_restore_pairs:
                try:
                    _thumb_path(original, staged.stat()).unlink(missing_ok=True)
                except OSError:
                    pass
        finally:
            if stage_dir.exists() and not stage_restore_failed:
                shutil.rmtree(str(stage_dir), ignore_errors=True)
        if removed or missing or failed_items:
            klbl = "正样本" if kind == "pos" else "负样本"
            add_log("samples", "sample_delete", "warn",
                    f"删除{klbl}：{removed} 条" + (f"（含磁盘文件 {files_deleted}）" if files_deleted else ""),
                    summary=(f"移除清单 {removed} 条 · 删除文件 {files_deleted} 个"
                             + (f" · 失败 {len(failed_items)} 条" if failed_items else "")
                             + (f" · 联动清理负样本 {len(linked_neg_gone)} 条" if linked_neg_gone else "")
                             + (f" · 回收站 {tx_id}" if tx_id else "")),
                    stats={"样本库": klbl, "移除记录": removed, "删除文件": files_deleted,
                           "联动负样本": len(linked_neg_gone), "失败": len(failed_items)},
                    details=[f"[删除] {k}" for k in gone] + [f"[联动负样本] {k}" for k in linked_neg_gone])
        return {"ok": True, "removed": removed, "files_deleted": files_deleted,
                "missing": missing, "failed_items": failed_items, "tx_id": tx_id,
                "removed_rels": gone}

    @app.post("/api/samples/convert")
    def samples_convert(req: ConvertReq):
        src_kind = req.kind
        dst_kind = req.to
        if src_kind not in ("pos", "neg") or dst_kind not in ("pos", "neg"):
            raise HTTPException(status_code=400, detail="kind/to 只能是 pos 或 neg")
        if src_kind == dst_kind:
            raise HTTPException(status_code=400, detail="源与目标类型相同")
        if not req.rels:
            return {"ok": True, "converted": 0, "missing": [], "moved": 0,
                    "failed": [], "failed_items": [], "tx_id": ""}
        src_root, dst_root = _root(src_kind), _root(dst_kind)
        src_read = read_pos_manifest if src_kind == "pos" else read_neg_manifest
        src_write = write_pos_manifest if src_kind == "pos" else write_neg_manifest
        dst_read = read_pos_manifest if dst_kind == "pos" else read_neg_manifest
        dst_write = write_pos_manifest if dst_kind == "pos" else write_neg_manifest

        converted = 0
        moved = 0
        missing = []
        failed = []
        failed_items = []
        moved_files = []
        moved_meta = []
        removed_rels = []
        stale_linked_neg_files = []
        pos_snap = {}
        neg_snap = {}
        created_keys = {"pos": [], "neg": []}
        backup_files = []
        tx_id = ""
        with _both_locks():
            src_data = src_read()
            dst_data = dst_read()
            src_orig = copy.deepcopy(src_data)
            dst_orig = copy.deepcopy(dst_data)
            src_idx = {pos_norm(k): k for k in src_data}
            dst_idx = {pos_norm(k): k for k in dst_data}
            for rel in req.rels:
                key = src_idx.get(pos_norm(rel))
                if key is None:
                    missing.append(rel)
                    failed_items.append({"rel": rel, "code": "missing", "error": "清单中未找到该条目", "retryable": False})
                    continue
                entry = src_data[key]
                # 关联负样本副本（原正样本仍在正样本库中）不直接转正，避免生成重复正样本
                if (src_kind == "neg" and dst_kind == "pos"
                        and entry.get("has_shoe") and entry.get("linked_pos")
                        and pos_norm(entry.get("linked_pos")) in dst_idx):
                    failed.append(key)
                    failed_items.append({"rel": key, "code": "linked_pos_exists", "error": "关联原正样本仍在正样本库中，不可直接转正", "retryable": False})
                    continue
                src_path = _safe_path(src_root, key)
                dst_rel = key
                if src_path.is_file():
                    try:
                        dst_path = _safe_path(dst_root, key)
                        if dst_path.exists():
                            dst_path = _unique_dst(dst_path)
                        dst_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src_path), str(dst_path))
                        dst_rel = dst_path.relative_to(dst_root.resolve()).as_posix()
                        moved_files.append((Path(src_path), Path(dst_path)))
                        moved_meta.append({"from_kind": src_kind, "from_rel": key, "to_kind": dst_kind, "to_rel": dst_rel})
                        moved += 1
                    except HTTPException:
                        raise
                    except Exception as e:
                        failed.append(key)
                        failed_items.append({"rel": key, "code": "move_failed", "error": f"移动文件失败: {e}", "retryable": True})
                        continue
                if src_kind == "pos":
                    pos_snap[key] = copy.deepcopy(entry)
                else:
                    neg_snap[key] = copy.deepcopy(entry)
                if dst_kind == "neg":
                    norm_key = pos_norm(key)
                    neg_root = _root("neg")
                    for nr in list(dst_data.keys()):
                        ne = dst_data.get(nr)
                        if (isinstance(ne, dict)
                                and pos_norm(ne.get("linked_pos") or "") == norm_key):
                            neg_snap[nr] = copy.deepcopy(ne)
                            dst_data.pop(nr, None)
                            stale_linked_neg_files.append(nr)
                            p_st = _safe_path(neg_root, nr)
                            if p_st.is_file():
                                backup_files.append({"kind": "neg", "rel": nr, "src_path": p_st})
                    new = build_neg_entry(entry.get("tags") or [],
                                          req.reason or entry.get("reason") or "样本互转",
                                          entry.get("boxes") or [])
                    new["box_refined"] = bool(entry.get("box_refined"))
                    new["hard_example"] = bool(entry.get("hard_example"))
                else:
                    new = build_pos_entry(_attr_from_tags(entry.get("tags")),
                                          entry.get("boxes") or [],
                                          bool(entry.get("box_refined")),
                                          bool(entry.get("hard_example")),
                                          False)
                src_data.pop(key, None)
                removed_rels.append(key)
                dst_data[dst_rel] = new
                created_keys[dst_kind].append(dst_rel)
                converted += 1
            if converted:
                direction = "正样本 → 负样本" if dst_kind == "neg" else "负样本 → 正样本"
                try:
                    tx_id = trash_store.create_tx(
                        op="convert",
                        kind=src_kind,
                        summary=f"样本互转（{direction}）：{converted} 条",
                        pos_entries=pos_snap,
                        neg_entries=neg_snap,
                        backup_files=backup_files,
                        moved_files=moved_meta,
                        created_keys=created_keys,
                        linked_count=len(stale_linked_neg_files),
                        extra={"from": src_kind, "to": dst_kind},
                    )
                except Exception as e:
                    # 备份创建失败：严格回滚已移动文件，保持文件与双清单均原状
                    for src_p, dst_p in reversed(moved_files):
                        try:
                            if dst_p.exists():
                                src_p.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(dst_p), str(src_p))
                        except Exception:
                            pass
                    raise HTTPException(
                        status_code=500,
                        detail=f"创建回收站备份失败，已中止样本互转并还原文件：{e}",
                    )
                # 目标清单成功、源清单失败时回滚目标清单与已移动文件
                dst_done = False
                try:
                    dst_write(dst_data)
                    dst_done = True
                    src_write(src_data)
                except Exception as e:
                    if dst_done:
                        try:
                            dst_write(dst_orig)
                        except Exception:
                            pass
                    for src_p, dst_p in reversed(moved_files):
                        try:
                            if dst_p.exists():
                                src_p.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(dst_p), str(src_p))
                        except Exception:
                            pass
                    if tx_id:
                        trash_store.delete_tx(tx_id)
                    raise HTTPException(
                        status_code=423,
                        detail=f"清单被占用，已回滚本次样本转换：{e}")
        if stale_linked_neg_files:
            neg_root = _root("neg")
            for nr in stale_linked_neg_files:
                try:
                    p = _safe_path(neg_root, nr)
                    if p.is_file():
                        p.unlink()
                except Exception:
                    pass
        if converted or failed or missing:
            direction = "正样本 → 负样本" if dst_kind == "neg" else "负样本 → 正样本"
            add_log("samples", "sample_convert", "warn" if (failed or missing) else "info",
                    f"样本互转（{direction}）：{converted} 张",
                    summary=f"转换成功 {converted} · 移动文件 {moved} · 失败 {len(failed)} · 缺失 {len(missing)}",
                    stats={"方向": direction, "转换成功": converted, "移动文件": moved, "失败": len(failed)},
                    details=list(req.rels[:30]) + [f"[失败] {x}" for x in failed])
        return {"ok": True, "converted": converted, "moved": moved,
                "missing": missing, "failed": failed, "failed_items": failed_items,
                "tx_id": tx_id, "removed_rels": removed_rels}

    # ---------------- 重复 / 相似照片全量筛查（v2：MD5 + 256位dHash + 24×24 彩色 NCC） ----------------
    dup_cache_file = webapp / "work" / "sample_dups_cache.json"
    dup_lock = threading.Lock()
    dup_state = {
        "status": "idle",   # idle | running | done | error
        "processed": 0,
        "total": 0,
        "pos_count": 0,
        "neg_count": 0,
        "hashed": 0,
        "cached": 0,
        "failed": 0,
        "elapsed_sec": 0.0,
        "finished_at": "",
        "error": "",
        "items": [],        # 扫描时的样本元数据列表
        "pairs": [],        # (i, j, sim, exact) 且 sim >= 75.0
    }
    DUP_CACHE_VER = 2
    DUP_BASE_MIN_SIM = 85.0
    DUP_NCC_GATE = 0.65
    DUP_RGB_SIZE = 24
    _POPCOUNT_LUT = [bin(i).count("1") for i in range(256)]

    def _dhash256_bytes(t_im: Image.Image) -> bytes:
        g = t_im.convert("L").resize((17, 16), Image.Resampling.BILINEAR)
        px = list(g.getdata())
        out = bytearray(32)
        bi = 0
        for row in range(16):
            off = row * 17
            for col in range(16):
                if px[off + col + 1] > px[off + col]:
                    out[bi >> 3] |= 1 << (7 - (bi & 7))
                bi += 1
        return bytes(out)

    def _rgb24_b64(t_im: Image.Image) -> str:
        rgb = t_im.convert("RGB").resize(
            (DUP_RGB_SIZE, DUP_RGB_SIZE), Image.Resampling.BILINEAR)
        return base64.b64encode(rgb.tobytes()).decode("ascii")

    def _hash_one_file(task):
        kind, rel, path_str, mtime_ns, size, old_rec = task
        if (old_rec and old_rec.get("v") == DUP_CACHE_VER
                and old_rec.get("mtime_ns") == mtime_ns
                and old_rec.get("size") == size and old_rec.get("md5")
                and old_rec.get("dhash256") and old_rec.get("rgb24")):
            return {
                "kind": kind, "rel": rel, "mtime_ns": mtime_ns, "size": size,
                "w": int(old_rec.get("w") or 0), "h": int(old_rec.get("h") or 0),
                "md5": old_rec["md5"],
                "dhash256": old_rec["dhash256"],
                "rgb24": old_rec["rgb24"],
                "cached": True,
            }
        p = Path(path_str)
        h_md5 = hashlib.md5()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h_md5.update(chunk)
        md5_hex = h_md5.hexdigest()
        with Image.open(p) as im:
            im.load()
            t_im = ImageOps.exif_transpose(im)
            w, h = t_im.size
            dhash256_hex = _dhash256_bytes(t_im).hex()
            rgb24 = _rgb24_b64(t_im)
        return {
            "kind": kind, "rel": rel, "mtime_ns": mtime_ns, "size": size,
            "w": int(w), "h": int(h),
            "md5": md5_hex, "dhash256": dhash256_hex, "rgb24": rgb24,
            "cached": False,
        }

    def _compute_pairs(items_meta, base_min_sim=DUP_BASE_MIN_SIM):
        n = len(items_meta)
        if n < 2:
            return []
        md5_map = {}
        for i, it in enumerate(items_meta):
            md5_map.setdefault(it["md5"], []).append(i)
        exact_pairs = set()
        for idxs in md5_map.values():
            if len(idxs) > 1:
                for a in range(len(idxs)):
                    for b in range(a + 1, len(idxs)):
                        gi, gj = idxs[a], idxs[b]
                        exact_pairs.add((gi, gj) if gi < gj else (gj, gi))

        pair_map = {}
        for key in exact_pairs:
            pair_map[key] = (key[0], key[1], 100.0, True)

        # 使用 numpy 分块矩阵乘法计算 24×24 彩色归一化互相关（NCC），
        # 再与 256-bit dHash 结构相似度加权融合（0.70 * NCC + 0.30 * dHash256）
        used_np = False
        try:
            import numpy as np
            lut = np.array(_POPCOUNT_LUT, dtype=np.uint8)
            dim = DUP_RGB_SIZE * DUP_RGB_SIZE * 3
            rgb_mat = np.frombuffer(
                b"".join(base64.b64decode(it["rgb24"]) for it in items_meta),
                dtype=np.uint8,
            ).reshape(n, dim).astype(np.float32)
            # 每张图去自身均值并做 L2 归一化，去除整体亮度/曝光偏移影响
            rgb_mat -= rgb_mat.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(rgb_mat, axis=1, keepdims=True)
            norms[norms < 1e-6] = 1.0
            rgb_mat /= norms

            hash_mat = np.frombuffer(
                b"".join(bytes.fromhex(it["dhash256"]) for it in items_meta),
                dtype=np.uint8,
            ).reshape(n, 32)

            chunk = 256
            for i in range(0, n, chunk):
                a = rgb_mat[i:i + chunk]  # (C, dim)
                for j in range(i, n, chunk):
                    b = rgb_mat[j:j + chunk]  # (M, dim)
                    ncc = a @ b.T  # (C, M)
                    if i == j:
                        rs, cs = np.where((ncc >= DUP_NCC_GATE) & (np.triu(np.ones_like(ncc, dtype=bool), k=1)))
                    else:
                        rs, cs = np.where(ncc >= DUP_NCC_GATE)
                    if rs.size == 0:
                        continue
                    gis = i + rs
                    gjs = j + cs
                    xor = np.bitwise_xor(hash_mat[gis], hash_mat[gjs])
                    ham = lut[xor].sum(axis=1)  # (K,)
                    hash_sim = (256.0 - ham) / 256.0
                    ncc_vals = np.clip(ncc[rs, cs], 0.0, 1.0)
                    fused = (0.70 * ncc_vals + 0.30 * hash_sim) * 100.0
                    keep = np.where(fused >= base_min_sim)[0]
                    for idx in keep.tolist():
                        gi = int(gis[idx])
                        gj = int(gjs[idx])
                        sim = round(float(fused[idx]), 1)
                        key = (gi, gj) if gi < gj else (gj, gi)
                        if key in exact_pairs:
                            continue
                        old = pair_map.get(key)
                        if old is None or sim > old[2]:
                            pair_map[key] = (key[0], key[1], sim, False)
            used_np = True
        except Exception:
            used_np = False

        if not used_np:
            # 纯 Python 退化路径：使用 256-bit dHash 做严格匹配
            max_ham = int((100.0 - base_min_sim) * 256.0 / 100.0 + 1e-9)
            hashes = [int(it["dhash256"], 16) for it in items_meta]
            for i in range(n):
                for j in range(i + 1, n):
                    key = (i, j)
                    if key in exact_pairs:
                        continue
                    d = (hashes[i] ^ hashes[j]).bit_count()
                    if d <= max_ham:
                        sim = round((256 - d) * 100.0 / 256.0, 1)
                        pair_map[key] = (i, j, sim, False)

        pairs = list(pair_map.values())
        pairs.sort(key=lambda x: x[2], reverse=True)
        return pairs

    def _run_dup_scan():
        t0 = time.time()
        try:
            cache = {}
            if mark_cache_used(dup_cache_file):
                try:
                    raw = json.loads(dup_cache_file.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        cache = raw
                except Exception:
                    cache = {}

            tasks = []
            meta_by_key = {}
            pos_count = 0
            neg_count = 0
            for kind in ("pos", "neg"):
                root = _root(kind)
                data = _cached_manifest(kind)
                for rel, entry in data.items():
                    try:
                        p = _safe_path(root, rel)
                        st = p.stat()
                    except Exception:
                        continue
                    if not p.is_file():
                        continue
                    ck = f"{kind}::{rel}"
                    tasks.append((kind, rel, str(p), st.st_mtime_ns, st.st_size, cache.get(ck)))
                    meta_by_key[ck] = _summary(kind, rel, entry)
                    if kind == "pos":
                        pos_count += 1
                    else:
                        neg_count += 1

            with dup_lock:
                dup_state["total"] = len(tasks)
                dup_state["pos_count"] = pos_count
                dup_state["neg_count"] = neg_count
                dup_state["processed"] = 0
                dup_state["hashed"] = 0
                dup_state["cached"] = 0
                dup_state["failed"] = 0

            items_meta = []
            new_cache = {}
            done_n = 0
            hashed_n = 0
            cached_n = 0
            failed_n = 0

            def _safe_hash(task):
                try:
                    return _hash_one_file(task)
                except Exception:
                    return None

            with ThreadPoolExecutor(max_workers=6) as pool:
                for res in pool.map(_safe_hash, tasks):
                    done_n += 1
                    if res is None:
                        failed_n += 1
                    else:
                        ck = f"{res['kind']}::{res['rel']}"
                        new_cache[ck] = {
                            "v": DUP_CACHE_VER,
                            "mtime_ns": res["mtime_ns"],
                            "size": res["size"],
                            "w": res["w"], "h": res["h"],
                            "md5": res["md5"],
                            "dhash256": res["dhash256"],
                            "rgb24": res["rgb24"],
                        }
                        info = dict(meta_by_key.get(ck) or {})
                        info.update({
                            "kind": res["kind"],
                            "rel": res["rel"],
                            "name": res["rel"].rsplit("/", 1)[-1],
                            "dir": res["rel"].rsplit("/", 1)[0] if "/" in res["rel"] else "",
                            "size": res["size"],
                            "w": res["w"], "h": res["h"],
                            "md5": res["md5"],
                            "dhash256": res["dhash256"],
                            "rgb24": res["rgb24"],
                        })
                        items_meta.append(info)
                        if res["cached"]:
                            cached_n += 1
                        else:
                            hashed_n += 1
                    if done_n % 25 == 0 or done_n == len(tasks):
                        with dup_lock:
                            dup_state["processed"] = done_n
                            dup_state["hashed"] = hashed_n
                            dup_state["cached"] = cached_n
                            dup_state["failed"] = failed_n

            try:
                dup_cache_file.parent.mkdir(parents=True, exist_ok=True)
                atomic_cache_write(dup_cache_file, lambda tmp: tmp.write_text(
                    json.dumps(new_cache, ensure_ascii=False), encoding="utf-8"))
            except Exception:
                pass

            pairs = _compute_pairs(items_meta, DUP_BASE_MIN_SIM)
            elapsed = round(time.time() - t0, 2)
            with dup_lock:
                dup_state["items"] = items_meta
                dup_state["pairs"] = pairs
                dup_state["elapsed_sec"] = elapsed
                dup_state["finished_at"] = now_str()
                dup_state["status"] = "done"
                dup_state["error"] = ""
                pos_c = dup_state.get("pos_count", 0)
                neg_c = dup_state.get("neg_count", 0)
            add_log("samples", "sample_dedup", "warn" if failed_n else "info",
                    f"全量查重完成：发现 {len(pairs)} 对相似/重复",
                    summary=f"共扫描 {len(tasks)} 张（正 {pos_c} / 负 {neg_c}）· 命中缓存 {cached_n} · 新算 {hashed_n} · 失败 {failed_n} · 耗时 {elapsed}s",
                    stats={"总样本": len(tasks), "正样本": pos_c, "负样本": neg_c,
                           "重复/相似对": len(pairs), "读取失败": failed_n, "耗时(秒)": elapsed})
        except Exception as e:
            with dup_lock:
                dup_state["status"] = "error"
                dup_state["error"] = str(e)
            add_log("samples", "sample_dedup", "error", "全量查重失败", summary=str(e))

    @app.post("/api/samples/dups/scan")
    def samples_dups_scan():
        with dup_lock:
            if dup_state["status"] == "running":
                return {"ok": True, "already_running": True, "status": "running",
                        "processed": dup_state["processed"], "total": dup_state["total"]}
            dup_state["status"] = "running"
            dup_state["processed"] = 0
            dup_state["total"] = 0
            dup_state["error"] = ""
            dup_state["items"] = []
            dup_state["pairs"] = []
        threading.Thread(target=_run_dup_scan, daemon=True, name="sample-dups").start()
        return {"ok": True, "status": "running"}

    @app.get("/api/samples/dups/status")
    def samples_dups_status():
        with dup_lock:
            return {
                "ok": True,
                "status": dup_state["status"],
                "processed": dup_state["processed"],
                "total": dup_state["total"],
                "pos_count": dup_state["pos_count"],
                "neg_count": dup_state["neg_count"],
                "hashed": dup_state["hashed"],
                "cached": dup_state["cached"],
                "failed": dup_state["failed"],
                "elapsed_sec": dup_state["elapsed_sec"],
                "finished_at": dup_state["finished_at"],
                "error": dup_state["error"],
                "pair_count": len(dup_state["pairs"]),
                "base_min_sim": DUP_BASE_MIN_SIM,
                "ignored_count": len(_load_dup_ignored()),
            }

    dup_ignored_file = webapp / "work" / "sample_dups_ignored.json"

    def _dup_pair_key(k1: str, r1: str, k2: str, r2: str) -> str:
        a = f"{k1}::{pos_norm(r1)}"
        b = f"{k2}::{pos_norm(r2)}"
        return f"{a}|||{b}" if a <= b else f"{b}|||{a}"

    def _load_dup_ignored() -> dict:
        if not dup_ignored_file.exists():
            return {}
        try:
            raw = json.loads(dup_ignored_file.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save_dup_ignored(data: dict):
        dup_ignored_file.parent.mkdir(parents=True, exist_ok=True)
        dup_ignored_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @app.get("/api/samples/dups/ignored")
    def samples_dups_ignored():
        with dup_lock:
            ignored = _load_dup_ignored()
        pos_data = _cached_manifest("pos")
        neg_data = _cached_manifest("neg")
        pos_idx = {pos_norm(k): k for k in pos_data}
        neg_idx = {pos_norm(k): k for k in neg_data}

        def _item_info(spec: str):
            kind, _, raw_rel = spec.partition("::")
            norm_rel = pos_norm(raw_rel)
            idx_map = pos_idx if kind == "pos" else neg_idx
            real_rel = idx_map.get(norm_rel)
            exists = real_rel is not None
            show_rel = real_rel if exists else raw_rel.replace("\\", "/")
            return {
                "kind": kind,
                "rel": show_rel,
                "name": show_rel.rsplit("/", 1)[-1] if show_rel else "",
                "dir": show_rel.rsplit("/", 1)[0] if "/" in show_rel else "",
                "exists": exists,
            }

        rows = []
        for k, rec in ignored.items():
            if not isinstance(rec, dict):
                continue
            a_spec = rec.get("a") or ""
            b_spec = rec.get("b") or ""
            if not a_spec or not b_spec:
                parts = k.split("|||", 1)
                if len(parts) != 2:
                    continue
                a_spec, b_spec = parts
            rows.append({
                "key": k,
                "a": _item_info(a_spec),
                "b": _item_info(b_spec),
                "created_at": rec.get("created_at") or "",
            })
        rows.sort(key=lambda x: x.get("created_at") or "", reverse=True)
        return {"ok": True, "count": len(rows), "items": rows}

    @app.post("/api/samples/dups/ignore")
    async def samples_dups_ignore(payload: dict):
        pairs_in = payload.get("pairs")
        if not isinstance(pairs_in, list):
            if payload.get("a_rel") and payload.get("b_rel"):
                pairs_in = [{
                    "a_kind": payload.get("a_kind") or "pos",
                    "a_rel": payload.get("a_rel"),
                    "b_kind": payload.get("b_kind") or "pos",
                    "b_rel": payload.get("b_rel"),
                }]
            else:
                pairs_in = []
        if not pairs_in:
            return {"ok": True, "added": 0, "count": len(_load_dup_ignored())}
        with dup_lock:
            ignored = _load_dup_ignored()
            added = 0
            ts = now_str()
            for row in pairs_in:
                ak = str(row.get("a_kind") or "").strip()
                ar = str(row.get("a_rel") or "").strip()
                bk = str(row.get("b_kind") or "").strip()
                br = str(row.get("b_rel") or "").strip()
                if ak not in ("pos", "neg") or bk not in ("pos", "neg") or not ar or not br:
                    continue
                a_spec = f"{ak}::{pos_norm(ar)}"
                b_spec = f"{bk}::{pos_norm(br)}"
                if a_spec == b_spec:
                    continue
                if a_spec > b_spec:
                    a_spec, b_spec = b_spec, a_spec
                pk = f"{a_spec}|||{b_spec}"
                if pk not in ignored:
                    ignored[pk] = {"a": a_spec, "b": b_spec, "created_at": ts}
                    added += 1
            if added:
                _save_dup_ignored(ignored)
            total = len(ignored)
        return {"ok": True, "added": added, "count": total}

    @app.post("/api/samples/dups/unignore")
    async def samples_dups_unignore(payload: dict):
        clear_all = bool(payload.get("clear_all"))
        keys = payload.get("keys") or []
        with dup_lock:
            ignored = _load_dup_ignored()
            if clear_all:
                removed = len(ignored)
                ignored = {}
                _save_dup_ignored(ignored)
            else:
                removed = 0
                for k in keys:
                    if k in ignored:
                        ignored.pop(k, None)
                        removed += 1
                if removed:
                    _save_dup_ignored(ignored)
            total = len(ignored)
        return {"ok": True, "removed": removed, "count": total}

    @app.get("/api/samples/dups/results")
    def samples_dups_results(min_sim: float = 85.0):
        thr = max(DUP_BASE_MIN_SIM, min(100.0, float(min_sim)))
        with dup_lock:
            ignored_keys = set(_load_dup_ignored().keys())
            if dup_state["status"] != "done":
                return {
                    "ok": True,
                    "status": dup_state["status"],
                    "min_sim": thr,
                    "within_pos": [],
                    "within_neg": [],
                    "cross": [],
                    "counts": {
                        "cross": 0, "within_pos": 0, "within_neg": 0,
                        "within_total": 0, "ignored": len(ignored_keys),
                    },
                }
            items_meta = list(dup_state["items"])
            pairs = [p for p in dup_state["pairs"] if p[2] >= thr]

        # 只保留当前仍存在于清单中的文件，并剔除用户人工屏蔽的对比对及正负绑定副本对
        pos_manifest = _cached_manifest("pos")
        neg_manifest = _cached_manifest("neg")
        pos_keys = set(pos_manifest.keys())
        neg_keys = set(neg_manifest.keys())
        linked_pairs = set()
        for nr, ne in neg_manifest.items():
            if isinstance(ne, dict) and ne.get("linked_pos"):
                linked_pairs.add(_dup_pair_key("pos", ne["linked_pos"], "neg", nr))

        def _alive(idx):
            it = items_meta[idx]
            return (it["rel"] in pos_keys) if it["kind"] == "pos" else (it["rel"] in neg_keys)

        def _not_ignored(i, j):
            ia, ib = items_meta[i], items_meta[j]
            pk = _dup_pair_key(ia["kind"], ia["rel"], ib["kind"], ib["rel"])
            if pk in linked_pairs:
                return False
            if ignored_keys and pk in ignored_keys:
                return False
            return True

        alive_pairs = [
            p for p in pairs
            if _alive(p[0]) and _alive(p[1]) and _not_ignored(p[0], p[1])
        ]
        sim_adj = {}
        exact_parent = {}

        def _ex_find(x):
            exact_parent.setdefault(x, x)
            while exact_parent[x] != x:
                exact_parent[x] = exact_parent[exact_parent[x]]
                x = exact_parent[x]
            return x

        def _ex_union(a, b):
            ra, rb = _ex_find(a), _ex_find(b)
            if ra != rb:
                exact_parent[ra] = rb

        for i, j, sim, exact in alive_pairs:
            sim_adj.setdefault(i, {})[j] = (sim, exact)
            sim_adj.setdefault(j, {})[i] = (sim, exact)
            if exact:
                _ex_union(i, j)

        # 第一步：MD5 完全相同的文件优先独立成组，避免混入低阈值相似组
        exact_comps = {}
        for x in exact_parent:
            exact_comps.setdefault(_ex_find(x), []).append(x)

        assigned = set()
        raw_groups = []  # [(idxs, anchor_idx, is_exact_group)]

        def _node_rank(i):
            it = items_meta[i]
            return (
                0 if it["kind"] == "pos" else 1,
                -(it.get("w", 0) * it.get("h", 0)),
                -it.get("size", 0),
                it["rel"],
            )

        for idxs in exact_comps.values():
            if len(idxs) < 2:
                continue
            idxs.sort(key=_node_rank)
            for i in idxs:
                assigned.add(i)
            raw_groups.append((idxs, idxs[0], True))

        # 第二步：其余相似图片使用「锚点星型聚类」——组内每张图都必须与锚点直接 >= thr，杜绝链式滚雪球
        candidates = [i for i in sim_adj if i not in assigned]
        candidates.sort(key=lambda i: (
            -max((e[0] for j, e in sim_adj[i].items() if j not in assigned), default=0.0),
            -sum(1 for j in sim_adj[i] if j not in assigned),
            _node_rank(i),
        ))
        for anchor in candidates:
            if anchor in assigned:
                continue
            nbrs = [
                (j, e[0])
                for j, e in sim_adj.get(anchor, {}).items()
                if j not in assigned and e[0] >= thr
            ]
            if not nbrs:
                continue
            nbrs.sort(key=lambda x: (-x[1], _node_rank(x[0])))
            members = [j for j, _ in nbrs]
            idxs = [anchor] + members
            for i in idxs:
                assigned.add(i)
            raw_groups.append((idxs, anchor, False))

        within_pos = []
        within_neg = []
        cross = []
        for idxs, anchor, is_exact_group in raw_groups:
            if len(idxs) < 2:
                continue
            kinds = {items_meta[i]["kind"] for i in idxs}
            # 展示时锚点排在首位，其余按相似度降序（同相似度按面积/大小降序）
            ordered = [anchor] + sorted(
                [i for i in idxs if i != anchor],
                key=lambda i: (
                    -(sim_adj.get(anchor, {}).get(i, (thr, False))[0]),
                    _node_rank(i),
                ),
            )
            direct_sims = []
            group_items = []
            for k, i in enumerate(ordered):
                it = items_meta[i]
                if k == 0:
                    sim_to_anchor = 100.0
                    is_exact = is_exact_group
                else:
                    edge = sim_adj.get(anchor, {}).get(i)
                    if is_exact_group:
                        sim_to_anchor, is_exact = 100.0, True
                    elif edge:
                        sim_to_anchor, is_exact = edge[0], bool(edge[1])
                    else:
                        sim_to_anchor, is_exact = thr, False
                    direct_sims.append(sim_to_anchor)
                group_items.append({
                    "kind": it["kind"],
                    "rel": it["rel"],
                    "name": it["name"],
                    "dir": it["dir"],
                    "size": it.get("size", 0),
                    "w": it.get("w", 0),
                    "h": it.get("h", 0),
                    "tags": it.get("tags") or [],
                    "reason": it.get("reason") or "",
                    "hard_example": bool(it.get("hard_example")),
                    "det_hard_example": bool(it.get("det_hard_example")),
                    "boxes_count": len(it.get("boxes") or []),
                    "sim": sim_to_anchor,
                    "exact": bool(is_exact),
                })
            max_sim = 100.0 if is_exact_group else (max(direct_sims) if direct_sims else thr)
            min_pair_sim = 100.0 if is_exact_group else (min(direct_sims) if direct_sims else thr)
            grp = {
                "max_sim": max_sim,
                "min_sim": min_pair_sim,
                "exact": is_exact_group,
                "count": len(group_items),
                "items": group_items,
            }
            if "pos" in kinds and "neg" in kinds:
                grp["category"] = "cross"
                cross.append(grp)
            elif "pos" in kinds:
                grp["category"] = "within_pos"
                within_pos.append(grp)
            else:
                grp["category"] = "within_neg"
                within_neg.append(grp)

        sort_key = lambda g: (0 if g["exact"] else 1, -g["max_sim"], -g["count"])
        cross.sort(key=sort_key)
        within_pos.sort(key=sort_key)
        within_neg.sort(key=sort_key)
        return {
            "ok": True,
            "status": "done",
            "min_sim": thr,
            "cross": cross,
            "within_pos": within_pos,
            "within_neg": within_neg,
            "counts": {
                "cross": len(cross),
                "within_pos": len(within_pos),
                "within_neg": len(within_neg),
                "within_total": len(within_pos) + len(within_neg),
                "ignored": len(ignored_keys),
            },
        }

    # ---------------- Batch 2：回收站与事务恢复接口 ----------------
    @app.get("/api/samples/trash")
    def samples_trash_list(include_restored: bool = False):
        return trash_store.list_txs(include_restored=include_restored)

    @app.post("/api/samples/trash/{tx_id}/restore")
    def samples_trash_restore(tx_id: str, req: RestoreReq = RestoreReq()):
        with trash_actions_lock:
            res = trash_store.restore_tx(
                tx_id=tx_id,
                conflict_policy=req.conflict_policy,
                pos_root=_root("pos"),
                neg_root=_root("neg"),
                read_pos=read_pos_manifest,
                write_pos=write_pos_manifest,
                read_neg=read_neg_manifest,
                write_neg=write_neg_manifest,
                pos_norm=pos_norm,
                both_locks=_both_locks,
                now_str=now_str,
            )
        if not res.get("ok"):
            return JSONResponse(status_code=int(res.get("status_code") or 400), content=res)
        add_log(
            "samples", "sample_restore", "info",
            f"回收站恢复：{tx_id}",
            summary=(f"策略 {res.get('policy')} · 恢复正样本 {res.get('restored_pos', 0)} · "
                     f"恢复负样本 {res.get('restored_neg', 0)} · "
                     f"重命名 {len(res.get('renamed') or [])} · 跳过 {len(res.get('skipped') or [])}"),
            stats={"恢复正样本": res.get("restored_pos", 0), "恢复负样本": res.get("restored_neg", 0)},
        )
        return res

    @app.delete("/api/samples/trash/{tx_id}")
    def samples_trash_delete(tx_id: str):
        with trash_actions_lock:
            res = trash_store.delete_tx(tx_id)
        if not res.get("ok"):
            return JSONResponse(status_code=int(res.get("status_code") or 400), content=res)
        return res

    @app.post("/api/samples/trash/purge_expired")
    def samples_trash_purge_expired():
        with trash_actions_lock:
            res = trash_store.purge_expired()
        if res.get("purged_count"):
            add_log(
                "samples", "sample_trash", "info",
                f"清理过期回收站：{res['purged_count']} 条",
                summary=f"释放 {res.get('freed_bytes', 0)} 字节",
            )
        return res

    # ---------------- Batch 4 任务中心只读适配器钩子 ----------------
    def _dup_snapshot():
        with dup_lock:
            st = dup_state["status"]
            return {
                "status": st,
                "processed": dup_state["processed"],
                "total": dup_state["total"],
                "error": dup_state["error"],
                "finished_at": dup_state["finished_at"],
                "pair_count": len(dup_state["pairs"]),
            }

    _DUP_HOOKS["snapshot"] = _dup_snapshot
    _DUP_HOOKS["restart"] = samples_dups_scan
    return samples_trash_purge_expired
