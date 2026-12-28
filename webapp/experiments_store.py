"""训练实验追溯、续训强校验与模型发布历史（Batch 3）。

设计原则：
- 每次训练启动写入不可变实验快照至 studio_output/experiments/<exp_id>.json，并追加到 index.json。
- 旧记录缺失字段统一展示为「未知」，绝不猜测或反推。
- 续训前比对 target / mode / base_model(含 SHA-256) / split_sha256 / data_fingerprint(正负清单 SHA-256) / 关键超参，
  不以样本数量相等代替一致性校验。
- 模型发布（热更新/回滚）前强制核验候选权重 SHA-256 与评估报告/实验记录一致，并做模型结构兼容性检查。
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

UNKNOWN = "未知"
UNVERIFIABLE = "未知／无法验证"


def _parse_cli_opt(extra: List[Any], flag: str) -> Optional[str]:
    if not isinstance(extra, list):
        return None
    items = [str(x) for x in extra]
    for i, tok in enumerate(items):
        if tok == flag and i + 1 < len(items):
            return items[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _to_float_or_none(val: Any) -> Optional[float]:
    if val is None or val == "" or val == UNKNOWN:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int_or_none(val: Any) -> Optional[int]:
    if val is None or val == "" or val == UNKNOWN:
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def extract_effective_hyperparams(cfg: Optional[dict]) -> Dict[str, Any]:
    """提取影响续训的有效超参（含 lr、batch、imgsz、close_mosaic、from_imagenet 等）。"""
    c = cfg if isinstance(cfg, dict) else {}
    extra = list(c.get("extra") or [])
    lr = _to_float_or_none(c.get("lr"))
    if lr is None:
        lr = _to_float_or_none(_parse_cli_opt(extra, "--lr"))
    if lr is None:
        lr = _to_float_or_none(_parse_cli_opt(extra, "--lr0"))
    batch = _to_int_or_none(c.get("batch"))
    if batch is None:
        batch = _to_int_or_none(_parse_cli_opt(extra, "--batch"))
    imgsz = _to_int_or_none(c.get("imgsz"))
    if imgsz is None:
        imgsz = _to_int_or_none(_parse_cli_opt(extra, "--imgsz"))
    min_lr = _to_float_or_none(c.get("min_lr"))
    if min_lr is None:
        min_lr = _to_float_or_none(_parse_cli_opt(extra, "--min-lr"))
    warmup = _to_int_or_none(c.get("warmup"))
    if warmup is None:
        warmup = _to_int_or_none(_parse_cli_opt(extra, "--warmup"))
    accum = _to_int_or_none(c.get("accum"))
    if accum is None:
        accum = _to_int_or_none(_parse_cli_opt(extra, "--accum"))
    cm = _to_int_or_none(c.get("close_mosaic"))
    if cm is None:
        cm = _to_int_or_none(_parse_cli_opt(extra, "--close-mosaic"))
    from_imagenet = bool(c.get("from_imagenet", False) or ("--from-imagenet" in [str(x) for x in extra]))
    return {
        "lr": lr,
        "batch": batch,
        "imgsz": imgsz,
        "min_lr": min_lr,
        "warmup": warmup,
        "accum": accum,
        "close_mosaic": cm,
        "from_imagenet": from_imagenet,
    }


def format_eval_report(ev: Optional[dict]) -> Optional[dict]:
    """规范化评估报告用于展示：旧报告缺字段时显示「未知」，绝不用当前权重反填。"""
    if not isinstance(ev, dict):
        return None
    out = dict(ev)
    if out.get("target") == "gate":
        for k in ("e2e", "e2e_ok", "e2e_det"):
            out.pop(k, None)
        if isinstance(out.get("reason"), str):
            out["reason"] = out["reason"].split("；水龙头端到端", 1)[0]
    elif out.get("target") == "det":
        out.pop("faucet", None)
        if isinstance(out.get("reason"), str):
            out["reason"] = out["reason"].split("；水龙头自检", 1)[0]
    for k in ("exp_id", "out_model", "out_sha256"):
        v = str(out.get(k) or "").strip()
        if not v:
            out[k] = UNKNOWN
    return out
_HASH_CACHE: Dict[str, Tuple[int, int, str]] = {}
_HASH_CACHE_LOCK = threading.Lock()


def file_sha256(path: Path) -> str:
    """计算文件 SHA-256，按 (size, mtime_ns) 缓存，文件变更自动失效。"""
    p = Path(path)
    if not p.is_file():
        return ""
    try:
        st = p.stat()
    except OSError:
        return ""
    key = str(p.resolve())
    with _HASH_CACHE_LOCK:
        hit = _HASH_CACHE.get(key)
        if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
            return hit[2]
    h = hashlib.sha256()
    try:
        with open(p, "rb") as f:
            while True:
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                h.update(buf)
    except OSError:
        return ""
    digest = h.hexdigest()
    with _HASH_CACHE_LOCK:
        if len(_HASH_CACHE) > 2048:
            _HASH_CACHE.clear()
        _HASH_CACHE[key] = (st.st_size, st.st_mtime_ns, digest)
    return digest


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def _read_json_safe(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _matches_legacy_json_hash(expected: str, obj: Any) -> bool:
    """用当前库内容重建旧导出格式，兼容已有实验的取指纹方式。"""
    if not isinstance(obj, dict):
        return False
    raw = json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8")
    return expected in (
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest(),
    )


def compute_data_fingerprint(pos_manifest: Path, neg_manifest: Path, db=None) -> Dict[str, Any]:
    """计算正负清单内容 SHA-256、样本数与框总数（优先直读 SQLite，严格只读）。"""
    def _one(p: Path, kind: str):
        raw = None
        sha = ""
        if db is not None:
            root = p.parent if p.suffix.lower() == ".json" else p
            try:
                loaded = db.load_samples(root, kind)
                if isinstance(loaded, dict):
                    raw = loaded
                    ordered = {k: loaded[k] for k in sorted(loaded.keys(), key=str.lower)}
                    sha = _canonical_sha256(ordered)
            except Exception:
                raw = None
        if raw is None:
            if not p.is_file():
                return {"sha256": "", "count": 0, "boxes": 0}
            sha = file_sha256(p)
            raw = _read_json_safe(p)
        if not isinstance(raw, dict):
            return {"sha256": sha, "count": 0, "boxes": 0}
        boxes = 0
        for v in raw.values():
            if isinstance(v, dict) and isinstance(v.get("boxes"), list):
                boxes += len(v["boxes"])
        return {"sha256": sha, "count": len(raw), "boxes": boxes}

    pos = _one(Path(pos_manifest), "pos")
    neg = _one(Path(neg_manifest), "neg")
    combined = hashlib.sha256(f"{pos['sha256']}|{neg['sha256']}".encode("utf-8")).hexdigest()[:16] if (pos["sha256"] or neg["sha256"]) else ""
    return {
        "fingerprint": combined or UNKNOWN,
        "pos_sha256": pos["sha256"] or UNKNOWN,
        "neg_sha256": neg["sha256"] or UNKNOWN,
        "pos_count": pos["count"],
        "neg_count": neg["count"],
        "pos_boxes": pos["boxes"],
        "neg_boxes": neg["boxes"],
    }


def compute_split_fingerprint(split_file: Path, db=None) -> Dict[str, Any]:
    p = Path(split_file)
    raw = None
    sha = ""
    if db is not None:
        try:
            loaded = db.load_val_split(p)
            if isinstance(loaded, dict):
                raw = loaded
                sha = _canonical_sha256(loaded)
        except Exception:
            raw = None
    if raw is None:
        if not p.is_file():
            return {"version": UNKNOWN, "sha256": UNKNOWN, "pos_val": 0, "neg_val": 0}
        raw = _read_json_safe(p) or {}
        sha = file_sha256(p)
    if not isinstance(raw, dict):
        raw = {}
    ver = raw.get("version")
    return {
        "version": f"v{ver}" if ver is not None else UNKNOWN,
        "sha256": sha or UNKNOWN,
        "pos_val": len(raw.get("pos_val") or []),
        "neg_val": len(raw.get("neg_val") or []),
    }


def _git_head_from_files(dot_git: Path) -> str:
    git_dir = dot_git
    if dot_git.is_file():
        pointer = dot_git.read_text(encoding="utf-8").strip()
        if not pointer.startswith("gitdir: "):
            return UNKNOWN
        git_dir = dot_git.parent / pointer.removeprefix("gitdir: ")
    head = (git_dir / "HEAD").read_text(encoding="ascii").strip()
    if head.startswith("ref: "):
        ref = head.removeprefix("ref: ")
        if not ref.startswith("refs/") or ".." in Path(ref).parts or "\\" in ref or ":" in ref:
            return UNKNOWN
        common_file = git_dir / "commondir"
        common_dir = git_dir / common_file.read_text(encoding="utf-8").strip() if common_file.is_file() else git_dir
        head = ""
        for folder in dict.fromkeys((git_dir, common_dir)):
            loose_ref = folder / ref
            if loose_ref.is_file():
                head = loose_ref.read_text(encoding="ascii").strip()
                break
            packed_refs = folder / "packed-refs"
            if packed_refs.is_file():
                for row in packed_refs.read_text(encoding="utf-8").splitlines():
                    if not row or row.startswith(("#", "^")):
                        continue
                    oid, _, packed_ref = row.partition(" ")
                    if packed_ref == ref:
                        head = oid
                        break
                if head:
                    break
    if len(head) in (40, 64) and all(c in "0123456789abcdef" for c in head):
        return head[:12]
    return UNKNOWN


def detect_code_version(root_dir: Path) -> Dict[str, Any]:
    """记录训练起点的提交号，Git 命令不可用时读取本地引用。"""
    r = Path(root_dir)
    dot_git = r / ".git"
    if not dot_git.exists():
        return {"commit": UNKNOWN, "dirty": None}
    commit = UNKNOWN
    try:
        c = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(r), capture_output=True, text=True, timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if c.returncode == 0 and c.stdout.strip():
            commit = c.stdout.strip()
            s = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(r), capture_output=True, text=True, timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            dirty = bool(s.stdout.strip()) if s.returncode == 0 else None
            return {"commit": commit, "dirty": dirty}
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        pass
    if commit == UNKNOWN:
        try:
            commit = _git_head_from_files(dot_git)
        except (OSError, UnicodeError, ValueError):
            pass
    return {"commit": commit, "dirty": None}


def check_model_compatibility(target: str, model_path: Path) -> Tuple[bool, str]:
    """发布前模型兼容性校验（文件完整性、架构与属性头维度）。"""
    p = Path(model_path)
    if not p.is_file():
        return False, f"权重文件不存在：{p.name}"
    try:
        sz = p.stat().st_size
    except OSError as e:
        return False, f"无法读取权重文件：{e}"
    if sz <= 0:
        return False, f"权重文件为空（0 字节）：{p.name}"

    # 轻量检查：若是 JSON 元数据测试桩或 PyTorch 权重，进行结构校验
    try:
        with p.open("rb") as f:
            head = f.read(4)
    except OSError as e:
        return False, f"读取权重头部失败：{e}"

    if head.startswith(b"{"):
        meta = _read_json_safe(p)
        if isinstance(meta, dict):
            m_target = meta.get("target")
            if m_target and m_target != target:
                return False, f"模型目标不兼容：期望 {target}，实际 {m_target}"
            if target == "attr" and "attr_dims" in meta:
                expected_dims = {"h": 4, "t": 2, "b": 3, "fish": 2, "g": 2}
                if meta["attr_dims"] != expected_dims:
                    return False, f"属性类别维度不兼容：期望 {expected_dims}，实际 {meta['attr_dims']}"
            return True, "ok"

    # 若环境安装了 torch，尝试轻量加载元信息校验（不构造推理图）
    try:
        import torch  # type: ignore
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            if target == "attr":
                sd = ckpt.get("model") or ckpt.get("state_dict") or ckpt
                if isinstance(sd, dict):
                    # 检查属性多头常见输出层维度（存在时才强校验）
                    dim_checks = {
                        "head_h.weight": 4, "h_head.weight": 4,
                        "head_t.weight": 2, "t_head.weight": 2,
                        "head_b.weight": 3, "b_head.weight": 3,
                        "head_fish.weight": 2, "fish_head.weight": 2,
                        # 木履是二分类，推理模型使用单个 logit 再取 sigmoid。
                        "head_g.weight": 1, "g_head.weight": 1,
                    }
                    for k, exp_out in dim_checks.items():
                        if k in sd and hasattr(sd[k], "shape") and len(sd[k].shape) >= 1:
                            if int(sd[k].shape[0]) != exp_out:
                                return False, f"属性头 {k} 维度不兼容：期望 {exp_out}，实际 {int(sd[k].shape[0])}"
            elif target == "det":
                if not any(k in ckpt for k in ("model", "ema", "train_args")):
                    return False, "检测器权重缺少 YOLO checkpoint 必需字段（model/ema）"
            elif target == "gate":
                if not any(k in ckpt for k in ("model", "state_dict", "arch")) and not any(
                    isinstance(v, object) and hasattr(v, "shape") for v in ckpt.values()
                ):
                    return False, "门控权重结构不兼容"
    except ImportError:
        pass
    except Exception as e:
        return False, f"权重文件损坏或无法解析：{e}"
    return True, "ok"


from state_db import StateDB, norm_path_key


class ExperimentsStore:
    def __init__(self, pool_dir: Path, db: Optional[StateDB] = None):
        self.pool = Path(pool_dir)
        self.pool_key = norm_path_key(self.pool)
        self.exp_dir = self.pool / "experiments"
        self.index_file = self.exp_dir / "index.json"
        self.releases_file = self.pool / "models" / "release_history.json"
        self._lock = threading.Lock()
        self._owns_db = db is None
        self.db = db if db is not None else StateDB(self.pool / "experiments.db")
        self.db.migrate_experiments_dir(self.pool)
        self.db.migrate_releases_json(self.pool)

    def create_experiment(
        self,
        target: str,
        mode: str,
        cfg: dict,
        pos_manifest: Path,
        neg_manifest: Path,
        split_file: Path,
        models_dir: Path,
        root_dir: Path,
        log_name: str,
    ) -> dict:
        now_ts = time.time()
        dt = datetime.fromtimestamp(now_ts)
        exp_id = f"exp_{dt.strftime('%Y%m%d_%H%M%S')}_{target}_{mode}_{uuid.uuid4().hex[:6]}"
        base_name = str(cfg.get("base") or "")
        base_path = Path(models_dir) / base_name if base_name else None
        base_info = {
            "name": base_name or UNKNOWN,
            "size": base_path.stat().st_size if (base_path and base_path.is_file()) else 0,
            "sha256": file_sha256(base_path) if (base_path and base_path.is_file()) else UNKNOWN,
        }
        data_db = None if self._owns_db else self.db
        data_fp = compute_data_fingerprint(pos_manifest, neg_manifest, db=data_db)
        split_fp = compute_split_fingerprint(split_file, db=data_db)
        code_ver = detect_code_version(root_dir)
        rec = {
            "exp_id": exp_id,
            "created_ts": now_ts,
            "created_at": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": "",
            "status": "running",
            "error": "",
            "target": target,
            "mode": mode,
            "label": str(cfg.get("label") or f"{target}/{mode}"),
            "log_name": log_name or UNKNOWN,
            "data_fingerprint": data_fp,
            "split_version": split_fp["version"],
            "split_sha256": split_fp["sha256"],
            "split_counts": {"pos_val": split_fp["pos_val"], "neg_val": split_fp["neg_val"]},
            "base_model": base_info,
            "code_version": code_ver,
            "params": {
                "epochs": int(cfg.get("epochs") or 0),
                "close_mosaic": int(cfg.get("close_mosaic") or 0),
                "close_mosaic_pct": float(cfg.get("close_mosaic_pct") or 0.0),
                "workers": int(cfg.get("workers") or 0),
                "resume": bool(cfg.get("resume", False)),
                "out": str(cfg.get("out") or ""),
                "compare": str(cfg.get("compare") or ""),
                "extra": list(cfg.get("extra") or []),
                **extract_effective_hyperparams(cfg),
            },
            "eval_report": None,
            "candidate_model": None,
        }
        with self._lock:
            self.db.upsert_experiment(self.pool_key, rec)
        return rec

    def _summary_row(self, rec: dict) -> dict:
        cand = rec.get("candidate_model") or {}
        dfp = rec.get("data_fingerprint") or {}
        base = rec.get("base_model") or {}
        cv = rec.get("code_version") or {}
        ev = rec.get("eval_report")
        passed = None
        if isinstance(ev, dict):
            validated = ev.get("validated")
            legacy_passed = ev.get("passed")
            if isinstance(validated, bool):
                passed = validated
            elif isinstance(legacy_passed, bool):
                passed = legacy_passed
        return {
            "exp_id": rec.get("exp_id") or UNKNOWN,
            "created_ts": float(rec.get("created_ts") or 0),
            "created_at": rec.get("created_at") or UNKNOWN,
            "finished_at": rec.get("finished_at") or "",
            "status": rec.get("status") or UNKNOWN,
            "target": rec.get("target") or UNKNOWN,
            "mode": rec.get("mode") or UNKNOWN,
            "label": rec.get("label") or UNKNOWN,
            "data_fingerprint": dfp.get("fingerprint") or UNKNOWN,
            "split_version": rec.get("split_version") or UNKNOWN,
            "split_sha256": (rec.get("split_sha256") or UNKNOWN)[:12] if rec.get("split_sha256") not in (None, "", UNKNOWN) else UNKNOWN,
            "base_model": base.get("name") or UNKNOWN,
            "code_commit": cv.get("commit") or UNKNOWN,
            "candidate_name": cand.get("name") or UNKNOWN,
            "candidate_sha256": (cand.get("sha256") or UNKNOWN)[:12] if cand.get("sha256") not in (None, "", UNKNOWN) else UNKNOWN,
            "passed": passed,
            "log_name": rec.get("log_name") or UNKNOWN,
        }

    def finalize_experiment(
        self,
        exp_id: str,
        status: str,
        error: str,
        eval_data: Optional[dict],
        out_path: Optional[Path],
        eval_json_path: Optional[Path] = None,
    ) -> Optional[dict]:
        if not exp_id:
            return None
        rec = self.db.get_experiment(self.pool_key, exp_id)
        if not isinstance(rec, dict):
            rec = _read_json_safe(self.exp_dir / f"{exp_id}.json")
        if not isinstance(rec, dict):
            return None
        now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cand_info = None
        if out_path and Path(out_path).is_file():
            op = Path(out_path)
            st = op.stat()
            cand_info = {
                "name": op.name,
                "size": st.st_size,
                "mtime": st.st_mtime,
                "sha256": file_sha256(op) or UNKNOWN,
            }
        # 将 exp_id 和 out_sha256 严格绑定回评估报告（仅当报告与实验目标候选文件名一致）
        ev_bound = dict(eval_data) if isinstance(eval_data, dict) else None
        exp_out_name = Path(str((rec.get("params") or {}).get("out") or "")).name
        if ev_bound is not None and cand_info is not None:
            ev_names = [
                Path(str(ev_bound.get(k) or "")).name
                for k in ("out_model", "target_out", "weights", "out")
                if str(ev_bound.get(k) or "").strip() and str(ev_bound.get(k) or "").strip() != UNKNOWN
            ]
            name_ok = (not exp_out_name or exp_out_name == cand_info["name"]) and (
                not ev_names or all(n == cand_info["name"] for n in ev_names)
            )
            if name_ok:
                ev_bound["exp_id"] = exp_id
                ev_bound["out_model"] = cand_info["name"]
                ev_bound["out_sha256"] = cand_info["sha256"]
                if eval_json_path and Path(eval_json_path).is_file():
                    try:
                        _atomic_write_json(Path(eval_json_path), ev_bound)
                    except Exception:
                        pass

        rec["status"] = status
        rec["error"] = error or ""
        rec["finished_at"] = now_s
        rec["eval_report"] = ev_bound
        rec["candidate_model"] = cand_info
        with self._lock:
            self.db.upsert_experiment(self.pool_key, rec)
        return rec

    def normalize_record(self, rec: Optional[dict]) -> dict:
        """统一规范化实验记录：旧记录缺失字段显式填充「未知」，绝不猜测。"""
        r = dict(rec or {})
        dfp = r.get("data_fingerprint") if isinstance(r.get("data_fingerprint"), dict) else {}
        base = r.get("base_model") if isinstance(r.get("base_model"), dict) else {}
        cv = r.get("code_version") if isinstance(r.get("code_version"), dict) else {}
        cand = r.get("candidate_model") if isinstance(r.get("candidate_model"), dict) else {}
        return {
            "exp_id": r.get("exp_id") or UNKNOWN,
            "created_at": r.get("created_at") or UNKNOWN,
            "finished_at": r.get("finished_at") or "",
            "status": r.get("status") or UNKNOWN,
            "error": r.get("error") or "",
            "target": r.get("target") or UNKNOWN,
            "mode": r.get("mode") or UNKNOWN,
            "label": r.get("label") or UNKNOWN,
            "log_name": r.get("log_name") or UNKNOWN,
            "data_fingerprint": {
                "fingerprint": dfp.get("fingerprint") or UNKNOWN,
                "pos_sha256": dfp.get("pos_sha256") or UNKNOWN,
                "neg_sha256": dfp.get("neg_sha256") or UNKNOWN,
                "pos_count": dfp.get("pos_count") if "pos_count" in dfp else UNKNOWN,
                "neg_count": dfp.get("neg_count") if "neg_count" in dfp else UNKNOWN,
                "pos_boxes": dfp.get("pos_boxes") if "pos_boxes" in dfp else UNKNOWN,
                "neg_boxes": dfp.get("neg_boxes") if "neg_boxes" in dfp else UNKNOWN,
            },
            "split_version": r.get("split_version") or UNKNOWN,
            "split_sha256": r.get("split_sha256") or UNKNOWN,
            "base_model": {
                "name": base.get("name") or UNKNOWN,
                "size": base.get("size") if "size" in base else UNKNOWN,
                "sha256": base.get("sha256") or UNKNOWN,
            },
            "code_version": {
                "commit": cv.get("commit") or UNKNOWN,
                "dirty": cv.get("dirty") if "dirty" in cv else None,
            },
            "params": r.get("params") if isinstance(r.get("params"), dict) else {},
            "eval_report": r.get("eval_report"),
            "candidate_model": {
                "name": cand.get("name") or UNKNOWN,
                "size": cand.get("size") if "size" in cand else UNKNOWN,
                "sha256": cand.get("sha256") or UNKNOWN,
            } if cand else None,
        }

    def list_experiments(self, target: str = "", limit: int = 50) -> List[dict]:
        with self._lock:
            recs = self.db.list_experiments(self.pool_key, target=target, limit=limit)
        return [self._summary_row(r) for r in recs]

    def get_experiment(self, exp_id: str) -> Optional[dict]:
        eid = str(exp_id or "").strip()
        if not eid or "/" in eid or "\\" in eid or ".." in eid:
            return None
        raw = self.db.get_experiment(self.pool_key, eid)
        if not isinstance(raw, dict):
            raw = _read_json_safe(self.exp_dir / f"{eid}.json")
        if not isinstance(raw, dict):
            return None
        return self.normalize_record(raw)

    def latest_experiment_for(self, target: str, mode: str) -> Optional[dict]:
        rows = self.list_experiments(target=target, limit=50)
        for r in rows:
            if r.get("mode") == mode:
                return self.get_experiment(r["exp_id"])
        return None

    def check_resume_compatibility(
        self,
        target: str,
        mode: str,
        rinfo: Optional[dict],
        current_cfg: dict,
        pos_manifest: Path,
        neg_manifest: Path,
        split_file: Path,
        models_dir: Path,
    ) -> Dict[str, Any]:
        """续训强校验：必须显式绑定断点所属实验，绝不用最近一次实验替代。"""
        if not (rinfo and rinfo.get("available")):
            return {
                "ok": True,
                "compatible": False,
                "verified": False,
                "blocking": True,
                "exp_id": UNVERIFIABLE,
                "status_label": "断点不存在",
                "diffs": [{"field": "checkpoint", "label": "断点文件", "expected": "存在", "actual": "不存在", "severity": "error"}],
                "message": "未找到可用的断点检查点",
            }
        bound_exp_id = str(rinfo.get("exp_id") or "").strip()
        if not bound_exp_id or bound_exp_id in (UNKNOWN, UNVERIFIABLE):
            return {
                "ok": True,
                "compatible": False,
                "verified": False,
                "blocking": True,
                "exp_id": UNVERIFIABLE,
                "status_label": UNVERIFIABLE,
                "diffs": [{
                    "field": "experiment",
                    "label": "断点来源实验",
                    "expected": "明确绑定的已存在实验记录",
                    "actual": UNVERIFIABLE,
                    "severity": "error",
                }],
                "message": f"断点未绑定来源实验（{UNVERIFIABLE}），无法验证数据、切分与超参一致性，已阻断续训",
            }

        exp = self.get_experiment(bound_exp_id)
        if exp is None:
            return {
                "ok": True,
                "compatible": False,
                "verified": False,
                "blocking": True,
                "exp_id": UNVERIFIABLE,
                "status_label": UNVERIFIABLE,
                "diffs": [{
                    "field": "experiment",
                    "label": "断点来源实验",
                    "expected": f"存在实验记录 {bound_exp_id}",
                    "actual": UNVERIFIABLE,
                    "severity": "error",
                }],
                "message": f"断点绑定的实验记录 {bound_exp_id} 不存在（{UNVERIFIABLE}），已阻断续训",
            }

        diffs: List[Dict[str, Any]] = []
        if exp["target"] != target:
            diffs.append({"field": "target", "label": "训练目标", "expected": exp["target"], "actual": target, "severity": "error"})
        if exp["mode"] != mode:
            diffs.append({"field": "mode", "label": "训练模式", "expected": exp["mode"], "actual": mode, "severity": "error"})

        # 底座权重校验（名称 + SHA-256）
        cur_base = str(current_cfg.get("base") or "")
        cur_base_path = Path(models_dir) / cur_base if cur_base else None
        cur_base_sha = file_sha256(cur_base_path) if (cur_base_path and cur_base_path.is_file()) else UNKNOWN
        exp_base_name = exp["base_model"]["name"]
        exp_base_sha = exp["base_model"]["sha256"]
        if exp_base_name != UNKNOWN and cur_base and exp_base_name != cur_base:
            diffs.append({"field": "base_model", "label": "底座权重名称", "expected": exp_base_name, "actual": cur_base, "severity": "error"})
        elif exp_base_sha != UNKNOWN and cur_base_sha != UNKNOWN and exp_base_sha != cur_base_sha:
            diffs.append({"field": "base_sha256", "label": "底座权重 SHA-256", "expected": exp_base_sha[:12], "actual": cur_base_sha[:12], "severity": "error"})

        # 验证集切分校验
        data_db = None if self._owns_db else self.db
        cur_split = compute_split_fingerprint(split_file, db=data_db)
        if (exp["split_sha256"] != UNKNOWN and cur_split["sha256"] != UNKNOWN
                and exp["split_sha256"] != cur_split["sha256"]
                and not (data_db is not None and _matches_legacy_json_hash(
                    exp["split_sha256"], data_db.load_val_split(split_file)))):
            diffs.append({
                "field": "split_sha256",
                "label": "验证集切分（SQLite val_splits）",
                "expected": f"{exp['split_version']} ({exp['split_sha256'][:12]})",
                "actual": f"{cur_split['version']} ({cur_split['sha256'][:12]})",
                "severity": "error",
            })

        # 正负样本清单指纹校验（不仅比数量，直接比内容 SHA-256）
        cur_data = compute_data_fingerprint(pos_manifest, neg_manifest, db=data_db)
        exp_dfp = exp["data_fingerprint"]
        for kind, manifest, label in (
            ("pos", pos_manifest, "正样本清单内容指纹"),
            ("neg", neg_manifest, "负样本清单内容指纹"),
        ):
            expected = exp_dfp[f"{kind}_sha256"]
            actual = cur_data[f"{kind}_sha256"]
            if expected == UNKNOWN or actual == UNKNOWN or expected == actual:
                continue
            if data_db is not None:
                manifest_path = Path(manifest)
                root = manifest_path.parent if manifest_path.suffix.lower() == ".json" else manifest_path
                samples = data_db.load_samples(root, kind)
                ordered = dict(sorted(samples.items(), key=lambda item: item[0].lower()))
                if _matches_legacy_json_hash(expected, ordered):
                    continue
            diffs.append({
                "field": f"{kind}_manifest",
                "label": label,
                "expected": f"{expected[:12]} ({exp_dfp[f'{kind}_count']}条)",
                "actual": f"{actual[:12]} ({cur_data[f'{kind}_count']}条)",
                "severity": "error",
            })

        # 影响续训的有效超参校验（覆盖学习率 lr、batch、imgsz、from_imagenet、close_mosaic 等）
        exp_params = exp.get("params") or {}
        exp_hp = extract_effective_hyperparams(exp_params)
        cur_hp = extract_effective_hyperparams(current_cfg)

        if exp_hp["lr"] is not None and cur_hp["lr"] is not None:
            if abs(exp_hp["lr"] - cur_hp["lr"]) > 1e-12:
                diffs.append({
                    "field": "lr",
                    "label": "学习率 (lr)",
                    "expected": f"{exp_hp['lr']:g}",
                    "actual": f"{cur_hp['lr']:g}",
                    "severity": "error",
                })
        elif exp_hp["lr"] != cur_hp["lr"]:
            diffs.append({
                "field": "lr",
                "label": "学习率 (lr)",
                "expected": str(exp_hp["lr"] if exp_hp["lr"] is not None else UNKNOWN),
                "actual": str(cur_hp["lr"] if cur_hp["lr"] is not None else UNKNOWN),
                "severity": "error",
            })

        for k, lbl in (("batch", "批大小 (batch)"), ("imgsz", "输入尺寸 (imgsz)")):
            if exp_hp[k] is not None and cur_hp[k] is not None and exp_hp[k] != cur_hp[k]:
                diffs.append({
                    "field": k,
                    "label": lbl,
                    "expected": str(exp_hp[k]),
                    "actual": str(cur_hp[k]),
                    "severity": "error",
                })
        if bool(exp_hp["from_imagenet"]) != bool(cur_hp["from_imagenet"]):
            diffs.append({
                "field": "from_imagenet",
                "label": "ImageNet 预训练初始化",
                "expected": str(bool(exp_hp["from_imagenet"])),
                "actual": str(bool(cur_hp["from_imagenet"])),
                "severity": "error",
            })
        if target == "det" and exp_hp["close_mosaic"] is not None and cur_hp["close_mosaic"] is not None:
            if int(exp_hp["close_mosaic"]) != int(cur_hp["close_mosaic"]):
                diffs.append({
                    "field": "close_mosaic",
                    "label": "退火轮次 (close_mosaic)",
                    "expected": str(exp_hp["close_mosaic"]),
                    "actual": str(cur_hp["close_mosaic"]),
                    "severity": "error",
                })
        if exp_params.get("epochs") and current_cfg.get("epochs") and int(exp_params["epochs"]) != int(current_cfg["epochs"]):
            diffs.append({"field": "epochs", "label": "总轮次", "expected": str(exp_params["epochs"]), "actual": str(current_cfg["epochs"]), "severity": "warn"})

        has_error = any(d["severity"] == "error" for d in diffs)
        msg = (
            f"检测到 {len(diffs)} 项不一致，已阻断续训以防数据/切分/超参污染"
            if has_error
            else ("续训指纹与有效超参完全一致" if not diffs else f"检测到 {len(diffs)} 项参数提示")
        )
        return {
            "ok": True,
            "compatible": not has_error,
            "verified": not has_error,
            "blocking": has_error,
            "exp_id": exp["exp_id"],
            "status_label": "校验通过" if not has_error else "校验未通过",
            "diffs": diffs,
            "message": msg,
        }

    def verify_candidate_for_release(
        self,
        target: str,
        out_path: Path,
        eval_data: Optional[dict],
    ) -> Tuple[bool, str, str]:
        """发布前严格校验：已存在实验记录 + 该实验评估报告 + 候选文件名 + 磁盘 SHA-256 + 兼容性全一致。"""
        op = Path(out_path)
        if not op.is_file():
            return False, f"候选权重不存在：{op.name}", ""
        actual_sha = file_sha256(op)
        if not actual_sha or actual_sha == UNKNOWN:
            return False, f"无法计算候选权重 SHA-256：{op.name}", ""

        if not isinstance(eval_data, dict) or not eval_data.get("validated"):
            return False, "评估报告缺失或未通过验证，禁止发布", actual_sha

        ev = eval_data
        exp_id = str(ev.get("exp_id") or "").strip()
        if not exp_id or exp_id in (UNKNOWN, UNVERIFIABLE):
            return False, "评估报告缺少有效的实验 ID（exp_id），禁止发布", actual_sha

        ev_sha = str(ev.get("out_sha256") or "").strip()
        if not ev_sha or ev_sha in (UNKNOWN, UNVERIFIABLE):
            return False, "评估报告缺少有效的候选权重哈希（out_sha256），禁止发布", actual_sha

        exp = self.get_experiment(exp_id)
        if exp is None:
            return False, f"评估报告绑定的实验记录不存在：{exp_id}，禁止发布", actual_sha

        if exp.get("target") != target:
            return False, f"实验目标不匹配（实验为 {exp.get('target')}，当前发布目标为 {target}），禁止发布", actual_sha

        exp_eval = exp.get("eval_report")
        if not isinstance(exp_eval, dict) or not exp_eval.get("validated"):
            return False, f"实验 {exp_id} 缺少有效的已验证评估报告，禁止发布", actual_sha

        # 核对候选文件名一致性（评估报告 / 实验配置 out / 实验 candidate_model / 实验评估报告 / 磁盘文件）
        out_name = op.name
        ev_names = [
            Path(str(ev.get(k) or "")).name
            for k in ("out_model", "target_out", "weights", "out")
            if str(ev.get(k) or "").strip() and str(ev.get(k) or "").strip() != UNKNOWN
        ]
        if not ev_names:
            return False, "评估报告缺少候选权重文件名绑定，禁止发布", actual_sha
        if any(n != out_name for n in ev_names):
            return False, f"评估报告指向的候选文件名（{ev_names[0]}）与待发布文件（{out_name}）不一致，禁止发布", actual_sha

        exp_out_cfg = str((exp.get("params") or {}).get("out") or "").strip()
        if exp_out_cfg and exp_out_cfg != UNKNOWN and Path(exp_out_cfg).name != out_name:
            return False, f"实验记录输出文件名（{Path(exp_out_cfg).name}）与待发布文件（{out_name}）不一致，禁止发布", actual_sha

        cand = exp.get("candidate_model") if isinstance(exp.get("candidate_model"), dict) else {}
        cand_name = str(cand.get("name") or "").strip()
        if not cand_name or cand_name == UNKNOWN or Path(cand_name).name != out_name:
            return False, f"实验记录候选权重文件名（{cand_name or UNKNOWN}）与待发布文件（{out_name}）不一致，禁止发布", actual_sha

        exp_eval_names = [
            Path(str(exp_eval.get(k) or "")).name
            for k in ("out_model", "target_out", "weights", "out")
            if str(exp_eval.get(k) or "").strip() and str(exp_eval.get(k) or "").strip() != UNKNOWN
        ]
        if any(n != out_name for n in exp_eval_names):
            return False, f"实验评估报告指向的候选文件名与待发布文件（{out_name}）不一致，禁止发布", actual_sha

        # 核对 SHA-256 三方一致：评估报告 == 实验记录 == 磁盘实际文件
        cand_sha = str(cand.get("sha256") or "").strip()
        if not cand_sha or cand_sha in (UNKNOWN, UNVERIFIABLE):
            return False, f"实验 {exp_id} 缺少候选权重 SHA-256 记录，禁止发布", actual_sha
        exp_eval_sha = str(exp_eval.get("out_sha256") or "").strip()
        if exp_eval_sha and exp_eval_sha not in (UNKNOWN, UNVERIFIABLE) and exp_eval_sha != ev_sha:
            return False, f"评估报告哈希（{ev_sha[:12]}）与实验评估报告哈希（{exp_eval_sha[:12]}）不一致，禁止发布", actual_sha
        if ev_sha != cand_sha:
            return False, f"评估报告哈希（{ev_sha[:12]}）与实验记录候选哈希（{cand_sha[:12]}）不一致，禁止发布", actual_sha
        if actual_sha != ev_sha:
            return (
                False,
                f"候选权重 SHA-256 与评估报告不匹配（期望 {ev_sha[:12]}，磁盘实际 {actual_sha[:12]}），禁止发布",
                actual_sha,
            )

        compat_ok, compat_err = check_model_compatibility(target, op)
        if not compat_ok:
            return False, f"模型兼容性校验未通过：{compat_err}", actual_sha
        return True, "", actual_sha

    def list_releases(self) -> List[dict]:
        with self._lock:
            return self.db.list_releases(self.pool_key)

    def record_release(
        self,
        target: str,
        prev_model: str,
        new_model: str,
        new_sha256: str,
        exp_id: str = "",
        action: str = "hot_update",
        note: str = "",
    ) -> dict:
        now_ts = time.time()
        dt = datetime.fromtimestamp(now_ts)
        rel_id = f"rel_{dt.strftime('%Y%m%d_%H%M%S')}_{target}_{uuid.uuid4().hex[:5]}"
        entry = {
            "release_id": rel_id,
            "ts": now_ts,
            "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "target": target,
            "action": action,
            "prev_model": prev_model or UNKNOWN,
            "new_model": new_model or UNKNOWN,
            "new_sha256": new_sha256 or UNKNOWN,
            "exp_id": exp_id or UNKNOWN,
            "note": note or "",
        }
        with self._lock:
            self.db.insert_release(self.pool_key, entry)
        return entry

    def get_release(self, release_id: str) -> Optional[dict]:
        with self._lock:
            return self.db.get_release(self.pool_key, release_id)
