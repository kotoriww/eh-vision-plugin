"""Web 工作目录中可重建文件的原子写入与清理。"""

import os
import re
import shutil
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path

DAY = 86400
GIB = 1024 ** 3
_CACHE_IO_LOCK = threading.Lock()


def atomic_cache_write(path, write):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(tmp)
        tmp.replace(path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def mark_cache_used(path):
    """更新近期用过的缓存，节流写盘并与淘汰同步。"""
    with _CACHE_IO_LOCK:
        try:
            now = time.time()
            if now - path.stat().st_mtime > 600:
                os.utime(path, (now, now))
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return path.is_file()


def _owned_directory(root):
    return (root.is_dir() and not root.is_symlink() and not root.is_junction()
            and root.resolve() == root)


def _tree_bytes(root):
    total = 0
    stack = [root]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                if entry.is_symlink() or entry.is_junction():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
    return total


def prune_cache(root: Path, pattern: str, *, max_age: float, max_bytes=None,
                protected=(), directories=False, markers=(), now=None):
    """仅处理指定根目录下符合程序命名的直属缓存。容量清理优先淘汰最旧项。"""
    if not _owned_directory(root):
        return 0, 0
    now = time.time() if now is None else now
    protected = set(protected)
    candidates = []
    with os.scandir(root) as entries:
        for entry in entries:
            if not re.fullmatch(pattern, entry.name, re.I):
                continue
            path = Path(entry.path)
            if path in protected or entry.is_symlink() or entry.is_junction():
                continue
            try:
                if directories and entry.is_dir(follow_symlinks=False):
                    if markers and not any((path / name).is_file() for name in markers):
                        continue
                    # Windows directory entries can carry an older write time than Path.stat().
                    st = path.stat(follow_symlinks=False)
                    if max_age > 0 and max_bytes is None and now - st.st_mtime < max_age:
                        continue
                    size = _tree_bytes(path)
                elif not directories and entry.is_file(follow_symlinks=False):
                    st = entry.stat(follow_symlinks=False)
                    size = st.st_size
                else:
                    continue
            except OSError:
                continue
            candidates.append((st.st_mtime, st.st_mtime_ns, size, path))

    total = sum(row[2] for row in candidates)
    removed = freed = 0
    for modified, modified_ns, size, path in sorted(candidates):
        age = now - modified
        over_limit = max_bytes is not None and total > max_bytes and age >= 900
        if max_age > 0 and age < max_age and not over_limit:
            continue
        # 目录由调用方的工作区/事务锁保护，长时间删除不阻塞缩略图读写。
        with nullcontext() if directories else _CACHE_IO_LOCK:
            try:
                if (path.parent != root or path.is_symlink() or path.is_junction()
                        or path.resolve() != path or path.stat().st_mtime_ns != modified_ns):
                    continue
                if directories:
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except OSError:
                continue
        removed += 1
        freed += size
        total -= size
    return removed, freed


def prune_compression_temps(root: Path):
    """清理原地压缩中断时留下的专用临时文件。"""
    if not _owned_directory(root):
        return 0, 0
    removed = freed = 0
    for path, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if not os.path.islink(Path(path, name))
                   and not os.path.isjunction(Path(path, name))]
        pattern = r"\.~cmp_[0-9a-f]{8}\.(?:jpg|tmp)"
        if any(re.fullmatch(pattern, name, re.I) for name in files):
            count, size = prune_cache(Path(path), pattern, max_age=DAY)
            removed += count
            freed += size
    return removed, freed
