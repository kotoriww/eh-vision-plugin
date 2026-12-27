# -*- coding: utf-8 -*-
"""预览或删除项目内已知的测试和调试目录。"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMP_DIRS = (
    ROOT / ".screenshots",
    ROOT / "webapp" / "work" / "test_pos",
    ROOT / "webapp" / "work" / "test_neg",
)


def _is_owned_temp_dir(path: Path) -> bool:
    return (path.is_dir() and not path.is_symlink() and not path.is_junction()
            and path.is_relative_to(ROOT) and path.resolve() == path)


def _path_size(path: Path) -> int:
    total = 0
    for parent, dirs, files in os.walk(path):
        folder = Path(parent)
        dirs[:] = [name for name in dirs
                   if not (folder / name).is_symlink() and not (folder / name).is_junction()]
        for name in files:
            file = folder / name
            if not file.is_symlink():
                try:
                    total += file.stat().st_size
                except OSError:
                    pass
    return total


def main():
    ap = argparse.ArgumentParser(description="清理已知的测试和调试目录")
    ap.add_argument("--execute", action="store_true", help="实际执行删除（默认仅预览清单）")
    args = ap.parse_args()

    targets = [(path, _path_size(path)) for path in TEMP_DIRS if _is_owned_temp_dir(path)]
    total_bytes = sum(size for _, size in targets)
    print(f"待清理 {len(targets)} 个测试目录，预计释放 {total_bytes / 2**20:.2f} MiB。")
    for path, size in targets:
        print(f"  - {path.relative_to(ROOT)} ({size / 2**20:.2f} MiB)")

    if not args.execute:
        print(r"预览完成，确认后执行 .\.venv\Scripts\python.exe scripts\cleanup_unused_files.py --execute")
        return

    removed = freed = 0
    for path, size in targets:
        try:
            if not _is_owned_temp_dir(path):
                continue
            shutil.rmtree(path)
        except OSError as e:
            print(f"清理失败：{path.relative_to(ROOT)} ({e})")
        else:
            removed += 1
            freed += size
    print(f"已清理 {removed} 个目录，释放约 {freed / 2**20:.2f} MiB。")


if __name__ == "__main__":
    main()
