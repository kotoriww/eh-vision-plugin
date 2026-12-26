# -*- coding: utf-8 -*-
"""清理项目中未使用的历史实验脚本与临时目录（严格排除用户自建文件与线上活跃依赖）。

默认只做预览（dry-run），不会删除任何文件；确认清单无误后追加 --execute 执行删除。

用法：
  1) 预览待删除清单与可释放空间（默认只读）：
     .\.venv\Scripts\python.exe scripts\cleanup_unused_files.py
  2) 确认无误后执行删除：
     .\.venv\Scripts\python.exe scripts\cleanup_unused_files.py --execute
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN3 = ROOT / "scan3"

# scan3 下 WebApp 推理与旗舰训练的完整活跃依赖白名单（绝对保留）
SCAN3_KEEP_FILES = frozenset({
    "classify_to_train1.py",
    "project_paths.py",
    "pipeline_v2.py",
    "roi_utils.py",
    "pos_manifest.py",
    "model_cleanup.py",
    "flagship_finetune_gate.py",
    "flagship_finetune_attr.py",
    "flagship_finetune_det.py",
    "flagship_gate_v11.py",
    "flagship_attr_v10.py",
    "flagship_det_v4.py",
})

SCAN3_KEEP_DIRS = frozenset({
    "studio_cache",
    "studio_output",
    "runs",
    "__pycache__",
})

# 其他明确由测试/调试产生的临时目录（不包含任何用户自建文件）
TEMP_DIRS = [
    ROOT / ".screenshots",
    ROOT / "webapp" / "work" / "test_pos",
    ROOT / "webapp" / "work" / "test_neg",
]


def _path_size(p: Path) -> int:
    if p.is_file():
        try:
            return p.stat().st_size
        except OSError:
            return 0
    total = 0
    if p.is_dir():
        for f in p.rglob("*"):
            if f.is_file():
                try:
                    total += f.stat().st_size
                except OSError:
                    pass
    return total


def collect_targets() -> tuple[list[Path], list[Path]]:
    files_to_del: list[Path] = []
    dirs_to_del: list[Path] = []

    if SCAN3.is_dir():
        for child in sorted(SCAN3.iterdir(), key=lambda x: x.name.lower()):
            if child.is_dir():
                if child.name not in SCAN3_KEEP_DIRS:
                    dirs_to_del.append(child)
            else:
                if child.name not in SCAN3_KEEP_FILES:
                    files_to_del.append(child)

    for td in TEMP_DIRS:
        if td.exists():
            dirs_to_del.append(td)

    return files_to_del, dirs_to_del


def main():
    ap = argparse.ArgumentParser(description="清理项目未使用的历史实验文件与临时目录")
    ap.add_argument("--execute", action="store_true", help="实际执行删除（默认仅预览清单）")
    args = ap.parse_args()

    files_to_del, dirs_to_del = collect_targets()
    total_bytes = sum(_path_size(p) for p in files_to_del) + sum(_path_size(p) for p in dirs_to_del)

    print("=" * 72)
    print(f"待清理未使用文件：{len(files_to_del)} 个")
    print(f"待清理临时/旧目录：{len(dirs_to_del)} 个")
    print(f"预计释放空间：{total_bytes / 1024 / 1024:.2f} MB")
    print("=" * 72)

    if dirs_to_del:
        print("\n[目录]")
        for d in dirs_to_del:
            sz = _path_size(d) / 1024 / 1024
            print(f"  - {d.relative_to(ROOT)}  ({sz:.2f} MB)")

    if files_to_del:
        print("\n[scan3 历史实验文件]")
        for f in files_to_del:
            sz = _path_size(f) / 1024
            print(f"  - {f.relative_to(ROOT)}  ({sz:.1f} KB)")

    if not args.execute:
        print("\n[预览模式] 尚未删除任何文件。确认清单无误后执行：")
        print(r"  .\.venv\Scripts\python.exe scripts\cleanup_unused_files.py --execute")
        return

    removed_files = 0
    removed_dirs = 0
    errors = []

    for f in files_to_del:
        try:
            f.unlink()
            removed_files += 1
        except OSError as e:
            errors.append(f"{f}: {e}")

    for d in dirs_to_del:
        try:
            shutil.rmtree(d)
            removed_dirs += 1
        except OSError as e:
            errors.append(f"{d}: {e}")

    print(f"\n清理完成：已删除 {removed_files} 个文件、{removed_dirs} 个目录，释放约 {total_bytes / 1024 / 1024:.2f} MB。")
    if errors:
        print("以下条目未能删除（可能正被占用）：")
        for err in errors:
            print(f"  - {err}")


if __name__ == "__main__":
    main()
