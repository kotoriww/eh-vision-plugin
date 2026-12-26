from pathlib import Path

SCAN3 = Path(__file__).resolve().parent
ROOT = SCAN3.parent
LEGACY_WORK = ROOT / "训练工作区" / "scan3"
# 正在使用旧路径的训练完成后，再将其运行数据移到 scan3。
WORK = LEGACY_WORK if LEGACY_WORK.is_dir() else SCAN3
