"""本地超市项目的路径。整包移动时保留六个子目录的相对位置。"""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SIM = PROJECT / "01_仿真与数采"
DATA = PROJECT / "03_数据集"
RUNS = PROJECT / "04_训练结果"
WEIGHTS = PROJECT / "05_检查点"
SOURCES = PROJECT / "06_开源代码"

PANDA_DIR = str(SIM / "franka_emika_panda")
XARM_DIR = str(SIM / "ufactory_xarm7")
VJEPA_DIR = str(SOURCES / "VJEPA-Policy")
REPO_ROOT = str(SOURCES / "V-JEPA-2-AC")
FULL_RUN = RUNS / "panda_5090_full"
ENCODER_CKPT = str(WEIGHTS / "vjepa2-ac-vitg.pt")
BEST_CKPT = str(WEIGHTS / "panda_5090_full" / "panda_vjepa_policy_best.pt")
