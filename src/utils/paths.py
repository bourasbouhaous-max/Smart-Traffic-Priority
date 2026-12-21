"""Path helpers. Kaggle detection lives ONLY here."""
import os
from pathlib import Path


def is_kaggle() -> bool:
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/input").exists()


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    return project_root() / "configs"


def scenarios_dir() -> Path:
    return project_root() / "scenarios"


def results_dir() -> Path:
    base = Path("/kaggle/working") if is_kaggle() else project_root()
    d = base / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d
