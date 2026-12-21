import os
import random

import numpy as np


def seed_all(seed: int) -> None:
    """Seed python, numpy and torch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def sumo_seed_args(seed: int) -> list:
    return ["--seed", str(seed)]
