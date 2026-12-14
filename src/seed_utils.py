"""Seeding + environment capture."""
from __future__ import annotations

import os
import platform
import random


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + all GPUs) and request deterministic cuDNN.

    Ultralytics also receives `seed` and `deterministic=True` (it seeds its dataloader workers and
    calls torch.use_deterministic_algorithms(warn_only=True)). Some CUDA kernels used by YOLO have
    no deterministic implementation, so two runs with the same seed can still differ slightly on GPU.
    This is why we report mean ± std over several seeds instead of relying on one run.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        import ultralytics
        env["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    try:
        import numpy
        env["numpy"] = numpy.__version__
    except ImportError:
        pass
    return env
