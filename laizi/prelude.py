# coding=utf-8
import logging
import sys
import warnings

import numpy as np
import torch

if hasattr(sys.stdin, "reconfigure"):
    try:
        sys.stdin.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s %(levelname)8s %(filename)16s:%(lineno)-4s %(message)s",
)

warnings.simplefilter("ignore")
dummy = np.array([])
dummy.setflags(write=False)
torch.as_tensor(dummy)
try:
    import torch.utils.tensorboard  # noqa: F401
except Exception:
    pass
warnings.simplefilter("default")
