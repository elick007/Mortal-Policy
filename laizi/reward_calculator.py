# coding=utf-8
"""Welford running mean/variance standardizer for advantage normalization."""
import math
from threading import Lock
from typing import Dict, Optional

import numpy as np
import torch
from torch import Tensor


class _ScalarValue:
    """Lightweight in-process mutable scalar matching multiprocessing.Manager().Value API."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


def create_shared_stats(manager=None) -> Dict:
    if manager is not None:
        return {
            "count": manager.Value("q", 0),
            "mean": manager.Value("d", 0.0),
            "M2": manager.Value("d", 0.0),
            "lock": manager.Lock(),
        }
    return {
        "count": _ScalarValue(0),
        "mean": _ScalarValue(0.0),
        "M2": _ScalarValue(0.0),
        "lock": Lock(),
    }


def reset_shared_stats(shared_stats: Dict) -> None:
    with shared_stats["lock"]:
        shared_stats["count"].value = 0
        shared_stats["mean"].value = 0.0
        shared_stats["M2"].value = 0.0


def load_shared_stats_dict(shared_stats: Dict, saved: Optional[Dict]) -> None:
    if not saved:
        return
    cnt = int(saved.get("count", 0))
    mean = float(saved.get("mean", 0.0))
    var = float(saved.get("variance", 0.0))
    with shared_stats["lock"]:
        shared_stats["count"].value = cnt
        shared_stats["mean"].value = mean
        shared_stats["M2"].value = var * cnt


def export_shared_stats_dict(shared_stats: Dict, writer=None, steps: Optional[int] = None) -> Dict:
    with shared_stats["lock"]:
        count = int(shared_stats["count"].value)
        mean = float(shared_stats["mean"].value)
        m2 = float(shared_stats["M2"].value)
    if count <= 0:
        return {"count": 0, "mean": 0.0, "variance": 0.0, "std_dev": 1.0}
    variance = m2 / count if count > 1 else 0.0
    std_dev = math.sqrt(max(variance, 0.0))
    if writer is not None and steps is not None:
        writer.add_scalar("stats/count", count, steps)
        writer.add_scalar("stats/mean", mean, steps)
        writer.add_scalar("stats/std_dev", std_dev, steps)
    return {
        "count": count,
        "mean": mean,
        "variance": variance,
        "std_dev": std_dev,
    }


class RewardStandardizer:
    """Thread/process-safe parallel Welford standardizer modeled on Mortal's RewardCalculator."""

    def __init__(self, shared_stats: Optional[Dict] = None):
        self.shared_stats = shared_stats if shared_stats is not None else create_shared_stats()

    def update_and_standardize_np(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        n = arr.size
        if n == 0:
            return arr.astype(np.float32)

        batch_mean = float(arr.mean())
        batch_m2 = float(((arr - batch_mean) ** 2).sum())

        with self.shared_stats["lock"]:
            g_count = int(self.shared_stats["count"].value)
            g_mean = float(self.shared_stats["mean"].value)
            g_m2 = float(self.shared_stats["M2"].value)

            total = g_count + n
            delta = batch_mean - g_mean
            new_mean = (g_count * g_mean + n * batch_mean) / total
            new_m2 = g_m2 + batch_m2 + (delta * delta) * g_count * n / total

            self.shared_stats["count"].value = total
            self.shared_stats["mean"].value = new_mean
            self.shared_stats["M2"].value = new_m2

            use_mean = new_mean if g_count == 0 else g_mean
            use_var = (new_m2 / total) if g_count < 2 else (g_m2 / g_count)
            std = max(math.sqrt(max(use_var, 0.0)), 1e-6)

        standardized = (arr - use_mean) / std
        return standardized.reshape(values.shape).astype(np.float32)

    def update_and_standardize_tensor(self, values: Tensor) -> Tensor:
        np_vals = values.detach().cpu().numpy()
        normed = self.update_and_standardize_np(np_vals)
        return torch.as_tensor(normed, dtype=values.dtype, device=values.device)
