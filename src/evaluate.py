"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True, tta: bool = False) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order.

    With `tta` the prediction is the mean of the photograph and its left-right
    mirror. The mirror is label-safe (lab 4's augmentation), so averaging the
    two only smooths the estimate; it never trains or scores on a wrong label.
    """
    dev = device()
    model.to(dev).eval()
    out = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True)
        with autocast(dev, amp):
            p = to_prediction(model(x))
            if tta:
                p = 0.5 * (p + to_prediction(model(torch.flip(x, dims=[3]))))
        out.append(p.cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
