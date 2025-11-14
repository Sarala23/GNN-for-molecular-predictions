
from __future__ import annotations
import numpy as np
from typing import Iterable

try:
    from sklearn.metrics import roc_auc_score as _sk_auc
except Exception:
    _sk_auc = None  

__all__ = ["roc_auc", "binary_accuracy"]

def _to_np(x: Iterable) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x, dtype=np.float32).reshape(-1)

def roc_auc(y_true: Iterable, y_prob: Iterable) -> float:
    yt = _to_np(y_true)
    yp = _to_np(y_prob)

    m = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(m):
        return 0.5
    yt, yp = yt[m], yp[m]

    
    if (yp.min() < 0.0) or (yp.max() > 1.0):
        yp = 1.0 / (1.0 + np.exp(-yp))

    if _sk_auc is None or len(np.unique(yt)) < 2:
        return 0.5
    try:
        return float(_sk_auc(yt, yp))
    except Exception:
        return 0.5

def binary_accuracy(y_true: Iterable, y_prob: Iterable, threshold: float = 0.5) -> float:
    yt = _to_np(y_true)
    yp = _to_np(y_prob)
    return float(((yp >= threshold).astype(np.float32) == yt).mean()) if yt.size else 0.0
