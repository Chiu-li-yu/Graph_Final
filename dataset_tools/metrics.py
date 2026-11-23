"""MSE for one split's normalized predictions and labels (not a training loop)."""
import numpy as np


def mse(predictions, labels):
    predictions = np.asarray(predictions, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if predictions.ndim != 1 or predictions.shape != labels.shape or not labels.size:
        raise ValueError('predictions and labels must be nonempty equal-length vectors')
    if not (np.isfinite(predictions).all() and np.isfinite(labels).all()):
        raise ValueError('predictions and labels must be finite')
    return float(np.mean((predictions - labels) ** 2))
