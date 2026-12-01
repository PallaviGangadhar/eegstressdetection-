import numpy as np

def validate_windows(X, y=None, groups=None):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3:
        raise ValueError(
            f"X must have shape (windows, channels, samples); got {X.shape}"
        )
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values.")
    if y is not None:
        y = np.asarray(y).astype(int)
        if len(y) != len(X):
            raise ValueError("y length does not match number of windows.")
        if not set(np.unique(y)).issubset({0, 1}):
            raise ValueError("Labels must be 0=Non-Stressed, 1=Stressed.")
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(X):
            raise ValueError("groups length does not match number of windows.")
    return X, y, groups
