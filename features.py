"""Landmark normalization and feature engineering utilities for sign recognition."""

from __future__ import annotations

import numpy as np
import pandas as pd

NUM_LANDMARKS = 21
FEATURE_COLS = [
    f"{axis}{i}"
    for i in range(NUM_LANDMARKS)
    for axis in ("x", "y", "z")
]


def normalize_landmarks_array(coords: np.ndarray) -> np.ndarray:
    """Normalize a (21, 3) landmark array to be translation- and scale-invariant.

    Args:
        coords: Array of shape (21, 3) representing (x, y, z) hand landmarks.

    Returns:
        Flattened 1D array of length 63.
    """
    arr = np.asarray(coords, dtype=np.float64).reshape(NUM_LANDMARKS, 3)
    wrist = arr[0:1, :]
    centered = arr - wrist
    distances = np.linalg.norm(centered, axis=1)
    scale = max(float(np.max(distances)), 1e-5)
    normalized = centered / scale
    return normalized.flatten()


def extract_geometric_features(df: pd.DataFrame) -> np.ndarray:
    """Extract normalized landmark coordinates plus pairwise fingertip distances."""
    coords = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    n_samples = coords.shape[0]
    reshaped = coords.reshape(n_samples, NUM_LANDMARKS, 3)

    # Re-normalize each sample defensively
    wrist = reshaped[:, 0:1, :]
    centered = reshaped - wrist
    scales = np.maximum(np.linalg.norm(centered, axis=2).max(axis=1, keepdims=True), 1e-5)
    normed = centered / scales[:, :, None]

    # Pairwise Euclidean distances between fingertips (4, 8, 12, 16, 20)
    tips = [4, 8, 12, 16, 20]
    tip_dists = []
    for i in range(len(tips)):
        for j in range(i + 1, len(tips)):
            diff = normed[:, tips[i], :] - normed[:, tips[j], :]
            tip_dists.append(np.linalg.norm(diff, axis=1, keepdims=True))

    tip_features = np.hstack(tip_dists) if tip_dists else np.empty((n_samples, 0))
    return np.hstack([normed.reshape(n_samples, -1), tip_features])
