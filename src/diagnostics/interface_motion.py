"""Geometry diagnostics for interface motion across one remeshing step."""

from __future__ import annotations

import numpy as np


def bottom_mask(points: np.ndarray, fraction: float = 0.30) -> np.ndarray:
    """Return a mask for the lower part of an interface polygon.

    The mask is based on the current interface geometry.  A point is classified
    as a bottom point if its y-coordinate lies below the interface midpoint by
    ``fraction`` times the vertical span.
    """

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError("points must have shape (N, 2) or (N, d)")

    y = pts[:, 1]
    span = float(np.max(y) - np.min(y))
    center = 0.5 * float(np.max(y) + np.min(y))
    return y < center - fraction * span


def normal_displacements(
    old_points: np.ndarray,
    predicted_points: np.ndarray,
    actual_points: np.ndarray,
    normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project predicted and actual interface shifts onto old normals."""

    old = np.asarray(old_points, dtype=float)
    pred = np.asarray(predicted_points, dtype=float)
    actual = np.asarray(actual_points, dtype=float)
    n = np.asarray(normals, dtype=float)

    if old.shape != pred.shape or old.shape != actual.shape or old.shape != n.shape:
        raise ValueError("old_points, predicted_points, actual_points, and normals must have matching shapes")

    d_pred = np.einsum("ij,ij->i", pred - old, n)
    d_actual = np.einsum("ij,ij->i", actual - old, n)
    return d_pred, d_actual


def displacement_error_summary(
    predicted_displacement: np.ndarray,
    actual_displacement: np.ndarray,
    mask: np.ndarray | None = None,
    eps: float = 1.0e-14,
) -> dict[str, float]:
    """Summarize pointwise predicted-vs-actual normal displacement errors."""

    pred = np.asarray(predicted_displacement, dtype=float)
    actual = np.asarray(actual_displacement, dtype=float)
    if pred.shape != actual.shape:
        raise ValueError("predicted_displacement and actual_displacement must have matching shapes")

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        pred = pred[m]
        actual = actual[m]

    if pred.size == 0:
        return {
            "n_points": 0.0,
            "mean_abs_error": np.nan,
            "max_abs_error": np.nan,
            "mean_abs_predicted": np.nan,
            "mean_relative_error": np.nan,
            "max_relative_error": np.nan,
        }

    error = actual - pred
    mean_abs_pred = float(np.mean(np.abs(pred)))
    denom = max(mean_abs_pred, eps)
    return {
        "n_points": float(pred.size),
        "mean_abs_error": float(np.mean(np.abs(error))),
        "max_abs_error": float(np.max(np.abs(error))),
        "mean_abs_predicted": mean_abs_pred,
        "mean_relative_error": float(np.mean(np.abs(error)) / denom),
        "max_relative_error": float(np.max(np.abs(error)) / denom),
    }
