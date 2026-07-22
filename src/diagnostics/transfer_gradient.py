"""Patch-based velocity-gradient diagnostics for field transfer."""

from __future__ import annotations

import numpy as np


def strain_rate(grad_u: np.ndarray) -> np.ndarray:
    """Return the symmetric gradient epsilon(u)."""

    grad = np.asarray(grad_u, dtype=float)
    if grad.ndim < 2 or grad.shape[-2:] != (2, 2):
        raise ValueError("grad_u must have trailing shape (2, 2)")
    return 0.5 * (grad + np.swapaxes(grad, -1, -2))


def gradient_metrics(grad_u: np.ndarray) -> dict[str, float]:
    """Compute patch-averaged |grad u|^2, |epsilon(u)|^2, and |omega|^2."""

    grad = np.asarray(grad_u, dtype=float)
    if grad.ndim != 3 or grad.shape[1:] != (2, 2):
        raise ValueError("grad_u must have shape (N, 2, 2)")

    valid = np.all(np.isfinite(grad), axis=(1, 2))
    if not np.any(valid):
        return {"n_points": 0.0, "G_grad_u": np.nan, "G_eps": np.nan, "G_omega": np.nan}

    gv = grad[valid]
    eps = strain_rate(gv)
    omega = gv[:, 1, 0] - gv[:, 0, 1]
    return {
        "n_points": float(gv.shape[0]),
        "G_grad_u": float(np.mean(np.einsum("nij,nij->n", gv, gv))),
        "G_eps": float(np.mean(np.einsum("nij,nij->n", eps, eps))),
        "G_omega": float(np.mean(omega * omega)),
    }


def relative_metric_change(before: dict[str, float], after: dict[str, float], eps: float = 1.0e-30) -> dict[str, float]:
    """Return relative changes for the standard gradient metrics."""

    out: dict[str, float] = {}
    for key in ("G_grad_u", "G_eps", "G_omega"):
        b = float(before[key])
        a = float(after[key])
        out[f"{key}_rel_change"] = (a - b) / max(abs(b), eps)
    return out


def layerwise_gradient_metrics(layer_ids: np.ndarray, grad_u: np.ndarray) -> dict[float, dict[str, float]]:
    """Compute gradient metrics separately for each sampling layer."""

    layers = np.asarray(layer_ids)
    grad = np.asarray(grad_u, dtype=float)
    if layers.shape[0] != grad.shape[0]:
        raise ValueError("layer_ids and grad_u must contain the same number of samples")

    result: dict[float, dict[str, float]] = {}
    for layer in np.unique(layers):
        result[float(layer)] = gradient_metrics(grad[layers == layer])
    return result

