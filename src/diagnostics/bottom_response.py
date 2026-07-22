"""Bottom-interface pressure, stress, and velocity-response diagnostics."""

from __future__ import annotations

import numpy as np

from .transfer_gradient import strain_rate


def normal_velocity(velocity: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Compute u_n = u dot n at sampled interface points."""

    u = np.asarray(velocity, dtype=float)
    n = np.asarray(normal, dtype=float)
    if u.shape != n.shape or u.ndim != 2 or u.shape[1] != 2:
        raise ValueError("velocity and normal must both have shape (N, 2)")
    return np.einsum("ij,ij->i", u, n)


def demean(values: np.ndarray) -> np.ndarray:
    """Subtract the sample mean from a one-dimensional array."""

    vals = np.asarray(values, dtype=float)
    return vals - float(np.mean(vals))


def amplitude(values: np.ndarray) -> float:
    """Return max(values) - min(values)."""

    vals = np.asarray(values, dtype=float)
    if vals.size == 0:
        return float("nan")
    return float(np.max(vals) - np.min(vals))


def normal_velocity_amplitude(velocity: np.ndarray, normal: np.ndarray) -> float:
    """Return A(u_n') = max(u_n') - min(u_n'), with u_n' = u_n - mean(u_n)."""

    return amplitude(demean(normal_velocity(velocity, normal)))


def viscous_normal_stress(grad_u: np.ndarray, normal: np.ndarray, mu: float) -> np.ndarray:
    """Compute 2 mu n^T epsilon(u) n at sampled points."""

    grad = np.asarray(grad_u, dtype=float)
    n = np.asarray(normal, dtype=float)
    if grad.ndim != 3 or grad.shape[1:] != (2, 2):
        raise ValueError("grad_u must have shape (N, 2, 2)")
    if n.shape != (grad.shape[0], 2):
        raise ValueError("normal must have shape (N, 2)")

    eps = strain_rate(grad)
    return 2.0 * float(mu) * np.einsum("ni,nij,nj->n", n, eps, n)


def sigma_nn_rgh(p_rgh: np.ndarray, grad_u: np.ndarray, normal: np.ndarray, mu: float) -> np.ndarray:
    """Compute sigma_nn^rgh = -p_rgh + 2 mu n^T epsilon(u) n."""

    p = np.asarray(p_rgh, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_rgh must be one-dimensional")
    visc = viscous_normal_stress(grad_u, normal, mu)
    if p.shape[0] != visc.shape[0]:
        raise ValueError("p_rgh and grad_u must contain the same number of samples")
    return -p + visc


def center_side_contrast(
    xi: np.ndarray,
    values: np.ndarray,
    center_abs: float = 0.10,
    side_abs_range: tuple[float, float] = (0.55, 0.85),
) -> dict[str, float]:
    """Compute center, side, and center-minus-side means on a bottom arc.

    ``xi`` is a normalized bottom-arc coordinate centered at zero.  By default,
    ``|xi| < 0.1`` is treated as the center region and
    ``0.55 < |xi| < 0.85`` as the side region.
    """

    x = np.asarray(xi, dtype=float)
    vals = np.asarray(values, dtype=float)
    if x.shape != vals.shape:
        raise ValueError("xi and values must have matching shape")

    abs_x = np.abs(x)
    center_mask = abs_x < center_abs
    side_mask = (abs_x > side_abs_range[0]) & (abs_x < side_abs_range[1])

    if not np.any(center_mask) or not np.any(side_mask):
        return {
            "n_center": float(np.count_nonzero(center_mask)),
            "n_side": float(np.count_nonzero(side_mask)),
            "center_mean": np.nan,
            "side_mean": np.nan,
            "center_minus_side": np.nan,
        }

    center_mean = float(np.mean(vals[center_mask]))
    side_mean = float(np.mean(vals[side_mask]))
    return {
        "n_center": float(np.count_nonzero(center_mask)),
        "n_side": float(np.count_nonzero(side_mask)),
        "center_mean": center_mean,
        "side_mean": side_mean,
        "center_minus_side": center_mean - side_mean,
    }


def response_ratio(un_prime_amplitude: float, stress_amplitude: float, eps: float = 1.0e-30) -> float:
    """Return A(u_n') / A(sigma_nn)."""

    return float(un_prime_amplitude) / max(abs(float(stress_amplitude)), eps)
