"""Bottom-interface normal traction diagnostics."""

from __future__ import annotations

import numpy as np

import moving_mesh as mm

from .diagnostic_utils import (
    DEFAULT_DIAGNOSTIC_PARAMETERS,
    DiagnosticParameters,
    project_gradient_tensor,
    region_aggregate,
    velocity_normal_at_points,
)
from .interface_sampling import get_bottom_interface_points_and_normals


def summarize_bottom_traction_row(
    step,
    time_value,
    system,
    n_samples=1200,
    fraction=0.20,
    center_frac=0.20,
    side_frac=0.55,
    x_min=None,
    x_max=None,
    params: DiagnosticParameters = DEFAULT_DIAGNOSTIC_PARAMETERS,
):
    """Compute bottom-interface pressure, viscous stress, total stress, and response."""

    _, points, normals, _ = get_bottom_interface_points_and_normals(
        system, n_samples=n_samples, fraction=fraction, params=params
    )
    if len(points) == 0:
        return {"step": int(step), "time": float(time_value), "count": 0}

    p1, v1, p2, v2 = system.sol
    grad_v1 = project_gradient_tensor(v1)
    grad_v2 = project_gradient_tensor(v2)

    p1_vals = mm.evaluate_function(points, p1)[:, 0]
    p2_vals = mm.evaluate_function(points, p2)[:, 0]
    gv1 = mm.evaluate_function(points, grad_v1).reshape((-1, 2, 2))
    gv2 = mm.evaluate_function(points, grad_v2).reshape((-1, 2, 2))

    eps1 = 0.5 * (gv1 + np.swapaxes(gv1, 1, 2))
    eps2 = 0.5 * (gv2 + np.swapaxes(gv2, 1, 2))
    n = normals[:, :2]
    y = points[:, 1]

    nn_eps1 = np.einsum("ni,nij,nj->n", n, eps1, n)
    nn_eps2 = np.einsum("ni,nij,nj->n", n, eps2, n)

    p1_rgh = p1_vals - params.rho1 * params.gravity_y * y
    p2_rgh = p2_vals - params.rho2 * params.gravity_y * y

    press1 = -p1_vals
    press2 = -p2_vals
    visc1 = 2.0 * params.mu1 * nn_eps1
    visc2 = 2.0 * params.mu2 * nn_eps2
    sigma1 = press1 + visc1
    sigma2 = press2 + visc2
    jump = sigma1 - sigma2

    press1_rgh = -p1_rgh
    press2_rgh = -p2_rgh
    sigma1_rgh = press1_rgh + visc1
    sigma2_rgh = press2_rgh + visc2
    jump_rgh = sigma1_rgh - sigma2_rgh

    valid = (
        np.isfinite(p1_vals)
        & np.isfinite(p2_vals)
        & np.all(np.isfinite(gv1), axis=(1, 2))
        & np.all(np.isfinite(gv2), axis=(1, 2))
        & np.all(np.isfinite(n), axis=1)
    )

    x = points[:, 0]
    x_window_mask = np.ones_like(x, dtype=bool)
    if x_min is not None:
        x_window_mask &= x >= float(x_min)
    if x_max is not None:
        x_window_mask &= x <= float(x_max)
    x_mid = 0.5 * (float(np.nanmin(x)) + float(np.nanmax(x)))
    half_width = 0.5 * max(float(np.nanmax(x) - np.nanmin(x)), 1.0e-14)
    xi = (x - x_mid) / half_width
    center_mask = (np.abs(xi) < float(center_frac)) & x_window_mask & valid
    side_mask = (np.abs(xi) > float(side_frac)) & (np.abs(xi) < 0.95) & x_window_mask & valid
    all_mask = x_window_mask & valid

    buoyancy_scale = abs((params.rho1 - params.rho2) * params.gravity_y * 0.25)
    dynamic_scale = params.rho1 * 0.25**2

    out = {
        "step": int(step),
        "time": float(time_value),
        "count": int(len(points)),
        "valid_count": int(np.count_nonzero(valid)),
        "center_count": int(np.count_nonzero(center_mask)),
        "side_count": int(np.count_nonzero(side_mask)),
        "center_frac": float(center_frac),
        "side_frac": float(side_frac),
        "x_min": np.nan if x_min is None else float(x_min),
        "x_max": np.nan if x_max is None else float(x_max),
        "x_window_count": int(np.count_nonzero(x_window_mask & valid)),
        "buoyancy_scale": float(buoyancy_scale),
        "dynamic_scale": float(dynamic_scale),
        "x": points[:, 0].copy(),
        "y": points[:, 1].copy(),
        "xi": xi.copy(),
        "nx": n[:, 0].copy(),
        "ny": n[:, 1].copy(),
        "p1": p1_vals.copy(),
        "p2": p2_vals.copy(),
        "p1_rgh": p1_rgh.copy(),
        "p2_rgh": p2_rgh.copy(),
        "press1": press1.copy(),
        "press2": press2.copy(),
        "visc1": visc1.copy(),
        "visc2": visc2.copy(),
        "sigma1": sigma1.copy(),
        "sigma2": sigma2.copy(),
        "jump": jump.copy(),
        "press1_rgh": press1_rgh.copy(),
        "press2_rgh": press2_rgh.copy(),
        "sigma1_rgh": sigma1_rgh.copy(),
        "sigma2_rgh": sigma2_rgh.copy(),
        "jump_rgh": jump_rgh.copy(),
    }

    def add_amp(name, arr):
        arr = np.asarray(arr, dtype=np.float64)
        arr_prime = arr - np.nanmean(arr[all_mask]) if np.any(all_mask) else arr * np.nan
        region_aggregate(out, f"{name}_all", arr, all_mask)
        region_aggregate(out, f"{name}_center", arr, center_mask)
        region_aggregate(out, f"{name}_side", arr, side_mask)
        if out[f"{name}_center_count"] and out[f"{name}_side_count"]:
            out[f"{name}_cs_diff"] = out[f"{name}_center_mean"] - out[f"{name}_side_mean"]
        else:
            out[f"{name}_cs_diff"] = np.nan
        valid_prime = arr_prime[all_mask]
        if valid_prime.size:
            amp = float(np.nanmax(valid_prime) - np.nanmin(valid_prime))
            rms = float(np.sqrt(np.nanmean(valid_prime * valid_prime)))
        else:
            amp = np.nan
            rms = np.nan
        out[f"{name}_amp"] = amp
        out[f"{name}_prime_rms"] = rms
        out[f"{name}_amp_over_buoyancy"] = amp / buoyancy_scale if buoyancy_scale > 0 else np.nan
        out[f"{name}_amp_over_dynamic"] = amp / dynamic_scale if dynamic_scale > 0 else np.nan

    for key, arr in (
        ("press1", press1),
        ("visc1", visc1),
        ("sigma1", sigma1),
        ("press2", press2),
        ("visc2", visc2),
        ("sigma2", sigma2),
        ("jump", jump),
        ("press1_rgh", press1_rgh),
        ("visc1_rgh", visc1),
        ("sigma1_rgh", sigma1_rgh),
        ("press2_rgh", press2_rgh),
        ("visc2_rgh", visc2),
        ("sigma2_rgh", sigma2_rgh),
        ("jump_rgh", jump_rgh),
    ):
        add_amp(key, arr)

    try:
        un, _ = velocity_normal_at_points(points, normals, system, adv_velocity=None)
        un_prime = un - np.nanmean(un[all_mask]) if np.any(all_mask) else un * np.nan
        out["un"] = un.copy()
        out["un_prime"] = un_prime.copy()
        out["un_prime_amp"] = float(np.nanmax(un_prime[all_mask]) - np.nanmin(un_prime[all_mask]))
        for stress_key in ("sigma1", "sigma2", "jump", "sigma1_rgh", "sigma2_rgh", "jump_rgh"):
            amp = out.get(f"{stress_key}_amp", np.nan)
            out[f"response_{stress_key}"] = (
                out["un_prime_amp"] / amp if np.isfinite(amp) and abs(amp) > 1.0e-300 else np.nan
            )
    except Exception:
        out["un_prime_amp"] = np.nan

    return out

