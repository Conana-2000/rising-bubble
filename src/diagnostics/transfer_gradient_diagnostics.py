"""Bottom patch gradient diagnostics before and after field transfer."""

from __future__ import annotations

import numpy as np
import ufl

import moving_mesh as mm

from .diagnostic_utils import (
    DEFAULT_DIAGNOSTIC_PARAMETERS,
    DiagnosticParameters,
    project_gradient_tensor,
    project_vector_expression,
    velocity_normal_from_functions,
)
from .interface_sampling import get_bottom_interface_points_and_normals


def make_bottom_patch_sample_points(
    system,
    n_arc=240,
    offsets=None,
    fraction=0.20,
    h_scale=None,
    params: DiagnosticParameters = DEFAULT_DIAGNOSTIC_PARAMETERS,
):
    """Create outer-fluid patch samples at fixed normal offsets from the bottom arc."""

    if offsets is None:
        offsets = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    h_use = float(h_scale) if h_scale is not None else float(params.min_elem_size)
    _, points, normals, _ = get_bottom_interface_points_and_normals(
        system, n_samples=n_arc, fraction=fraction, params=params
    )
    if len(points) == 0:
        return np.empty((0, 3)), np.empty((0, 2)), np.empty(0), np.empty(0, dtype=np.int32)

    x = points[:, 0]
    x_mid = 0.5 * (float(np.nanmin(x)) + float(np.nanmax(x)))
    half_width = 0.5 * max(float(np.nanmax(x) - np.nanmin(x)), 1.0e-14)
    xi_base = (x - x_mid) / half_width

    n_full = np.zeros_like(points)
    width = min(points.shape[1], normals.shape[1])
    n_full[:, :width] = normals[:, :width]

    pts = []
    xis = []
    layers = []
    for layer_id, off in enumerate(offsets):
        pts.append(points + float(off) * h_use * n_full)
        xis.append(xi_base.copy())
        layers.append(np.full(len(points), layer_id, dtype=np.int32))
    return np.vstack(pts), np.concatenate(xis), np.asarray(offsets, dtype=np.float64), np.concatenate(layers)


def patch_gradient_metrics_at_points(
    points,
    system,
    sol=None,
    params: DiagnosticParameters = DEFAULT_DIAGNOSTIC_PARAMETERS,
):
    """Evaluate outer-fluid gradient metrics at fixed physical points."""

    if sol is None:
        sol = system.sol
    _, v1, _, _ = sol
    out = {
        "G_grad_u": np.nan,
        "G_eps": np.nan,
        "G_omega": np.nan,
        "G_visc_div": np.nan,
        "valid_count": 0,
        "valid_visc_count": 0,
    }
    if len(points) == 0:
        return out

    grad_v1 = project_gradient_tensor(v1)
    gv = mm.evaluate_function(points, grad_v1).reshape((-1, 2, 2))
    eps = 0.5 * (gv + np.swapaxes(gv, 1, 2))
    omega = gv[:, 1, 0] - gv[:, 0, 1]
    valid = np.all(np.isfinite(gv), axis=(1, 2))
    if np.any(valid):
        out["G_grad_u"] = float(np.mean(np.einsum("nij,nij->n", gv[valid], gv[valid])))
        out["G_eps"] = float(np.mean(np.einsum("nij,nij->n", eps[valid], eps[valid])))
        out["G_omega"] = float(np.mean(omega[valid] * omega[valid]))
        out["valid_count"] = int(np.count_nonzero(valid))

    visc_expr = ufl.div(2.0 * params.mu1 * ufl.sym(ufl.grad(v1)))
    visc_fun = project_vector_expression(
        visc_expr,
        v1.function_space,
        prefix=f"diag_patch_visc_div_{id(system)}_{id(v1)}_",
    )
    visc_vals = mm.evaluate_function(points, visc_fun)
    valid_visc = np.all(np.isfinite(visc_vals), axis=1)
    if np.any(valid_visc):
        out["G_visc_div"] = float(np.mean(np.einsum("ij,ij->i", visc_vals[valid_visc], visc_vals[valid_visc])))
        out["valid_visc_count"] = int(np.count_nonzero(valid_visc))
    return out


def patch_gradient_pointwise_at_points(points, system, sol=None):
    """Return pointwise |grad u|, |epsilon(u)|, and |omega| in the outer patch."""

    if sol is None:
        sol = system.sol
    _, v1, _, _ = sol
    n_points = len(points)
    out = {
        "grad_norm": np.full(n_points, np.nan, dtype=np.float64),
        "eps_norm": np.full(n_points, np.nan, dtype=np.float64),
        "omega_abs": np.full(n_points, np.nan, dtype=np.float64),
    }
    if n_points == 0:
        return out
    grad_v1 = project_gradient_tensor(v1)
    gv = mm.evaluate_function(points, grad_v1).reshape((-1, 2, 2))
    eps = 0.5 * (gv + np.swapaxes(gv, 1, 2))
    omega = gv[:, 1, 0] - gv[:, 0, 1]
    valid = np.all(np.isfinite(gv), axis=(1, 2))
    out["grad_norm"][valid] = np.sqrt(np.einsum("nij,nij->n", gv[valid], gv[valid]))
    out["eps_norm"][valid] = np.sqrt(np.einsum("nij,nij->n", eps[valid], eps[valid]))
    out["omega_abs"][valid] = np.abs(omega[valid])
    return out


def interface_un_prime_metrics(system, sol=None, n_samples=1200, fraction=0.20):
    if sol is None:
        sol = system.sol
    _, points, normals, _ = get_bottom_interface_points_and_normals(system, n_samples=n_samples, fraction=fraction)
    out = {"A_un_prime": np.nan, "un_prime_rms": np.nan, "bottom_point_count": 0}
    if len(points):
        un, _ = velocity_normal_from_functions(points, normals, sol[1], sol[3], adv_velocity=None)
        valid = np.isfinite(un)
        if np.any(valid):
            un_prime = un[valid] - np.mean(un[valid])
            out["A_un_prime"] = float(np.max(un_prime) - np.min(un_prime))
            out["un_prime_rms"] = float(np.sqrt(np.mean(un_prime * un_prime)))
            out["bottom_point_count"] = int(np.count_nonzero(valid))
    return out


def summarize_bottom_gradient_transfer_row(
    step,
    time_value,
    before_system,
    after_system,
    before_sol,
    transferred_sol,
    solved_sol,
    n_samples=1200,
    fraction=0.20,
    offsets=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
):
    """Compare before-transfer, after-transfer, and after-solve patch metrics."""

    points, xi, offset_values, layer_ids = make_bottom_patch_sample_points(
        before_system,
        n_arc=n_samples,
        offsets=offsets,
        fraction=fraction,
    )
    row = {
        "step": int(step),
        "time": float(time_value),
        "patch_point_count": int(len(points)),
        "patch_offsets": np.asarray(offset_values, dtype=np.float64),
        "patch_x": points[:, 0].copy() if len(points) else np.asarray([], dtype=np.float64),
        "patch_y": points[:, 1].copy() if len(points) else np.asarray([], dtype=np.float64),
        "patch_xi": xi.copy(),
        "patch_layer": layer_ids.copy(),
    }
    states = {
        "before": (before_system, before_sol),
        "transfer": (after_system, transferred_sol),
        "solved": (after_system, solved_sol),
    }
    for prefix, (sys_obj, sol_obj) in states.items():
        vals = patch_gradient_metrics_at_points(points, sys_obj, sol=sol_obj)
        vals.update(interface_un_prime_metrics(sys_obj, sol=sol_obj, n_samples=max(n_samples * 4, 1200), fraction=fraction))
        for key, value in vals.items():
            row[f"{prefix}_{key}"] = value
    for key in ("G_grad_u", "G_eps", "G_omega", "G_visc_div", "A_un_prime", "un_prime_rms"):
        base = row.get(f"before_{key}", np.nan)
        trans = row.get(f"transfer_{key}", np.nan)
        solved = row.get(f"solved_{key}", np.nan)
        row[f"transfer_delta_{key}"] = trans - base
        row[f"solved_delta_{key}"] = solved - trans
        row[f"transfer_rel_{key}"] = (trans - base) / base if np.isfinite(base) and abs(base) > 1.0e-300 else np.nan
        row[f"solved_rel_{key}"] = (solved - trans) / trans if np.isfinite(trans) and abs(trans) > 1.0e-300 else np.nan
    return row

