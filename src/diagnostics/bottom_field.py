"""Bottom-interface velocity, pressure, vorticity, and strain diagnostics."""

from __future__ import annotations

import numpy as np

import moving_mesh as mm

from .diagnostic_utils import combine_phase_values, project_gradient_tensor
from .interface_sampling import get_bottom_interface_points_and_normals


def summarize_bottom_field_row(step, time_value, system, n_samples=1200, fraction=0.20):
    """Sample bottom-interface field traces from a solved two-phase system."""

    _, points, normals, _ = get_bottom_interface_points_and_normals(system, n_samples=n_samples, fraction=fraction)
    if len(points) == 0:
        return {"step": int(step), "time": float(time_value), "count": 0}

    v1_vals = mm.evaluate_function(points, system.sol[1])
    v2_vals = mm.evaluate_function(points, system.sol[3])
    vel_vals = combine_phase_values(v1_vals, v2_vals)
    v1n = np.einsum("ij,ij->i", v1_vals, normals)
    v2n = np.einsum("ij,ij->i", v2_vals, normals)
    uavg_n = np.einsum("ij,ij->i", 0.5 * (v1_vals + v2_vals), normals)
    jump_n = np.einsum("ij,ij->i", v1_vals - v2_vals, normals)
    uadv_n = v1n.copy()
    un = np.einsum("ij,ij->i", vel_vals, normals)

    p1_vals = mm.evaluate_function(points, system.sol[0])[:, 0]
    p2_vals = mm.evaluate_function(points, system.sol[2])[:, 0]
    p_vals = combine_phase_values(p1_vals[:, None], p2_vals[:, None])[:, 0]

    grad_v1 = project_gradient_tensor(system.sol[1])
    grad_v2 = project_gradient_tensor(system.sol[3])
    gv1 = mm.evaluate_function(points, grad_v1).reshape((-1, 2, 2))
    gv2 = mm.evaluate_function(points, grad_v2).reshape((-1, 2, 2))
    gv = combine_phase_values(gv1.reshape((len(points), 4)), gv2.reshape((len(points), 4))).reshape((-1, 2, 2))
    eps = 0.5 * (gv + np.swapaxes(gv, 1, 2))
    vorticity = gv[:, 1, 0] - gv[:, 0, 1]
    eps_norm = np.sqrt(np.einsum("nij,nij->n", eps, eps))

    def prime(vals):
        finite = np.isfinite(vals)
        return vals - np.nanmean(vals[finite]) if np.any(finite) else np.full_like(vals, np.nan)

    x = points[:, 0]
    x_mid = 0.5 * (float(np.nanmin(x)) + float(np.nanmax(x)))
    half_width = 0.5 * max(float(np.nanmax(x) - np.nanmin(x)), 1.0e-14)
    xi = (x - x_mid) / half_width

    return {
        "step": int(step),
        "time": float(time_value),
        "count": int(len(points)),
        "x": points[:, 0].copy(),
        "y": points[:, 1].copy(),
        "xi": xi.copy(),
        "nx": normals[:, 0].copy(),
        "ny": normals[:, 1].copy(),
        "u1n": v1n.copy(),
        "u2n": v2n.copy(),
        "uavg_n": uavg_n.copy(),
        "uadv_n": uadv_n.copy(),
        "jump_n": jump_n.copy(),
        "u1n_prime": prime(v1n),
        "u2n_prime": prime(v2n),
        "uavg_n_prime": prime(uavg_n),
        "uadv_n_prime": prime(uadv_n),
        "jump_n_prime": prime(jump_n),
        "un": un.copy(),
        "un_prime": prime(un),
        "p1": p1_vals.copy(),
        "p2": p2_vals.copy(),
        "p": p_vals.copy(),
        "p_prime": prime(p_vals),
        "vorticity": vorticity.copy(),
        "eps_norm": eps_norm.copy(),
    }

