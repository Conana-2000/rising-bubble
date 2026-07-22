"""Bottom wake pressure scans in the surrounding liquid."""

from __future__ import annotations

import numpy as np

import moving_mesh as mm

from .diagnostic_utils import DEFAULT_DIAGNOSTIC_PARAMETERS, DiagnosticParameters


def summarize_bottom_wake_pressure_row(
    step,
    time_value,
    system,
    n_x=200,
    depths=(0.5, 1.0, 1.5, 2.0, 3.0, 5.0),
    fraction=0.20,
    center_frac=0.20,
    side_frac=0.55,
    x_extent=1.0,
    h_scale=None,
    params: DiagnosticParameters = DEFAULT_DIAGNOSTIC_PARAMETERS,
):
    """Scan p1_rgh on horizontal lines below the bubble bottom."""

    h_use = float(h_scale) if h_scale is not None else float(params.min_elem_size)
    domain = system.domain
    fdim = domain.topology.dim - 1
    iface_ids = mm.calculate_interfaces(domain, system.facet_markers.find(1), fdim)
    if not iface_ids:
        return {"step": int(step), "time": float(time_value), "count": 0}
    iface_pts = np.vstack([domain.geometry.x[ids] for ids in iface_ids])

    y_b_min = float(np.min(iface_pts[:, 1]))
    span_y = float(np.ptp(iface_pts[:, 1]))
    bottom_band = iface_pts[iface_pts[:, 1] < y_b_min + float(fraction) * span_y]
    x_b_min = float(bottom_band[:, 0].min())
    x_b_max = float(bottom_band[:, 0].max())
    x_b_center = 0.5 * (x_b_min + x_b_max)
    R_b = 0.5 * (x_b_max - x_b_min)

    p1 = system.sol[0]
    depths_arr = np.asarray(depths, dtype=np.float64)
    xs = np.linspace(x_b_center - float(x_extent) * R_b, x_b_center + float(x_extent) * R_b, int(n_x))
    xi_norm = (xs - x_b_center) / max(R_b, 1.0e-14)
    center_mask = np.abs(xi_norm) < float(center_frac)
    side_mask = (np.abs(xi_norm) > float(side_frac)) & (np.abs(xi_norm) < 0.95)

    p_rgh_curves = np.full((len(depths_arr), len(xs)), np.nan, dtype=np.float64)
    y_lines = np.full(len(depths_arr), np.nan, dtype=np.float64)
    row = {
        "step": int(step),
        "time": float(time_value),
        "y_b_min": y_b_min,
        "x_b_center": x_b_center,
        "R_b": R_b,
        "depths_h": depths_arr.copy(),
        "x_scan": xs.copy(),
        "xi_norm": xi_norm.copy(),
        "center_frac": float(center_frac),
        "side_frac": float(side_frac),
        "h_scale": h_use,
    }

    for k, r in enumerate(depths_arr):
        y_line = y_b_min - float(r) * h_use
        y_lines[k] = y_line
        pts = np.column_stack([xs, np.full(len(xs), y_line), np.zeros(len(xs))])
        p_vals = mm.evaluate_function(pts, p1)[:, 0]
        p_rgh = p_vals - params.rho1 * params.gravity_y * y_line
        p_rgh_curves[k] = p_rgh

        valid = np.isfinite(p_rgh)
        valid_c = center_mask & valid
        valid_s = side_mask & valid
        tag = f"r{float(r):.1f}h"
        if valid.any():
            row[f"p_dyn_amp_{tag}"] = float(np.nanmax(p_rgh[valid]) - np.nanmin(p_rgh[valid]))
            row[f"p_dyn_max_{tag}"] = float(np.nanmax(p_rgh[valid]))
            row[f"p_dyn_min_{tag}"] = float(np.nanmin(p_rgh[valid]))
            x_peak = float(xs[valid][np.argmax(p_rgh[valid])])
            row[f"x_peak_{tag}"] = x_peak
            row[f"x_peak_xi_{tag}"] = (x_peak - x_b_center) / max(R_b, 1.0e-14)
        else:
            for key in ("p_dyn_amp", "p_dyn_max", "p_dyn_min", "x_peak", "x_peak_xi"):
                row[f"{key}_{tag}"] = np.nan
        if valid_c.any() and valid_s.any():
            row[f"p_dyn_cs_{tag}"] = float(np.mean(p_rgh[valid_c]) - np.mean(p_rgh[valid_s]))
            row[f"p_dyn_center_mean_{tag}"] = float(np.mean(p_rgh[valid_c]))
            row[f"p_dyn_side_mean_{tag}"] = float(np.mean(p_rgh[valid_s]))
        else:
            for key in ("p_dyn_cs", "p_dyn_center_mean", "p_dyn_side_mean"):
                row[f"{key}_{tag}"] = np.nan

    row["y_lines"] = y_lines
    row["p_rgh_curves"] = p_rgh_curves
    row["dynamic_scale_ref"] = float(params.rho1 * 0.25 * 0.25)
    row["buoyancy_scale_ref"] = float(abs((params.rho1 - params.rho2) * params.gravity_y * 0.25))
    return row

