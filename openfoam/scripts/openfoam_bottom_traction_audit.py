"""Bottom normal-traction diagnostic for OpenFOAM VOF rising-bubble cases.

This is a two-side offset sampling diagnostic designed to be comparable to a
sharp-interface FEM traction audit.  It does not use the VOF mixture stress at
alpha=0.5 directly.  Instead, it extracts the alpha.water=0.5 contour, estimates
the bottom outward normal, and samples just outside and just inside the bubble:

    x_outer = x_interface + delta * n_out
    x_inner = x_interface - delta * n_out

For each side, it computes

    sigma_nn^rgh = -p_rgh + 2 mu n^T eps(U) n

and reports center/side contrasts on the bottom arc.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_diag_module():
    path = Path(__file__).with_name("plot_openfoam_bottom_diagnostics.py")
    spec = importlib.util.spec_from_file_location("openfoam_diag", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grad_x(field: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.gradient(field, x, axis=1, edge_order=2)


def grad_y(field: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.gradient(field, y, axis=0, edge_order=2)


def resample_along_bottom(
    diag,
    contour: np.ndarray,
    bottom_fraction: float,
    n_samples: int,
    x_min: float | None,
    x_max: float | None,
) -> np.ndarray:
    bottom = diag.bottom_segment(contour, bottom_fraction)
    if x_min is not None:
        bottom = bottom[bottom[:, 0] >= x_min]
    if x_max is not None:
        bottom = bottom[bottom[:, 0] <= x_max]
    if len(bottom) < 3:
        raise ValueError("Bottom arc x-window left fewer than 3 points")
    return diag.resample_points(bottom, n_samples)


def outward_normals_from_alpha(diag, x, y, alpha, points):
    query = np.column_stack([points[:, 1], points[:, 0]])
    gx_interp, gy_interp = diag.alpha_gradient_interpolators(x, y, alpha)
    normals = np.column_stack([gx_interp(query), gy_interp(query)])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1.0e-14)[:, None]
    # alpha.water=1 outside liquid, alpha.water=0 bubble in this case.
    # grad(alpha) points from bubble to outside liquid, i.e. outward from bubble.
    if np.mean(normals[:, 1]) > 0.0:
        normals *= -1.0
    return normals


def interpolate(diag, x, y, field, points):
    query = np.column_stack([points[:, 1], points[:, 0]])
    return diag.interpolator(x, y, field)(query)


def sigma_nn_side(diag, x, y, p_rgh, ux, uy, mu, points, normals):
    ux_x = grad_x(ux, x)
    ux_y = grad_y(ux, y)
    uy_x = grad_x(uy, x)
    uy_y = grad_y(uy, y)

    p_i = interpolate(diag, x, y, p_rgh, points)
    ux_x_i = interpolate(diag, x, y, ux_x, points)
    ux_y_i = interpolate(diag, x, y, ux_y, points)
    uy_x_i = interpolate(diag, x, y, uy_x, points)
    uy_y_i = interpolate(diag, x, y, uy_y, points)

    nx = normals[:, 0]
    ny = normals[:, 1]
    eps_nn = nx * nx * ux_x_i + nx * ny * (ux_y_i + uy_x_i) + ny * ny * uy_y_i
    visc_nn = 2.0 * mu * eps_nn
    sigma_nn = -p_i + visc_nn
    return sigma_nn, -p_i, visc_nn


def center_index_mask(xi: np.ndarray, n_points: int) -> np.ndarray:
    center_idx = int(np.argmin(np.abs(xi)))
    half = n_points // 2
    start = max(0, center_idx - half)
    end = min(len(xi), center_idx + half + 1)
    if end - start < n_points:
        if start == 0:
            end = min(len(xi), n_points)
        elif end == len(xi):
            start = max(0, len(xi) - n_points)
    mask = np.zeros(len(xi), dtype=bool)
    mask[start:end] = True
    return mask


def summarize(values: np.ndarray, xi: np.ndarray, center_points: int) -> dict[str, float]:
    center = center_index_mask(xi, center_points)
    side = (np.abs(xi) > 0.55) & (np.abs(xi) < 0.95)
    center_mean = float(np.mean(values[center]))
    side_mean = float(np.mean(values[side]))
    return {
        "center_mean": center_mean,
        "side_mean": side_mean,
        "center_minus_side": center_mean - side_mean,
        "amplitude": float(np.max(values) - np.min(values)),
        "center_n": int(np.count_nonzero(center)),
        "side_n": int(np.count_nonzero(side)),
    }


def audit_one_time(
    diag,
    case_dir: Path,
    t: float,
    nx: int,
    ny: int,
    bottom_fraction: float,
    n_samples: int,
    delta: float,
    mu_outer: float,
    mu_inner: float,
    mixture_on_interface: bool,
    x_min: float | None,
    x_max: float | None,
    center_points: int,
) -> tuple[dict[str, float], np.ndarray, dict[str, np.ndarray]]:
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) * 2.0 / ny
    x_grid, y_grid = np.meshgrid(x, y)

    alpha, ux, uy, p_rgh = diag.read_time_fields(case_dir, t, nx, ny, "p_rgh")
    contour = diag.extract_contour(x_grid, y_grid, alpha)
    points = resample_along_bottom(diag, contour, bottom_fraction, n_samples, x_min, x_max)
    normals = outward_normals_from_alpha(diag, x, y, alpha, points)
    xi = diag.bottom_centered_coordinate(points)
    order = np.argsort(xi)
    xi = xi[order]
    points = points[order]
    normals = normals[order]

    if mixture_on_interface:
        alpha_i = interpolate(diag, x, y, alpha, points)
        mu_mix = alpha_i * mu_outer + (1.0 - alpha_i) * mu_inner
        sigma_mix, pressure_mix, visc_mix = sigma_nn_side(
            diag, x, y, p_rgh, ux, uy, mu_mix, points, normals
        )
        arrays = {
            "sigma_mix": sigma_mix,
            "pressure_mix": pressure_mix,
            "visc_mix": visc_mix,
        }
    else:
        outer_points = points + delta * normals
        inner_points = points - delta * normals
        sigma_outer, pressure_outer, visc_outer = sigma_nn_side(
            diag, x, y, p_rgh, ux, uy, mu_outer, outer_points, normals
        )
        sigma_inner, pressure_inner, visc_inner = sigma_nn_side(
            diag, x, y, p_rgh, ux, uy, mu_inner, inner_points, normals
        )
        jump = sigma_outer - sigma_inner
        arrays = {
            "sigma_outer": sigma_outer,
            "sigma_inner": sigma_inner,
            "jump": jump,
            "pressure_outer": pressure_outer,
            "pressure_inner": pressure_inner,
            "visc_outer": visc_outer,
            "visc_inner": visc_inner,
        }

    row: dict[str, float] = {"time": float(t), "delta": float(delta)}
    for name, values in arrays.items():
        stats = summarize(values, xi, center_points)
        for key, value in stats.items():
            row[f"{name}_{key}"] = value
    return row, xi, arrays


def plot_profiles(out_dir: Path, times: list[float], xi_by_time, arrays_by_time, tag: str) -> None:
    fig, axes = plt.subplots(1, len(times), figsize=(3.8 * len(times), 3.4), constrained_layout=True)
    if len(times) == 1:
        axes = [axes]
    for ax, t, xi, arrays in zip(axes, times, xi_by_time, arrays_by_time):
        if "sigma_mix" in arrays:
            items = [
                ("sigma_mix", "#1f77b4"),
                ("pressure_mix", "#d62728"),
                ("visc_mix", "#2ca02c"),
            ]
        else:
            items = [
                ("sigma_outer", "#1f77b4"),
                ("sigma_inner", "#ff7f0e"),
                ("jump", "#2ca02c"),
            ]
        for name, color in items:
            vals = arrays[name] - np.mean(arrays[name])
            ax.plot(xi, vals, lw=1.4, color=color, label=name)
        ax.axhline(0.0, color="0.4", lw=0.8)
        ax.axvspan(-0.2, 0.2, color="0.2", alpha=0.08)
        ax.set_title(f"t={t:g}")
        ax.set_xlabel(r"$\xi$")
        ax.set_ylabel(r"$\sigma_{nn}^{rgh} - mean$")
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"OpenFOAM bottom normal traction audit, {tag}")
    fig.savefig(out_dir / f"openfoam_bottom_traction_profiles_{tag}.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path("result/paraview_cases/openfoam_160x320_upwind_sigma0"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("result/plots/openfoam_traction_audit"))
    parser.add_argument("--nx", type=int, default=160)
    parser.add_argument("--ny", type=int, default=320)
    parser.add_argument("--h", type=float, default=1.0 / 160.0)
    parser.add_argument("--delta-h", type=float, default=1.5)
    parser.add_argument("--times", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--bottom-fraction", type=float, default=0.20)
    parser.add_argument("--n-samples", type=int, default=720)
    parser.add_argument("--mu-outer", type=float, default=10.0)
    parser.add_argument("--mu-inner", type=float, default=1.0)
    parser.add_argument("--x-min", type=float, default=None)
    parser.add_argument("--x-max", type=float, default=None)
    parser.add_argument(
        "--center-points",
        type=int,
        default=5,
        help="Use the middle point nearest xi=0 plus neighboring points for center averaging.",
    )
    parser.add_argument(
        "--mixture-on-interface",
        action="store_true",
        help="Compute mixture stress directly on alpha=0.5 instead of two-side offset sampling.",
    )
    args = parser.parse_args()

    diag = load_diag_module()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    delta = args.delta_h * args.h
    tag = "interface_mix" if args.mixture_on_interface else f"delta{args.delta_h:g}h".replace(".", "p")

    rows = []
    xi_by_time = []
    arrays_by_time = []
    curve_rows = []
    for t in args.times:
        row, xi, arrays = audit_one_time(
            diag,
            args.case_dir,
            t,
            args.nx,
            args.ny,
            args.bottom_fraction,
            args.n_samples,
            delta,
            args.mu_outer,
            args.mu_inner,
            args.mixture_on_interface,
            args.x_min,
            args.x_max,
            args.center_points,
        )
        rows.append(row)
        xi_by_time.append(xi)
        arrays_by_time.append(arrays)
        for i, xival in enumerate(xi):
            curve_row = {"time": float(t), "xi": float(xival)}
            for name, values in arrays.items():
                curve_row[name] = float(values[i])
            curve_rows.append(curve_row)

    summary_path = args.out_dir / f"openfoam_bottom_traction_summary_{tag}.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    curves_path = args.out_dir / f"openfoam_bottom_traction_curves_{tag}.csv"
    with curves_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        writer.writerows(curve_rows)

    plot_profiles(args.out_dir, args.times, xi_by_time, arrays_by_time, tag)

    print(summary_path)
    if args.mixture_on_interface:
        print("time sigma_mix_cs pressure_mix_cs visc_mix_cs sigma_mix_amp")
    else:
        print("time outer_cs inner_cs jump_cs outer_amp jump_amp")
    for row in rows:
        if args.mixture_on_interface:
            print(
                f"{row['time']:.2f} "
                f"{row['sigma_mix_center_minus_side']:+.3f} "
                f"{row['pressure_mix_center_minus_side']:+.3f} "
                f"{row['visc_mix_center_minus_side']:+.3f} "
                f"{row['sigma_mix_amplitude']:+.3f}"
            )
        else:
            print(
                f"{row['time']:.2f} "
                f"{row['sigma_outer_center_minus_side']:+.3f} "
                f"{row['sigma_inner_center_minus_side']:+.3f} "
                f"{row['jump_center_minus_side']:+.3f} "
                f"{row['sigma_outer_amplitude']:+.3f} "
                f"{row['jump_amplitude']:+.3f}"
            )


if __name__ == "__main__":
    main()
