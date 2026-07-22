"""Approximate bottom-interface momentum budget for a 2-D OpenFOAM VOF case.

The budget is evaluated from written OpenFOAM fields on the structured mesh and
then sampled on the bottom part of the alpha.water=0.5 interface:

    T_time  = rho * dU/dt . n
    T_conv  = rho * (U . grad) U . n
    T_press = -grad(p_rgh) . n
    T_visc  = div(2 mu eps(U)) . n

This is a diagnostic finite-difference postprocessing budget, not the exact
OpenFOAM matrix-level residual decomposition.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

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


def read_alpha_u_p_rho(diag, case_dir: Path, t: float, nx: int, ny: int):
    alpha, ux, uy, p = diag.read_time_fields(case_dir, t, nx, ny, "p_rgh")
    rho = diag.parse_scalar_field(case_dir / diag.time_name(t) / "rho", nx * ny).reshape(ny, nx)
    return alpha, ux, uy, p, rho


def compute_budget_fields(
    ux_prev: np.ndarray,
    uy_prev: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    p: np.ndarray,
    rho: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    dt: float,
    nu: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ux_t = (ux - ux_prev) / dt
    uy_t = (uy - uy_prev) / dt

    ux_x = grad_x(ux, x)
    ux_y = grad_y(ux, y)
    uy_x = grad_x(uy, x)
    uy_y = grad_y(uy, y)
    p_x = grad_x(p, x)
    p_y = grad_y(p, y)
    rho_x = grad_x(rho, x)
    rho_y = grad_y(rho, y)

    conv_x = rho * (ux * ux_x + uy * ux_y)
    conv_y = rho * (ux * uy_x + uy * uy_y)

    time_x = rho * ux_t
    time_y = rho * uy_t

    press_x = -p_x
    press_y = -p_y
    # p_rgh = p - rho*gh, gh = g dot x = -0.98*y for this case.
    # The pressure/buoyancy force in p_rgh form contains -grad(p_rgh) - gh*grad(rho).
    gh = -0.98 * y[:, None]
    rgh_density_x = -gh * rho_x
    rgh_density_y = -gh * rho_y

    mu = rho * nu
    tau_xx = 2.0 * mu * ux_x
    tau_xy = mu * (ux_y + uy_x)
    tau_yy = 2.0 * mu * uy_y
    visc_x = grad_x(tau_xx, x) + grad_y(tau_xy, y)
    visc_y = grad_x(tau_xy, x) + grad_y(tau_yy, y)

    return {
        "time": (time_x, time_y),
        "conv": (conv_x, conv_y),
        "press": (press_x, press_y),
        "rgh_density": (rgh_density_x, rgh_density_y),
        "visc": (visc_x, visc_y),
    }


def sample_vector(diag, x: np.ndarray, y: np.ndarray, fx: np.ndarray, fy: np.ndarray, points: np.ndarray) -> np.ndarray:
    query = np.column_stack([points[:, 1], points[:, 0]])
    return np.column_stack([diag.interpolator(x, y, fx)(query), diag.interpolator(x, y, fy)(query)])


def summarize(values: np.ndarray, xi: np.ndarray) -> tuple[float, float, float]:
    center = np.abs(xi) < 0.1
    side = (np.abs(xi) > 0.55) & (np.abs(xi) < 0.85)
    center_mean = float(np.mean(values[center]))
    side_mean = float(np.mean(values[side]))
    return center_mean, side_mean, center_mean - side_mean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path("result/paraview_cases/openfoam_160x320_upwind_sigma0"),
    )
    parser.add_argument("--out", type=Path, default=Path("result/plots/openfoam_bottom_momentum_budget_0p1_0p6.csv"))
    parser.add_argument("--nx", type=int, default=160)
    parser.add_argument("--ny", type=int, default=320)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--nu", type=float, default=1.0e-2)
    parser.add_argument("--bottom-fraction", type=float, default=0.20)
    parser.add_argument("--times", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    args = parser.parse_args()

    diag = load_diag_module()
    x = (np.arange(args.nx) + 0.5) / args.nx
    y = (np.arange(args.ny) + 0.5) * 2.0 / args.ny
    x_grid, y_grid = np.meshgrid(x, y)

    rows: list[dict[str, float]] = []
    for t in args.times:
        alpha, ux, uy, p, rho = read_alpha_u_p_rho(diag, args.case_dir, t, args.nx, args.ny)
        _, ux_prev, uy_prev, _, _ = read_alpha_u_p_rho(diag, args.case_dir, t - args.dt, args.nx, args.ny)
        fields = compute_budget_fields(ux_prev, uy_prev, ux, uy, p, rho, x, y, args.dt, args.nu)

        contour = diag.extract_contour(x_grid, y_grid, alpha)
        bottom = diag.bottom_segment(contour, args.bottom_fraction)
        bottom = diag.resample_points(bottom, 360 * 12)
        query = np.column_stack([bottom[:, 1], bottom[:, 0]])

        gx_interp, gy_interp = diag.alpha_gradient_interpolators(x, y, alpha)
        normals = np.column_stack([gx_interp(query), gy_interp(query)])
        normals /= np.maximum(np.linalg.norm(normals, axis=1), 1.0e-14)[:, None]
        if np.mean(normals[:, 1]) > 0.0:
            normals *= -1.0

        values: dict[str, np.ndarray] = {}
        for name, (fx, fy) in fields.items():
            vec = sample_vector(diag, x, y, fx, fy, bottom)
            values[name] = np.einsum("ij,ij->i", vec, normals)

        bottom_rs, zero = diag.resample_points_and_values(bottom, np.zeros(len(bottom)), 360)
        xi = diag.bottom_centered_coordinate(bottom_rs)
        order = np.argsort(xi)
        xi = xi[order]

        row: dict[str, float] = {"time": float(t)}
        for name, arr in values.items():
            _, arr_rs = diag.resample_points_and_values(bottom, arr, 360)
            arr_rs = arr_rs[order]
            c, s, cs = summarize(arr_rs, xi)
            row[f"{name}_center"] = c
            row[f"{name}_side"] = s
            row[f"{name}_center_minus_side"] = cs

        residual_center = (
            row["time_center"]
            + row["conv_center"]
            - row["press_center"]
            - row["rgh_density_center"]
            - row["visc_center"]
        )
        residual_side = (
            row["time_side"]
            + row["conv_side"]
            - row["press_side"]
            - row["rgh_density_side"]
            - row["visc_side"]
        )
        row["residual_lhs_minus_rhs_center"] = residual_center
        row["residual_lhs_minus_rhs_side"] = residual_side
        row["residual_lhs_minus_rhs_center_minus_side"] = residual_center - residual_side
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(args.out)
    print(
        "time press_cs visc_cs time_cs conv_cs residual_cs "
        "(all projected on bottom outward normal; p_rgh form includes rgh_density)"
    )
    for row in rows:
        print(
            f"{row['time']:.1f} "
            f"{row['press_center_minus_side']:+.3f} "
            f"{row['rgh_density_center_minus_side']:+.3f} "
            f"{row['visc_center_minus_side']:+.3f} "
            f"{row['time_center_minus_side']:+.3f} "
            f"{row['conv_center_minus_side']:+.3f} "
            f"{row['residual_lhs_minus_rhs_center_minus_side']:+.3f}"
        )


if __name__ == "__main__":
    main()
