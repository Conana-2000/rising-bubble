"""Export FEM-style bottom diagnostic summary for OpenFOAM.

Columns mirror the FEM table:

    A(u_n')
    center-side pressure -p_rgh
    center-side viscous normal
    center-side total sigma_nn^rgh
    A(-p_rgh)
    A(visc_nn)
    A(sigma_nn^rgh)
    A(raw jump)

The stress quantities use outer-side offset sampling by default.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np


def load_module(script_name: str, module_name: str):
    path = Path(__file__).with_name(script_name)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def center_mask_from_xi(xi: np.ndarray, n_points: int) -> np.ndarray:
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


def side_mask_from_xi(xi: np.ndarray) -> np.ndarray:
    return (np.abs(xi) > 0.55) & (np.abs(xi) < 0.95)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path("result/paraview_cases/openfoam_160x320_upwind_sigma0"),
    )
    parser.add_argument("--out", type=Path, default=Path("result/plots/openfoam_fem_style_bottom_summary_delta0p5h.csv"))
    parser.add_argument("--nx", type=int, default=160)
    parser.add_argument("--ny", type=int, default=320)
    parser.add_argument("--h", type=float, default=1.0 / 160.0)
    parser.add_argument("--delta-h", type=float, default=0.5)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--times", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--bottom-fraction", type=float, default=0.20)
    parser.add_argument("--x-min", type=float, default=0.3)
    parser.add_argument("--x-max", type=float, default=0.7)
    parser.add_argument("--center-points", type=int, default=5)
    parser.add_argument("--n-samples", type=int, default=720)
    parser.add_argument("--mu-outer", type=float, default=10.0)
    parser.add_argument("--mu-inner", type=float, default=1.0)
    args = parser.parse_args()

    diag = load_module("plot_openfoam_bottom_diagnostics.py", "diag")
    tract = load_module("openfoam_bottom_traction_audit.py", "tract")
    vel = load_module("export_openfoam_bottom_interface_velocity.py", "vel")

    x = (np.arange(args.nx) + 0.5) / args.nx
    y = (np.arange(args.ny) + 0.5) * 2.0 / args.ny
    x_grid, y_grid = np.meshgrid(x, y)
    delta = args.delta_h * args.h

    rows = []
    for t in args.times:
        alpha, ux, uy, _ = diag.read_time_fields(args.case_dir, t, args.nx, args.ny, "p_rgh")
        alpha_next, _, _, _ = diag.read_time_fields(args.case_dir, t + args.dt, args.nx, args.ny, "p_rgh")

        contour = diag.extract_contour(x_grid, y_grid, alpha)
        points = tract.resample_along_bottom(
            diag,
            contour,
            args.bottom_fraction,
            args.n_samples,
            args.x_min,
            args.x_max,
        )
        normals = tract.outward_normals_from_alpha(diag, x, y, alpha, points)
        xi = diag.bottom_centered_coordinate(points)
        order = np.argsort(xi)
        xi = xi[order]
        points = points[order]
        normals = normals[order]

        query = np.column_stack([points[:, 1], points[:, 0]])
        ux_i = diag.interpolator(x, y, ux)(query)
        uy_i = diag.interpolator(x, y, uy)(query)
        un = ux_i * normals[:, 0] + uy_i * normals[:, 1]
        un_prime = un - np.mean(un)
        a_un_prime = float(np.max(un_prime) - np.min(un_prime))

        row, _, arrays = tract.audit_one_time(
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
            False,
            args.x_min,
            args.x_max,
            args.center_points,
        )

        pressure = arrays["pressure_outer"]
        visc = arrays["visc_outer"]
        total = arrays["sigma_outer"]
        jump = arrays["jump"]
        center = center_mask_from_xi(xi, args.center_points)
        side = side_mask_from_xi(xi)

        def cs(values: np.ndarray) -> float:
            return float(np.mean(values[center]) - np.mean(values[side]))

        def amp(values: np.ndarray) -> float:
            return float(np.max(values) - np.min(values))

        rows.append(
            {
                "time": float(t),
                "A_u_n_prime": a_un_prime,
                "center_side_pressure_minus_p_rgh": cs(pressure),
                "center_side_viscous_normal": cs(visc),
                "center_side_total_sigma_nn_rgh": cs(total),
                "A_minus_p_rgh": amp(pressure),
                "A_visc_nn": amp(visc),
                "A_sigma_nn_rgh": amp(total),
                "A_raw_jump": amp(jump),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(args.out)
    print(
        "t A(u_n') cs(-p_rgh) cs(visc) cs(total) "
        "A(-p_rgh) A(visc) A(total) A(raw_jump)"
    )
    for r in rows:
        print(
            f"{r['time']:.1f} "
            f"{r['A_u_n_prime']:.4f} "
            f"{r['center_side_pressure_minus_p_rgh']:+.2f} "
            f"{r['center_side_viscous_normal']:+.2f} "
            f"{r['center_side_total_sigma_nn_rgh']:+.2f} "
            f"{r['A_minus_p_rgh']:.2f} "
            f"{r['A_visc_nn']:.2f} "
            f"{r['A_sigma_nn_rgh']:.2f} "
            f"{r['A_raw_jump']:.2f}"
        )


if __name__ == "__main__":
    main()
