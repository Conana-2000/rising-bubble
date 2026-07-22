"""Export bottom-interface normal velocity from OpenFOAM alpha contours.

For each selected time, this computes two estimates on the bottom interface:

* predicted velocity: U dot n at the alpha.water=0.5 contour
* actual velocity: normal displacement of the alpha.water=0.5 contour to the
  next written time divided by the output interval

The outward normal is chosen to point downward on the bubble bottom, so negative
normal velocity means upward/inward motion of the bottom interface.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def load_diag_module():
    path = Path(__file__).with_name("plot_openfoam_bottom_diagnostics.py")
    spec = importlib.util.spec_from_file_location("openfoam_diag", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path("result/paraview_cases/openfoam_160x320_upwind_sigma0"),
    )
    parser.add_argument("--out", type=Path, default=Path("result/plots/openfoam_bottom_interface_velocity_0p1_0p6.csv"))
    parser.add_argument("--nx", type=int, default=160)
    parser.add_argument("--ny", type=int, default=320)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--bottom-fraction", type=float, default=0.20)
    parser.add_argument("--times", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    args = parser.parse_args()

    diag = load_diag_module()
    x_centers = (np.arange(args.nx) + 0.5) / args.nx
    y_centers = (np.arange(args.ny) + 0.5) * 2.0 / args.ny
    x_grid, y_grid = np.meshgrid(x_centers, y_centers)

    rows: list[dict[str, float]] = []
    for t in args.times:
        alpha, ux, uy, _ = diag.read_time_fields(args.case_dir, t, args.nx, args.ny, "p_rgh")
        alpha_next, _, _, _ = diag.read_time_fields(args.case_dir, t + args.dt, args.nx, args.ny, "p_rgh")

        contour = diag.extract_contour(x_grid, y_grid, alpha)
        contour_next = diag.extract_contour(x_grid, y_grid, alpha_next)
        bottom = diag.bottom_segment(contour, args.bottom_fraction)
        bottom = diag.resample_points(bottom, 360 * 12)

        query = np.column_stack([bottom[:, 1], bottom[:, 0]])
        gx_interp, gy_interp = diag.alpha_gradient_interpolators(x_centers, y_centers, alpha)
        normals = np.column_stack([gx_interp(query), gy_interp(query)])
        normals /= np.maximum(np.linalg.norm(normals, axis=1), 1.0e-14)[:, None]
        if np.mean(normals[:, 1]) > 0.0:
            normals *= -1.0

        ux_i = diag.interpolator(x_centers, y_centers, ux)(query)
        uy_i = diag.interpolator(x_centers, y_centers, uy)(query)
        predicted_un = ux_i * normals[:, 0] + uy_i * normals[:, 1]

        nearest = contour_next[cKDTree(contour_next).query(bottom)[1]]
        actual_un = np.einsum("ij,ij->i", nearest - bottom, normals) / args.dt

        bottom_rs, predicted_rs = diag.resample_points_and_values(bottom, predicted_un, 360)
        _, actual_rs = diag.resample_points_and_values(bottom, actual_un, 360)
        xi = diag.bottom_centered_coordinate(bottom_rs)
        order = np.argsort(xi)
        xi = xi[order]
        predicted_rs = predicted_rs[order]
        actual_rs = actual_rs[order]

        center = np.abs(xi) < 0.1
        side = (np.abs(xi) > 0.55) & (np.abs(xi) < 0.85)
        rows.append(
            {
                "time": float(t),
                "center_Udotn": float(np.mean(predicted_rs[center])),
                "center_actual_dn_dt": float(np.mean(actual_rs[center])),
                "side_Udotn": float(np.mean(predicted_rs[side])),
                "side_actual_dn_dt": float(np.mean(actual_rs[side])),
                "bottom_mean_Udotn": float(np.mean(predicted_rs)),
                "bottom_mean_actual_dn_dt": float(np.mean(actual_rs)),
                "center_minus_side_Udotn": float(np.mean(predicted_rs[center]) - np.mean(predicted_rs[side])),
                "center_minus_side_actual": float(np.mean(actual_rs[center]) - np.mean(actual_rs[side])),
                "center_inward_speed_from_U": float(-np.mean(predicted_rs[center])),
                "center_inward_speed_actual": float(-np.mean(actual_rs[center])),
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(args.out)
    print("time center_Udotn center_actual side_Udotn side_actual center-side_U center-side_actual inward_center_actual")
    for row in rows:
        print(
            f"{row['time']:.1f} "
            f"{row['center_Udotn']:+.5f} "
            f"{row['center_actual_dn_dt']:+.5f} "
            f"{row['side_Udotn']:+.5f} "
            f"{row['side_actual_dn_dt']:+.5f} "
            f"{row['center_minus_side_Udotn']:+.5f} "
            f"{row['center_minus_side_actual']:+.5f} "
            f"{row['center_inward_speed_actual']:+.5f}"
        )


if __name__ == "__main__":
    main()
