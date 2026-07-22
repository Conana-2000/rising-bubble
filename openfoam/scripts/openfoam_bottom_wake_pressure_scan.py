"""Bottom wake pressure scan for OpenFOAM rising-bubble cases.

This mirrors the FEM wake-scan diagnostic:

* find the bottom of the alpha.water=0.5 bubble contour
* define horizontal scan lines below the bubble bottom at r*h
* sample p_rgh along each line at uniform x locations
* compute center-side dynamic pressure contrast on each line

Because each scan line has constant y, the hydrostatic correction is constant
along that line.  OpenFOAM already writes p_rgh, so the sampled variation is the
dynamic/wake pressure variation used for comparison.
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


def bubble_bottom_anchor(contour: np.ndarray, fraction: float) -> tuple[float, float, float]:
    points = contour[:-1] if np.linalg.norm(contour[0] - contour[-1]) < 1.0e-12 else contour
    y_min = float(np.min(points[:, 1]))
    span_y = float(np.max(points[:, 1]) - np.min(points[:, 1]))
    threshold = y_min + fraction * span_y
    bottom_band = points[points[:, 1] < threshold]
    x_min = float(np.min(bottom_band[:, 0]))
    x_max = float(np.max(bottom_band[:, 0]))
    x_center = 0.5 * (x_min + x_max)
    radius = 0.5 * (x_max - x_min)
    return y_min, x_center, radius


def scan_one_time(
    diag,
    case_dir: Path,
    t: float,
    nx: int,
    ny: int,
    h: float,
    depths: np.ndarray,
    n_x: int,
    bottom_fraction: float,
    x_extent: float,
    center_frac: float,
    side_frac: float,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_centers = (np.arange(nx) + 0.5) / nx
    y_centers = (np.arange(ny) + 0.5) * 2.0 / ny
    x_grid, y_grid = np.meshgrid(x_centers, y_centers)

    alpha, _, _, p_rgh = diag.read_time_fields(case_dir, t, nx, ny, "p_rgh")
    contour = diag.extract_contour(x_grid, y_grid, alpha)
    y_b_min, x_b_center, radius = bubble_bottom_anchor(contour, bottom_fraction)

    xs = np.linspace(x_b_center - x_extent * radius, x_b_center + x_extent * radius, n_x)
    xi = (xs - x_b_center) / radius
    center_mask = np.abs(xi) < center_frac
    side_mask = (np.abs(xi) > side_frac) & (np.abs(xi) < x_extent * 0.95)
    p_interp = diag.interpolator(x_centers, y_centers, p_rgh)

    y_lines = y_b_min - depths * h
    curves = np.zeros((len(depths), n_x))
    row: dict[str, float] = {
        "time": float(t),
        "y_b_min": y_b_min,
        "x_b_center": x_b_center,
        "R_b": radius,
    }

    for k, (depth, y_line) in enumerate(zip(depths, y_lines)):
        points = np.column_stack([np.full(n_x, y_line), xs])
        values = p_interp(points)
        curves[k] = values
        values_rel = values - np.mean(values)

        center_mean = float(np.mean(values[center_mask]))
        side_mean = float(np.mean(values[side_mask]))
        row[f"p_dyn_amp_r{depth:g}h"] = float(np.max(values) - np.min(values))
        row[f"p_dyn_max_r{depth:g}h"] = float(np.max(values))
        row[f"p_dyn_min_r{depth:g}h"] = float(np.min(values))
        row[f"p_dyn_cs_r{depth:g}h"] = center_mean - side_mean
        row[f"x_peak_r{depth:g}h"] = float(xs[np.argmax(values)])
        row[f"p_dyn_center_mean_r{depth:g}h"] = center_mean
        row[f"p_dyn_side_mean_r{depth:g}h"] = side_mean
        row[f"p_dyn_rel_center_mean_r{depth:g}h"] = float(np.mean(values_rel[center_mask]))
        row[f"p_dyn_rel_side_mean_r{depth:g}h"] = float(np.mean(values_rel[side_mask]))

    return row, xs, xi, y_lines, curves


def plot_profiles(out_dir: Path, times: list[float], depths: np.ndarray, xi_by_t, curves_by_t) -> None:
    pick_times = [times[0], times[min(2, len(times) - 1)], times[min(4, len(times) - 1)], times[-1]]
    fig, axes = plt.subplots(1, len(pick_times), figsize=(4.0 * len(pick_times), 3.5), constrained_layout=True)
    if len(pick_times) == 1:
        axes = [axes]
    for ax, t in zip(axes, pick_times):
        idx = times.index(t)
        xi = xi_by_t[idx]
        curves = curves_by_t[idx]
        for depth, values in zip(depths, curves):
            ax.plot(xi, values - np.mean(values), lw=1.4, label=f"{depth:g}h")
        ax.axhline(0.0, color="0.4", lw=0.8)
        ax.axvspan(-0.2, 0.2, color="0.2", alpha=0.08)
        ax.set_title(f"t={t:g}")
        ax.set_xlabel(r"$\xi=(x-x_b)/R_b$")
        ax.set_ylabel(r"$p_{rgh}-\overline{p_{rgh}}$")
        ax.grid(True, alpha=0.25)
    axes[0].legend(title="depth", fontsize=8)
    fig.suptitle("OpenFOAM bottom wake pressure profiles")
    fig.savefig(out_dir / "openfoam_wake_pressure_profiles.png", dpi=220)
    plt.close(fig)


def plot_timeseries(out_dir: Path, rows: list[dict[str, float]], depths: np.ndarray) -> None:
    times = np.array([row["time"] for row in rows])
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    for depth in depths:
        vals = np.array([row[f"p_dyn_cs_r{depth:g}h"] for row in rows])
        ax.plot(times, vals, marker="o", lw=1.5, label=f"{depth:g}h")
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.axhline(-62.5, color="0.4", lw=1.0, ls="--", label=r"$-\rho V_c^2$ ref")
    ax.set_xlabel("time")
    ax.set_ylabel("center-side p_rgh contrast")
    ax.set_title("OpenFOAM bottom wake pressure center-side contrast")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(out_dir / "openfoam_wake_pressure_cs_timeseries.png", dpi=220)
    plt.close(fig)


def plot_depth_profile(out_dir: Path, rows: list[dict[str, float]], depths: np.ndarray, times: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)
    pick_times = [times[0], times[min(2, len(times) - 1)], times[min(4, len(times) - 1)], times[-1]]
    rows_by_time = {row["time"]: row for row in rows}
    for t in pick_times:
        row = rows_by_time[t]
        vals = [row[f"p_dyn_cs_r{depth:g}h"] for depth in depths]
        ax.plot(depths, vals, marker="o", lw=1.5, label=f"t={t:g}")
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.set_xlabel("depth below bubble bottom / h")
    ax.set_ylabel("center-side p_rgh contrast")
    ax.set_title("OpenFOAM wake pressure depth profile")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "openfoam_wake_pressure_cs_depth_profile.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path("result/paraview_cases/openfoam_160x320_upwind_sigma0"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("result/plots/openfoam_wake_scan"))
    parser.add_argument("--nx", type=int, default=160)
    parser.add_argument("--ny", type=int, default=320)
    parser.add_argument("--h", type=float, default=1.0 / 160.0)
    parser.add_argument("--depths", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 3.0, 5.0])
    parser.add_argument("--times", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    parser.add_argument("--n-x", type=int, default=200)
    parser.add_argument("--bottom-fraction", type=float, default=0.20)
    parser.add_argument("--x-extent", type=float, default=1.0)
    parser.add_argument("--center-frac", type=float, default=0.20)
    parser.add_argument("--side-frac", type=float, default=0.55)
    args = parser.parse_args()

    diag = load_diag_module()
    depths = np.array(args.depths, dtype=float)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    xs_by_t = []
    xi_by_t = []
    y_lines_by_t = []
    curves_by_t = []
    for t in args.times:
        row, xs, xi, y_lines, curves = scan_one_time(
            diag,
            args.case_dir,
            t,
            args.nx,
            args.ny,
            args.h,
            depths,
            args.n_x,
            args.bottom_fraction,
            args.x_extent,
            args.center_frac,
            args.side_frac,
        )
        rows.append(row)
        xs_by_t.append(xs)
        xi_by_t.append(xi)
        y_lines_by_t.append(y_lines)
        curves_by_t.append(curves)

    summary_path = args.out_dir / "openfoam_wake_pressure_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    np.savez(
        args.out_dir / "openfoam_wake_pressure_scan.npz",
        times=np.array(args.times),
        depths_h=depths,
        xs=np.array(xs_by_t),
        xi=np.array(xi_by_t),
        y_lines=np.array(y_lines_by_t),
        p_rgh_curves=np.array(curves_by_t),
    )

    plot_profiles(args.out_dir, args.times, depths, xi_by_t, curves_by_t)
    plot_timeseries(args.out_dir, rows, depths)
    plot_depth_profile(args.out_dir, rows, depths, args.times)

    print(summary_path)
    print("time " + " ".join([f"cs_{d:g}h" for d in depths]))
    for row in rows:
        vals = " ".join([f"{row[f'p_dyn_cs_r{d:g}h']:+.3f}" for d in depths])
        print(f"{row['time']:.2f} {vals}")


if __name__ == "__main__":
    main()
