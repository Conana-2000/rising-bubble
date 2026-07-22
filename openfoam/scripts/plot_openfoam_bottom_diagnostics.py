"""OpenFOAM bottom-interface diagnostics for rising bubble cases.

This script extracts the alpha.water=0.5 interface from a structured 2-D
OpenFOAM case, samples fields along the bottom half of the interface, and
plots:

* relative normal velocity, u_n' = u_n - mean(u_n)
* relative pressure, p' = p - mean(p)
* vorticity field at a selected time with alpha=0.5 contour overlay
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def time_name(t: float) -> str:
    return f"{t:.8f}".rstrip("0").rstrip(".")


def parse_scalar_field(path: Path, expected_size: int) -> np.ndarray:
    text = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        re.S,
    )
    if not m:
        raise ValueError(f"Could not parse scalar internalField in {path}")
    count = int(m.group(1))
    values = np.fromstring(m.group(2), sep="\n")
    if count != expected_size or values.size != expected_size:
        raise ValueError(f"Unexpected scalar size in {path}: {values.size} / {count}")
    return values


def parse_vector_field(path: Path, expected_size: int) -> tuple[np.ndarray, np.ndarray]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        re.S,
    )
    if not m:
        raise ValueError(f"Could not parse vector internalField in {path}")
    count = int(m.group(1))
    triples = re.findall(
        r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)",
        m.group(2),
    )
    if count != expected_size or len(triples) != expected_size:
        raise ValueError(f"Unexpected vector size in {path}: {len(triples)} / {count}")
    arr = np.asarray(triples, dtype=float)
    return arr[:, 0], arr[:, 1]


def read_time_fields(
    case_dir: Path,
    t: float,
    nx: int,
    ny: int,
    pressure_field: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    folder = case_dir / time_name(t)
    size = nx * ny
    alpha = parse_scalar_field(folder / "alpha.water", size).reshape(ny, nx)
    ux, uy = parse_vector_field(folder / "U", size)
    p = parse_scalar_field(folder / pressure_field, size).reshape(ny, nx)
    return alpha, ux.reshape(ny, nx), uy.reshape(ny, nx), p


def extract_contour(x_grid: np.ndarray, y_grid: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    fig, ax = plt.subplots()
    cs = ax.contour(x_grid, y_grid, alpha, levels=[0.5])
    plt.close(fig)
    segments = cs.allsegs[0]
    if not segments:
        raise ValueError("No alpha.water=0.5 contour found")
    return max(segments, key=len)


def interpolator(x_centers: np.ndarray, y_centers: np.ndarray, field: np.ndarray) -> RegularGridInterpolator:
    return RegularGridInterpolator(
        (y_centers, x_centers),
        field,
        bounds_error=False,
        fill_value=None,
    )


def alpha_gradient_interpolators(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    alpha: np.ndarray,
) -> tuple[RegularGridInterpolator, RegularGridInterpolator]:
    grad_y, grad_x = np.gradient(alpha, y_centers, x_centers, edge_order=2)
    return interpolator(x_centers, y_centers, grad_x), interpolator(x_centers, y_centers, grad_y)


def arc_length(points: np.ndarray) -> np.ndarray:
    ds = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.r_[0.0, np.cumsum(ds)]


def resample_points_and_values(
    points: np.ndarray,
    values: np.ndarray,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    s = arc_length(points)
    if s[-1] <= 0.0:
        raise ValueError("Degenerate interface arc")
    target = np.linspace(0.0, 1.0, n)
    points_rs = np.column_stack(
        [
            np.interp(target, s / s[-1], points[:, 0]),
            np.interp(target, s / s[-1], points[:, 1]),
        ]
    )
    values_rs = np.interp(target, s / s[-1], values)
    return points_rs, values_rs


def resample_points(points: np.ndarray, n: int) -> np.ndarray:
    values = np.zeros(len(points))
    points_rs, _ = resample_points_and_values(points, values, n)
    return points_rs


def bottom_segment(contour: np.ndarray, fraction: float) -> np.ndarray:
    points = contour[:-1] if np.linalg.norm(contour[0] - contour[-1]) < 1.0e-12 else contour
    center_y = np.mean(points[:, 1])
    span_y = np.max(points[:, 1]) - np.min(points[:, 1])
    threshold = center_y - fraction * span_y
    mask = points[:, 1] <= threshold
    if not np.any(mask):
        raise ValueError("No bottom interface segment found")

    doubled = np.r_[mask, mask]
    runs: list[tuple[int, int]] = []
    i = 0
    n = len(mask)
    while i < 2 * n:
        if not doubled[i]:
            i += 1
            continue
        j = i
        while j < 2 * n and doubled[j]:
            j += 1
        if i < n:
            runs.append((i, min(j, i + n)))
        i = j
    start, end = max(runs, key=lambda item: item[1] - item[0])
    idx = np.arange(start, end) % n
    return points[idx]


def bottom_centered_coordinate(points: np.ndarray) -> np.ndarray:
    s = arc_length(points)
    bottom_idx = int(np.argmin(points[:, 1]))
    signed = s - s[bottom_idx]
    if np.mean(points[signed < 0.0, 0]) > np.mean(points[signed > 0.0, 0]):
        signed *= -1.0
    denom = np.max(np.abs(signed))
    return signed / denom if denom > 0.0 else signed


def bottom_arc_data(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    alpha: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    p: np.ndarray,
    bottom_fraction: float,
    n_samples: int,
    oversample_factor: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    contour = extract_contour(x_grid, y_grid, alpha)
    bottom = bottom_segment(contour, bottom_fraction)
    bottom = resample_points(bottom, n_samples * oversample_factor)

    query = np.column_stack([bottom[:, 1], bottom[:, 0]])
    gx_i, gy_i = alpha_gradient_interpolators(x_centers, y_centers, alpha)
    normals = np.column_stack([gx_i(query), gy_i(query)])
    norm = np.maximum(np.linalg.norm(normals, axis=1), 1.0e-14)
    normals = normals / norm[:, None]
    # Enforce bubble-outward orientation on the bottom: outward points downward.
    if np.mean(normals[:, 1]) > 0.0:
        normals *= -1.0

    ux_i = interpolator(x_centers, y_centers, ux)(query)
    uy_i = interpolator(x_centers, y_centers, uy)(query)
    p_i = interpolator(x_centers, y_centers, p)(query)

    un = ux_i * normals[:, 0] + uy_i * normals[:, 1]
    mean_un = float(np.mean(un))
    un_prime = un - np.mean(un)
    p_prime = p_i - np.mean(p_i)

    bottom_rs, un_prime_rs = resample_points_and_values(bottom, un_prime, n_samples)
    _, p_prime_rs = resample_points_and_values(bottom, p_prime, n_samples)
    s_centered = bottom_centered_coordinate(bottom_rs)
    order = np.argsort(s_centered)
    return s_centered[order], un_prime_rs[order], p_prime_rs[order], mean_un


def plot_bottom_curves(
    case_dir: Path,
    out_dir: Path,
    times: list[float],
    nx: int,
    ny: int,
    pressure_field: str,
    bottom_fraction: float,
    n_samples: int,
    oversample_factor: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    x_centers = (np.arange(nx) + 0.5) / nx
    y_centers = (np.arange(ny) + 0.5) * 2.0 / ny
    x_grid, y_grid = np.meshgrid(x_centers, y_centers)

    fig_un, axes_un = plt.subplots(1, len(times), figsize=(3.4 * len(times), 3.2), constrained_layout=True)
    fig_p, axes_p = plt.subplots(1, len(times), figsize=(3.4 * len(times), 3.2), constrained_layout=True)
    if len(times) == 1:
        axes_un = [axes_un]
        axes_p = [axes_p]

    curve_rows: list[dict[str, float]] = []
    summary_rows: list[dict[str, float]] = []

    for ax_un, ax_p, t in zip(axes_un, axes_p, times):
        alpha, ux, uy, p = read_time_fields(case_dir, t, nx, ny, pressure_field)
        s, un_prime, p_prime, mean_un = bottom_arc_data(
            x_centers,
            y_centers,
            x_grid,
            y_grid,
            alpha,
            ux,
            uy,
            p,
            bottom_fraction,
            n_samples,
            oversample_factor,
        )
        center = np.abs(s) < 0.1
        side = (np.abs(s) > 0.55) & (np.abs(s) < 0.85)
        center_un = float(np.mean(un_prime[center]))
        side_un = float(np.mean(un_prime[side]))
        center_p = float(np.mean(p_prime[center]))
        side_p = float(np.mean(p_prime[side]))
        summary_rows.append(
            {
                "time": float(t),
                "mean_un": mean_un,
                "center_un_prime": center_un,
                "side_un_prime": side_un,
                "center_minus_side_un_prime": center_un - side_un,
                f"center_{pressure_field}_prime": center_p,
                f"side_{pressure_field}_prime": side_p,
                f"center_minus_side_{pressure_field}_prime": center_p - side_p,
            }
        )
        for xi, un_val, p_val in zip(s, un_prime, p_prime):
            curve_rows.append(
                {
                    "time": float(t),
                    "xi": float(xi),
                    "un_prime": float(un_val),
                    f"{pressure_field}_prime": float(p_val),
                    "mean_un": mean_un,
                }
            )

        ax_un.plot(s, un_prime, color="#1f77b4", lw=1.8)
        ax_un.axhline(0.0, color="0.4", lw=0.8)
        ax_un.text(
            0.02,
            0.95,
            rf"$\overline{{u_n}}={mean_un:.3g}$",
            transform=ax_un.transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )
        ax_un.set_title(f"t={t:g}")
        ax_un.set_xlabel("bottom arc coordinate, s=0 at bottom")
        ax_un.set_ylabel(r"$u_n' = u_n-\overline{u_n}$")
        ax_un.grid(True, alpha=0.25)

        ax_p.plot(s, p_prime, color="#d62728", lw=1.8)
        ax_p.axhline(0.0, color="0.4", lw=0.8)
        ax_p.set_title(f"t={t:g}")
        ax_p.set_xlabel("bottom arc coordinate, s=0 at bottom")
        ax_p.set_ylabel(rf"${pressure_field}'$")
        ax_p.grid(True, alpha=0.25)

    fig_un.suptitle(
        f"OpenFOAM bottom-interface relative normal velocity, bottom fraction={bottom_fraction:g}",
        fontsize=14,
    )
    fig_p.suptitle(
        f"OpenFOAM bottom-interface relative dynamic pressure ({pressure_field}), bottom fraction={bottom_fraction:g}",
        fontsize=14,
    )
    fig_un.savefig(out_dir / "openfoam_bottom_un_prime_early_times.png", dpi=220)
    fig_p.savefig(out_dir / f"openfoam_bottom_{pressure_field}_prime_early_times.png", dpi=220)
    plt.close(fig_un)
    plt.close(fig_p)

    curves_path = out_dir / f"openfoam_bottom_curves_{pressure_field}_early_times.csv"
    summary_path = out_dir / f"openfoam_bottom_summary_{pressure_field}_early_times.csv"
    with curves_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        writer.writeheader()
        writer.writerows(curve_rows)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)


def plot_vorticity(
    case_dir: Path,
    out_dir: Path,
    t: float,
    nx: int,
    ny: int,
    pressure_field: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    x_centers = (np.arange(nx) + 0.5) / nx
    y_centers = (np.arange(ny) + 0.5) * 2.0 / ny
    x_grid, y_grid = np.meshgrid(x_centers, y_centers)

    alpha, ux, uy, _ = read_time_fields(case_dir, t, nx, ny, pressure_field)
    duy_dx = np.gradient(uy, x_centers, axis=1, edge_order=2)
    dux_dy = np.gradient(ux, y_centers, axis=0, edge_order=2)
    omega = duy_dx - dux_dy

    fig, ax = plt.subplots(figsize=(7.2, 5.6), constrained_layout=True)
    mask = (x_grid >= 0.15) & (x_grid <= 0.85) & (y_grid >= 0.25) & (y_grid <= 1.15)
    limit = np.nanpercentile(np.abs(omega[mask]), 98)
    pcm = ax.pcolormesh(
        x_grid,
        y_grid,
        omega,
        shading="nearest",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )
    ax.contour(x_grid, y_grid, alpha, levels=[0.5], colors="black", linewidths=1.5)
    ax.set_xlim(0.15, 0.85)
    ax.set_ylim(0.25, 1.15)
    ax.set_aspect("equal")
    ax.set_title(rf"OpenFOAM vorticity $\omega=\partial_x u_y-\partial_y u_x$, t={t:g}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(pcm, ax=ax, label="vorticity")
    fig.savefig(out_dir / f"openfoam_vorticity_t{time_name(t).replace('.', 'p')}.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=Path("result/paraview_cases/openfoam_160x320_upwind_sigma0"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("result/plots"))
    parser.add_argument("--nx", type=int, default=160)
    parser.add_argument("--ny", type=int, default=320)
    parser.add_argument("--pressure-field", choices=["p", "p_rgh"], default="p_rgh")
    parser.add_argument("--times", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 1.0])
    parser.add_argument("--vorticity-time", type=float, default=0.8)
    parser.add_argument("--bottom-fraction", type=float, default=0.20)
    parser.add_argument("--n-samples", type=int, default=360)
    parser.add_argument("--oversample-factor", type=int, default=12)
    args = parser.parse_args()

    plot_bottom_curves(
        args.case_dir,
        args.out_dir,
        args.times,
        args.nx,
        args.ny,
        args.pressure_field,
        args.bottom_fraction,
        args.n_samples,
        args.oversample_factor,
    )
    plot_vorticity(args.case_dir, args.out_dir, args.vorticity_time, args.nx, args.ny, args.pressure_field)


if __name__ == "__main__":
    main()
