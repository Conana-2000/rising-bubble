"""Compare OpenFOAM interface motion predicted by U with the next alpha contour.

The case is a 2-D structured OpenFOAM rising-bubble run.  For selected times,
the script extracts the alpha.water=0.5 contour, advects that contour one
output interval using the local velocity U, and compares it with the actual
alpha.water=0.5 contour at the next output time.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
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


def read_fields(case_dir: Path, t: float, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    folder = case_dir / time_name(t)
    size = nx * ny
    alpha = parse_scalar_field(folder / "alpha.water", size).reshape(ny, nx)
    ux, uy = parse_vector_field(folder / "U", size)
    return alpha, ux.reshape(ny, nx), uy.reshape(ny, nx)


def extract_contour(x: np.ndarray, y: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    fig, ax = plt.subplots()
    cs = ax.contour(x, y, alpha, levels=[0.5])
    plt.close(fig)
    segments = cs.allsegs[0]
    if not segments:
        raise ValueError("No alpha=0.5 contour found")
    # The bubble interface is the dominant closed contour.
    return max(segments, key=len)


def contour_normals(points: np.ndarray, alpha_interp_grad: tuple[RegularGridInterpolator, RegularGridInterpolator]) -> np.ndarray:
    gx_interp, gy_interp = alpha_interp_grad
    query = np.column_stack([points[:, 1], points[:, 0]])
    normals = np.column_stack([gx_interp(query), gy_interp(query)])
    norm = np.linalg.norm(normals, axis=1)
    bad = norm < 1.0e-12
    if np.any(bad):
        tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
        fallback = np.column_stack([tangent[:, 1], -tangent[:, 0]])
        fallback_norm = np.maximum(np.linalg.norm(fallback, axis=1), 1.0e-12)
        normals[bad] = fallback[bad] / fallback_norm[bad, None]
        norm[bad] = np.linalg.norm(normals[bad], axis=1)
    return normals / norm[:, None]


def make_interpolators(
    x_centers: np.ndarray,
    y_centers: np.ndarray,
    alpha: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
) -> dict[str, RegularGridInterpolator]:
    grad_y, grad_x = np.gradient(alpha, y_centers, x_centers, edge_order=2)
    opts = dict(bounds_error=False, fill_value=None)
    return {
        "alpha": RegularGridInterpolator((y_centers, x_centers), alpha, **opts),
        "ux": RegularGridInterpolator((y_centers, x_centers), ux, **opts),
        "uy": RegularGridInterpolator((y_centers, x_centers), uy, **opts),
        "gx": RegularGridInterpolator((y_centers, x_centers), grad_x, **opts),
        "gy": RegularGridInterpolator((y_centers, x_centers), grad_y, **opts),
    }


def bottom_arc(points: np.ndarray) -> np.ndarray:
    centroid = points.mean(axis=0)
    arc = points[points[:, 1] <= centroid[1]]
    return arc[np.argsort(arc[:, 0])]


def plot_motion(
    case_dir: Path,
    out_dir: Path,
    times: list[float],
    dt: float,
    nx: int,
    ny: int,
    display_scale: float,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    x_centers = (np.arange(nx) + 0.5) / nx
    y_centers = (np.arange(ny) + 0.5) * 2.0 / ny
    x_grid, y_grid = np.meshgrid(x_centers, y_centers)

    fig_shape, axes_shape = plt.subplots(2, 5, figsize=(17, 6.2), constrained_layout=True)
    fig_disp, axes_disp = plt.subplots(2, 5, figsize=(17, 6.2), constrained_layout=True)

    for ax_shape, ax_disp, t in zip(axes_shape.flat, axes_disp.flat, times):
        alpha, ux, uy = read_fields(case_dir, t, nx, ny)
        alpha_next, _, _ = read_fields(case_dir, t + dt, nx, ny)

        contour = extract_contour(x_grid, y_grid, alpha)
        contour_next = extract_contour(x_grid, y_grid, alpha_next)

        interps = make_interpolators(x_centers, y_centers, alpha, ux, uy)
        query = np.column_stack([contour[:, 1], contour[:, 0]])
        vel = np.column_stack([interps["ux"](query), interps["uy"](query)])
        predicted = contour + display_scale * dt * vel
        nearest = contour_next[cKDTree(contour_next).query(contour)[1]]
        actual_scaled = contour + display_scale * (nearest - contour)

        ax_shape.plot(contour[:, 0], contour[:, 1], color="0.65", lw=1.2, label="old")
        ax_shape.plot(predicted[:, 0], predicted[:, 1], color="#1f77b4", lw=1.5, label="predicted by U")
        ax_shape.plot(actual_scaled[:, 0], actual_scaled[:, 1], color="#d62728", lw=1.2, ls="--", label="actual shift")
        ax_shape.set_title(f"t={t:.1f} to {t + dt:.2f}")
        ax_shape.set_aspect("equal")
        ax_shape.set_xlim(0.18, 0.82)
        ax_shape.set_ylim(0.35, 1.35)
        ax_shape.grid(True, alpha=0.25)

        normals = contour_normals(contour, (interps["gx"], interps["gy"]))
        predicted_dn = display_scale * np.einsum("ij,ij->i", vel, normals) * dt
        actual_dn = display_scale * np.einsum("ij,ij->i", nearest - contour, normals)

        arc = bottom_arc(np.column_stack([contour[:, 0], contour[:, 1], predicted_dn, actual_dn]))
        s = np.linspace(0.0, 1.0, len(arc))
        ax_disp.plot(s, arc[:, 2], color="#1f77b4", lw=1.5, label=r"$U\cdot n\,\Delta t$")
        ax_disp.plot(s, arc[:, 3], color="#d62728", lw=1.2, ls="--", label="actual normal shift")
        ax_disp.axhline(0.0, color="0.4", lw=0.8)
        ax_disp.set_title(f"t={t:.1f}")
        ax_disp.grid(True, alpha=0.25)
        ax_disp.set_xlabel("bottom arc coordinate")
        ax_disp.set_ylabel("normal displacement")

    axes_shape.flat[0].legend(loc="upper right", fontsize=8)
    axes_disp.flat[0].legend(loc="best", fontsize=8)
    fig_shape.suptitle(
        f"OpenFOAM predicted vs actual alpha=0.5 interface motion, display scale={display_scale:g}",
        fontsize=15,
    )
    fig_disp.suptitle(
        f"OpenFOAM bottom-interface normal displacement diagnostic, display scale={display_scale:g}",
        fontsize=15,
    )

    scale_tag = f"scale{display_scale:g}".replace(".", "p")
    fig_shape.savefig(out_dir / f"openfoam_predicted_vs_actual_interface_shapes_{scale_tag}.png", dpi=220)
    fig_disp.savefig(out_dir / f"openfoam_predicted_vs_actual_normal_displacement_{scale_tag}.png", dpi=220)
    plt.close(fig_shape)
    plt.close(fig_disp)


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
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument(
        "--display-scale",
        type=float,
        default=12.5,
        help="Visualization-only displacement magnification. 12.5 with OpenFOAM dt=0.02 matches FEM scale=25 with dt=0.01.",
    )
    parser.add_argument(
        "--times",
        type=float,
        nargs="+",
        default=[0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
    )
    args = parser.parse_args()
    plot_motion(args.case_dir, args.out_dir, args.times, args.dt, args.nx, args.ny, args.display_scale)


if __name__ == "__main__":
    main()
