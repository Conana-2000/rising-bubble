"""Compare bottom-interface velocity-predicted displacement at t~0.8.

FEM data are read from the exported CSV containing bottom interface
points, normals and 10*dt predicted positions. OpenFOAM data are
computed from the alpha.water=0.5 contour and the cell-centred U field.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from postprocess_hysing_case1 import (  # noqa: E402
    EDGE_VERTS,
    SEGMENTS,
    expand,
    interp,
    parse_scalar_field,
    parse_single_block_mesh,
    parse_vector_field,
)


STYLE = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "Nimbus Roman"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.labelsize": 12,
    "axes.titlesize": 11,
    "legend.fontsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

FEM_COLOR = "#9e1f1f"
OF_COLOR = "#2166ac"
PRED_COLOR = "#222222"


def setup_style():
    mpl.rcParams.update(STYLE)


def sort_curve(points: np.ndarray) -> np.ndarray:
    center = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    return points[np.argsort(angle)]


def vertex_averaged(values, nx, ny):
    cell_grid = [values[j * nx : (j + 1) * nx] for j in range(ny)]
    vertex_grid = []
    for j in range(ny + 1):
        row = []
        for i in range(nx + 1):
            samples = []
            for jj in (j - 1, j):
                for ii in (i - 1, i):
                    if 0 <= ii < nx and 0 <= jj < ny:
                        samples.append(cell_grid[jj][ii])
            row.append(sum(samples) / len(samples))
        vertex_grid.append(row)
    return vertex_grid


def openfoam_contour_points(case_dir: Path, time_name: str):
    nx, ny, dx, dy, ccx, ccy = parse_single_block_mesh(case_dir)
    x_min = min(ccx) - 0.5 * dx
    y_min = min(ccy) - 0.5 * dy
    n_cells = nx * ny

    alpha = expand(parse_scalar_field(case_dir / time_name / "alpha.water"), n_cells)
    velocity = expand(parse_vector_field(case_dir / time_name / "U"), n_cells)
    beta = [1.0 - value for value in alpha]
    grid = vertex_averaged(beta, nx, ny)

    records = []
    for j in range(ny):
        y0 = y_min + j * dy
        y1 = y_min + (j + 1) * dy
        for i in range(nx):
            x0 = x_min + i * dx
            x1 = x_min + (i + 1) * dx
            values = [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            case_id = 0
            for index, value in enumerate(values):
                if value >= 0.5:
                    case_id |= 1 << index

            for edge_a, edge_b in SEGMENTS[case_id]:
                segment_points = []
                for edge in (edge_a, edge_b):
                    a0, a1 = EDGE_VERTS[edge]
                    segment_points.append(interp(corners[a0], corners[a1], values[a0], values[a1]))

                cell_id = j * nx + i
                ux, uy, _ = velocity[cell_id]
                for px, py in segment_points:
                    records.append((px, py, ux, uy))

    data = pd.DataFrame(records, columns=["x", "y", "ux", "uy"]).drop_duplicates(["x", "y"])
    return data


def bottom_subset(points: pd.DataFrame, fraction=0.30):
    y_min = points["y"].min()
    y_max = points["y"].max()
    threshold = y_min + fraction * (y_max - y_min)
    subset = points[points["y"] <= threshold].copy()
    return subset


def compute_openfoam_prediction(case_dir: Path, time_name="0.8", dt=0.01, scale=10.0):
    contour = openfoam_contour_points(case_dir, time_name)
    bottom = bottom_subset(contour, fraction=0.30)
    pts = bottom[["x", "y"]].to_numpy()
    ordered = sort_curve(pts)

    # Match velocity records back by nearest point; this is only used for a
    # local visualization of deformation tendency.
    all_pts = bottom[["x", "y"]].to_numpy()
    all_u = bottom[["ux", "uy"]].to_numpy()
    indices = [int(np.argmin(np.sum((all_pts - p) ** 2, axis=1))) for p in ordered]
    vel = all_u[indices]

    center = contour[["x", "y"]].mean().to_numpy()
    normals = ordered - center
    norms = np.linalg.norm(normals, axis=1)
    normals = normals / np.maximum(norms[:, None], 1e-14)
    # At the bottom this radial normal points outward from the gas bubble.
    u_n = np.sum(vel * normals, axis=1)
    pred = ordered + scale * dt * u_n[:, None] * normals
    return ordered, pred


def load_fem_prediction(csv_path: Path, target_time=0.8):
    data = pd.read_csv(csv_path)
    subset = data[(np.isclose(data["target_time"], target_time)) & (data["bottom_mask"] == 1)].copy()
    base = subset[["x", "y"]].to_numpy()
    pred = subset[["x_pred_10dt", "y_pred_10dt"]].to_numpy()
    order = np.argsort(base[:, 0])
    return base[order], pred[order]


def main():
    setup_style()
    fem_csv = ROOT / "result/fem_sigma0_inputs/fem_bottom_velocity_prediction_t070809.csv"
    if not fem_csv.exists():
        # The source lives outside the workspace; copy it once before running
        # if needed.
        raise FileNotFoundError(f"Missing FEM prediction CSV: {fem_csv}")

    of_case = ROOT / "result/paraview_cases/openfoam_160x320_upwind_sigma0"
    fem_base, fem_pred = load_fem_prediction(fem_csv, target_time=0.8)
    of_base, of_pred = compute_openfoam_prediction(of_case, time_name="0.8", dt=0.01, scale=10.0)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.75), sharex=True, sharey=True)
    specs = [
        (axs[0], "Present FEM", fem_base, fem_pred, FEM_COLOR),
        (axs[1], "OpenFOAM upwind", of_base, of_pred, OF_COLOR),
    ]

    for ax, title, base, pred, color in specs:
        ax.plot(base[:, 0], base[:, 1], color=color, linewidth=1.7, label="interface at $t\\approx0.8$")
        ax.plot(pred[:, 0], pred[:, 1], color=PRED_COLOR, linewidth=1.4, linestyle="--", label=r"predicted, $10\Delta t u_n$")
        for idx in np.linspace(0, len(base) - 1, 13, dtype=int):
            ax.plot([base[idx, 0], pred[idx, 0]], [base[idx, 1], pred[idx, 1]], color="0.55", linewidth=0.45)
        ax.set_title(title, pad=3)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, which="major", linestyle="--", alpha=0.35, linewidth=0.5)
        ax.minorticks_on()
        ax.tick_params(which="major", length=3.5, width=0.75)
        ax.tick_params(which="minor", length=2.0, width=0.55)
        ax.set_xlabel(r"$x$")

    axs[0].set_ylabel(r"$y$")
    axs[0].set_xlim(0.25, 0.75)
    axs[0].set_ylim(0.35, 0.50)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
        handlelength=2.4,
        columnspacing=1.8,
        prop={"family": "DejaVu Serif", "size": 11},
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.83, wspace=0.12)

    out = ROOT / "result/plots/bottom_velocity_prediction_comparison_t08"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=260, bbox_inches="tight")
    print(f"saved {out.with_suffix('.pdf')}")
    print(f"saved {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
