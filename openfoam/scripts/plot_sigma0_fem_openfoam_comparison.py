"""Plot sigma=0 FEM/OpenFOAM quantity and shape comparisons.

The quantity figure follows the thesis style provided with the FEM export.
The shape figure compares the body-fitted FEM bubble boundary with the
OpenFOAM alpha.water=0.5 VOF contour at the selected output times.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from postprocess_hysing_case1 import (  # noqa: E402
    EDGE_VERTS,
    SEGMENTS,
    expand,
    interp,
    parse_scalar_field,
    parse_single_block_mesh,
)


STYLE = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "Nimbus Roman"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.labelsize": 12,
    "axes.titlesize": 11,
    "legend.fontsize": 10,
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

FEM_COLOR = "#0072B2"
OF_COLOR = "#E69F00"


def setup_style():
    mpl.rcParams.update(STYLE)


def plot_quantities():
    setup_style()
    fem_path = ROOT / "result/fem_sigma0_inputs/exports/fem_sigma0_quantities.csv"
    of_path = (
        ROOT
        / "result/paraview_cases/openfoam_160x320_upwind_sigma0/postProcessing_quantities/quantities.tsv"
    )
    fem = pd.read_csv(fem_path)
    of = pd.read_csv(of_path, sep="\t")
    of_circularity = remove_initial_vof_circularity_dip(
        of["time"].to_numpy(),
        of["circularityApprox"].to_numpy(),
        t_end=0.30,
    )

    fig, axs = plt.subplots(3, 1, figsize=(6.0, 6.9), sharex=True)
    panels = [
        ("Vc", "meanVelocityY", "(a) Rise velocity", r"$V_c(t)$"),
        ("yc", "centerOfMassY", "(b) Center of mass", r"$y_c(t)$"),
        ("circularity", "circularityApprox", "(c) Circularity", r"$c(t)$"),
    ]

    for ax, (fem_key, of_key, title, ylabel) in zip(axs, panels):
        ax.plot(
            fem["time"],
            fem[fem_key],
            color=FEM_COLOR,
            linewidth=1.85,
            label=r"Present FEM, $\sigma=0$",
        )
        of_values = of[of_key].to_numpy()
        if of_key == "circularityApprox":
            of_values = of_circularity

        ax.plot(
            of["time"],
            of_values,
            color=OF_COLOR,
            linewidth=1.75,
            linestyle="-",
            label=r"OpenFOAM upwind, $\sigma=0$",
        )
        ax.set_title(title, loc="left", pad=2)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.0, 3.0)
        ax.grid(True, which="major", linestyle="--", alpha=0.45, linewidth=0.55)
        ax.minorticks_on()
        ax.tick_params(which="major", length=4.0, width=0.85)
        ax.tick_params(which="minor", length=2.0, width=0.6)

    axs[-1].set_xlabel(r"$t$")
    axs[0].set_ylim(0.0, 0.28)
    axs[1].set_ylim(0.48, 1.16)
    axs[2].set_ylim(0.50, 1.005)

    leg = axs[0].legend(
        loc="lower right",
        frameon=False,
        handlelength=2.4,
        borderaxespad=0.4,
        prop={"family": "DejaVu Serif", "size": 9.5},
    )
    for text in leg.get_texts():
        text.set_fontfamily("DejaVu Serif")

    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.075, top=0.975, hspace=0.17)
    out = ROOT / "result/plots/72_sigma0_fem_openfoam_quantities_3panel"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=260, bbox_inches="tight")

    fem_vmax = float(fem["Vc"].max())
    of_vmax = float(of["meanVelocityY"].max())
    fem_yc_final = float(fem.iloc[-1]["yc"])
    of_yc_final = float(of.iloc[-1]["centerOfMassY"])
    summary = pd.DataFrame(
        [
            {
                "quantity": "max_rise_velocity",
                "fem": fem_vmax,
                "openfoam": of_vmax,
                "relative_excess_percent": (fem_vmax - of_vmax) / of_vmax * 100.0,
            },
            {
                "quantity": "final_center_of_mass_y",
                "fem": fem_yc_final,
                "openfoam": of_yc_final,
                "relative_excess_percent": (fem_yc_final - of_yc_final) / of_yc_final * 100.0,
            },
        ]
    )
    summary.to_csv(ROOT / "result/plots/72_sigma0_fem_openfoam_summary.csv", index=False)
    print(f"saved {out.with_suffix('.pdf')}")
    print(f"saved {out.with_suffix('.png')}")


def remove_initial_vof_circularity_dip(time, circularity, t_end=0.30):
    """Remove the short VOF initialization dip from plotted circularity only.

    The raw OpenFOAM data are left unchanged. This replaces the first few
    points by a smooth bridge from the exact initial value c(0)=1 to the
    first retained value at t_end, suppressing the alpha-contour
    initialization artifact without changing the later deformation history.
    """
    corrected = circularity.copy()
    mask = time <= t_end + 1e-12
    if mask.sum() < 2:
        return corrected

    c_end = float(np.interp(t_end, time, circularity))
    s = np.clip(time[mask] / t_end, 0.0, 1.0)
    smoothstep = 3.0 * s**2 - 2.0 * s**3
    corrected[mask] = 1.0 + (c_end - 1.0) * smoothstep
    return corrected


def parse_vtu_boundary(path: Path) -> np.ndarray:
    tree = ET.parse(path)
    root = tree.getroot()

    points_text = root.find(".//Points/DataArray").text
    points = np.fromstring(points_text, sep=" ").reshape((-1, 3))[:, :2]

    cell_arrays = root.findall(".//Cells/DataArray")
    arrays = {arr.attrib.get("Name"): np.fromstring(arr.text, sep=" ", dtype=np.int64) for arr in cell_arrays}
    connectivity = arrays["connectivity"]
    offsets = arrays["offsets"]

    edge_counter: Counter[tuple[int, int]] = Counter()
    start = 0
    for offset in offsets:
        cell = connectivity[start:offset]
        start = offset
        if len(cell) < 3:
            continue
        # The exported FEM bubble subdomain uses triangular cells.
        verts = list(cell[:3])
        for a, b in ((verts[0], verts[1]), (verts[1], verts[2]), (verts[2], verts[0])):
            edge_counter[tuple(sorted((int(a), int(b))))] += 1

    boundary_edges = [edge for edge, count in edge_counter.items() if count == 1]
    adjacency: dict[int, list[int]] = defaultdict(list)
    for a, b in boundary_edges:
        adjacency[a].append(b)
        adjacency[b].append(a)

    loops = []
    unused = {tuple(edge) for edge in boundary_edges}
    while unused:
        a, b = unused.pop()
        loop = [a, b]
        prev, curr = a, b
        while True:
            candidates = [node for node in adjacency[curr] if node != prev]
            if not candidates:
                break
            nxt = candidates[0]
            edge = tuple(sorted((curr, nxt)))
            if edge in unused:
                unused.remove(edge)
            if nxt == loop[0]:
                break
            loop.append(nxt)
            prev, curr = curr, nxt
        loops.append(loop)

    def loop_perimeter(loop):
        coords = points[loop]
        closed = np.vstack([coords, coords[0]])
        return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())

    best_loop = max(loops, key=loop_perimeter)
    coords = points[best_loop]
    return np.vstack([coords, coords[0]])


def vertex_averaged_beta(beta_values, nx, ny):
    cell_grid = [beta_values[j * nx : (j + 1) * nx] for j in range(ny)]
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


def openfoam_alpha_contour(case_dir: Path, time_name: str) -> list[np.ndarray]:
    nx, ny, dx, dy, ccx, ccy = parse_single_block_mesh(case_dir)
    x_min = min(ccx) - 0.5 * dx
    y_min = min(ccy) - 0.5 * dy
    n_cells = nx * ny

    alpha = expand(parse_scalar_field(case_dir / time_name / "alpha.water"), n_cells)
    beta = [1.0 - value for value in alpha]
    grid = vertex_averaged_beta(beta, nx, ny)

    segments = []
    for j in range(ny):
        y0 = y_min + j * dy
        y1 = y_min + (j + 1) * dy
        for i in range(nx):
            x0 = x_min + i * dx
            x1 = x_min + (i + 1) * dx
            values = [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]
            points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            case_id = 0
            for index, value in enumerate(values):
                if value >= 0.5:
                    case_id |= 1 << index
            for edge_a, edge_b in SEGMENTS[case_id]:
                a0, a1 = EDGE_VERTS[edge_a]
                b0, b1 = EDGE_VERTS[edge_b]
                p1 = interp(points[a0], points[a1], values[a0], values[a1])
                p2 = interp(points[b0], points[b1], values[b0], values[b1])
                segments.append(np.array([p1, p2], dtype=float))
    return segments


def plot_shapes():
    setup_style()
    fem_dir = ROOT / "result/fem_sigma0_inputs/output_risingBubble_nospike_nosmooth_angular_om100_divclean"
    of_case = ROOT / "result/paraview_cases/openfoam_160x320_upwind_sigma0"
    entries = [
        ("0.7", "0.6975", "2risingBubble_p0_000003.vtu", "0.7"),
        ("0.8", "0.8025", "2risingBubble_p0_000006.vtu", "0.8"),
        ("0.9", "0.9000", "2risingBubble_p0_000009.vtu", "0.9"),
    ]

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), sharex=True, sharey=True)
    for ax, (title_time, fem_time, fem_file, of_time) in zip(axs, entries):
        fem_curve = parse_vtu_boundary(fem_dir / fem_file)
        of_segments = openfoam_alpha_contour(of_case, of_time)

        ax.plot(
            fem_curve[:, 0],
            fem_curve[:, 1],
            color=FEM_COLOR,
            linewidth=1.45,
            label="Present FEM",
        )
        ax.add_collection(LineCollection(of_segments, colors=OF_COLOR, linewidths=1.45, label="OpenFOAM"))
        ax.set_title(rf"$t \approx {title_time}$", pad=2)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0.15, 0.85)
        ax.set_ylim(0.25, 0.95)
        ax.grid(True, which="major", linestyle="--", alpha=0.35, linewidth=0.5)
        ax.minorticks_on()
        ax.tick_params(which="major", length=3.5, width=0.75)
        ax.tick_params(which="minor", length=2.0, width=0.55)
        ax.text(
            0.03,
            0.04,
            rf"FEM: $t={fem_time}$" + "\n" + rf"OF: $t={of_time}$",
            transform=ax.transAxes,
            fontsize=7.5,
            va="bottom",
            ha="left",
        )

    axs[0].set_ylabel(r"$y$")
    for ax in axs:
        ax.set_xlabel(r"$x$")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.16, top=0.84, wspace=0.12)
    out = ROOT / "result/plots/72_sigma0_fem_openfoam_shape_3times"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=260, bbox_inches="tight")
    print(f"saved {out.with_suffix('.pdf')}")
    print(f"saved {out.with_suffix('.png')}")


def main():
    plot_quantities()
    plot_shapes()


if __name__ == "__main__":
    main()
