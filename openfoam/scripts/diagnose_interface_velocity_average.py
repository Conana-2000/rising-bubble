import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EDGE_VERTS = {
    0: (0, 1),
    1: (1, 2),
    2: (2, 3),
    3: (3, 0),
}

SEGMENTS = {
    0: [],
    1: [(3, 0)],
    2: [(0, 1)],
    3: [(3, 1)],
    4: [(1, 2)],
    5: [(3, 2), (0, 1)],
    6: [(0, 2)],
    7: [(3, 2)],
    8: [(2, 3)],
    9: [(0, 2)],
    10: [(0, 3), (1, 2)],
    11: [(1, 2)],
    12: [(3, 1)],
    13: [(0, 1)],
    14: [(3, 0)],
    15: [],
}


def read_text(path):
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def parse_scalar_field(path):
    text = read_text(path)
    uniform = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if uniform:
        return ("uniform", float(uniform.group(1).strip()))

    match = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        re.S,
    )
    if not match:
        raise RuntimeError(f"Could not parse scalar field: {path}")
    count = int(match.group(1))
    values = np.fromstring(match.group(2), sep=" ")
    if len(values) != count:
        raise RuntimeError(f"Scalar field length mismatch in {path}: {len(values)} vs {count}")
    return ("list", values)


def parse_vector_field(path):
    text = read_text(path)
    uniform = re.search(r"internalField\s+uniform\s*\(([^)]+)\)\s*;", text)
    if uniform:
        return ("uniform", np.array([float(x) for x in uniform.group(1).split()[:2]]))

    match = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        re.S,
    )
    if not match:
        raise RuntimeError(f"Could not parse vector field: {path}")
    count = int(match.group(1))
    groups = re.findall(r"\(([^()]+)\)", match.group(2))
    values = np.array([[float(x) for x in group.split()[:2]] for group in groups])
    if len(values) != count:
        raise RuntimeError(f"Vector field length mismatch in {path}: {len(values)} vs {count}")
    return ("list", values)


def expand(parsed, n_cells):
    kind, data = parsed
    if kind == "uniform":
        return np.repeat(np.asarray(data)[None, ...], n_cells, axis=0)
    return np.asarray(data)


def parse_single_block_mesh(case_dir):
    text = read_text(Path(case_dir) / "system" / "blockMeshDict")
    block = re.search(
        r"hex\s*\(\s*([0-9\s]+)\)\s*\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)",
        text,
        re.S,
    )
    if not block:
        raise RuntimeError("Could not parse system/blockMeshDict")
    nx = int(block.group(2))
    ny = int(block.group(3))

    vertices_match = re.search(r"vertices\s*\((.*?)\)\s*;", text, re.S)
    vertices = [
        tuple(float(x) for x in group.split())
        for group in re.findall(r"\(([^()]+)\)", vertices_match.group(1))
    ]
    ids = [int(x) for x in block.group(1).split()]
    selected = [vertices[i] for i in ids]
    xs = [v[0] for v in selected]
    ys = [v[1] for v in selected]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    dx = (x_max - x_min) / nx
    dy = (y_max - y_min) / ny
    return nx, ny, x_min, y_min, dx, dy


def cell_to_vertex_average(cell):
    ny, nx = cell.shape
    vertex = np.empty((ny + 1, nx + 1))
    for j in range(ny + 1):
        for i in range(nx + 1):
            samples = []
            for jj in (j - 1, j):
                for ii in (i - 1, i):
                    if 0 <= ii < nx and 0 <= jj < ny:
                        samples.append(cell[jj, ii])
            vertex[j, i] = sum(samples) / len(samples)
    return vertex


def interp_edge(point_a, point_b, value_a, value_b, iso=0.5):
    if abs(value_b - value_a) < 1e-14:
        t = 0.5
    else:
        t = (iso - value_a) / (value_b - value_a)
    t = max(0.0, min(1.0, t))
    return point_a + t * (point_b - point_a)


def contour_segments(vertex_beta, x_min, y_min, dx, dy):
    ny = vertex_beta.shape[0] - 1
    nx = vertex_beta.shape[1] - 1
    segments = []
    for j in range(ny):
        for i in range(nx):
            values = [
                vertex_beta[j, i],
                vertex_beta[j, i + 1],
                vertex_beta[j + 1, i + 1],
                vertex_beta[j + 1, i],
            ]
            points = [
                np.array([x_min + i * dx, y_min + j * dy]),
                np.array([x_min + (i + 1) * dx, y_min + j * dy]),
                np.array([x_min + (i + 1) * dx, y_min + (j + 1) * dy]),
                np.array([x_min + i * dx, y_min + (j + 1) * dy]),
            ]
            case_id = 0
            for index, value in enumerate(values):
                if value >= 0.5:
                    case_id |= 1 << index
            for edge_a, edge_b in SEGMENTS[case_id]:
                a0, a1 = EDGE_VERTS[edge_a]
                b0, b1 = EDGE_VERTS[edge_b]
                p1 = interp_edge(points[a0], points[a1], values[a0], values[a1])
                p2 = interp_edge(points[b0], points[b1], values[b0], values[b1])
                length = float(np.linalg.norm(p2 - p1))
                if length > 1e-14:
                    segments.append((0.5 * (p1 + p2), length))
    return segments


def bilinear_sample(field, point, x_min, y_min, dx, dy):
    ny, nx = field.shape[:2]
    fx = (point[0] - x_min) / dx - 0.5
    fy = (point[1] - y_min) / dy - 0.5
    fx = min(max(fx, 0.0), nx - 1.000001)
    fy = min(max(fy, 0.0), ny - 1.000001)
    i0 = int(np.floor(fx))
    j0 = int(np.floor(fy))
    i1 = min(i0 + 1, nx - 1)
    j1 = min(j0 + 1, ny - 1)
    tx = fx - i0
    ty = fy - j0
    return (
        (1 - tx) * (1 - ty) * field[j0, i0]
        + tx * (1 - ty) * field[j0, i1]
        + (1 - tx) * ty * field[j1, i0]
        + tx * ty * field[j1, i1]
    )


def beta_gradient(cell_beta, point, x_min, y_min, dx, dy):
    dby, dbx = np.gradient(cell_beta, dy, dx, edge_order=1)
    grad = np.array(
        [
            bilinear_sample(dbx, point, x_min, y_min, dx, dy),
            bilinear_sample(dby, point, x_min, y_min, dx, dy),
        ]
    )
    norm = float(np.linalg.norm(grad))
    if norm < 1e-14:
        return None
    return grad / norm


def weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    return float(np.sum(values * weights) / np.sum(weights))


def analyze_time(case_dir, time_name, nx, ny, x_min, y_min, dx, dy, sample_offset):
    time_dir = Path(case_dir) / time_name
    n_cells = nx * ny
    alpha = expand(parse_scalar_field(time_dir / "alpha.water"), n_cells).reshape(ny, nx)
    velocity = expand(parse_vector_field(time_dir / "U"), n_cells).reshape(ny, nx, 2)
    beta = 1.0 - alpha
    vertex_beta = cell_to_vertex_average(beta)
    segments = contour_segments(vertex_beta, x_min, y_min, dx, dy)

    rows = []
    for point, length in segments:
        normal = beta_gradient(beta, point, x_min, y_min, dx, dy)
        if normal is None:
            continue
        u_here = bilinear_sample(velocity, point, x_min, y_min, dx, dy)
        u_plus = bilinear_sample(velocity, point + sample_offset * normal, x_min, y_min, dx, dy)
        u_minus = bilinear_sample(velocity, point - sample_offset * normal, x_min, y_min, dx, dy)
        u_avg = 0.5 * (u_plus + u_minus)
        rows.append(
            {
                "time": float(time_name),
                "x": point[0],
                "y": point[1],
                "length": length,
                "nx": normal[0],
                "ny": normal[1],
                "u_dot_n": float(np.dot(u_here, normal)),
                "uavg_dot_n": float(np.dot(u_avg, normal)),
                "normal_diff": float(np.dot(u_avg - u_here, normal)),
                "u_y": float(u_here[1]),
                "uavg_y": float(u_avg[1]),
                "vertical_diff": float(u_avg[1] - u_here[1]),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose local two-sided interface velocity averaging on OpenFOAM VOF fields."
    )
    parser.add_argument("--case", required=True, help="OpenFOAM case/result directory with time folders")
    parser.add_argument("--mesh-case", help="OpenFOAM case directory providing system/blockMeshDict")
    parser.add_argument("--times", nargs="+", default=["0.4", "0.8", "1", "1.4", "1.9"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-offset-cells", type=float, default=1.0)
    args = parser.parse_args()

    case_dir = Path(args.case)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mesh_case_dir = Path(args.mesh_case) if args.mesh_case else case_dir
    nx, ny, x_min, y_min, dx, dy = parse_single_block_mesh(mesh_case_dir)
    sample_offset = args.sample_offset_cells * max(dx, dy)

    all_rows = []
    for time_name in args.times:
        all_rows.extend(analyze_time(case_dir, time_name, nx, ny, x_min, y_min, dx, dy, sample_offset))

    detail = pd.DataFrame(all_rows)
    detail_path = output_dir / "interface_velocity_average_detail.tsv"
    detail.to_csv(detail_path, sep="\t", index=False)

    summary_rows = []
    for time, group in detail.groupby("time"):
        weights = group["length"].to_numpy()
        summary_rows.append(
            {
                "time": time,
                "nSegments": len(group),
                "interfaceLength": float(np.sum(weights)),
                "mean_u_dot_n": weighted_mean(group["u_dot_n"], weights),
                "mean_uavg_dot_n": weighted_mean(group["uavg_dot_n"], weights),
                "mean_normal_diff": weighted_mean(group["normal_diff"], weights),
                "mean_u_y": weighted_mean(group["u_y"], weights),
                "mean_uavg_y": weighted_mean(group["uavg_y"], weights),
                "mean_vertical_diff": weighted_mean(group["vertical_diff"], weights),
                "p10_normal_diff": float(np.percentile(group["normal_diff"], 10)),
                "p90_normal_diff": float(np.percentile(group["normal_diff"], 90)),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("time")
    summary_path = output_dir / "interface_velocity_average_summary.tsv"
    summary.to_csv(summary_path, sep="\t", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    axes[0].plot(summary["time"], summary["mean_normal_diff"], marker="o", label=r"$V_{avg}\cdot n - U\cdot n$")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Length-weighted normal velocity difference")
    axes[0].set_title("(a) Interface normal transport")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(summary["time"], summary["mean_vertical_diff"], marker="o", color="#d55e00", label=r"$V_{avg,y} - U_y$")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Length-weighted vertical velocity difference")
    axes[1].set_title("(b) Vertical interface transport")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    figure_path = output_dir / "interface_velocity_average_diagnostic.png"
    fig.savefig(figure_path, bbox_inches="tight")
    fig.savefig(figure_path.with_suffix(".pdf"), bbox_inches="tight")

    print(f"Wrote {summary_path}")
    print(f"Wrote {detail_path}")
    print(f"Wrote {figure_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
