import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnose_interface_velocity_average import (
    EDGE_VERTS,
    SEGMENTS,
    bilinear_sample,
    cell_to_vertex_average,
    expand,
    interp_edge,
    parse_scalar_field,
    parse_single_block_mesh,
    parse_vector_field,
)


def load_field_pair(case_dir, time_name, nx, ny):
    n_cells = nx * ny
    time_dir = Path(case_dir) / time_name
    alpha = expand(parse_scalar_field(time_dir / "alpha.water"), n_cells).reshape(ny, nx)
    velocity = expand(parse_vector_field(time_dir / "U"), n_cells).reshape(ny, nx, 2)
    beta = 1.0 - alpha
    return beta, velocity


def contour_segments_with_points(vertex_beta, x_min, y_min, dx, dy):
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
                if np.linalg.norm(p2 - p1) > 1e-14:
                    segments.append((p1, p2))
    return segments


def stitch_segments_to_polyline(segments):
    if not segments:
        raise RuntimeError("No contour segments found")

    points = [segments[0][0], segments[0][1]]
    remaining = [(a.copy(), b.copy()) for a, b in segments[1:]]
    tolerance = 1e-8

    while remaining:
        tail = points[-1]
        distances = []
        for index, (a, b) in enumerate(remaining):
            distances.append((np.linalg.norm(tail - a), index, False))
            distances.append((np.linalg.norm(tail - b), index, True))
        distance, index, reverse = min(distances, key=lambda item: item[0])
        if distance > max(tolerance, 1e-4):
            break
        a, b = remaining.pop(index)
        points.append(a if reverse else b)

    polyline = np.array(points)
    if np.linalg.norm(polyline[0] - polyline[-1]) > 1e-8:
        polyline = np.vstack([polyline, polyline[0]])
    return polyline


def contour_from_beta(beta, x_min, y_min, dx, dy):
    vertex_beta = cell_to_vertex_average(beta)
    segments = contour_segments_with_points(vertex_beta, x_min, y_min, dx, dy)
    return stitch_segments_to_polyline(segments)


def signed_area(polyline):
    pts = polyline[:-1] if np.allclose(polyline[0], polyline[-1]) else polyline
    shifted = np.roll(pts, -1, axis=0)
    return 0.5 * float(np.sum(pts[:, 0] * shifted[:, 1] - shifted[:, 0] * pts[:, 1]))


def ensure_ccw(polyline):
    if signed_area(polyline) < 0:
        return polyline[::-1].copy()
    return polyline


def polygon_quantities(polyline):
    polyline = ensure_ccw(polyline)
    pts = polyline[:-1] if np.allclose(polyline[0], polyline[-1]) else polyline
    shifted = np.roll(pts, -1, axis=0)
    cross = pts[:, 0] * shifted[:, 1] - shifted[:, 0] * pts[:, 1]
    area = 0.5 * np.sum(cross)
    cx = np.sum((pts[:, 0] + shifted[:, 0]) * cross) / (6.0 * area)
    cy = np.sum((pts[:, 1] + shifted[:, 1]) * cross) / (6.0 * area)
    perimeter = float(np.sum(np.linalg.norm(shifted - pts, axis=1)))
    circularity = 2.0 * np.sqrt(np.pi * abs(area)) / perimeter
    return abs(float(area)), float(cx), float(cy), perimeter, float(circularity)


def resample_closed_polyline(polyline, n_points):
    pts = polyline[:-1] if np.allclose(polyline[0], polyline[-1]) else polyline
    closed = np.vstack([pts, pts[0]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = cumulative[-1]
    target = np.linspace(0.0, total, n_points + 1)[:-1]
    new_points = []
    seg_index = 0
    for s in target:
        while seg_index < len(lengths) - 1 and cumulative[seg_index + 1] < s:
            seg_index += 1
        local = (s - cumulative[seg_index]) / max(lengths[seg_index], 1e-14)
        new_points.append(closed[seg_index] + local * (closed[seg_index + 1] - closed[seg_index]))
    new_points = np.array(new_points)
    return np.vstack([new_points, new_points[0]])


def outward_normals(polyline):
    polyline = ensure_ccw(polyline)
    pts = polyline[:-1]
    prev_pts = np.roll(pts, 1, axis=0)
    next_pts = np.roll(pts, -1, axis=0)
    tangents = next_pts - prev_pts
    tangent_norms = np.linalg.norm(tangents, axis=1)
    tangent_norms[tangent_norms < 1e-14] = 1.0
    tangents = tangents / tangent_norms[:, None]
    normals = np.column_stack([tangents[:, 1], -tangents[:, 0]])
    return normals


def two_sided_velocity(polyline, velocity, x_min, y_min, dx, dy, sample_offset):
    pts = polyline[:-1]
    normals = outward_normals(polyline)
    velocities = []
    for point, normal in zip(pts, normals):
        u_plus = bilinear_sample(velocity, point + sample_offset * normal, x_min, y_min, dx, dy)
        u_minus = bilinear_sample(velocity, point - sample_offset * normal, x_min, y_min, dx, dy)
        velocities.append(0.5 * (u_plus + u_minus))
    velocities = np.asarray(velocities)
    return np.vstack([velocities, velocities[0]])


def nearest_time_name(available, target):
    return min(available, key=lambda name: abs(float(name) - target))


def available_time_names(case_dir):
    return sorted(
        [
            path.name
            for path in Path(case_dir).iterdir()
            if path.is_dir() and re.fullmatch(r"\d+(?:\.\d+)?", path.name)
        ],
        key=float,
    )


def load_openfoam_quantities(path):
    if path and Path(path).exists():
        return pd.read_csv(path, sep="\t")
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Advect an OpenFOAM alpha=0.5 contour with local two-sided averaged interface velocity."
    )
    parser.add_argument("--case", required=True, help="OpenFOAM result directory with time folders")
    parser.add_argument("--mesh-case", required=True, help="OpenFOAM case directory with system/blockMeshDict")
    parser.add_argument("--start-time", type=float, default=0.4)
    parser.add_argument("--end-time", type=float, default=3.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--n-points", type=int, default=500)
    parser.add_argument("--sample-offset-cells", type=float, default=1.0)
    parser.add_argument("--openfoam-quantities", help="Existing OpenFOAM quantities.tsv for comparison")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    case_dir = Path(args.case)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    nx, ny, x_min, y_min, dx, dy = parse_single_block_mesh(args.mesh_case)
    time_names = available_time_names(case_dir)
    sample_offset = args.sample_offset_cells * max(dx, dy)

    start_name = nearest_time_name(time_names, args.start_time)
    beta0, velocity = load_field_pair(case_dir, start_name, nx, ny)
    polyline = resample_closed_polyline(contour_from_beta(beta0, x_min, y_min, dx, dy), args.n_points)
    polyline = ensure_ccw(polyline)

    openfoam_quantities = load_openfoam_quantities(args.openfoam_quantities)
    rows = []
    snapshots = []
    t = float(start_name)

    while t <= args.end_time + 1e-12:
        time_name = nearest_time_name(time_names, t)
        _, velocity = load_field_pair(case_dir, time_name, nx, ny)
        area, cx, cy, perimeter, circularity = polygon_quantities(polyline)

        row = {
            "time": t,
            "fieldTime": float(time_name),
            "area": area,
            "centerOfMassX": cx,
            "centerOfMassY": cy,
            "perimeter": perimeter,
            "circularity": circularity,
        }
        if openfoam_quantities is not None:
            nearest_index = (openfoam_quantities["time"] - t).abs().idxmin()
            ref = openfoam_quantities.loc[nearest_index]
            row.update(
                {
                    "openfoamCenterOfMassY": float(ref["centerOfMassY"]),
                    "openfoamCircularity": float(ref["circularityApprox"]),
                    "openfoamMeanVelocityY": float(ref["meanVelocityY"]),
                }
            )
        rows.append(row)

        if abs((t - args.start_time) % 0.4) < 1e-9 or abs(t - args.end_time) < 1e-9:
            snapshots.append((t, polyline.copy()))

        velocities = two_sided_velocity(polyline, velocity, x_min, y_min, dx, dy, sample_offset)
        polyline = polyline + args.dt * velocities
        polyline = resample_closed_polyline(polyline, args.n_points)
        polyline = ensure_ccw(polyline)
        t = round(t + args.dt, 10)

    quantities = pd.DataFrame(rows)
    quantities_path = output_dir / "two_sided_contour_quantities.tsv"
    quantities.to_csv(quantities_path, sep="\t", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    axes[0].plot(quantities["time"], quantities["centerOfMassY"], label="Two-sided contour advection", linewidth=2)
    if "openfoamCenterOfMassY" in quantities:
        axes[0].plot(quantities["time"], quantities["openfoamCenterOfMassY"], label="OpenFOAM upwind", linewidth=2)
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel(r"Center of mass $y_c$")
    axes[0].set_title("(a) Passive contour center")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(quantities["time"], quantities["circularity"], label="Two-sided contour advection", linewidth=2)
    if "openfoamCircularity" in quantities:
        axes[1].plot(quantities["time"], quantities["openfoamCircularity"], label="OpenFOAM upwind", linewidth=2)
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Circularity")
    axes[1].set_title("(b) Passive contour circularity")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    comparison_path = output_dir / "two_sided_vs_openfoam_yc_circularity.png"
    fig.savefig(comparison_path, bbox_inches="tight")
    fig.savefig(comparison_path.with_suffix(".pdf"), bbox_inches="tight")

    fig2, ax = plt.subplots(figsize=(6, 8), dpi=160)
    for time, snapshot in snapshots:
        ax.plot(snapshot[:, 0], snapshot[:, 1], linewidth=1.4, label=f"t={time:.2f}")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0.15, 0.85)
    ax.set_ylim(0.3, 1.55)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Two-sided passive contour snapshots")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    snapshot_path = output_dir / "two_sided_contour_snapshots.png"
    fig2.savefig(snapshot_path, bbox_inches="tight")
    fig2.savefig(snapshot_path.with_suffix(".pdf"), bbox_inches="tight")

    print(f"Wrote {quantities_path}")
    print(f"Wrote {comparison_path}")
    print(f"Wrote {snapshot_path}")
    print(quantities.tail(8).to_string(index=False))


if __name__ == "__main__":
    main()
