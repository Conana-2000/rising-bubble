import argparse
import re
from dataclasses import dataclass
from math import pi, sqrt
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class BenchmarkReference:
    label: str
    min_circularity: float
    t_min_circularity: float
    max_rise_velocity: float
    t_max_rise_velocity: float
    final_center_of_mass_y: float


REFERENCE_PRESETS = {
    "hysing2009_group1_h40": BenchmarkReference(
        label="Hysing 2009 group 1, h=1/40",
        min_circularity=0.9016,
        t_min_circularity=1.9234,
        max_rise_velocity=0.2418,
        t_max_rise_velocity=0.9141,
        final_center_of_mass_y=1.0818,
    ),
    "hysing2009_reference_band_mid": BenchmarkReference(
        label="Hysing 2009 benchmark band midpoint",
        min_circularity=0.9012,
        t_min_circularity=1.8895,
        max_rise_velocity=0.2419,
        t_max_rise_velocity=0.9263,
        final_center_of_mass_y=1.0808,
    ),
}


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_scalar_field(path: Path):
    text = read_text(path)
    match = re.search(r"internalField\s+uniform\s+([^;]+);", text)
    if match:
        return ("uniform", float(match.group(1).strip()))

    match = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        re.S,
    )
    if not match:
        raise RuntimeError(f"Could not parse scalar field: {path}")

    count = int(match.group(1))
    values = [float(x) for x in match.group(2).split()]
    if len(values) != count:
        raise RuntimeError(f"Scalar length mismatch in {path}: {len(values)} vs {count}")
    return ("list", values)


def parse_vector_field(path: Path):
    text = read_text(path)
    match = re.search(r"internalField\s+uniform\s*\(([^)]+)\)\s*;", text)
    if match:
        return ("uniform", tuple(float(x) for x in match.group(1).split()))

    match = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        re.S,
    )
    if not match:
        raise RuntimeError(f"Could not parse vector field: {path}")

    count = int(match.group(1))
    values = []
    for group in re.finditer(r"\(([^()]+)\)", match.group(2)):
        values.append(tuple(float(x) for x in group.group(1).split()))
    if len(values) != count:
        raise RuntimeError(f"Vector length mismatch in {path}: {len(values)} vs {count}")
    return ("list", values)


def parse_single_block_mesh(case_dir: Path):
    text = read_text(case_dir / "system" / "blockMeshDict")

    vertices_match = re.search(r"vertices\s*\((.*?)\)\s*;", text, re.S)
    if not vertices_match:
        raise RuntimeError("Could not parse vertices from system/blockMeshDict")
    vertices = [
        tuple(float(x) for x in group.group(1).split())
        for group in re.finditer(r"\(([^()]+)\)", vertices_match.group(1))
    ]

    block_match = re.search(
        r"hex\s*\(\s*([0-9\s]+)\)\s*\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)",
        text,
        re.S,
    )
    if not block_match:
        raise RuntimeError("Could not parse single hex block from system/blockMeshDict")

    vertex_ids = [int(x) for x in block_match.group(1).split()]
    nx = int(block_match.group(2))
    ny = int(block_match.group(3))
    nz = int(block_match.group(4))

    if nz != 1:
        raise RuntimeError(f"Expected a 2D extruded mesh with nz=1, got nz={nz}")

    selected = [vertices[idx] for idx in vertex_ids]
    xs = [v[0] for v in selected]
    ys = [v[1] for v in selected]
    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)
    dx = (x_max - x_min) / nx
    dy = (y_max - y_min) / ny

    ccx = []
    ccy = []
    for j in range(ny):
        y = y_min + (j + 0.5) * dy
        for i in range(nx):
            x = x_min + (i + 0.5) * dx
            ccx.append(x)
            ccy.append(y)

    return nx, ny, dx, dy, ccx, ccy


def resolve_mesh_case(case_dir: Path, mesh_case_arg: Optional[str]):
    if mesh_case_arg:
        return Path(mesh_case_arg).resolve()
    if (case_dir / "system" / "blockMeshDict").exists():
        return case_dir
    return Path.cwd()


def expand(parsed, n_cells: int):
    kind, data = parsed
    if kind == "uniform":
        return [data] * n_cells
    return data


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


def interp(point_a, point_b, value_a, value_b, iso=0.5):
    if abs(value_b - value_a) < 1e-14:
        t = 0.5
    else:
        t = (iso - value_a) / (value_b - value_a)
    t = max(0.0, min(1.0, t))
    return (
        point_a[0] + t * (point_b[0] - point_a[0]),
        point_a[1] + t * (point_b[1] - point_a[1]),
    )


def perimeter_from_beta(beta_grid, xs, ys):
    nx = len(xs)
    ny = len(ys)
    total = 0.0

    for j in range(ny - 1):
        y0 = ys[j]
        y1 = ys[j + 1]
        for i in range(nx - 1):
            x0 = xs[i]
            x1 = xs[i + 1]
            values = [
                beta_grid[j][i],
                beta_grid[j][i + 1],
                beta_grid[j + 1][i + 1],
                beta_grid[j + 1][i],
            ]
            points = [
                (x0, y0),
                (x1, y0),
                (x1, y1),
                (x0, y1),
            ]
            case_id = 0
            for index, value in enumerate(values):
                if value >= 0.5:
                    case_id |= 1 << index

            for edge_a, edge_b in SEGMENTS[case_id]:
                a0, a1 = EDGE_VERTS[edge_a]
                b0, b1 = EDGE_VERTS[edge_b]
                point1 = interp(points[a0], points[a1], values[a0], values[a1])
                point2 = interp(points[b0], points[b1], values[b0], values[b1])
                total += ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5

    return total


def signed_distance(values, nx, ny, i, j, dx, dy):
    center = values[j * nx + i]

    left = values[j * nx + max(i - 1, 0)]
    right = values[j * nx + min(i + 1, nx - 1)]
    down = values[max(j - 1, 0) * nx + i]
    up = values[min(j + 1, ny - 1) * nx + i]

    if i == 0:
        grad_x = (right - center) / dx
    elif i == nx - 1:
        grad_x = (center - left) / dx
    else:
        grad_x = (right - left) / (2.0 * dx)

    if j == 0:
        grad_y = (up - center) / dy
    elif j == ny - 1:
        grad_y = (center - down) / dy
    else:
        grad_y = (up - down) / (2.0 * dy)

    return grad_x, grad_y


def clip_polygon_with_half_plane(polygon, normal, offset):
    if not polygon:
        return []

    def value(point):
        return normal[0] * point[0] + normal[1] * point[1] - offset

    result = []
    prev = polygon[-1]
    prev_val = value(prev)

    for curr in polygon:
        curr_val = value(curr)
        prev_inside = prev_val >= -1e-14
        curr_inside = curr_val >= -1e-14

        if prev_inside != curr_inside:
            denom = prev_val - curr_val
            t = 0.5 if abs(denom) < 1e-14 else prev_val / denom
            result.append(
                (
                    prev[0] + t * (curr[0] - prev[0]),
                    prev[1] + t * (curr[1] - prev[1]),
                )
            )

        if curr_inside:
            result.append(curr)

        prev = curr
        prev_val = curr_val

    return result


def polygon_area(polygon):
    if len(polygon) < 3:
        return 0.0

    total = 0.0
    for index, point in enumerate(polygon):
        next_point = polygon[(index + 1) % len(polygon)]
        total += point[0] * next_point[1] - next_point[0] * point[1]
    return abs(total) * 0.5


def rectangle_line_intersections(normal, offset, dx, dy):
    half_x = 0.5 * dx
    half_y = 0.5 * dy
    points = []

    candidates = []
    if abs(normal[1]) > 1e-14:
        for x in (-half_x, half_x):
            y = (offset - normal[0] * x) / normal[1]
            if -half_y - 1e-12 <= y <= half_y + 1e-12:
                candidates.append((x, max(-half_y, min(half_y, y))))
    if abs(normal[0]) > 1e-14:
        for y in (-half_y, half_y):
            x = (offset - normal[1] * y) / normal[0]
            if -half_x - 1e-12 <= x <= half_x + 1e-12:
                candidates.append((max(-half_x, min(half_x, x)), y))

    for point in candidates:
        if not any((point[0] - existing[0]) ** 2 + (point[1] - existing[1]) ** 2 < 1e-20 for existing in points):
            points.append(point)

    return points[:2]


def area_fraction_for_offset(normal, offset, dx, dy):
    half_x = 0.5 * dx
    half_y = 0.5 * dy
    rectangle = [
        (-half_x, -half_y),
        (half_x, -half_y),
        (half_x, half_y),
        (-half_x, half_y),
    ]
    clipped = clip_polygon_with_half_plane(rectangle, normal, offset)
    return polygon_area(clipped) / (dx * dy)


def plic_segment_length(alpha_value, normal, dx, dy):
    if alpha_value <= 1e-12 or alpha_value >= 1.0 - 1e-12:
        return 0.0

    magnitude = (normal[0] ** 2 + normal[1] ** 2) ** 0.5
    if magnitude < 1e-14:
        return 0.0

    unit_normal = (normal[0] / magnitude, normal[1] / magnitude)
    half_x = 0.5 * dx
    half_y = 0.5 * dy
    vertex_dots = [
        unit_normal[0] * x + unit_normal[1] * y
        for x, y in (
            (-half_x, -half_y),
            (half_x, -half_y),
            (half_x, half_y),
            (-half_x, half_y),
        )
    ]
    low = min(vertex_dots)
    high = max(vertex_dots)

    for _ in range(60):
        mid = 0.5 * (low + high)
        if area_fraction_for_offset(unit_normal, mid, dx, dy) > alpha_value:
            low = mid
        else:
            high = mid

    intersections = rectangle_line_intersections(unit_normal, 0.5 * (low + high), dx, dy)
    if len(intersections) != 2:
        return 0.0

    point_a, point_b = intersections
    return ((point_a[0] - point_b[0]) ** 2 + (point_a[1] - point_b[1]) ** 2) ** 0.5


def perimeter_from_plic(beta_values, nx, ny, dx, dy):
    total = 0.0
    for j in range(ny):
        for i in range(nx):
            beta = beta_values[j * nx + i]
            if beta <= 1e-12 or beta >= 1.0 - 1e-12:
                continue
            grad_x, grad_y = signed_distance(beta_values, nx, ny, i, j, dx, dy)
            total += plic_segment_length(beta, (grad_x, grad_y), dx, dy)
    return total


def perimeter_from_vertex_averaged_beta(beta_values, nx, ny, dx, dy):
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

    xs = [i * dx for i in range(nx + 1)]
    ys = [j * dy for j in range(ny + 1)]
    return perimeter_from_beta(vertex_grid, xs, ys)


def format_rel_err(value, reference):
    if abs(reference) < 1e-14:
        return "nan"
    return f"{(value - reference) / reference:+.6%}"


def main():
    parser = argparse.ArgumentParser(
        description="Compute standard rising-bubble benchmark quantities from OpenFOAM time directories."
    )
    parser.add_argument("--case", required=True, help="OpenFOAM case directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for benchmark files")
    parser.add_argument(
        "--reference",
        default="hysing2009_group1_h40",
        choices=sorted(REFERENCE_PRESETS.keys()),
        help="Reference dataset used in the benchmark comparison output",
    )
    parser.add_argument("--mesh-case", help="Case directory providing system/blockMeshDict and optional 0/ fields")
    parser.add_argument("--initial-bubble-x", type=float, default=0.5, help="Initial bubble centre x-coordinate")
    parser.add_argument("--initial-bubble-y", type=float, default=0.5, help="Initial bubble centre y-coordinate")
    parser.add_argument("--initial-bubble-radius", type=float, default=0.25, help="Initial bubble radius")
    args = parser.parse_args()

    case_dir = Path(args.case).resolve()
    mesh_case_dir = resolve_mesh_case(case_dir, args.mesh_case)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    time_dirs = sorted(
        [path for path in case_dir.iterdir() if path.is_dir() and re.fullmatch(r"\d+(?:\.\d+)?", path.name)],
        key=lambda item: float(item.name),
    )
    if len(time_dirs) < 2:
        raise RuntimeError("No solved time directories found")

    latest_time_dir = time_dirs[-1]
    required_center_fields = [latest_time_dir / name for name in ("Ccx", "Ccy")]
    if all(path.exists() for path in required_center_fields):
        _, ccx = parse_scalar_field(latest_time_dir / "Ccx")
        _, ccy = parse_scalar_field(latest_time_dir / "Ccy")
        n_cells = len(ccx)

        xs = sorted({round(value, 8) for value in ccx})
        ys = sorted({round(value, 8) for value in ccy})
        nx = len(xs)
        ny = len(ys)
        if nx * ny != n_cells:
            nx, ny, dx, dy, ccx, ccy = parse_single_block_mesh(mesh_case_dir)
            n_cells = len(ccx)
            xs = sorted({round(value, 8) for value in ccx})
            ys = sorted({round(value, 8) for value in ccy})
        else:
            dx = xs[1] - xs[0]
            dy = ys[1] - ys[0]
    else:
        nx, ny, dx, dy, ccx, ccy = parse_single_block_mesh(mesh_case_dir)
        n_cells = len(ccx)
        xs = sorted({round(value, 8) for value in ccx})
        ys = sorted({round(value, 8) for value in ccy})

    cell_area = dx * dy

    def to_grid(values):
        if len(values) != nx * ny:
            raise RuntimeError(f"Expected {nx * ny} values, got {len(values)}")
        return [values[j * nx : (j + 1) * nx] for j in range(ny)]

    rows = []
    if (mesh_case_dir / "0" / "alpha.water").exists():
        alpha0 = expand(parse_scalar_field(mesh_case_dir / "0" / "alpha.water"), n_cells)
        velocity0 = expand(parse_vector_field(mesh_case_dir / "0" / "U"), n_cells)
        beta0 = [1.0 - a for a in alpha0]
        beta0_sum = sum(beta0)
        mean_velocity_x0 = sum(beta0[k] * velocity0[k][0] for k in range(n_cells)) / beta0_sum
        mean_velocity_y0 = sum(beta0[k] * velocity0[k][1] for k in range(n_cells)) / beta0_sum
    else:
        mean_velocity_x0 = 0.0
        mean_velocity_y0 = 0.0

    if not rows:
        exact_initial_area = pi * args.initial_bubble_radius ** 2
        exact_initial_perimeter = 2.0 * pi * args.initial_bubble_radius
        rows.append(
            (
                0.0,
                exact_initial_area,
                exact_initial_perimeter,
                1.0,
                args.initial_bubble_x,
                args.initial_bubble_y,
                mean_velocity_x0,
                mean_velocity_y0,
            )
        )

    for time_dir in time_dirs:
        if abs(float(time_dir.name)) < 1e-14:
            continue

        alpha = expand(parse_scalar_field(time_dir / "alpha.water"), n_cells)
        velocity = expand(parse_vector_field(time_dir / "U"), n_cells)
        beta = [1.0 - a for a in alpha]
        gas_area = sum(beta) * cell_area
        center_x = sum(beta[k] * ccx[k] for k in range(n_cells)) / sum(beta)
        center_y = sum(beta[k] * ccy[k] for k in range(n_cells)) / sum(beta)
        mean_velocity_x = sum(beta[k] * velocity[k][0] for k in range(n_cells)) / sum(beta)
        mean_velocity_y = sum(beta[k] * velocity[k][1] for k in range(n_cells)) / sum(beta)
        perimeter = perimeter_from_vertex_averaged_beta(beta, nx, ny, dx, dy)
        circularity = 2.0 * sqrt(pi * gas_area) / perimeter if perimeter > 0 else 0.0
        rows.append(
            (
                float(time_dir.name),
                gas_area,
                perimeter,
                circularity,
                center_x,
                center_y,
                mean_velocity_x,
                mean_velocity_y,
            )
        )

    quantities_path = output_dir / "quantities.tsv"
    quantities_path.write_text(
        "time\tbubbleArea\tbubblePerimeterApprox\tcircularityApprox\tcenterOfMassX\tcenterOfMassY\tmeanVelocityX\tmeanVelocityY\n"
        + "".join(
            f"{time:.6f}\t{area:.8f}\t{perimeter:.8f}\t{circ:.8f}\t{center_x:.8f}\t{center_y:.8f}\t{vel_x:.8f}\t{vel_y:.8f}\n"
            for time, area, perimeter, circ, center_x, center_y, vel_x, vel_y in rows
        ),
        encoding="utf-8",
    )

    min_circularity_row = min(rows, key=lambda row: row[3])
    max_rise_velocity_row = max(rows, key=lambda row: row[7])
    final_row = rows[-1]
    reference = REFERENCE_PRESETS[args.reference]

    comparison_path = output_dir / "benchmark_comparison.tsv"
    comparison_path.write_text(
        "\n".join(
            [
                "quantity\tyourValue\treferenceValue\tabsoluteError\trelativeError",
                f"minCircularityApprox\t{min_circularity_row[3]:.8f}\t{reference.min_circularity:.8f}\t{min_circularity_row[3] - reference.min_circularity:+.8f}\t{format_rel_err(min_circularity_row[3], reference.min_circularity)}",
                f"timeAtMinCircularity\t{min_circularity_row[0]:.8f}\t{reference.t_min_circularity:.8f}\t{min_circularity_row[0] - reference.t_min_circularity:+.8f}\t{format_rel_err(min_circularity_row[0], reference.t_min_circularity)}",
                f"maxRiseVelocityY\t{max_rise_velocity_row[7]:.8f}\t{reference.max_rise_velocity:.8f}\t{max_rise_velocity_row[7] - reference.max_rise_velocity:+.8f}\t{format_rel_err(max_rise_velocity_row[7], reference.max_rise_velocity)}",
                f"timeAtMaxRiseVelocity\t{max_rise_velocity_row[0]:.8f}\t{reference.t_max_rise_velocity:.8f}\t{max_rise_velocity_row[0] - reference.t_max_rise_velocity:+.8f}\t{format_rel_err(max_rise_velocity_row[0], reference.t_max_rise_velocity)}",
                f"finalCenterOfMassY\t{final_row[5]:.8f}\t{reference.final_center_of_mass_y:.8f}\t{final_row[5] - reference.final_center_of_mass_y:+.8f}\t{format_rel_err(final_row[5], reference.final_center_of_mass_y)}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary_path = output_dir / "summary.txt"
    summary_path.write_text(
        "\n".join(
            [
                "Hysing case 1 OpenFOAM benchmark postprocessing summary",
                f"case_dir: {case_dir}",
                f"mesh_case_dir: {mesh_case_dir}",
                f"run_folder: {output_dir.name}",
                f"reference_set: {args.reference}",
                f"reference_label: {reference.label}",
                f"time_samples: {len(rows)}",
                f"latest_time: {final_row[0]:.6f}",
                f"grid_cells: {nx} x {ny}",
                f"grid_spacing: dx={dx:.8f}, dy={dy:.8f}",
                f"final_area: {final_row[1]:.8f}",
                f"final_perimeter_approx: {final_row[2]:.8f}",
                f"final_circularity_approx: {final_row[3]:.8f}",
                f"final_centerOfMassX: {final_row[4]:.8f}",
                f"final_centerOfMassY: {final_row[5]:.8f}",
                f"final_meanVelocityY: {final_row[7]:.8f}",
                f"min_circularity_approx: {min_circularity_row[3]:.8f} at t={min_circularity_row[0]:.6f}",
                f"max_riseVelocityY: {max_rise_velocity_row[7]:.8f} at t={max_rise_velocity_row[0]:.6f}",
                "definitions: bubbleArea, centerOfMass and meanVelocity use gas indicator beta = 1 - alpha.water integrated over the whole domain.",
                "definitions: bubblePerimeterApprox and circularityApprox are computed from the alpha.water = 0.5 contour on a vertex-interpolated beta = 1 - alpha.water field reconstructed from cell-centre values.",
                "definitions: the t=0 circularity uses the exact initial circular bubble geometry to stay aligned with the benchmark definition.",
                "caveat: max rise velocity and time-of-peak are limited by the time directories written to disk; they are not reconstructed from every solver substep.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {quantities_path}")
    print(f"Wrote {comparison_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
