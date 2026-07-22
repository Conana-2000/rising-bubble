# A Finite Element Method for Phase Transitions in Rarefied Gas Dynamics
# Copyright (C) 2026 D. Weniger
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

from pathlib import Path
import os
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _path in (str(SRC_DIR), str(SCRIPTS_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import SimulationData
import systems
import basix
import numpy as np
import moving_mesh as mm
import curvature_spline as cs
import compute_benchmark_quantities as cbq
from progress_reporter import ProgressReporter, progress_live
from dolfinx import fem


NUM_STEPS = 400
START_TIME = 0.0
END_TIME = 3.0

MIN_ELEM_SIZE = 0.025
MAX_ELEM_SIZE = 0.025
BOX_COORDS = (0.0, 0.0, 1.0, 2.0)

RHO1 = 1000.0
RHO2 = 100.0
MU1 = 10.0
MU2 = 1.0
SIGMA = 24.5

NITSCHE_ALPHA = 50.0
INTERFACE_VELOCITY_MODE = "avg"
AREA_CORRECTION = True
CURVATURE_MODE = "angular"  # "angular" or "spline"
CURVATURE_SPLINE_SMOOTHING = 0.0
os.environ.setdefault("DONAT_ADV_VELOCITY", "ns")

CURVATURE_MODE = os.environ.get("CURVATURE_MODE", CURVATURE_MODE).strip().lower()
CURVATURE_SPLINE_SMOOTHING = float(
    os.environ.get("CURVATURE_SPLINE_SMOOTHING", CURVATURE_SPLINE_SMOOTHING)
)
if CURVATURE_MODE not in {"angular", "spline"}:
    raise ValueError(f"Unsupported CURVATURE_MODE={CURVATURE_MODE!r}. Use 'angular' or 'spline'.")

folder_path = (
    "output_risingBubble_default"
    if CURVATURE_MODE == "angular"
    else f"output_risingBubble_{CURVATURE_MODE}"
)
file_name = "risingBubble.pvd"
function_names = ["ph_1", "vh_1", "ph_2", "vh_2"]
VERBOSE = 2  # 0, 1 or 2
LOGGING = True
LOGFILE = "meshing.log"
MARKERS = False
FIELD_OUTPUT_INTERVAL = max(1, NUM_STEPS // 10)

reporter = ProgressReporter(
    total_iters=NUM_STEPS,
    verbose=VERBOSE,
    logging=LOGGING,
    logfile=LOGFILE,
)


DT = (END_TIME - START_TIME) / NUM_STEPS
material_parameters = SimulationData.MaterialParameters_Type4(
    RHO1, RHO2, MU1, MU2, SIGMA
)
simulation_parameters = SimulationData.SimulationParameters(
    NUM_STEPS,
    START_TIME,
    END_TIME,
    MIN_ELEM_SIZE,
    MAX_ELEM_SIZE,
    BOX_COORDS,
    DT,
    VERBOSE,
    LOGGING,
)
interpolation_data = SimulationData.InterpolationData(
    RECOMPUTE_LEVELSET_INTERVALL=1
)
sim_data = SimulationData.SimulationData(
    simulation_parameters,
    material_parameters,
    interpolation_data,
)


with progress_live(reporter):
    sim_data.print()

    radius = 0.25
    center_x = 0.5
    center_y = 0.5
    theta = np.linspace(0.0, 2.0 * np.pi, 1000)
    x = center_x + radius * np.cos(theta)
    y = center_y + radius * np.sin(theta)
    i1 = np.array([x, y, np.zeros_like(x)]).T
    i1[-1] = i1[0]
    interface_list = [i1]

    marker = (np.array([0.1, 0.1, 0.0]), 0)
    domain, cell_markers, facet_markers = mm.create_gmsh_structures(
        interface_list,
        marker,
        BOX_COORDS,
        MIN_ELEM_SIZE,
        MAX_ELEM_SIZE,
    )

    ddim = domain.topology.dim
    fdim = ddim - 1
    domain.topology.create_connectivity(ddim, ddim)

    systems.RisingBubbleDonat._iv_mode = INTERFACE_VELOCITY_MODE
    system_n = systems.RisingBubbleDonat(domain, facet_markers, cell_markers)

    p1_n = fem.Function(system_n.U[0])
    v1_n = fem.Function(system_n.U[1])
    p2_n = fem.Function(system_n.U[2])
    v2_n = fem.Function(system_n.U[3])
    system_n.sol = [p1_n, v1_n, p2_n, v2_n]

    writer = mm.Writer(folder_path, file_name, domain.comm, function_names, MARKERS)
    writer.write(system_n, START_TIME)

    def zeros_n(x, n):
        return np.zeros((n, x.shape[1]), dtype=np.float64)

    # Hysing boundary conditions: no-slip at top/bottom, free-slip at sides.
    bc_1 = [
        mm.BoundaryCondition("vx", 2, lambda x: zeros_n(x, 2)),
        mm.BoundaryCondition("v", 4, lambda x: zeros_n(x, 2)),
        mm.BoundaryCondition("vx", 6, lambda x: zeros_n(x, 2)),
        mm.BoundaryCondition("v", 8, lambda x: zeros_n(x, 2)),
    ]
    bc_2 = []

    time_history = []
    circularity_history = []
    center_of_mass_history = []
    rise_velocity_history = []
    target_area = cbq.compute_bubble_area(domain, cell_markers, bubble_tag=2)

    def build_curvature_function(domain, interface_list, interface_polygons, nh_vals):
        curvature = fem.Function(
            fem.functionspace(domain, basix.ufl.element("Lagrange", "triangle", 1))
        )
        curvature.x.array[:] = 0.0

        if CURVATURE_MODE == "angular":
            curvatures = [
                mm.signed_directed_curvature_angular(poly[:, 0:2], nh_val)
                for poly, nh_val in zip(interface_polygons, nh_vals)
            ]
            curvatures = mm.weighted_smooth_curvature_5point(curvatures)
        else:
            curvatures, _ = cs.compute_curvature_spline_list(
                interface_polygons,
                smoothing=CURVATURE_SPLINE_SMOOTHING,
                n_phys_list=nh_vals,
                use_orientation=False,
            )

        for vertices, kappa_values in zip(interface_list, curvatures):
            count = min(len(vertices), len(kappa_values))
            curvature.x.array[np.asarray(vertices)[:count]] = kappa_values[:count]
        curvature.x.scatter_forward()
        return mm.project_to_higher_degree(curvature)

    t = START_TIME
    bc_2 = []
    for steps in range(NUM_STEPS):
        interpolation_data.STEP = steps
        reporter.start_iter(steps)
        t += DT

        domain, cell_markers, facet_markers = mm.move_domain(
            system_n,
            sim_data,
            remeshing_method="Default",
            reporter=reporter,
            target_area=target_area if AREA_CORRECTION else None)

        ddim = domain.topology.dim
        fdim = ddim - 1
        domain.topology.create_connectivity(ddim, ddim)

        system = systems.RisingBubbleDonat(domain, facet_markers, cell_markers)

        if reporter:
            reporter.phase_start("Interpolation/Extrapolation")
        p1_prev, v1_prev = mm.advanced_interpolation(system_n.sol[0:2],
                                                     system.U[0:2],
                                                     system_n.facet_markers_1)

        p2_prev, v2_prev = mm.advanced_interpolation(system_n.sol[2:4],
                                                     system.U[2:4],
                                                     system_n.facet_markers_2)
        if reporter:
            reporter.advance()
            reporter.phase_done("Interpolation/Extrapolation")

        interface_list = mm.calculate_interfaces(domain, facet_markers.find(1), fdim)
        interface_polygons = [domain.geometry.x[interface] for interface in interface_list]
        LevelSetSolver = mm.LevelSet(system, degree=1)
        LevelSetSolver._signed_distance(MIN_ELEM_SIZE)
        grad_phi = mm.gradient(LevelSetSolver._phi)
        grad_phi = mm.project_to_higher_degree(grad_phi)
        nh_vals = [mm.evaluate_function(interface_polygon, grad_phi) for interface_polygon in interface_polygons]
        nh_vals = [mm.normalize(nh_val) for nh_val in nh_vals]

        u_prev = [p1_prev, v1_prev, p2_prev, v2_prev]
        curvature = build_curvature_function(domain, interface_list, interface_polygons, nh_vals)
        system.assemble_system(u_prev,
                               (bc_1, bc_2),
                               simulation_parameters,
                               material_parameters,
                               curvature=curvature,
                               nitsche_alpha=NITSCHE_ALPHA)
        system.solve_nonlinear()

        circularity = cbq.compute_circularity(domain, cell_markers, facet_markers,
                                             bubble_tag=2, interface_tag=1)
        center_of_mass = cbq.compute_center_of_mass(domain, cell_markers, bubble_tag=2)
        rise_velocity = cbq.compute_mean_velocity(system.sol[3])
        time_history.append(t)
        circularity_history.append(circularity)
        center_of_mass_history.append(center_of_mass)
        rise_velocity_history.append(rise_velocity)

        if ((steps + 1) % FIELD_OUTPUT_INTERVAL == 0) or (steps == NUM_STEPS - 1):
            writer.write(system, t)
        system_n = system
        reporter.end_iter(steps)

    writer.close()

time_history = np.asarray(time_history)
circularity_history = np.asarray(circularity_history)
center_of_mass_history = np.asarray(center_of_mass_history)
rise_velocity_history = np.asarray(rise_velocity_history)

cbq.print_benchmark_summary(
    time_history,
    circularity_history,
    center_of_mass_history,
    rise_velocity_history,
)

os.makedirs("results", exist_ok=True)
curvature_file_tag = "" if CURVATURE_MODE == "angular" else f"_{CURVATURE_MODE}"
result_file = (
    "results/"
    f"benchmark_case1_h{MIN_ELEM_SIZE:.4f}_n{NUM_STEPS}"
    f"{curvature_file_tag}_alpha{int(NITSCHE_ALPHA)}.npz"
)
np.savez(
    result_file,
    time=time_history,
    circularity=circularity_history,
    center_of_mass=center_of_mass_history,
    rise_velocity=rise_velocity_history,
)
print(f"Results saved to {result_file}")
