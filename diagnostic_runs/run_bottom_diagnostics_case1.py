# A Finite Element Method for Phase Transitions in Rarefied Gas Dynamics
# Copyright (C) 2026 D. Weniger
#
# Hysing Case 1 run with bottom-region diagnostic output.

from pathlib import Path
import os
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _path in (str(SRC_DIR), str(SCRIPTS_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import basix
import numpy as np
from dolfinx import fem

import SimulationData
import compute_benchmark_quantities as cbq
import moving_mesh as mm
import systems
from diagnostics.bottom_field import summarize_bottom_field_row
from diagnostics.bottom_traction import summarize_bottom_traction_row
from diagnostics.transfer_gradient_diagnostics import summarize_bottom_gradient_transfer_row
from diagnostics.wake_pressure import summarize_bottom_wake_pressure_row
from progress_reporter import ProgressReporter, progress_live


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
os.environ.setdefault("DONAT_ADV_VELOCITY", "ns")

DIAGNOSTIC_TIMES = (0.2, 0.4, 0.6, 0.8, 1.0)
BOTTOM_SAMPLES = 1200
BOTTOM_FRACTION = 0.20

# Set both to None to use the full sampled bottom arc.
BOTTOM_TRACTION_X_MIN = 0.30
BOTTOM_TRACTION_X_MAX = 0.70
BOTTOM_TRACTION_FRACTION = 0.30

WRITE_PARAVIEW = False
OUTPUT_DIR = "output_bottom_diagnostics_case1"
RESULT_FILE = "results/bottom_diagnostics_case1_h0.025_n400.npz"

VERBOSE = 2
LOGGING = True
LOGFILE = "meshing_bottom_diagnostics.log"


def zeros_n(x, n):
    return np.zeros((n, x.shape[1]), dtype=np.float64)


def should_sample(time_value: float, dt: float) -> bool:
    return any(abs(time_value - target) <= 0.5 * dt for target in DIAGNOSTIC_TIMES)


def initial_interface():
    radius = 0.25
    center_x = 0.5
    center_y = 0.5
    theta = np.linspace(0.0, 2.0 * np.pi, 1000)
    x = center_x + radius * np.cos(theta)
    y = center_y + radius * np.sin(theta)
    interface = np.array([x, y, np.zeros_like(x)]).T
    interface[-1] = interface[0]
    return [interface]


def main():
    dt = (END_TIME - START_TIME) / NUM_STEPS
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
        dt,
        VERBOSE,
        LOGGING,
    )
    interpolation_data = SimulationData.InterpolationData(RECOMPUTE_LEVELSET_INTERVALL=1)
    sim_data = SimulationData.SimulationData(
        simulation_parameters,
        material_parameters,
        interpolation_data,
    )

    reporter = ProgressReporter(
        total_iters=NUM_STEPS,
        verbose=VERBOSE,
        logging=LOGGING,
        logfile=LOGFILE,
    )

    bottom_field_rows = []
    bottom_gradient_rows = []
    bottom_traction_rows = []
    bottom_wake_rows = []

    with progress_live(reporter):
        sim_data.print()

        marker = (np.array([0.1, 0.1, 0.0]), 0)
        domain, cell_markers, facet_markers = mm.create_gmsh_structures(
            initial_interface(),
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

        writer = None
        if WRITE_PARAVIEW:
            writer = mm.Writer(
                OUTPUT_DIR,
                "risingBubble.pvd",
                domain.comm,
                ["ph_1", "vh_1", "ph_2", "vh_2"],
                markers=False,
            )
            writer.write(system_n, START_TIME)

        bc_1 = [
            mm.BoundaryCondition("vx", 2, lambda x: zeros_n(x, 2)),
            mm.BoundaryCondition("v", 4, lambda x: zeros_n(x, 2)),
            mm.BoundaryCondition("vx", 6, lambda x: zeros_n(x, 2)),
            mm.BoundaryCondition("v", 8, lambda x: zeros_n(x, 2)),
        ]
        bc_2 = []

        target_area = cbq.compute_bubble_area(domain, cell_markers, bubble_tag=2)

        t = START_TIME
        for step in range(NUM_STEPS):
            interpolation_data.STEP = step
            reporter.start_iter(step)
            t += dt

            # 1. Move/remesh the domain using the previous solution.
            domain, cell_markers, facet_markers = mm.move_domain(
                system_n,
                sim_data,
                remeshing_method="Default",
                reporter=reporter,
                target_area=target_area if AREA_CORRECTION else None,
            )

            ddim = domain.topology.dim
            fdim = ddim - 1
            domain.topology.create_connectivity(ddim, ddim)

            # 2. Construct the new system and transfer old solution fields.
            system = systems.RisingBubbleDonat(domain, facet_markers, cell_markers)

            if reporter:
                reporter.phase_start("Interpolation/Extrapolation")
            p1_prev, v1_prev = mm.advanced_interpolation(
                system_n.sol[0:2],
                system.U[0:2],
                system_n.facet_markers_1,
            )
            p2_prev, v2_prev = mm.advanced_interpolation(
                system_n.sol[2:4],
                system.U[2:4],
                system_n.facet_markers_2,
            )
            if reporter:
                reporter.advance()
                reporter.phase_done("Interpolation/Extrapolation")

            transferred_sol = [p1_prev, v1_prev, p2_prev, v2_prev]

            # 3. Curvature reconstruction and nonlinear solve.
            interface_list = mm.calculate_interfaces(domain, facet_markers.find(1), fdim)
            interface_polygons = [domain.geometry.x[interface] for interface in interface_list]
            level_set_solver = mm.LevelSet(system, degree=1)
            level_set_solver._signed_distance(MIN_ELEM_SIZE)
            grad_phi = mm.gradient(level_set_solver._phi)
            grad_phi = mm.project_to_higher_degree(grad_phi)
            nh_vals = [mm.evaluate_function(interface_polygon, grad_phi) for interface_polygon in interface_polygons]
            nh_vals = [mm.normalize(nh_val) for nh_val in nh_vals]
            curvatures = [
                mm.signed_directed_curvature_angular(interface_polygon[:, 0:2], nh_val)
                for interface_polygon, nh_val in zip(interface_polygons, nh_vals)
            ]
            smoothed_curvatures = mm.weighted_smooth_curvature_5point(curvatures)
            curvature = fem.Function(
                fem.functionspace(domain, basix.ufl.element("Lagrange", "triangle", 1))
            )
            for i in range(len(interface_list)):
                curvature.x.array[interface_list[i]] = smoothed_curvatures[i]
            curvature.x.scatter_forward()
            curvature = mm.project_to_higher_degree(curvature)

            system.assemble_system(
                transferred_sol,
                (bc_1, bc_2),
                simulation_parameters,
                material_parameters,
                curvature=curvature,
                nitsche_alpha=NITSCHE_ALPHA,
            )
            system.solve_nonlinear()

            # Local bottom diagnostics.
            if should_sample(t, dt):
                bottom_gradient_rows.append(
                    summarize_bottom_gradient_transfer_row(
                        step,
                        t,
                        system_n,
                        system,
                        system_n.sol,
                        transferred_sol,
                        system.sol,
                        n_samples=BOTTOM_SAMPLES,
                        fraction=BOTTOM_FRACTION,
                    )
                )
                bottom_field_rows.append(
                    summarize_bottom_field_row(
                        step,
                        t,
                        system,
                        n_samples=BOTTOM_SAMPLES,
                        fraction=BOTTOM_FRACTION,
                    )
                )
                bottom_traction_rows.append(
                    summarize_bottom_traction_row(
                        step,
                        t,
                        system,
                        n_samples=BOTTOM_SAMPLES,
                        fraction=BOTTOM_TRACTION_FRACTION,
                        x_min=BOTTOM_TRACTION_X_MIN,
                        x_max=BOTTOM_TRACTION_X_MAX,
                    )
                )
                bottom_wake_rows.append(
                    summarize_bottom_wake_pressure_row(
                        step,
                        t,
                        system,
                        n_x=200,
                        depths=(0.5, 1.0, 1.5, 2.0, 3.0),
                        fraction=BOTTOM_FRACTION,
                    )
                )

            if writer is not None:
                writer.write(system, t)

            system_n = system
            reporter.end_iter(step)

        if writer is not None:
            writer.close()

    os.makedirs(Path(RESULT_FILE).parent, exist_ok=True)
    np.savez(
        RESULT_FILE,
        diagnostic_times=np.asarray(DIAGNOSTIC_TIMES, dtype=np.float64),
        bottom_field_rows=np.asarray(bottom_field_rows, dtype=object),
        bottom_gradient_rows=np.asarray(bottom_gradient_rows, dtype=object),
        bottom_traction_rows=np.asarray(bottom_traction_rows, dtype=object),
        bottom_wake_rows=np.asarray(bottom_wake_rows, dtype=object),
    )
    print(f"Diagnostic rows saved to {RESULT_FILE}")


if __name__ == "__main__":
    main()
