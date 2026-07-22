"""
Layer 3: static two-layer Couette verification with viscosity jump.

This test checks whether the split-domain Nitsche coupling transfers viscous
traction correctly across a fitted, fixed interface with different viscosities.
There is no level-set advection, no remeshing, and no curvature force.

Geometry:
    Omega = [0, 1] x [0, 1]
    Omega_1 = top half,    y > 0.5, viscosity mu1
    Omega_2 = bottom half, y < 0.5, viscosity mu2

The exact solution is the two-layer Couette profile:
    u = (u_x(y), 0), p = 0
with
    [u] = 0
    mu1 * du1/dy = mu2 * du2/dy
    u_x(0) = 0, u_x(1) = 1

For a fitted mesh and P2 velocity, this piecewise-linear solution should be
represented to solver tolerance. Failure here points directly to the static
viscosity-jump/interface-traction coupling, before moving-interface effects.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(SRC_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import os
import numpy as np
import ufl
import dolfinx
import dolfinx.fem.petsc
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh

import systems


def make_split_square_mesh(N: int):
    if N % 2 != 0:
        raise ValueError("N must be even so that y=0.5 is fitted by mesh facets.")

    domain = mesh.create_unit_square(MPI.COMM_WORLD, N, N, cell_type=mesh.CellType.triangle)
    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(tdim, fdim)
    domain.topology.create_connectivity(fdim, tdim)

    num_cells = domain.topology.index_map(tdim).size_local
    cells = np.arange(num_cells, dtype=np.int32)
    cell_midpoints = mesh.compute_midpoints(domain, tdim, cells)
    cell_values = np.where(cell_midpoints[:, 1] > 0.5, 1, 2).astype(np.int32)
    cell_markers = mesh.meshtags(domain, tdim, cells, cell_values)

    num_facets = domain.topology.index_map(fdim).size_local
    facets = np.arange(num_facets, dtype=np.int32)
    facet_midpoints = mesh.compute_midpoints(domain, fdim, facets)
    x = facet_midpoints[:, 0]
    y = facet_midpoints[:, 1]

    marked_facets = []
    marked_values = []

    def add_marker(mask, value):
        ids = facets[mask]
        marked_facets.extend(ids.tolist())
        marked_values.extend([value] * len(ids))

    eps = 1.0e-12
    add_marker(np.logical_and(np.isclose(y, 0.5, atol=eps), x > eps) & (x < 1.0 - eps), 1)
    add_marker(np.isclose(y, 1.0, atol=eps), 2)
    add_marker(np.isclose(y, 0.0, atol=eps), 3)
    add_marker(np.isclose(x, 0.0, atol=eps), 4)
    add_marker(np.isclose(x, 1.0, atol=eps), 5)

    order = np.argsort(marked_facets)
    facet_markers = mesh.meshtags(
        domain,
        fdim,
        np.asarray(marked_facets, dtype=np.int32)[order],
        np.asarray(marked_values, dtype=np.int32)[order],
    )
    return domain, cell_markers, facet_markers


def couette_constants(mu1: float, mu2: float):
    tau = 2.0 * mu1 * mu2 / (mu1 + mu2)
    slope_top = tau / mu1
    slope_bottom = tau / mu2
    u_interface = mu1 / (mu1 + mu2)
    return tau, slope_top, slope_bottom, u_interface


def top_velocity_callable(mu1: float, mu2: float):
    _, slope_top, _, u_interface = couette_constants(mu1, mu2)

    def _u(xx):
        ux = u_interface + slope_top * (xx[1] - 0.5)
        return np.vstack((ux, np.zeros_like(xx[0])))

    return _u


def bottom_velocity_callable(mu1: float, mu2: float):
    _, _, slope_bottom, _ = couette_constants(mu1, mu2)

    def _u(xx):
        ux = slope_bottom * xx[1]
        return np.vstack((ux, np.zeros_like(xx[0])))

    return _u


def exact_top_ufl(domain, mu1: float, mu2: float):
    x = ufl.SpatialCoordinate(domain)
    _, slope_top, _, u_interface = couette_constants(mu1, mu2)
    return ufl.as_vector((u_interface + slope_top * (x[1] - 0.5), 0.0))


def exact_bottom_ufl(domain, mu1: float, mu2: float):
    x = ufl.SpatialCoordinate(domain)
    _, _, slope_bottom, _ = couette_constants(mu1, mu2)
    return ufl.as_vector((slope_bottom * x[1], 0.0))


def solve_one(N: int, mu1_value: float, mu2_value: float, alpha: float, verbose: bool):
    domain, cell_markers, facet_markers = make_split_square_mesh(N)

    system = systems.RisingBubbleDonat(domain, facet_markers, cell_markers)
    system.entity_maps = [system.entity_map_1, system.entity_map_2]

    p1 = fem.Function(system.U[0], name="p1")
    v1 = fem.Function(system.U[1], name="v1")
    p2 = fem.Function(system.U[2], name="p2")
    v2 = fem.Function(system.U[3], name="v2")
    sol = [p1, v1, p2, v2]
    q1, u1, q2, u2 = ufl.TestFunctions(system.U_global)

    qdeg = int(os.environ.get("COUETTE_QUADRATURE_DEGREE", "8"))
    dx = ufl.Measure("cell", domain, subdomain_data=cell_markers, metadata={"quadrature_degree": qdeg})
    dS = systems.custom_interior_measure(domain, facet_markers, cell_markers, 1)
    normal = ufl.FacetNormal(domain)("+")

    mu1 = fem.Constant(system.domain_1, PETSc.ScalarType(mu1_value))
    mu2 = fem.Constant(system.domain_2, PETSc.ScalarType(mu2_value))

    res = 2.0 * ufl.inner(mu1 * ufl.sym(ufl.grad(v1)), ufl.sym(ufl.grad(u1))) * dx(1)
    res -= p1 * ufl.div(u1) * dx(1)
    res += q1 * ufl.div(v1) * dx(1)

    res += 2.0 * ufl.inner(mu2 * ufl.sym(ufl.grad(v2)), ufl.sym(ufl.grad(u2))) * dx(2)
    res -= p2 * ufl.div(u2) * dx(2)
    res += q2 * ufl.div(v2) * dx(2)

    v_jump = v1("+") - v2("-")
    u_jump = u1("+") - u2("-")
    sigma_1 = -p1("+") * ufl.Identity(2) + 2.0 * mu1 * ufl.sym(ufl.grad(v1("+")))
    sigma_2 = -p2("-") * ufl.Identity(2) + 2.0 * mu2 * ufl.sym(ufl.grad(v2("-")))
    psi_1 = -q1("+") * ufl.Identity(2) + 2.0 * mu1 * ufl.sym(ufl.grad(u1("+")))
    psi_2 = -q2("-") * ufl.Identity(2) + 2.0 * mu2 * ufl.sym(ufl.grad(u2("-")))
    sigma_avg = 0.5 * (sigma_1 + sigma_2)
    psi_avg = 0.5 * (psi_1 + psi_2)
    mu_avg = 2.0 * mu1 * mu2 / (mu1 + mu2)
    h_avg = ufl.avg(ufl.CellDiameter(domain))

    res += alpha * mu_avg / h_avg * ufl.inner(v_jump, u_jump) * dS(1)
    res += -ufl.dot(ufl.dot(sigma_avg, normal), u_jump) * dS(1)
    res += -ufl.dot(ufl.dot(psi_avg, normal), v_jump) * dS(1)

    bc_top = fem.Function(system.U[1])
    bc_top.interpolate(top_velocity_callable(mu1_value, mu2_value))
    bc_bottom = fem.Function(system.U[3])
    bc_bottom.interpolate(bottom_velocity_callable(mu1_value, mu2_value))

    def exterior_top(xx):
        return np.logical_or.reduce((
            np.isclose(xx[1], 1.0),
            np.isclose(xx[0], 0.0),
            np.isclose(xx[0], 1.0),
        ))

    def exterior_bottom(xx):
        return np.logical_or.reduce((
            np.isclose(xx[1], 0.0),
            np.isclose(xx[0], 0.0),
            np.isclose(xx[0], 1.0),
        ))

    bcs = [
        fem.dirichletbc(bc_top, fem.locate_dofs_geometrical(system.U[1], exterior_top)),
        fem.dirichletbc(bc_bottom, fem.locate_dofs_geometrical(system.U[3], exterior_bottom)),
    ]

    p_pin = fem.Function(system.U[0])
    p_pin.x.array[:] = 0.0

    def pin_point(xx):
        return np.logical_and(np.isclose(xx[0], 0.0), np.isclose(xx[1], 1.0))

    dofs_pin = fem.locate_dofs_geometrical(system.U[0], pin_point)
    bcs.append(fem.dirichletbc(p_pin, dofs_pin))

    for f in sol:
        f.x.array[:] = 0.0

    petsc_options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_24": 1,
        "mat_mumps_icntl_25": 0,
        "mat_mumps_cntl_3": 1e-6,
        "snes_max_it": 50,
        "snes_rtol": 1.0e-12,
        "snes_atol": 1.0e-12,
    }
    problem = dolfinx.fem.petsc.NonlinearProblem(
        ufl.extract_blocks(res),
        sol,
        bcs=bcs,
        petsc_options=petsc_options,
        petsc_options_prefix=f"couette_N{N}_mu{mu1_value}_{mu2_value}_a{alpha}_",
        entity_maps=system.entity_maps,
    )
    xvec = problem.x
    dolfinx.fem.petsc.assign(sol, xvec)
    problem.solver.solve(None, xvec)
    reason = problem.solver.getConvergedReason()
    iters = problem.solver.getIterationNumber()

    dx1 = ufl.Measure("dx", domain=system.domain_1, metadata={"quadrature_degree": qdeg})
    dx2 = ufl.Measure("dx", domain=system.domain_2, metadata={"quadrature_degree": qdeg})
    u1_ex = exact_top_ufl(system.domain_1, mu1_value, mu2_value)
    u2_ex = exact_bottom_ufl(system.domain_2, mu1_value, mu2_value)
    err_u1 = v1 - u1_ex
    err_u2 = v2 - u2_ex

    L2_u_sq = fem.assemble_scalar(fem.form(ufl.inner(err_u1, err_u1) * dx1))
    L2_u_sq += fem.assemble_scalar(fem.form(ufl.inner(err_u2, err_u2) * dx2))
    H1_u_sq = fem.assemble_scalar(fem.form(
        (ufl.inner(err_u1, err_u1) + ufl.inner(ufl.grad(err_u1), ufl.grad(err_u1))) * dx1
    ))
    H1_u_sq += fem.assemble_scalar(fem.form(
        (ufl.inner(err_u2, err_u2) + ufl.inner(ufl.grad(err_u2), ufl.grad(err_u2))) * dx2
    ))
    p_l2_sq = fem.assemble_scalar(fem.form(p1 * p1 * dx1)) + fem.assemble_scalar(fem.form(p2 * p2 * dx2))
    div_sq = fem.assemble_scalar(fem.form(ufl.div(v1) ** 2 * dx1))
    div_sq += fem.assemble_scalar(fem.form(ufl.div(v2) ** 2 * dx2))

    tangent = ufl.as_vector((1.0, 0.0))
    stress1 = 2.0 * mu1 * ufl.sym(ufl.grad(v1("+")))
    stress2 = 2.0 * mu2 * ufl.sym(ufl.grad(v2("-")))
    traction1 = ufl.dot(stress1, normal)
    traction2 = ufl.dot(stress2, normal)
    traction_jump = traction1 - traction2
    tau_exact, _, _, _ = couette_constants(mu1_value, mu2_value)
    signed_tau_exact = -tau_exact

    jump_form = fem.form(ufl.inner(v_jump, v_jump) * dS(1), entity_maps=system.entity_maps)
    traction_jump_form = fem.form(
        ufl.inner(traction_jump, traction_jump) * dS(1), entity_maps=system.entity_maps
    )
    length_form = fem.form(1.0 * dS(1), entity_maps=system.entity_maps)
    tau1_form = fem.form(ufl.inner(traction1, tangent) * dS(1), entity_maps=system.entity_maps)
    tau2_form = fem.form(ufl.inner(traction2, tangent) * dS(1), entity_maps=system.entity_maps)

    L2_u = np.sqrt(domain.comm.allreduce(L2_u_sq, op=MPI.SUM))
    H1_u = np.sqrt(domain.comm.allreduce(H1_u_sq, op=MPI.SUM))
    p_l2 = np.sqrt(domain.comm.allreduce(p_l2_sq, op=MPI.SUM))
    div_l2 = np.sqrt(domain.comm.allreduce(div_sq, op=MPI.SUM))
    jump_l2 = np.sqrt(domain.comm.allreduce(fem.assemble_scalar(jump_form), op=MPI.SUM))
    traction_jump_l2 = np.sqrt(domain.comm.allreduce(fem.assemble_scalar(traction_jump_form), op=MPI.SUM))
    interface_length = domain.comm.allreduce(fem.assemble_scalar(length_form), op=MPI.SUM)
    tau1_avg = domain.comm.allreduce(fem.assemble_scalar(tau1_form), op=MPI.SUM) / interface_length
    tau2_avg = domain.comm.allreduce(fem.assemble_scalar(tau2_form), op=MPI.SUM) / interface_length
    tau_avg = 0.5 * (tau1_avg + tau2_avg)
    tau_rel_error = (tau_avg - signed_tau_exact) / signed_tau_exact

    if verbose and domain.comm.rank == 0:
        print(
            f"N={N}, mu=({mu1_value},{mu2_value}), alpha={alpha}: "
            f"reason={reason}, iters={iters}, jump/L2u={jump_l2 / max(L2_u, 1e-300):.3e}, "
            f"tau_avg={tau_avg:.6e}, exact={signed_tau_exact:.6e}"
        )

    return {
        "N": N,
        "h": 1.0 / N,
        "mu1": mu1_value,
        "mu2": mu2_value,
        "alpha": alpha,
        "L2_u": L2_u,
        "H1_u": H1_u,
        "p_l2": p_l2,
        "div_l2": div_l2,
        "jump_l2": jump_l2,
        "traction_jump_l2": traction_jump_l2,
        "tau1_avg": tau1_avg,
        "tau2_avg": tau2_avg,
        "tau_avg": tau_avg,
        "tau_exact": signed_tau_exact,
        "tau_rel_error": tau_rel_error,
        "reason": reason,
        "iters": iters,
    }


def parse_float_list(value: str):
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value: str):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main():
    Ns = parse_int_list(os.environ.get("COUETTE_NS", "16,32,64"))
    alphas = parse_float_list(os.environ.get("COUETTE_ALPHAS", "6,20,50,100"))
    mu_pairs_text = os.environ.get("COUETTE_MU_PAIRS", "1:1,10:1")
    mu_pairs = []
    for pair in mu_pairs_text.split(","):
        left, right = pair.split(":")
        mu_pairs.append((float(left), float(right)))

    verbose = os.environ.get("COUETTE_VERBOSE", "0") == "1"
    rows = []
    for mu1, mu2 in mu_pairs:
        for alpha in alphas:
            for N in Ns:
                rows.append(solve_one(N, mu1, mu2, alpha, verbose))

    if MPI.COMM_WORLD.rank == 0:
        print("\n" + "=" * 132)
        print("STATIC TWO-LAYER COUETTE NITSCHE VERIFICATION")
        print("=" * 132)
        print(
            f"{'mu1':>6} {'mu2':>6} {'alpha':>8} {'N':>6} {'L2_u':>12} {'H1_u':>12} "
            f"{'jump_l2':>12} {'tr_jump':>12} {'tau_avg':>12} {'tau_ex':>12} {'tau_rel':>12}"
        )
        for r in rows:
            print(
                f"{r['mu1']:6.2f} {r['mu2']:6.2f} {r['alpha']:8.2f} {r['N']:6d} "
                f"{r['L2_u']:12.4e} {r['H1_u']:12.4e} {r['jump_l2']:12.4e} "
                f"{r['traction_jump_l2']:12.4e} {r['tau_avg']:12.4e} "
                f"{r['tau_exact']:12.4e} {r['tau_rel_error']:12.4e}"
            )
        print("=" * 132)

        out = os.environ.get("COUETTE_RESULTS_FILE", "results/verify_two_layer_couette.npz")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        np.savez(
            out,
            N=np.asarray([r["N"] for r in rows], dtype=int),
            h=np.asarray([r["h"] for r in rows], dtype=float),
            mu1=np.asarray([r["mu1"] for r in rows], dtype=float),
            mu2=np.asarray([r["mu2"] for r in rows], dtype=float),
            alpha=np.asarray([r["alpha"] for r in rows], dtype=float),
            L2_u=np.asarray([r["L2_u"] for r in rows], dtype=float),
            H1_u=np.asarray([r["H1_u"] for r in rows], dtype=float),
            p_l2=np.asarray([r["p_l2"] for r in rows], dtype=float),
            div_l2=np.asarray([r["div_l2"] for r in rows], dtype=float),
            jump_l2=np.asarray([r["jump_l2"] for r in rows], dtype=float),
            traction_jump_l2=np.asarray([r["traction_jump_l2"] for r in rows], dtype=float),
            tau1_avg=np.asarray([r["tau1_avg"] for r in rows], dtype=float),
            tau2_avg=np.asarray([r["tau2_avg"] for r in rows], dtype=float),
            tau_avg=np.asarray([r["tau_avg"] for r in rows], dtype=float),
            tau_exact=np.asarray([r["tau_exact"] for r in rows], dtype=float),
            tau_rel_error=np.asarray([r["tau_rel_error"] for r in rows], dtype=float),
            reason=np.asarray([r["reason"] for r in rows], dtype=int),
            iters=np.asarray([r["iters"] for r in rows], dtype=int),
        )
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
