"""
Layer 2: static split-domain manufactured-solution verification.

This test takes the single-phase MMS from verify_single_phase_mms.py and solves
it on a fixed two-subdomain mesh with a circular internal interface. The
material parameters are equal on both sides:

    rho1 = rho2, mu1 = mu2, sigma = 0

The interface is not moved, no level set is advected, and no remeshing or field
output is performed. The only new ingredient compared to the single-domain MMS
is the split-domain formulation plus Nitsche coupling across the interface.

If this converges like the single-domain MMS, the equal-property static Nitsche
coupling is verified. If it fails, the issue is already present before material
contrast and mesh movement are introduced.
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
import basix.ufl
import dolfinx
import dolfinx.fem.petsc
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem

import moving_mesh as mm
import systems


def _rates(errors, hs):
    rates = [np.nan]
    for i in range(1, len(errors)):
        if errors[i] > 0 and errors[i - 1] > 0:
            rates.append(np.log(errors[i - 1] / errors[i]) / np.log(hs[i - 1] / hs[i]))
        else:
            rates.append(np.nan)
    return np.asarray(rates)


def make_circle_mesh(h, radius=0.25, center=(0.5, 0.5), n_points=None):
    if n_points is None:
        n_points = max(240, int(4.0 * np.pi * radius / h))
    theta = np.linspace(0.0, 2.0 * np.pi, n_points)
    x = center[0] + radius * np.cos(theta)
    y = center[1] + radius * np.sin(theta)
    interface = np.array([x, y, np.zeros_like(x)]).T
    interface[-1] = interface[0]
    # Point (0.1, 0.1) is outside the inner circle and is labelled as domain 1.
    marker = (np.array([0.1, 0.1, 0.0]), 0)
    return mm.create_gmsh_structures([interface], marker, (0.0, 0.0, 1.0, 1.0), h, h)


def exact_fields(domain):
    x = ufl.SpatialCoordinate(domain)
    pi = np.pi
    u_ex = ufl.as_vector((
        ufl.sin(pi * x[0]) ** 2 * ufl.sin(2.0 * pi * x[1]),
        -ufl.sin(pi * x[1]) ** 2 * ufl.sin(2.0 * pi * x[0]),
    ))
    p_ex = ufl.cos(pi * x[0]) * ufl.cos(pi * x[1])
    return u_ex, p_ex


def u_exact_callable(xx):
    pi = np.pi
    return np.vstack((
        np.sin(pi * xx[0]) ** 2 * np.sin(2.0 * pi * xx[1]),
        -np.sin(pi * xx[1]) ** 2 * np.sin(2.0 * pi * xx[0]),
    ))


def p_exact_callable(xx):
    pi = np.pi
    return np.cos(pi * xx[0]) * np.cos(pi * xx[1])


def solve_one(h, rho, mu, alpha, include_convection, verbose):
    domain, cell_markers, facet_markers = make_circle_mesh(h)
    domain.topology.create_connectivity(domain.topology.dim, domain.topology.dim)

    system = systems.RisingBubbleDonat(domain, facet_markers, cell_markers)
    system.entity_maps = [system.entity_map_1, system.entity_map_2]

    p1 = fem.Function(system.U[0], name="p1")
    v1 = fem.Function(system.U[1], name="v1")
    p2 = fem.Function(system.U[2], name="p2")
    v2 = fem.Function(system.U[3], name="v2")
    sol = [p1, v1, p2, v2]
    q1, u1, q2, u2 = ufl.TestFunctions(system.U_global)

    qdeg = int(os.environ.get("SPLIT_MMS_QUADRATURE_DEGREE", "8"))
    dx = ufl.Measure("cell", domain, subdomain_data=cell_markers, metadata={"quadrature_degree": qdeg})
    dS = systems.custom_interior_measure(domain, facet_markers, cell_markers, 1)
    n = ufl.FacetNormal(domain)
    normal = n("+")

    rho1 = fem.Constant(system.domain_1, PETSc.ScalarType(rho))
    rho2 = fem.Constant(system.domain_2, PETSc.ScalarType(rho))
    mu1 = fem.Constant(system.domain_1, PETSc.ScalarType(mu))
    mu2 = fem.Constant(system.domain_2, PETSc.ScalarType(mu))

    x = ufl.SpatialCoordinate(domain)
    pi = np.pi
    u_ex = ufl.as_vector((
        ufl.sin(pi * x[0]) ** 2 * ufl.sin(2.0 * pi * x[1]),
        -ufl.sin(pi * x[1]) ** 2 * ufl.sin(2.0 * pi * x[0]),
    ))
    p_ex = ufl.cos(pi * x[0]) * ufl.cos(pi * x[1])
    conv_ex = ufl.dot(u_ex, ufl.grad(u_ex)) if include_convection else ufl.as_vector((0.0, 0.0))
    f_ex = conv_ex + (-ufl.div(2.0 * mu * ufl.sym(ufl.grad(u_ex))) + ufl.grad(p_ex)) / rho

    conv1 = ufl.dot(v1, ufl.grad(v1)) if include_convection else ufl.as_vector((0.0, 0.0))
    conv2 = ufl.dot(v2, ufl.grad(v2)) if include_convection else ufl.as_vector((0.0, 0.0))

    res = ufl.inner(rho1 * conv1, u1) * dx(1)
    res += 2.0 * ufl.inner(mu1 * ufl.sym(ufl.grad(v1)), ufl.sym(ufl.grad(u1))) * dx(1)
    res -= p1 * ufl.div(u1) * dx(1)
    res -= rho1 * ufl.inner(f_ex, u1) * dx(1)
    res += q1 * ufl.div(v1) * dx(1)

    res += ufl.inner(rho2 * conv2, u2) * dx(2)
    res += 2.0 * ufl.inner(mu2 * ufl.sym(ufl.grad(v2)), ufl.sym(ufl.grad(u2))) * dx(2)
    res -= p2 * ufl.div(u2) * dx(2)
    res -= rho2 * ufl.inner(f_ex, u2) * dx(2)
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

    # Boundary condition: exact velocity on all exterior facets of domain 1.
    # The inner phase has no exterior boundary in this circle-in-square setup.
    bc_fun = fem.Function(system.U[1])
    bc_fun.interpolate(u_exact_callable)
    bcs = []
    for marker_id in [2, 4, 6, 8]:
        dofs = fem.locate_dofs_topological(
            system.U[1], domain.topology.dim - 1, system.facet_markers_1.find(marker_id)
        )
        if len(dofs):
            bcs.append(fem.dirichletbc(bc_fun, dofs))

    # Pin p1 at the top-left corner, matching the exact pressure. This fixes the
    # global pressure constant with a nonzero value p_exact(0, 1) = -1.
    # global pressure constant; p2 is tied through interface traction coupling.
    def pin_point(xx):
        return np.logical_and(np.isclose(xx[0], 0.0), np.isclose(xx[1], 1.0))

    p_pin = fem.Function(system.U[0])
    p_pin.interpolate(p_exact_callable)
    dofs_pin = fem.locate_dofs_geometrical(system.U[0], pin_point)
    bcs.append(fem.dirichletbc(p_pin, dofs_pin))

    initial_guess = os.environ.get("SPLIT_MMS_INITIAL_GUESS", "zero").lower()
    if initial_guess == "exact":
        v1.interpolate(u_exact_callable)
        v2.interpolate(u_exact_callable)
        p1.interpolate(p_exact_callable)
        p2.interpolate(p_exact_callable)
    elif initial_guess == "zero":
        for f in sol:
            f.x.array[:] = 0.0
        if len(dofs_pin):
            p1.x.array[dofs_pin] = p_pin.x.array[dofs_pin]
    else:
        raise ValueError(f"Unknown SPLIT_MMS_INITIAL_GUESS={initial_guess}")

    petsc_options = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "mat_mumps_icntl_24": 1,
        "mat_mumps_icntl_25": 0,
        "mat_mumps_cntl_3": 1e-6,
        "snes_max_it": 50,
        "snes_rtol": 1.0e-10,
        "snes_atol": 1.0e-10,
    }
    problem = dolfinx.fem.petsc.NonlinearProblem(
        ufl.extract_blocks(res),
        sol,
        bcs=bcs,
        petsc_options=petsc_options,
        petsc_options_prefix=f"split_mms_h{h}_",
        entity_maps=system.entity_maps,
    )
    xvec = problem.x
    dolfinx.fem.petsc.assign(sol, xvec)
    problem.solver.solve(None, xvec)
    reason = problem.solver.getConvergedReason()
    iters = problem.solver.getIterationNumber()

    u_ex_1, p_ex_1 = exact_fields(system.domain_1)
    u_ex_2, p_ex_2 = exact_fields(system.domain_2)
    dx1 = ufl.Measure("dx", domain=system.domain_1, metadata={"quadrature_degree": qdeg})
    dx2 = ufl.Measure("dx", domain=system.domain_2, metadata={"quadrature_degree": qdeg})

    err_u1 = v1 - u_ex_1
    err_u2 = v2 - u_ex_2
    raw_p1 = p1 - p_ex_1
    raw_p2 = p2 - p_ex_2
    area = fem.assemble_scalar(fem.form(1.0 * dx1)) + fem.assemble_scalar(fem.form(1.0 * dx2))
    p_mean_error = (
        fem.assemble_scalar(fem.form(raw_p1 * dx1))
        + fem.assemble_scalar(fem.form(raw_p2 * dx2))
    ) / area
    p_shift = fem.Constant(system.domain_1, PETSc.ScalarType(p_mean_error))
    p_shift2 = fem.Constant(system.domain_2, PETSc.ScalarType(p_mean_error))
    err_p1 = raw_p1 - p_shift
    err_p2 = raw_p2 - p_shift2

    L2_u_sq = fem.assemble_scalar(fem.form(ufl.inner(err_u1, err_u1) * dx1))
    L2_u_sq += fem.assemble_scalar(fem.form(ufl.inner(err_u2, err_u2) * dx2))
    H1_u_sq = fem.assemble_scalar(fem.form(
        (ufl.inner(err_u1, err_u1) + ufl.inner(ufl.grad(err_u1), ufl.grad(err_u1))) * dx1
    ))
    H1_u_sq += fem.assemble_scalar(fem.form(
        (ufl.inner(err_u2, err_u2) + ufl.inner(ufl.grad(err_u2), ufl.grad(err_u2))) * dx2
    ))
    L2_p_sq = fem.assemble_scalar(fem.form(err_p1 * err_p1 * dx1))
    L2_p_sq += fem.assemble_scalar(fem.form(err_p2 * err_p2 * dx2))
    div_sq = fem.assemble_scalar(fem.form(ufl.div(v1) ** 2 * dx1))
    div_sq += fem.assemble_scalar(fem.form(ufl.div(v2) ** 2 * dx2))

    jump_form = fem.form(ufl.inner(v_jump, v_jump) * dS(1), entity_maps=system.entity_maps)
    jump_l2 = np.sqrt(domain.comm.allreduce(fem.assemble_scalar(jump_form), op=MPI.SUM))

    L2_u = np.sqrt(domain.comm.allreduce(L2_u_sq, op=MPI.SUM))
    H1_u = np.sqrt(domain.comm.allreduce(H1_u_sq, op=MPI.SUM))
    L2_p = np.sqrt(domain.comm.allreduce(L2_p_sq, op=MPI.SUM))
    div_l2 = np.sqrt(domain.comm.allreduce(div_sq, op=MPI.SUM))

    if verbose and domain.comm.rank == 0:
        print(f"h={h}: reason={reason}, iters={iters}, bcs={len(bcs)}, p_mean_error={p_mean_error:.3e}")

    return {
        "h": h,
        "L2_u": L2_u,
        "H1_u": H1_u,
        "L2_p": L2_p,
        "div_l2": div_l2,
        "jump_l2": jump_l2,
        "reason": reason,
        "iters": iters,
        "p_mean_error": p_mean_error,
    }


def main():
    hs_text = os.environ.get("SPLIT_MMS_HS", "0.1,0.05,0.025")
    hs = [float(v.strip()) for v in hs_text.split(",") if v.strip()]
    rho = float(os.environ.get("SPLIT_MMS_RHO", "1.0"))
    mu = float(os.environ.get("SPLIT_MMS_MU", "1.0"))
    alpha = float(os.environ.get("SPLIT_MMS_ALPHA", "50.0"))
    include_convection = os.environ.get("SPLIT_MMS_CONVECTION", "1") == "1"
    verbose = os.environ.get("SPLIT_MMS_VERBOSE", "0") == "1"
    outfile = os.environ.get("SPLIT_MMS_RESULTS_FILE", "results/verify_split_domain_mms.npz")

    results = [solve_one(h, rho, mu, alpha, include_convection, verbose) for h in hs]
    h_arr = np.asarray([r["h"] for r in results])
    L2_u = np.asarray([r["L2_u"] for r in results])
    H1_u = np.asarray([r["H1_u"] for r in results])
    L2_p = np.asarray([r["L2_p"] for r in results])
    div_l2 = np.asarray([r["div_l2"] for r in results])
    jump_l2 = np.asarray([r["jump_l2"] for r in results])
    rate_L2_u = _rates(L2_u, h_arr)
    rate_H1_u = _rates(H1_u, h_arr)
    rate_L2_p = _rates(L2_p, h_arr)

    if MPI.COMM_WORLD.rank == 0:
        print("")
        print("=" * 104)
        print("STATIC SPLIT-DOMAIN MMS VERIFICATION")
        print(f"rho1=rho2={rho}, mu1=mu2={mu}, alpha={alpha}, convection={'on' if include_convection else 'off'}")
        print("=" * 104)
        print(f"{'h':>10} {'L2_u':>12} {'rate':>8} {'H1_u':>12} {'rate':>8} {'L2_p':>12} {'rate':>8} {'div_l2':>12} {'jump_l2':>12}")
        for i, r in enumerate(results):
            print(
                f"{h_arr[i]:10.4e} "
                f"{L2_u[i]:12.4e} {rate_L2_u[i]:8.3f} "
                f"{H1_u[i]:12.4e} {rate_H1_u[i]:8.3f} "
                f"{L2_p[i]:12.4e} {rate_L2_p[i]:8.3f} "
                f"{div_l2[i]:12.4e} {jump_l2[i]:12.4e}"
            )
        print("=" * 104)

        os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
        np.savez(
            outfile,
            h=h_arr,
            rho=rho,
            mu=mu,
            alpha=alpha,
            convection=include_convection,
            L2_u=L2_u,
            H1_u=H1_u,
            L2_p=L2_p,
            div_l2=div_l2,
            jump_l2=jump_l2,
            rate_L2_u=rate_L2_u,
            rate_H1_u=rate_H1_u,
            rate_L2_p=rate_L2_p,
            reason=np.asarray([r["reason"] for r in results]),
            iters=np.asarray([r["iters"] for r in results]),
            p_mean_error=np.asarray([r["p_mean_error"] for r in results]),
        )
        print(f"Saved: {outfile}")


if __name__ == "__main__":
    main()
