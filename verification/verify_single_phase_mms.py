"""
Layer 1B: single-phase manufactured-solution verification.

This test checks the bulk Navier-Stokes/Stokes discretization without any
interface, remeshing, level set, or transfer. It uses the same basic finite
element choices as the rising-bubble code:

    * P2 velocity, P1 pressure
    * residual form with 2 mu sym(grad(u))
    * optional nonlinear convection
    * one pressure pin
    * MUMPS LU through dolfinx NonlinearProblem

The exact velocity is divergence-free:

    u_x = sin(pi x)^2 sin(2 pi y)
    u_y = -sin(pi y)^2 sin(2 pi x)
    p   = sin(pi x) cos(pi y)

The body force is generated from the exact fields, so the exact solution
satisfies the continuous equations. Pressure errors are reported after removing
the mean offset, which is the standard comparison for incompressible flow.

Outputs a compact npz file only. No per-step field output is written.
"""

import os
import numpy as np
import ufl
import basix.ufl
import dolfinx
import dolfinx.fem.petsc
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh


def _rates(errors, hs):
    rates = [np.nan]
    for i in range(1, len(errors)):
        if errors[i] > 0 and errors[i - 1] > 0:
            rates.append(np.log(errors[i - 1] / errors[i]) / np.log(hs[i - 1] / hs[i]))
        else:
            rates.append(np.nan)
    return np.asarray(rates)


def solve_one(N: int, mu: float, rho: float, include_convection: bool, verbose: bool):
    comm = MPI.COMM_WORLD
    domain = mesh.create_unit_square(comm, N, N, cell_type=mesh.CellType.triangle)
    ddim = domain.geometry.dim
    cell_name = domain.topology.cell_name()

    P1 = basix.ufl.element("Lagrange", cell_name, 1)
    P2_vec = basix.ufl.element("Lagrange", cell_name, 2, shape=(ddim,))
    V_p = fem.functionspace(domain, P1)
    V_v = fem.functionspace(domain, P2_vec)
    W = ufl.MixedFunctionSpace(V_p, V_v)

    p = fem.Function(V_p, name="p")
    v = fem.Function(V_v, name="v")
    sol = [p, v]
    q, u = ufl.TestFunctions(W)

    x = ufl.SpatialCoordinate(domain)
    pi = np.pi
    u_exact = ufl.as_vector((
        ufl.sin(pi * x[0]) ** 2 * ufl.sin(2.0 * pi * x[1]),
        -ufl.sin(pi * x[1]) ** 2 * ufl.sin(2.0 * pi * x[0]),
    ))
    p_exact = ufl.sin(pi * x[0]) * ufl.cos(pi * x[1])

    mu_c = fem.Constant(domain, PETSc.ScalarType(mu))
    rho_c = fem.Constant(domain, PETSc.ScalarType(rho))
    conv_exact = ufl.dot(u_exact, ufl.grad(u_exact)) if include_convection else ufl.as_vector((0.0, 0.0))
    f_exact = conv_exact + (-ufl.div(2.0 * mu_c * ufl.sym(ufl.grad(u_exact))) + ufl.grad(p_exact)) / rho_c

    conv = ufl.dot(v, ufl.grad(v)) if include_convection else ufl.as_vector((0.0, 0.0))
    qdeg = int(os.environ.get("MMS_QUADRATURE_DEGREE", "8"))
    dxq = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": qdeg})

    res = ufl.inner(rho_c * conv, u) * dxq
    res += 2.0 * ufl.inner(mu_c * ufl.sym(ufl.grad(v)), ufl.sym(ufl.grad(u))) * dxq
    res -= p * ufl.div(u) * dxq
    res -= rho_c * ufl.inner(f_exact, u) * dxq
    res += q * ufl.div(v) * dxq

    def u_exact_callable(xx):
        return np.vstack((
            np.sin(pi * xx[0]) ** 2 * np.sin(2.0 * pi * xx[1]),
            -np.sin(pi * xx[1]) ** 2 * np.sin(2.0 * pi * xx[0]),
        ))

    def p_exact_callable(xx):
        return np.sin(pi * xx[0]) * np.cos(pi * xx[1])

    def on_boundary(xx):
        return (
            np.isclose(xx[0], 0.0)
            | np.isclose(xx[0], 1.0)
            | np.isclose(xx[1], 0.0)
            | np.isclose(xx[1], 1.0)
        )

    bc_v_fun = fem.Function(V_v)
    bc_v_fun.interpolate(u_exact_callable)
    boundary_facets = mesh.locate_entities_boundary(domain, ddim - 1, on_boundary)
    dofs_v = fem.locate_dofs_topological(V_v, ddim - 1, boundary_facets)
    bc_v = fem.dirichletbc(bc_v_fun, dofs_v)

    # Pin one pressure dof. The pressure error below is also mean-corrected.
    def pin_point(xx):
        return np.logical_and(np.isclose(xx[0], 0.0), np.isclose(xx[1], 1.0))

    p_pin_fun = fem.Function(V_p)
    p_pin_fun.interpolate(p_exact_callable)
    dofs_pin = fem.locate_dofs_geometrical(V_p, pin_point)
    bc_p = fem.dirichletbc(p_pin_fun, dofs_pin)

    initial_guess = os.environ.get("MMS_INITIAL_GUESS", "zero").lower()
    if initial_guess == "exact":
        v.interpolate(u_exact_callable)
        p.interpolate(p_exact_callable)
    elif initial_guess == "perturbed":
        rng = np.random.default_rng(1234 + N)
        v.interpolate(u_exact_callable)
        p.interpolate(p_exact_callable)
        v.x.array[:] += 0.1 * rng.standard_normal(v.x.array.shape)
        p.x.array[:] += 0.1 * rng.standard_normal(p.x.array.shape)
    elif initial_guess == "zero":
        v.x.array[:] = 0.0
        p.x.array[:] = 0.0
        if len(dofs_pin):
            p.x.array[dofs_pin] = p_pin_fun.x.array[dofs_pin]
    else:
        raise ValueError(f"Unknown MMS_INITIAL_GUESS={initial_guess}")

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
        bcs=[bc_p, bc_v],
        petsc_options=petsc_options,
        petsc_options_prefix=f"mms_N{N}_",
    )
    xvec = problem.x
    dolfinx.fem.petsc.assign(sol, xvec)
    problem.solver.solve(None, xvec)
    reason = problem.solver.getConvergedReason()
    iters = problem.solver.getIterationNumber()

    err_u = v - u_exact
    raw_err_p = p - p_exact
    area = comm.allreduce(fem.assemble_scalar(fem.form(1.0 * dxq)), op=MPI.SUM)
    p_mean_error = comm.allreduce(fem.assemble_scalar(fem.form(raw_err_p * dxq)), op=MPI.SUM) / area
    err_p = raw_err_p - fem.Constant(domain, PETSc.ScalarType(p_mean_error))

    L2_u = np.sqrt(comm.allreduce(fem.assemble_scalar(fem.form(ufl.inner(err_u, err_u) * dxq)), op=MPI.SUM))
    H1_u = np.sqrt(comm.allreduce(fem.assemble_scalar(fem.form(
        (ufl.inner(err_u, err_u) + ufl.inner(ufl.grad(err_u), ufl.grad(err_u))) * dxq
    )), op=MPI.SUM))
    L2_p = np.sqrt(comm.allreduce(fem.assemble_scalar(fem.form(err_p * err_p * dxq)), op=MPI.SUM))
    L2_p_raw = np.sqrt(comm.allreduce(fem.assemble_scalar(fem.form(raw_err_p * raw_err_p * dxq)), op=MPI.SUM))
    div_l2 = np.sqrt(comm.allreduce(fem.assemble_scalar(fem.form(ufl.div(v) ** 2 * dxq)), op=MPI.SUM))

    u_ex_interp = fem.Function(V_v)
    p_ex_interp = fem.Function(V_p)
    u_ex_interp.interpolate(u_exact_callable)
    p_ex_interp.interpolate(p_exact_callable)
    max_u = comm.allreduce(float(np.max(np.abs(v.x.array - u_ex_interp.x.array))), op=MPI.MAX)
    max_p = comm.allreduce(float(np.max(np.abs(p.x.array - p_ex_interp.x.array))), op=MPI.MAX)

    if verbose and comm.rank == 0:
        print(f"N={N}: reason={reason}, iters={iters}, p_mean_error={p_mean_error:.3e}")

    return {
        "N": N,
        "h": 1.0 / N,
        "L2_u": L2_u,
        "H1_u": H1_u,
        "L2_p": L2_p,
        "L2_p_raw": L2_p_raw,
        "div_l2": div_l2,
        "max_u": max_u,
        "max_p": max_p,
        "reason": reason,
        "iters": iters,
        "p_mean_error": p_mean_error,
    }


def main():
    Ns_text = os.environ.get("MMS_NS", "8,16,32,64")
    Ns = [int(v.strip()) for v in Ns_text.split(",") if v.strip()]
    mu = float(os.environ.get("MMS_MU", "1.0"))
    rho = float(os.environ.get("MMS_RHO", "1.0"))
    include_convection = os.environ.get("MMS_CONVECTION", "1") == "1"
    initial_guess = os.environ.get("MMS_INITIAL_GUESS", "zero").lower()
    verbose = os.environ.get("MMS_VERBOSE", "0") == "1"
    outfile = os.environ.get(
        "MMS_RESULTS_FILE",
        "results/verify_single_phase_mms.npz",
    )

    results = [solve_one(N, mu, rho, include_convection, verbose) for N in Ns]
    hs = np.asarray([r["h"] for r in results])
    L2_u = np.asarray([r["L2_u"] for r in results])
    H1_u = np.asarray([r["H1_u"] for r in results])
    L2_p = np.asarray([r["L2_p"] for r in results])
    L2_p_raw = np.asarray([r["L2_p_raw"] for r in results])
    div_l2 = np.asarray([r["div_l2"] for r in results])
    max_u = np.asarray([r["max_u"] for r in results])
    max_p = np.asarray([r["max_p"] for r in results])
    rate_L2_u = _rates(L2_u, hs)
    rate_H1_u = _rates(H1_u, hs)
    rate_L2_p = _rates(L2_p, hs)

    if MPI.COMM_WORLD.rank == 0:
        print("")
        print("=" * 86)
        print("SINGLE-PHASE MMS VERIFICATION")
        print(f"mu={mu}, rho={rho}, convection={'on' if include_convection else 'off'}, initial={initial_guess}")
        print("=" * 86)
        print(f"{'N':>6} {'h':>10} {'L2_u':>12} {'rate':>8} {'H1_u':>12} {'rate':>8} {'L2_p':>12} {'rate':>8} {'div_l2':>12}")
        for i, r in enumerate(results):
            print(
                f"{r['N']:6d} {r['h']:10.4e} "
                f"{L2_u[i]:12.4e} {rate_L2_u[i]:8.3f} "
                f"{H1_u[i]:12.4e} {rate_H1_u[i]:8.3f} "
                f"{L2_p[i]:12.4e} {rate_L2_p[i]:8.3f} "
                f"{div_l2[i]:12.4e}"
            )
        print("=" * 86)

        os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
        np.savez(
            outfile,
            N=np.asarray([r["N"] for r in results]),
            h=hs,
            mu=mu,
            rho=rho,
            convection=include_convection,
            L2_u=L2_u,
            H1_u=H1_u,
            L2_p=L2_p,
            div_l2=div_l2,
            L2_p_raw=L2_p_raw,
            max_u=max_u,
            max_p=max_p,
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
