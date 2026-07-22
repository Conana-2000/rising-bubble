"""Poiseuille channel-flow sanity check.

This script checks the bulk single-phase Navier-Stokes weak form, the
Taylor-Hood P2/P1 discretization, the pressure pin, the symmetric viscous
operator, and the MUMPS LU solve path.

Domain: Omega = [0,1] x [0,1].
Analytical solution:
    u_exact = (4 y (1-y), 0)
    p_exact = 8 mu (1-x)
which satisfies -mu Delta u + grad p = 0, div u = 0, and (u . grad) u = 0.

Two modes (POISEUILLE_MODE env var):
    "steady"    : drop the transient term (du/dt) entirely; sanity-check the
                  steady weak form.
    "transient" : keep the transient term BUT initialise v_prev to u_exact so
                  that (v - v_prev)/dt vanishes at the exact solution. This
                  exercises the same code path as RisingBubble.

Code path:
    * P2 vector velocity, P1 scalar pressure
    * residual form, NonlinearProblem via SNES
    * MUMPS LU
    * pressure pinned at top-left corner with one Dirichlet dof
    * viscous term written as 2 mu eps(v) : eps(u)

NOTE on pressure pin: RisingBubble pins pressure to *zero* at a corner. Here
we pin to the *exact* pressure value at that corner so that
||p_h - p_exact||_L2 directly measures discretisation error rather than a
constant offset. The mechanism (one Dirichlet dof on V_p) is identical.

Output: results/verify_poiseuille_*.npz.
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

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
N = int(os.environ.get("POISEUILLE_N", "32"))
MU = float(os.environ.get("POISEUILLE_MU", "1.0"))
RHO = float(os.environ.get("POISEUILLE_RHO", "1.0"))
DT = float(os.environ.get("POISEUILLE_DT", "1.0"))
NUM_STEPS = int(os.environ.get("POISEUILLE_STEPS", "1"))
MODE = os.environ.get("POISEUILLE_MODE", "steady").lower()
VERBOSE = os.environ.get("POISEUILLE_VERBOSE", "0") == "1"
RESULTS_FILE = os.environ.get(
    "POISEUILLE_RESULTS_FILE",
    f"results/verify_poiseuille_{MODE}_N{N}_mu{MU}.npz",
)
assert MODE in ("steady", "transient"), f"unknown POISEUILLE_MODE={MODE}"

# ----------------------------------------------------------------------
# Mesh and spaces
# ----------------------------------------------------------------------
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
v_prev = fem.Function(V_v)
sol = [p, v]

q, u = ufl.TestFunctions(W)

# ----------------------------------------------------------------------
# Exact solution (UFL form for error norms; interpolation helper for IC/BC)
# ----------------------------------------------------------------------
x_ufl = ufl.SpatialCoordinate(domain)
u_exact_ufl = ufl.as_vector((4.0 * x_ufl[1] * (1.0 - x_ufl[1]), 0.0))
p_exact_ufl = 8.0 * MU * (1.0 - x_ufl[0])

def u_exact_callable(xx):
    return np.vstack((4.0 * xx[1] * (1.0 - xx[1]), np.zeros_like(xx[0])))

def p_exact_callable(xx):
    return 8.0 * MU * (1.0 - xx[0])

# ----------------------------------------------------------------------
# Residual (steady drops transient term; transient keeps it)
# ----------------------------------------------------------------------
mu_c = fem.Constant(domain, PETSc.ScalarType(MU))
rho_c = fem.Constant(domain, PETSc.ScalarType(RHO))
dt_c = fem.Constant(domain, PETSc.ScalarType(DT))
zero_vec = fem.Constant(domain, PETSc.ScalarType((0.0, 0.0)))

if MODE == "transient":
    res = ufl.inner(rho_c * (v - v_prev) / dt_c, u) * ufl.dx
else:
    res = 0
res += ufl.inner(rho_c * ufl.dot(v, ufl.grad(v)), u) * ufl.dx
res += 2.0 * ufl.inner(mu_c * ufl.sym(ufl.grad(v)),
                       ufl.sym(ufl.grad(u))) * ufl.dx
res -= p * ufl.div(u) * ufl.dx
res -= rho_c * ufl.inner(zero_vec, u) * ufl.dx
res += q * ufl.div(v) * ufl.dx

# ----------------------------------------------------------------------
# Boundary conditions: u = u_exact on all four sides; pin p at (0, 1)
# ----------------------------------------------------------------------
def _on_boundary(x_):
    on_x = np.isclose(x_[0], 0.0) | np.isclose(x_[0], 1.0)
    on_y = np.isclose(x_[1], 0.0) | np.isclose(x_[1], 1.0)
    return on_x | on_y

bc_v_fun = fem.Function(V_v)
bc_v_fun.interpolate(u_exact_callable)
boundary_facets = mesh.locate_entities_boundary(
    domain, ddim - 1, _on_boundary,
)
dofs_v = fem.locate_dofs_topological(V_v, ddim - 1, boundary_facets)
bc_v = fem.dirichletbc(bc_v_fun, dofs_v)

def _corner(x_):
    return np.logical_and(np.isclose(x_[0], 0.0), np.isclose(x_[1], 1.0))

dofs_pin = fem.locate_dofs_geometrical(V_p, _corner)
p_pin_fun = fem.Function(V_p)
p_pin_fun.interpolate(p_exact_callable)
bc_p = fem.dirichletbc(p_pin_fun, dofs_pin)

if VERBOSE:
    print(f"DEBUG dofs_pin={dofs_pin} (len={len(dofs_pin)})")
    if len(dofs_pin) > 0:
        print(f"DEBUG p_pin_value={p_pin_fun.x.array[dofs_pin[0]]}")
    print(f"DEBUG #v boundary dofs={len(dofs_v)}, v BC range=[{bc_v_fun.x.array.min()}, {bc_v_fun.x.array.max()}]")

bcs = [bc_p, bc_v]

# ----------------------------------------------------------------------
# Initial condition
#   steady   : v=0 is fine (no transient term in residual)
#   transient: set v_prev = u_exact so that (v - v_prev)/dt vanishes at exact
# ----------------------------------------------------------------------
v.x.array[:] = 0.0
p.x.array[:] = 0.0
v_prev.x.array[:] = 0.0
# Make sure the pinned dof carries the BC value in the initial guess. In
# practice the dolfinx + SNES BC mechanism applies the BC value at every
# iteration, but explicitly setting it here matches the value used in the
# residual evaluation and avoids surprises.
if len(dofs_pin) > 0:
    p.x.array[dofs_pin] = p_pin_fun.x.array[dofs_pin]
if MODE == "transient":
    v_prev.interpolate(u_exact_callable)
    v.interpolate(u_exact_callable)  # start from exact -> single step is identity

# ----------------------------------------------------------------------
# Solve (same options as RisingBubble.solve_nonlinear)
# ----------------------------------------------------------------------
petsc_options = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "mat_mumps_icntl_24": 1,
    "mat_mumps_icntl_25": 0,
    "mat_mumps_cntl_3": 1e-6,
    "snes_max_it": 50,
    "snes_rtol": 1.0e-9,
}
problem = dolfinx.fem.petsc.NonlinearProblem(
    ufl.extract_blocks(res),
    sol,
    bcs=bcs,
    petsc_options=petsc_options,
    petsc_options_prefix="poiseuille_",
)

for step in range(NUM_STEPS):
    xvec = problem.x
    dolfinx.fem.petsc.assign(sol, xvec)
    problem.solver.solve(None, xvec)
    converged = problem.solver.getConvergedReason()
    iters = problem.solver.getIterationNumber()
    if VERBOSE:
        print(f"step {step+1}/{NUM_STEPS}  converged={converged}  iters={iters}")
        print(f"  p range: [{p.x.array.min():.4f}, {p.x.array.max():.4f}]")
        print(f"  v range: [{v.x.array.min():.4f}, {v.x.array.max():.4f}]")
        if len(dofs_pin) > 0:
            print(f"  p at pin dof: {p.x.array[dofs_pin[0]]:.4f} (target {p_pin_fun.x.array[dofs_pin[0]]:.4f})")
    if MODE == "transient":
        v_prev.x.array[:] = v.x.array

# ----------------------------------------------------------------------
# Error norms
# ----------------------------------------------------------------------
err_v = v - u_exact_ufl
err_p = p - p_exact_ufl

L2_v_form = fem.form(ufl.inner(err_v, err_v) * ufl.dx)
H1_v_form = fem.form(
    ufl.inner(err_v, err_v) * ufl.dx
    + ufl.inner(ufl.grad(err_v), ufl.grad(err_v)) * ufl.dx
)
L2_p_form = fem.form(err_p * err_p * ufl.dx)
L2_v_ex_form = fem.form(ufl.inner(u_exact_ufl, u_exact_ufl) * ufl.dx)
L2_p_ex_form = fem.form(p_exact_ufl * p_exact_ufl * ufl.dx)

L2_v = np.sqrt(comm.allreduce(fem.assemble_scalar(L2_v_form), op=MPI.SUM))
H1_v = np.sqrt(comm.allreduce(fem.assemble_scalar(H1_v_form), op=MPI.SUM))
L2_p = np.sqrt(comm.allreduce(fem.assemble_scalar(L2_p_form), op=MPI.SUM))
L2_v_ex = np.sqrt(comm.allreduce(fem.assemble_scalar(L2_v_ex_form), op=MPI.SUM))
L2_p_ex = np.sqrt(comm.allreduce(fem.assemble_scalar(L2_p_ex_form), op=MPI.SUM))

rel_L2_v = L2_v / max(L2_v_ex, 1e-300)
rel_L2_p = L2_p / max(L2_p_ex, 1e-300)

u_ex_proj = fem.Function(V_v)
u_ex_proj.interpolate(u_exact_callable)
p_ex_proj = fem.Function(V_p)
p_ex_proj.interpolate(p_exact_callable)
max_err_v = float(np.max(np.abs(v.x.array - u_ex_proj.x.array)))
max_err_p = float(np.max(np.abs(p.x.array - p_ex_proj.x.array)))

if comm.rank == 0:
    h = 1.0 / N
    print("")
    print("=" * 68)
    print(f"POISEUILLE SANITY  mode={MODE}  N={N}  h~={h:.4f}  mu={MU}  rho={RHO}")
    print("=" * 68)
    print(f"  ||u - u_ex||_L2              = {L2_v:.3e}")
    print(f"  ||u - u_ex||_L2 / ||u_ex||   = {rel_L2_v:.3e}")
    print(f"  ||u - u_ex||_H1              = {H1_v:.3e}")
    print(f"  ||p - p_ex||_L2              = {L2_p:.3e}")
    print(f"  ||p - p_ex||_L2 / ||p_ex||   = {rel_L2_p:.3e}")
    print(f"  max |v_h - I(u_ex)| at dofs  = {max_err_v:.3e}")
    print(f"  max |p_h - I(p_ex)| at dofs  = {max_err_p:.3e}")
    print("=" * 68)
    print("Expected: errors should be at machine precision (~1e-10 or less)")
    print("because u_exact in P2 and p_exact in P1 lie exactly in the FE space")
    print("and (u . grad) u = 0 for Poiseuille.")
    print("=" * 68)

    os.makedirs(os.path.dirname(RESULTS_FILE) or ".", exist_ok=True)
    np.savez(
        RESULTS_FILE,
        N=N, mu=MU, rho=RHO, mode=MODE,
        L2_v=L2_v, H1_v=H1_v, L2_p=L2_p,
        rel_L2_v=rel_L2_v, rel_L2_p=rel_L2_p,
        max_err_v=max_err_v, max_err_p=max_err_p,
    )
    print(f"Saved: {RESULTS_FILE}")
