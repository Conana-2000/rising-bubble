"""Shared DOLFINx utilities for local rising-bubble diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import basix
import numpy as np
import ufl
from dolfinx import fem

import moving_mesh as mm


@dataclass(frozen=True)
class DiagnosticParameters:
    min_elem_size: float = 0.025
    rho1: float = 1000.0
    rho2: float = 100.0
    mu1: float = 10.0
    mu2: float = 1.0
    gravity_y: float = -0.98


DEFAULT_DIAGNOSTIC_PARAMETERS = DiagnosticParameters()


def project_gradient_tensor(u: fem.Function) -> fem.Function:
    """Project grad(u) for a vector field to a tensor-valued function."""

    V = u.function_space
    domain = V.mesh
    degree = V.element.basix_element.degree
    tensor_element = basix.ufl.element(
        "Lagrange",
        domain.topology.cell_name(),
        max(degree - 1, 1),
        shape=(domain.geometry.dim, domain.geometry.dim),
    )
    W = fem.functionspace(domain, tensor_element)
    trial = ufl.TrialFunction(W)
    test = ufl.TestFunction(W)
    a = ufl.inner(trial, test) * ufl.dx
    L = ufl.inner(ufl.grad(u), test) * ufl.dx
    problem = fem.petsc.LinearProblem(a, L, petsc_options_prefix="diag_project_gradient_tensor_")
    return problem.solve()


def project_vector_expression(expr, V, prefix: str = "diag_project_vector_expression_") -> fem.Function:
    """Project a vector-valued UFL expression to velocity space V."""

    trial = ufl.TrialFunction(V)
    test = ufl.TestFunction(V)
    a = ufl.inner(trial, test) * ufl.dx
    L = ufl.inner(expr, test) * ufl.dx
    problem = fem.petsc.LinearProblem(a, L, petsc_options_prefix=prefix)
    return problem.solve()


def combine_phase_values(vals1: np.ndarray, vals2: np.ndarray) -> np.ndarray:
    """Combine phase-wise point evaluations, averaging only where both are finite."""

    valid1 = np.all(np.isfinite(vals1), axis=1)
    valid2 = np.all(np.isfinite(vals2), axis=1)
    out = np.full_like(vals1, np.nan)
    both = valid1 & valid2
    out[both] = 0.5 * (vals1[both] + vals2[both])
    out[valid1 & ~valid2] = vals1[valid1 & ~valid2]
    out[valid2 & ~valid1] = vals2[valid2 & ~valid1]
    return out


def velocity_normal_from_functions(points, normals, v1_fun, v2_fun, adv_velocity=None):
    """Evaluate phase velocities at points and project onto normals."""

    vals1 = mm.evaluate_function(points, v1_fun)
    vals2 = mm.evaluate_function(points, v2_fun)
    vel = combine_phase_values(vals1, vals2)
    un_ns = np.einsum("ij,ij->i", vel, normals)
    if adv_velocity is None:
        return un_ns, np.full_like(un_ns, np.nan)
    adv = mm.evaluate_function(points, adv_velocity)
    un_adv = np.einsum("ij,ij->i", adv, normals)
    return un_ns, un_adv


def velocity_normal_at_points(points, normals, system, adv_velocity=None):
    return velocity_normal_from_functions(points, normals, system.sol[1], system.sol[3], adv_velocity)


def region_aggregate(out, prefix, arr, mask):
    """Add count/mean/std/rms/p05/p50/p95 of arr[mask] to out."""

    valid = mask & np.isfinite(arr)
    if not np.any(valid):
        for key in ("count", "mean", "std", "rms", "p05", "p50", "p95"):
            out[f"{prefix}_{key}"] = 0 if key == "count" else np.nan
        return
    vals = arr[valid]
    out[f"{prefix}_count"] = int(vals.size)
    out[f"{prefix}_mean"] = float(np.mean(vals))
    out[f"{prefix}_std"] = float(np.std(vals))
    out[f"{prefix}_rms"] = float(np.sqrt(np.mean(vals * vals)))
    out[f"{prefix}_p05"] = float(np.percentile(vals, 5))
    out[f"{prefix}_p50"] = float(np.percentile(vals, 50))
    out[f"{prefix}_p95"] = float(np.percentile(vals, 95))

