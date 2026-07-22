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

import os
import gmsh
import ufl
import dolfinx.fem
import copy
import basix
import shutil
import ctypes
import time
import sys
import contextlib
import io as system_io
import numpy as np
import scipy as sp
from mpi4py import MPI
from dolfinx.io import gmsh as gmshio
from dolfinx import fem, cpp, geometry, mesh, io
from petsc4py import PETSc
from typing import Dict, Set
from scipy.interpolate import splprep, splev
from dolfinx.mesh import locate_entities_boundary
try:
    with contextlib.redirect_stdout(system_io.StringIO()):
        from fimpy.solver import create_fim_solver
except ImportError:
    create_fim_solver = None

class Writer():
    def __init__(self, folder_path, file_name, comm, function_names,_write_markers=False):
        # Start each run with a fresh ParaView output folder.
        if os.path.exists(folder_path):
            try:
                shutil.rmtree(folder_path)
                print(f"{folder_path} and its contents have been deleted.")
            except OSError as e:
                print(f"Error: {e}")
        else:
            print(f"{folder_path} does not exist.")

        # Create vtk file
        self.outfile_1 = io.VTKFile(comm, folder_path + "/1" + file_name, "w")
        self.outfile_2 = io.VTKFile(comm, folder_path + "/2" + file_name, "w")
        self.function_names = function_names
        self.write_markers = _write_markers 

        #If we want to log marker -> initialsie marker_writer
        if(self.write_markers):
            self.marker_writer=marker_writer(folder_path)

    def write(self, system, t):
        # Now, plot the functions on these new domains
        self.outfile_1.write_mesh(system.domain_1, t)
        self.outfile_2.write_mesh(system.domain_2, t)
        ownership = system.var_ownership
        for i in range(ownership[0]):
            system.sol[i].name = self.function_names[i]
            self.outfile_1.write_function(system.sol[i], t)
        for i in range(ownership[0], ownership[0] + ownership[1]):
            system.sol[i].name = self.function_names[i]
            self.outfile_2.write_function(system.sol[i], t)
        
        if(self.write_markers):
            self.marker_writer.write_markers(system)


    def close(self):
        self.outfile_1.close()
        self.outfile_2.close()

class marker_writer:
    def __init__(self,_folder_path=f"markers" ):
        self.folder_path=_folder_path
        self.step = 0
        
    def write_markers(self, system):
        domain=system.domain
        facet_markers=system.facet_markers
        cell_markers=system.cell_markers
        ddim = domain.topology.dim # Cell dimension
        fdim = ddim - 1 # Facet dimension   
        facet_markers.name = "facet markers"
        cell_markers.name = "cell markers"
        domain.topology.create_connectivity(fdim, ddim)
        path= f"{self.folder_path}/markers_step_{self.step}.xdmf"
        with io.XDMFFile(domain.comm, path, "w") as xdmf:
            xdmf.write_mesh(domain)
            xdmf.write_meshtags(cell_markers, domain.geometry)
            xdmf.write_meshtags(facet_markers, domain.geometry)
        self.step+=1

class BoundaryCondition():
    def __init__(self, var, marker, values):
        self._var = var
        self._marker = marker
        self._values = values
    @property
    def var(self):
        return self._var
    @property
    def marker(self):
        return self._marker
    @property
    def values(self):
        return self._values

class LevelSet():
    def __init__(self, system, degree=1):
        domain = system.domain
        facet_markers = system.facet_markers
        cell_markers = system.cell_markers

        ddim = domain.topology.dim
        fdim = ddim - 1
        cell_name = domain.topology.cell_name()
        P1 = basix.ufl.element("Lagrange", cell_name, degree)
        P1_vec = basix.ufl.element("Lagrange",
                                cell_name,
                                degree,
                                shape=(ddim, ))
        V = fem.functionspace(domain, P1)
        interface_dof_ids = fem.locate_dofs_topological(V,
                                                        fdim,
                                                        facet_markers.find(1))
        self._interface_dof_ids = interface_dof_ids
        self._interface_dof_coords = V.tabulate_dof_coordinates()[interface_dof_ids]
        self._V_vec = fem.functionspace(domain, P1_vec)
        self._V = V
        self._domain = domain
        self._facet_markers = facet_markers
        self._cell_markers = cell_markers
        self._degree = degree
        self._system = system

    def _signed_distance(self, min_elem_size):
        """
        Create the signed distance function.
        Args:
            domain: The domain.
            facet_markers: The facet markers.
            cell_markers: The cell markers.
            sim_params: The simulation parameters.
        Returns:
            phi: The signed distance function.
        """
        ddim = self._domain.topology.dim
        fdim = ddim - 1

        # Get current interface points IDs
        interface_list = calculate_interfaces(self._domain, self._facet_markers.find(1), fdim)
        
        # Get interface coordinates. For geometric redistancing we densify the
        # polygonal interface a bit so that the distance field is not limited by
        # the raw P1 interface vertex spacing.
        points_Int = []
        try:
            import curvature_spline as cs
        except Exception:
            cs = None
        for interface in interface_list:
            poly = self._domain.geometry.x[interface]
            if cs is not None and len(poly) > 3:
                pts = poly[:, 0:2]
                is_closed = np.allclose(pts[0], pts[-1], atol=1e-10)
                n_unique = len(pts) - 1 if is_closed else len(pts)
                dense_points = max(n_unique, int(np.ceil(4.0 * n_unique)))
                try:
                    poly = cs.resample_polygon_arc_length(
                        poly,
                        num_points=dense_points,
                    )
                except Exception:
                    pass
            points_Int.append(poly)

        # Prepare the signed distance
        phi = fem.Function(self._V)

        # If there is no interface, there is no signed distance
        if len(interface_list) == 0:
            return phi
        
        # Prepare the signed distance function
        gas_dof_ids = np.setdiff1d(
            fem.locate_dofs_topological(self._V, ddim, self._cell_markers.find(1)),
            self._interface_dof_ids,
            assume_unique=True)
        solid_dof_ids = np.setdiff1d(
            fem.locate_dofs_topological(self._V, ddim, self._cell_markers.find(2)),
            self._interface_dof_ids,
            assume_unique=True)
        
        gas_dof_coords = self._domain.geometry.x[gas_dof_ids]
        solid_dof_coords = self._domain.geometry.x[solid_dof_ids]
        
        distances_level_set = point_to_polygon_distance_segments_kdtree(
            [gas_dof_coords, solid_dof_coords],
            points_Int,
            neighbors=8,
        )
        gas_distance = np.array(distances_level_set[0])
        solid_distance = -np.array(distances_level_set[1])

        phi.x.array[self._interface_dof_ids] = 0.0
        phi.x.array[gas_dof_ids] = gas_distance
        phi.x.array[solid_dof_ids] = solid_distance

        self._phi = phi

    def _signed_distance_fimpy(self):
        # https://github.com/thomgrand/fim-python
        if create_fim_solver is None:
            raise ImportError(
                "The Fimpy level-set method requires the optional 'fimpy' "
                "package. Use method='Default' for the 2D benchmark run."
            )

        # Metrics is identity for each node
        """
        ddim = self._domain.topology.dim
        fdim = ddim - 1
        metric = np.zeros((len(self._domain.topology.connectivity(fdim, 0).array.reshape(-1, ddim)), ddim, ddim), dtype=np.float64)
        metric[:, np.arange(ddim), np.arange(ddim)] = 1
        fim = create_fim_solver(self._domain.geometry.x[:,0:ddim], self._domain.topology.connectivity(fdim, 0).array.reshape(-1, ddim), metric, precision=np.float64)
        """
        ddim = self._domain.topology.dim
        fdim = ddim -1
        self._domain.topology.create_connectivity(ddim, 0)
        c = self._domain.topology.connectivity(ddim, 0)

        verts_per_cell = c.array.size // c.num_nodes
        elems = c.array.reshape(-1, verts_per_cell)

        metric = np.zeros((elems.shape[0], ddim, ddim), dtype=np.float64)
        metric[:, np.arange(ddim), np.arange(ddim)] = 1.0

        fim = create_fim_solver(
            self._domain.geometry.x[:, :ddim],
            elems,
            metric,
            precision=np.float64
        )

        # Get interface point IDs
        interface_points_ids = mesh.compute_incident_entities(self._domain.topology, self._facet_markers.find(1), fdim, 0)
        phi = fem.Function(self._V)
        if len(interface_points_ids) == 0:
            self._phi = phi
            return
        phi_fim = fim.comp_fim(interface_points_ids, np.zeros_like(interface_points_ids, dtype=np.float64))
        # Get DOF-to-vertex mapping
        vertex_to_dof = vertex_to_dof_map(self._domain, self._V)
        phi.x.array[vertex_to_dof] = phi_fim
        # now make all values in the solid domain negative
        solid_dofs = fem.locate_dofs_topological(self._V, ddim, self._cell_markers.find(2))
        interface_dofs = fem.locate_dofs_topological(self._V, fdim, self._facet_markers.find(1))
        phi.x.array[np.setdiff1d(solid_dofs, interface_dofs, assume_unique=True)] *= -1.0
        self._phi = phi

    def _extended_velocity_diffusion(self,
                                     interface_velocity: np.ndarray) -> fem.Function:
        """
        Calculate the extended velocity field using the level set method.
        Args:
            interface_velocity: The interface velocity.
        Returns:
            The extended velocity field.
        """

        u, v = ufl.TrialFunction(self._V), ufl.TestFunction(self._V)
        adv = fem.Function(self._V_vec)

        # Diffusion equation weak form, zero-Neumann natural BCs
        a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
        L = fem.Constant(self._domain, PETSc.ScalarType(0)) * v * ufl.dx

        bilinear_form = fem.form(a)
        linear_form = fem.form(L)
        # Boundary condition: Essential Dirichlet BCs
        int_vel_BC = fem.Function(self._V)
        ddim = self._domain.topology.dim
        # Create the linear problem by hand
        # create matrix with some BCs
        bc = fem.dirichletbc(int_vel_BC, self._interface_dof_ids)
        A = fem.petsc.assemble_matrix(bilinear_form, bcs=[bc])
        A.assemble()
        b = fem.petsc.assemble_vector(linear_form) 

        ksp = PETSc.KSP()
        ksp.create(self._domain.comm)
        ksp.setOperators(A)
        ksp.setType("cg")
        ksp.setTolerances(rtol=1.0e-11, max_it=1000)
        ksp.getPC().setType("hypre")
        ksp.getPC().setHYPREType("boomeramg")
        x = fem.Function(self._V)
        for d in range(ddim):
            x.x.petsc_vec.set(0)
            int_vel_BC.x.array[self._interface_dof_ids] = interface_velocity[:, d]
            bc = fem.dirichletbc(int_vel_BC, self._interface_dof_ids)
            with b.localForm() as loc_b:
                loc_b.set(0)
            fem.petsc.assemble_vector(b, linear_form)
            fem.petsc.apply_lifting(b, [bilinear_form], [[bc]])
            b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
            fem.petsc.set_bc(b, [bc])
            # For monitoring only
            #b_norm = b.norm(PETSc.NormType.NORM_2)
            #ksp.setMonitor(lambda ksp, its, rnorm: custom_monitor(ksp, its, rnorm, b_norm))
            ksp.solve(b, x.x.petsc_vec)
            #ksp.cancelMonitor()
            adv.x.array[d::ddim] = x.x.array
        return adv

    def _advection_velocity(self, mat_params, system):
        # First, get the interface normals from the signed distance function
        # Todo: other method for normals?
        grad_phi_n = gradient(self._phi)
        grad_phi_n = project_to_higher_degree(grad_phi_n)
        ddim = self._domain.topology.dim
        normal_factors = np.sqrt(np.sum(grad_phi_n.x.array.reshape(-1, ddim)**2, axis=1))
        for d in range(ddim):
            grad_phi_n.x.array[d::ddim] /= normal_factors
        
        # Normals
        nh_vals = evaluate_function(self._interface_dof_coords, grad_phi_n)
        nh_vals = normalize(nh_vals)

        interface_velocity = system.interface_velocity(mat_params,
                                                       self._interface_dof_coords,
                                                       nh_vals)
        adv = self._extended_velocity_diffusion(interface_velocity)
        self._adv = adv

    def _solve_level_set(self,
                        T: float,
                        h_min: float,
                        n_steps: int = 1) -> fem.Function:
        """
        Move the level set function using the advection velocity.
        Args:
            u_n: The level set function to move.
            adv: The advection velocity.
            T: The time to move the level set function.
            mesh_sizes: The mesh sizes of the domain.
            facet_markers: The facet markers of the domain.
            h_min: Minimum element size of the mesh.
            n_steps: The number of time steps to move the level set function.
        Returns:
            The moved level set function.
        """
        ddim = self._domain.topology.dim
        fdim = ddim - 1

        u_n = fem.Function(self._V)
        uh = fem.Function(self._V)
        u_n.x.array[:] = self._phi.x.array

        dt = T / n_steps
        t = 0.0
        u, v = ufl.TrialFunction(self._V), ufl.TestFunction(self._V)
        dt = fem.Constant(self._domain, PETSc.ScalarType(dt))
        h = ufl.Circumradius(self._domain)
        tau = 1 / (2 / dt + 2 * ufl.sqrt(ufl.dot(self._adv, self._adv)) / h)
        residuum = u/dt - u_n/dt + 0.5 * ufl.dot(self._adv, ufl.grad(u)) + 0.5 * ufl.dot(self._adv, ufl.grad(u_n))
        stab = -v/dt + 0.5 * ufl.dot(self._adv, ufl.grad(v)) # ASGS stabilization
        form = residuum * v * ufl.dx + stab * tau * residuum * ufl.dx
        a = ufl.lhs(form)
        L = ufl.rhs(form)
        
        # Set Dirichlet data on inflow boundary nodes.  The benchmark uses a
        # box domain, so the side classification is explicit here.
        #
        # Alternative inflow marking:
    #   interior_dofs = np.arange(0, V.dofmap.index_map.size_global, dtype=np.int32)
    #   boundary_dofs = locate_multi_dofs_topological(V, fdim, facet_markers, [2, 3, 4, 5, 6, 7, 8, 9])
    #   interior_dofs = np.setdiff1d(interior_dofs, boundary_dofs)
    #   n = ufl.FacetNormal(domain)
    #   vn = ufl.TrialFunction(V)
    #   un = ufl.TestFunction(V)
    #   a_inflow = ufl.dot(vn, un) * ufl.ds + fem.Constant(domain, PETSc.ScalarType(0)) * vn * un * ufl.dx
    #   L_inflow = ufl.dot(adv, n) * un * ufl.ds
    #   bc_inflow = fem.dirichletbc(fem.Constant(domain, PETSc.ScalarType(0)), interior_dofs, V)
    #   problem = fem.petsc.LinearProblem(a_inflow, L_inflow, bcs=[bc_inflow], petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    #   inflow = problem.solve()

        # if adv dot n < 0, then it is inflow (because we have normals pointing outwards)
        
        # Therefore, first get the normals at the boundary by projecting them onto a fem.Function
        # Note: These are approximate normals and actually not normalized, but it does not matter here
        if ddim == 2:
            boundary_markers = [2, 3, 4, 5, 6, 7, 8, 9]
        elif ddim == 3:
            boundary_markers = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        n_fun = facet_normal_approximation(self._V_vec, self._facet_markers, boundary_markers)
        # Now, compute the dot product between the boundary adv values and the normals
        boundary_dofs = locate_multi_dofs_topological(self._V, fdim, self._facet_markers, boundary_markers)
        boundary_dof_coords = self._V.tabulate_dof_coordinates()[boundary_dofs]
        n_boundary = evaluate_function(boundary_dof_coords, n_fun)
        n_boundary = normalize(n_boundary)
        adv_boundary = evaluate_function(boundary_dof_coords, self._adv)
        # Compute the dot product
        inflow = np.sum(n_boundary * adv_boundary, axis=1)
        inflow_dofs = boundary_dofs[np.where(inflow < -0.1 * h_min/(T/n_steps))]
        bc = fem.dirichletbc(u_n, inflow_dofs)
        bilinear_form = fem.form(a)
        linear_form = fem.form(L)
        A = fem.petsc.assemble_matrix(bilinear_form, bcs=[bc])
        A.assemble()
        b = fem.petsc.assemble_vector(linear_form) 
        ksp = PETSc.KSP()
        ksp.create(self._domain.comm)
        ksp.setOperators(A)
        ksp.setType("gmres")
        ksp.setTolerances(rtol=1.0e-11, max_it=1000)
        ksp.getPC().setType("hypre")
        ksp.getPC().setHYPREType("ilu")
        for _ in range(n_steps):
            t += dt
            with b.localForm() as loc_b:
                loc_b.set(0)
            fem.petsc.assemble_vector(b, linear_form)

            # Apply boundary conditions
            fem.petsc.apply_lifting(b, [bilinear_form], [[bc]])
            b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
            fem.petsc.set_bc(b, [bc])
            # For monitoring only
            #b_norm = b.norm(PETSc.NormType.NORM_2)
            #ksp.setMonitor(lambda ksp, its, rnorm: custom_monitor(ksp, its, rnorm, b_norm))
            ksp.solve(b, uh.x.petsc_vec)
            #ksp.cancelMonitor()
            uh.x.scatter_forward()
            u_n.x.array[:] = uh.x.array
        return uh

    def solve(self,
              sim_params,
              mat_params,
              method: str = None,
              n_steps=1):
        min_elem_size = sim_params.MIN_ELEM_SIZE
        T = sim_params.DT

        time_1 = time.perf_counter()
        ddim = self._domain.topology.dim
        if method is None:
            # Fallback: 2D -> Default, 3D -> Fimpy
            if ddim == 2:
                self._signed_distance(min_elem_size)
            else:
                self._signed_distance_fimpy()
        else:
            if method == "Default":
                if(ddim == 3):
                    raise ValueError(f"Default Level-Set-Method does not support 3D Meshes")
                self._signed_distance(min_elem_size)
            elif method == "Fimpy":
                self._signed_distance_fimpy()
            else:
                raise ValueError(f"Unknown Level-Set-Method: '{method}'. Allowed: Default || Fimpy ")
        time_2 = time.perf_counter()
        #print(f"Time for calculating signed distance function: {time_2-time_1}")
        self._advection_velocity(mat_params, self._system)
        phih = self._solve_level_set(T, min_elem_size, n_steps)
        return phih
    
    def solve_interpolation(self,
                            sim_params,
                            mat_params,
                            system_old,
                            phih_old,
                            n_steps=1):
        
        min_elem_size = sim_params.MIN_ELEM_SIZE
        T = sim_params.DT

        time_1 = time.perf_counter()
        domain = self._domain
        domain_old = system_old.domain

        cell_name = domain.topology.cell_name()
        P1 = basix.ufl.element("Lagrange", cell_name, 1)
        V0 = fem.functionspace(domain_old, P1)
        V1 = fem.functionspace(domain, P1)
        interpolated_phi = fem.Function(V1)

        ddim = domain.topology.dim
        cell_map = domain.topology.index_map(ddim)
        num_cells = cell_map.size_local + cell_map.num_ghosts
        cells = np.arange(num_cells, dtype=np.int32)
        interpolation_data = fem.create_interpolation_data(V1, V0, cells, padding=1e-8)

        interpolated_phi.interpolate_nonmatching(phih_old, cells, interpolation_data=interpolation_data)
        self._phi = interpolated_phi

        time_2 = time.perf_counter()
        #print(f"Time for interpolation: {time_2-time_1}")
        
        self._advection_velocity(mat_params, self._system)
        phih = self._solve_level_set(T, min_elem_size, n_steps)
        return phih

def advanced_interpolation(u_old_list: list[fem.Function],
                           V_list: list[fem.FunctionSpace],
                           facet_markers_old: mesh.MeshTags,
                           allow_candidate_fallback: bool = True,
                           return_stats: bool = False):
    
    """
    Non-conforming mesh interpolation with nearest-neighbor extrapolation.
    Args:
        u_old_list: List of functions in the old domain
        V_new_list: The list of new function spaces to interpolate into
        facet_markers_old: The old facet markers
    Returns:
        u_new_list: List of interpolated functions
    """
    # Create required connectivity if not yet done
    old_domain = u_old_list[0].function_space.mesh
    ddim = old_domain.topology.dim
    old_domain.topology.create_connectivity(1, ddim)

    # Old interface coordinates for interpolation diagnostics
    old_domain.topology.create_connectivity(1, 0)
    interface_facets = facet_markers_old.find(1)
    interface_vertices = np.unique(old_domain.topology.connectivity(1, 0).array.reshape(-1, 2)[interface_facets].reshape(-1))
    interface_coords = old_domain.geometry.x[interface_vertices, 0:ddim] if len(interface_vertices) > 0 else np.empty((0, ddim))

    band_width = 1.5 * np.min(np.linalg.norm(np.diff(interface_coords, axis=0), axis=1)) if len(interface_coords) > 1 else 0.05

    # Prepare non-matching mesh interpolation
    u_list = []
    stats_list = []
    for i in range(len(u_old_list)):
        u_old = u_old_list[i]
        V_new = V_list[i]
        u = fem.Function(V_new)
        points_new = V_list[i].tabulate_dof_coordinates()
        values, eval_stats = evaluate_function(
            points_new,
            u_old,
            allow_candidate_fallback=allow_candidate_fallback,
            return_stats=True
        )
        if len(eval_stats["candidate_indices"]) > 0:
            values[np.asarray(eval_stats["candidate_indices"], dtype=np.int64), :] = np.nan
        u.x.array[:] = values.reshape(-1)
        u_list.append(u)
        stats_list.append({
            "num_points": int(len(points_new)),
            "num_nan_before_fill": int(np.isnan(values).any(axis=1).sum()),
            "num_inside_cells": int(eval_stats["num_inside_cells"]),
            "num_candidate_fallback": int(eval_stats["num_candidate_fallback"]),
            "num_pullback_success": int(eval_stats["num_pullback_success"]),
            "num_no_candidate": int(eval_stats["num_no_candidate"]),
            "candidate_indices": eval_stats["candidate_indices"],
            "no_candidate_indices": eval_stats["no_candidate_indices"],
        })
    # Check for potential NaN values in each function
    for idx in range(len(u_old_list)):
        function_dim = u_list[idx].function_space.dofmap.index_map_bs
        nan_mask = np.isnan(u_list[idx].x.array)
        if function_dim == 1:
            nan_indicator = np.where(nan_mask)[0]
        else:
            nan_dofs = np.where(nan_mask)[0]
            nan_nodes = np.unique(nan_dofs // function_dim)
            nan_indicator = nan_nodes

        if len(nan_indicator) > 0:
            u = u_list[idx]
            u_old = u_old_list[idx]
            V_old = u_old.function_space
            old_dof_coords = V_old.tabulate_dof_coordinates()[:, 0:ddim]
            nan_coords = V_list[idx].tabulate_dof_coordinates()[nan_indicator, 0:ddim]
            if len(interface_coords) > 0:
                d_if, _ = sp.spatial.cKDTree(interface_coords).query(nan_coords, k=1)
            else:
                d_if = np.full(len(nan_coords), np.inf)
            ls_mask = d_if <= band_width
            knn_mask = ~ls_mask
            for j in range(function_dim):
                old_vals = u_old.x.array[j::function_dim]
                if np.any(ls_mask):
                    ls_vals = local_ls_reconstruct(
                        old_dof_coords,
                        old_vals,
                        nan_coords[ls_mask],
                        k=12
                    )
                    u.x.array[nan_indicator[ls_mask] * function_dim + j] = ls_vals
                if np.any(knn_mask):
                    knn_vals = weighted_knn_reconstruct(
                        old_dof_coords,
                        old_vals,
                        nan_coords[knn_mask],
                        k=8
                    )
                    u.x.array[nan_indicator[knn_mask] * function_dim + j] = knn_vals
        points_new = V_list[idx].tabulate_dof_coordinates()[:, 0:ddim]
        candidate_indices = stats_list[idx]["candidate_indices"]
        no_candidate_indices = stats_list[idx]["no_candidate_indices"]

        def point_summary(indices):
            if len(indices) == 0:
                return {
                    "count": 0,
                    "x_mean": np.nan,
                    "y_mean": np.nan,
                    "d_if_mean": np.nan,
                    "d_if_min": np.nan,
                }
            coords = points_new[np.asarray(indices, dtype=np.int64)]
            if len(interface_coords) > 0:
                dists, _ = sp.spatial.cKDTree(interface_coords).query(coords, k=1)
                d_mean = float(np.mean(dists))
                d_min = float(np.min(dists))
            else:
                d_mean = np.nan
                d_min = np.nan
            return {
                "count": int(len(indices)),
                "x_mean": float(np.mean(coords[:, 0])),
                "y_mean": float(np.mean(coords[:, 1])),
                "d_if_mean": d_mean,
                "d_if_min": d_min,
            }

        stats_list[idx]["candidate_summary"] = point_summary(candidate_indices)
        stats_list[idx]["no_candidate_summary"] = point_summary(no_candidate_indices)
        stats_list[idx]["num_filled_by_nearest"] = int(len(nan_indicator))
        stats_list[idx]["fill_fraction"] = float(len(nan_indicator) / max(stats_list[idx]["num_points"], 1))
        del stats_list[idx]["candidate_indices"]
        del stats_list[idx]["no_candidate_indices"]

    if return_stats:
        return u_list, stats_list
    return u_list


def weighted_knn_reconstruct(source_coords: np.ndarray,
                             source_vals: np.ndarray,
                             target_coords: np.ndarray,
                             k: int = 8,
                             eps: float = 1.0e-14):
    """
    Reconstruct values at target points from nearby source DOFs using
    inverse-distance weights. This is a more local and less noisy fallback
    than single-point nearest-neighbor extrapolation.
    """
    if len(target_coords) == 0:
        return np.empty((0,), dtype=np.float64)

    k_eff = max(1, min(k, len(source_coords)))
    tree = sp.spatial.cKDTree(source_coords)
    distances, indices = tree.query(target_coords, k=k_eff)

    if k_eff == 1:
        distances = distances[:, np.newaxis]
        indices = indices[:, np.newaxis]

    result = np.empty(len(target_coords), dtype=np.float64)
    for i in range(len(target_coords)):
        d = np.asarray(distances[i], dtype=np.float64)
        idx = np.asarray(indices[i], dtype=np.int64)
        if np.any(d < eps):
            result[i] = source_vals[idx[np.argmin(d)]]
            continue
        w = 1.0 / (d * d + eps)
        vals = source_vals[idx]
        result[i] = np.dot(w, vals) / np.sum(w)
    return result


def local_ls_reconstruct(source_coords: np.ndarray,
                         source_vals: np.ndarray,
                         target_coords: np.ndarray,
                         k: int = 12,
                         eps: float = 1.0e-14):
    """
    Reconstruct scalar values at target points using a locally weighted
    first-order least-squares fit on nearby source DOFs.
    """
    if len(target_coords) == 0:
        return np.empty((0,), dtype=np.float64)

    k_eff = max(3, min(k, len(source_coords)))
    tree = sp.spatial.cKDTree(source_coords)
    distances, indices = tree.query(target_coords, k=k_eff)

    if k_eff == 1:
        distances = distances[:, np.newaxis]
        indices = indices[:, np.newaxis]

    result = np.empty(len(target_coords), dtype=np.float64)
    for i in range(len(target_coords)):
        x0 = np.asarray(target_coords[i], dtype=np.float64)
        d = np.asarray(distances[i], dtype=np.float64)
        idx = np.asarray(indices[i], dtype=np.int64)

        if np.any(d < eps):
            result[i] = source_vals[idx[np.argmin(d)]]
            continue

        pts = source_coords[idx]
        vals = source_vals[idx]
        dx = pts[:, 0] - x0[0]
        dy = pts[:, 1] - x0[1]
        A = np.column_stack([np.ones(len(idx)), dx, dy])
        w = 1.0 / (d * d + eps)
        Aw = A * np.sqrt(w)[:, None]
        bw = vals * np.sqrt(w)
        try:
            coeffs, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
            result[i] = coeffs[0]
        except np.linalg.LinAlgError:
            result[i] = np.dot(w, vals) / np.sum(w)
    return result


def l2_project_same_mesh(u_src: fem.Function,
                         V_dst: fem.FunctionSpace):
    """L2-project a function onto another space on the same mesh."""
    w = ufl.TrialFunction(V_dst)
    v = ufl.TestFunction(V_dst)
    a = ufl.inner(w, v) * ufl.dx
    L = ufl.inner(u_src, v) * ufl.dx
    problem = fem.petsc.LinearProblem(a, L, petsc_options_prefix="l2proj_")
    return problem.solve()


def sampled_l2_transfer(u_old: fem.Function,
                        V_new: fem.FunctionSpace,
                        allow_candidate_fallback: bool = True,
                        return_stats: bool = False):
    """
    Transfer a function to a new mesh by:
    1. Sampling onto a discontinuous space on the new mesh
    2. L2-projecting that sampled field onto the target space
    """
    domain = V_new.mesh
    cell_name = domain.topology.cell_name()
    deg = max(1, V_new.element.basix_element.degree)
    shape = tuple(V_new.element.value_shape)
    if len(shape) == 0:
        elem_dg = basix.ufl.element("DG", cell_name, deg)
    else:
        elem_dg = basix.ufl.element("DG", cell_name, deg, shape=shape)
    V_dg = fem.functionspace(domain, elem_dg)
    u_dg = fem.Function(V_dg)
    points_new = V_dg.tabulate_dof_coordinates()
    values, eval_stats = evaluate_function(
        points_new,
        u_old,
        allow_candidate_fallback=allow_candidate_fallback,
        return_stats=True
    )
    u_dg.x.array[:] = values.reshape(-1)
    u_proj = l2_project_same_mesh(u_dg, V_new)
    stats = {
        "num_points": int(len(points_new)),
        "num_nan_before_fill": int(np.isnan(values).any(axis=1).sum()),
        "num_inside_cells": int(eval_stats["num_inside_cells"]),
        "num_candidate_fallback": int(eval_stats["num_candidate_fallback"]),
        "num_no_candidate": int(eval_stats["num_no_candidate"]),
    }
    if return_stats:
        return u_proj, stats
    return u_proj


def _scalar_lagrange_space_like(V_src: fem.FunctionSpace):
    """Create a scalar Lagrange space on the same mesh with matching degree."""
    mesh_obj = V_src.mesh
    cell_name = mesh_obj.topology.cell_name()
    degree = int(V_src.element.basix_element.degree)
    elem = basix.ufl.element("Lagrange", cell_name, degree)
    return fem.functionspace(mesh_obj, elem)


def _extract_vector_component(u_vec: fem.Function, comp: int):
    """Copy one component of a vector function into a scalar function space."""
    bs = u_vec.function_space.dofmap.index_map_bs
    if bs <= comp:
        raise ValueError(f"Component {comp} out of range for block size {bs}")
    V_scalar = _scalar_lagrange_space_like(u_vec.function_space)
    u_comp = fem.Function(V_scalar)
    u_comp.x.array[:] = u_vec.x.array[comp::bs]
    u_comp.x.scatter_forward()
    return u_comp


def _combine_scalar_components(V_vec: fem.FunctionSpace,
                               components: list[fem.Function]):
    """Combine scalar component functions into a vector-valued function."""
    bs = V_vec.dofmap.index_map_bs
    if len(components) != bs:
        raise ValueError(f"Expected {bs} components, got {len(components)}")
    u_vec = fem.Function(V_vec)
    for j, comp in enumerate(components):
        u_vec.x.array[j::bs] = comp.x.array[:]
    u_vec.x.scatter_forward()
    return u_vec


def quadrature_galerkin_transfer_scalar(u_old: fem.Function,
                                        V_new: fem.FunctionSpace,
                                        allow_candidate_fallback: bool = True,
                                        quadrature_degree: int | None = None,
                                        return_stats: bool = False):
    """
    Initial Galerkin-style mesh-to-mesh transfer for scalar fields.

    The new-mesh mass matrix is assembled exactly in the target space, while the
    right-hand side is built by evaluating the old solution at quadrature points
    of the new mesh. This is closer to a genuine mesh-to-mesh Galerkin remap
    than nodal sampling followed by projection.
    """
    domain = V_new.mesh
    tdim = domain.topology.dim
    if domain.topology.cell_name() != "triangle":
        raise NotImplementedError("quadrature_galerkin_transfer_scalar currently assumes triangles")

    degree = int(V_new.element.basix_element.degree)
    # Keep the first prototype cheap enough to run during repeated remeshing.
    qdeg = quadrature_degree if quadrature_degree is not None else max(2, degree + 1)
    qpts, qwts = basix.make_quadrature(basix.CellType.triangle, qdeg)
    phi = V_new.element.basix_element.tabulate(0, qpts)[0, :, :, 0]

    trial = ufl.TrialFunction(V_new)
    test = ufl.TestFunction(V_new)
    mass_form = fem.form(ufl.inner(trial, test) * ufl.dx)
    A = fem.petsc.assemble_matrix(mass_form)
    A.assemble()
    b = A.createVecRight()
    b.set(0.0)

    geom_dofs = domain.geometry.dofmap
    gdim = domain.geometry.x.shape[1]
    coords = domain.geometry.x[:, :gdim]
    num_cells = domain.topology.index_map(tdim).size_local

    stats = {
        "num_points": 0,
        "num_nan_before_fill": 0,
        "num_inside_cells": 0,
        "num_candidate_fallback": 0,
        "num_pullback_success": 0,
        "num_no_candidate": 0,
    }

    num_q = len(qpts)
    all_xq = np.empty((num_cells * num_q, gdim), dtype=np.float64)
    detJs = np.empty(num_cells, dtype=np.float64)
    for cell in range(num_cells):
        X = coords[geom_dofs[cell]]
        x0 = X[0]
        J = np.column_stack((X[1, :tdim] - X[0, :tdim], X[2, :tdim] - X[0, :tdim]))
        detJs[cell] = abs(np.linalg.det(J))
        xq = np.tile(x0, (num_q, 1))
        xq[:, :tdim] += qpts @ J.T
        all_xq[cell * num_q:(cell + 1) * num_q, :] = xq

    all_vals, eval_stats = evaluate_function(
        all_xq,
        u_old,
        allow_candidate_fallback=allow_candidate_fallback,
        return_stats=True
    )
    all_vals = np.asarray(all_vals, dtype=np.float64).reshape(num_cells, num_q)

    stats["num_points"] = int(num_cells * num_q)
    stats["num_nan_before_fill"] = int(np.isnan(all_vals).sum())
    stats["num_inside_cells"] = int(eval_stats["num_inside_cells"])
    stats["num_candidate_fallback"] = int(eval_stats["num_candidate_fallback"])
    stats["num_pullback_success"] = int(eval_stats["num_pullback_success"])
    stats["num_no_candidate"] = int(eval_stats["num_no_candidate"])

    for cell in range(num_cells):
        cell_dofs = V_new.dofmap.cell_dofs(cell)
        vals = all_vals[cell]
        local_rhs = detJs[cell] * (phi.T @ (qwts * vals))
        b.setValuesLocal(cell_dofs, local_rhs, addv=PETSc.InsertMode.ADD_VALUES)

    b.assemble()

    u_new = fem.Function(V_new)
    ksp = PETSc.KSP().create(domain.comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.solve(b, u_new.x.petsc_vec)
    u_new.x.scatter_forward()

    if return_stats:
        return u_new, stats
    return u_new


def quadrature_galerkin_transfer(u_old: fem.Function,
                                 V_new: fem.FunctionSpace,
                                 allow_candidate_fallback: bool = True,
                                 quadrature_degree: int | None = None,
                                 return_stats: bool = False):
    """
    Galerkin-style transfer for scalar or vector Lagrange fields.
    """
    shape = tuple(V_new.element.value_shape)
    if len(shape) == 0:
        return quadrature_galerkin_transfer_scalar(
            u_old,
            V_new,
            allow_candidate_fallback=allow_candidate_fallback,
            quadrature_degree=quadrature_degree,
            return_stats=return_stats,
        )

    bs = V_new.dofmap.index_map_bs
    component_funcs = []
    total_stats = None
    for comp in range(bs):
        u_old_comp = _extract_vector_component(u_old, comp)
        V_comp = _scalar_lagrange_space_like(V_new)
        comp_new, stats = quadrature_galerkin_transfer_scalar(
            u_old_comp,
            V_comp,
            allow_candidate_fallback=allow_candidate_fallback,
            quadrature_degree=quadrature_degree,
            return_stats=True,
        )
        component_funcs.append(comp_new)
        if total_stats is None:
            total_stats = stats
        else:
            for key in total_stats:
                total_stats[key] += stats[key]
    u_new = _combine_scalar_components(V_new, component_funcs)
    if return_stats:
        return u_new, total_stats
    return u_new

def error_norm(u_nu: fem.Function,
               u_ex: fem.Function,
               norm: str,
               degree_raise: int = 3,
               relative = True):
    """
    Calculate the error norm of a function approximation.
    Args:
        u_nu: The numerical solution.
        u_ex: The exact solution.
        norm: The norm to calculate.
        degree_raise: The degree raise for non-inf norms.
        relative: If the error should be relative to the 
            exact solution.
    Returns:
        The error in the corresponding norm.
    """
    if norm == "Linf":
        degree_raise = 0
    # Create function space
    degree = u_nu.function_space.ufl_element().degree
    family = u_nu.function_space.ufl_element().family_name
    shape = u_nu.function_space.value_shape
    domain = u_nu.function_space.mesh
    element = basix.ufl.element(family,
                                domain.topology.cell_name(),
                                degree + degree_raise,
                                shape=shape)
    comm = domain.comm
    W = fem.functionspace(domain, element)

    # Interpolate numerical solution
    u_nu_W = fem.Function(W)
    u_nu_W.interpolate(u_nu)

    # Interpolate exact solution
    u_ex_W = fem.Function(W)
    if isinstance(u_ex, ufl.core.expr.Expr):
        u_expr = fem.Expression(u_ex, W.element.interpolation_points)
        u_ex_W.interpolate(u_expr)
    else:
        u_ex_W.interpolate(u_ex)

    # Compute error in higher order function space
    error_W = fem.Function(W)
    error_W.x.array[:] = u_nu_W.x.array - u_ex_W.x.array
    if norm == "Linf":
        error_max_local = np.max(np.abs(u_nu_W.x.array - u_ex_W.x.array))
        E_norm = comm.allreduce(error_max_local, op=MPI.MAX)
        if relative:
            max_local = np.max(np.abs(u_ex_W.x.array))
            M_norm = comm.allreduce(max_local, op=MPI.MAX)
            if M_norm < 1.0e-12:
                M_norm = 1.0
            E_norm /= M_norm
    if norm == "L2":
        error = fem.form(ufl.inner(error_W, error_W) * ufl.dx)
        E_norm = np.sqrt(comm.allreduce(fem.assemble_scalar(error), op=MPI.SUM))
        if relative:
            max_local = fem.form(ufl.inner(u_ex_W, u_ex_W) * ufl.dx)
            M_norm = np.sqrt(comm.allreduce(fem.assemble_scalar(max_local), op=MPI.SUM))
            if M_norm < 1.0e-12:
                M_norm = 1.0
            E_norm /= M_norm
    elif norm == "H10":
        error = fem.form(ufl.inner(ufl.grad(error_W), ufl.grad(error_W)) * ufl.dx)
        E_norm = np.sqrt(comm.allreduce(fem.assemble_scalar(error), op=MPI.SUM))
        if relative:
            max_local = fem.form(ufl.inner(ufl.grad(u_ex_W), ufl.grad(u_ex_W)) * ufl.dx)
            M_norm = np.sqrt(comm.allreduce(fem.assemble_scalar(max_local), op=MPI.SUM))
            if M_norm < 1.0e-12:
                M_norm = 1.0
            E_norm /= M_norm
    elif norm == "H1":
        error = (fem.form(
              (ufl.inner(ufl.grad(error_W), ufl.grad(error_W))
              + ufl.inner(error_W, error_W)) * ufl.dx))
        E_norm = np.sqrt(comm.allreduce(fem.assemble_scalar(error), op=MPI.SUM))
        if relative:
            max_local = (fem.form(
                (ufl.inner(ufl.grad(u_ex_W), ufl.grad(u_ex_W))
                + ufl.inner(u_ex_W, u_ex_W)) * ufl.dx))
            M_norm = np.sqrt(comm.allreduce(fem.assemble_scalar(max_local), op=MPI.SUM))
            if M_norm < 1.0e-12:
                M_norm = 1.0
            E_norm /= M_norm
    return E_norm

def calculate_interfaces(domain: dolfinx.mesh.Mesh,
                         interface_edges: np.ndarray[int],
                         fdim: int) -> list[np.ndarray[int]]:
    """
    Compute the IDs of all connected interfaces in the domain and
    sort them in a list.
    Args:
        domain: The dolfinx mesh
        interface_edges: The edges of the interface
        fdim: The dimension of the facets
    Returns:
        A list of numpy arrays of all connected interfaces
    """

    # Get all indices of entities on mesh of dimension 0 (vertices)
    # on interface boundary (set of edges).
    vertices_on_interface = mesh.compute_incident_entities(domain.topology,
                                                           interface_edges,
                                                           fdim,
                                                           0)

    # Calculate ordering for interface spline description
    # First, create some important data structures
    domain.topology.create_connectivity(1, 0) # edge - to - vertex
    domain.topology.create_connectivity(0, 1) # vertex - to - edge
    edge_to_vertex = domain.topology.connectivity(1, 0)
    vertex_to_edge = domain.topology.connectivity(0, 1)
    
    # We now calculate all endpoints from the interface
    endpoints = []
    for vertex in vertices_on_interface:
        edges = vertex_to_edge.links(vertex)
        matching_edges = np.intersect1d(interface_edges,
                                        edges,
                                        assume_unique=True)
        if (len(matching_edges) == 1):
            endpoints.append(vertex)

    # Find all wall - to - wall interfaces (from one endpoint to another)
    interface_list = []
    while len(endpoints) > 1:
        point = endpoints.pop(0)
        interface = [point]
        pos = 0
        while True:
            appended = False
            edges = vertex_to_edge.links(interface[pos])
            edges = np.intersect1d(interface_edges,
                                   edges,
                                   assume_unique=True) # Limit edges to interface edges only
            for edge in edges:
                vertices = edge_to_vertex.links(edge)
                vertices = np.setdiff1d(vertices,
                                        interface,
                                        assume_unique=True)
                if np.size(vertices) == 1:
                    interface.append(vertices[0])
                    appended = True
                    break
            if not appended:
                endpoints.remove(interface[-1])
                break
            pos += 1
        interface_list.append(interface)
    
    # Now add potential circular interfaces
    remaining_points = vertices_on_interface
    for interface in interface_list:
        remaining_points = np.setdiff1d(remaining_points, interface)

    while np.size(remaining_points) > 0:
        interface = [remaining_points[0]]
        pos = 0
        while True:
            appended = False
            edges = vertex_to_edge.links(interface[pos])
            edges = np.intersect1d(interface_edges,
                                   edges,
                                   assume_unique=True) # Limit edges to interface edges only
            for edge in edges:
                vertices = edge_to_vertex.links(edge)
                vertices = np.setdiff1d(vertices,
                                        interface,
                                        assume_unique=True)
                if np.size(vertices) == 1:
                    interface.append(vertices[0])
                    appended = True
                    break
            if not appended: # Circle completed
                interface.append(interface[0])
                break
            pos += 1
        remaining_points = np.setdiff1d(remaining_points, interface)
        interface_list.append(interface)
        
    return interface_list

def facet_normal_approximation(
    V,
    mt: mesh.MeshTags,
    mt_id: list[int],
    jit_options: dict = {},
    form_compiler_options: dict = {},
):
    """
    Approximate the facet normal by projecting it into the function space for a set of facets
    Taken (and adapted) from
    https://github.com/jorgensd/dolfinx_mpc/blob/main/python/dolfinx_mpc/utils/mpc_utils.py
    Args:
        V: The function space to project into
        mt: The `dolfinx.mesh.MeshTagsMetaClass` containing facet markers
        mt_id: The id for the facets in `mt` we want to represent the normal at
        jit_options: Parameters used in CFFI JIT compilation of C code generated by FFCx.
            See https://github.com/FEniCS/dolfinx/blob/main/python/dolfinx/jit.py#L22-L37
            for all available parameters. Takes priority over all other parameter values.
        form_compiler_options: Parameters used in FFCx compilation of this form. Run `ffcx - -help` at
            the commandline to see all available options. Takes priority over all
            other parameter values, except for `scalar_type` which is determined by
            DOLFINx.
    """
    comm = V.mesh.comm
    n = ufl.FacetNormal(V.mesh)
    nh = fem.Function(V)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    ds = ufl.ds(domain=V.mesh, subdomain_data=mt)
    a = ufl.inner(u, v) * ufl.ds
    L = ufl.inner(n, v) * ufl.ds

    # Find all dofs that are not boundary dofs
    imap = V.dofmap.index_map
    all_blocks = np.arange(imap.size_local, dtype=np.int32)
    top_blocks = locate_multi_dofs_topological(V, V.mesh.topology.dim - 1, mt, mt_id)
    #top_blocks = fem.locate_dofs_topological(V, V.mesh.topology.dim - 1, facets)
    deac_blocks = all_blocks[np.isin(all_blocks, top_blocks, invert=True)]

    # Note there should be a better way to do this
    # Create sparsity pattern only for constraint + bc
    bilinear_form = fem.form(a, jit_options=jit_options, form_compiler_options=form_compiler_options)
    pattern = fem.create_sparsity_pattern(bilinear_form)
    pattern.insert_diagonal(deac_blocks)
    pattern.finalize()
    u_0 = fem.Function(V)
    u_0.x.petsc_vec.set(0)

    bc_deac = fem.dirichletbc(u_0, deac_blocks)
    A = cpp.la.petsc.create_matrix(comm, pattern)
    A.zeroEntries()

    # Assemble the matrix with all entries
    form_coeffs = cpp.fem.pack_coefficients(bilinear_form._cpp_object)
    form_consts = cpp.fem.pack_constants(bilinear_form._cpp_object)
    cpp.fem.petsc.assemble_matrix(A, bilinear_form._cpp_object, form_consts, form_coeffs, [bc_deac._cpp_object])
    if bilinear_form.function_spaces[0] is bilinear_form.function_spaces[1]:
        A.assemblyBegin(PETSc.Mat.AssemblyType.FLUSH)  # type: ignore
        A.assemblyEnd(PETSc.Mat.AssemblyType.FLUSH)  # type: ignore
        cpp.fem.petsc.insert_diagonal(A, bilinear_form.function_spaces[0], [bc_deac._cpp_object], 1.0)
    A.assemble()
    linear_form = fem.form(L, jit_options=jit_options, form_compiler_options=form_compiler_options)
    b = fem.petsc.assemble_vector(linear_form)

    fem.petsc.apply_lifting(b, [bilinear_form], [[bc_deac]])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)  # type: ignore
    fem.petsc.set_bc(b, [bc_deac])

    # Solve Linear problem
    solver = PETSc.KSP().create(V.mesh.comm)  # type: ignore
    solver.setType("cg")
    solver.rtol = 1e-8
    solver.setOperators(A)
    solver.solve(b, nh.x.petsc_vec)
    nh.x.petsc_vec.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)  # type: ignore
    solver.destroy()
    b.destroy()
    return nh

def locate_multi_dofs_topological(V: fem.FunctionSpace,
                                  dim: int,
                                  markers: mesh.MeshTags,
                                  ids: list[int]):
    """
    Locate all DOFs of a function space V that are associated with a certain
    marker ID. Sort the selected DOFs and makes them unique.
    Args:
        V: The function space to locate the DOFs in.
        dim: The topological dimension of the markers.
        markers: The markers to use for the search.
        ids: The IDs of the markers to locate.
    Returns:
        The DOFs associated with the marker IDs.
    """
    dofs = []
    for marker_id in ids:
        dofs.append(
            fem.locate_dofs_topological(V, dim, markers.find(marker_id))
            )
    dofs = np.hstack(dofs)
    dofs = np.unique(dofs)
    dofs = np.sort(dofs)
    return dofs

def normalize(vec):
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / norms

def project_to_higher_degree(u, degree_raise=1):
    """Project a function to a higher degree space
    
    Parameters
    ----------
    u . fem.Function
        Function which to project
    """
    U = u.function_space
    domain = U.mesh
    deg = U.element.basix_element.degree
    shape = U.value_shape

    # Select proper elements
    P1_elem = basix.ufl.element("Lagrange", domain.topology.cell_name(), deg+degree_raise, shape=shape)
    
    # Create new function space and corresponding functions
    V = fem.functionspace(domain, P1_elem)
    
    w = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    # Setup projection system
    a = ufl.inner(w, v) * ufl.dx
    L = ufl.inner(u, v) * ufl.dx

    # Prepare solver and solve
    #problem = fem.petsc.LinearProblem(a, L, petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    problem = fem.petsc.LinearProblem(a, L, petsc_options_prefix="project_to_higher_degree_",)
    g_u = problem.solve()

    return g_u

def gradient(u):
    """Calculate derivative by projection
    
    Parameters
    ----------
    u . fem.Function
        Function of which to calculate the derivative

    """

    # Extract mesh and degree from function
    V = u.function_space
    domain = V.mesh
    deg = V.element.basix_element.degree

    # Select proper elements
    if (deg == 1):
        P1_vec = basix.ufl.element("DG", domain.topology.cell_name(), 0, shape=(domain.geometry.dim, ))
    else:
        P1_vec = basix.ufl.element("Lagrange", domain.topology.cell_name(), deg - 1, shape=(domain.geometry.dim, ))

    # Create gradient vector function space and corresponding functions
    V_der = fem.functionspace(domain, P1_vec)
    w = ufl.TrialFunction(V_der)
    v = ufl.TestFunction(V_der)

    # Setup projection system
    a = ufl.inner(w, v) * ufl.dx
    L = ufl.inner(ufl.grad(u), v) * ufl.dx

    # Prepare solver and solve
    #problem = fem.petsc.LinearProblem(a, L, petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    problem = fem.petsc.LinearProblem(a, L, petsc_options_prefix="gradient_",)
    grad_u = problem.solve()

    return grad_u

def divergence(u):
    """Calculate derivative by projection
    
    Parameters
    ----------
    u . fem.Function
        Function of which to calculate the derivative

    """

    # Extract mesh and degree from function
    V = u.function_space
    domain = V.mesh
    deg = V.element.basix_element.degree

    # Select proper elements
    if (deg == 1):
        P1 = basix.ufl.element("DG", domain.topology.cell_name(), 0)
    else:
        P1 = basix.ufl.element("Lagrange", domain.topology.cell_name(), deg - 1)

    # Create gradient vector function space and corresponding functions
    V_der = fem.functionspace(domain, P1)
    w = ufl.TrialFunction(V_der)
    v = ufl.TestFunction(V_der)

    # Setup projection system
    a = ufl.inner(w, v) * ufl.dx
    L = ufl.inner(ufl.div(u), v) * ufl.dx

    # Prepare solver and solve
    #problem = fem.petsc.LinearProblem(a, L, petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    problem = fem.petsc.LinearProblem(a, L, petsc_options_prefix="gradient_",)
    grad_u = problem.solve()

    return grad_u

def evaluate_function(points: np.ndarray,
                      u: fem.Function,
                      allow_candidate_fallback: bool = True,
                      return_stats: bool = False):
    """
    Evaluate a function u at the points. If the points are outside of the
    domain, the value is set to NaN.
    Args:
        points: The points where the function should be evaluated.
        u: The function to evaluate.
    Returns:    
        The values of the function at the points.
    """
    domain = u.function_space.mesh
    bb_tree = geometry.bb_tree(domain, domain.topology.dim, padding=1.0e-8)
    source_coords = u.function_space.tabulate_dof_coordinates()[:, 0:domain.topology.dim]
    source_tree = sp.spatial.cKDTree(source_coords)
    cells = []
    points_on_proc = []

    # Find cells whose bounding-box collide with the points
    cell_candidates = geometry.compute_collisions_points(bb_tree, points)
    # Choose one of the cells that contains the point
    colliding_cells = geometry.compute_colliding_cells(domain,
                                                       cell_candidates,
                                                       points)
    indicator = np.ones(len(points), dtype=np.int32)
    inside_count = 0
    rollback_count = 0
    candidate_indices = []
    no_candidate_indices = []

    def try_pullback(point):
        """
        For points near the old interface but outside a true containing cell,
        pull them back toward the nearest old DOF and try to re-evaluate
        strictly inside the old phase domain.
        """
        _, idx_near = source_tree.query(point[0:domain.topology.dim], k=1)
        anchor = source_coords[int(idx_near)]
        direction = anchor - point[0:domain.topology.dim]
        if np.linalg.norm(direction) < 1.0e-14:
            return None

        for alpha in (0.25, 0.5, 0.75, 1.0):
            trial = np.array(point, copy=True)
            trial[0:domain.topology.dim] = point[0:domain.topology.dim] + alpha * direction
            cand_trial = geometry.compute_collisions_points(bb_tree, np.array([trial], dtype=np.float64))
            coll_trial = geometry.compute_colliding_cells(domain, cand_trial, np.array([trial], dtype=np.float64))
            if len(coll_trial.links(0)) > 0:
                return trial, int(coll_trial.links(0)[0])
        return None

    for i, point in enumerate(points):
        if len(colliding_cells.links(i))>0:
            points_on_proc.append(point)
            cells.append(colliding_cells.links(i)[0])
            inside_count += 1
        else:
            pulled = try_pullback(point)
            if pulled is not None:
                trial_point, trial_cell = pulled
                points_on_proc.append(trial_point)
                cells.append(trial_cell)
                rollback_count += 1
                candidate_indices.append(i)
            else:
                if allow_candidate_fallback and len(cell_candidates.links(i))>0:
                    points_on_proc.append(point)
                    cells.append(cell_candidates.links(i)[0])
                    candidate_indices.append(i)
                else:
                    indicator[i] = 0
                    no_candidate_indices.append(i)
    points_on_proc = np.array(points_on_proc, dtype=np.float64)
    shape = u.function_space.value_shape
    if len(shape) == 0:
        values = np.full((len(points), 1), np.nan, dtype=np.float64)
    elif len(shape) == 1:
        values = np.full((len(points), shape[0]), np.nan, dtype=np.float64)
    elif len(shape) == 2:
        values = np.full((len(points), shape[0] * shape[1]), np.nan, dtype=np.float64)
    values[np.where(indicator == 1)] = u.eval(points_on_proc, cells)
    if return_stats:
        stats = {
            "num_inside_cells": int(inside_count),
            "num_candidate_fallback": int(len(candidate_indices)),
            "num_no_candidate": int(np.count_nonzero(indicator == 0)),
            "num_pullback_success": int(rollback_count),
            "candidate_indices": candidate_indices,
            "no_candidate_indices": no_candidate_indices,
        }
        return values, stats
    return values

def point_to_polygon_distance_kdtree(points_list: list[np.ndarray],
                                     polygon_points: list[np.ndarray],
                                     eps: float,
                                     neighbors: int = 2):
    """
    Calculate the distance of points or a list of points to a list of polygons
    using a KDTree.
    Args:
        points_list: List of points to calculate the distance to the polygons.
        polygon_points: List of polygons to calculate the distance to.
        eps: Epsilon value for the KDTree (size of the boxes). Should be on the
            order of the smallest element size of the mesh.
        neighbors: Number of neighbors to query. More neighbors make it more
            exact. 2 is enough for most cases
    Returns:
        List of minimum distances for each point in points_list.
    """
    # Create a 2D KDTree
    KDTree_polygons = sp.spatial.KDTree(np.vstack(polygon_points)[:, 0:2])
    min_distances_list = []
    for points in points_list:
        _, idx = KDTree_polygons.query(points[:, 0:2], k=neighbors, eps=eps)
        distances = np.empty(len(idx), dtype=np.float64)
        # Now, given the original polygon_points and the idx, we can get all
        # line segments we have to calculate the distance to:
        for k, ind in enumerate(idx):
            lines_start = []
            lines_end = []
            if type(ind) != np.ndarray:
                ind = np.array([ind])
            for i in ind:
                for polygon in polygon_points:
                    if i < len(polygon):
                        if i == 0:
                            if np.array_equal(polygon[0], polygon[-1]):
                                lines_start.append(polygon[i])
                                lines_end.append(polygon[i+1])
                                lines_start.append(polygon[i])
                                lines_end.append(polygon[-2])
                            else:
                                lines_start.append(polygon[i])
                                lines_end.append(polygon[i+1])
                        elif i == len(polygon) - 1:
                            if np.array_equal(polygon[0], polygon[-1]):
                                lines_start.append(polygon[i-1])
                                lines_end.append(polygon[i])
                                lines_start.append(polygon[i])
                                lines_end.append(polygon[1])
                            else:
                                lines_start.append(polygon[i-1])
                                lines_end.append(polygon[i])
                        else:
                            lines_start.append(polygon[i])
                            lines_end.append(polygon[i+1])
                            lines_start.append(polygon[i-1])
                            lines_end.append(polygon[i])
                        break
                    else:
                        i -= len(polygon)
            dist = point_to_line_distance(points[k],
                                          np.array(lines_start),
                                          np.array(lines_end))
            distances[k] = dist
        min_distances_list.append(distances)
    return min_distances_list


def point_to_polygon_distance_segments_kdtree(
    points_list: list[np.ndarray],
    polygon_points: list[np.ndarray],
    neighbors: int = 8,
):
    """
    Geometric re-distancing using a segment-midpoint KDTree.

    Compared to the older vertex-based search, this works directly with line
    segments of the polygonal interface. For each query point we search a small
    set of nearby segment midpoints and then compute the exact point-to-segment
    distance on those candidates.

    Args:
        points_list: List of point arrays to query.
        polygon_points: Closed/open interface polygons.
        neighbors: Number of candidate segments queried from the KDTree.

    Returns:
        List of arrays of minimum distances for each point set.
    """
    segments_start = []
    segments_end = []
    for poly in polygon_points:
        if len(poly) < 2:
            continue
        pts = poly[:, 0:2]
        is_closed = np.allclose(pts[0], pts[-1], atol=1e-10)
        if is_closed:
            pw = pts[:-1]
            for i in range(len(pw)):
                j = (i + 1) % len(pw)
                segments_start.append(pw[i])
                segments_end.append(pw[j])
        else:
            for i in range(len(pts) - 1):
                segments_start.append(pts[i])
                segments_end.append(pts[i + 1])

    if len(segments_start) == 0:
        return [np.full(len(points), np.inf, dtype=np.float64) for points in points_list]

    segments_start = np.asarray(segments_start, dtype=np.float64)
    segments_end = np.asarray(segments_end, dtype=np.float64)
    midpoints = 0.5 * (segments_start + segments_end)
    tree = sp.spatial.cKDTree(midpoints)
    k = max(1, min(int(neighbors), len(midpoints)))

    min_distances_list = []
    for points in points_list:
        pts = np.asarray(points[:, 0:2], dtype=np.float64)
        _, idx = tree.query(pts, k=k)
        if k == 1:
            idx = idx[:, np.newaxis]
        distances = np.empty(len(pts), dtype=np.float64)
        for ip, cand in enumerate(idx):
            cand = np.asarray(cand, dtype=np.int64)
            dist = point_to_line_distance(
                pts[ip],
                segments_start[cand],
                segments_end[cand],
            )
            distances[ip] = dist
        min_distances_list.append(distances)
    return min_distances_list

def point_to_line_distance(point, line_starts, line_ends):
    A = point - line_starts
    B = line_ends - line_starts
    length = np.sum(B * B, axis=1)
    t = np.maximum(0, np.minimum(1, np.sum(A * B, axis=1) / length))
    distances = np.linalg.norm(A - t[:, np.newaxis] * B, axis=1)
    return np.min(distances)

def create_gmsh_structures(interface_points: list[np.ndarray],
                           ground_truth_label: tuple[np.ndarray, int],
                           box_params: tuple[float, float, float, float],
                           min_elem: float,
                           max_elem: float):
    """
    Creates the required GMSH structures for the domain meshing and creates the
    mesh using GMSH. The domain, facet and cell information is then extracted
    into fenicsx.
    Args:
        interface_points: List of numpy arrays containing the interface points
        ground_truth_label: Coordinate and corresponding marker ID. A marker ID
            of 0 means domain ID 1, a marker ID of 1 means domain ID 2.
        box_params: Tuple of the bounding box parameters
        min_elem: Minimum element size for the mesh
        max_elem: Maximum element size for the mesh
    """

    # Bounding box coords (a,b), (c,d)
    a = box_params[0]
    b = box_params[1]
    c = box_params[2]
    d = box_params[3]

    # Prepare the surface structures. First, find all surfaces, including the
    # bounding curve. Therefore we use the convention that the first curves are
    # the interface splines (tags 1 to N), and the remaining ones are the
    # bounding curve lines. Doing this, we get multiple closed polygons. We
    # then need to find out if there are any circular interfaces that lie
    # inside another polygon. Only circular ones can lie inside other polygons.
    # They have to be 'substracted' for GMSH later on.

    # The spline IDs are from 1 to len(interface_points). We will have always
    # len(interface_points) + 1 surfaces!
    surfaces = []
    boundary_points = []
    boundary_lines = []

    # Create initial circular interfaces and extract bounding points
    for ii in range(len(interface_points)):
        interface = interface_points[ii]
        if np.array_equal(interface[0], interface[-1]):
            # Circular interface, add to surfaces
            surfaces.append([ii+1])
        else:
            # Non-circular interface, store first and last coordinate for
            # bounding lines
            boundary_points.append(interface[0])
            boundary_points.append(interface[-1])
    
    # Bounding lines
    # Put the boundary points into the corresponding bucket and sort
    left, top, right, bot = [], [], [], []
    for point in boundary_points:
        if np.isclose(point[0], a):
            left.append(point)
        elif np.isclose(point[0], c):
            right.append(point)
        elif np.isclose(point[1], b):
            bot.append(point)
        elif np.isclose(point[1], d):
            top.append(point)

    left.append(np.array([a, b, 0]))
    top.append(np.array([a, d, 0]))
    right.append(np.array([c, d, 0]))
    bot.append(np.array([c, b, 0]))

    left.sort(key=lambda x: x[1])
    top.sort(key=lambda x: x[0])
    right.sort(key=lambda x: x[1], reverse=True)
    bot.sort(key=lambda x: x[0], reverse=True)

    boundary_points = left + top + right + bot

    for i in range(len(boundary_points) - 1):
        boundary_lines.append((boundary_points[i], boundary_points[i+1]))
    boundary_lines.append((boundary_points[-1], boundary_points[0]))

    def PolygonHasTail(point, polygons):
        for iii in range(len(polygons)):
            polygon = polygons[iii]
            if (np.array_equal(point, polygon[0]) or 
                np.array_equal(point, polygon[-1])):
                return iii
        return -1
    
    boundary_lines_copy = boundary_lines.copy()

    def SetLineElemNan(lines, elem):
        nan_array = np.array([np.nan, np.nan, np.nan])
        lines[elem] = (nan_array, nan_array)

    # Now, walk over each of the boundary lines and use it for a polygon
    num_circular_surfaces = len(surfaces)
    for i in range(len(interface_points) + 1 - num_circular_surfaces):
        # Get first occurence of a non-nan line in boundary_lines_copy:
        for ii in range(len(boundary_lines_copy)):
            cur_line = boundary_lines_copy[ii]
            if not np.isnan(cur_line[0][0]):
                break
        SetLineElemNan(boundary_lines_copy, ii)
        poly = [ii + len(interface_points) + 1]
        initial_line_sp = cur_line[0]
        while True:
            ep = cur_line[1]
            # Look if there is a spline that starts/ends with ep:
            spline = PolygonHasTail(ep, interface_points)
            if spline == -1:
                # If not, the next line will start with the end point of the
                # previous line
                line_sp = ep
            else:
                # Get other point of spline and find corresponding line segment
                # starting with this point
                spline_p1 = interface_points[spline][0]
                spline_p2 = interface_points[spline][-1]
                if np.array_equal(spline_p1, ep):
                    # Get other point
                    line_sp = spline_p2
                    poly.append(spline + 1)
                else:
                    line_sp = spline_p1
                    poly.append(-(spline + 1))

            # If the new line_sp is equal to the initial line_sp, we finished
            # the polygon
            if np.array_equal(line_sp, initial_line_sp):
                break

            # Find line segment that starts with line_sp and set it to current
            # line
            for iii in range(len(boundary_lines_copy)):
                line = boundary_lines_copy[iii]
                if np.array_equal(line[0], line_sp):
                    cur_line = line
                    poly.append(iii + len(interface_points) + 1)
                    break
            SetLineElemNan(boundary_lines_copy, iii)
        surfaces.append(poly)

    # Now, we have identified all closed polygons. Next step is to check if the
    # circular interfaces are inside another polygon. If so, we have to
    # substract them from the polygon (by adding them to the end of the
    # corresponding line list). We do this by explicitely constructing the
    # polygons and checking if they lie in each other.

    def unique_consecutive(numpy_array):
        if numpy_array.size == 0:
            return np.array([])
        # Initialize an empty list to store unique consecutive rows
        unique_consecutive_list = [numpy_array[0]]
        # Iterate through the array starting from the second row
        for i in range(1, numpy_array.shape[0]):
            # Check if the current row is different from the previous one
            if not np.array_equal(numpy_array[i], numpy_array[i - 1]):
                unique_consecutive_list.append(numpy_array[i])
        return np.vstack(unique_consecutive_list)

    # Construct polygons
    polygons = []
    for surface in surfaces:
        polygon = []
        if len(surface) == 1:
            # Circular surface polygon
            polygons.append(interface_points[surface[0]-1])
            continue
        for elem in surface:
            if elem < len(interface_points) + 1:
                if elem < 0:
                    polygon.append(np.flip(interface_points[np.abs(elem)-1],
                                           axis=0))
                else:
                    polygon.append(interface_points[elem-1])
            else:
                polygon.append(np.vstack(
                    boundary_lines[elem-len(interface_points)-1]))
        # Collapse the list of coordinates to a single numpy array and remove
        # subsequent duplicates
        poly_arr = np.vstack(polygon)
        poly_arr = unique_consecutive(poly_arr)
        polygons.append(poly_arr)


    # Now, find containment information. We need to know for each polygon in
    # which other polygon it lies.

    def point_in_polygon(point, polygon):
        x, y, _ = point
        n = len(polygon)
        inside = False
        for i in range(n):
            x1, y1, _ = polygon[i]
            x2, y2, _ = polygon[(i + 1) % n]
            if np.allclose(point, polygon[i]):
                # Point is on the polygon itself
                return False
            if (((y1 <= y < y2) or (y2 <= y < y1)) and 
                (x > (x2 - x1) * (y - y1) / (y2 - y1) + x1)):
                inside = not inside
        return inside

    def check_polygon_containment(polygons):
        containment_dict = {}
        for i, poly1 in enumerate(polygons):
            containment_dict[i] = []
            for j, poly2 in enumerate(polygons):
                if (i != j and
                    all(point_in_polygon(point, poly1) for point in poly2)):
                    containment_dict[i].append(j)
        return containment_dict
    
    def check_point_containtment(polygons, point):
        containment = []
        for poly in polygons:
            if point_in_polygon(point, poly):
                containment.append(True)
            else:
                containment.append(False)
        return containment

    containment_dict = check_polygon_containment(polygons)

    # We now have the information which polygon lies in which, so we can later
    # substract those in GMSH. The last information we are missing: Labels.
    # We need the surface labels (either it is 1 or 2) and we need the boundary
    # labels for the bounding box. The bounding labels are easily extracted
    # from the surface information because one boundary can only be on one
    # surface. The interfaces are labled with interface (1) and do not need
    # special treatment.

    # By the nature of the problem, one 'interface', i.e. one spline, is always
    # shared across two surfaces. This is either reflected in the definition of
    # the surfaces themselves (i.e. in the IDs they are using), or in the
    # containtment_dict. We still need one first, secured label. We get this
    # using the level set function.
    # Remember: marker ID 0 is domain ID 1 and marker ID 1 is domain ID 2
    
    # Check which surfaces contain the ground_truth_label. If it is only one,
    # we know the corresponding labels. If it is more, we have to check the
    # containment_dict to find the correct one.

    point_containment = check_point_containtment(polygons,
                                                 ground_truth_label[0])

    surfaces_label = [-1] * len(surfaces)

    # Using the already existing data structures, this is a rather easy task.
    # We copy the containment_dict and remove every single key of surfaces that
    # are not in the point_containment. We then remove all values of surfaces
    # that are not in the point_containtment. The surface that has the point is
    # then the one with no other surface in the containment_dict.
    containment_dict_copy = copy.deepcopy(containment_dict)
    for surf in np.where(~np.array(point_containment))[0]:
        # Delete the key
        del containment_dict_copy[surf]
        # And now delete all values as well (of all other keys)
        for key in containment_dict_copy.keys():
            if surf in containment_dict_copy[key]:
                containment_dict_copy[key].remove(surf)
    # Now, there is exactly one key left that has NO values assigned. This is
    # the correct surface to label.
    for key in containment_dict_copy.keys():
        if len(containment_dict_copy[key]) == 0:
            surfaces_label[key] = ground_truth_label[1]
            break

    # Now, using this initial, ground truth label, we can label the rest using
    # the surfaces array and the containment_dict. We first need to adjust the
    # containment dict somewhat: We have to remove small inner surfaces.
        
    containment_dict_copy = copy.deepcopy(containment_dict)
    for key in containment_dict_copy.keys():
        for contained in containment_dict_copy[key]:
            for key_contained in containment_dict_copy[contained]:
                containment_dict_copy[key].remove(key_contained)

    while True:
        for i in range(len(surfaces)):
            # First, take care of containing interfaces if own label is not -1
            if surfaces_label[i] == -1:
                continue
            for j in containment_dict_copy[i]:
                if surfaces_label[j] == -1:
                    surfaces_label[j] = surfaces_label[i]^1
                else:
                    assert(surfaces_label[j] == surfaces_label[i]^1)
            # Now take care of the interface that contains the current label
            # (can occur if own label is -1):
            for key in containment_dict_copy.keys():
                if i in containment_dict_copy[key]:
                    if surfaces_label[key] == -1:
                        surfaces_label[key] = surfaces_label[i]^1
                    else:
                        assert(surfaces_label[key] == surfaces_label[i]^1)
            # Now take care of the neighboring interfaces based on spline IDs
            for j in range(len(surfaces)):
                if i == j:
                    continue
                if len(np.intersect1d(np.abs(surfaces[i]),
                                      np.abs(surfaces[j]))) > 0:
                    if surfaces_label[j] == -1:
                        surfaces_label[j] = surfaces_label[i]^1
                    else:
                        assert(surfaces_label[j] == surfaces_label[i]^1)
        if -1 not in surfaces_label:
            break

    # We now have the surfaces as IDs of lines/splines, we have the containment
    # information and we have the labels. We can now construct the GMSH
    # structure.

    domain, cell_markers, facet_markers = create_mesh_2d(surfaces,
                                                        surfaces_label,
                                                        boundary_lines,
                                                        boundary_points,
                                                        interface_points,
                                                        containment_dict_copy,
                                                        box_params,
                                                        min_elem, max_elem)
    return domain, cell_markers, facet_markers

def create_mesh_2d(surfaces: list[list[int]],
                   surfaces_label: list[int],
                   boundary_lines: list[tuple[np.ndarray, np.ndarray]],
                   boundary_points: list[np.ndarray],
                   points_Int: list[np.ndarray],
                   containment_dict: dict[int, list[int]],
                   box_params: tuple[float, float, float, float],
                   min_elem: float,
                   max_elem: float):
    
    """Create the phase-change box mesh using GMSH and put it to fenicsx.
    
    Args:
        surfaces: List of lists of curve IDs which form the surfaces.
        surfaces_label: List of labels for the surfaces.
        boundary_lines: List of tuples of start and end points of the boundary
            lines.
        boundary_points: List of boundary points.
        points_Int: List of interface points.
        containment_dict: Dictionary which maps the surface ID to the list of
            surfaces which are contained in the other surfaces.
        box_params: Tuple of the box corner points (a, b) (c, d).
        min_elem: Minimum element size.
        max_elem:: Maximum element size.

    Returns:
        Tuple of the meshed domain, facet_markers and the cell_markers
    """

    a = box_params[0]
    b = box_params[1]
    c = box_params[2]
    d = box_params[3]

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1) # 0 disables Output
    mesh_comm = MPI.COMM_WORLD
    model_rank = 0 # Create mesh on rank 0
    if mesh_comm.rank == model_rank:
        point_tag = 1
        curve_tag = 1
        
        # Splines
        for interface in points_Int:
            num_ids = np.size(interface, axis=0)
            spline_ids = np.zeros(num_ids, dtype=np.int16)
            it = 0
            if np.array_equal(interface[0], interface[-1]):
                # Circular interface
                circle = True
            else:
                # Non-circular interface
                circle = False
            for point in interface:
                gmsh.model.geo.addPoint(point[0],
                                        point[1],
                                        point[2], 1, tag=point_tag)
                spline_ids[it] = point_tag
                point_tag += 1
                it += 1
                if circle and it == num_ids - 1:
                    spline_ids[it] = spline_ids[0]
                    break
            # Here we can control the tightness of the spline.
            #new_spline_ids = [item for item in spline_ids for _ in range(2)]
            #if new_spline_ids[0] == new_spline_ids[-1]:
            #    new_spline_ids.pop()
            gmsh.model.geo.addSpline(spline_ids, tag=curve_tag)
            curve_tag += 1
        
        # Boundary points and lines
        gmsh.model.geo.addPoint(boundary_points[0][0],
                                boundary_points[0][1],
                                boundary_points[0][2], 1, tag=point_tag)
        initial_point = point_tag
        point_tag += 1
        for i in range(1, len(boundary_points)):
            gmsh.model.geo.addPoint(boundary_points[i][0],
                                    boundary_points[i][1],
                                    boundary_points[i][2], 1, tag=point_tag)
            point_tag += 1
            gmsh.model.geo.addLine(point_tag - 2, point_tag - 1, tag=curve_tag)
            curve_tag += 1
        gmsh.model.geo.addLine(point_tag - 1, initial_point, tag=curve_tag)
        curve_tag += 1

        # Remove the duplicated boundary points
        gmsh.model.geo.removeAllDuplicates()

        # Now add curve loops ...
        curve_loop_tag = 1
        for surface in surfaces:
            gmsh.model.geo.addCurveLoop(surface, tag=curve_loop_tag)
            curve_loop_tag += 1

        # ... and surfaces
        surface_tag = 1
        for key in containment_dict.keys():
            if len(containment_dict[key]) == 0:
                # No interior surfaces, so we can simply add the surface
                gmsh.model.geo.addPlaneSurface([surface_tag], tag=surface_tag)
                surface_tag += 1
            else:
                # We need to substract the interior surfaces:
                tmp_surf = [surface_tag] + [x+1 for x in containment_dict[key]]
                gmsh.model.geo.addPlaneSurface(tmp_surf, tag=surface_tag)
                surface_tag += 1

        # Finally, label the lines and surfaces with the correct physical
        # groups. Therefore, first create a dictionary which maps the line IDs
        # of the boundary lines to the corresponding physical boundary.
        gmsh.model.geo.synchronize()
        boundary_line_label = {}
        for i in range(9):
            boundary_line_label[i+1] = []
        # Curves: (gas is surf ID 1, solid is surf ID 2)
        # interface:   1
        # left_gas:    2
        # left_solid:  3
        # top_gas:     4
        # top_solid:   5
        # right_gas:   6
        # right_solid: 7
        # bot_gas:     8
        # bot_solid:   9

        # This is an ugly if-else construct, but there is not really another
        # way, and it is potentially different for each geometry (if the
        # geometry is no longer a box)
        for i in range(len(surfaces_label)):
            label = surfaces_label[i]
            surface = surfaces[i]
            for curve in surface:
                if curve <= len(points_Int):
                    continue # Ignore interfaces, they are treated later on
                # Get start and end point of line
                line = boundary_lines[curve - len(points_Int) - 1]
                sp = line[0]
                ep = line[1]
                if sp[0] == a and ep[0] == a:
                    if label == 0:
                        boundary_line_label[2].append(curve)
                    else:
                        boundary_line_label[3].append(curve)
                elif sp[0] == c and ep[0] == c:
                    if label == 0:
                        boundary_line_label[6].append(curve)
                    else:
                        boundary_line_label[7].append(curve)
                elif sp[1] == b and ep[1] == b:
                    if label == 0:
                        boundary_line_label[8].append(curve)
                    else:
                        boundary_line_label[9].append(curve)
                elif sp[1] == d and ep[1] == d:
                    if label == 0:
                        boundary_line_label[4].append(curve)
                    else:
                        boundary_line_label[5].append(curve)
        # Now add the interface splines:
        boundary_line_label[1] = list(range(1, len(points_Int) + 1))
        tags_surf_gas = list(np.where(np.array(surfaces_label) == 0)[0] + 1)
        tags_surf_solid = list(np.where(np.array(surfaces_label) == 1)[0] + 1)

        gmsh.model.mesh.field.add("Distance", 1)
        line_count = len(points_Int) + len(boundary_lines) + 1
        gmsh.model.mesh.field.setNumbers(1, "CurvesList",
                                         list(range(1, line_count)))
        gmsh.model.mesh.field.setNumber(1, "Sampling",
                                        np.max([2.0 / min_elem, 100]))
        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "InField", 1)
        gmsh.model.mesh.field.setNumber(2, "SizeMin", min_elem)
        gmsh.model.mesh.field.setNumber(2, "SizeMax", max_elem)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 3 * min_elem)
        gmsh.model.mesh.field.setNumber(2, "DistMax", 9 * max_elem)
        gmsh.model.mesh.field.setAsBackgroundMesh(2)
        gmsh.option.setNumber("Mesh.Algorithm", 5)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MinimumCurveNodes", 4)
        #gmsh.write("out_debug.geo_unrolled")
        gmsh.model.mesh.generate(2)
        
        # Now, add the physical groups. We start with the global domain
        if boundary_line_label[1]:
            gmsh.model.addPhysicalGroup(dim=1, tags=boundary_line_label[1],
                                        tag=1, name="interface")
        if boundary_line_label[2]:
            gmsh.model.addPhysicalGroup(dim=1, tags=boundary_line_label[2],
                                        tag=2, name="left_gas")
        if boundary_line_label[3]:
            gmsh.model.addPhysicalGroup(dim=1, tags=boundary_line_label[3],
                                        tag=3, name="left_solid")
        if boundary_line_label[4]:
            gmsh.model.addPhysicalGroup(dim=1, tags=boundary_line_label[4],
                                        tag=4, name="top_gas")
        if boundary_line_label[5]:
            gmsh.model.addPhysicalGroup(dim=1, tags=boundary_line_label[5],
                                        tag=5, name="top_solid")
        if boundary_line_label[6]:
            gmsh.model.addPhysicalGroup(dim=1, tags=boundary_line_label[6],
                                        tag=6, name="right_gas")
        if boundary_line_label[7]:
            gmsh.model.addPhysicalGroup(dim=1, tags=boundary_line_label[7],
                                        tag=7, name="right_solid")
        if boundary_line_label[8]:
            gmsh.model.addPhysicalGroup(dim=1, tags=boundary_line_label[8],
                                        tag=8, name="bot_gas")
        if boundary_line_label[9]:
            gmsh.model.addPhysicalGroup(dim=1, tags=boundary_line_label[9],
                                        tag=9, name="bot_solid")
        if tags_surf_gas:
            gmsh.model.addPhysicalGroup(dim=2, tags=tags_surf_gas,
                                        tag=1, name="surf_gas")
        if tags_surf_solid:
            gmsh.model.addPhysicalGroup(dim=2, tags=tags_surf_solid,
                                        tag=2, name="surf_solid")
        gmsh.model.mesh.setOrder(1)
    
    mesh_data = gmshio.model_to_mesh(gmsh.model,mesh_comm,model_rank,gdim=2)
    domain = mesh_data.mesh
    cell_markers = mesh_data.cell_tags
    facet_markers = mesh_data.facet_tags


    gmsh.finalize()
    return domain, cell_markers, facet_markers

LAST_DEFAULT_REMESH_INTERFACE_POINTS = []


def Remeshing_Default(system, phih, sim_params, target_area=None, sanitize_interface=True,
                      redistribute_interface=False):
    domain = system.domain
    facet_markers = system.facet_markers
    cell_markers = system.cell_markers
    ddim = domain.topology.dim
    fdim = ddim - 1

    # Now, recover the new interface (zero-level set)
    domain.topology.create_connectivity(2, 0) # cell - to - vertex
    domain.topology.create_connectivity(2, 1) # cell - to - edge
    domain.topology.create_connectivity(1, 0) # edge - to - vertex
    domain.topology.create_connectivity(1, 2) # edge - to - cell

    cell_to_vertex = domain.topology.connectivity(2, 0)
    cell_to_edge = domain.topology.connectivity(2, 1)
    edge_to_vertex = domain.topology.connectivity(1, 0)
    edge_to_cell = domain.topology.connectivity(1, 2)

    cut_triangles = set()
    cut_edges = []
    cut_bounds = []
    cut_signs = []
    
    # Evaluate every single vertex once and store the sign of the result and
    # the maximum value for the level set labelling

    # Only evaluate inside of domain, exclude all boundaries and the interface.
    # This works only because of order - 1 elements. Otherwise we have to use
    # the DOF-TO-COORD mapping as well.

    all_dofs = np.array(range(0, domain.topology.index_map(0).size_global),
                        dtype='int32')
    boundary_dofs = locate_multi_dofs_topological(
        phih.function_space, fdim, facet_markers, [1, 2, 3, 4, 5, 6, 7, 8, 9]
        )
    all_dofs = np.setdiff1d(all_dofs, boundary_dofs, assume_unique=True)

    level_set_values = evaluate_function(phih.function_space.tabulate_dof_coordinates()[all_dofs], phih)
    if np.abs(np.min(level_set_values)) >= np.abs(np.max(level_set_values)):
        label_point = (phih.function_space.tabulate_dof_coordinates()[all_dofs[np.argmin(level_set_values)]], 1)
    else:
        label_point = (phih.function_space.tabulate_dof_coordinates()[all_dofs[np.argmax(level_set_values)]], 0)
    # 0: Gas
    # 1: Solid

    # Regularize cells whose vertices lie directly on the zero level.
    marching_tri_coordinates = domain.geometry.x.copy()
    regularize_distance = 1.0e-8
    vertex_vals = evaluate_function(marching_tri_coordinates, phih)
    for tri in range(cell_to_vertex.num_nodes):
        node_IDs = cell_to_vertex.links(tri)
        vals = vertex_vals[node_IDs]
        if np.all(np.isclose(vals, 0.0)):
            node_coords = marching_tri_coordinates[node_IDs]
            tri_centroid = np.mean(node_coords, axis=0)
            vecs = node_coords - tri_centroid
            vecs = normalize(vecs)
            node_coords[0] -= vecs[0] * regularize_distance
            node_coords[1] -= vecs[1] * regularize_distance
            node_coords[2] -= vecs[2] * regularize_distance
            marching_tri_coordinates[node_IDs] = node_coords
    vertex_sign = np.sign(evaluate_function(marching_tri_coordinates, phih))

    # Determine all triangles and edges that are cut (i.e. the nodes have
    # different signs) and store to cut_triangle and cut_edges
    for tri in range(cell_to_vertex.num_nodes):
        node_IDs = cell_to_vertex.links(tri)
        node_signs = vertex_sign[node_IDs]
        if not np.all(node_signs == node_signs[0]):
            cut_triangles.add(tri)
            edge_IDs = cell_to_edge.links(tri)
            for edge in edge_IDs:
                node_IDs_edge = edge_to_vertex.links(edge)
                node_signs_edge = vertex_sign[node_IDs_edge]
                if not np.all(node_signs_edge == node_signs_edge[0]):
                    cut_edges.append(edge)
    # Sort and make unique
    cut_edges = sorted(set(cut_edges))
    # If there is still an interface
    if len(cut_edges) > 0:
        # Find start and end points of edges
        for edge in cut_edges:
            node_IDs = edge_to_vertex.links(edge)
            node_coords = marching_tri_coordinates[node_IDs]

            cut_bounds.append(node_coords)
            cut_signs.append(vertex_sign[node_IDs])

        # Calculate the cut position, only works because of linear elements
        # (could be extended to arbitrary elements using quadratic interpolation
        # and so on)
        cut_bounds = np.array(cut_bounds)
        starting_vals_bounds = evaluate_function(cut_bounds[:, 0], phih)
        ending_vals_bounds = evaluate_function(cut_bounds[:, 1], phih)
        direction = cut_bounds[:, 1] - cut_bounds[:, 0]
        scaling = (np.abs(starting_vals_bounds) / 
                (np.abs(starting_vals_bounds) + np.abs(ending_vals_bounds)))
        cut_pos = cut_bounds[:, 0] + scaling * direction

        interface_reconstruction_points = marching_triangles(cut_triangles,
                                                            cut_edges,
                                                            cut_pos,
                                                            edge_to_cell,
                                                            cell_to_edge)

        # Now sanitize the resulting, potentially badly sampled polygons
        # First, remove duplicate entries while keeping first and last points
        new_interface_reconstruction_points = []
        for interface in interface_reconstruction_points:
            keep = [0]
            for i in range(1, len(interface) - 1):
                if not np.allclose(interface[i-1], interface[i]):
                    keep.append(i)
            if np.allclose(interface[keep[-1]], interface[-1]):
                keep[-1] = len(interface) - 1
            else:
                keep.append(len(interface) - 1)
            new_interface = np.array(interface)[keep]
            new_interface_reconstruction_points.append(new_interface)
        interface_reconstruction_points=new_interface_reconstruction_points.copy()

        if sanitize_interface:
            new_interface_reconstruction_points = []
            sanitize_tol_factor = float(getattr(sim_params, "SANITIZE_TOL_FACTOR", 8.0))
            for interface in interface_reconstruction_points:
                # The importance weights retain vertices near sharper bends.
                angles = np.degrees(calculate_poly_angles(interface)) % 360.0
                importance = np.abs(180 - angles) / 180.0
                new_interface = sanitize_polygon(
                    interface,
                    sim_params.MIN_ELEM_SIZE / sanitize_tol_factor,
                    importance,
                )
                new_interface_reconstruction_points.append(new_interface)
            interface_reconstruction_points = new_interface_reconstruction_points.copy()

        new_interface_reconstruction_points = []
        for interface in interface_reconstruction_points:
            if len(interface) <= 2:
                continue
            if len(interface) <= 3 and np.array_equal(interface[0], interface[-1]):
                continue
            new_interface_reconstruction_points.append(interface)
        interface_reconstruction_points=new_interface_reconstruction_points.copy()

        if redistribute_interface:
            import curvature_spline as cs
            redistributed = []
            for interface in interface_reconstruction_points:
                if len(interface) <= 3:
                    redistributed.append(interface)
                    continue
                if np.array_equal(interface[0], interface[-1]):
                    num_pts = max(3, len(interface) - 1)
                else:
                    num_pts = max(3, len(interface))
                redistributed.append(
                    cs.resample_polygon_arc_length(
                        interface,
                        num_points=num_pts,
                    )
                )
            interface_reconstruction_points = redistributed

        # Remove tiny closed fragments created by the marching reconstruction.
        new_interface_reconstruction_points = []
        for interface in interface_reconstruction_points:
            if len(interface) <= 8 and np.array_equal(interface[0], interface[-1]):
                area = poly_area(interface)
                if area < 0.43 * sim_params.MIN_ELEM_SIZE / 2.0:
                    continue
            new_interface_reconstruction_points.append(interface)
        interface_reconstruction_points = new_interface_reconstruction_points.copy()

        points_Int = interface_reconstruction_points

        # Mass correction: scale each interface polygon to preserve target area
        if target_area is not None and len(points_Int) > 0:
            # Mass correction method:
            #   "shift" (default) — FreeLIFE-style uniform normal offset that
            #     preserves the interface shape (equivalent to a constant
            #     level-set shift phi -> phi + delta).
            #   "scale"           — centroid-based isotropic rescaling (kept
            #     as a fallback for comparison; deforms the shape).
            method = os.environ.get("DONAT_AREA_CORR_METHOD", "shift").lower()
            for i, poly in enumerate(points_Int):
                current_area = poly_area(poly)
                if current_area > 0:
                    if method == "scale":
                        centroid = np.mean(poly, axis=0)
                        scale = np.sqrt(target_area / current_area)
                        points_Int[i] = centroid + scale * (poly - centroid)
                    else:
                        points_Int[i] = _polygon_area_normal_offset(
                            poly, target_area
                        )
    else:
        points_Int = []

    global LAST_DEFAULT_REMESH_INTERFACE_POINTS
    LAST_DEFAULT_REMESH_INTERFACE_POINTS = [np.array(poly, copy=True) for poly in points_Int]

    domain, cell_markers, facet_markers = create_gmsh_structures(
        points_Int,
        label_point,
        sim_params.BOX_COORDS,
        sim_params.MIN_ELEM_SIZE,
        sim_params.MAX_ELEM_SIZE
        )
    
    return domain, cell_markers, facet_markers

def marching_triangles(cut_triangles: set[int],
                       cut_edges: list[int],
                       cut_pos: list[np.ndarray],
                       edge_to_cell: mesh.MeshTags,
                       cell_to_edge: mesh.MeshTags):
    """
    Marching triangles algorithm to reconstruct the interfaces from a list of
    cut triangles, cut edges and their positions.
    Args:
        cut_triangles: The triangles that are cut by the interface.
        cut_edges: The edges that are cut by the interface.
        cut_pos: The positions of the cut edges.
        edge_to_cell: The edge to cell mapping.
        cell_to_edge: The cell to edge mapping.
    Returns:
        The reconstructed interfaces.
    """
    # Reconstruct the interfaces.
    interface_reconstruction = []
    used_tri = set()
    while True:
        if len(cut_triangles) == 0:
            # Finished if there are no more triangles in the list
            break
        interface_edge_IDs = []
        starting_triangle = cut_triangles.pop()
        # Add to used list
        used_tri.add(starting_triangle)
        # Find starting edge
        starting_edge_candidates = cell_to_edge.links(starting_triangle)
        # Remove non-intersecting edges
        starting_edge_candidates = np.intersect1d(starting_edge_candidates,
                                                  cut_edges,
                                                  assume_unique=True)
        # Take pos 0 as first edge
        starting_edge = starting_edge_candidates[0]
        # Append the edge
        interface_edge_IDs.append(starting_edge)
        prev_edge = starting_edge
        while True:
            # Find the next triangle that shares this edge
            next_tri = [el for el in edge_to_cell.links(prev_edge) if el not in used_tri]
            if not next_tri:
                # We reached either an end of the domain, or a closed circular
                # interface, so now we have to take the 'other' edge of the
                # starting triangle and see where it leads us
                break
            next_tri = next_tri[0]
            used_tri.add(next_tri)
            # Get the other edge of the triangle
            edge_candidates = cell_to_edge.links(next_tri)
            edge_candidates = np.intersect1d(edge_candidates,
                                             cut_edges,
                                             assume_unique=True)
            edge = edge_candidates[0] if edge_candidates[1] == prev_edge else edge_candidates[1]
            interface_edge_IDs.append(edge)
            prev_edge = edge
        # Now take the other direction until we reach the end (no more
        # connected triangles)
        starting_edge = starting_edge_candidates[1]
        # If the starting_edge now is equal to the last added edge, we are done
        # and have a circular interface structure. We add the first edge again
        # as it should be a closed loop
        if starting_edge == prev_edge:
            interface_edge_IDs.append(starting_edge_candidates[0])
        # Else we go the other way and look for the second end
        else:
            prev_edge = starting_edge
            interface_edge_IDs_second = []
            interface_edge_IDs_second.append(prev_edge)
            while True:
                # Find the next triangle that shares this edge (this can be one
                # or empty if the previous triangle was at the boundary)
                next_tri = [el for el in edge_to_cell.links(prev_edge) if el not in used_tri]
                if not next_tri:
                    # We reached either an end of the domain, or a closed
                    # circular interface, so now we have to take the 'other'
                    # edge of the starting triangle and see where it leads us
                    break
                next_tri = next_tri[0]
                used_tri.add(next_tri)
                # Get the other edge of the triangle
                edge_candidates = cell_to_edge.links(next_tri)
                edge_candidates = np.intersect1d(edge_candidates,
                                                 cut_edges,
                                                 assume_unique=True)
                edge = edge_candidates[0] if edge_candidates[1] == prev_edge else edge_candidates[1]
                interface_edge_IDs_second.append(edge)
                prev_edge = edge
            # Concatinate the ID lists
            interface_edge_IDs_second.reverse()
            interface_edge_IDs = interface_edge_IDs_second + interface_edge_IDs
        # Now, delete all used triangles from the list
        cut_triangles.difference_update(used_tri)
        # And add the interface to all interfaces
        interface_reconstruction.append(interface_edge_IDs)

    # Now recover the actual coordinates
    interface_reconstruction_points = []
    for interface in interface_reconstruction:
        interface_points = []
        for ID in interface:
            idx = cut_edges.index(ID)
            interface_points.append(cut_pos[idx])
        interface_reconstruction_points.append(interface_points)

    return interface_reconstruction_points

def calculate_poly_angles(polygon: np.ndarray):
    """
    Calculate the angles of a polygon.
    Args:
        polygon: The polygon to calculate the angles of.
    Returns:
        The angles of the polygon.
    """
    # We look at important points, i.e. points to keep
    angles = []
    angles.append(2 * np.pi)
    for i in range(1, len(polygon) - 1):
        angle = calculate_angle(polygon[i] - polygon[i - 1],
                               polygon[i] - polygon[i + 1])
        angles.append(angle)
    angles.append(2 * np.pi)
    return angles

def sanitize_polygon(coords, tolerance, importance):
    clusters = find_clusters(coords, tolerance)
    new_coords = [coords[clusters[0][0]]]
    for i in range(1, len(clusters) - 1):
        weights = importance[clusters[i]]
        candidates = coords[clusters[i]]
        idx = np.argwhere(weights == np.amax(weights))
        candidates = candidates[idx]
        new_coords.append(candidates[0][0])
        #new_coords.append(np.mean(candidates, axis=0)[0])
        #new_coords.append(clusters[i][0])
    new_coords.append(coords[clusters[-1][-1]])
    return np.array(new_coords)

def poly_area(nodes: np.ndarray):
    """
    Calculate the area of a closed polygon.
    Args:
        nodes: The nodes of the polygon.
    Returns:    
        The area of the polygon.
    """
    y = np.empty(len(nodes))
    x = np.empty(len(nodes))
    for i in range(len(nodes)):
        x[i] = nodes[i][0]
        y[i] = nodes[i][1]
    return 0.5*np.abs(np.dot(x,np.roll(y,1)) - np.dot(y,np.roll(x,1)))


def _polygon_area_normal_offset(polygon: np.ndarray,
                                target_area: float,
                                tol: float = 1.0e-10,
                                max_iter: int = 30) -> np.ndarray:
    """
    FreeLIFE-style mass correction by uniform normal offset.

    Shifts every vertex of a closed polygon by the same scalar delta along
    its outward normal so that the enclosed area matches target_area.
    Preserves the interface shape (no centroid scaling, no anisotropic
    deformation). Equivalent to a constant level-set shift phi -> phi + delta
    for a signed-distance phi.

    For small offsets, dA/d(delta) approx equals the perimeter P, so
    delta = (target_area - current_area) / P. The iteration handles the
    nonlinearity from second-order curvature effects.
    """
    pts = polygon.copy()
    if pts.ndim != 2 or pts.shape[0] < 3:
        return pts
    has_z = pts.shape[1] >= 3
    is_closed = np.allclose(pts[0], pts[-1], atol=1.0e-10)

    for _ in range(max_iter):
        current_area = poly_area(pts)
        if current_area <= 0.0:
            break
        err = target_area - current_area
        if abs(err) < tol * max(target_area, 1.0):
            break

        normals_2d = _polygon_vertex_normals_closed(pts)
        if has_z:
            normals = np.zeros((normals_2d.shape[0], pts.shape[1]),
                               dtype=np.float64)
            normals[:, :2] = normals_2d
        else:
            normals = normals_2d

        unique = pts[:-1] if is_closed else pts
        if normals.shape[0] != unique.shape[0]:
            break
        edges = np.diff(pts, axis=0) if is_closed else np.diff(
            np.vstack([pts, pts[0:1]]), axis=0
        )
        perim = float(np.sum(np.linalg.norm(edges, axis=1)))
        if perim < 1.0e-14:
            break
        delta = err / perim
        unique_new = unique + delta * normals
        pts = (np.vstack([unique_new, unique_new[0:1]])
               if is_closed else unique_new)
    return pts


def _polygon_vertex_normals_closed(polygon: np.ndarray):
    """
    Compute geometric vertex normals for a closed polygon by averaging adjacent
    edge tangents and rotating by 90 degrees.
    """
    pts = polygon[:, :2] if polygon.shape[1] > 2 else polygon
    is_closed = np.allclose(pts[0], pts[-1], atol=1e-10)
    pw = pts[:-1].copy() if is_closed else pts.copy()
    n = len(pw)
    if n < 3:
        return np.zeros((n, 2), dtype=np.float64)

    tangents = np.zeros_like(pw)
    for i in range(n):
        ip1 = (i + 1) % n
        edge = pw[ip1] - pw[i]
        norm = np.linalg.norm(edge)
        if norm < 1e-14:
            tangents[i] = np.array([1.0, 0.0])
        else:
            tangents[i] = edge / norm

    normals = np.zeros_like(pw)
    area_signed = 0.5 * np.sum(
        pw[:, 0] * np.roll(pw[:, 1], -1) - np.roll(pw[:, 0], -1) * pw[:, 1]
    )
    ccw = area_signed > 0.0
    for i in range(n):
        tm = tangents[(i - 1) % n]
        tp = tangents[i]
        t = tm + tp
        t_norm = np.linalg.norm(t)
        if t_norm < 1e-14:
            t = tp
            t_norm = np.linalg.norm(t)
        if t_norm < 1e-14:
            t = np.array([1.0, 0.0])
            t_norm = 1.0
        t = t / t_norm
        if ccw:
            nvec = np.array([t[1], -t[0]])
        else:
            nvec = np.array([-t[1], t[0]])
        nvec_norm = np.linalg.norm(nvec)
        normals[i] = nvec / nvec_norm if nvec_norm > 1e-14 else np.array([0.0, 1.0])

    return normals


def _domain_label_point(domain: mesh.Mesh, cell_markers: mesh.MeshTags):
    """
    Return a point known to lie in domain ID 1 (label 0 in create_gmsh_structures).
    """
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim, 0)
    c2v = domain.topology.connectivity(tdim, 0)
    gas_cells = cell_markers.find(1)
    if gas_cells.size == 0:
        return (np.array([0.5, 0.5, 0.0]), 0)
    verts = c2v.links(int(gas_cells[0]))
    coords = domain.geometry.x[verts]
    centroid = np.mean(coords, axis=0)
    return (centroid, 0)


def _advect_interface_polygons_normal_only(system,
                                           mat_params,
                                           sim_params,
                                           redistribute_interface=False,
                                           adaptive_redistribute=False,
                                           adaptive_beta=2.0,
                                           interface_filter_alpha=0.0,
                                           interface_filter_iterations=0,
                                           spline_regularize=False,
                                           spline_smoothing=0.0):
    """
    Advect the tracked interface polygons with the normal component of the
    interface velocity.
    """
    import curvature_spline as cs

    tdim = system.domain.topology.dim
    fdim = tdim - 1
    interface_list = calculate_interfaces(system.domain, system.facet_markers.find(1), fdim)
    polygons = [system.domain.geometry.x[interface].copy() for interface in interface_list]
    dt = sim_params.DT

    advected = []
    for poly in polygons:
        if len(poly) < 3:
            continue
        pts2 = poly[:, :2] if poly.shape[1] > 2 else poly
        is_closed = np.allclose(pts2[0], pts2[-1], atol=1e-10)
        work = poly[:-1].copy() if is_closed else poly.copy()
        if len(work) < 3:
            continue

        normals = _polygon_vertex_normals_closed(poly)
        vel = system.interface_velocity(mat_params, work, normals)
        moved = work.copy()
        moved[:, :2] = moved[:, :2] + dt * vel
        moved_closed = np.vstack([moved, moved[0]]) if is_closed else moved

        if redistribute_interface:
            num_pts = len(moved_closed) - 1 if is_closed else len(moved_closed)
            moved_closed = cs.resample_polygon_arc_length(
                moved_closed,
                num_points=max(3, num_pts),
            )
        advected.append(moved_closed)

    return advected

def calculate_angle(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    if np.isclose(norm_product, 0):
        return 1
    frac = dot_product / norm_product
    if np.isclose(frac, 1):
        return 0
    if np.isclose(frac, -1):
        return np.pi
    return np.arccos(dot_product / norm_product)

def find_clusters(coords, tolerance):
    clusters = []
    current_cluster = [0]
    for i in range(1, len(coords)):
        distance = np.linalg.norm(coords[i] - coords[current_cluster[0]])
        if distance <= tolerance:
            current_cluster.append(i)
        else:
            clusters.append(np.array(current_cluster))
            current_cluster = [i]
    # Process the last cluster
    clusters.append(np.array(current_cluster))
    return clusters
    
def create_gmsh_cylinder(inner, outer, min_elem, max_elem):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0) # 0 disables Output
    mesh_comm = MPI.COMM_WORLD
    model_rank = 0 # Create mesh on rank 0
    if mesh_comm.rank == model_rank:
        gmsh.model.occ.addCircle(0, 0, 0, inner, tag=1)
        gmsh.model.occ.addCircle(0, 0, 0, outer, tag=2)
        gmsh.model.occ.addCurveLoop([1], tag=1)
        gmsh.model.occ.addCurveLoop([2], tag=2)
        gmsh.model.occ.addPlaneSurface([2, 1], tag=1)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.field.add("Distance", 1)
        gmsh.model.mesh.field.setNumbers(1, "CurvesList", [1, 2])
        gmsh.model.mesh.field.setNumber(1, "Sampling", np.max([2.0 / min_elem, 100]))
        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "InField", 1)
        gmsh.model.mesh.field.setNumber(2, "SizeMin", min_elem)
        gmsh.model.mesh.field.setNumber(2, "SizeMax", max_elem)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 3 * min_elem)
        gmsh.model.mesh.field.setNumber(2, "DistMax", 9 * max_elem)
        gmsh.model.mesh.field.setAsBackgroundMesh(2)
        gmsh.option.setNumber("Mesh.Algorithm", 5)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MinimumCurveNodes", 4)
        #gmsh.write("out_debug.geo_unrolled")
        gmsh.model.mesh.generate(2)
        gmsh.model.addPhysicalGroup(dim=1, tags=[1], tag=1, name="inner")
        gmsh.model.addPhysicalGroup(dim=1, tags=[2], tag=2, name="outer")
        gmsh.model.addPhysicalGroup(dim=2, tags=[1], tag=1, name="surf")
        gmsh.model.mesh.setOrder(1)
    mesh_data= gmshio.model_to_mesh(gmsh.model,mesh_comm,model_rank,gdim=2)
    domain = mesh_data.mesh
    cell_markers = mesh_data.cell_tags
    facet_markers = mesh_data.facet_tags
    gmsh.finalize()
    return domain, cell_markers, facet_markers

def create_gmsh_rectangle(min_elem, max_elem):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0) # 0 disables Output
    mesh_comm = MPI.COMM_WORLD
    model_rank = 0 # Create mesh on rank 0
    if mesh_comm.rank == model_rank:
        gmsh.model.occ.addRectangle(0, 0, 0, 1, 1, tag=1)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.field.add("Distance", 1)
        gmsh.model.mesh.field.setNumbers(1, "CurvesList", [1, 2, 3, 4])
        gmsh.model.mesh.field.setNumber(1, "Sampling", np.max([2.0 / min_elem, 100]))
        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "InField", 1)
        gmsh.model.mesh.field.setNumber(2, "SizeMin", min_elem)
        gmsh.model.mesh.field.setNumber(2, "SizeMax", max_elem)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 3 * min_elem)
        gmsh.model.mesh.field.setNumber(2, "DistMax", 9 * max_elem)
        gmsh.model.mesh.field.setAsBackgroundMesh(2)
        gmsh.option.setNumber("Mesh.Algorithm", 5)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MinimumCurveNodes", 4)
        #gmsh.write("out_debug.geo_unrolled")
        gmsh.model.mesh.generate(2)
        gmsh.model.addPhysicalGroup(dim=1, tags=[1, 2, 3, 4], tag=1, name="boundary")
        gmsh.model.addPhysicalGroup(dim=2, tags=[1], tag=1, name="surf")
        gmsh.model.mesh.setOrder(1)
    mesh_data = gmshio.model_to_mesh(gmsh.model,mesh_comm,model_rank,gdim=2)
    domain = mesh_data.mesh
    cell_markers = mesh_data.cell_tags
    facet_markers = mesh_data.facet_tags
    gmsh.finalize()
    return domain, cell_markers, facet_markers

def vertex_to_dof_map(domain: dolfinx.mesh.Mesh,
                      V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """
    Mapping from vertex indices of the `domain` to the dof indices
    for a given function space `V`.
    Usage: vertex_to_dof[domain_node_id] = dof_id	
    Args:
        domain: The dolfinx mesh
        V: The dolfinx function space
    Returns:
        The mapping from vertex indices to dof indices
    """
    num_vertices_per_cell = dolfinx.cpp.mesh.cell_num_entities(
        domain.topology.cell_type, 0
    )

    dof_layout2 = np.empty((num_vertices_per_cell,), dtype=np.int32)
    for i in range(num_vertices_per_cell):
        var = V.dofmap.dof_layout.entity_dofs(0, i)
        assert len(var) == 1
        dof_layout2[i] = var[0]

    num_vertices = (
        domain.topology.index_map(0).size_local + domain.topology.index_map(0).num_ghosts
    )

    c_to_v = domain.topology.connectivity(domain.topology.dim, 0)
    assert (
        c_to_v.offsets[1:] - c_to_v.offsets[:-1] == c_to_v.offsets[1]
    ).all(), "Single cell type supported"

    vertex_to_dof_map = np.empty(num_vertices, dtype=np.int32)
    vertex_to_dof_map[c_to_v.array] = V.dofmap.list[:, dof_layout2].reshape(-1)
    return vertex_to_dof_map

def create_mesh_3d(hmin, hmax):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1) # 0 disables Output
    mesh_comm = MPI.COMM_WORLD
    model_rank = 0 # Create mesh on rank 0
    if mesh_comm.rank == model_rank:
        cube_size = 1.0
        hose_radius = 0.15
        # Create outer cube
        outer_cube = gmsh.model.occ.addBox(0, 0, 0, cube_size, cube_size, cube_size)
        # This gives the tags of loop and the tags of the surfaces of the loop.
        p1 = gmsh.model.occ.addPoint(0.5, 0.2, -0.4)
        p2 = gmsh.model.occ.addPoint(0.5, 0.2, -0.3)
        p3 = gmsh.model.occ.addPoint(0.5, 0.2, -0.2)
        p4 = gmsh.model.occ.addPoint(0.5, 0.2, -0.1)
        p5 = gmsh.model.occ.addPoint(0.4, 0.2, 0.4)
        p6 = gmsh.model.occ.addPoint(0.3, 0.2, 0.8)
        p7 = gmsh.model.occ.addPoint(0.2, 0.4, 0.8)
        p8 = gmsh.model.occ.addPoint(0.4, 0.6, 0.2)
        p9 = gmsh.model.occ.addPoint(0.6, 0.8, 0.2)
        p10 = gmsh.model.occ.addPoint(0.8, 0.8, 0.6)
        p11 = gmsh.model.occ.addPoint(0.8, 0.8, 1.1)

        gmsh.model.occ.addSpline([p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11], 1000)

        # A wire is like a curve loop, but open:
        gmsh.model.occ.addWire([1000], 1000)
        gmsh.model.occ.addDisk(0.5, 0.2, -0.4, 0.07, 0.07, 1000)
        #gmsh.model.occ.rotate([(2, 1000)], 0, 0, 0, 1, 0, 0, np.pi / 2)
        pipe = gmsh.model.occ.addPipe([(2, 1000)], 1000, 'DiscreteTrihedron')
        # Boolean fragment to create a conforming mesh
        a = gmsh.model.occ.fragment([(3, outer_cube)], [(3, pipe[0][1])])
        gmsh.model.occ.synchronize()
        cube_surface_tags = gmsh.model.occ.getSurfaceLoops(outer_cube)[1]
        pipe_surface_tags = gmsh.model.occ.getSurfaceLoops(pipe[0][1])[1]
        # interface is the common surface tag between those two
        interface_tag = np.intersect1d(cube_surface_tags, pipe_surface_tags)[0]
        # remove this tag from the cube and pipe
        cube_surface_tags = np.setdiff1d(cube_surface_tags, interface_tag)
        pipe_surface_tags = np.setdiff1d(pipe_surface_tags, interface_tag)
        # Now, get the (outer) boundary surfaces. for each phase, there are potentially 6 surfaces
        # z=1 (front), z=0 (back), x=0 (left), x=1 (right), y=0 (bot), y=1 (top) each phase
        # we start with the channel

        def sort_surfaces(surface_tags):
            front = []
            back = []
            left = []
            right = []
            bot = []
            top = []
            for surface_tag in surface_tags:
                center = gmsh.model.occ.getCenterOfMass(2, surface_tag)
                if np.isclose(center[0], 0):
                    left.append(surface_tag)
                elif np.isclose(center[0], 1):
                    right.append(surface_tag)
                elif np.isclose(center[1], 0):
                    bot.append(surface_tag)
                elif np.isclose(center[1], 1):
                    top.append(surface_tag)
                elif np.isclose(center[2], 1):
                    front.append(surface_tag)
                elif np.isclose(center[2], 0):
                    back.append(surface_tag)
                else:
                    raise ValueError("Surface not on boundary")
            return front, back, left, right, bot, top

        front_g, back_g, left_g, right_g, bot_g, top_g = sort_surfaces(pipe_surface_tags)
        front_s, back_s, left_s, right_s, bot_s, top_s = sort_surfaces(cube_surface_tags)

        # Assign physical groups for post-processing
        gmsh.model.addPhysicalGroup(3, [pipe[0][1]], 1)
        gmsh.model.addPhysicalGroup(3, [outer_cube], 2)
        gmsh.model.setPhysicalName(3, 1, "gas")
        gmsh.model.setPhysicalName(3, 2, "solid")

        if [interface_tag]:
            gmsh.model.addPhysicalGroup(dim=2, tags=[interface_tag],
                                        tag=1, name="interface")
        if front_g:
            gmsh.model.addPhysicalGroup(dim=2, tags=front_g,
                                        tag=2, name="front_gas")
        if front_s:
            gmsh.model.addPhysicalGroup(dim=2, tags=front_s,
                                        tag=3, name="front_solid")
        if back_g:
            gmsh.model.addPhysicalGroup(dim=2, tags=back_g,
                                        tag=4, name="back_gas")
        if back_s:
            gmsh.model.addPhysicalGroup(dim=2, tags=back_s,
                                        tag=5, name="back_solid")
        if left_g:
            gmsh.model.addPhysicalGroup(dim=2, tags=left_g,
                                        tag=6, name="left_gas")
        if left_s:
            gmsh.model.addPhysicalGroup(dim=2, tags=left_s,
                                        tag=7, name="left_solid")
        if right_g:
            gmsh.model.addPhysicalGroup(dim=2, tags=right_g,
                                        tag=8, name="right_gas")
        if right_s:
            gmsh.model.addPhysicalGroup(dim=2, tags=right_s,
                                        tag=9, name="right_solid")
        if bot_g:
            gmsh.model.addPhysicalGroup(dim=2, tags=bot_g,
                                        tag=10, name="bot_gas")
        if bot_s:
            gmsh.model.addPhysicalGroup(dim=2, tags=bot_s,
                                        tag=11, name="bot_solid")
        if top_g:
            gmsh.model.addPhysicalGroup(dim=2, tags=top_g,
                                        tag=12, name="top_gas")
        if top_s:
            gmsh.model.addPhysicalGroup(dim=2, tags=top_s,
                                        tag=13, name="top_solid")
        
        # Distance Field
        gmsh.model.mesh.field.add("Distance", 1)
        gmsh.model.mesh.field.setNumbers(1, "CurvesList", np.array(gmsh.model.getEntities(dim=2))[:, 1])
        gmsh.model.mesh.field.setNumber(1, "Sampling", np.max([2.0 / hmin, 100]))
        gmsh.model.mesh.field.add("Threshold", 2)
        gmsh.model.mesh.field.setNumber(2, "InField", 1)
        gmsh.model.mesh.field.setNumber(2, "SizeMin", hmin)
        gmsh.model.mesh.field.setNumber(2, "SizeMax", hmax)
        gmsh.model.mesh.field.setNumber(2, "DistMin", 3 * hmin)
        gmsh.model.mesh.field.setNumber(2, "DistMax", 9 * hmax)
        gmsh.model.mesh.field.setAsBackgroundMesh(2)
        #gmsh.option.setNumber("Mesh.Algorithm", 5)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        #gmsh.option.setNumber("Mesh.MinimumCurveNodes", 4)
        
        # Delete untagged entities
        remove_untagged_entities(gmsh.model, dim=3)
        
        # Generate mesh
        gmsh.model.mesh.generate(3)
    mesh_data = gmshio.model_to_mesh(gmsh.model,mesh_comm,model_rank,gdim=3)
    domain = mesh_data.mesh
    cell_markers = mesh_data.cell_tags
    facet_markers = mesh_data.facet_tags
    gmsh.finalize()
    return domain, cell_markers, facet_markers

def mmg_implicit_meshing_2d(u, simulation_parameters, facet_markers):
    # Prepare relevant arrays for mmgtools
    domain = u.function_space.mesh
    connectivity = domain.topology.connectivity(2, 0).array + 1
    geometry = domain.geometry.x[:, 0:2].flatten()
    v_dof_map = vertex_to_dof_map(domain, u.function_space)
    
    # Lagrange functions are nodal, so vertex values can be read directly.
    values = u.x.array[v_dof_map]
    
    boundary_edges = prepare_edge_elements(domain, facet_markers)
    num_boundary = len(boundary_edges)
    
    # Defining the mesh-parameters
    hmin = simulation_parameters.MIN_ELEM_SIZE
    hmax = simulation_parameters.MAX_ELEM_SIZE
    hgrad = 1.1#1.05
    # 0.01 is the default-value
    rmc = 0.00001
    hausd = 0.01
    verbose = 10 if getattr(simulation_parameters, "VERBOSE", 0) >= 1 else -1
    # State the correct path to the mmg wrapper
    lib_name = 'mmg/libmmg2d_interface.so'
    lib_path = os.path.abspath(lib_name)
    if not os.path.exists(lib_path):
        raise FileNotFoundError(
            f"Missing Mmg wrapper library: {lib_path}. "
            "Build it with 'cd mmg && make' before running Mmg remeshing."
        )
    mmg_lib = ctypes.CDLL(lib_path)

    # Define the c function signature
    mmg_lib.mmg2d_process.restype = ctypes.c_int         # return type (error code)
    mmg_lib.mmg2d_process.argtypes = [
        ctypes.c_int,                                    # number of nodes
        ctypes.POINTER(ctypes.c_double),                 # nodes array
        ctypes.c_int,                                    # number of elements
        ctypes.POINTER(ctypes.c_int),                    # elements array
        ctypes.c_int,                                    # number of boundary edges
        ctypes.POINTER(ctypes.c_int),                    # boundary edges
        ctypes.POINTER(ctypes.c_double),                 # level set values
        ctypes.POINTER(ctypes.c_int),                    # new number of nodes
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), # new nodes
        ctypes.POINTER(ctypes.c_int),                    # new number of edges
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),    # new edges
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),    # new edge references
        ctypes.POINTER(ctypes.c_int),                    # new number of elements
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),    # new elements
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),    # new element references
        ctypes.c_double,                                 # rmc
        ctypes.c_double,                                 #hmin
        ctypes.c_double,                                 #hmax
        ctypes.c_double,                                 #hgrad
        ctypes.c_double,                                 #hausd
        ctypes.c_int                                     #verbose
    ]
    # c function to free the memory allocated by mmg
    mmg_lib.free_mmg_arrays.restype = None
    mmg_lib.free_mmg_arrays.argtypes = [
        ctypes.POINTER(ctypes.c_double), # vertices
        ctypes.POINTER(ctypes.c_int),    # edges
        ctypes.POINTER(ctypes.c_int),    # edge_references
        ctypes.POINTER(ctypes.c_int),    # triangles
        ctypes.POINTER(ctypes.c_int)     # triangle_references
    ]

    c_new_num_vertices = ctypes.c_int()
    c_new_vertices = ctypes.POINTER(ctypes.c_double)()
    c_new_num_edges = ctypes.c_int()
    c_new_edges = ctypes.POINTER(ctypes.c_int)()
    c_new_edges_references = ctypes.POINTER(ctypes.c_int)()
    c_new_num_elements = ctypes.c_int()
    c_new_elements = ctypes.POINTER(ctypes.c_int)()
    c_new_elements_references = ctypes.POINTER(ctypes.c_int)()

   
    result = mmg_lib.mmg2d_process(
        ctypes.c_int(len(geometry)//2),
        geometry.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(len(connectivity)//3),
        connectivity.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(num_boundary),
        boundary_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(c_new_num_vertices),
        ctypes.byref(c_new_vertices),
        ctypes.byref(c_new_num_edges),
        ctypes.byref(c_new_edges),
        ctypes.byref(c_new_edges_references),
        ctypes.byref(c_new_num_elements),
        ctypes.byref(c_new_elements),
        ctypes.byref(c_new_elements_references),
        ctypes.c_double(rmc),
        ctypes.c_double(hmin),
        ctypes.c_double(hmax),
        ctypes.c_double(hgrad),
        ctypes.c_double(hausd),
        ctypes.c_int(verbose)
    )
        
       
    if result != 0:
        print(result)
        raise ValueError("MMG2D failed with error code: " + str(result))
    

    new_vertices = np.ctypeslib.as_array(c_new_vertices, shape=(c_new_num_vertices.value * 2, ))
    new_vertices = new_vertices.reshape((c_new_num_vertices.value, 2))

    new_edges = np.ctypeslib.as_array(c_new_edges, shape=(c_new_num_edges.value * 2,))
    new_edges = new_edges.reshape((c_new_num_edges.value, 2)) - 1
    new_edges_references = np.ctypeslib.as_array(c_new_edges_references, shape=(c_new_num_edges.value,))
    new_elements = np.ctypeslib.as_array(c_new_elements, shape=(c_new_num_elements.value * 3,))
    new_elements = new_elements.reshape((c_new_num_elements.value, 3)) - 1
    new_elements_references = np.ctypeslib.as_array(c_new_elements_references, shape=(c_new_num_elements.value,))

    ufl_domain = ufl.Mesh(basix.ufl.element('Lagrange', domain.topology.cell_name(), 1, shape=(domain.topology.dim, )))
    new_domain = mesh.create_mesh(domain.comm, new_elements, ufl_domain, new_vertices)

    
    new_cell_markers, new_facet_markers = mesh_step_follow_up(new_domain, new_elements_references, new_edges, new_edges_references)

    # Now, free the memory from c
    mmg_lib.free_mmg_arrays(
        c_new_vertices,
        c_new_edges,
        c_new_edges_references,
        c_new_elements,
        c_new_elements_references
    )
    return new_domain, new_cell_markers, new_facet_markers

def locator(x, dx, dy, dz):
    if dx is not None:
        x_arr = np.isclose(x[0], dx)
    else:
        x_arr = np.ones_like(x[0], dtype=bool)
    if dy is not None:
        y_arr = np.isclose(x[1], dy)
    else:
        y_arr = np.ones_like(x[1], dtype=bool)
    if dz is not None:
        z_arr = np.isclose(x[2], dz)
    else:
        z_arr = np.ones_like(x[2], dtype=bool)
    return np.all([x_arr, y_arr, z_arr], axis=0)

def prepare_ridges(domain, point_1, point_2):
    x=[point_1[0],point_2[0]]
    y=[point_1[1],point_2[1]]
    z=[point_1[2],point_2[2]]
    ridges = []
    for i in range(2):
        for j in range(2):
            for k in range(3):
                temp=[None, None, None]
                temp[k]=x[i]
                temp[(k+1)%3]=x[j]
                ridges.append(mesh.locate_entities(domain, 1, lambda x: locator(x, temp[0], temp[1], temp[2])))

    ridges = np.sort(np.hstack(ridges))
    ridge_ids = np.empty((len(ridges), 2), dtype=np.int32)
    for i, ridge in enumerate(ridges):
        vertices = domain.topology.connectivity(1, 0).links(ridge)
        ridge_ids[i] = vertices
    ridge_ids = ridge_ids.flatten() + 1

    return ridge_ids

def mesh_step_follow_up(domain, elements_markers, edges, edges_markers):
    ddim = domain.topology.dim
    fdim = ddim - 1

    geometry_to_original = domain.geometry.input_global_indices
    original_to_geometry = np.argsort(geometry_to_original)
    topology_to_original = domain.topology.original_cell_index

    elements_markers = np.where(elements_markers == 2, 1,
                    np.where(elements_markers == 3, 2, elements_markers))

    num_cells = domain.topology.index_map(domain.topology.dim).size_local
    new_cell_markers = mesh.meshtags(domain, ddim, np.arange(num_cells, dtype=np.int32), elements_markers[topology_to_original])

    domain.topology.create_entities(fdim)
    num_edges = domain.topology.index_map(fdim).size_local

    mmg_to_fenicsx_edges = -np.ones(len(edges), dtype=np.int32)
    edges_in_domain = original_to_geometry[edges]
    #domain.topology.create_connectivity(0, fdim)
    domain.topology.create_connectivity(fdim, 0)
    edge_to_vertex = domain.topology.connectivity(fdim, 0)
    #vertex_to_edge = domain.topology.connectivity(0, fdim)

    
    """
    for k, edge in enumerate(edges_in_domain):
        edge_candidates = vertex_to_edge.links(edge[0])
        for edge_candidate in edge_candidates:
            vertices = edge_to_vertex.links(edge_candidate)
            if all(v in vertices for v in edge):
                mmg_to_fenicsx_edges[k] = edge_candidate
                break 
    
    """
    #Creating hash map 
    edge_to_vertex = domain.topology.connectivity(fdim, 0)
    edge_map = {
        tuple(sorted(edge_to_vertex.links(e))): e
        for e in range(num_edges)            
    }

    #Creating Lookup Object
    mmg_to_fenicsx_edges = np.fromiter(
        (edge_map.get(tuple(sorted(edge)), -1) for edge in edges_in_domain),
        dtype=np.int32,
        count=len(edges_in_domain)
    )
    


    fenicsx_to_mmg_edges = -1 * np.ones(num_edges, dtype=np.int32)
    fenicsx_to_mmg_edges[mmg_to_fenicsx_edges] = np.arange(len(mmg_to_fenicsx_edges), dtype=np.int32)

    edges_markers[edges_markers == 10] = 1    
    edges_sorter = np.argsort(mmg_to_fenicsx_edges)
    sorted_edges_ids = mmg_to_fenicsx_edges[edges_sorter]
    sorted_markers_ids = edges_markers[edges_sorter]
    new_facet_markers = mesh.meshtags(domain, fdim, sorted_edges_ids, sorted_markers_ids)

    return new_cell_markers , new_facet_markers

def prepare_edge_elements(domain, facet_markers):
    fdim=domain.topology.dim -1
    domain.topology.create_connectivity(fdim, 0)

    conn = domain.topology.connectivity(fdim, 0)
    boundary_elements= []
    values= facet_markers.values
    indices= facet_markers.indices

    for i in range(len(indices)):
        if values[i]==1 or values[i]==0:
            continue
        else:
            element_vertices = conn.links(indices[i])
            element_vertices = element_vertices + 1
            boundary_elements.append(element_vertices)

    boundary_elements = np.array(boundary_elements, dtype=np.int32)

    return boundary_elements  

def mmg_implicit_meshing_3d(u,simulation_parameters, facet_markers):
    domain = u.function_space.mesh
    ddim = domain.topology.dim
    connectivity = domain.topology.connectivity(ddim, 0).array + 1
    geometry = domain.geometry.x[:, 0:ddim].flatten()
    v_dof_map = vertex_to_dof_map(domain, u.function_space)
    values = u.x.array[v_dof_map]

    if simulation_parameters.BOX_COORDS!=None:
        box_coords=simulation_parameters.BOX_COORDS
        point_0=[box_coords[0],box_coords[1],box_coords[2]]
        point_1=[box_coords[3],box_coords[4],box_coords[5]]
        ridges=prepare_ridges(domain,point_0,point_1) 
        num_ridges=len(ridges)//2
    else:
        ridges = np.array([], dtype=np.int32)
        num_ridges=0

    boundary_facets=prepare_edge_elements(domain,facet_markers)
    num_boundary_facets=len(boundary_facets)

    #Defining the mesh-parameters
    hmin = simulation_parameters.MIN_ELEM_SIZE
    hmax = simulation_parameters.MAX_ELEM_SIZE
    hgrad=simulation_parameters.HGRAD
    hausd=simulation_parameters.HAUSD
    rmc=simulation_parameters.RMC
    angle=0
    verbose = 10 if getattr(simulation_parameters, "VERBOSE", 0) >= 1 else -1


    # State the correct path to the mmg wrapper
    lib_name = 'mmg/libmmg3d_interface.so'
    lib_path = os.path.abspath(lib_name)
    if not os.path.exists(lib_path):
        raise FileNotFoundError(
            f"Missing Mmg wrapper library: {lib_path}. "
            "Build it with 'cd mmg && make' before running Mmg remeshing."
        )
    mmg_lib = ctypes.CDLL(lib_path)

    # Define the c function signature
    mmg_lib.mmg3d_process.restype = ctypes.c_int         # return type (error code)
    mmg_lib.mmg3d_process.argtypes = [
        ctypes.c_int,                                    # number of nodes
        ctypes.POINTER(ctypes.c_double),                 # nodes array
        ctypes.c_int,                                    # number of elements
        ctypes.POINTER(ctypes.c_int),                    # elements array
        ctypes.c_int,                                    # number of boundary facets
        ctypes.POINTER(ctypes.c_int),                    # boundary facets
        ctypes.POINTER(ctypes.c_double),                 # level set values
        ctypes.POINTER(ctypes.c_int),                    # new number of nodes
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), # new nodes
        ctypes.POINTER(ctypes.c_int),                    # new number of edges
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),    # new facets
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),    # new facet references
        ctypes.POINTER(ctypes.c_int),                    # new number of elements
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),    # new elements
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),    # new element references
        ctypes.c_double,                                 # rmc
        ctypes.c_int,                                    # num ridges
        ctypes.POINTER(ctypes.c_int),                    # ridges
        ctypes.c_double,                                 # hmin
        ctypes.c_double,                                 # hmax
        ctypes.c_double,                                 # hgrad
        ctypes.c_double,                                 # hausd
        ctypes.c_int,                                    # angle
        ctypes.c_int                                     # verbose
    ]
    # c function to free the memory allocated by mmg
    mmg_lib.free_mmg_arrays.restype = None
    mmg_lib.free_mmg_arrays.argtypes = [
        ctypes.POINTER(ctypes.c_double), # vertices
        ctypes.POINTER(ctypes.c_int),    # edges
        ctypes.POINTER(ctypes.c_int),    # edge_references
        ctypes.POINTER(ctypes.c_int),    # triangles
        ctypes.POINTER(ctypes.c_int)     # triangle_references
    ]

    c_new_num_vertices = ctypes.c_int()
    c_new_vertices = ctypes.POINTER(ctypes.c_double)()
    c_new_num_facets = ctypes.c_int()
    c_new_facets = ctypes.POINTER(ctypes.c_int)()
    c_new_facet_references = ctypes.POINTER(ctypes.c_int)()
    c_new_num_elements = ctypes.c_int()
    c_new_elements = ctypes.POINTER(ctypes.c_int)()
    c_new_element_references = ctypes.POINTER(ctypes.c_int)()


    result = mmg_lib.mmg3d_process(
        ctypes.c_int(len(geometry)//3),
        geometry.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(len(connectivity)//4),
        connectivity.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(num_boundary_facets),
        boundary_facets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(c_new_num_vertices),
        ctypes.byref(c_new_vertices),
        ctypes.byref(c_new_num_facets),
        ctypes.byref(c_new_facets),
        ctypes.byref(c_new_facet_references),
        ctypes.byref(c_new_num_elements),
        ctypes.byref(c_new_elements),
        ctypes.byref(c_new_element_references),
        ctypes.c_double(rmc),
        ctypes.c_int(num_ridges),
        ridges.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_double(hmin),
        ctypes.c_double(hmax),
        ctypes.c_double(hgrad),
        ctypes.c_double(hausd),
        ctypes.c_int(angle),
        ctypes.c_int(verbose)
    )

    if result != 0:
        raise ValueError("MMG2D failed with error code: " + str(result))
    
    
    
    new_vertices = np.ctypeslib.as_array(c_new_vertices, shape=(c_new_num_vertices.value * 3, ))
    new_vertices = new_vertices.reshape((c_new_num_vertices.value, 3))

    new_facets = np.ctypeslib.as_array(c_new_facets, shape=(c_new_num_facets.value * 3,))
    new_facets = new_facets.reshape((c_new_num_facets.value, 3)) - 1
    new_facet_references = np.ctypeslib.as_array(c_new_facet_references, shape=(c_new_num_facets.value,))

    new_elements = np.ctypeslib.as_array(c_new_elements, shape=(c_new_num_elements.value * 4,))
    new_elements = new_elements.reshape((c_new_num_elements.value, 4)) - 1
    new_element_references = np.ctypeslib.as_array(c_new_element_references, shape=(c_new_num_elements.value,))
    
    domain = u.function_space.mesh
    ufl_domain = ufl.Mesh(basix.ufl.element('Lagrange', domain.topology.cell_name(), 1, shape=(domain.topology.dim, )))
    new_domain = mesh.create_mesh(domain.comm, new_elements, ufl_domain, new_vertices)


    new_cell_markers, new_facet_markers = mesh_step_follow_up(new_domain, new_element_references, new_facets, new_facet_references)

    # Now, free the memory from c
    mmg_lib.free_mmg_arrays(
        c_new_vertices,
        c_new_facets,
        c_new_facet_references,
        c_new_elements,
        c_new_element_references
    )

    
    return new_domain, new_cell_markers, new_facet_markers

def move_domain(system,
                sim_data,
                remeshing_method: str = None,
                levelSet_method: str = None,
                reporter = None,
                target_area = None,
                sanitize_interface = True,
                redistribute_interface = False,
                adaptive_redistribute: bool = False,
                adaptive_redistribute_beta: float = 2.0,
                interface_filter_alpha: float = 0.0,
                interface_filter_iterations: int = 0,
                spline_regularize_interface: bool = False,
                spline_regularize_smoothing: float = 0.0):
    """
    Move the domain according to the heat fluxes using level set.
    Args:
        system: The coupled system to be solved.
        mat_params: Material parameters.
        sim_params: Simulation parameters.
        method: Choose your prefered method for remeshing.
        reporter: Progress Reporter.
        mapping: Marker-mapping. 
    Returns:
        domain: The new domain.
        cell_markers: The new cell markers.
        facet_markers: The new facet markers.
    """
    sim_params = sim_data.simulation_parameters
    mat_params = sim_data.material_parameters
    interpolation_data = sim_data.interpolation_data
    mapping = sim_data.mapping_parameters

    domain = system.domain
    facet_markers = system.facet_markers
    cell_markers = system.cell_markers
    
    
    if facet_markers.find(1).size == 0:
        return domain, cell_markers, facet_markers
    

    if redistribute_interface:
        if reporter:
            reporter.phase_start("Geom-Update")
        points_Int = _advect_interface_polygons_normal_only(
            system,
            mat_params,
            sim_params,
            redistribute_interface=True,
            adaptive_redistribute=adaptive_redistribute,
            adaptive_beta=adaptive_redistribute_beta,
            interface_filter_alpha=interface_filter_alpha,
            interface_filter_iterations=interface_filter_iterations,
            spline_regularize=spline_regularize_interface,
            spline_smoothing=spline_regularize_smoothing,
        )
        if target_area is not None and len(points_Int) > 0:
            # Mass correction method:
            #   "shift" (default) — FreeLIFE-style uniform normal offset that
            #     preserves the interface shape (equivalent to a constant
            #     level-set shift phi -> phi + delta).
            #   "scale"           — centroid-based isotropic rescaling (kept
            #     as a fallback for comparison; deforms the shape).
            method = os.environ.get("DONAT_AREA_CORR_METHOD", "shift").lower()
            for i, poly in enumerate(points_Int):
                current_area = poly_area(poly)
                if current_area > 0:
                    if method == "scale":
                        centroid = np.mean(poly, axis=0)
                        scale = np.sqrt(target_area / current_area)
                        points_Int[i] = centroid + scale * (poly - centroid)
                    else:
                        points_Int[i] = _polygon_area_normal_offset(
                            poly, target_area
                        )
        label_point = _domain_label_point(domain, cell_markers)
        domain, cell_markers, facet_markers = create_gmsh_structures(
            points_Int,
            label_point,
            sim_params.BOX_COORDS,
            sim_params.MIN_ELEM_SIZE,
            sim_params.MAX_ELEM_SIZE,
        )
        if reporter:
            reporter.advance()
            reporter.phase_done("Geom-Update")
    else:
        if reporter:
            reporter.phase_start("Level-Set")

        # If the input didnt provide one of the necessary variables for interpolation -> Dont use interpolation
        if ((interpolation_data is None) or 
            (interpolation_data.RECOMPUTE_LEVELSET_INTERVALL is None) or
            (interpolation_data.STEP is None) or
            (interpolation_data.SYSTEM_OLD is None) or
            (interpolation_data.PHI_OLD is None)):
            step = 0
            recompute_interval = 1
        else:
            recompute_interval = interpolation_data.RECOMPUTE_LEVELSET_INTERVALL
            step = interpolation_data.STEP

        if step % recompute_interval == 0:
            LevelSetSolver = LevelSet(system, degree=1)
            phih = LevelSetSolver.solve(sim_params, mat_params, levelSet_method)
        else:
            LevelSetSolver = LevelSet(system, degree=1)
            phih = LevelSetSolver.solve_interpolation(
                sim_params,
                mat_params,
                interpolation_data.SYSTEM_OLD,
                interpolation_data.PHI_OLD
            )

        if interpolation_data:
            interpolation_data.PHI_OLD = phih
            interpolation_data.SYSTEM_OLD = system

        if reporter:
            reporter.advance()
            reporter.phase_done("Level-Set")
        
        if reporter:
            reporter.phase_start("Remeshing")
        
        if remeshing_method == "Mmg":
            domain, cell_markers, facet_markers = Remeshing_mmg(system, phih, sim_params, reporter, mapping)
        elif (remeshing_method == "Default")  or (remeshing_method is None):
            domain, cell_markers, facet_markers = Remeshing_Default(
                system,
                phih,
                sim_params,
                target_area=target_area,
                sanitize_interface=sanitize_interface,
                redistribute_interface=False
            )
        else:
            raise ValueError(f"Unknown Remeshing-Method: '{remeshing_method}'. Allowed: Mmg || Default ")

    facet_markers=assign_facet_markers(domain, cell_markers, facet_markers, sim_params.BOX_COORDS, None) #Old method
    #facet_markers=assign_facet_markers_2d(domain, facet_markers, cell_markers, mapping) #New method
    #facet_markers = assign_facet_marker_3d(domain, cell_markers, facet_markers)

    if reporter and not redistribute_interface:
        reporter.advance()
        reporter.phase_done("Remeshing")

    
    return domain, cell_markers, facet_markers
    
def Remeshing_mmg(system,
                  phih,
                  sim_params,
                  reporter=None,
                  mapping=None):
    
    domain = system.domain
    facet_markers = system.facet_markers
    cell_markers = system.cell_markers
    ddim = domain.topology.dim
    if reporter:
        reporter.phase_start("Remeshing")
        if (sim_params.VERBOSE>=1) and (not sim_params.LOGGING):
            with reporter.pause():
                if ddim == 3:
                    domain, cell_markers, facet_markers = mmg_implicit_meshing_3d(phih, sim_params, facet_markers)
                elif ddim == 2:
                    domain, cell_markers, facet_markers = mmg_implicit_meshing_2d(phih, sim_params, facet_markers)
        else:
            if ddim == 3:
                    domain, cell_markers, facet_markers = mmg_implicit_meshing_3d(phih, sim_params, facet_markers)
            elif ddim == 2:
                domain, cell_markers, facet_markers = mmg_implicit_meshing_2d(phih, sim_params, facet_markers)
    else:
        if ddim == 3:
                    domain, cell_markers, facet_markers = mmg_implicit_meshing_3d(phih, sim_params, facet_markers)
        elif ddim == 2:
            domain, cell_markers, facet_markers = mmg_implicit_meshing_2d(phih, sim_params, facet_markers)

    
        
    
    return domain, cell_markers, facet_markers

def assign_facet_markers(domain, cell_markers, facet_markers,box_bounds=None,mapping_=None):
    
    tdim: int = domain.topology.dim        
    fdim: int = tdim - 1
    DEFAULT_MAPPING_2D = np.array([(1, [2,4,6,8]),
                                 (2, [3,5,7,9])], 
                                 dtype=object)      
    DEFAULT_MAPPING_3D = np.array([(1, [2,4,6,8,10,12]),
                                   (2, [3,5,7,9,11,13])],
                                    dtype=object)        

    DEFAULT_MAPPING_NO_SIDES = np.array([(1, [2]),
                                        (2, [3])], 
                                        dtype=object)
    
    distinguish_sides = True

    # Case 1: No uniform box boundary provided -> sides cannot be distinguished;
    #         fall back to material-only mapping (one code per material).
    if(box_bounds is None):
        mapping= DEFAULT_MAPPING_NO_SIDES
        distinguish_sides=False
    if distinguish_sides:
        side_facets = facet_side_array(domain, box_bounds)
        # Case 2: We have uniformly mesh borders (square or box), but no mapping provided -> use default mapping for according dimension
        if mapping_ is None:
            if tdim == 2:
                mapping = DEFAULT_MAPPING_2D
            else:
                mapping = DEFAULT_MAPPING_3D
        # Case 3: Uniform box boundary and explicit mapping provided -> use the override.
        else:
            mapping = mapping_

    domain.topology.create_connectivity(fdim, tdim)   
    facet_to_cell = domain.topology.connectivity(fdim, tdim)
    
    cell_vals = cell_markers.values if hasattr(cell_markers, "values") else cell_markers
    facet_indices = facet_markers.indices
    facet_vals    = facet_markers.values

    cells_by_material= []
    number_of_mats=len(mapping)
    for i in range(number_of_mats):
        _set= set(np.where(cell_vals == mapping[i][0])[0])
        cells_by_material.append(_set)

    new_facet_vals = np.full_like(facet_vals, 1, dtype=np.int32)
    
    for j, facet in enumerate(facet_indices):
        cells = facet_to_cell.links(facet)
        

        # Randfacette -> genau 1 Nachbarzelle
        if len(cells) != 1:
            continue
        cell = cells[0]

        if distinguish_sides:
            side = side_facets[facet]
        else:
            side = 0
        
        found = False
        for k in range(number_of_mats):
            if cell in cells_by_material[k]:
                new_facet_vals[j] = mapping[k][1][side]
                found = True
                break
        
        if not found:
            print(f"Warning: Facet {facet} has unknown neighbor-cell: {cell}")
    
    #print(new_facet_vals)
    #print(np.count_nonzero(new_facet_vals==1))
    return mesh.meshtags(domain, fdim, facet_indices, new_facet_vals)

def facet_side_array(domain, box_coords, atol=1e-10):
    """
    Returns an array 'side_of_facet' of length = number of local facets.
    Each boundary facet receives its corresponding side label 
    (2D: 0..3, 3D: 0..5). 
    Non-boundary facets are assigned -1.
    """
    tdim = domain.topology.dim
    fdim = tdim - 1

    # Define side markers for an axis-aligned rectangular (2D) or box (3D) domain
    if tdim == 2:
        x0 = box_coords[0]
        y0 = box_coords[1]
        x1 = box_coords[2]
        y1 = box_coords[3]
        markers = [
            lambda x: np.isclose(x[0], x0, atol=atol),  # 0: x = x0 (left)
            lambda x: np.isclose(x[1], y1, atol=atol),  # 1: y = y1 (top)
            lambda x: np.isclose(x[0], x1, atol=atol),  # 2: x = x1 (right)
            lambda x: np.isclose(x[1], y0, atol=atol),  # 3: y = y0 (bottom)
        ]
    elif tdim == 3:
        x0 = box_coords[0]
        y0 = box_coords[1]
        z0 = box_coords[2]
        x1 = box_coords[3]
        y1 = box_coords[4]
        z1 = box_coords[5]
        markers = [
            lambda x: np.isclose(x[2], z1, atol=atol),  # 0: z+ (top)
            lambda x: np.isclose(x[2], z0, atol=atol),  # 1: z- (bottom)
            lambda x: np.isclose(x[0], x0, atol=atol),  # 2: x- (left)
            lambda x: np.isclose(x[0], x1, atol=atol),  # 3: x+ (right)
            lambda x: np.isclose(x[1], y0, atol=atol),  # 4: y- (front)
            lambda x: np.isclose(x[1], y1, atol=atol),  # 5: y+ (back)
        ]
    else:
        raise NotImplementedError("Only 2D and 3D domains are supported.")

    # Length = number of local facets on the current process
    index_map = domain.topology.index_map(fdim)
    n_facets_local = index_map.size_local
    side_of_facet = np.full(n_facets_local, -1, dtype=np.int32)

    # Assign side labels to all boundary facets
    for side_id, marker in enumerate(markers):
        # Find local facet indices lying on the given side of the box
        facets = locate_entities_boundary(domain, fdim, marker)
        side_of_facet[facets] = side_id

    return side_of_facet

def create_sorted_polygon(domain,points):
    topology = domain.topology
    domain.topology.create_connectivity(0,1)   
    domain.topology.create_connectivity(1,0)   
    vertex_to_edge = topology.connectivity(0, 1)
    edge_to_vertex = topology.connectivity(1, 0)
    #We need a mapping from the value of a point to his index in the points-array
    point_to_index = {value: idx for idx, value in enumerate(points)}
    #For every point we search the neighboring points in the polygon
    neighbors=[]
    for point in points:
        neighbors_per_point=[]
        edges=vertex_to_edge.links(point)
        for edge in edges:
            vertices=edge_to_vertex.links(edge)
            for vertex in vertices:
                if (vertex!=point) and (vertex in points):
                    neighbors_per_point.append(vertex)
        neighbors.append(neighbors_per_point)
    neighbors=np.array(neighbors)
    visited=np.full(len(points),False)
    polygon=[]
    polygon.append(points[0])
    visited[0]=True
    #We run from point to point
    for i in range(1,len(points)):
        local_neighbors=neighbors[point_to_index[polygon[-1]]]
        for neighbor in local_neighbors:
            if visited[point_to_index[neighbor]]==False:
                polygon.append(neighbor)
                visited[point_to_index[neighbor]]=True
                break
    #We want the polygon to be sorted clockwise
    geometry = domain.geometry.x[:, 0:2]
    p0 = geometry[polygon[0]]
    p1 = geometry[polygon[1]]
    p2 = geometry[polygon[2]]
    signed_area= ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]))
    if signed_area>0:
        polygon = polygon[::-1]
    return polygon

def check_for_clockwise_orientation(coords, eps=None):
    P = np.asarray(coords, dtype=float)
    if len(P) >= 2 and np.allclose(P[0], P[-1]):
        P = P[:-1]  
    x, y = P[:, 0], P[:, 1]
    A2 = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))  # = 2*A
    if eps is None:
        scale = np.ptp(P.max(axis=0) - P.min(axis=0))
        eps = 1e-12 * max(1.0, scale)
    if A2 > eps:
        return False   # counter-clockwise
    elif A2 < -eps:
        return True   # clockwise
    else:
        return "degenerate/unclear"

def assign_facet_markers_2d(domain, facet_markers, cell_markers, mapping):
    cell_vals = cell_markers.values if hasattr(cell_markers, "values") else cell_markers

    tdim: int = domain.topology.dim        
    fdim: int = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)   
    facet_to_cell = domain.topology.connectivity(fdim, tdim)
    domain.topology.create_connectivity(fdim, fdim-1)   
    facet_to_vertex = domain.topology.connectivity(fdim, fdim-1)
    domain.topology.create_connectivity(fdim-1,fdim)   
    vertex_to_facets = domain.topology.connectivity(fdim-1, fdim)
    coordinates = domain.geometry.x[:, 0:2]
    facet_indices = facet_markers.indices
    facet_index_pos = {f: i for i, f in enumerate(facet_indices)}

    # Get all boundary facets
    boundary_facets = dolfinx.mesh.exterior_facet_indices(domain.topology)
    
    # Find all boundary vertices
    boundary_vertices = set()
    for i in range(len(boundary_facets)):
        vertices = facet_to_vertex.links(boundary_facets[i])
        boundary_vertices.add(vertices[0])
        boundary_vertices.add(vertices[1])
    boundary_vertices = list(boundary_vertices)

    # Sort all boundary vertices
    sorted_boundary_indices = create_sorted_polygon(domain,boundary_vertices)
    sorted_boundary_coordinates = coordinates[sorted_boundary_indices]
    

    # Ensure clockwise orientation of the boundary vertex loop
    if check_for_clockwise_orientation(sorted_boundary_coordinates)==False:
        sorted_boundary_indices = sorted_boundary_indices[::-1]
        sorted_boundary_coordinates = sorted_boundary_coordinates[::-1]


    # After remeshing, the transition points may no longer coincide with boundary vertices.
    # -> Snap each transition point to the closest boundary vertex.
    Transition_point_indices = find_nearest_points(mapping.TransitionPoints,sorted_boundary_coordinates)
    
    # Start iterating at the first transition point
    start_idx = Transition_point_indices[0]
    marker_array = mapping.Markers[0]
    marker_idx = 0
    idx = start_idx


    facet_marker = np.full_like(facet_indices, 1)
    while(True):
        # To iterate over the boundary facets, we iterate over the boundary vertices
        # and find the facet which is connecting the current vertex and the next vertex
        idx_plus = (idx +1) % len(sorted_boundary_indices) 
        facets_1 = vertex_to_facets.links(sorted_boundary_indices[idx])
        facets_2 = vertex_to_facets.links(sorted_boundary_indices[idx_plus])
        common = list(set(facets_1) & set(facets_2))
        if len(common)==1:
            facet = common[0]
        else:
            raise ValueError("Error while assigning facet-marker")
        
        # Find the corresponding cell to the current facet
        cells = facet_to_cell.links(facet)
        # Make sure it is attached to exactly one cell -> otherwise it is not a boundary facet.
        if len(cells) != 1:
            raise ValueError("Error while assigning facet-marker")
        
        # Assign the corresponding marker to the facet 
        pos = facet_index_pos.get(facet)
        if cell_vals[cells[0]]==1:
            facet_marker[pos]=marker_array[0]
        else:
            facet_marker[pos]=marker_array[1]
        
        # If we reached a transition point -> switch the markers 
        if(marker_idx<len(mapping.Markers)-1):
            if(idx_plus==Transition_point_indices[marker_idx+1]):
                marker_idx += 1
                marker_array = mapping.Markers[marker_idx]

        # If we iterated all boundary vertices once -> stop iterating and return
        if(idx_plus==start_idx):
            break

        idx = (idx +1) % len(sorted_boundary_indices)

    return mesh.meshtags(domain, fdim, facet_indices, facet_marker)

def find_nearest_points(points: np.ndarray, candidates: np.ndarray):
    diff = points[:, np.newaxis, :] - candidates[np.newaxis, :, :]  # (N, M, d)
    dist_sq = np.sum(diff**2, axis=-1)  # (N, M)    
    indices = np.argmin(dist_sq, axis=1)  # (N,)
    return indices

def assign_facet_marker_3d(domain, cell_markers, facet_markers):
    facet_indices = facet_markers.indices
    facet_index_pos = {f: i for i, f in enumerate(facet_indices)}
    time_1 = time.perf_counter()
    facet_neighbors = build_boundary_facet_neighbors_3d(domain)
    time_2 = time.perf_counter()
    print(f"Time for building neighbor dict: {time_2-time_1}")
    boundary_points = np.array([[[0.0,0.0,1.0],[1.0,1.0,1.0]], 
                               [[1.0,0.0,0.0],[0.0,1.0,0.0]],
                               [[1.0,1.0,0.0],[0.0,1.0,1.0]],
                               [[0.0,0.0,0.0],[1.0,0.0,1.0]],
                               [[1.0,0.0,0.0],[1.0,1.0,1.0]],
                               [[0.0,1.0,0.0],[0.0,0.0,1.0]],
                               ])
    markers = np.array([[2,3],[4,5],[12,13],[10,11],[8,9],[6,7]])

    visited = np.full_like(facet_indices, False)
    new_facet_vals = np.full_like(facet_indices, 1)
    number_visited = 0

    tdim: int = domain.topology.dim        
    fdim: int = tdim - 1
    sys.setrecursionlimit(domain.topology.index_map(fdim).size_local) #For large domains the default recursion depth is not enough
    domain.topology.create_connectivity(0, fdim)
    vertex_to_facet = domain.topology.connectivity(0, fdim)
    domain.topology.create_connectivity(fdim, tdim)   
    facet_to_cell = domain.topology.connectivity(fdim, tdim)
    domain.topology.create_connectivity(fdim, 0)
    facet_to_vertex = domain.topology.connectivity(fdim, 0)  
    coordinates = domain.geometry.x
    cell_vals = cell_markers.values if hasattr(cell_markers, "values") else cell_markers

    def is_facet_on_ridge(facet_idx):
        vertices = coordinates[facet_to_vertex.links(facet_idx)]
        points_on_ridge = 0

        for area_idx in range(len(boundary_points)):
            ridge_points = np.asarray(boundary_points[area_idx])
            for i, point in enumerate(vertices):
                equal = 0
                for j in range(2):
                    equal += np.sum(np.isclose(point, ridge_points[j], atol=1e-8, rtol=0.0)) 
                    if equal >= 3:
                        points_on_ridge+=1
                
                if points_on_ridge >= 2:
                    return True
                
        return False

    def is_facet_on_area(facet_idx, area_idx):
        tdim: int = domain.topology.dim        
        fdim: int = tdim - 1
        coordinates = domain.geometry.x
        domain.topology.create_connectivity(fdim, 0)
        facet_to_vertex = domain.topology.connectivity(fdim, 0)   
        vertices = coordinates[facet_to_vertex.links(facet_idx)]

        
        min_x = min(boundary_points[area_idx][0][0],boundary_points[area_idx][1][0])
        max_x = max(boundary_points[area_idx][0][0],boundary_points[area_idx][1][0])
        min_y = min(boundary_points[area_idx][0][1],boundary_points[area_idx][1][1])
        max_y = max(boundary_points[area_idx][0][1],boundary_points[area_idx][1][1])
        min_z = min(boundary_points[area_idx][0][2],boundary_points[area_idx][1][2])
        max_z = max(boundary_points[area_idx][0][2],boundary_points[area_idx][1][2])

        eps = 1e-5 

        for v in vertices:
            if not (min_x - eps <= v[0] <= max_x + eps
                    and min_y - eps <= v[1] <= max_y + eps
                    and min_z - eps <= v[2] <= max_z + eps):
                return False

            
        return True
    
    def set_facet_marker(facet_idx, marker_idx):
        pos = facet_index_pos.get(facet_idx)
        visited[pos] = True
        nonlocal number_visited 
        number_visited+=1
        cells = facet_to_cell.links(facet_idx)
        # Randfacette -> genau 1 Nachbarzelle
        if len(cells) != 1:
            return
        
        if cell_vals[cells[0]]==1:
            new_facet_vals[pos]=markers[marker_idx][0]
        else:
            new_facet_vals[pos]=markers[marker_idx][1]
    
    def set_facet_markers_recursive(facet_idx, marker_idx):
        pos = facet_index_pos.get(facet_idx)
        if new_facet_vals[pos]!=1 or visited[pos]:
            return


        set_facet_marker(facet_idx, marker_idx)
        
        neighbours = facet_neighbors[facet_idx]
        for neighbour in neighbours:
            set_facet_markers_recursive(neighbour, marker_idx)
    
    time_1 = time.perf_counter()
    for facet_idx in facet_indices:
        if is_facet_on_ridge(facet_idx):
            for i in range(len(markers)):
                if is_facet_on_area(facet_idx,i):
                    set_facet_marker(facet_idx, i)
    
    
    
    time_2 = time.perf_counter()
    print(f"Time for finding ridges: {time_2-time_1}")
    time_1 = time.perf_counter()
    for facet_idx in facet_indices:
        pos = facet_index_pos.get(facet_idx)
        if new_facet_vals[pos]!=1:
            neighbours = facet_neighbors[facet_idx]
            marker_idx = np.argwhere(markers == new_facet_vals[pos])[0][0]
            for neighbour in neighbours:
                set_facet_markers_recursive(neighbour, marker_idx)
    time_2 = time.perf_counter()
    print(f"Time for recursion: {time_2-time_1}")
    return mesh.meshtags(domain, fdim, facet_indices, new_facet_vals)

def build_boundary_facet_neighbors_3d(domain) -> Dict[int, Set[int]]:
    # Builds a dict containig every neighbor facet for every boundary facet (3D)
    tdim = domain.topology.dim
    assert tdim == 3
    fdim = tdim - 1  

    domain.topology.create_connectivity(fdim, 0)
    domain.topology.create_connectivity(0, fdim)
    domain.topology.create_connectivity(fdim, tdim)


    facet_to_vertex = domain.topology.connectivity(fdim, 0)
    vertex_to_facet = domain.topology.connectivity(0, fdim)

    boundary_facets = mesh.exterior_facet_indices(domain.topology)
    boundary_facets = np.array(boundary_facets, dtype=np.int32)

    num_facets = domain.topology.index_map(fdim).size_local
    is_boundary_facet = np.zeros(num_facets, dtype=bool)
    is_boundary_facet[boundary_facets] = True

    neighbours: Dict[int, Set[int]] = {int(f): set() for f in boundary_facets}

    for f in boundary_facets:
        f = int(f)
        f_verts = facet_to_vertex.links(f)
        f_vert_set = set(f_verts)

        candidate_facets: Set[int] = set()
        for v in f_verts:
            for g in vertex_to_facet.links(v):
                if is_boundary_facet[g]:
                    candidate_facets.add(int(g))

        candidate_facets.discard(f)

        real_neighbors: Set[int] = set()
        for g in candidate_facets:
            g_verts = facet_to_vertex.links(g)
            if len(f_vert_set & set(g_verts)) >= 2:
                real_neighbors.add(g)

        neighbours[f] = np.array(sorted(real_neighbors), dtype=np.int32)

    return neighbours

def remove_untagged_entities(model, dim: int = 3) -> None:
    phys_groups = model.getPhysicalGroups()

    tagged_entities = set()
    for d, phys_tag in phys_groups:
        if d == dim:
            ents = model.getEntitiesForPhysicalGroup(dim, phys_tag)
            tagged_entities.update(ents)

    if not tagged_entities:
        return

    all_entities = model.occ.getEntities(dim)

    to_remove = [(d, tag) for (d, tag) in all_entities if tag not in tagged_entities]
    
    if to_remove:
        model.occ.remove(to_remove, recursive=True)
        model.occ.synchronize()

def signed_directed_curvature_angular(polygon, normals):
    # Number of points in the polygon
    N = len(polygon)
    
    # Initialize curvature array
    curvatures = np.zeros(N)
    
    # Check if the polygon is closed
    is_closed = np.allclose(polygon[0], polygon[-1])
   
    # Loop through each point
   
    for i in range(N):
        # General case for internal points
        if i > 0 and i < N - 1:
            prev_idx = (i - 1)
            next_idx = (i + 1)
        # Boundary points
        elif is_closed:
            if i == 0:
                prev_idx = (-2)
                next_idx = (i+1)
            elif i == N - 1:
                prev_idx = (i-1)
                next_idx = (1)
        # Handle boundary points for open polygons (forward/backward differences)        
        else:
            if i == 0:  # First point
                p_next = polygon[i + 1]
                tangent = p_next - polygon[i]
                tangent /= np.linalg.norm(tangent)
                curvature = np.dot(tangent, normals[i]) / np.linalg.norm(p_next - polygon[i])
                curvatures[i] = curvature
                continue
            elif i == N - 1:  # Last point
                p_prev = polygon[i - 1]
                tangent = polygon[i] - p_prev
                tangent /= np.linalg.norm(tangent)
                curvature = np.dot(tangent, normals[i]) / np.linalg.norm(polygon[i] - p_prev)
                curvatures[i] = curvature
                continue

        p_prev = polygon[prev_idx]
        p_curr = polygon[i]
        p_next = polygon[next_idx]
        
        # Compute tangent vectors
        tangent_before = p_curr - p_prev
        tangent_after = p_next - p_curr
        
        # Normalize tangents
        tangent_before /= np.linalg.norm(tangent_before)
        tangent_after /= np.linalg.norm(tangent_after)
        
        # Compute angle
        angle = np.arccos(np.dot(tangent_before, tangent_after))

        # Compute difference between tangents for sign
        tangent_diff = tangent_after - tangent_before  

        # Calculate sign of curvature
        sign = np.sign(np.dot(tangent_diff, normals[i]))

        # Calculate signed curvature
        curvature = 2 * sign * angle / (np.linalg.norm(p_next - p_curr) + np.linalg.norm(p_curr - p_prev))
        curvatures[i] = curvature    
    
    return curvatures

def weighted_smooth_curvature_5point(curvatures):
    smoothed_curvatures = []
    
    for curv in curvatures:
        n = len(curv)
        smoothed = np.zeros_like(curv)
        
        is_closed = n > 2 and np.abs(curv[0] - curv[-1]) < 1e-10
        effective_n = n - 1 if is_closed else n
        
        for i in range(n):
            if is_closed and i == n-1:
                smoothed[i] = smoothed[0] 
                continue
                

            if effective_n < 5:  
                weights = [0.25, 0.5, 0.25]
                indices = [(i-1)%effective_n, i, (i+1)%effective_n]
            else:
                weights = [0.1, 0.2, 0.4, 0.2, 0.1]
                indices = [(i-2)%effective_n, (i-1)%effective_n, i, 
                          (i+1)%effective_n, (i+2)%effective_n]
            
            smoothed[i] = sum(weights[j] * curv[indices[j]] for j in range(len(weights)))
        
        smoothed_curvatures.append(smoothed)
    
    return smoothed_curvatures

def curvature_from_periodic_spline(points, s=0.0, k=3):
    """
    points: (N,2) or (N,3) numpy array, ordered along a closed curve.
            If first and last points are identical, last is removed.
    s: smoothing factor for splprep (0 for interpolation).
    k: spline degree (3 = cubic).
    Returns:
        kappa: (N,) array of curvature values at the input points (without the duplicate last point).
    """
    pts = np.asarray(points)
    if pts.shape[1] == 3:
        x, y = pts[:, 0], pts[:, 1]
    else:
        x, y = pts[:, 0], pts[:, 1]

    # Remove duplicate last point for a closed curve
    if np.allclose(pts[0], pts[-1]):
        x = x[:-1]
        y = y[:-1]

    # Fit periodic spline: [x(t), y(t)]
    # per=True enforces periodicity, k=3 is cubic, s=0 -> interpolate exactly
    tck, u = splprep([x, y], s=s, per=True, k=k)

    # First and second derivatives at the same parameter values
    dx, dy   = splev(u, tck, der=1)
    ddx, ddy = splev(u, tck, der=2)

    dx = np.asarray(dx); dy = np.asarray(dy)
    ddx = np.asarray(ddx); ddy = np.asarray(ddy)

    # Curvature formula
    num = dx * ddy - dy * ddx
    denom = (dx*dx + dy*dy)**1.5
    kappa = num / denom

    return kappa  # length N-1 if you removed the last duplicate point
