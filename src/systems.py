# Phase Transitions in Extended Gas Dynamics Copyright (C) 2025 D. Weniger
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

import ufl
import basix
import tensorops
import dolfinx.fem.petsc
import numpy as np
import moving_mesh as mm
from typing import Union
from dolfinx import fem, la, mesh
from petsc4py import PETSc


def _curve_segments_2d(poly2d: np.ndarray):
    pts = np.asarray(poly2d, dtype=np.float64)
    if len(pts) < 2:
        return pts, np.array([0.0, 1.0]), np.array([1.0])
    if np.linalg.norm(pts[0] - pts[-1]) < 1.0e-12:
        pts = pts[:-1]
    nxt = np.roll(pts, -1, axis=0)
    seg = nxt - pts
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.zeros(len(pts) + 1, dtype=np.float64)
    cum[1:] = np.cumsum(seg_len)
    total = max(cum[-1], 1.0e-14)
    return pts, cum / total, seg_len / total


def _point_to_curve_s_2d(points2d: np.ndarray, poly2d: np.ndarray):
    pts, s_nodes, seg_len = _curve_segments_2d(poly2d)
    nxt = np.roll(pts, -1, axis=0)
    out = np.empty(len(points2d), dtype=np.float64)
    for i, p in enumerate(points2d):
        best_d = np.inf
        best_s = 0.0
        for j in range(len(pts)):
            a = pts[j]
            b = nxt[j]
            ab = b - a
            den = np.dot(ab, ab)
            t = 0.0 if den < 1.0e-14 else np.clip(np.dot(p - a, ab) / den, 0.0, 1.0)
            proj = a + t * ab
            d = np.linalg.norm(p - proj)
            if d < best_d:
                best_d = d
                best_s = (s_nodes[j] + t * seg_len[j]) % 1.0
        out[i] = best_s
    return out


def _interp_trace_values(s_query: np.ndarray, s_src: np.ndarray, vals_src: np.ndarray):
    sort_idx = np.argsort(s_src)
    s_sorted = s_src[sort_idx]
    vals_sorted = vals_src[sort_idx]
    s_ext = np.concatenate([s_sorted, [s_sorted[0] + 1.0]])
    out = np.empty((len(s_query), vals_src.shape[1]), dtype=np.float64)
    for j in range(vals_src.shape[1]):
        v_ext = np.concatenate([vals_sorted[:, j], [vals_sorted[0, j]]])
        out[:, j] = np.interp(s_query, s_ext, v_ext)
    return out


def transfer_meshtags_to_submesh(
    mesh: dolfinx.mesh.Mesh,
    entity_tag: dolfinx.mesh.MeshTags,
    submesh: dolfinx.mesh.Mesh,
    vertex_map: Union[dolfinx.mesh.EntityMap, np.ndarray], #np.ndarray[np.int32],
    cell_map: Union[dolfinx.mesh.EntityMap, np.ndarray], #np.ndarray[np.int32]
)-> tuple[dolfinx.mesh.MeshTags, np.ndarray[np.int32]]:
    
    #Taken from http://jsdokken.com/FEniCS-workshop/src/multiphysics/submeshes.html
    #Transfer a meshtag from a parent mesh to a sub-mesh.

    #Args:
    #    mesh: Mesh containing the meshtags
    #    entity_tag: The meshtags object to transfer
    #    submesh: The submesh to transfer the `entity_tag` to
    #    sub_to_vertex_map: Map from each vertex in `submesh` to the corresponding
    #        vertex in the `mesh`
    #    sub_cell_to_parent: Map from each cell in the `submesh` to the corresponding
    #        entity in the `mesh`
    #Returns:
    #    The entity tag defined on the submesh, and a map from the entities in the
    #    `submesh` to the entities in the `mesh`.

    
    tdim = mesh.topology.dim
    
   
    if isinstance(cell_map, dolfinx.mesh.EntityMap):
        cell_imap_sub = submesh.topology.index_map(tdim)
        num_cells_sub = cell_imap_sub.size_local + cell_imap_sub.num_ghosts
        sub_cell_to_parent = cell_map.sub_topology_to_topology(
            np.arange(num_cells_sub, dtype=np.int32),
            inverse=False,
        )
    else:
        sub_cell_to_parent = np.asarray(cell_map, dtype=np.int32)
    
    if isinstance(vertex_map, dolfinx.mesh.EntityMap):
        v_imap_sub = submesh.topology.index_map(0)
        num_vertices_sub = v_imap_sub.size_local + v_imap_sub.num_ghosts
        sub_vertex_to_parent = vertex_map.sub_topology_to_topology(
            np.arange(num_vertices_sub, dtype=np.int32),
            inverse=False,
        )
    else:
        sub_vertex_to_parent = np.asarray(vertex_map, dtype=np.int32)

    cell_imap = mesh.topology.index_map(tdim)
    num_cells = cell_imap.size_local + cell_imap.num_ghosts
    mesh_to_submesh = np.full(num_cells, -1, dtype=np.int32)
    mesh_to_submesh[sub_cell_to_parent] = np.arange(
        len(sub_cell_to_parent), dtype=np.int32
    )

    submesh.topology.create_connectivity(entity_tag.dim, 0)

    num_child_entities = (
        submesh.topology.index_map(entity_tag.dim).size_local
        + submesh.topology.index_map(entity_tag.dim).num_ghosts
    )
    submesh.topology.create_connectivity(submesh.topology.dim, entity_tag.dim)
    submesh.topology.create_connectivity(entity_tag.dim, submesh.topology.dim)
    submesh.topology.create_connectivity(submesh.topology.dim, entity_tag.dim)
    c_c_to_e = submesh.topology.connectivity(submesh.topology.dim, entity_tag.dim)
    c_e_to_v = submesh.topology.connectivity(entity_tag.dim, 0)

    child_markers = np.full(num_child_entities, 0, dtype=np.int32)

    mesh.topology.create_connectivity(entity_tag.dim, 0)
    mesh.topology.create_connectivity(entity_tag.dim, mesh.topology.dim)
    p_f_to_v = mesh.topology.connectivity(entity_tag.dim, 0)
    p_f_to_c = mesh.topology.connectivity(entity_tag.dim, mesh.topology.dim)
    sub_to_parent_entity_map = np.full(num_child_entities, -1, dtype=np.int32)
    for facet, value in zip(entity_tag.indices, entity_tag.values):
        facet_found = False
        for cell in p_f_to_c.links(facet):
            if facet_found:
                break
            if (child_cell := mesh_to_submesh[cell]) != -1:
                for child_facet in c_c_to_e.links(child_cell):
                    child_vertices = c_e_to_v.links(child_facet)
                    child_vertices_as_parent = sub_vertex_to_parent[child_vertices]
                    is_facet = np.isin(
                        child_vertices_as_parent, p_f_to_v.links(facet)
                    ).all()
                    if is_facet:
                        child_markers[child_facet] = value
                        facet_found = True
                        sub_to_parent_entity_map[child_facet] = facet
    tags = dolfinx.mesh.meshtags(
        submesh,
        entity_tag.dim,
        np.arange(num_child_entities, dtype=np.int32),
        child_markers,
    )
    tags.name = entity_tag.name
    return tags, sub_to_parent_entity_map

def custom_interior_measure(domain: mesh.Mesh,
                            facet_markers: mesh.MeshTags,
                            cell_markers: mesh.MeshTags,
                            id: int):
    """
    Create a custom measure for the interior facets. This is necessary to
    ensure consistent normal directions across the interface. The convention is
    always from gas to solid, from 1 to 2.

    Args:
        domain: The mesh on which the measure is defined.
        facet_markers: The facet markers of the mesh.
        cell_markers: The cell markers of the mesh.
        id: The ID of the marked interior facets.

    Returns:
        A custom measure for the interior facets.
    """
    # We need a consistent treatment of the interface orientation. For this
    # reason, we create a custom measure for the interface such that the
    # direction of the normal is from gas to solid, the ("+")-part is the gas
    # side, the ("-")-part is the solid side.
    # See also https://github.com/jorgensd/dolfinx-tutorial/issues/158
    
    facets_to_integrate = facet_markers.find(id)
    fdim = domain.topology.dim - 1
    ddim = domain.topology.dim
    domain.topology.create_connectivity(fdim, ddim)
    domain.topology.create_connectivity(ddim, fdim)
    f_to_c = domain.topology.connectivity(fdim, ddim)
    c_to_f = domain.topology.connectivity(ddim, fdim)
    facet_map = domain.topology.index_map(fdim)
    integration_entities = []
    for i, facet in enumerate(facets_to_integrate):
        if facet >= facet_map.size_local:
            continue
        # Find cells connected to facet
        cells = f_to_c.links(facet)
        # Get value of cell
        marked_cells = cell_markers.values[cells]
        correct_cell_1 = np.flatnonzero(marked_cells == 1)
        correct_cell_2 = np.flatnonzero(marked_cells == 2)
        # Get local index of facet
        local_facets_1 = c_to_f.links(cells[correct_cell_1[0]])
        local_facets_2 = c_to_f.links(cells[correct_cell_2[0]])
        local_index_1 = np.flatnonzero(local_facets_1 == facet)
        local_index_2 = np.flatnonzero(local_facets_2 == facet)
        integration_entities.append(cells[correct_cell_1[0]])
        integration_entities.append(local_index_1[0])
        integration_entities.append(cells[correct_cell_2[0]])
        integration_entities.append(local_index_2[0])

    # Create custom integration measure for the one-sided integrals
    # Positive direction is from 1 to 2
    dS = ufl.Measure("interior_facet",
                     domain=domain,
                     subdomain_data=[(1, np.asarray(integration_entities,
                                                    dtype=np.int32))])
    return dS

def MixedHeatDimLess(T, Theta, q, s, T_prev, sim_params, mat_params,
              dx, ds, ID, bcs, n, U, facet_markers, domain,
              stabilisation = None):
    
    dt = fem.Constant(domain, PETSc.ScalarType(sim_params.DT))
    # The convention is: The solid side carries the temporal scale tau_time
    if ID == 2:
        tau_time = fem.Constant(domain, PETSc.ScalarType(mat_params.TAU))
    else:
        tau_time = fem.Constant(domain, PETSc.ScalarType(1))
    a = tau_time / dt * T * Theta * dx(ID)
    a += ufl.div(q) * Theta * dx(ID)
    a += -T * ufl.div(s) * dx(ID)
    a += ufl.inner(q, s) * dx(ID)

    L = tau_time / dt * T_prev * Theta * dx(ID)
    L += ufl.dot(fem.Constant(domain, PETSc.ScalarType((0,0))), s) * dx(ID)

    if stabilisation == "ASGS":
        h = ufl.Circumradius(domain)
        #tau1 = fem.Constant(domain, PETSc.ScalarType(0))
        tau1 = h**2 / 4
        tau2 = h / 2
        #a += - tau1/dt**2 * T * Theta * dx(ID)
        #a += tau2 * ufl.dot(ufl.grad(T), ufl.grad(Theta)) * dx(ID)
        #a += - tau1/dt * ufl.div(q) * Theta * dx(ID)
        #a += tau2 * ufl.dot(q, ufl.grad(Theta)) * dx(ID)
        #a += tau1/dt * ufl.div(s) * T * dx(ID)
        #a += - tau2 * ufl.dot(s, ufl.grad(T)) * dx(ID)
        #a += tau1 * ufl.div(s) * ufl.div(q) * dx(ID)
        #a += - tau2 * ufl.dot(s, q) * dx(ID)
        #L += - tau1/dt**2 * T_prev * Theta * dx(ID)
        #L += tau1/dt * ufl.div(s) * T_prev * dx(ID)
        # in compact notation
        a += tau1 * (T/dt + ufl.div(q)) * (-Theta/dt + ufl.div(s)) * dx(ID)
        L += tau1 * (T_prev/dt) * (-Theta/dt + ufl.div(s)) * dx(ID)
        a += tau2 * ufl.inner(q + ufl.grad(T), -s + ufl.grad(Theta)) * dx(ID)
    elif stabilisation is not None:
        print("Mixed Poisson: ", stabilisation,
              " stabilisation not implemented. Using no stabilsation.")

    # Boundary conditions
    bc_essential = []
    # Check which subspaces to use here.
    if ID == 1:
        ID_T = 0
        ID_q = 1
    elif ID == 2:
        ID_T = len(U) - 2
        ID_q = len(U) - 1

    for bc in bcs:
        if bc._var == "T":  # Natural BC
            bc_fun = fem.Function(U[ID_T])  # Must be correct function space!
            bc_fun.interpolate(bc._values)
            L += -bc_fun * ufl.inner(s, n) * ds(bc._marker)
        elif bc._var == "q":  # Essential BC
            if bc._marker in [4, 5, 8, 9]:
                ID_sub = 1  # y component has to be fixed
            elif bc._marker in [2, 3, 6, 7]:
                ID_sub = 0  # x component has to be fixed
            Q, _ = U[ID_q].sub(ID_sub).collapse()
            bc_fun = fem.Function(Q)
            bc_fun.interpolate(bc._values)
            dofs = fem.locate_dofs_topological((U[ID_q].sub(ID_sub), Q),
                                               domain.topology.dim - 1,
                                               facet_markers.find(bc._marker))
            bc_essential.append(fem.dirichletbc(bc_fun,
                                                dofs,
                                                U[ID_q].sub(ID_sub)))
        elif bc._var == "T_q": # Robin-type BC
            bc_fun = fem.Function(U[ID_q])
            bc_fun.interpolate(bc._values[0])
            robin_coeff = fem.Constant(domain, PETSc.ScalarType(bc._values[1]))
            a += (1.0 / robin_coeff * ufl.inner(q, n)
                     * ufl.inner(s, n) * ds(bc._marker))
            L += -bc_fun * ufl.inner(s, n) * ds(bc._marker)
        else:
            raise ValueError(f"Unsupported boundary condition variable: {bc._var}")

    return a, L, bc_essential

def ExtendedHeatSystem(T, Theta, q, s, T_prev, q_prev, sim_params, mat_params,
              dx, ds, ID, bcs, n, t, U, facet_markers, domain,
              stabilisation = None):
    
    dt = fem.Constant(domain, PETSc.ScalarType(sim_params.DT))
    Kn = fem.Constant(domain, PETSc.ScalarType(mat_params.KN))
    # The convention is: The solid side carries the temporal scale tau_time
    if ID == 2:
        tau_time = fem.Constant(domain, PETSc.ScalarType(mat_params.TAU))
    else:
        tau_time = fem.Constant(domain, PETSc.ScalarType(1))
    a = 3 * tau_time / (2 * dt) * T * Theta * dx(ID)
    a += ufl.div(q) * Theta * dx(ID)

    a += (2 / (3 * Kn) + 1 / dt) * ufl.dot(q, s) * dx(ID)
    a += -5 / 2 * T * ufl.div(s) * dx(ID)
    a += 12/5 * Kn * ufl.inner(ufl.grad(s), tensorops.stf(ufl.grad(q))) * dx(ID)
    a += 2 * Kn * ufl.div(s) * ufl.div(q) * dx(ID)

    L = 3 * tau_time / (2 * dt) * T_prev * Theta * dx(ID)

    L += 1 / dt * ufl.dot(q_prev, s) * dx(ID)
    def zeros_1(x):
        return np.zeros((1, x.shape[1]), dtype=np.float64)
    # Benchmark
    def rhs(x):
        #return 2 - (np.sqrt(x[0]**2 + x[1]**2))**2
        return zeros_1(x)
        #return 1 + (np.sqrt(x[0]**2 + x[1]**2))**2
    
    r = fem.Function(U[0])
    r.interpolate(rhs)
    L += r * Theta * dx(ID)
    if stabilisation == "ASGS":
        h = ufl.Circumradius(domain)
        tau1 = 0.0001/Kn*h
        tau2 = 0.0001/Kn*h

        a += (3 * tau_time / (2 * dt) * T + ufl.div(q)) * tau1 * (-3 * tau_time / (2 * dt) * Theta + ufl.div(s)) * dx(ID)
        L += (3 * tau_time / (2 * dt) * T_prev + r) * tau1 * (-3 * tau_time / (2 * dt) * Theta + ufl.div(s)) * dx(ID)

        a += (2 / (3 * Kn) + tau_time / dt) * ufl.dot(q, s) * (-(2 / (3 * Kn) + tau_time / dt)) * tau2 * dx(ID)
        a += (2 / (3 * Kn) + tau_time / dt) * ufl.dot(q, ufl.grad(Theta)) * 5 / 2 * tau2 * dx(ID)
        a += 5/2 * ufl.dot(ufl.grad(T), s) * (-(2 / (3 * Kn) + tau_time / dt)) * tau2 * dx(ID)
        a += 5/2 * ufl.dot(ufl.grad(T), ufl.grad(Theta)) * 5 / 2 * tau2 * dx(ID)
        L += tau_time/dt * ufl.dot(q_prev, s) * (-(2 / (3 * Kn) + tau_time / dt)) * tau2 * dx(ID)
        L += tau_time/dt * ufl.dot(q_prev, ufl.grad(Theta)) * 5 / 2 * tau2 * dx(ID)
    elif stabilisation == "GLS":
        h = ufl.Circumradius(domain)
        tau1 = 0
        tau2 = 0.0001/Kn*h

        a += (3 * tau_time / (2 * dt) * T + ufl.div(q)) * tau1 * (3 * tau_time / (2 * dt) * Theta + ufl.div(s)) * dx(ID)
        L += (3 * tau_time / (2 * dt) * T_prev + r) * tau1 * (3 * tau_time / (2 * dt) * Theta + ufl.div(s)) * dx(ID)

        a += (2 / (3 * Kn) + tau_time / dt) * ufl.dot(q, s) * (2 / (3 * Kn) + tau_time / dt) * tau2 * dx(ID)
        a += (2 / (3 * Kn) + tau_time / dt) * ufl.dot(q, ufl.grad(Theta)) * 5 / 2 * tau2 * dx(ID)
        a += 5/2 * ufl.dot(ufl.grad(T), s) * ((2 / (3 * Kn) + tau_time / dt)) * tau2 * dx(ID)
        a += 5/2 * ufl.dot(ufl.grad(T), ufl.grad(Theta)) * 5 / 2 * tau2 * dx(ID)
        L += tau_time/dt * ufl.dot(q_prev, s) * ((2 / (3 * Kn) + tau_time / dt)) * tau2 * dx(ID)
        L += tau_time/dt * ufl.dot(q_prev, ufl.grad(Theta)) * 5 / 2 * tau2 * dx(ID)
    elif stabilisation == "SUPG":
        h = ufl.Circumradius(domain)
        tau1 = 0
        tau2 = 0.0001/Kn*h

        a += (3 * tau_time / (2 * dt) * T + ufl.div(q)) * tau1 * (ufl.div(s)) * dx(ID)
        L += (3 * tau_time / (2 * dt) * T_prev + r) * tau1 * (ufl.div(s)) * dx(ID)

        a += (2 / (3 * Kn) + tau_time / dt) * ufl.dot(q, ufl.grad(Theta)) * 5 / 2 * tau2 * dx(ID)
        a += 5/2 * ufl.dot(ufl.grad(T), ufl.grad(Theta)) * 5 / 2 * tau2 * dx(ID)
        L += tau_time/dt * ufl.dot(q_prev, ufl.grad(Theta)) * 5 / 2 * tau2 * dx(ID)
    elif stabilisation is not None:
        print("Extended Heat: ", stabilisation,
              " stabilisation not implemented. Using no stabilsation.")

    # Boundary conditions
    bc_essential = []
    # Check which subspaces to use here.
    if ID == 1:
        ID_T = 0
        ID_q = 1
    elif ID == 2:
        ID_T = len(U) - 2
        ID_q = len(U) - 1

    for bc in bcs:
        if bc._var == "kinetic":  # Natural BC
            bc_fun = fem.Function(U[ID_T])
            bc_fun.interpolate(bc._values[0])
            chi = fem.Constant(domain, PETSc.ScalarType(bc._values[1]))
            a += 5/(4*chi) * ufl.dot(q, n) * ufl.dot(s, n) * ds(bc._marker)
            a += 11 * chi / 10 * ufl.dot(q, t) * ufl.dot(s, t) * ds(bc._marker)
            L += -5/2 * bc_fun * ufl.inner(s, n) * ds(bc._marker)
        else:
            raise ValueError(f"Unsupported boundary condition variable: {bc._var}")
    return a, L, bc_essential

class TwoPhaseStefan:
    def __init__(self,
                 domain: mesh.Mesh,
                 facet_markers: mesh.MeshTags,
                 cell_markers: mesh.MeshTags):
        ddim = domain.geometry.dim
        cell_name = domain.topology.cell_name()

        P1 = basix.ufl.element("Lagrange", cell_name, 1)
        P1_vec = basix.ufl.element("Lagrange", cell_name, 1, shape=(ddim, ))

        domain_1, entity_map_1, vertex_map_1, _ = mesh.create_submesh(domain, ddim, cell_markers.find(1))
        domain_2, entity_map_2, vertex_map_2, _ = mesh.create_submesh(domain, ddim, cell_markers.find(2))
        
        domain_1.topology.create_connectivity(1, 2)
        domain_2.topology.create_connectivity(1, 2)

        facet_markers_1, _ = transfer_meshtags_to_submesh(domain, facet_markers, domain_1, vertex_map_1, entity_map_1)
        facet_markers_2, _ = transfer_meshtags_to_submesh(domain, facet_markers, domain_2, vertex_map_2, entity_map_2)
        
        V_T1 = fem.functionspace(domain_1, P1)
        V_q1 = fem.functionspace(domain_1, P1_vec)

        V_T2 = fem.functionspace(domain_2, P1)
        V_q2 = fem.functionspace(domain_2, P1_vec)

        V_global = ufl.MixedFunctionSpace(V_T1, V_q1, V_T2, V_q2)

        self.U = [V_T1, V_q1, V_T2, V_q2]
        self.U_global = V_global
        self.var_ownership = (2, 2)
        self.domain = domain
        self.facet_markers = facet_markers
        self.cell_markers = cell_markers
        self.entity_map_1 = entity_map_1
        self.entity_map_2 = entity_map_2

        self.facet_markers_1 = facet_markers_1
        self.facet_markers_2 = facet_markers_2

        self.domain_1 = domain_1
        self.domain_2 = domain_2

        self.sol = None
    
    def assemble_system(self, u_prev, bcs, sim_params, mat_params):
        self.u_prev = u_prev

        T1, q1, T2, q2 = ufl.TrialFunctions(self.U_global)
        Theta1, s1, Theta2, s2 = ufl.TestFunctions(self.U_global)

        dx = ufl.Measure("cell", self.domain, subdomain_data=self.cell_markers)
        ds = ufl.Measure("exterior_facet", self.domain,
                         subdomain_data=self.facet_markers)
        dS = custom_interior_measure(self.domain,
                                     self.facet_markers,
                                     self.cell_markers,
                                     1)
        n = ufl.FacetNormal(self.domain)

        T1_prev, q1_prev, T2_prev, q2_prev = u_prev

        bc_1 = bcs[0]
        bc_2 = bcs[1]


        a_11, L_1, bc_ess_1 = MixedHeatDimLess(T1, Theta1, q1, s1, T1_prev,
                                               sim_params, mat_params,
                                               dx, ds, 1, bc_1, n, self.U,
                                               self.facet_markers_1, self.domain_1, stabilisation="ASGS")
        
        a_22, L_2, bc_ess_2 = MixedHeatDimLess(T2, Theta2, q2, s2, T2_prev,
                                               sim_params, mat_params,
                                               dx, ds, 2, bc_2, n, self.U, 
                                               self.facet_markers_2, self.domain_2, stabilisation="ASGS")
        self.bc_ess = bc_ess_1 + bc_ess_2
        # Interface conditions (classic, with coupling)
        T_f = fem.Constant(self.domain, PETSc.ScalarType(mat_params.T_F))
        i_12 = T2('-') * ufl.dot(s1('+'), n('+')) * dS(1)
        i_3 = -T_f * ufl.inner(s2('-'), n('+')) * dS(1)

        # Gibbs-Thomson, only change liquid phase
    #    T_f = fem.Constant(self.domain, PETSc.ScalarType(mat_params.T_F))
    #    i_12 = T2('-') * ufl.dot(s1('+'), n('+')) * dS(1)
    #    i_3 = -T_f * ufl.dot(s2('+'), n('+')) * dS(1)
        #i_3 = -(T_f + eps_c * ufl.div(n('+'))) * ufl.inner(s2('-'), n('+')) * dS(1)

        a = a_11 + a_22 + i_12
        L = L_1 + L_2 + i_3

        a_blocked = ufl.extract_blocks(a)
        L_blocked = ufl.extract_blocks(L)

        # Create entity map from integration domain to subdomains
        # Given: Maps from the subdomains to the integration domain by the entity_map_i
        cell_imap_1 = self.domain.topology.index_map(2)
        num_cells_1 = cell_imap_1.size_local + cell_imap_1.num_ghosts
        parent_to_sub_1 = np.full(num_cells_1, -1)
        parent_to_sub_1[self.entity_map_1] = np.arange(len(self.entity_map_1))

        cell_imap_2 = self.domain.topology.index_map(2)
        num_cells_2 = cell_imap_2.size_local + cell_imap_2.num_ghosts
        parent_to_sub_2 = np.full(num_cells_2, -1)
        parent_to_sub_2[self.entity_map_2] = np.arange(len(self.entity_map_2))

        ddim = self.domain.topology.dim
        self.domain.topology.create_connectivity(ddim-1, ddim)
        facet_to_cell = self.domain.topology.connectivity(ddim-1, ddim)
        for facet in self.facet_markers.find(1):
            cells = facet_to_cell.links(facet)
            map_1 = parent_to_sub_1[cells]
            map_2 = parent_to_sub_2[cells]
            parent_to_sub_1[cells] = max(map_1)
            parent_to_sub_2[cells] = max(map_2)
        entity_maps = {self.domain_1:parent_to_sub_1, self.domain_2:parent_to_sub_2}

        a_blocked_compiled = fem.form(a_blocked, entity_maps=entity_maps)
        L_blocked_compiled = fem.form(L_blocked, entity_maps=entity_maps)

        self.bilinear_form = a_blocked_compiled
        self.linear_form = L_blocked_compiled

    def solve_LU(self):
        A = fem.petsc.assemble_matrix_block(self.bilinear_form, bcs=self.bc_ess)
        A.assemble()
        b = fem.petsc.assemble_vector_block(self.linear_form, self.bilinear_form, bcs=self.bc_ess)
        ksp = PETSc.KSP()
        ksp.create(self.domain.comm)
        ksp.setOperators(A)
        ksp.setType("preonly")

        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        ksp.getPC().setFactorSetUpSolverType()
        ksp.setFromOptions()

        Th1 = fem.Function(self.U[0])
        qh1 = fem.Function(self.U[1])
        Th2 = fem.Function(self.U[2])
        qh2 = fem.Function(self.U[3])
        self.sol = [Th1, qh1, Th2, qh2]
        x = A.createVecRight()

        ksp.solve(b, x)
        maps = [
            (
                si.function_space.dofmap.index_map,
                si.function_space.dofmap.index_map_bs,
            )
            for si in self.sol
        ]
        local_x = dolfinx.cpp.la.petsc.get_local_vectors(x, maps)
        for lx, s in zip(local_x, self.sol):
            s.x.array[:] = lx
            s.x.scatter_forward()
        self.temperatures = [Th1, Th2]
        self.heat_fluxes = [qh1, qh2]

    def solve_LU_nest(self):
        A = fem.petsc.assemble_matrix_nest(self.bilinear_form, bcs=self.bc_ess)
        A.assemble()
        b = fem.petsc.assemble_vector_nest(self.linear_form)
        fem.petsc.apply_lifting_nest(b, self.bilinear_form,
                                     bcs=self.bc_ess)
        for b_sub in b.getNestSubVecs():
            b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD,
                              mode=PETSc.ScatterMode.REVERSE)
        bcs0 = fem.bcs_by_block(fem.extract_function_spaces(self.linear_form),
                                self.bc_ess)
        fem.petsc.set_bc_nest(b, bcs0)
        ksp = PETSc.KSP()
        ksp.create(self.domain.comm)
        ksp.setOperators(A)
        ksp.setType("preonly")

        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        ksp.getPC().setFactorSetUpSolverType()
        ksp.setFromOptions()

        Th1 = fem.Function(self.U[0])
        qh1 = fem.Function(self.U[1])
        Th2 = fem.Function(self.U[2])
        qh2 = fem.Function(self.U[3])
        
        x = PETSc.Vec().createNest([la.create_petsc_vector_wrap(Th1.x),
                                    la.create_petsc_vector_wrap(qh1.x),
                                    la.create_petsc_vector_wrap(Th2.x),
                                    la.create_petsc_vector_wrap(qh2.x)])

        ksp.solve(b, x)
        self.sol = [Th1, qh1, Th2, qh2]
        self.temperatures = [Th1, Th2]
        self.heat_fluxes = [qh1, qh2]

    def interface_velocity(self, mat_params, interface_dof_coords, nh_vals):
        H = mat_params.H
        eta = mat_params.ETA
        mu = mat_params.MU
        tau = mat_params.TAU
        qh_s_vals = mm.evaluate_function(interface_dof_coords, self.sol[3])
        qh_g_vals = mm.evaluate_function(interface_dof_coords, self.sol[1])
        interface_velocity = (
            (eta / H * np.sum(qh_g_vals * nh_vals, axis=1) -
             1.0 / (tau*mu*H) * np.sum(qh_s_vals * nh_vals, axis=1)).reshape(-1, 1) * nh_vals)
        return interface_velocity

class ExtendedHeatAndHeatEq:
    def __init__(self,
                 domain: mesh.Mesh,
                 facet_markers: mesh.MeshTags,
                 cell_markers: mesh.MeshTags):
        ddim = domain.geometry.dim
        cell_name = domain.topology.cell_name()

        P1 = basix.ufl.element("Lagrange", cell_name, 1)
        P1_vec = basix.ufl.element("Lagrange", cell_name, 1, shape=(ddim, ))

        domain_1, entity_map_1, vertex_map_1, _ = mesh.create_submesh(domain, ddim, cell_markers.find(1))
        domain_2, entity_map_2, vertex_map_2, _ = mesh.create_submesh(domain, ddim, cell_markers.find(2))
        
        domain_1.topology.create_connectivity(1, 2)
        domain_2.topology.create_connectivity(1, 2)

        facet_markers_1, _ = transfer_meshtags_to_submesh(domain, facet_markers, domain_1, vertex_map_1, entity_map_1)
        facet_markers_2, _ = transfer_meshtags_to_submesh(domain, facet_markers, domain_2, vertex_map_2, entity_map_2)
        
        V_T1 = fem.functionspace(domain_1, P1)
        V_q1 = fem.functionspace(domain_1, P1_vec)

        V_T2 = fem.functionspace(domain_2, P1)
        V_q2 = fem.functionspace(domain_2, P1_vec)

        V_global = ufl.MixedFunctionSpace(V_T1, V_q1, V_T2, V_q2)

        self.U = [V_T1, V_q1, V_T2, V_q2]
        self.U_global = V_global
        self.var_ownership = (2, 2)
        self.domain = domain
        self.facet_markers = facet_markers
        self.cell_markers = cell_markers
        self.entity_map_1 = entity_map_1
        self.entity_map_2 = entity_map_2

        self.facet_markers_1 = facet_markers_1
        self.facet_markers_2 = facet_markers_2

        self.domain_1 = domain_1
        self.domain_2 = domain_2

        self.sol = None
    
    def assemble_system(self, u_prev, bcs, sim_params, mat_params):
        self.u_prev = u_prev

        T1, q1, T2, q2 = ufl.TrialFunctions(self.U_global)
        Theta1, s1, Theta2, s2 = ufl.TestFunctions(self.U_global)

        dx = ufl.Measure("cell", self.domain, subdomain_data=self.cell_markers)
        ds = ufl.Measure("exterior_facet", self.domain,
                         subdomain_data=self.facet_markers)
        dS = custom_interior_measure(self.domain,
                                     self.facet_markers,
                                     self.cell_markers,
                                     1)
        n = ufl.FacetNormal(self.domain)
        t = ufl.as_tensor([[0.0, -1.0],[1.0, 0.0]]) * n

        T1_prev, q1_prev, T2_prev, q2_prev = u_prev

        bc_1 = bcs[0]
        bc_2 = bcs[1]

        H = fem.Constant(self.domain, PETSc.ScalarType(mat_params.H))
        mu = fem.Constant(self.domain, PETSc.ScalarType(mat_params.MU))
        tau = fem.Constant(self.domain, PETSc.ScalarType(mat_params.TAU))
        eta = fem.Constant(self.domain, PETSc.ScalarType(mat_params.ETA))
        T_f = fem.Constant(self.domain, PETSc.ScalarType(mat_params.T_F))
        vartheta = fem.Constant(self.domain, PETSc.ScalarType(
                        np.sqrt(2.0/np.pi)*mat_params.VARTHETA/(2.0-mat_params.VARTHETA)
                        )
                    )
        xi = fem.Constant(self.domain, PETSc.ScalarType(
                    (np.sqrt(2.0/np.pi)*
                     (mat_params.VARTHETA+mat_params.XI*(1-mat_params.VARTHETA))/
                     (2.0-mat_params.VARTHETA-mat_params.XI*(1-mat_params.VARTHETA)))
                    )
                )
        a_11, L_1, bc_ess_1 = ExtendedHeatSystem(T1, Theta1, q1, s1, T1_prev, q1_prev,
                                               sim_params, mat_params,
                                               dx, ds, 1, bc_1, n, t, self.U,
                                               self.facet_markers_1, self.domain_1, stabilisation="ASGS")
        
        a_22, L_2, bc_ess_2 = MixedHeatDimLess(T2, Theta2, q2, s2, T2_prev,
                                               sim_params, mat_params,
                                               dx, ds, 2, bc_2, n, self.U, 
                                               self.facet_markers_2, self.domain_2, stabilisation="ASGS")
        self.bc_ess = bc_ess_1 + bc_ess_2

        # Interface conditions
        # Heat flux equation
        # First, all terms that are also in the wall conditions (v=0)
        a_i = 5 / (4*xi) * ufl.dot(q1('+'), n('+')) * ufl.dot(s1('+'), n('+')) * dS(1)
        a_i += 11*xi/10 * ufl.dot(q1('+'), t('+')) * ufl.dot(s1('+'), t('+')) * dS(1)
        a_i += 5/2*T2('-') * ufl.dot(s1('+'), n('+')) * dS(1)

        # Now, the new terms
        a_i += -5*eta/(8*H*xi) * ufl.dot(q1('+'), n('+')) * ufl.dot(s1('+'), n('+')) * dS(1)
        a_i += 5/(8*H*tau*mu*xi) * ufl.dot(q2('-'), n('+')) * ufl.dot(s1('+'), n('+')) * dS(1)

        # solid heat equation
        a_i += -(8*xi+vartheta)/(8*xi*vartheta) / (tau * mu * H**2) * ufl.dot(q2('-'), n('+')) * ufl.dot(s2('-'), n('-')) * dS(1)
        a_i += 1/H * (T1('+') + (-1/(4*xi) + (8*xi+vartheta)/(8*xi*vartheta)*eta/H)*ufl.dot(q1('+'), n('+'))) * ufl.dot(s2('-'), n('-')) * dS(1)

        a = a_i + a_11 + a_22
        L = L_1 + L_2

        a_blocked = ufl.extract_blocks(a)
        L_blocked = ufl.extract_blocks(L)

        # Create entity map from integration domain to subdomains
        # Given: Maps from the subdomains to the integration domain by the entity_map_i
        cell_imap_1 = self.domain.topology.index_map(2)
        num_cells_1 = cell_imap_1.size_local + cell_imap_1.num_ghosts
        parent_to_sub_1 = np.full(num_cells_1, -1)
        parent_to_sub_1[self.entity_map_1] = np.arange(len(self.entity_map_1))

        cell_imap_2 = self.domain.topology.index_map(2)
        num_cells_2 = cell_imap_2.size_local + cell_imap_2.num_ghosts
        parent_to_sub_2 = np.full(num_cells_2, -1)
        parent_to_sub_2[self.entity_map_2] = np.arange(len(self.entity_map_2))

        ddim = self.domain.topology.dim
        self.domain.topology.create_connectivity(ddim-1, ddim)
        facet_to_cell = self.domain.topology.connectivity(ddim-1, ddim)
        for facet in self.facet_markers.find(1):
            cells = facet_to_cell.links(facet)
            map_1 = parent_to_sub_1[cells]
            map_2 = parent_to_sub_2[cells]
            parent_to_sub_1[cells] = max(map_1)
            parent_to_sub_2[cells] = max(map_2)
        entity_maps = {self.domain_1:parent_to_sub_1, self.domain_2:parent_to_sub_2}

        a_blocked_compiled = fem.form(a_blocked, entity_maps=entity_maps)
        L_blocked_compiled = fem.form(L_blocked, entity_maps=entity_maps)

        self.bilinear_form = a_blocked_compiled
        self.linear_form = L_blocked_compiled

    def solve_LU_nest(self):
        A = fem.petsc.assemble_matrix_nest(self.bilinear_form, bcs=self.bc_ess)
        A.assemble()
        b = fem.petsc.assemble_vector_nest(self.linear_form)
        fem.petsc.apply_lifting_nest(b, self.bilinear_form,
                                     bcs=self.bc_ess)
        for b_sub in b.getNestSubVecs():
            b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD,
                              mode=PETSc.ScatterMode.REVERSE)
        bcs0 = fem.bcs_by_block(fem.extract_function_spaces(self.linear_form),
                                self.bc_ess)
        fem.petsc.set_bc_nest(b, bcs0)
        ksp = PETSc.KSP()
        ksp.create(self.domain.comm)
        ksp.setOperators(A)
        ksp.setType("preonly")

        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        ksp.getPC().setFactorSetUpSolverType()
        ksp.setFromOptions()

        Th1 = fem.Function(self.U[0])
        qh1 = fem.Function(self.U[1])
        Th2 = fem.Function(self.U[2])
        qh2 = fem.Function(self.U[3])
        
        x = PETSc.Vec().createNest([la.create_petsc_vector_wrap(Th1.x),
                                    la.create_petsc_vector_wrap(qh1.x),
                                    la.create_petsc_vector_wrap(Th2.x),
                                    la.create_petsc_vector_wrap(qh2.x)])

        ksp.solve(b, x)
        self.sol = [Th1, qh1, Th2, qh2]
        self.temperatures = [Th1, Th2]
        self.heat_fluxes = [qh1, qh2]

    def solve_LU(self):
        A = fem.petsc.assemble_matrix_block(self.bilinear_form, bcs=self.bc_ess)
        A.assemble()
        b = fem.petsc.assemble_vector_block(self.linear_form, self.bilinear_form, bcs=self.bc_ess)
        ksp = PETSc.KSP()
        ksp.create(self.domain.comm)
        ksp.setOperators(A)
        ksp.setType("preonly")

        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        ksp.getPC().setFactorSetUpSolverType()
        ksp.setFromOptions()

        Th1 = fem.Function(self.U[0])
        qh1 = fem.Function(self.U[1])
        Th2 = fem.Function(self.U[2])
        qh2 = fem.Function(self.U[3])
        self.sol = [Th1, qh1, Th2, qh2]
        x = A.createVecRight()

        ksp.solve(b, x)
        maps = [
            (
                si.function_space.dofmap.index_map,
                si.function_space.dofmap.index_map_bs,
            )
            for si in self.sol
        ]
        local_x = dolfinx.cpp.la.petsc.get_local_vectors(x, maps)
        for lx, s in zip(local_x, self.sol):
            s.x.array[:] = lx
            s.x.scatter_forward()
        self.temperatures = [Th1, Th2]
        self.heat_fluxes = [qh1, qh2]

    def interface_velocity(self, mat_params, interface_dof_coords, nh_vals):
        H = mat_params.H
        eta = mat_params.ETA
        mu = mat_params.MU
        tau = mat_params.TAU
        qh_s_vals = mm.evaluate_function(interface_dof_coords, self.sol[3])
        qh_g_vals = mm.evaluate_function(interface_dof_coords, self.sol[1])
        interface_velocity = (
            (eta / H * np.sum(qh_g_vals * nh_vals, axis=1) -
             1.0 / (tau*mu*H) * np.sum(qh_s_vals * nh_vals, axis=1)).reshape(-1, 1) * nh_vals)
        return interface_velocity

class RisingBubble:
    def __init__(self,
                 domain: mesh.Mesh,
                 facet_markers: mesh.MeshTags,
                 cell_markers: mesh.MeshTags):
        ddim = domain.geometry.dim
        cell_name = domain.topology.cell_name()

        P1 = basix.ufl.element("Lagrange", cell_name, 1)
        P2_vec = basix.ufl.element("Lagrange", cell_name, 2, shape=(ddim, ))

        domain_1, entity_map_1, vertex_map_1, _ = mesh.create_submesh(domain, ddim, cell_markers.find(1))
        domain_2, entity_map_2, vertex_map_2, _ = mesh.create_submesh(domain, ddim, cell_markers.find(2))
        
        domain_1.topology.create_connectivity(1, 2)
        domain_2.topology.create_connectivity(1, 2)

        facet_markers_1, _ = transfer_meshtags_to_submesh(domain, facet_markers, domain_1, vertex_map_1, entity_map_1)
        facet_markers_2, _ = transfer_meshtags_to_submesh(domain, facet_markers, domain_2, vertex_map_2, entity_map_2)
        
        V_p1 = fem.functionspace(domain_1, P1)
        V_v1 = fem.functionspace(domain_1, P2_vec)

        V_p2 = fem.functionspace(domain_2, P1)
        V_v2 = fem.functionspace(domain_2, P2_vec)

        V_global = ufl.MixedFunctionSpace(V_p1, V_v1, V_p2, V_v2)

        self.U = [V_p1, V_v1, V_p2, V_v2]
        self.U_global = V_global
        self.var_ownership = (2, 2)
        self.domain = domain
        self.facet_markers = facet_markers
        self.cell_markers = cell_markers
        self.entity_map_1 = entity_map_1
        self.entity_map_2 = entity_map_2

        self.facet_markers_1 = facet_markers_1
        self.facet_markers_2 = facet_markers_2

        self.domain_1 = domain_1
        self.domain_2 = domain_2

        self.sol = None
    
    def assemble_system(self, u_prev, bcs, sim_params, mat_params, curvature=None):
        self.u_prev = u_prev
        dx = ufl.Measure("cell", self.domain, subdomain_data=self.cell_markers)
        ds = ufl.Measure("exterior_facet", self.domain,
                         subdomain_data=self.facet_markers)
        dS = custom_interior_measure(self.domain,
                                     self.facet_markers,
                                     self.cell_markers,
                                     1)
        n = ufl.FacetNormal(self.domain)
        I = ufl.Identity(self.domain)
        p1_prev, v1_prev, p2_prev, v2_prev = u_prev

        bc_1 = bcs[0]
        bc_2 = bcs[1]

        p1 = fem.Function(self.U[0])
        v1 = fem.Function(self.U[1])
        p2 = fem.Function(self.U[2])
        v2 = fem.Function(self.U[3])
        p1.x.array[:] = p1_prev.x.array[:]
        v1.x.array[:] = v1_prev.x.array[:]
        p2.x.array[:] = p2_prev.x.array[:]
        v2.x.array[:] = v2_prev.x.array[:]
        self.sol = [p1,v1,p2,v2]
        q1, u1, q2, u2 = ufl.TestFunctions(self.U_global)
        self.trials = ufl.TrialFunctions(self.U_global)



        f1 = fem.Constant(self.domain_1, PETSc.ScalarType((0,-0.98)))
        f2 = fem.Constant(self.domain_2, PETSc.ScalarType((0,-0.98)))
        k = fem.Constant(self.domain, PETSc.ScalarType(sim_params.DT))
        nu1 = fem.Constant(self.domain_1, PETSc.ScalarType(0.01))
        nu2 = fem.Constant(self.domain_2, PETSc.ScalarType(0.1))
        if curvature is not None:
            kappa1 = curvature  # Use the computed curvature function
        else:
            kappa1 = fem.Constant(self.domain, PETSc.ScalarType(4))  # Default fallback
        sigma1 = fem.Constant(self.domain, PETSc.ScalarType(1.96))
        rho1 = fem.Constant(self.domain, PETSc.ScalarType(1000)) # Density of fluid 
        rho2 = fem.Constant(self.domain, PETSc.ScalarType(1)) # Density of bubble    

        # Write function which returns resx, then add res = res1 + res2 


        # Version 2 
        # res = ufl.inner((v1 - v1_prev) / k, u1) * dx(1)  
        # res += ufl.inner(ufl.dot(v1, ufl.grad(v1)), u1) * dx(1)  
        # res += ufl.inner(u1, ufl.grad(p1)) * dx(1)    
        # res += ufl.inner(nu1 * ufl.grad(v1) , ufl.grad(u1)) * dx(1)  

        # res -= ufl.inner(nu1 *ufl.dot(ufl.grad(v1('+')), n('+')), u1('+'))* dS(1)
        # res -= ufl.inner(f, u1) * dx(1)    
        # res += ufl.inner(q1('+')*v2('-'), n('+')) * dS(1)

        # res += ufl.inner((v2 - v2_prev) / k, u2) * dx(2)  
        # res += ufl.inner(ufl.dot(v2, ufl.grad(v2)), u2) * dx(2)  
        # res += ufl.inner(u2, ufl.grad(p2)) * dx(2)    
        # res += ufl.inner(nu2 * ufl.grad(v2) , ufl.grad(u2)) * dx(2)  

        # res += ufl.inner(rho1/rho2 *p1('+')*n('-'), u2('-')) * dS(2)
        # res -= ufl.inner(rho1/rho2 * ufl.dot(nu1*(ufl.grad(v1('+'))+ufl.transpose(ufl.grad(v1('+')))),n('-')), u2('-')) * dS(2)
        # res -= ufl.inner(p2('-')*n('-'), u2('-')) * dS(2) 
        # res += ufl.inner(sigma1*kappa1*n('-')/rho2+nu2*ufl.dot(ufl.transpose(ufl.grad(v2('-'))), n('-')), u2('-')) * dS(2)
        # res -= ufl.inner(f, u2) * dx(2)    
        # res += ufl.inner(q2('-')* v2('-'), n('-')) * dS(2) 

        # self.res = res

        # Version 3
        # res = ufl.inner((v1 - v1_prev) / k, u1) * dx(1)  
        # res += ufl.inner(ufl.dot(v1, ufl.grad(v1)), u1) * dx(1)  
        # res -= ufl.inner(p1, ufl.div(u1)) * dx(1)   
        # res += ufl.inner(nu1 * ufl.grad(v1) , ufl.grad(u1)) * dx(1)  

        # res -= ufl.inner(nu1 *ufl.dot(ufl.grad(v2('-')), n('+')), u1('+'))* dS(1)
        # res += ufl.inner(p1('+')*n('+'), u1('+')) * dS(1)  
        # res -= ufl.inner(f, u1) * dx(1)    
        # res += ufl.inner(q1, ufl.div(v1)) * dx(1)

        # res += ufl.inner((v2 - v2_prev) / k, u2) * dx(2)  
        # res += ufl.inner(ufl.dot(v2, ufl.grad(v2)), u2) * dx(2)  
        # res -= ufl.inner(p2, ufl.div(u2)) * dx(2)    
        # res += ufl.inner(nu2 * ufl.grad(v2) , ufl.grad(u2)) * dx(2)  

        # res += ufl.inner(rho1/rho2 *p1('+')*n('-'), u2('-')) * dS(2)
        # res -= ufl.inner(rho1/rho2 * ufl.dot(nu1*(ufl.grad(v1('+'))+ufl.transpose(ufl.grad(v1('+')))),n('-')), u2('-')) * dS(2)
        # res += ufl.inner(sigma1*kappa1*n('-')/rho2+nu2*ufl.dot(ufl.transpose(ufl.grad(v2('-'))), n('-')), u2('-')) * dS(2)
        # res -= ufl.inner(f, u2) * dx(2)    
        # res += ufl.inner(q2, ufl.div(v2)) * dx(2)

        # self.res = res
        # Version 5 (corrected decoupling)
        # epsilon = 5
        # res = ufl.inner((v1 - v1_prev) / sim_params.DT, u1) * dx(1)  
        # res += ufl.inner(ufl.dot(v1, ufl.grad(v1)), u1) * dx(1)  
        # res += ufl.inner(u1, ufl.grad(p1)) * dx(1)    
        # res += ufl.inner(nu1 * ufl.grad(v1) , ufl.grad(u1)) * dx(1)  
        # res -= ufl.inner(f1, u1) * dx(1)
        # res += ufl.inner(q1, ufl.div(v1)) * dx(1)
        # v2_artificial = fem.Function(self.U[1])
        # v2_artificial.x.array[:]=1
        # res += (-p1('+')*ufl.dot(u1('+'), n('+')) + nu1*ufl.dot(ufl.dot(ufl.grad(v1('+')), u1('+')), n('+'))) * dS(1)
        # res += epsilon * ufl.dot(v1('+') - v2_artificial('-'), u1('+')) * dS(1)
        # #res += ufl.inner((v1('+') - v2_artificial('-')) * q1('+'), n('+')) * dS(1)

        # res += ufl.inner((v2 - v2_prev) / sim_params.DT, u2) * dx(2)  
        # res += ufl.inner(ufl.dot(v2, ufl.grad(v2)), u2) * dx(2)  
        # res += ufl.inner(u2, ufl.grad(p2)) * dx(2)    
        # res += ufl.inner(nu2 * ufl.grad(v2) , ufl.grad(u2)) * dx(2)  
        # res -= ufl.inner(f2, u2) * dx(2)    
        # res += ufl.inner(q2, ufl.div(v2)) * dx(2)
        # v1_artificial = fem.Function(self.U[3])
        # v1_artificial.x.array[:]=1
        # res += (-p2('-')*ufl.dot(u2('-'), n('-')) + nu2*ufl.dot(ufl.dot(ufl.grad(v2('-')), u2('-')), n('-'))) * dS(1)
        # res += epsilon * ufl.dot(v2('-') - v1_artificial('-'), u2('-')) * dS(1)
        #res += ufl.inner((v2('-') - v1_artificial('-')) * q2('-'), n('-')) * dS(1)
        #res += rho1*epsilon * (-p1('+')*ufl.dot(u2('-'), n('-')) + 2*nu1*ufl.dot(ufl.dot(ufl.grad(v1('+')), u2('-')), n('-')))* dS(1)
        #res += -rho2*epsilon * (-p2('+')*ufl.dot(u2('-'), n('-')) + 2*nu2*ufl.dot(ufl.dot(ufl.grad(v2('-')), u2('-')), n('-')))* dS(1)
        #res -= epsilon * sigma1 * kappa1 * ufl.dot(n('-'), u2('-')) * dS(1)

        # self.res = res
        # # Version 6
        # epsilon = 5
        # res = ufl.inner((v1 - v1_prev) / sim_params.DT, u1) * dx(1)  
        # res += ufl.inner(ufl.dot(v1, ufl.grad(v1)), u1) * dx(1)  
        # res += ufl.inner(u1, ufl.grad(p1)) * dx(1)    
        # res += ufl.inner(nu1 * ufl.grad(v1) , ufl.grad(u1)) * dx(1)  
        # res -= ufl.inner(f1, u1) * dx(1)
        # res += ufl.inner(q1, ufl.div(v1)) * dx(1)
        # v2_artificial = fem.Function(self.U[1])
        # v2_artificial.x.array[:]=1
        # res += (-p1('+')*ufl.dot(u1('+'), n('+')) + nu1*ufl.dot(ufl.dot(ufl.grad(v1('+')), u1('+')), n('+'))) * dS(1)
        # res += epsilon * ufl.dot(v1('+') - v2_artificial('-'), u1('+')) * dS(1)
        # #res += ufl.inner((v1('+') - v2_artificial('-')) * q1('+'), n('+')) * dS(1)
        

        # res += ufl.inner((v2 - v2_prev) / sim_params.DT, u2) * dx(2)  
        # res += ufl.inner(ufl.dot(v2, ufl.grad(v2)), u2) * dx(2)  
        # res += ufl.inner(u2, ufl.grad(p2)) * dx(2)    
        # res += ufl.inner(nu2 * ufl.grad(v2) , ufl.grad(u2)) * dx(2)  
        # res -= ufl.inner(f2, u2) * dx(2)    
        # res += ufl.inner(q2, ufl.div(v2)) * dx(2)
        # # v1_artificial = fem.Function(self.U[3])
        # # v1_artificial.x.array[:] =v2_artificial.x.array[:]
        # # v1_artificial.x.array[:]=1
        # res += (-p2('-')*ufl.dot(u2('-'), n('-')) + nu2*ufl.dot(ufl.dot(ufl.grad(v2('-')), u2('-')), n('-'))) * dS(1)
        # res += epsilon * ufl.dot(v2('-') - v1('-'), u2('-')) * dS(1)
        # #res += ufl.inner((v2('-') - v1_artificial('-')) * q2('-'), n('-')) * dS(1)
        # #res += rho1*epsilon * (-p1('+')*ufl.dot(u2('-'), n('-')) + 2*nu1*ufl.dot(ufl.dot(ufl.grad(v1('+')), u2('-')), n('-')))* dS(1)
        # #res += -rho2*epsilon * (-p2('+')*ufl.dot(u2('-'), n('-')) + 2*nu2*ufl.dot(ufl.dot(ufl.grad(v2('-')), u2('-')), n('-')))* dS(1)
        # #res -= epsilon * sigma1 * kappa1 * ufl.dot(n('-'), u2('-')) * dS(1)

        # self.res = res


        # # Version 7
        # epsilon = 5
        # res = ufl.inner((v1 - v1_prev) / sim_params.DT, u1) * dx(1)  
        # res += ufl.inner(ufl.dot(v1, ufl.grad(v1)), u1) * dx(1)  
        # res += ufl.inner(u1, ufl.grad(p1)) * dx(1)    
        # res += ufl.inner(nu1 * ufl.grad(v1) , ufl.grad(u1)) * dx(1)  
        # res -= ufl.inner(f1, u1) * dx(1)
        # res += ufl.inner(q1, ufl.div(v1)) * dx(1)
        # v2_artificial = fem.Function(self.U[1])
        # v2_artificial.x.array[:] = 1
        # p1_artificial = fem.Function(self.U[0])
        # p1_artificial.x.array[:] = 1000
        # p2_artificial = fem.Function(self.U[2])
        # p2_artificial.x.array[:] = 20
        # v1_artificial = fem.Function(self.U[3])
        # v1_artificial.x.array[:] = 1
        # res += (-p1('+')*ufl.dot(u1('+'), n('+')) + nu1*ufl.dot(ufl.dot(ufl.grad(v1('+')), u1('+')), n('+'))) * dS(1)
        # # res += epsilon * ufl.dot(v1('+') - v2_artificial('-'), u1('+')) * dS(1)
        # #res += ufl.inner((v1('+') - v2_artificial('-')) * q1('+'), n('+')) * dS(1)
        # res += rho1*epsilon * (-p1('+')*ufl.dot(u1('+'), n('+')) + 2*nu1*ufl.dot(ufl.dot(ufl.grad(v1('+')), u1('+')), n('+')))* dS(1)
        # res += -rho2*epsilon * (-p2_artificial('+')*ufl.dot(u1('+'), n('+')) + 2*nu2*ufl.dot(ufl.dot(ufl.grad(v2_artificial('-')), u1('+')), n('+')))* dS(1)
        # res -= epsilon * sigma1 * kappa1 * ufl.dot(n('+'), u1('+')) * dS(1)
        

        # res += ufl.inner((v2 - v2_prev) / sim_params.DT, u2) * dx(2)  
        # res += ufl.inner(ufl.dot(v2, ufl.grad(v2)), u2) * dx(2)  
        # res += ufl.inner(u2, ufl.grad(p2)) * dx(2)    
        # res += ufl.inner(nu2 * ufl.grad(v2) , ufl.grad(u2)) * dx(2)  
        # res -= ufl.inner(f2, u2) * dx(2)    
        # res += ufl.inner(q2, ufl.div(v2)) * dx(2)
        # # v1_artificial = fem.Function(self.U[3])
        # # v1_artificial.x.array[:] =v2_artificial.x.array[:]
        # # v1_artificial.x.array[:]=1
        # res += (-p2('-')*ufl.dot(u2('-'), n('-')) + nu2*ufl.dot(ufl.dot(ufl.grad(v2('-')), u2('-')), n('-'))) * dS(1)
        # # res += epsilon * ufl.dot(v2('-') - v1('-'), u2('-')) * dS(1)
        # #res += ufl.inner((v2('-') - v1_artificial('-')) * q2('-'), n('-')) * dS(1)
        # res += rho1*epsilon * (-p1_artificial('+')*ufl.dot(u2('-'), n('-')) + 2*nu1*ufl.dot(ufl.dot(ufl.grad(v1_artificial('+')), u2('-')), n('-')))* dS(1)
        # res += -rho2*epsilon * (-p2('-')*ufl.dot(u2('-'), n('-')) + 2*nu2*ufl.dot(ufl.dot(ufl.grad(v2('-')), u2('-')), n('-')))* dS(1)
        # res -= epsilon * sigma1 * kappa1 * ufl.dot(n('-'), u2('-')) * dS(1)

        # self.res = res


        # # Version 8
        # # SUPG and LSIC
        epsilon = 10
        h1 = ufl.Circumradius(self.domain_1)
        tau1_lsic = ufl.sqrt(ufl.dot(v1, v1)+0.01) * h1 / 2
        tau1_supg = 1/ufl.sqrt(1/sim_params.DT**2+ufl.dot(v1, v1)/h1**2+nu1**2/h1**4)
        tau1_pspg = tau1_supg  
        R1_phase1 = (v1 - v1_prev) / sim_params.DT + ufl.dot(v1, ufl.grad(v1)) + ufl.grad(p1) - nu1 * ufl.div(ufl.grad(v1)) - f1
        res = ufl.inner((v1 - v1_prev) / sim_params.DT, u1) * dx(1)  
        res += ufl.inner(ufl.dot(v1, ufl.grad(v1)), u1) * dx(1)  
        res += ufl.inner(u1, ufl.grad(p1)) * dx(1)    
        res += ufl.inner(nu1 * ufl.grad(v1) , ufl.grad(u1)) * dx(1)  
        res -= ufl.inner(f1, u1) * dx(1)
        res += ufl.inner(q1, ufl.div(v1)) * dx(1)
        # LSIC1=tau1_lsic*ufl.div(u1) * ufl.div(v1) * dx(1)
        # res += LSIC1
        # SUPG1 = tau1_supg * ufl.inner(ufl.dot(v1, ufl.grad(u1)), R1_phase1) * dx(1)
        # res += SUPG1     
        # PSPG1 = tau1_pspg * ufl.inner(ufl.grad(q1), R1_phase1) * dx(1)
        # res += PSPG1   
        # v2_artificial = fem.Function(self.U[1])
        # v2_artificial.x.array[:] = 1
        # p1_artificial = fem.Function(self.U[0])
        # p1_artificial.x.array[:] = 1000
        # p2_artificial = fem.Function(self.U[2])
        # p2_artificial.x.array[:] = 20
        # v1_artificial = fem.Function(self.U[3])
        # v1_artificial.x.array[:] = 1
        res += (-p1('+')*ufl.dot(u1('+'), n('+')) + nu1*ufl.dot(ufl.dot(ufl.grad(v1('+')), u1('+')), n('+'))) * dS(1)
        res += epsilon * ufl.dot(v1('+') - v2('-'), u1('+')) * dS(1)
        # res += ufl.inner((v1('+') - v2('-')) * q1('+'), n('+')) * dS(1)
        # res += rho1*epsilon * (-p1('+')*ufl.dot(u1('+'), n('+')) + 2*nu1*ufl.dot(ufl.dot(ufl.grad(v1('+')), u1('+')), n('+')))* dS(1)
        # res += -rho2*epsilon * (-p2('+')*ufl.dot(u1('+'), n('+')) + 2*nu2*ufl.dot(ufl.dot(ufl.grad(v2('-')), u1('+')), n('+')))* dS(1)
        # res -= epsilon * sigma1 * kappa1 * ufl.dot(n('+'), u1('+')) * dS(1)
        h2 = ufl.Circumradius(self.domain_2)
        tau2_lsic = ufl.sqrt(ufl.dot(v2, v2)+0.01) * h2 / 2
        tau2_supg = 1/ufl.sqrt(1/sim_params.DT**2+ufl.dot(v2, v2)/h2**2+nu2**2/h2**4)
        tau2_pspg = tau2_supg
        R1_phase2 = (v2 - v2_prev) / sim_params.DT + ufl.dot(v2, ufl.grad(v2)) + ufl.grad(p2) - nu2 * ufl.div(ufl.grad(v2)) - f2
        res += ufl.inner((v2 - v2_prev) / sim_params.DT, u2) * dx(2)
        res +=ufl.inner((v2 - v2_prev) / sim_params.DT, u2) * dx(2)  
        res +=ufl.inner(ufl.dot(v2, ufl.grad(v2)), u2) * dx(2)  
        res += ufl.inner(u2, ufl.grad(p2)) * dx(2)    
        res += ufl.inner(nu2 * ufl.grad(v2) , ufl.grad(u2)) * dx(2)  
        res -= ufl.inner(f2, u2) * dx(2)
        res += ufl.inner(q2, ufl.div(v2)) * dx(2)
        # LSIC2=tau2_lsic*ufl.div(u2) * ufl.div(v2) * dx(2)
        # res += LSIC2
        # SUPG2 = tau2_supg * ufl.inner(ufl.dot(v2, ufl.grad(u2)), R1_phase2) * dx(2)
        # res += SUPG2     
        # PSPG2 = tau2_pspg * ufl.inner(ufl.grad(q2), R1_phase2) * dx(2)
        # res += PSPG2   
        v1_artificial = fem.Function(self.U[3])
        # v1_artificial.x.array[:] =v2_artificial.x.array[:]
        v1_artificial.x.array[:]=1
        # v1_artificial = fem.Function(self.U[3])
        # v1_artificial.x.array[:] =v2_artificial.x.array[:]
        # v1_artificial.x.array[:]=1
        res += (-p2('-')*ufl.dot(u2('-'), n('-')) + nu2*ufl.dot(ufl.dot(ufl.grad(v2('-')), u2('-')), n('-'))) * dS(1)
        # res += epsilon * ufl.dot(v2('-') - v1('+'), u2('-')) * dS(1)
        # res += ufl.inner((v2('-') - v1('+')) * q2('-'), n('-')) * dS(1)
        res += epsilon * (-p1('+')*ufl.dot(u2('-'), n('-')) + 2*nu1*ufl.dot(ufl.dot(ufl.sym(ufl.grad(v1('+'))), u2('-')), n('-')))* dS(1)
        res += -epsilon * (-p2('-')*ufl.dot(u2('-'), n('-')) + 2*nu2*ufl.dot(ufl.dot(ufl.sym(ufl.grad(v2('-'))), u2('-')), n('-')))* dS(1)
        res -= epsilon * sigma1 * kappa1 * ufl.dot(n('-'), u2('-'))/rho2 * dS(1)

        self.res = res

        bc_essential = []
        ddim=self.domain.topology.dim
        for bc in bc_1:
            if bc._var == "v":  # Dirichlet BC
                bc_fun = fem.Function(self.U[1])  # Must be correct function space!
                bc_fun.interpolate(bc._values)
                dofs = fem.locate_dofs_topological(self.U[1], ddim-1, self.facet_markers_1.find(bc._marker))
                bc_essential.append(fem.dirichletbc(bc_fun, dofs))
            elif bc._var == "vx":
                Q, _ = self.U[1].sub(0).collapse()
                bc_fun = fem.Function(Q)
                dofs = fem.locate_dofs_topological((self.U[1].sub(0), Q),ddim-1, self.facet_markers_1.find(bc._marker))
                bc_essential.append(fem.dirichletbc(bc_fun, dofs,self.U[1].sub(0)))
 
            else:
                raise ValueError(f"Unsupported boundary condition variable: {bc._var}")
        
        self.bc_ess = bc_essential

    


        # Create entity map from integration domain to subdomains
        # Given: Maps from the subdomains to the integration domain by the entity_map_i
        cell_imap_1 = self.domain.topology.index_map(2)
        num_cells_1 = cell_imap_1.size_local + cell_imap_1.num_ghosts
        parent_to_sub_1 = np.full(num_cells_1, -1)
        parent_to_sub_1[self.entity_map_1] = np.arange(len(self.entity_map_1))

        cell_imap_2 = self.domain.topology.index_map(2)
        num_cells_2 = cell_imap_2.size_local + cell_imap_2.num_ghosts
        parent_to_sub_2 = np.full(num_cells_2, -1)
        parent_to_sub_2[self.entity_map_2] = np.arange(len(self.entity_map_2))

        ddim = self.domain.topology.dim
        self.domain.topology.create_connectivity(ddim-1, ddim)
        facet_to_cell = self.domain.topology.connectivity(ddim-1, ddim)
        for facet in self.facet_markers.find(1):
            cells = facet_to_cell.links(facet)
            map_1 = parent_to_sub_1[cells]
            map_2 = parent_to_sub_2[cells]
            parent_to_sub_1[cells] = max(map_1)
            parent_to_sub_2[cells] = max(map_2)
        entity_maps = {self.domain_1:parent_to_sub_1, self.domain_2:parent_to_sub_2}
        self.entity_maps=entity_maps


    def solve_nonlinear(self):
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
            ufl.extract_blocks(self.res), self.sol,
            petsc_options_prefix="rising_bubble_",
            bcs=self.bc_ess,
            petsc_options=petsc_options,
            entity_maps=self.entity_maps
        )
        problem.solver.setConvergenceHistory()
        problem.solver.setMonitor(lambda snes, it, norm: print(f"  Newton {it}: ||F|| = {norm:.4e}", flush=True))
        x = problem.x
        dolfinx.fem.petsc.assign(self.sol, x)
        problem.solver.solve(None, x)
        converged = problem.solver.getConvergedReason()
        num_iter = problem.solver.getIterationNumber()

        if converged < 0:
            petsc_options = {
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
                "mat_mumps_icntl_24": 1,
                "mat_mumps_icntl_25": 0,
                "mat_mumps_cntl_3": 1e-6,
                "snes_max_it": 100,
                "snes_rtol": 1.0e-9,
                "snes_linesearch_type": "bt",
            }
            problem = dolfinx.fem.petsc.NonlinearProblem(
                ufl.extract_blocks(self.res), self.sol,
                petsc_options_prefix="rising_bubble_bt_",
                bcs=self.bc_ess,
                petsc_options=petsc_options,
                entity_maps=self.entity_maps
            )
            x = problem.x
            problem.solver.setConvergenceHistory()
            problem.solver.setMonitor(lambda snes, it, norm: print(f"  Newton(bt) {it}: ||F|| = {norm:.4e}", flush=True))
            dolfinx.fem.petsc.assign(self.sol, x)
            problem.solver.solve(None, x)
            converged = problem.solver.getConvergedReason()
            num_iter = problem.solver.getIterationNumber()

        residuals, lin_solves = problem.solver.getConvergenceHistory()
        print("Nonlinear Solver residuals:")
        print("Convergence reason", converged)
        print(residuals)
        return True

    def solve_LU(self):
        A = fem.petsc.assemble_matrix_block(self.bilinear_form, bcs=self.bc_ess)
        A.assemble()
        b = fem.petsc.assemble_vector_block(self.linear_form, self.bilinear_form, bcs=self.bc_ess)
        ksp = PETSc.KSP()
        ksp.create(self.domain.comm)
        ksp.setOperators(A)
        ksp.setType("preonly")

        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        ksp.getPC().setFactorSetUpSolverType()
        ksp.setFromOptions()

        Th1 = fem.Function(self.U[0])
        qh1 = fem.Function(self.U[1])
        Th2 = fem.Function(self.U[2])
        qh2 = fem.Function(self.U[3])
        self.sol = [Th1, qh1, Th2, qh2]
        x = A.createVecRight()

        ksp.solve(b, x)
        maps = [
            (
                si.function_space.dofmap.index_map,
                si.function_space.dofmap.index_map_bs,
            )
            for si in self.sol
        ]
        local_x = dolfinx.cpp.la.petsc.get_local_vectors(x, maps)
        for lx, s in zip(local_x, self.sol):
            s.x.array[:] = lx
            s.x.scatter_forward()
        self.temperatures = [Th1, Th2]
        self.heat_fluxes = [qh1, qh2]

    def solve_LU_nest(self):
        A = fem.petsc.assemble_matrix_nest(self.bilinear_form, bcs=self.bc_ess)
        A.assemble()
        b = fem.petsc.assemble_vector_nest(self.linear_form)
        fem.petsc.apply_lifting_nest(b, self.bilinear_form,
                                     bcs=self.bc_ess)
        for b_sub in b.getNestSubVecs():
            b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD,
                              mode=PETSc.ScatterMode.REVERSE)
        bcs0 = fem.bcs_by_block(fem.extract_function_spaces(self.linear_form),
                                self.bc_ess)
        fem.petsc.set_bc_nest(b, bcs0)
        ksp = PETSc.KSP()
        ksp.create(self.domain.comm)
        ksp.setOperators(A)
        ksp.setType("preonly")

        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        ksp.getPC().setFactorSetUpSolverType()
        ksp.setFromOptions()

        Th1 = fem.Function(self.U[0])
        qh1 = fem.Function(self.U[1])
        Th2 = fem.Function(self.U[2])
        qh2 = fem.Function(self.U[3])
        
        x = PETSc.Vec().createNest([la.create_petsc_vector_wrap(Th1.x),
                                    la.create_petsc_vector_wrap(qh1.x),
                                    la.create_petsc_vector_wrap(Th2.x),
                                    la.create_petsc_vector_wrap(qh2.x)])

        ksp.solve(b, x)
        self.sol = [Th1, qh1, Th2, qh2]
        self.temperatures = [Th1, Th2]
        self.heat_fluxes = [qh1, qh2]

    def interface_velocity(self, mat_params, interface_dof_coords, nh_vals):
        H = mat_params.H
        eta = mat_params.ETA
        mu = mat_params.MU
        tau = mat_params.TAU
        vel_1 = mm.evaluate_function(interface_dof_coords, self.sol[1])
        interface_velocity = (
            (np.sum(vel_1, axis=1)))
        return vel_1

class RisingBubbleDonat:
    def __init__(self,
                 domain: mesh.Mesh,
                 facet_markers: mesh.MeshTags,
                 cell_markers: mesh.MeshTags):
        ddim = domain.geometry.dim
        cell_name = domain.topology.cell_name()

        P1 = basix.ufl.element("Lagrange", cell_name, 1)
        P1_vec = basix.ufl.element("Lagrange", cell_name, 1, shape=(ddim, ))
        P2_vec = basix.ufl.element("Lagrange", cell_name, 2, shape=(ddim, ))

        domain_1, entity_map_1, vertex_map_1, _ = mesh.create_submesh(domain, ddim, cell_markers.find(1))
        domain_2, entity_map_2, vertex_map_2, _ = mesh.create_submesh(domain, ddim, cell_markers.find(2))
        
        domain_1.topology.create_connectivity(1, 2)
        domain_2.topology.create_connectivity(1, 2)

        facet_markers_1, _ = transfer_meshtags_to_submesh(domain, facet_markers, domain_1, vertex_map_1, entity_map_1)
        facet_markers_2, _ = transfer_meshtags_to_submesh(domain, facet_markers, domain_2, vertex_map_2, entity_map_2)
        
        V_p1 = fem.functionspace(domain_1, P1)
        V_v1 = fem.functionspace(domain_1, P2_vec)

        V_p2 = fem.functionspace(domain_2, P1)
        V_v2 = fem.functionspace(domain_2, P2_vec)

        V_global = ufl.MixedFunctionSpace(V_p1, V_v1, V_p2, V_v2)

        self.U = [V_p1, V_v1, V_p2, V_v2]
        self.U_global = V_global
        self.var_ownership = (2, 2)
        self.domain = domain
        self.facet_markers = facet_markers
        self.cell_markers = cell_markers
        self.entity_map_1 = entity_map_1
        self.entity_map_2 = entity_map_2
        self.vertex_map_1 = vertex_map_1
        self.vertex_map_2 = vertex_map_2

        self.facet_markers_1 = facet_markers_1
        self.facet_markers_2 = facet_markers_2

        self.domain_1 = domain_1
        self.domain_2 = domain_2

        self.sol = None

    def assemble_system(self, u_prev, bcs, sim_params, mat_params, curvature=None, curvature_vec=None, use_laplace_beltrami=False, normal_smooth=None, u_prev2=None, **kwargs):
        self.u_prev = u_prev
        dx = ufl.Measure("cell", self.domain, subdomain_data=self.cell_markers)
        ds = ufl.Measure("exterior_facet", self.domain,
                         subdomain_data=self.facet_markers)
        dS = custom_interior_measure(self.domain,
                                     self.facet_markers,
                                     self.cell_markers,
                                     1)
        n = ufl.FacetNormal(self.domain)
        I = ufl.Identity(self.domain)
        p1_prev, v1_prev, p2_prev, v2_prev = u_prev
        # BDF2: if u_prev2 is provided, use 2nd order time discretization
        use_bdf2 = u_prev2 is not None
        if use_bdf2:
            p1_prev2, v1_prev2, p2_prev2, v2_prev2 = u_prev2

        bc_1 = bcs[0]
        bc_2 = bcs[1]

        p1 = fem.Function(self.U[0])
        v1 = fem.Function(self.U[1])
        p2 = fem.Function(self.U[2])
        v2 = fem.Function(self.U[3])
        p1.x.array[:] = p1_prev.x.array[:]
        v1.x.array[:] = v1_prev.x.array[:]
        p2.x.array[:] = p2_prev.x.array[:]
        v2.x.array[:] = v2_prev.x.array[:]
        self.sol = [p1,v1,p2,v2]
        q1, u1, q2, u2 = ufl.TestFunctions(self.U_global)
        self.trials = ufl.TrialFunctions(self.U_global)

        nondim_weak = bool(kwargs.get("nondim_weak", False))
        re_number = float(kwargs.get("re_number", 35.0))
        eo_number = float(kwargs.get("eo_number", 10.0))
        if nondim_weak:
            if re_number <= 0.0 or eo_number <= 0.0:
                raise ValueError("re_number and eo_number must be positive")
            # Equivalent nondimensional-parameter form around Hysing TC1.
            # Re=35, Eo=10 reproduces the dimensional mainline exactly;
            # changing Re/Eo perturbs viscosity/surface tension consistently.
            gravity = 0.98
            rho1_value = 1000.0
            rho2_value = 100.0
            re_ref = 35.0
            eo_ref = 10.0
            mu1_value = 10.0 * (re_ref / re_number)
            mu2_value = 1.0 * (re_ref / re_number)
            sigma_value = 24.5 * (eo_ref / eo_number)
        else:
            gravity = 0.98
            rho1_value = 1000.0
            rho2_value = 100.0
            mu1_value = 10.0
            mu2_value = 1.0
            sigma_value = 24.5

        f1 = fem.Constant(self.domain_1, PETSc.ScalarType((0, -gravity)))
        f2 = fem.Constant(self.domain_2, PETSc.ScalarType((0, -gravity)))
        mu1 = fem.Constant(self.domain_1, PETSc.ScalarType(mu1_value))
        mu2 = fem.Constant(self.domain_2, PETSc.ScalarType(mu2_value))
        if not use_laplace_beltrami and curvature is not None:
            kappa = curvature  # Use the computed curvature function
            kappa.x.array[:] *= -1  # Flip sign: n_phys (level set) vs n('+') (facet) have opposite directions
        else:
            kappa = fem.Constant(self.domain, PETSc.ScalarType(4))  # Default fallback (unused in LB mode)
        sigma = fem.Constant(self.domain, PETSc.ScalarType(sigma_value))
        rho1 = fem.Constant(self.domain, PETSc.ScalarType(rho1_value)) # Density of fluid 
        rho2 = fem.Constant(self.domain, PETSc.ScalarType(rho2_value)) # Density of bubble    
        # Domain 1
        # Time derivative: BDF2 or Backward Euler
        if use_bdf2:
            dv1_dt = (1.5*v1 - 2.0*v1_prev + 0.5*v1_prev2) / sim_params.DT
        else:
            dv1_dt = (v1 - v1_prev) / sim_params.DT
        res = ufl.inner(rho1 * dv1_dt, u1) * dx(1)
        res += ufl.inner(rho1 * ufl.dot(v1, ufl.grad(v1)), u1) * dx(1)
        res +=  2*ufl.inner(mu1 * ufl.sym(ufl.grad(v1)), ufl.sym(ufl.grad(u1))) * dx(1)
        res -= p1 * ufl.div(u1) * dx(1)
        res -= rho1*ufl.inner(f1, u1) * dx(1)
        res += q1 * ufl.div(v1) * dx(1)
        residual_1 = (rho1 * (v1 - v1_prev) / sim_params.DT
                      - mu1 * ufl.div(ufl.grad(v1))
                      + rho1 * ufl.dot(v1, ufl.grad(v1))
                      + ufl.grad(p1)
                      - rho1 * f1)
        stab_1 = ufl.dot(v1, ufl.grad(u1))
        tau_supg_1 = (1 / ufl.sqrt(1 / sim_params.DT**2 + 4*ufl.dot(v1, v1) / ufl.Circumradius(self.domain_1)**2 + 9*4*4*mu1**2 / ufl.Circumradius(self.domain_1)**4))
        tau_pspg_1 = ufl.Circumradius(self.domain_1)**2 / mu1
        #res += tau_supg_1 * ufl.inner(stab_1, residual_1) * dx(1)
        #res += tau_pspg_1 * ufl.inner(ufl.grad(q1), residual_1) * dx(1)
        # Domain 2
        # Time derivative: BDF2 or Backward Euler
        if use_bdf2:
            dv2_dt = (1.5*v2 - 2.0*v2_prev + 0.5*v2_prev2) / sim_params.DT
        else:
            dv2_dt = (v2 - v2_prev) / sim_params.DT
        res += ufl.inner(rho2 * dv2_dt, u2) * dx(2)
        res += ufl.inner(rho2 * ufl.dot(v2, ufl.grad(v2)), u2) * dx(2)
        res += 2*ufl.inner(mu2 * ufl.sym(ufl.grad(v2)), ufl.sym(ufl.grad(u2))) * dx(2)
        res -= p2 * ufl.div(u2) * dx(2)
        res -= rho2*ufl.inner(f2, u2) * dx(2)
        res += q2 * ufl.div(v2) * dx(2)
        residual_2 = (rho2 * (v2 - v2_prev) / sim_params.DT
                      - mu2 * ufl.div(ufl.grad(v2))
                      + rho2 * ufl.dot(v2, ufl.grad(v2))
                      + ufl.grad(p2)
                      - rho2 * f2)
        stab_2 = ufl.dot(v2, ufl.grad(u2))
        tau_supg_2 = (1 / ufl.sqrt(1 / sim_params.DT**2 + 4*ufl.dot(v2, v2) / ufl.Circumradius(self.domain_2)**2 + 9*4*4*mu2**2 / ufl.Circumradius(self.domain_2)**4))
        tau_pspg_2 = ufl.Circumradius(self.domain_2)**2 / mu2
        #res += tau_supg_2 * ufl.inner(stab_2, residual_2) * dx(2)
        #res += tau_pspg_2 * ufl.inner(ufl.grad(q2), residual_2) * dx(2)

        # Interface conditions
        normal = n('+')
        nu_avg = 2 * mu1 * mu2 / (mu1 + mu2)
        h_avg = ufl.avg(ufl.CellDiameter(self.domain))
        alpha = kwargs.get('nitsche_alpha', 100) # Nitsche parameter
        v_jump = v1('+') - v2('-')
        u_jump = u1('+') - u2('-')
        sigma_1 = -p1('+') * ufl.Identity(2) + 2*mu1 * ufl.sym(ufl.grad(v1('+')))
        sigma_2 = -p2('-') * ufl.Identity(2) + 2*mu2 * ufl.sym(ufl.grad(v2('-')))
        Psi_1 = -q1('+') * ufl.Identity(2) + 2*mu1 * ufl.sym(ufl.grad(u1('+')))
        Psi_2 = -q2('-') * ufl.Identity(2) + 2*mu2 * ufl.sym(ufl.grad(u2('-')))

        # Penalty
        res += alpha * nu_avg / h_avg * ufl.inner(v_jump, u_jump) * dS(1)
        # Symmetry
        res += -ufl.dot(ufl.dot(1/2 * (Psi_1 + Psi_2), normal), v_jump) * dS(1)
        # Consistency
        res += -ufl.dot(ufl.dot(1/2 * (sigma_1 + sigma_2), normal), u_jump) * dS(1)
        # Curvature term (surface tension)
        if use_laplace_beltrami:
            I = ufl.Identity(self.domain.geometry.dim)
            if normal_smooth is not None:
                # Use pre-normalized normal (CG2 FEM function)
                n_avg = ufl.avg(normal_smooth)
                n_s = n_avg / ufl.sqrt(ufl.inner(n_avg, n_avg) + 1.0e-14)
                P = I - ufl.outer(n_s, n_s)
            else:
                # Fallback: facet normal (piecewise constant, less stable)
                P = I - ufl.outer(normal, normal)
            u_avg = 0.5 * (u1('+') + u2('-'))
            grad_u = ufl.grad(u_avg)
            grad_u_t = grad_u * P
            res += -sigma * ufl.inner(P, grad_u_t) * dS(1)
        elif curvature_vec is not None:
            # Spline vector curvature path: -σ κn · {u}
            kappa_n = curvature_vec
            res += -ufl.inner(sigma * kappa_n, 1/2 * (u1('+') + u2('-'))) * dS(1)
        else:
            if curvature is None:
                raise ValueError("Curvature parameter is missing!")
            res += -ufl.dot(sigma * kappa * normal, 1/2 * (u1('+') + u2('-'))) * dS(1)

        # Net surface-tension force, useful as a consistency check.
        if curvature_vec is not None:
            e_y = fem.Constant(self.domain, PETSc.ScalarType((0.0, 1.0)))
            F_sigma_y_form = sigma * ufl.inner(curvature_vec, e_y) * dS(1)
            F_sigma_y = fem.assemble_scalar(fem.form(F_sigma_y_form))
            F_buoy = (rho1_value - rho2_value) * gravity * np.pi * 0.25**2  # reference buoyancy
            print(f"  [CHECK] F_sigma_y = {F_sigma_y:.6f}, F_buoy = {F_buoy:.4f}, ratio = {abs(F_sigma_y)/F_buoy:.6f}")

        self.res = res


        # # Interior pressure pin: progressive radius search + find closest
        # V_p1 = self.U[0]
        # target = np.array([0.5, 1.7], dtype=np.float64)
        # tx, ty = float(target[0]), float(target[1])

        # # Progressive radius search to handle remesh variations
        # r_list = [1e-6, 1e-4, 1e-2, 1e-1]
        # candidate_dofs = np.array([], dtype=np.int32)
        # search_radius = 0.0

        # for r in r_list:
        #     candidate_dofs = fem.locate_dofs_geometrical(
        #         V_p1,
        #         lambda x, tx=tx, ty=ty, r=r: (x[0]-tx)**2 + (x[1]-ty)**2 < r**2
        #     )
        #     if len(candidate_dofs) > 0:
        #         search_radius = r
        #         break

        # if len(candidate_dofs) == 0:
        #     raise RuntimeError(f"No pressure dof found near ({tx}, {ty}) even with r={r_list[-1]}")

        # # Find the closest DOF among candidates
        # dof_coords = V_p1.tabulate_dof_coordinates()
        # cand_xy = dof_coords[candidate_dofs, :2]
        # dist = np.linalg.norm(cand_xy - target, axis=1)
        # k = int(np.argmin(dist))

        # closest_dof = candidate_dofs[k:k+1]  # Keep as array shape (1,)
        # closest_point = cand_xy[k]
        # min_dist = float(dist[k])


        # # Create BC for p1 (Function already contains function space info)
        # pressure_ref = fem.Function(V_p1)
        # pressure_ref.x.array[:] = 0.0
        # bc_essential = []
        # bc_essential.append(fem.dirichletbc(pressure_ref, closest_dof))
        #         # Get DOF in top right corner for pressure_1
        # # box = sim_params.BOX_COORDS  # (x_min, y_min, x_max, y_max)
    
        # # # Choose which corner to pin (e.g., top-left corner)
        # # x_corner = box[0]  # left edge
        # # y_corner = box[3]  # top edge
        # # # dofs = fem.locate_dofs_geometrical(self.U[0], lambda x: np.logical_and(np.isclose(x[0], 0), np.isclose(x[1], 2)))
        # # dofs = fem.locate_dofs_geometrical(
        # # self.U[0], 
        # # lambda x: np.logical_and(
        # #     np.isclose(x[0], x_corner), 
        # #     np.isclose(x[1], y_corner)
        # # ))
        # # pressure_reference = fem.Function(self.U[0])
        # # pressure_reference.x.array[:] = 0
        # # bc_essential = []
        # # bc_essential.append(fem.dirichletbc(pressure_reference, dofs))
        # self.res = res
        # ddim=self.domain.topology.dim
        # for bc in bc_1:
        #     if bc._var == "v":  # Dirichlet BC
        #         bc_fun = fem.Function(self.U[1])  # Must be correct function space!
        #         bc_fun.interpolate(bc._values)
        #         dofs = fem.locate_dofs_topological(self.U[1], ddim-1, self.facet_markers_1.find(bc._marker))
        #         bc_essential.append(fem.dirichletbc(bc_fun, dofs))
        #     elif bc._var == "vx":
        #         Q, _ = self.U[1].sub(0).collapse()
        #         bc_fun = fem.Function(Q)
        #         dofs = fem.locate_dofs_topological((self.U[1].sub(0), Q), ddim-1, self.facet_markers_1.find(bc._marker))
        #         bc_essential.append(fem.dirichletbc(bc_fun, dofs,self.U[1].sub(0)))
        #     else:
        #         raise ValueError(f"Unsupported boundary condition variable: {bc._var}")
        
        # self.bc_ess = bc_essential

        # entity_maps: pass raw EntityMap objects directly (dolfinx 0.10 API)
        self.entity_maps = [self.entity_map_1, self.entity_map_2]

        # Pressure pinpoint condition
        bc_essential = []
        ddim=self.domain.topology.dim
        box = sim_params.BOX_COORDS  # (x_min, y_min, x_max, y_max)
        # Choose which corner to pin (e.g., top-left corner)
        x_corner = box[0]  # left edge
        y_corner = box[3]  # top edge
        dofs = fem.locate_dofs_geometrical(
        self.U[0], 
        lambda x: np.logical_and(
            np.isclose(x[0], x_corner), 
            np.isclose(x[1], y_corner)
        ))
        pressure_reference = fem.Function(self.U[0])
        pressure_reference.x.array[:] = 0
        bc_essential.append(fem.dirichletbc(pressure_reference, dofs))
        for bc in bc_1:
            if bc._var == "v":  # Dirichlet BC
                bc_fun = fem.Function(self.U[1])  # Must be correct function space!
                bc_fun.interpolate(bc._values)
                dofs = fem.locate_dofs_topological(self.U[1], ddim-1, self.facet_markers_1.find(bc._marker))
                bc_essential.append(fem.dirichletbc(bc_fun, dofs))
            elif bc._var == "vx":
                Q, _ = self.U[1].sub(0).collapse()
                bc_fun = fem.Function(Q)
                dofs = fem.locate_dofs_topological((self.U[1].sub(0), Q), ddim-1, self.facet_markers_1.find(bc._marker))
                bc_essential.append(fem.dirichletbc(bc_fun, dofs,self.U[1].sub(0)))
            else:
                raise ValueError(f"Unsupported boundary condition variable: {bc._var}")
        self.res = res
        self.bc_ess = bc_essential

    def solve_nonlinear(self):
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
            ufl.extract_blocks(self.res), self.sol,
            petsc_options_prefix="rising_bubble_",
            bcs=self.bc_ess,
            petsc_options=petsc_options,
            entity_maps=self.entity_maps
        )
        problem.solver.setConvergenceHistory()
        problem.solver.setMonitor(lambda snes, it, norm: print(f"  Newton {it}: ||F|| = {norm:.4e}", flush=True))
        x = problem.x
        dolfinx.fem.petsc.assign(self.sol, x)
        problem.solver.solve(None, x)
        converged = problem.solver.getConvergedReason()
        num_iter = problem.solver.getIterationNumber()

        if converged < 0:
            petsc_options = {
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
                "mat_mumps_icntl_24": 1,
                "mat_mumps_icntl_25": 0,
                "mat_mumps_cntl_3": 1e-6,
                "snes_max_it": 100,
                "snes_rtol": 1.0e-9,
                "snes_linesearch_type": "bt",
            }
            problem = dolfinx.fem.petsc.NonlinearProblem(
                ufl.extract_blocks(self.res), self.sol,
                petsc_options_prefix="rising_bubble_bt_",
                bcs=self.bc_ess,
                petsc_options=petsc_options,
                entity_maps=self.entity_maps
            )
            x = problem.x
            problem.solver.setConvergenceHistory()
            problem.solver.setMonitor(lambda snes, it, norm: print(f"  Newton(bt) {it}: ||F|| = {norm:.4e}", flush=True))
            dolfinx.fem.petsc.assign(self.sol, x)
            problem.solver.solve(None, x)
            converged = problem.solver.getConvergedReason()
            num_iter = problem.solver.getIterationNumber()

        residuals, lin_solves = problem.solver.getConvergenceHistory()
        reason_map = {
            2: "FNORM_ABS (||F|| < atol)",
            3: "FNORM_RELATIVE (||F||/||F0|| < rtol)",
            4: "SNORM_RELATIVE (step size small)",
            5: "ITS (max iterations)",
            -3: "DIVERGED: linear solve failed",
            -4: "DIVERGED: NaN",
            -5: "DIVERGED: max iterations",
            -6: "DIVERGED: line search failed",
        }
        reason_str = reason_map.get(converged, f"code {converged}")
        ok = converged in (2, 3)
        rel = residuals[-1] / residuals[0] if len(residuals) > 1 else float('nan')
        print(f"  Solver: {reason_str}  |  {'OK' if ok else 'WARNING: NOT converged'}  |  ||F||_rel = {rel:.2e}  ({num_iter} iters)")
        return True

    # def solve_LU(self):
    #     A = fem.petsc.assemble_matrix_block(self.bilinear_form, bcs=self.bc_ess)
    #     A.assemble()
    #     b = fem.petsc.assemble_vector_block(self.linear_form, self.bilinear_form, bcs=self.bc_ess)
    #     ksp = PETSc.KSP()
    #     ksp.create(self.domain.comm)
    #     ksp.setOperators(A)
    #     ksp.setType("preonly")

    #     ksp.getPC().setType("lu")
    #     ksp.getPC().setFactorSolverType("mumps")
    #     ksp.getPC().setFactorSetUpSolverType()
    #     ksp.setFromOptions()

    #     Th1 = fem.Function(self.U[0])
    #     qh1 = fem.Function(self.U[1])
    #     Th2 = fem.Function(self.U[2])
    #     qh2 = fem.Function(self.U[3])
    #     self.sol = [Th1, qh1, Th2, qh2]
    #     x = A.createVecRight()

    #     ksp.solve(b, x)
    #     maps = [
    #         (
    #             si.function_space.dofmap.index_map,
    #             si.function_space.dofmap.index_map_bs,
    #         )
    #         for si in self.sol
    #     ]
    #     local_x = dolfinx.cpp.la.petsc.get_local_vectors(x, maps)
    #     for lx, s in zip(local_x, self.sol):
    #         s.x.array[:] = lx
    #         s.x.scatter_forward()
    #     self.temperatures = [Th1, Th2]
    #     self.heat_fluxes = [qh1, qh2]

    # def solve_LU_nest(self):
    #     A = fem.petsc.assemble_matrix_nest(self.bilinear_form, bcs=self.bc_ess)
    #     A.assemble()
    #     b = fem.petsc.assemble_vector_nest(self.linear_form)
    #     fem.petsc.apply_lifting_nest(b, self.bilinear_form,
    #                                  bcs=self.bc_ess)
    #     for b_sub in b.getNestSubVecs():
    #         b_sub.ghostUpdate(addv=PETSc.InsertMode.ADD,
    #                           mode=PETSc.ScatterMode.REVERSE)
    #     bcs0 = fem.bcs_by_block(fem.extract_function_spaces(self.linear_form),
    #                             self.bc_ess)
    #     fem.petsc.set_bc_nest(b, bcs0)
    #     ksp = PETSc.KSP()
    #     ksp.create(self.domain.comm)
    #     ksp.setOperators(A)
    #     ksp.setType("preonly")

    #     ksp.getPC().setType("lu")
    #     ksp.getPC().setFactorSolverType("mumps")
    #     ksp.getPC().setFactorSetUpSolverType()
    #     ksp.setFromOptions()

    #     Th1 = fem.Function(self.U[0])
    #     qh1 = fem.Function(self.U[1])
    #     Th2 = fem.Function(self.U[2])
    #     qh2 = fem.Function(self.U[3])
        
    #     x = PETSc.Vec().createNest([la.create_petsc_vector_wrap(Th1.x),
    #                                 la.create_petsc_vector_wrap(qh1.x),
    #                                 la.create_petsc_vector_wrap(Th2.x),
    #                                 la.create_petsc_vector_wrap(qh2.x)])

    #     ksp.solve(b, x)
    #     self.sol = [Th1, qh1, Th2, qh2]
    #     self.temperatures = [Th1, Th2]
    #     self.heat_fluxes = [qh1, qh2]

    # def interface_velocity(self, mat_params, interface_dof_coords, nh_vals):
    #     H = mat_params.H
    #     eta = mat_params.ETA
    #     mu = mat_params.MU
    #     tau = mat_params.TAU
    #     vel_1 = mm.evaluate_function(interface_dof_coords, self.sol[1])
    #     interface_velocity = (
    #         (np.sum(vel_1, axis=1)))
    #     return vel_1
    def interface_velocity(self, mat_params, interface_dof_coords, nh_vals):
        """
        Compute the interface velocity for the rising bubble problem.
        Supports several interface-velocity closures for debugging mesh motion.
        """
        def project_normal(v):
            nh = np.asarray(nh_vals, dtype=np.float64)
            denom = np.sum(nh * nh, axis=1, keepdims=True)
            denom = np.where(denom < 1e-14, 1.0, denom)
            return (np.sum(v * nh, axis=1, keepdims=True) / denom) * nh

        override = getattr(self, "_interface_trace_override", None)
        if override is not None:
            coords2d = np.asarray(interface_dof_coords[:, :2], dtype=np.float64)
            s_query = _point_to_curve_s_2d(coords2d, override["poly"])
            v1_vals = _interp_trace_values(s_query, override["s"], override["v1"])
            v2_vals = _interp_trace_values(s_query, override["s"], override["v2"])
        else:
            v1_vals = mm.evaluate_function(interface_dof_coords, self.sol[1])
            v2_vals = mm.evaluate_function(interface_dof_coords, self.sol[3])
        mode = getattr(type(self), "_iv_mode", "avg")
        normal_only = False
        if mode.startswith("normal_"):
            normal_only = True
            mode = mode[len("normal_"):]

        vel = None
        if mode == "avg":
            vel = 0.5 * (v1_vals + v2_vals)
        elif mode == "rho_avg":
            rho1 = 1000.0
            rho2 = 100.0
            w1 = rho1 / (rho1 + rho2)
            w2 = rho2 / (rho1 + rho2)
            vel = w1 * v1_vals + w2 * v2_vals
        elif mode == "mu_avg":
            mu1 = 10.0
            mu2 = 1.0
            w1 = mu1 / (mu1 + mu2)
            w2 = mu2 / (mu1 + mu2)
            vel = w1 * v1_vals + w2 * v2_vals
        elif mode == "v1":
            vel = v1_vals
        elif mode == "v2":
            vel = v2_vals
        else:
            raise ValueError(f"Unsupported interface velocity mode: {mode}")

        return project_normal(vel) if normal_only else vel

  
    
