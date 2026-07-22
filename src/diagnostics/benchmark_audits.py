"""Diagnostic audit routines for rising-bubble runs."""

from __future__ import annotations

import numpy as np
import scipy as sp
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

import moving_mesh as mm


def print_remesh_velocity_audit(v1_before, v2_before, v1_after, v2_after):
    """Report how much remesh+interpolation changes velocity-derived quantities."""
    rho1_val, rho2_val = 1000.0, 100.0
    dx1_b = ufl.dx(domain=v1_before.function_space.mesh)
    dx2_b = ufl.dx(domain=v2_before.function_space.mesh)
    dx1_a = ufl.dx(domain=v1_after.function_space.mesh)
    dx2_a = ufl.dx(domain=v2_after.function_space.mesh)

    E1_before = fem.assemble_scalar(fem.form(0.5 * rho1_val * ufl.inner(v1_before, v1_before) * dx1_b))
    E2_before = fem.assemble_scalar(fem.form(0.5 * rho2_val * ufl.inner(v2_before, v2_before) * dx2_b))
    My1_before = fem.assemble_scalar(fem.form(rho1_val * v1_before[1] * dx1_b))
    My2_before = fem.assemble_scalar(fem.form(rho2_val * v2_before[1] * dx2_b))
    D1_before = fem.assemble_scalar(fem.form(ufl.div(v1_before) ** 2 * dx1_b))
    D2_before = fem.assemble_scalar(fem.form(ufl.div(v2_before) ** 2 * dx2_b))

    E1_after = fem.assemble_scalar(fem.form(0.5 * rho1_val * ufl.inner(v1_after, v1_after) * dx1_a))
    E2_after = fem.assemble_scalar(fem.form(0.5 * rho2_val * ufl.inner(v2_after, v2_after) * dx2_a))
    My1_after = fem.assemble_scalar(fem.form(rho1_val * v1_after[1] * dx1_a))
    My2_after = fem.assemble_scalar(fem.form(rho2_val * v2_after[1] * dx2_a))
    D1_after = fem.assemble_scalar(fem.form(ufl.div(v1_after) ** 2 * dx1_a))
    D2_after = fem.assemble_scalar(fem.form(ufl.div(v2_after) ** 2 * dx2_a))

    def rel_change(after, before):
        scale = max(abs(before), 1.0e-14)
        return (after - before) / scale

    print(
        "  [REMESH-VEL] "
        f"dE1={rel_change(E1_after, E1_before):+.3e}, "
        f"dE2={rel_change(E2_after, E2_before):+.3e}, "
        f"dMy1={rel_change(My1_after, My1_before):+.3e}, "
        f"dMy2={rel_change(My2_after, My2_before):+.3e}, "
        f"dDiv1={rel_change(D1_after, D1_before):+.3e}, "
        f"dDiv2={rel_change(D2_after, D2_before):+.3e}"
    )


def _assemble_global_scalar(form, comm):
    value = fem.assemble_scalar(form)
    return float(comm.allreduce(value, op=MPI.SUM)) if "MPI" in globals() else float(value)


def _interface_neighbor_dx(domain, facet_markers, tag=1):
    """Return dx over cells incident to interface facets on one submesh."""
    tdim = domain.topology.dim
    fdim = tdim - 1
    facets = facet_markers.find(tag)
    if len(facets) == 0:
        return None

    domain.topology.create_connectivity(fdim, tdim)
    f_to_c = domain.topology.connectivity(fdim, tdim)
    cells = []
    for facet in facets:
        cells.extend(f_to_c.links(int(facet)))
    if not cells:
        return None

    cells = np.asarray(sorted(set(int(c) for c in cells)), dtype=np.int32)
    values = np.ones(len(cells), dtype=np.int32)
    tags = mesh.meshtags(domain, tdim, cells, values)
    return ufl.Measure("cell", domain=domain, subdomain_data=tags)


def _velocity_phase_metrics(v_func, facet_markers, rho, mu):
    """Integral diagnostics for one phase velocity field."""
    domain = v_func.function_space.mesh
    comm = domain.comm
    dx = ufl.Measure("dx", domain=domain)
    eps = ufl.sym(ufl.grad(v_func))

    kinetic = _assemble_global_scalar(fem.form(0.5 * rho * ufl.inner(v_func, v_func) * dx), comm)
    my = _assemble_global_scalar(fem.form(rho * v_func[1] * dx), comm)
    div_l2_sq = _assemble_global_scalar(fem.form(ufl.div(v_func) ** 2 * dx), comm)
    phi = _assemble_global_scalar(fem.form(2.0 * mu * ufl.inner(eps, eps) * dx), comm)

    dx_if = _interface_neighbor_dx(domain, facet_markers, tag=1)
    if dx_if is None:
        phi_if = 0.0
        vol_if = 0.0
    else:
        phi_if = _assemble_global_scalar(fem.form(2.0 * mu * ufl.inner(eps, eps) * dx_if(1)), comm)
        vol_if = _assemble_global_scalar(fem.form(1.0 * dx_if(1)), comm)

    return {
        "K": kinetic,
        "My": my,
        "D2": div_l2_sq,
        "Phi": phi,
        "Phi_if": phi_if,
        "Vol_if": vol_if,
    }


def _rel_delta(after, before):
    return (after - before) / max(abs(before), 1.0e-14)


def transfer_audit_one_step(step, time_value, v1_before, v2_before, fm1_before, fm2_before,
                            v1_after, v2_after, fm1_after, fm2_after,
                            label="TRANSFER-AUDIT"):
    """Audit how remesh+interpolation changes velocity state before the next solve."""
    rho1_val, rho2_val = 1000.0, 100.0
    mu1_val, mu2_val = 10.0, 1.0

    before1 = _velocity_phase_metrics(v1_before, fm1_before, rho1_val, mu1_val)
    before2 = _velocity_phase_metrics(v2_before, fm2_before, rho2_val, mu2_val)
    after1 = _velocity_phase_metrics(v1_after, fm1_after, rho1_val, mu1_val)
    after2 = _velocity_phase_metrics(v2_after, fm2_after, rho2_val, mu2_val)

    before = {
        "K": before1["K"] + before2["K"],
        "My": before1["My"] + before2["My"],
        "D": np.sqrt(max(before1["D2"] + before2["D2"], 0.0)),
        "Phi": before1["Phi"] + before2["Phi"],
        "Phi_if": before1["Phi_if"] + before2["Phi_if"],
        "Vol_if": before1["Vol_if"] + before2["Vol_if"],
    }
    after = {
        "K": after1["K"] + after2["K"],
        "My": after1["My"] + after2["My"],
        "D": np.sqrt(max(after1["D2"] + after2["D2"], 0.0)),
        "Phi": after1["Phi"] + after2["Phi"],
        "Phi_if": after1["Phi_if"] + after2["Phi_if"],
        "Vol_if": after1["Vol_if"] + after2["Vol_if"],
    }

    row = {
        "step": int(step),
        "time": float(time_value),
    }
    for name in ("K", "My", "D", "Phi", "Phi_if", "Vol_if"):
        row[f"{name}_before"] = before[name]
        row[f"{name}_after"] = after[name]
        row[f"{name}_delta"] = after[name] - before[name]
        row[f"{name}_rel"] = _rel_delta(after[name], before[name])

    print(
        f"  [{label}] "
        f"step={step}, t={time_value:.4f}, "
        f"dK={row['K_rel']:+.3e}, dMy={row['My_rel']:+.3e}, "
        f"dDiv={row['D_rel']:+.3e}, dPhi={row['Phi_rel']:+.3e}, "
        f"dPhi_if={row['Phi_if_rel']:+.3e}, "
        f"Phi_if(before/after)=({before['Phi_if']:.3e},{after['Phi_if']:.3e})"
    )
    return row


def _vertical_momentum_total(v1_func, v2_func):
    """Density-weighted vertical momentum over the two phase meshes."""
    rho1_val, rho2_val = 1000.0, 100.0
    dx1 = ufl.Measure("dx", domain=v1_func.function_space.mesh)
    dx2 = ufl.Measure("dx", domain=v2_func.function_space.mesh)
    my1 = _assemble_global_scalar(
        fem.form(rho1_val * v1_func[1] * dx1),
        v1_func.function_space.mesh.comm,
    )
    my2 = _assemble_global_scalar(
        fem.form(rho2_val * v2_func[1] * dx2),
        v2_func.function_space.mesh.comm,
    )
    return my1 + my2


def transfer_my_decomposition_one_step(step, time_value, v1_old, v2_old,
                                       v1_after, v2_after, U1_new, U2_new,
                                       allow_candidate_fallback,
                                       remesh_transfer_full_velocity_fn):
    """
    Split the vertical-momentum jump across remeshing into geometry and
    velocity-transfer parts.

    A: old velocity integrated on old phase geometry.
    B: the same old full-domain velocity sampled on the new phase geometry.
    C: the actually transferred velocity on the new phase geometry.

    B - A isolates density/phase-geometry reassignment. C - B isolates the
    velocity remap algorithm on the already changed geometry.
    """
    v1_old_on_new, stats1 = remesh_transfer_full_velocity_fn(
        v1_old,
        v2_old,
        U1_new,
        allow_candidate_fallback=allow_candidate_fallback,
        preferred_phase=1,
    )
    v2_old_on_new, stats2 = remesh_transfer_full_velocity_fn(
        v1_old,
        v2_old,
        U2_new,
        allow_candidate_fallback=allow_candidate_fallback,
        preferred_phase=2,
    )

    my_old = _vertical_momentum_total(v1_old, v2_old)
    my_geom = _vertical_momentum_total(v1_old_on_new, v2_old_on_new)
    my_after = _vertical_momentum_total(v1_after, v2_after)

    row = {
        "step": int(step),
        "time": float(time_value),
        "My_old": my_old,
        "My_geom": my_geom,
        "My_after": my_after,
        "My_geom_delta": my_geom - my_old,
        "My_vel_delta": my_after - my_geom,
        "My_total_delta": my_after - my_old,
        "My_geom_rel": _rel_delta(my_geom, my_old),
        "My_vel_rel": _rel_delta(my_after, my_geom),
        "My_total_rel": _rel_delta(my_after, my_old),
        "geom_d1_from_phase1": stats1.get("num_from_phase1", 0),
        "geom_d1_from_phase2": stats1.get("num_from_phase2", 0),
        "geom_d2_from_phase1": stats2.get("num_from_phase1", 0),
        "geom_d2_from_phase2": stats2.get("num_from_phase2", 0),
    }

    print(
        "  [TRANSFER-MY-DECOMP] "
        f"step={step}, t={time_value:.4f}, "
        f"dMy_geom={row['My_geom_rel']:+.3e}, "
        f"dMy_vel={row['My_vel_rel']:+.3e}, "
        f"dMy_total={row['My_total_rel']:+.3e}, "
        f"My(old/geom/after)=({my_old:.6e},{my_geom:.6e},{my_after:.6e})"
    )
    return row


def extract_interface_polygon_from_system(system_obj):
    """Extract the largest connected interface as ordered 3D points."""
    fdim = system_obj.domain.topology.dim - 1
    interfaces = mm.calculate_interfaces(
        system_obj.domain,
        system_obj.facet_markers.find(1),
        fdim,
    )
    if not interfaces:
        return None
    ids = max(interfaces, key=len)
    points = np.asarray(system_obj.domain.geometry.x[np.asarray(ids, dtype=np.int32)], dtype=float)
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(points.shape[0])])
    if not np.array_equal(points[0], points[-1]):
        points = np.vstack([points, points[0]])
    return points


def remap_only_audit_one_step(step, time_value, system_before, h_factor,
                              allow_candidate_fallback, transfer_mode,
                              marker, box_coords, min_elem_size, max_elem_size,
                              systems_module, remesh_transfer_state_fn):
    """
    Generate an alternate mesh from the same interface polygon and transfer the
    current velocity field to it without moving the interface or solving NS.
    """
    polygon = extract_interface_polygon_from_system(system_before)
    if polygon is None or len(polygon) < 4:
        print(f"  [REMAP-ONLY-AUDIT] step={step}, t={time_value:.4f}: no usable interface")
        return None

    alt_domain, alt_cell_markers, alt_facet_markers = mm.create_gmsh_structures(
        [polygon],
        marker,
        box_coords,
        min_elem_size * h_factor,
        max_elem_size * h_factor,
    )
    alt_domain.topology.create_connectivity(alt_domain.topology.dim, alt_domain.topology.dim)
    alt_system = systems_module.RisingBubbleDonat(alt_domain, alt_facet_markers, alt_cell_markers)

    _, v1_alt, _, _ = remesh_transfer_state_fn(
        system_before.sol[0:2],
        alt_system.U[0:2],
        system_before.facet_markers_1,
        allow_candidate_fallback,
        transfer_mode,
        rho=1000.0,
        momentum_fix=False,
    )
    _, v2_alt, _, _ = remesh_transfer_state_fn(
        system_before.sol[2:4],
        alt_system.U[2:4],
        system_before.facet_markers_2,
        allow_candidate_fallback,
        transfer_mode,
        rho=100.0,
        momentum_fix=False,
    )

    row = transfer_audit_one_step(
        step,
        time_value,
        system_before.sol[1],
        system_before.sol[3],
        system_before.facet_markers_1,
        system_before.facet_markers_2,
        v1_alt,
        v2_alt,
        alt_system.facet_markers_1,
        alt_system.facet_markers_2,
        label="REMAP-ONLY-AUDIT",
    )
    row["h_factor"] = float(h_factor)
    row["old_vertices"] = int(system_before.domain.topology.index_map(0).size_local)
    row["alt_vertices"] = int(alt_domain.topology.index_map(0).size_local)
    return row


def print_local_probe_audit(domain_old, facet_markers_old, v1_before, v2_before, v1_after, v2_after, fdim, h_size):
    """
    Compare remesh transfer on a few physically meaningful probes around the
    bubble: top, left shoulder, right shoulder, each sampled just outside and
    just inside the interface.
    """
    interface_ids = mm.calculate_interfaces(domain_old, facet_markers_old.find(1), fdim)
    if len(interface_ids) == 0:
        return
    poly = domain_old.geometry.x[interface_ids[0]][:, :2]
    if len(poly) < 8:
        return

    center = np.mean(poly, axis=0)
    idx_top = int(np.argmax(poly[:, 1]))
    idx_left = int(np.argmin(poly[:, 0]))
    idx_right = int(np.argmax(poly[:, 0]))
    picks = [("top", idx_top), ("left", idx_left), ("right", idx_right)]
    offset = 1.25 * h_size

    lines = []
    for name, idx in picks:
        p = poly[idx]
        n = p - center
        nrm = np.linalg.norm(n)
        if nrm < 1.0e-14:
            continue
        n = n / nrm
        p_out = np.array([[p[0] + offset * n[0], p[1] + offset * n[1], 0.0]], dtype=np.float64)
        p_in = np.array([[p[0] - offset * n[0], p[1] - offset * n[1], 0.0]], dtype=np.float64)

        v1b = mm.evaluate_function(p_out, v1_before, allow_candidate_fallback=False)[0]
        v1a = mm.evaluate_function(p_out, v1_after, allow_candidate_fallback=False)[0]
        v2b = mm.evaluate_function(p_in, v2_before, allow_candidate_fallback=False)[0]
        v2a = mm.evaluate_function(p_in, v2_after, allow_candidate_fallback=False)[0]

        def fmt_pair(label, vb, va):
            if np.isnan(vb).any() or np.isnan(va).any():
                return f"{label}=nan"
            dv = va - vb
            return (
                f"{label}: "
                f"({vb[0]:+.3e},{vb[1]:+.3e})->({va[0]:+.3e},{va[1]:+.3e}), "
                f"d=({dv[0]:+.2e},{dv[1]:+.2e})"
            )

        lines.append(f"{name} {fmt_pair('out', v1b, v1a)} | {fmt_pair('in', v2b, v2a)}")

    if lines:
        print("  [PROBES] " + " ; ".join(lines))


def _curve_segments(poly2d):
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


def _curve_point_normals(poly2d):
    pts = np.asarray(poly2d, dtype=np.float64)
    if len(pts) < 3:
        return np.zeros_like(pts)
    if np.linalg.norm(pts[0] - pts[-1]) < 1.0e-12:
        pts = pts[:-1]
    prev_pts = np.roll(pts, 1, axis=0)
    next_pts = np.roll(pts, -1, axis=0)
    tang = next_pts - prev_pts
    tang_norm = np.linalg.norm(tang, axis=1, keepdims=True)
    tang_norm[tang_norm < 1.0e-14] = 1.0
    tang = tang / tang_norm
    normals = np.column_stack([tang[:, 1], -tang[:, 0]])
    center = np.mean(pts, axis=0)
    orient = np.sum((pts - center) * normals, axis=1)
    flip = orient < 0.0
    normals[flip] *= -1.0
    return normals


def _point_to_curve_s(points2d, poly2d):
    pts, s_nodes, seg_len = _curve_segments(poly2d)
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


def _curve_interp_at_s(poly2d, s_query):
    pts, s_nodes, _ = _curve_segments(poly2d)
    if len(pts) == 0:
        return np.zeros((len(s_query), 2), dtype=np.float64)
    if len(pts) == 1:
        return np.repeat(pts, len(s_query), axis=0)
    s_query = np.asarray(s_query, dtype=np.float64) % 1.0
    pts_ext = np.vstack([pts, pts[0]])
    s_ext = s_nodes.copy()
    out = np.empty((len(s_query), 2), dtype=np.float64)
    for i, s in enumerate(s_query):
        j = np.searchsorted(s_ext, s, side="right") - 1
        j = max(0, min(j, len(pts) - 1))
        den = s_ext[j + 1] - s_ext[j]
        a = 0.0 if den < 1.0e-14 else (s - s_ext[j]) / den
        out[i] = (1.0 - a) * pts_ext[j] + a * pts_ext[j + 1]
    return out


def _poly_area2d(poly2d):
    pts = np.asarray(poly2d, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    if np.linalg.norm(pts[0] - pts[-1]) < 1.0e-12:
        pts = pts[:-1]
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _project_points_to_curve(points2d, target_poly2d):
    target = np.asarray(target_poly2d, dtype=np.float64)
    if len(target) == 0:
        return np.zeros_like(points2d)
    if np.linalg.norm(target[0] - target[-1]) < 1.0e-12:
        target = target[:-1]
    if len(target) == 1:
        return np.repeat(target, len(points2d), axis=0)
    nxt = np.roll(target, -1, axis=0)
    projected = np.empty_like(points2d, dtype=np.float64)
    for i, p in enumerate(points2d):
        best_d2 = np.inf
        best_proj = target[0]
        for a, b in zip(target, nxt):
            ab = b - a
            den = np.dot(ab, ab)
            tau = 0.0 if den < 1.0e-14 else np.clip(np.dot(p - a, ab) / den, 0.0, 1.0)
            q = a + tau * ab
            d2 = np.dot(p - q, p - q)
            if d2 < best_d2:
                best_d2 = d2
                best_proj = q
        projected[i] = best_proj
    return projected


def _kinematic_audit_one_step(step, time_value, dt_move, old_system, old_facet_markers,
                              new_domain, new_facet_markers, advected_polys, fdim,
                              sample_count=256):
    old_ifaces = mm.calculate_interfaces(old_system.domain, old_facet_markers.find(1), fdim)
    new_ifaces = mm.calculate_interfaces(new_domain, new_facet_markers.find(1), fdim)
    if len(old_ifaces) == 0 or len(new_ifaces) == 0 or len(advected_polys) == 0:
        return None

    old_poly = old_system.domain.geometry.x[old_ifaces[0]][:, :2]
    adv_poly = np.asarray(advected_polys[0])[:, :2]
    new_poly = new_domain.geometry.x[new_ifaces[0]][:, :2]

    s = np.linspace(0.0, 1.0, sample_count, endpoint=False)
    old_samp = _curve_interp_at_s(old_poly, s)
    adv_samp = _project_points_to_curve(old_samp, adv_poly)
    new_samp = _project_points_to_curve(old_samp, new_poly)
    normals = _curve_point_normals(old_samp)

    old_pts3 = np.column_stack([old_samp, np.zeros(len(old_samp))])
    v1 = mm.evaluate_function(old_pts3, old_system.sol[1])[:, :2]
    v2 = mm.evaluate_function(old_pts3, old_system.sol[3])[:, :2]
    vel = np.nanmean(np.stack([v1, v2]), axis=0)
    valid = np.isfinite(vel).all(axis=1)
    if not np.any(valid):
        return None

    v_fluid = np.sum(vel[valid] * normals[valid], axis=1)
    v_adv = np.sum((adv_samp[valid] - old_samp[valid]) * normals[valid], axis=1) / dt_move
    v_new = np.sum((new_samp[valid] - old_samp[valid]) * normals[valid], axis=1) / dt_move
    err_adv = v_adv - v_fluid
    err_remesh = v_new - v_adv
    err_total = v_new - v_fluid

    pts, _, seg_len_norm = _curve_segments(old_samp)
    if len(pts) == len(old_samp) and len(seg_len_norm) == len(old_samp):
        total_len = np.sum(np.linalg.norm(np.roll(old_samp, -1, axis=0) - old_samp, axis=1))
        ds_nodes = seg_len_norm * max(total_len, 1.0e-14)
    else:
        ds_nodes = np.ones(len(old_samp), dtype=np.float64)
    ds_valid = ds_nodes[valid]
    ds_sum = max(float(np.sum(ds_valid)), 1.0e-14)
    ny = normals[valid, 1]

    def stats(arr):
        return float(np.mean(arr)), float(np.sqrt(np.mean(arr * arr))), float(np.max(np.abs(arr)))

    def weighted_mean(arr):
        return float(np.sum(arr * ds_valid) / ds_sum)

    def vertical_bias(arr):
        den = float(np.sum(ny * ny * ds_valid))
        if den < 1.0e-14:
            return 0.0
        return float(np.sum(arr * ny * ds_valid) / den)

    def area_rate(arr):
        return float(np.sum(arr * ds_valid))

    def masked_mean(arr, mask):
        if not np.any(mask):
            return np.nan
        return float(np.mean(arr[mask]))

    adv_mean, adv_rms, adv_max = stats(err_adv)
    rem_mean, rem_rms, rem_max = stats(err_remesh)
    tot_mean, tot_rms, tot_max = stats(err_total)
    v_mean, v_rms, v_max = stats(v_fluid)

    top_mask = ny > 0.7
    bottom_mask = ny < -0.7
    adv_ybias = vertical_bias(err_adv)
    rem_ybias = vertical_bias(err_remesh)
    tot_ybias = vertical_bias(err_total)
    adv_area_rate = area_rate(err_adv)
    rem_area_rate = area_rate(err_remesh)
    tot_area_rate = area_rate(err_total)
    top_mean = masked_mean(err_total, top_mask)
    bottom_mean = masked_mean(err_total, bottom_mask)
    top_minus_bottom = top_mean - bottom_mean if np.isfinite(top_mean) and np.isfinite(bottom_mean) else np.nan

    area_old = _poly_area2d(old_poly)
    area_adv = _poly_area2d(adv_poly)
    area_new = _poly_area2d(new_poly)

    print(
        "  [KIN-AUDIT] "
        f"step={step}, t={time_value:.4f}, dt_move={dt_move:.4e}, "
        f"err_adv(mean/rms/max)=({adv_mean:.3e},{adv_rms:.3e},{adv_max:.3e}), "
        f"err_remesh=({rem_mean:.3e},{rem_rms:.3e},{rem_max:.3e}), "
        f"err_total=({tot_mean:.3e},{tot_rms:.3e},{tot_max:.3e}), "
        f"ybias(adv/rem/total)=({adv_ybias:.3e},{rem_ybias:.3e},{tot_ybias:.3e}), "
        f"area_rate(adv/rem/total)=({adv_area_rate:.3e},{rem_area_rate:.3e},{tot_area_rate:.3e}), "
        f"top/bot/t-b=({top_mean:.3e},{bottom_mean:.3e},{top_minus_bottom:.3e}), "
        f"u.n(mean/rms/max)=({v_mean:.3e},{v_rms:.3e},{v_max:.3e}), "
        f"dA_adv={area_adv-area_old:.3e}, dA_new={area_new-area_old:.3e}"
    )

    return {
        "step": step,
        "time": time_value,
        "dt_move": dt_move,
        "err_adv_mean": adv_mean,
        "err_adv_rms": adv_rms,
        "err_adv_max": adv_max,
        "err_remesh_mean": rem_mean,
        "err_remesh_rms": rem_rms,
        "err_remesh_max": rem_max,
        "err_total_mean": tot_mean,
        "err_total_rms": tot_rms,
        "err_total_max": tot_max,
        "err_adv_ybias": adv_ybias,
        "err_remesh_ybias": rem_ybias,
        "err_total_ybias": tot_ybias,
        "err_adv_area_rate": adv_area_rate,
        "err_remesh_area_rate": rem_area_rate,
        "err_total_area_rate": tot_area_rate,
        "err_total_top_mean": top_mean,
        "err_total_bottom_mean": bottom_mean,
        "err_total_top_minus_bottom": top_minus_bottom,
        "un_mean": v_mean,
        "un_rms": v_rms,
        "un_max": v_max,
        "area_old": area_old,
        "area_adv": area_adv,
        "area_new": area_new,
    }


def transfer_interface_trace(old_func, old_domain, old_facet_markers, new_func, new_domain, new_facet_markers, fdim, h_size, band_scale=0.12):
    """
    Transfer the interface trace by arc-length parameterization from the old
    interface to the new one. This targets the quantity we observed to drift:
    the near-interface phase-2 velocity trace.
    """
    old_ifaces = mm.calculate_interfaces(old_domain, old_facet_markers.find(1), fdim)
    new_ifaces = mm.calculate_interfaces(new_domain, new_facet_markers.find(1), fdim)
    if len(old_ifaces) == 0 or len(new_ifaces) == 0:
        return new_func

    old_poly = old_domain.geometry.x[old_ifaces[0]][:, :2]
    new_poly = new_domain.geometry.x[new_ifaces[0]][:, :2]

    V_old = old_func.function_space
    V_new = new_func.function_space
    bs = V_new.dofmap.index_map_bs
    old_coords_all = V_old.tabulate_dof_coordinates()[:, :2]
    new_coords_all = V_new.tabulate_dof_coordinates()[:, :2]
    if len(old_coords_all) == 0 or len(new_coords_all) == 0:
        return new_func

    old_curve = old_poly[:-1] if np.linalg.norm(old_poly[0] - old_poly[-1]) < 1.0e-12 else old_poly
    new_curve = new_poly[:-1] if np.linalg.norm(new_poly[0] - new_poly[-1]) < 1.0e-12 else new_poly
    old_normals_curve = _curve_point_normals(old_curve)
    new_normals_curve = _curve_point_normals(new_curve)
    old_tree = sp.spatial.cKDTree(old_curve)
    new_tree = sp.spatial.cKDTree(new_curve)
    old_dist, _ = old_tree.query(old_coords_all, k=1)
    new_dist, _ = new_tree.query(new_coords_all, k=1)
    band = band_scale * h_size
    old_mask = old_dist <= band
    new_mask = new_dist <= band
    old_dofs = np.where(old_mask)[0]
    new_dofs = np.where(new_mask)[0]
    if len(old_dofs) == 0 or len(new_dofs) == 0:
        return new_func

    old_coords = old_coords_all[old_dofs]
    new_coords = new_coords_all[new_dofs]
    old_s = _point_to_curve_s(old_coords, old_poly)
    new_s = _point_to_curve_s(new_coords, new_poly)
    old_s_curve = _point_to_curve_s(old_curve, old_poly)
    new_s_curve = _point_to_curve_s(new_curve, new_poly)

    out = fem.Function(V_new)
    out.x.array[:] = new_func.x.array[:]
    sort_idx = np.argsort(old_s)
    s_sorted = old_s[sort_idx]
    sort_curve_old = np.argsort(old_s_curve)
    sort_curve_new = np.argsort(new_s_curve)
    s_old_curve_sorted = old_s_curve[sort_curve_old]
    s_new_curve_sorted = new_s_curve[sort_curve_new]
    old_normals_sorted = old_normals_curve[sort_curve_old]
    new_normals_sorted = new_normals_curve[sort_curve_new]

    def interp_periodic_vector(s_query, s_src, vec_src):
        s_ext = np.concatenate([s_src, [s_src[0] + 1.0]])
        vx_ext = np.concatenate([vec_src[:, 0], [vec_src[0, 0]]])
        vy_ext = np.concatenate([vec_src[:, 1], [vec_src[0, 1]]])
        vx = np.interp(s_query, s_ext, vx_ext)
        vy = np.interp(s_query, s_ext, vy_ext)
        vec = np.column_stack([vx, vy])
        nrm = np.linalg.norm(vec, axis=1, keepdims=True)
        nrm[nrm < 1.0e-14] = 1.0
        return vec / nrm

    old_n_at_old_dofs = interp_periodic_vector(old_s, s_old_curve_sorted, old_normals_sorted)
    new_n_at_new_dofs = interp_periodic_vector(new_s, s_new_curve_sorted, new_normals_sorted)

    weights = np.clip(1.0 - new_dist[new_dofs] / band, 0.0, 1.0)
    if bs >= 2:
        old_vec = np.column_stack([
            old_func.x.array[old_dofs * bs + 0],
            old_func.x.array[old_dofs * bs + 1],
        ])[sort_idx]
        s_ext = np.concatenate([s_sorted, [s_sorted[0] + 1.0]])
        ux_ext = np.concatenate([old_vec[:, 0], [old_vec[0, 0]]])
        uy_ext = np.concatenate([old_vec[:, 1], [old_vec[0, 1]]])
        n_old_x_ext = np.concatenate([old_n_at_old_dofs[sort_idx, 0], [old_n_at_old_dofs[sort_idx][0, 0]]])
        n_old_y_ext = np.concatenate([old_n_at_old_dofs[sort_idx, 1], [old_n_at_old_dofs[sort_idx][0, 1]]])
        u_old_interp = np.column_stack([
            np.interp(new_s, s_ext, ux_ext),
            np.interp(new_s, s_ext, uy_ext),
        ])
        n_old_interp = np.column_stack([
            np.interp(new_s, s_ext, n_old_x_ext),
            np.interp(new_s, s_ext, n_old_y_ext),
        ])
        nrm_old = np.linalg.norm(n_old_interp, axis=1, keepdims=True)
        nrm_old[nrm_old < 1.0e-14] = 1.0
        n_old_interp = n_old_interp / nrm_old

        current_vec = np.column_stack([
            out.x.array[new_dofs * bs + 0],
            out.x.array[new_dofs * bs + 1],
        ])
        un_old = np.sum(u_old_interp * n_old_interp, axis=1)
        un_cur = np.sum(current_vec * new_n_at_new_dofs, axis=1)
        du_n = (un_old - un_cur)[:, None] * new_n_at_new_dofs
        blended = current_vec + weights[:, None] * du_n
        out.x.array[new_dofs * bs + 0] = blended[:, 0]
        out.x.array[new_dofs * bs + 1] = blended[:, 1]
    else:
        vals = old_func.x.array[old_dofs][sort_idx]
        s_ext = np.concatenate([s_sorted, [s_sorted[0] + 1.0]])
        v_ext = np.concatenate([vals, [vals[0]]])
        interp_vals = np.interp(new_s, s_ext, v_ext)
        current = out.x.array[new_dofs]
        out.x.array[new_dofs] = (1.0 - weights) * current + weights * interp_vals
    out.x.scatter_forward()
    return out


def build_interface_velocity_trace_override(old_system, new_domain, new_facet_markers, fdim):
    old_ifaces = mm.calculate_interfaces(old_system.domain, old_system.facet_markers.find(1), fdim)
    new_ifaces = mm.calculate_interfaces(new_domain, new_facet_markers.find(1), fdim)
    if len(old_ifaces) == 0 or len(new_ifaces) == 0:
        return None

    old_poly = old_system.domain.geometry.x[old_ifaces[0]][:, :2]
    new_poly = new_domain.geometry.x[new_ifaces[0]][:, :2]
    old_curve = old_poly[:-1] if np.linalg.norm(old_poly[0] - old_poly[-1]) < 1.0e-12 else old_poly
    new_curve = new_poly[:-1] if np.linalg.norm(new_poly[0] - new_poly[-1]) < 1.0e-12 else new_poly
    if len(old_curve) < 3 or len(new_curve) < 3:
        return None

    old_s = _point_to_curve_s(old_curve, old_poly)
    new_s = _point_to_curve_s(new_curve, new_poly)
    sort_old = np.argsort(old_s)
    s_old = old_s[sort_old]

    v1_old = mm.evaluate_function(np.column_stack([old_curve, np.zeros(len(old_curve))]), old_system.sol[1], allow_candidate_fallback=False)
    v2_old = mm.evaluate_function(np.column_stack([old_curve, np.zeros(len(old_curve))]), old_system.sol[3], allow_candidate_fallback=False)
    if np.isnan(v1_old).any() or np.isnan(v2_old).any():
        return None

    def interp_trace(vals_old):
        vx_ext = np.concatenate([vals_old[sort_old, 0], [vals_old[sort_old][0, 0]]])
        vy_ext = np.concatenate([vals_old[sort_old, 1], [vals_old[sort_old][0, 1]]])
        s_ext = np.concatenate([s_old, [s_old[0] + 1.0]])
        return np.column_stack([
            np.interp(new_s, s_ext, vx_ext),
            np.interp(new_s, s_ext, vy_ext),
        ])

    return {
        "poly": new_poly.copy(),
        "s": new_s.copy(),
        "v1": interp_trace(v1_old),
        "v2": interp_trace(v2_old),
    }
