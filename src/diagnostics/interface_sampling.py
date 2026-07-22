"""Interface sampling routines used by local diagnostics."""

from __future__ import annotations

import numpy as np

import moving_mesh as mm

from .diagnostic_utils import DEFAULT_DIAGNOSTIC_PARAMETERS, DiagnosticParameters


def close_polyline(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return pts
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack((pts, pts[0]))
    return pts


def resample_closed_polyline(points: np.ndarray, n_samples: int) -> np.ndarray:
    pts = close_polyline(points)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    total = float(np.sum(seg))
    if total <= 0.0:
        return np.repeat(pts[:1], n_samples, axis=0)
    s_nodes = np.concatenate(([0.0], np.cumsum(seg)))
    s_targets = np.linspace(0.0, total, n_samples, endpoint=False)
    out = np.zeros((n_samples, 3), dtype=np.float64)
    for i, st in enumerate(s_targets):
        j = int(np.searchsorted(s_nodes, st, side="right") - 1)
        j = min(max(j, 0), len(seg) - 1)
        tau = (st - s_nodes[j]) / max(seg[j], 1.0e-300)
        out[i, :2] = pts[j, :2] + tau * (pts[j + 1, :2] - pts[j, :2])
    return out


def resample_open_polyline(points: np.ndarray, n_samples: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return pts
    if len(pts) == 1 or n_samples <= 1:
        return np.repeat(pts[:1], max(n_samples, 1), axis=0)
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    total = float(np.sum(seg))
    if total <= 0.0:
        return np.repeat(pts[:1], n_samples, axis=0)
    s_nodes = np.concatenate(([0.0], np.cumsum(seg)))
    s_targets = np.linspace(0.0, total, n_samples, endpoint=True)
    out = np.zeros((n_samples, 3), dtype=np.float64)
    for i, st in enumerate(s_targets):
        j = int(np.searchsorted(s_nodes, st, side="right") - 1)
        j = min(max(j, 0), len(seg) - 1)
        tau = (st - s_nodes[j]) / max(seg[j], 1.0e-300)
        out[i, :2] = pts[j, :2] + tau * (pts[j + 1, :2] - pts[j, :2])
    return out


def extract_bottom_arc_samples(points: np.ndarray, n_samples: int, fraction: float = 0.20) -> np.ndarray:
    """Return arc-length samples on the bottom part of a closed interface."""

    dense_count = max(int(n_samples) * 12, 1440)
    dense = resample_closed_polyline(points, dense_count)
    if len(dense) == 0:
        return dense
    center_y = float(np.mean(dense[:, 1]))
    span_y = float(np.ptp(dense[:, 1]))
    threshold = center_y - float(fraction) * max(span_y, 1.0e-14)
    mask = dense[:, 1] < threshold
    if np.count_nonzero(mask) < 2:
        cutoff = np.percentile(dense[:, 1], 25.0)
        mask = dense[:, 1] <= cutoff
    idx = np.flatnonzero(mask)
    if len(idx) < 2:
        return dense[np.argsort(dense[:, 1])[:max(int(n_samples), 1)]]

    breaks = np.where(np.diff(idx) > 1)[0]
    runs = []
    start = 0
    for br in breaks:
        runs.append(idx[start:br + 1])
        start = br + 1
    runs.append(idx[start:])
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == len(dense) - 1:
        runs[0] = np.concatenate((runs[-1], runs[0]))
        runs.pop()
    run = max(runs, key=len)
    bottom_arc = dense[np.mod(run, len(dense))]
    return resample_open_polyline(bottom_arc, int(n_samples))


def get_bottom_interface_points_and_normals(
    system,
    n_samples: int = 720,
    fraction: float = 0.20,
    params: DiagnosticParameters = DEFAULT_DIAGNOSTIC_PARAMETERS,
):
    """Sample the bottom interface and evaluate level-set normals."""

    domain = system.domain
    fdim = domain.topology.dim - 1
    interface_ids = mm.calculate_interfaces(domain, system.facet_markers.find(1), fdim)
    raw_polys = [domain.geometry.x[ids] for ids in interface_ids]
    if not raw_polys:
        return [], np.empty((0, 3)), np.empty((0, 2)), np.zeros(0, dtype=bool)
    samples = [extract_bottom_arc_samples(poly, n_samples, fraction=fraction) for poly in raw_polys]
    points = np.vstack(samples)

    level_set_solver = mm.LevelSet(system, degree=1)
    level_set_solver._signed_distance(params.min_elem_size)
    grad_phi = mm.gradient(level_set_solver._phi)
    grad_phi = mm.project_to_higher_degree(grad_phi)
    normals = mm.normalize(mm.evaluate_function(points, grad_phi))
    return raw_polys, points, normals, np.ones(len(points), dtype=bool)

