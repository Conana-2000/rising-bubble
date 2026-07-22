"""Spline curvature reconstruction on ordered interface polygons."""

import numpy as np
from scipy.interpolate import splprep, splev


KAPPA_AVG_SMOOTH_ALPHA = 0.0
CURV_ARCLENGTH_RESAMPLE = True
CURV_SPLINE_SEAM = "top"


def compute_polygon_signed_area(pts):
    """Return the signed area of a polygon."""
    pts = np.asarray(pts[:, :2] if pts.shape[1] > 2 else pts, dtype=float)
    if len(pts) < 3:
        return 0.0

    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
    if not np.allclose(pts[0], pts[-1], atol=1e-10):
        area += 0.5 * (x[-1] * y[0] - x[0] * y[-1])
    return float(area)


def resample_polygon_arc_length(polygon, num_points=None):
    """Resample a polygon with approximately uniform arc-length spacing."""
    polygon = np.asarray(polygon, dtype=float)
    pts = polygon[:, :2] if polygon.shape[1] > 2 else polygon
    geom_dim = polygon.shape[1]
    is_closed = np.allclose(pts[0], pts[-1], atol=1e-10)
    pts_work = pts[:-1].copy() if is_closed else pts.copy()

    if len(pts_work) < 3:
        return polygon.copy()
    if num_points is None:
        num_points = len(pts_work)
    num_points = max(3, int(num_points))

    if is_closed:
        edge_lengths = np.linalg.norm(np.roll(pts_work, -1, axis=0) - pts_work, axis=1)
        total_length = float(np.sum(edge_lengths))
        if total_length < 1e-14:
            return polygon.copy()

        s_vertices = np.zeros(len(pts_work) + 1)
        s_vertices[1:] = np.cumsum(edge_lengths)
        x_ext = np.append(pts_work[:, 0], pts_work[0, 0])
        y_ext = np.append(pts_work[:, 1], pts_work[0, 1])
        s_uniform = np.linspace(0.0, total_length, num_points, endpoint=False)
        resampled = np.column_stack((
            np.interp(s_uniform, s_vertices, x_ext),
            np.interp(s_uniform, s_vertices, y_ext),
        ))
        resampled = np.vstack([resampled, resampled[0]])
    else:
        edge_lengths = np.linalg.norm(np.diff(pts_work, axis=0), axis=1)
        total_length = float(np.sum(edge_lengths))
        if total_length < 1e-14:
            return polygon.copy()

        s_vertices = np.zeros(len(pts_work))
        s_vertices[1:] = np.cumsum(edge_lengths)
        s_uniform = np.linspace(0.0, total_length, num_points)
        resampled = np.column_stack((
            np.interp(s_uniform, s_vertices, pts_work[:, 0]),
            np.interp(s_uniform, s_vertices, pts_work[:, 1]),
        ))

    if geom_dim > 2:
        out = np.zeros((len(resampled), geom_dim), dtype=float)
        out[:, :2] = resampled
        return out
    return resampled


def _failure_output(n_orig, return_vector):
    zeros_k = np.zeros(n_orig)
    zeros_v = np.zeros((n_orig, 2))
    return (zeros_k, zeros_v, zeros_v) if return_vector else (zeros_k, zeros_v)


def _prepare_closed_curve_seam(pts_work, perm):
    signed_area = compute_polygon_signed_area(pts_work)
    if signed_area < 0.0:
        pts_work = pts_work[::-1].copy()
        perm = perm[::-1].copy()

    if CURV_SPLINE_SEAM == "bottom":
        seam_idx = int(np.argmin(pts_work[:, 1]))
    elif CURV_SPLINE_SEAM == "right":
        seam_idx = int(np.argmax(pts_work[:, 0]))
    elif CURV_SPLINE_SEAM == "left":
        seam_idx = int(np.argmin(pts_work[:, 0]))
    else:
        seam_idx = int(np.argmax(pts_work[:, 1]))

    if seam_idx != 0:
        pts_work = np.roll(pts_work, -seam_idx, axis=0)
        perm = np.roll(perm, -seam_idx)
    return pts_work, perm


def compute_curvature_spline(
    polygon,
    smoothing=0.0,
    n_phys=None,
    use_orientation=False,
    return_vector=False,
):
    """Compute spline curvature at the original polygon vertices."""
    polygon = np.asarray(polygon, dtype=float)
    pts = polygon[:, :2] if polygon.shape[1] > 2 else polygon
    n_orig = len(pts)
    if n_orig < 4:
        return _failure_output(n_orig, return_vector)

    is_closed = np.allclose(pts[0], pts[-1], atol=1e-10)
    pts_work = pts[:-1].copy() if is_closed else pts.copy()
    perm = np.arange(len(pts_work))
    if len(pts_work) < 4:
        return _failure_output(n_orig, return_vector)

    keep = np.ones(len(pts_work), dtype=bool)
    for i in range(1, len(pts_work)):
        if np.linalg.norm(pts_work[i] - pts_work[i - 1]) < 1e-12:
            keep[i] = False
    if is_closed and np.linalg.norm(pts_work[-1] - pts_work[0]) < 1e-12:
        keep[-1] = False

    pts_work = pts_work[keep]
    perm = perm[keep]
    if len(pts_work) < 4:
        return _failure_output(n_orig, return_vector)

    if is_closed:
        pts_work, perm = _prepare_closed_curve_seam(pts_work, perm)
        pts_for_s = np.vstack([pts_work, pts_work[0]])
    else:
        pts_for_s = pts_work

    edge_lengths = np.linalg.norm(np.diff(pts_for_s, axis=0), axis=1)
    if np.any(edge_lengths < 1e-14):
        return _failure_output(n_orig, return_vector)

    s = np.zeros(len(pts_for_s))
    s[1:] = np.cumsum(edge_lengths)
    total_length = float(s[-1])
    if total_length < 1e-14:
        return _failure_output(n_orig, return_vector)

    if is_closed and CURV_ARCLENGTH_RESAMPLE:
        s_fit = np.linspace(0.0, total_length, len(pts_work), endpoint=False)
        x_fit = np.interp(s_fit, s, pts_for_s[:, 0])
        y_fit = np.interp(s_fit, s, pts_for_s[:, 1])
    elif is_closed:
        s_fit = s[:-1]
        x_fit = pts_work[:, 0]
        y_fit = pts_work[:, 1]
    else:
        s_fit = s
        x_fit = pts_for_s[:, 0]
        y_fit = pts_for_s[:, 1]

    try:
        if is_closed:
            tck, _ = splprep(
                [np.append(x_fit, x_fit[0]), np.append(y_fit, y_fit[0])],
                u=np.append(s_fit, total_length),
                s=smoothing,
                per=True,
                k=3,
            )
            s_eval = s[:-1]
        else:
            tck, _ = splprep(
                [pts_for_s[:, 0], pts_for_s[:, 1]],
                u=s,
                s=smoothing,
                per=False,
                k=3,
            )
            s_eval = s
    except Exception as exc:
        print(f"[curvature_spline] splprep failed: {exc}")
        return _failure_output(n_orig, return_vector)

    dx, dy = splev(s_eval, tck, der=1)
    ddx, ddy = splev(s_eval, tck, der=2)
    dx = np.asarray(dx)
    dy = np.asarray(dy)
    ddx = np.asarray(ddx)
    ddy = np.asarray(ddy)

    speed_sq = dx * dx + dy * dy
    speed = np.sqrt(np.maximum(speed_sq, 1e-28))
    denom = np.maximum(speed_sq * speed, 1e-28)
    kappa_work = (dx * ddy - dy * ddx) / denom
    normal_work = np.column_stack((-dy / speed, dx / speed))

    rdot_rddot = dx * ddx + dy * ddy
    speed_sq_safe = np.maximum(speed_sq, 1e-28)
    kappa_n_work = np.column_stack((
        ddx / speed_sq_safe - rdot_rddot * dx / speed_sq_safe**2,
        ddy / speed_sq_safe - rdot_rddot * dy / speed_sq_safe**2,
    ))

    if use_orientation:
        signed_area = compute_polygon_signed_area(np.vstack([pts_work, pts_work[0]]))
        if signed_area > 0:
            kappa_work *= -1.0
            kappa_n_work *= -1.0
    elif n_phys is not None:
        n_phys_2d = np.asarray(n_phys[:, :2] if n_phys.shape[1] > 2 else n_phys, dtype=float)
        n_phys_work = n_phys_2d[:-1] if is_closed and len(n_phys_2d) == n_orig else n_phys_2d
        if is_closed and len(n_phys_work) >= len(perm):
            n_phys_work = n_phys_work[perm]
        if len(n_phys_work) == len(normal_work):
            sign = np.sign(np.mean(np.sum(normal_work * n_phys_work, axis=1)))
            if sign == 0:
                sign = 1.0
            kappa_work *= sign
            kappa_n_work *= sign
        else:
            print(
                "[curvature_spline] Warning: n_phys length "
                f"{len(n_phys_2d)} does not match spline data length {len(normal_work)}"
            )

    alpha = float(KAPPA_AVG_SMOOTH_ALPHA)
    if is_closed and alpha > 0.0 and len(kappa_work) >= 3:
        alpha = min(max(alpha, 0.0), 0.5)
        kappa_work = (
            alpha * np.roll(kappa_work, 1)
            + (1.0 - 2.0 * alpha) * kappa_work
            + alpha * np.roll(kappa_work, -1)
        )
        kappa_n_work = kappa_work[:, None] * normal_work

    if is_closed:
        n_work = len(perm)
        kappa_orig = np.zeros(n_work)
        normal_orig = np.zeros((n_work, 2))
        kappa_n_orig = np.zeros((n_work, 2))
        kappa_orig[perm] = kappa_work
        normal_orig[perm] = normal_work
        kappa_n_orig[perm] = kappa_n_work

        kappa = np.zeros(n_work + 1)
        normal = np.zeros((n_work + 1, 2))
        kappa_n = np.zeros((n_work + 1, 2))
        kappa[:-1] = kappa_orig
        normal[:-1] = normal_orig
        kappa_n[:-1] = kappa_n_orig
        kappa[-1] = kappa[0]
        normal[-1] = normal[0]
        kappa_n[-1] = kappa_n[0]
    else:
        kappa = kappa_work
        normal = normal_work
        kappa_n = kappa_n_work

    if return_vector:
        return kappa, normal, kappa_n
    return kappa, normal


def compute_curvature_spline_list(
    interface_polygons,
    smoothing=0.0,
    n_phys_list=None,
    use_orientation=False,
):
    """Compute spline curvature for each polygon in an interface list."""
    curvatures = []
    normals = []
    for i, polygon in enumerate(interface_polygons):
        n_phys = n_phys_list[i] if n_phys_list is not None else None
        kappa, normal = compute_curvature_spline(
            polygon,
            smoothing=smoothing,
            n_phys=n_phys,
            use_orientation=use_orientation,
        )
        curvatures.append(kappa)
        normals.append(normal)
    return curvatures, normals
