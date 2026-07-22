"""
Compute benchmark quantities for rising bubble simulation
Following Hysing et al. 2009 benchmark definitions
"""
import numpy as np
from dolfinx import fem
import ufl

def compute_bubble_area(domain, cell_markers, bubble_tag=2):
    """Compute area of bubble (region with tag=bubble_tag)"""
    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_markers)
    area = fem.assemble_scalar(fem.form(1.0 * dx(bubble_tag)))
    return area

def compute_center_of_mass(domain, cell_markers, bubble_tag=2):
    """Compute center of mass of bubble"""
    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_markers)

    # Compute area
    area = fem.assemble_scalar(fem.form(1.0 * dx(bubble_tag)))

    # Compute x and y coordinates of centroid
    x = ufl.SpatialCoordinate(domain)
    xc = fem.assemble_scalar(fem.form(x[0] * dx(bubble_tag))) / area
    yc = fem.assemble_scalar(fem.form(x[1] * dx(bubble_tag))) / area

    return np.array([xc, yc])

def compute_mean_velocity(velocity_func):
    """
    Compute mean velocity of bubble
    Note: velocity_func should be defined on the bubble subdomain (domain_2)
    """
    import ufl
    # velocity_func is defined on its own domain, no need for subdomain markers
    dx = ufl.Measure("dx", domain=velocity_func.function_space.mesh)

    # Compute area of the domain
    area = fem.assemble_scalar(fem.form(1.0 * dx))

    # Compute mean velocity components
    vx_mean = fem.assemble_scalar(fem.form(velocity_func[0] * dx)) / area
    vy_mean = fem.assemble_scalar(fem.form(velocity_func[1] * dx)) / area

    return np.array([vx_mean, vy_mean])

def compute_bubble_perimeter(domain, facet_markers, interface_tag=1):
    """Compute perimeter of bubble (length of interface)

    Note: Interface is an INTERIOR facet, so we use dS (not ds)
    """
    # dS is for interior facets, ds is for exterior (boundary) facets
    dS = ufl.Measure("dS", domain=domain, subdomain_data=facet_markers)
    perimeter = fem.assemble_scalar(fem.form(1.0 * dS(interface_tag)))
    return perimeter

def compute_circularity(domain, cell_markers, facet_markers, bubble_tag=2, interface_tag=1):
    """
    Compute circularity as defined in Hysing et al. 2009:
    c = perimeter_of_area_equivalent_circle / perimeter_of_bubble
      = pi * d_a / P_b
    where d_a is diameter of circle with same area as bubble
    """
    # Compute bubble area
    area = compute_bubble_area(domain, cell_markers, bubble_tag)

    # Compute bubble perimeter
    perimeter = compute_bubble_perimeter(domain, facet_markers, interface_tag)

    # Diameter of area-equivalent circle
    d_a = 2.0 * np.sqrt(area / np.pi)

    # Circularity
    circularity = np.pi * d_a / perimeter

    return circularity

def print_benchmark_summary(time_data, circ_data, com_data, vel_data):
    """Print summary of benchmark quantities"""
    # Find minimum circularity
    min_circ_idx = np.argmin(circ_data)
    min_circ = circ_data[min_circ_idx]
    t_min_circ = time_data[min_circ_idx]

    # Find maximum rise velocity (y-component)
    vy_data = vel_data[:, 1]
    max_vy_idx = np.argmax(vy_data)
    max_vy = vy_data[max_vy_idx]
    t_max_vy = time_data[max_vy_idx]

    # Final center of mass
    final_com_y = com_data[-1, 1]

    print("\n" + "="*70)
    print("BENCHMARK QUANTITIES SUMMARY")
    print("="*70)
    print(f"Minimum circularity:        {min_circ:.4f}  at t={t_min_circ:.4f}")
    print(f"Maximum rise velocity (Vc): {max_vy:.4f}  at t={t_max_vy:.4f}")
    print(f"Final center of mass (yc):  {final_com_y:.4f}  at t={time_data[-1]:.4f}")
    print("="*70)
    print("\nComparison with Hysing et al. 2009 (h=1/40):")
    print(f"  Circularity min:    Reference = 0.9016,  Computed = {min_circ:.4f}")
    print(f"  Rise velocity max:  Reference = 0.2418,  Computed = {max_vy:.4f}")
    print(f"  Center of mass (t=3): Reference = 1.0818,  Computed = {final_com_y:.4f}")
    print("="*70 + "\n")

    return {
        'min_circularity': min_circ,
        't_min_circ': t_min_circ,
        'max_rise_velocity': max_vy,
        't_max_vy': t_max_vy,
        'final_com_y': final_com_y
    }
