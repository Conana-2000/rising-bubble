"""Generate a compact PDF report for static verification tests."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


OUT = Path("figures/static_verification_report.pdf")


def fmt(x):
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if abs(x) >= 1.0e3 or (abs(x) > 0 and abs(x) < 1.0e-2):
        return f"{x:.2e}"
    return f"{x:.4g}"


def add_text_page(pdf, title, paragraphs, footer=None):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    fig.text(0.08, 0.94, title, fontsize=18, weight="bold", va="top")
    y = 0.88
    for para in paragraphs:
        if isinstance(para, tuple):
            heading, body = para
            fig.text(0.08, y, heading, fontsize=12, weight="bold", va="top")
            y -= 0.026
            for line in body.split("\n"):
                fig.text(0.1, y, line, fontsize=10.5, va="top")
                y -= 0.021
            y -= 0.012
        else:
            for line in para.split("\n"):
                fig.text(0.08, y, line, fontsize=10.5, va="top")
                y -= 0.021
            y -= 0.014
    if footer:
        fig.text(0.08, 0.045, footer, fontsize=8.5, color="0.35")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_table_page(pdf, title, subtitle, columns, rows, notes=None):
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    fig.text(0.04, 0.94, title, fontsize=16, weight="bold", va="top")
    fig.text(0.04, 0.895, subtitle, fontsize=10.5, va="top")

    table = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        loc="upper left",
        bbox=[0.04, 0.2 if notes else 0.08, 0.92, 0.64 if notes else 0.76],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.25)
    for (r, _), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#d9eaf7")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#f7fbff" if r % 2 == 0 else "white")

    if notes:
        y = 0.155
        fig.text(0.04, y, "Notes / interpretation", fontsize=11, weight="bold", va="top")
        y -= 0.035
        for line in notes:
            fig.text(0.055, y, f"- {line}", fontsize=9.5, va="top")
            y -= 0.027
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.parent.mkdir(exist_ok=True)
    single = np.load("results/verify_single_phase_mms_zero_full.npz")
    split = np.load("results/verify_split_domain_mms_nonzero_pin.npz")
    couette = np.load("results/verify_two_layer_couette.npz")

    with PdfPages(OUT) as pdf:
        add_text_page(
            pdf,
            "Static verification summary",
            [
                "Purpose: summarize the static component checks used before running the moving-interface benchmark.",
                (
                    "Verification layers",
                    "1. Single-phase manufactured-solution test: checks the bulk Navier-Stokes discretization and Newton solve.\n"
                    "2. Static split-domain MMS with a circular interface and equal material properties: checks the split-domain formulation and full symmetric Nitsche velocity coupling on a curved interface.\n"
                    "3. Static two-layer Couette flow with viscosity jump mu1:mu2 = 10:1: checks viscous traction transfer through the full symmetric Nitsche coupling."
                ),
                (
                    "Main conclusion",
                    "The bulk Navier-Stokes discretization, the static equal-property split-domain Nitsche coupling, and the static viscosity-jump Nitsche traction transfer all pass the verification tests.\n"
                    "These checks support the use of the implementation for the moving-interface benchmark and provide a baseline for later diagnostics."
                ),
            ],
            footer="Generated from local npz result files in the repository results directory.",
        )

        rows = []
        for i in range(len(single["N"])):
            rows.append([
                fmt(single["N"][i]),
                fmt(single["h"][i]),
                fmt(single["L2_u"][i]),
                fmt(single["rate_L2_u"][i]) if i else "-",
                fmt(single["H1_u"][i]),
                fmt(single["rate_H1_u"][i]) if i else "-",
                fmt(single["L2_p"][i]),
                fmt(single["rate_L2_p"][i]) if i else "-",
                fmt(single["div_l2"][i]),
            ])
        add_table_page(
            pdf,
            "Layer 1: single-phase MMS",
            "P2/P1 Navier-Stokes manufactured solution, nonlinear convection enabled, zero initial guess.",
            ["N", "h", "L2 u", "rate", "H1 u", "rate", "L2 p", "rate", "||div u||"],
            rows,
            [
                "Velocity converges with the expected high-order behavior: L2 u about third order and H1 u about second order.",
                "Newton does not start from the exact solution; the test exercises the nonlinear solve path.",
                "This verifies the bulk NS discretization before any interface, remeshing, or level-set movement is introduced.",
            ],
        )

        rows = []
        for i in range(len(split["h"])):
            rows.append([
                fmt(split["h"][i]),
                fmt(split["L2_u"][i]),
                fmt(split["rate_L2_u"][i]) if i else "-",
                fmt(split["H1_u"][i]),
                fmt(split["rate_H1_u"][i]) if i else "-",
                fmt(split["L2_p"][i]),
                fmt(split["rate_L2_p"][i]) if i else "-",
                fmt(split["jump_l2"][i]),
                fmt(split["div_l2"][i]),
            ])
        add_table_page(
            pdf,
            "Layer 2: static split-domain MMS",
            "Circular internal interface, rho1=rho2=1, mu1=mu2=1, full symmetric Nitsche coupling, alpha=50, no remeshing.",
            ["h", "L2 u", "rate", "H1 u", "rate", "L2 p", "rate", "||[u]||", "||div u||"],
            rows,
            [
                "The split-domain result keeps essentially the same convergence behavior as the single-domain MMS.",
                "The interface velocity jump decreases rapidly under mesh refinement.",
                "This verifies the static curved-interface Nitsche coupling for equal material parameters.",
            ],
        )

        mask = (np.isclose(couette["mu1"], 10.0)) & (np.isclose(couette["mu2"], 1.0))
        rows = []
        for alpha in [6.0, 20.0, 50.0, 100.0]:
            idxs = np.where(mask & np.isclose(couette["alpha"], alpha))[0]
            for idx in idxs:
                rows.append([
                    fmt(alpha),
                    fmt(couette["N"][idx]),
                    fmt(couette["L2_u"][idx]),
                    fmt(couette["H1_u"][idx]),
                    fmt(couette["jump_l2"][idx]),
                    fmt(couette["traction_jump_l2"][idx]),
                    fmt(couette["tau_avg"][idx]),
                    fmt(couette["tau_exact"][idx]),
                    fmt(couette["tau_rel_error"][idx]),
                ])
        add_table_page(
            pdf,
            "Layer 3: static two-layer Couette test",
            "Fitted flat interface, viscosity jump mu1:mu2=10:1, exact piecewise-linear solution, full symmetric Nitsche coupling.",
            ["alpha", "N", "L2 u", "H1 u", "||[u]||", "||[tau]||", "tau avg", "tau exact", "rel tau err"],
            rows,
            [
                "The velocity error, velocity jump, traction jump, and traction average are all close to solver tolerance.",
                "Even alpha=6 is robust for this fitted two-layer Couette problem.",
                "This verifies that the static Nitsche coupling correctly transfers viscous traction across the Hysing-like viscosity ratio.",
            ],
        )

        add_text_page(
            pdf,
            "Interpretation",
            [
                (
                    "What has been ruled out",
                    "The tests do not indicate an error in the basic single-phase NS discretization.\n"
                    "They also do not indicate a failure of the static full symmetric Nitsche velocity coupling, either on a curved equal-property interface or on a flat viscosity-jump interface."
                ),
                (
                    "What remains plausible",
                    "The moving-interface benchmark adds level-set advection, signed-distance reconstruction, remeshing, field transfer, and dynamic feedback between time steps. These parts are checked separately by the diagnostic routines in src/diagnostics."
                ),
            ],
        )

    print(OUT)


if __name__ == "__main__":
    main()
