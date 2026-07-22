"""Generate three-panel benchmark plots."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import hysing_reference as href


FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


STYLE = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "Nimbus Roman"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.labelsize": 12,
    "axes.titlesize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def load_run(path):
    d = np.load(path)
    return {
        "t": d["time"],
        "Vc": d["rise_velocity"][:, 1],
        "yc": d["center_of_mass"][:, 1],
        "circ": d["circularity"],
    }


def setup_style():
    mpl.rcParams.update(STYLE)


def make_three_panel(runs, outfile, legend_fontsize=10, legend_ncol=1):
    setup_style()
    ref = href.load_moonmd(320)

    fig, axs = plt.subplots(3, 1, figsize=(6.0, 6.9), sharex=True)
    panels = [
        ("Vc", "(a) Rise velocity", r"$V_c(t)$"),
        ("yc", "(b) Center of mass", r"$y_c(t)$"),
        ("circ", "(c) Circularity", r"$c(t)$"),
    ]

    for ax, (key, title, ylabel) in zip(axs, panels):
        for run in runs:
            data = load_run(run["file"])
            ax.plot(
                data["t"],
                data[key],
                color=run["color"],
                linestyle=run["linestyle"],
                linewidth=run.get("linewidth", 1.75),
                label=run["label"],
            )
        ax.plot(
            ref["t"],
            ref[key],
            color="black",
            linewidth=1.65,
            label="MooNMD reference",
        )

        ax.set_title(title, loc="left", pad=2)
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.0, 3.0)
        ax.grid(True, which="major", linestyle="--", alpha=0.45, linewidth=0.55)
        ax.minorticks_on()
        ax.tick_params(which="major", length=4.0, width=0.85)
        ax.tick_params(which="minor", length=2.0, width=0.6)

    axs[-1].set_xlabel(r"$t$")
    axs[0].set_ylim(0.0, 0.28)
    axs[1].set_ylim(0.48, 1.20)
    axs[2].set_ylim(0.895, 1.005)

    leg = axs[0].legend(
        loc="lower right",
        frameon=False,
        ncol=legend_ncol,
        handlelength=2.4,
        columnspacing=1.2,
        labelspacing=0.45,
        borderaxespad=0.4,
        prop={"family": "DejaVu Serif", "size": legend_fontsize},
    )
    for text in leg.get_texts():
        text.set_fontfamily("DejaVu Serif")

    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.075, top=0.975, hspace=0.17)
    fig.savefig(FIG_DIR / f"{outfile}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{outfile}.png", dpi=260, bbox_inches="tight")
    print(f"saved {FIG_DIR / (outfile + '.pdf')}")


def main():
    default = [
        {
            "label": "Present solver",
            "file": "results/benchmark_case1_h0.0250_n400_alpha50.npz",
            "color": "#0072B2",
            "linestyle": "-",
            "linewidth": 1.85,
        },
    ]
    make_three_panel(default, "62_quantities_3panel", legend_fontsize=10, legend_ncol=1)

    mesh_runs = [
        {
            "label": "h = 0.05",
            "file": "results/benchmark_case1_h0.0500_n400_alpha50.npz",
            "color": "#E69F00",
            "linestyle": "--",
        },
        {
            "label": "h = 0.025 (default)",
            "file": "results/benchmark_case1_h0.0250_n400_alpha50.npz",
            "color": "#0072B2",
            "linestyle": "-",
        },
        {
            "label": "h = 0.0125",
            "file": "results/benchmark_case1_h0.0125_n400_alpha50.npz",
            "color": "#009E73",
            "linestyle": "-.",
        },
    ]
    make_three_panel(
        mesh_runs,
        "63_mesh_sensitivity_3panel",
        legend_fontsize=8.6,
        legend_ncol=2,
    )

    timestep_runs = [
        {
            "label": "n = 200, dt = 0.015",
            "file": "results/benchmark_case1_h0.0250_n200_alpha50.npz",
            "color": "#E69F00",
            "linestyle": ":",
        },
        {
            "label": "n = 300, dt = 0.010",
            "file": "results/benchmark_case1_h0.0250_n300_alpha50.npz",
            "color": "#56B4E9",
            "linestyle": "--",
        },
        {
            "label": "n = 400, dt = 0.0075",
            "file": "results/benchmark_case1_h0.0250_n400_alpha50.npz",
            "color": "#0072B2",
            "linestyle": "-",
        },
        {
            "label": "n = 600, dt = 0.005",
            "file": "results/benchmark_case1_h0.0250_n600_alpha50.npz",
            "color": "#009E73",
            "linestyle": "-.",
        },
    ]
    make_three_panel(
        timestep_runs,
        "63_timestep_sensitivity_3panel",
        legend_fontsize=8.6,
        legend_ncol=2,
    )

    curvature_runs = [
        {
            "label": "Angular",
            "file": "results/benchmark_case1_h0.0250_n400_alpha50.npz",
            "color": "#0072B2",
            "linestyle": "-",
            "linewidth": 1.85,
        },
        {
            "label": "Spline",
            "file": "results/benchmark_case1_h0.0250_n400_spline_alpha50.npz",
            "color": "#E69F00",
            "linestyle": "--",
            "linewidth": 1.75,
        },
    ]
    make_three_panel(
        curvature_runs,
        "64_quantities_curvature_methods",
        legend_fontsize=9.5,
        legend_ncol=1,
    )


if __name__ == "__main__":
    main()
