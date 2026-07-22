"""Plot OpenFOAM interface-transport variants against MooNMD reference.

This uses the same thesis-facing three-panel style as the Chapter 6
benchmark figures, but reads OpenFOAM post-processing data from TSV files.
"""

from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hysing_reference as href  # noqa: E402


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


def load_openfoam(path):
    d = pd.read_csv(path, sep="\t")
    return {
        "t": d["time"].to_numpy(),
        "Vc": d["meanVelocityY"].to_numpy(),
        "yc": d["centerOfMassY"].to_numpy(),
        "circ": d["circularityApprox"].to_numpy(),
    }


def setup_style():
    mpl.rcParams.update(STYLE)


def make_three_panel(runs, outfile, legend_fontsize=10):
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
            data = load_openfoam(run["file"])
            ax.plot(
                data["t"],
                data[key],
                color=run["color"],
                linestyle=run.get("linestyle", "-"),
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
        handlelength=2.4,
        labelspacing=0.45,
        borderaxespad=0.4,
        prop={"family": "DejaVu Serif", "size": legend_fontsize},
    )
    for text in leg.get_texts():
        text.set_fontfamily("DejaVu Serif")

    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.075, top=0.975, hspace=0.17)
    out = ROOT / "result" / "plots" / outfile
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=260, bbox_inches="tight")
    print(f"saved {out.with_suffix('.pdf')}")
    print(f"saved {out.with_suffix('.png')}")


def main():
    runs = [
        {
            "label": "OpenFOAM vanLeer",
            "file": ROOT
            / "result/interface_order_cases/openfoam_vanLeer_160x320_sigma24p5/"
            / "postProcessing_quantities/quantities.tsv",
            "color": "#0072B2",
            "linewidth": 1.85,
        },
        {
            "label": "OpenFOAM upwind",
            "file": ROOT
            / "result/interface_order_cases/openfoam_upwind_160x320_sigma24p5/"
            / "postProcessing_quantities/quantities.tsv",
            "color": "#E69F00",
            "linestyle": "-",
            "linewidth": 1.75,
        },
    ]
    make_three_panel(runs, "openfoam_interface_order_comparison_vertical", legend_fontsize=9.5)


if __name__ == "__main__":
    main()
