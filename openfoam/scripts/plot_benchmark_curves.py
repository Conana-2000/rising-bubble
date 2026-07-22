import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REFERENCE_H40 = {
    "label": "Hysing 2009 h=1/40",
    "max_rise_velocity": (0.9141, 0.2418),
    "final_center_of_mass": (3.0, 1.0818),
    "min_circularity": (1.9234, 0.9016),
}


def load_quantities(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def main():
    parser = argparse.ArgumentParser(
        description="Plot benchmark-style comparison curves for rising bubble runs."
    )
    parser.add_argument("--run80", required=True, help="Path to quantities.tsv for the 80x160 run")
    parser.add_argument("--run160", required=True, help="Path to quantities.tsv for the 160x320 run")
    parser.add_argument("--output", required=True, help="Output PNG path")
    args = parser.parse_args()

    run80 = load_quantities(Path(args.run80))
    run160 = load_quantities(Path(args.run160))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    fig.suptitle("OpenFOAM Hysing Case 1 Comparison", fontsize=14, y=1.03)

    # Rise velocity
    ax = axes[0]
    ax.plot(
        run80["time"],
        run80["meanVelocityY"],
        color="#4c78a8",
        linewidth=2.0,
        label=f"OpenFOAM 80x160  Vc,max={run80['meanVelocityY'].max():.4f}",
    )
    ax.plot(
        run160["time"],
        run160["meanVelocityY"],
        color="#f58518",
        linewidth=2.0,
        label=f"OpenFOAM 160x320  Vc,max={run160['meanVelocityY'].max():.4f}",
    )
    ax.scatter(
        [REFERENCE_H40["max_rise_velocity"][0]],
        [REFERENCE_H40["max_rise_velocity"][1]],
        color="black",
        marker="x",
        s=42,
        label="Benchmark peak (h=1/40)",
        zorder=5,
    )
    ax.set_title("(a) Rise velocity")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Rise velocity $V_c$")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, max(run80["meanVelocityY"].max(), run160["meanVelocityY"].max(), 0.26) * 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # Center of mass
    ax = axes[1]
    ax.plot(
        run80["time"],
        run80["centerOfMassY"],
        color="#4c78a8",
        linewidth=2.0,
        label=f"OpenFOAM 80x160  yc(3)={run80['centerOfMassY'].iloc[-1]:.4f}",
    )
    ax.plot(
        run160["time"],
        run160["centerOfMassY"],
        color="#f58518",
        linewidth=2.0,
        label=f"OpenFOAM 160x320  yc(3)={run160['centerOfMassY'].iloc[-1]:.4f}",
    )
    ax.scatter(
        [REFERENCE_H40["final_center_of_mass"][0]],
        [REFERENCE_H40["final_center_of_mass"][1]],
        color="black",
        marker="x",
        s=42,
        label="Benchmark yc(3) (h=1/40)",
        zorder=5,
    )
    ax.set_title("(b) Center of mass")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Center of mass $y_c$")
    ax.set_xlim(0, 3)
    ax.set_ylim(0.5, max(run80["centerOfMassY"].max(), run160["centerOfMassY"].max(), 1.1) * 1.03)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # Circularity
    ax = axes[2]
    ax.plot(
        run80["time"],
        run80["circularityApprox"],
        color="#4c78a8",
        linewidth=2.0,
        label=f"OpenFOAM 80x160  cmin={run80['circularityApprox'].min():.4f}",
    )
    ax.plot(
        run160["time"],
        run160["circularityApprox"],
        color="#f58518",
        linewidth=2.0,
        label=f"OpenFOAM 160x320  cmin={run160['circularityApprox'].min():.4f}",
    )
    ax.scatter(
        [REFERENCE_H40["min_circularity"][0]],
        [REFERENCE_H40["min_circularity"][1]],
        color="black",
        marker="x",
        s=42,
        label="Benchmark cmin (h=1/40)",
        zorder=5,
    )
    ax.set_title("(c) Circularity")
    ax.set_xlabel("Time")
    ax.set_ylabel("Circularity")
    ax.set_xlim(0, 3)
    ax.set_ylim(
        min(run80["circularityApprox"].min(), run160["circularityApprox"].min(), 0.88) - 0.01,
        1.01,
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
