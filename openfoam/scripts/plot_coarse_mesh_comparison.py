import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BENCHMARK_COLUMNS = [
    "time",
    "bubbleArea",
    "circularity",
    "centerOfMassY",
    "riseVelocity",
]


def load_quantities(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def load_benchmark(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", names=BENCHMARK_COLUMNS, engine="python")


def main():
    parser = argparse.ArgumentParser(
        description="Plot coarse-mesh comparison curves against the public Hysing benchmark."
    )
    parser.add_argument("--run160", required=True, help="Path to 160x320 quantities.tsv")
    parser.add_argument("--run80", required=True, help="Path to 80x160 quantities.tsv")
    parser.add_argument("--run40", required=True, help="Path to 40x80 quantities.tsv")
    parser.add_argument("--benchmark", required=True, help="Path to public benchmark txt file")
    parser.add_argument("--output", required=True, help="Output PNG path")
    args = parser.parse_args()

    runs = [
        ("160x320", load_quantities(Path(args.run160)), "#4c78a8"),
        ("80x160", load_quantities(Path(args.run80)), "#f58518"),
        ("40x80", load_quantities(Path(args.run40)), "#54a24b"),
    ]
    benchmark = load_benchmark(Path(args.benchmark))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)
    fig.suptitle("OpenFOAM Coarse-Mesh Comparison vs Public Hysing Benchmark", fontsize=14, y=1.03)

    ax = axes[0]
    ax.plot(
        benchmark["time"],
        benchmark["riseVelocity"],
        color="black",
        linewidth=1.8,
        marker="o",
        markersize=2.6,
        markevery=max(len(benchmark) // 18, 1),
        alpha=0.8,
        label="Benchmark public data",
    )
    for label, data, color in runs:
        ax.plot(
            data["time"],
            data["meanVelocityY"],
            color=color,
            linewidth=2.0,
            label=f"{label}  Vc,max={data['meanVelocityY'].max():.4f}",
        )
    ax.set_title("(a) Rise velocity")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Rise velocity $V_c$")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, max(benchmark["riseVelocity"].max(), *(d["meanVelocityY"].max() for _, d, _ in runs)) * 1.1)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(
        benchmark["time"],
        benchmark["centerOfMassY"],
        color="black",
        linewidth=1.8,
        marker="o",
        markersize=2.6,
        markevery=max(len(benchmark) // 18, 1),
        alpha=0.8,
        label="Benchmark public data",
    )
    for label, data, color in runs:
        ax.plot(
            data["time"],
            data["centerOfMassY"],
            color=color,
            linewidth=2.0,
            label=f"{label}  yc(3)={data['centerOfMassY'].iloc[-1]:.4f}",
        )
    ax.set_title("(b) Center of mass")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"Center of mass $y_c$")
    ax.set_xlim(0, 3)
    ax.set_ylim(
        0.5,
        max(benchmark["centerOfMassY"].max(), *(d["centerOfMassY"].max() for _, d, _ in runs)) * 1.03,
    )
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(
        benchmark["time"],
        benchmark["circularity"],
        color="black",
        linewidth=1.8,
        marker="o",
        markersize=2.6,
        markevery=max(len(benchmark) // 18, 1),
        alpha=0.8,
        label="Benchmark public data",
    )
    for label, data, color in runs:
        ax.plot(
            data["time"],
            data["circularityApprox"],
            color=color,
            linewidth=2.0,
            label=f"{label}  cmin={data['circularityApprox'].min():.4f}",
        )
    ax.set_title("(c) Circularity")
    ax.set_xlabel("Time")
    ax.set_ylabel("Circularity")
    ax.set_xlim(0, 3)
    ax.set_ylim(
        min(benchmark["circularity"].min(), *(d["circularityApprox"].min() for _, d, _ in runs)) - 0.01,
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
