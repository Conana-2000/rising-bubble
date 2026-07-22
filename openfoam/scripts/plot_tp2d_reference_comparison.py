import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REFERENCE_LEVELS = {
    "l5": {"filename": "c1g1l5.txt", "label": "TP2D 1/h=40", "color": "#b07aa1"},
    "l6": {"filename": "c1g1l6.txt", "label": "TP2D 1/h=80", "color": "#59a14f"},
    "l7": {"filename": "c1g1l7.txt", "label": "TP2D 1/h=160", "color": "#e15759"},
}


def load_openfoam_quantities(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def load_tp2d(path: Path) -> pd.DataFrame:
    data = np.loadtxt(path)
    return pd.DataFrame(
        data,
        columns=["time", "bubbleArea", "circularity", "centerOfMassY", "riseVelocity"],
    )


def summarize_tp2d(df: pd.DataFrame) -> dict:
    peak_idx = df["riseVelocity"].idxmax()
    min_c_idx = df["circularity"].idxmin()
    return {
        "max_rise_velocity": float(df.loc[peak_idx, "riseVelocity"]),
        "t_max_rise_velocity": float(df.loc[peak_idx, "time"]),
        "min_circularity": float(df.loc[min_c_idx, "circularity"]),
        "t_min_circularity": float(df.loc[min_c_idx, "time"]),
        "final_center_of_mass_y": float(df["centerOfMassY"].iloc[-1]),
    }


def summarize_openfoam(df: pd.DataFrame) -> dict:
    peak_idx = df["meanVelocityY"].idxmax()
    min_c_idx = df["circularityApprox"].idxmin()
    return {
        "max_rise_velocity": float(df.loc[peak_idx, "meanVelocityY"]),
        "t_max_rise_velocity": float(df.loc[peak_idx, "time"]),
        "min_circularity": float(df.loc[min_c_idx, "circularityApprox"]),
        "t_min_circularity": float(df.loc[min_c_idx, "time"]),
        "final_center_of_mass_y": float(df["centerOfMassY"].iloc[-1]),
    }


def rel_err(value: float, reference: float) -> float:
    return (value - reference) / reference * 100.0


def main():
    parser = argparse.ArgumentParser(
        description="Compare OpenFOAM rising-bubble results against TP2D reference curves."
    )
    parser.add_argument("--run", required=True, help="Path to OpenFOAM quantities.tsv")
    parser.add_argument(
        "--reference-dir",
        default="result",
        help="Directory containing c1g1l5.txt / c1g1l6.txt / c1g1l7.txt",
    )
    parser.add_argument("--output", required=True, help="Output image path")
    parser.add_argument(
        "--title",
        default="OpenFOAM vs TP2D Benchmark, Hysing Test Case 1",
        help="Figure title",
    )
    args = parser.parse_args()

    run_path = Path(args.run)
    reference_dir = Path(args.reference_dir)
    output_path = Path(args.output)

    run_df = load_openfoam_quantities(run_path)

    tp2d_curves = {}
    for key, meta in REFERENCE_LEVELS.items():
        ref_path = reference_dir / meta["filename"]
        if ref_path.exists():
            tp2d_curves[key] = load_tp2d(ref_path)

    if not tp2d_curves:
        raise FileNotFoundError(
            f"No TP2D reference files found in {reference_dir}. Expected one of: "
            + ", ".join(meta["filename"] for meta in REFERENCE_LEVELS.values())
        )

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5), dpi=160)
    fig.suptitle(args.title, fontsize=14, y=1.02)

    for key, meta in REFERENCE_LEVELS.items():
        if key not in tp2d_curves:
            continue
        ref_df = tp2d_curves[key]
        ax1.plot(
            ref_df["time"],
            ref_df["riseVelocity"],
            color=meta["color"],
            linewidth=1.6,
            label=meta["label"],
        )
        ax2.plot(
            ref_df["time"],
            ref_df["centerOfMassY"],
            color=meta["color"],
            linewidth=1.6,
            label=meta["label"],
        )
        ax3.plot(
            ref_df["time"],
            ref_df["circularity"],
            color=meta["color"],
            linewidth=1.6,
            label=meta["label"],
        )

    markevery = max(1, len(run_df) // 15)
    ax1.plot(
        run_df["time"],
        run_df["meanVelocityY"],
        color="#4c78a8",
        linewidth=2.3,
        marker="o",
        markersize=3,
        markevery=markevery,
        label="OpenFOAM 160x320",
    )
    ax2.plot(
        run_df["time"],
        run_df["centerOfMassY"],
        color="#4c78a8",
        linewidth=2.3,
        marker="o",
        markersize=3,
        markevery=markevery,
        label="OpenFOAM 160x320",
    )
    ax3.plot(
        run_df["time"],
        run_df["circularityApprox"],
        color="#4c78a8",
        linewidth=2.3,
        marker="o",
        markersize=3,
        markevery=markevery,
        label="OpenFOAM 160x320",
    )

    ax1.set_xlabel("Time")
    ax1.set_ylabel(r"Rise velocity $V_c$")
    ax1.set_title("(a) Rise velocity")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)
    ax1.set_xlim(0, 3.0)

    ax2.set_xlabel("Time")
    ax2.set_ylabel(r"Center of mass $y_c$")
    ax2.set_title("(b) Center of mass")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9, loc="lower right")
    ax2.set_xlim(0, 3.0)

    ax3.set_xlabel("Time")
    ax3.set_ylabel("Circularity")
    ax3.set_title("(c) Circularity")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=9)
    ax3.set_xlim(0, 3.0)
    min_c = min(
        run_df["circularityApprox"].min(),
        min(df["circularity"].min() for df in tp2d_curves.values()),
    )
    ax3.set_ylim(min_c - 0.02, 1.01)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")

    sibling_output = None
    if output_path.suffix.lower() == ".png":
        sibling_output = output_path.with_suffix(".pdf")
        fig.savefig(sibling_output, bbox_inches="tight")
    elif output_path.suffix.lower() == ".pdf":
        sibling_output = output_path.with_suffix(".png")
        fig.savefig(sibling_output, bbox_inches="tight")

    finest_key = "l7" if "l7" in tp2d_curves else sorted(tp2d_curves.keys())[-1]
    finest_meta = REFERENCE_LEVELS[finest_key]
    finest_summary = summarize_tp2d(tp2d_curves[finest_key])
    openfoam_summary = summarize_openfoam(run_df)

    print(f"Wrote {output_path}")
    if sibling_output is not None:
        print(f"Wrote {sibling_output}")
    print(f"Reference used for errors: {finest_meta['label']}")
    print(
        "Vc_max: "
        f"{openfoam_summary['max_rise_velocity']:.6f} vs {finest_summary['max_rise_velocity']:.6f} "
        f"({rel_err(openfoam_summary['max_rise_velocity'], finest_summary['max_rise_velocity']):+.2f}%)"
    )
    print(
        "t(Vc_max): "
        f"{openfoam_summary['t_max_rise_velocity']:.6f} vs {finest_summary['t_max_rise_velocity']:.6f} "
        f"({rel_err(openfoam_summary['t_max_rise_velocity'], finest_summary['t_max_rise_velocity']):+.2f}%)"
    )
    print(
        "yc(3): "
        f"{openfoam_summary['final_center_of_mass_y']:.6f} vs {finest_summary['final_center_of_mass_y']:.6f} "
        f"({rel_err(openfoam_summary['final_center_of_mass_y'], finest_summary['final_center_of_mass_y']):+.2f}%)"
    )
    print(
        "c_min: "
        f"{openfoam_summary['min_circularity']:.6f} vs {finest_summary['min_circularity']:.6f} "
        f"({rel_err(openfoam_summary['min_circularity'], finest_summary['min_circularity']):+.2f}%)"
    )


if __name__ == "__main__":
    main()
