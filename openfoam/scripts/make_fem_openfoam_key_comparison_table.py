"""Create a compact FEM vs OpenFOAM bottom diagnostic comparison table."""

from __future__ import annotations

import csv
from pathlib import Path


FEM_ROWS = [
    {
        "time": 0.2,
        "fem_A_u_n_prime": 0.0431,
        "fem_cs_minus_p_rgh": 40.07,
        "fem_cs_viscous": 3.20,
        "fem_cs_total_sigma": 43.27,
    },
    {
        "time": 0.4,
        "fem_A_u_n_prime": 0.0985,
        "fem_cs_minus_p_rgh": 39.06,
        "fem_cs_viscous": 4.25,
        "fem_cs_total_sigma": 43.31,
    },
    {
        "time": 0.6,
        "fem_A_u_n_prime": 0.1644,
        "fem_cs_minus_p_rgh": 43.21,
        "fem_cs_viscous": -0.02,
        "fem_cs_total_sigma": 43.19,
    },
    {
        "time": 0.8,
        "fem_A_u_n_prime": 0.2177,
        "fem_cs_minus_p_rgh": 44.24,
        "fem_cs_viscous": -10.71,
        "fem_cs_total_sigma": 33.53,
    },
    {
        "time": 1.0,
        "fem_A_u_n_prime": 0.2219,
        "fem_cs_minus_p_rgh": 35.05,
        "fem_cs_viscous": -17.33,
        "fem_cs_total_sigma": 17.72,
    },
]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--delta-tag", default="delta0p5h")
    args = parser.parse_args()

    of_path = Path(f"result/plots/openfoam_fem_style_bottom_summary_{args.delta_tag}_bf0p2_x0p3_0p7_center5.csv")
    out_path = Path(f"result/plots/fem_vs_openfoam_key_bottom_diagnostics_{args.delta_tag}.csv")

    with of_path.open(newline="", encoding="utf-8") as f:
        of_rows = {round(float(row["time"]), 10): row for row in csv.DictReader(f)}

    rows = []
    for fem in FEM_ROWS:
        time = fem["time"]
        of = of_rows[round(time, 10)]
        row = {
            "time": time,
            "FEM A(u_n')": fem["fem_A_u_n_prime"],
            "OF A(u_n')": float(of["A_u_n_prime"]),
            "FEM center-side -p_rgh": fem["fem_cs_minus_p_rgh"],
            "OF center-side -p_rgh": float(of["center_side_pressure_minus_p_rgh"]),
            "FEM center-side viscous": fem["fem_cs_viscous"],
            "OF center-side viscous": float(of["center_side_viscous_normal"]),
            "FEM center-side total sigma": fem["fem_cs_total_sigma"],
            "OF center-side total sigma": float(of["center_side_total_sigma_nn_rgh"]),
        }
        row["A(u_n') OF/FEM"] = row["OF A(u_n')"] / row["FEM A(u_n')"]
        row["total sigma OF/FEM"] = row["OF center-side total sigma"] / row["FEM center-side total sigma"]
        rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(out_path)
    print(
        "t | FEM Aun | OF Aun | FEM -p | OF -p | FEM visc | OF visc | FEM total | OF total"
    )
    for row in rows:
        fem_aun = row["FEM A(u_n')"]
        of_aun = row["OF A(u_n')"]
        print(
            f"{row['time']:.1f} | "
            f"{fem_aun:.4f} | {of_aun:.4f} | "
            f"{row['FEM center-side -p_rgh']:+.2f} | {row['OF center-side -p_rgh']:+.2f} | "
            f"{row['FEM center-side viscous']:+.2f} | {row['OF center-side viscous']:+.2f} | "
            f"{row['FEM center-side total sigma']:+.2f} | {row['OF center-side total sigma']:+.2f}"
        )


if __name__ == "__main__":
    main()
