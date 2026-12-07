"""
Alignment curves (paper style) of one evaluation series (one seed) from the fixed-offset eval runs.

Output per panel (in --out_dir, default <base>/<time>_alignment_plot_data):
    <panel>_curves.csv   stance_pct, one mean column per condition, <condition>_sd (SD over the stance phases)
    <panel>_points.csv   one row per condition with the values of the small inset plots (mean and SD over stance phases)
    alignment_overview.png, alignment_overview_lp<f>Hz.png   quick previews

Condition names: 'm' / 'p' = negative / positive offset of the eval_esr.py argument, number = degrees or mm.
The sign (flexion/extension, anterior/posterior, ...) has to be decided from the model convention
(see plausibility printout, compare the shapes with the paper; flip with --sign_sag / --sign_cor).

Usage:
    python -m esr_gait.scripts.alignment.alignment_curves --base plots/ESR/linear/2026-10-27 --time 07-14-55
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from esr_gait.analysis.alignment_core import (PANELS, curve_table, draw_panel, load_runs, panel_conditions,
                                         plausibility_report, points_table)
from esr_gait.analysis.config import BODY_MASS_KG


def main():
    parser = argparse.ArgumentParser(description="Alignment curves (paper style) from many eval runs")
    parser.add_argument("--base", required=True, help="Folder with the runs, e.g. plots/ESR/linear/2026-10-27")
    parser.add_argument("--time", required=True, help="Time part of the run folders, e.g. 07-14-55")
    parser.add_argument("--out_dir", default=None, help="Output folder (default: <base>/<time>_alignment_plot_data)")
    parser.add_argument("--body_mass", type=float, default=BODY_MASS_KG)
    parser.add_argument("--trim", type=int, default=150, help="Samples dropped at the start (reset transient)")
    parser.add_argument("--sign_sag", type=float, default=-1.0, help="Sign of the sagittal moment (+1 or -1)")
    parser.add_argument("--sign_cor", type=float, default=1.0, help="Sign of the coronal moment (+1 or -1)")
    parser.add_argument("--lowpass", type=float, default=5.0,
                        help="Low-pass cutoff in Hz for the filtered overview plot (0 = no filtered plot)")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.base, f"{args.time}_alignment_plot_data")
    os.makedirs(out_dir, exist_ok=True)

    data = load_runs(args.base, args.time, args.body_mass, args.trim)
    plausibility_report(data)

    versions = [("alignment_overview.png", 0.0)]
    if args.lowpass > 0:
        versions.append((f"alignment_overview_lp{args.lowpass:g}Hz.png", args.lowpass))

    for filename, lp_hz in versions:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        for ax, (name, cfg) in zip(axes.ravel(), PANELS.items()):
            sign = args.sign_sag if cfg["comp"] == "z" else args.sign_cor
            conds = panel_conditions(data, cfg, sign, lp_hz)
            if len(conds) < 2:
                print(f"\n[{name}] skipped: fewer than two conditions with component '{cfg['comp']}'.")
                ax.set_title(f"{cfg['title']}: no data")
                continue

            table = curve_table(conds)
            labels = [c[1] for c in conds]
            if lp_hz == 0:      # CSVs only from the unfiltered version
                table.to_csv(os.path.join(out_dir, f"{name}_curves.csv"),
                             index=False, float_format="%.5g", na_rep="nan")
                points_table(conds, cfg).to_csv(os.path.join(out_dir, f"{name}_points.csv"),
                                                index=False, float_format="%.5g", na_rep="nan")
                print(f"\n[{name}] {len(conds)} conditions: {labels}")
            draw_panel(ax, cfg["title"], table, labels, lp_hz=lp_hz)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, filename), dpi=150)
        plt.close(fig)

    print(f"\nSaved CSVs and plots to: {out_dir}")


if __name__ == "__main__":
    main()