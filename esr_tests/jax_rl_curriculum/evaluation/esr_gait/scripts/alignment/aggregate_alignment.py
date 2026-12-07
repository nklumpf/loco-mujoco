"""
Aggregate the alignment curves (alignment_curves.py) of several runs/seeds: mean +- SD over the runs.

Input: a .txt file with one entry per line (empty lines and lines starting with '#' are ignored). Each entry is
    - the run folder     plots/ESR/linear/2026-11-27/10-15-00   -> '<run>_alignment_plot_data' next to it is used
    - the data folder    plots/ESR/linear/2026-11-27/10-15-00_alignment_plot_data
    - a parent folder that contains exactly one '*_alignment_plot_data' folder (searched recursively)
alignment_curves.py has to be run for every seed first.

Output (in --out_dir):
    <panel>_curves.csv     stance_pct, <cond> (mean over runs), <cond>_sd (SD between runs),
                           <cond>_sd_within (mean of the within-run SDs)
    <panel>_points.csv     <metric>_mean (mean over runs), <metric>_sd (SD between runs),
                           <metric>_sd_within, n_runs
    alignment_overview.png four panels (band = SD between runs for 'aligned'), <panel>.png single panels
    runs.txt               copy of the used run list

Default --out_dir: <common parent of all runs>/aggregated_alignment/<name of the txt file>

Usage:
    python -m esr_gait.scripts.alignment.aggregate_alignment --runs runs_alignment.txt
    python -m esr_gait.scripts.alignment.aggregate_alignment --runs runs_alignment.txt --lowpass 5 --band_all
"""

import argparse
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from esr_gait.analysis.alignment_core import (PANELS, aggregate_curves, aggregate_points, draw_panel, read_run_list,
                                         resolve_data_dir)


def default_out_dir(data_dirs, runs_file):
    absolute = [os.path.abspath(d) for d in data_dirs]
    try:
        parent = os.path.commonpath(absolute)
    except ValueError:
        parent = os.path.dirname(os.path.abspath(runs_file))
    if parent in absolute:
        parent = os.path.dirname(parent)
    return os.path.join(parent, "aggregated_alignment", os.path.splitext(os.path.basename(runs_file))[0])


def main():
    parser = argparse.ArgumentParser(description="Aggregate alignment curves over several runs (mean +- SD)")
    parser.add_argument("--runs", required=True, help=".txt file with one run (or alignment_plot_data) folder per line")
    parser.add_argument("--out_dir", default=None, help="Output folder (default: see docstring)")
    parser.add_argument("--lowpass", type=float, default=5.0,
                        help="Low-pass cutoff in Hz on every run's mean curve before aggregating (0 = off); "
                             "does not affect the *_points.csv values")
    parser.add_argument("--band_all", action="store_true", help="SD band for every condition (default: only 'aligned')")
    args = parser.parse_args()

    entries = read_run_list(args.runs)
    if len(entries) < 2:
        raise SystemExit("Need at least two runs in the list.")
    data_dirs = [resolve_data_dir(e) for e in entries]
    print(f"{len(data_dirs)} runs:")
    for d in data_dirs:
        print(f"  {d}")

    out_dir = args.out_dir or default_out_dir(data_dirs, args.runs)
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(args.runs, os.path.join(out_dir, "runs.txt"))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (panel, cfg) in zip(axes.ravel(), PANELS.items()):
        curve_dfs, point_dfs = [], []
        for d in data_dirs:
            cpath = os.path.join(d, f"{panel}_curves.csv")
            ppath = os.path.join(d, f"{panel}_points.csv")
            if os.path.isfile(cpath):
                curve_dfs.append(pd.read_csv(cpath))
                if os.path.isfile(ppath):
                    point_dfs.append(pd.read_csv(ppath))
            else:
                print(f"  [{panel}] WARNING: no {os.path.basename(cpath)} in {d}")
        if len(curve_dfs) < 2:
            print(f"[{panel}] skipped: fewer than two runs with data.")
            ax.set_title(f"{cfg['title']}: no data")
            continue

        table, conds = aggregate_curves(panel, curve_dfs, args.lowpass)
        if table is None:
            print(f"[{panel}] skipped: fewer than two common conditions.")
            ax.set_title(f"{cfg['title']}: no data")
            continue
        table.to_csv(os.path.join(out_dir, f"{panel}_curves.csv"), index=False, float_format="%.5g", na_rep="nan")
        if len(point_dfs) >= 2:
            aggregate_points(point_dfs, conds).to_csv(os.path.join(out_dir, f"{panel}_points.csv"),
                                                      index=False, float_format="%.5g", na_rep="nan")
        print(f"[{panel}] {len(curve_dfs)} runs, {len(conds)} conditions: {conds}")

        bands = conds if args.band_all else ["aligned"]
        draw_panel(ax, cfg["title"], table, conds, bands, len(curve_dfs), args.lowpass)
        single, sax = plt.subplots(figsize=(7, 5))
        draw_panel(sax, cfg["title"], table, conds, bands, len(curve_dfs), args.lowpass)
        single.tight_layout()
        single.savefig(os.path.join(out_dir, f"{panel}.png"), dpi=150)
        plt.close(single)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "alignment_overview.png"), dpi=150)
    plt.close(fig)
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()