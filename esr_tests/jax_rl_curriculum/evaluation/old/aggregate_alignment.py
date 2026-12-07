"""
Aggregate the alignment curves (alignment_curves.py) of several runs/seeds: mean +- SD over the runs.

Input: a .txt file with one entry per line (empty lines and lines starting with '#' are ignored). Each entry is
either
    - the run folder      plots/ESR/linear/2026-11-27/10-15-00      -> '<run>_alignment_plot_data' next to it is used
    - the data folder     plots/ESR/linear/2026-11-27/10-15-00_alignment_plot_data
    - a parent folder that contains exactly one '*_alignment_plot_data' folder (searched recursively)
i.e. alignment_curves.py has to be run for every seed first.

Output (in --out_dir):
    <panel>_curves.csv     stance_pct, <condition> (mean over runs of the per-run mean curve),
                           <condition>_sd (SD between the runs), <condition>_sd_within (mean of the within-run SDs)
    <panel>_points.csv     one row per condition: <metric>_mean (mean over runs), <metric>_sd (SD between runs),
                           <metric>_sd_within (mean of the within-run SDs), n_runs
    alignment_overview.png four panels, mean curves (+ band = SD between runs for 'aligned')
    <panel>.png            every panel on its own
    runs.txt               copy of the used run list (traceability)

The CSV layout is the same as in alignment_curves.py, so the pgfplots code can be reused (only the file names
and the _sd meaning differ: here SD between runs, not between stance phases).

Default output folder: <common parent of all runs>/aggregated_alignment/<name of the txt file>

Usage:
    python aggregate_alignment.py --runs runs_alignment.txt
    python aggregate_alignment.py --runs runs_alignment.txt --lowpass 5 --band_all
"""

import argparse
import glob
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

PANELS = {
    "sag_angle": "Sagittal angle (socket_ori Z)",
    "sag_trans": "Sagittal translation (socket_pos X)",
    "cor_angle": "Coronal angle (socket_ori X)",
    "cor_trans": "Coronal translation (socket_pos Z)"}


def read_run_list(path):
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip().strip('"').strip("'")
            if line and not line.startswith("#"):
                entries.append(os.path.normpath(os.path.expanduser(line)))
    return entries


def resolve_data_dir(entry):
    """
    Folder with the <panel>_curves.csv files that belongs to a list entry.
    """
    if glob.glob(os.path.join(entry, "*_curves.csv")):
        return entry
    sibling = entry + "_alignment_plot_data"
    if os.path.isdir(sibling):
        return sibling
    found = glob.glob(os.path.join(entry, "**", "*_alignment_plot_data"), recursive=True)
    if len(found) == 1:
        return found[0]
    raise SystemExit(f"Could not resolve a unique alignment_plot_data folder for '{entry}' "
                     f"({len(found)} candidates). Run alignment_curves.py first or give the data folder directly.")


def condition_value(label):
    """
    'aligned' -> 0, 'm6' -> -6, 'p10' -> +10 (for sorting and colours).
    """
    if label == "aligned":
        return 0
    match = re.fullmatch(r"([mp])(\d+)", label)
    return (-1 if match.group(1) == "m" else 1) * int(match.group(2))


def condition_columns(df):
    return [c for c in df.columns if c != "stance_pct" and not c.endswith("_sd")]


def lowpass(signal, cutoff_hz, fs=101.0, order=4):
    """
    Same filter as in alignment_curves.py (101 samples per stance phase -> fs = 101).
    """
    b, a = butter(order, cutoff_hz / (0.5 * fs), btype="low")
    return filtfilt(b, a, signal)


def aggregate_curves(panel, dfs, lp_hz):
    """
    dfs: list of per-run curve tables. Returns (aggregated table, sorted list of conditions, n_runs).
    """
    common = set(condition_columns(dfs[0]))
    for df in dfs[1:]:
        common &= set(condition_columns(df))
    dropped = set().union(*[set(condition_columns(d)) for d in dfs]) - common
    if dropped:
        print(f"  [{panel}] WARNING: conditions not present in all runs are skipped: {sorted(dropped)}")
    conds = sorted(common, key=condition_value)
    if len(conds) < 2:
        return None, conds

    x = dfs[0]["stance_pct"].to_numpy()
    for df in dfs[1:]:
        if len(df) != len(x) or not np.allclose(df["stance_pct"].to_numpy(), x):
            raise SystemExit(f"[{panel}] the stance axes of the runs differ.")

    table = {"stance_pct": x}
    sd_between, sd_within = {}, {}
    for c in conds:
        stack = np.array([d[c].to_numpy(float) for d in dfs])               # (n_runs, 101)
        if lp_hz > 0:
            stack = np.array([lowpass(s, lp_hz) for s in stack])
        table[c] = stack.mean(axis=0)
        sd_between[c] = stack.std(axis=0, ddof=1)
        within = [d[f"{c}_sd"].to_numpy(float) for d in dfs if f"{c}_sd" in d.columns]
        sd_within[c] = np.nanmean(within, axis=0) if within else np.full(len(x), np.nan)
    for c in conds:
        table[f"{c}_sd"] = sd_between[c]
    for c in conds:
        table[f"{c}_sd_within"] = sd_within[c]
    return pd.DataFrame(table), conds


def aggregate_points(panel, dfs, conds):
    """
    Mean/SD over runs of the per-run inset values (min, max, at<NN>) for every condition.
    """
    rows = []
    metrics = sorted({c[:-5] for df in dfs for c in df.columns if c.endswith("_mean")})
    for cond in conds:
        parts = [d[d["label"] == cond].iloc[0] for d in dfs if (d["label"] == cond).any()]
        if not parts:
            continue
        row = {"offset": condition_value(cond), "label": cond, "n_runs": len(parts)}
        for m in metrics:
            means = np.array([p[f"{m}_mean"] for p in parts], float)
            sds = np.array([p[f"{m}_sd"] for p in parts], float)
            row[f"{m}_mean"] = np.nanmean(means)
            row[f"{m}_sd"] = means.std(ddof=1) if len(means) > 1 else np.nan
            row[f"{m}_sd_within"] = np.nanmean(sds) if np.isfinite(sds).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def draw_panel(ax, title, table, conds, band_all, n_runs, lp_hz):
    x = table["stance_pct"].to_numpy()
    cmap = plt.get_cmap("coolwarm")
    for i, c in enumerate(conds):
        color = cmap(i / (len(conds) - 1))
        mean = table[c].to_numpy()
        if band_all or c == "aligned":
            sd = table[f"{c}_sd"].to_numpy()
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2.2 if c == "aligned" else 1.2, label=c)
    suffix = f", {lp_hz:g} Hz LP" if lp_hz > 0 else ""
    ax.set_title(f"{title} (n = {n_runs}{suffix})")
    ax.set_xlabel("Stance [%]")
    ax.set_ylabel("Socket reaction moment [Nm/kg]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)


def main():
    parser = argparse.ArgumentParser(description="Aggregate alignment curves over several runs (mean +- SD)")
    parser.add_argument("--runs", required=True, help=".txt file with one run (or alignment_plot_data) folder per line")
    parser.add_argument("--out_dir", default=None,
                        help="Output folder (default: <common parent>/aggregated_alignment/<txt name>)")
    parser.add_argument("--lowpass", type=float, default=5.0,
                        help="Low-pass cutoff in Hz applied to every run's mean curve before aggregating "
                             "(0 = off). Only affects curves/plots, not the *_points.csv values.")
    parser.add_argument("--band_all", action="store_true", help="SD band for every condition (default: only 'aligned')")
    args = parser.parse_args()

    entries = read_run_list(args.runs)
    if len(entries) < 2:
        raise SystemExit("Need at least two runs in the list.")
    data_dirs = [resolve_data_dir(e) for e in entries]
    print(f"{len(data_dirs)} runs:")
    for d in data_dirs:
        print(f"  {d}")

    if args.out_dir:
        out_dir = args.out_dir
    else:
        try:
            parent = os.path.commonpath([os.path.abspath(d) for d in data_dirs])
        except ValueError:
            parent = os.path.dirname(os.path.abspath(args.runs))
        if parent in [os.path.abspath(d) for d in data_dirs]:
            parent = os.path.dirname(parent)
        out_dir = os.path.join(parent, "aggregated_alignment", os.path.splitext(os.path.basename(args.runs))[0])
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(args.runs, os.path.join(out_dir, "runs.txt"))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (panel, title) in zip(axes.ravel(), PANELS.items()):
        curve_dfs, point_dfs = [], []
        for d in data_dirs:
            cpath = os.path.join(d, f"{panel}_curves.csv")
            ppath = os.path.join(d, f"{panel}_points.csv")
            if os.path.isfile(cpath):
                curve_dfs.append(pd.read_csv(cpath))
                point_dfs.append(pd.read_csv(ppath) if os.path.isfile(ppath) else None)
            else:
                print(f"  [{panel}] WARNING: no {os.path.basename(cpath)} in {d}")
        if len(curve_dfs) < 2:
            print(f"[{panel}] skipped: fewer than two runs with data.")
            ax.set_title(f"{title}: no data")
            continue

        table, conds = aggregate_curves(panel, curve_dfs, args.lowpass)
        if table is None:
            print(f"[{panel}] skipped: fewer than two common conditions.")
            ax.set_title(f"{title}: no data")
            continue
        table.to_csv(os.path.join(out_dir, f"{panel}_curves.csv"), index=False, float_format="%.5g", na_rep="nan")

        valid_points = [p for p in point_dfs if p is not None]
        if len(valid_points) >= 2:
            aggregate_points(panel, valid_points, conds).to_csv(
                os.path.join(out_dir, f"{panel}_points.csv"), index=False, float_format="%.5g", na_rep="nan")
        print(f"[{panel}] {len(curve_dfs)} runs, {len(conds)} conditions: {conds}")

        draw_panel(ax, title, table, conds, args.band_all, len(curve_dfs), args.lowpass)
        single, sax = plt.subplots(figsize=(7, 5))
        draw_panel(sax, title, table, conds, args.band_all, len(curve_dfs), args.lowpass)
        single.tight_layout()
        single.savefig(os.path.join(out_dir, f"{panel}.png"), dpi=150)
        plt.close(single)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "alignment_overview.png"), dpi=150)
    plt.close(fig)
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()