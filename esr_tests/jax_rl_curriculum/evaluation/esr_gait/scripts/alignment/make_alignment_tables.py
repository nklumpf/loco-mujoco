#!/usr/bin/env python3
"""
Alignment-sensitivity tables and plots, averaged over several seeds (all based on DESPIKED runs).
CSV data (for pgfplots) and the matching PNG plots are written to the same folder.

Input:   a .txt file with one nominal run folder per line (one line per seed), e.g.
             plots/ESR/linear/2026-10-27/07-14-55
             plots/ESR/linear/2026-11-21/06-28-35
             plots/ESR/linear/2026-11-21/17-43-06
         Lines that are empty or start with '#' are ignored.
         The sweep runs are siblings of each nominal folder:
             <DATE>/<TIME>_pos0.005_0_ori0_0_0, ...
         The despiked variants are <folder>_despiked_lp10 (suffix configurable).
         analyze_run (metrics) and the plot data must have been run on the despiked folders first
         (alignments.sh does this).

Output (in --out_dir, default plots/alignment):
    sensitivity/
        align_{left,right}_<param>.csv       mean over seeds (data for pgfplots)
        align_{left,right}_<param>_std.csv   std between seeds
            Columns: offset, r, ccc, angle, moment, power
            offset:  position in mm, orientation in deg (nominal = 0)
            Metrics: relative change vs. the nominal run of the SAME seed in %,
                     positive = better (r, CCC: increase = better; RMSE: decrease = better)
        sensitivity_<param>.png              one figure per subfigure (left intact | right prosthesis)
                                             param = ori3 / ori1 (sagittal / coronal angle),
                                                     pos1 / pos2 (sagittal / coronal translation)
        alignment_sensitivity_{angle,translation}.png   2x2 overviews (rows: sagittal / coronal)
    socket_reactions/                        seed-averaged socket reaction curves (default on)
        <panel>_curves.csv, <panel>_points.csv, <panel>.png, alignment_overview.png
        (alignment_curves.py per seed on the despiked data + aggregate_alignment.py over the seeds;
         helper files are created in a temporary folder that is deleted afterwards)

Metrics source: literature_comparison_metrics.csv in each run folder (written by analyze_run).
The per-run summary (mean r / CCC / RMSE per side) is recomputed here with the same logic as
in analyze_run, so the central run_comparison_summary.csv is not needed.

Command: 
    python esr_gait/scripts/alignment/make_alignment_tables.py --seeds groups/runs_alignment.txt
    python esr_gait/scripts/alignment/make_alignment_tables.py --seeds seeds.txt --err
    python esr_gait/scripts/alignment/make_alignment_tables.py --seeds seeds.txt --no_socket
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Order of the offsets in the folder names: pos<a>_<b>_ori<x>_<y>_<z>
PARAMS = ["pos1", "pos2", "ori1", "ori2", "ori3"]
SCALE = [1000, 1000, 180 / np.pi, 180 / np.pi, 180 / np.pi]  # m -> mm, rad -> deg
NUM = r"-?[\d.]+"
PATTERN = re.compile(rf"pos({NUM})_({NUM})_ori({NUM})_({NUM})_({NUM})")

NOMINAL = ("nominal", 0.0)                         # key of the nominal run in the condition dicts
ORDER = ["r", "ccc", "angle", "moment", "power"]   # column order of the output tables

# metric -> (legend label, colour, marker) for the sensitivity plots
METRIC_STYLE = {
    "ccc":    ("CCC",         "tab:blue",   "o"),
    "r":      ("Pearson",     "tab:purple", "o"),
    "angle":  ("RMSE angle",  "tab:orange", "s"),
    "moment": ("RMSE moment", "tab:green",  "^"),
    "power":  ("RMSE power",  "tab:brown",  "D"),
}

# param -> (kind, plane, unit) for the sensitivity plots
PARAM_INFO = {
    "ori3": ("angle", "Sagittal", "deg"),
    "ori1": ("angle", "Coronal", "deg"),
    "pos1": ("translation", "Sagittal", "mm"),
    "pos2": ("translation", "Coronal", "mm"),
}
SIDES = (("left", "Left (intact)"), ("right", "Right (prosthesis)"))


# ----------------------------------------------------------------------------------------------
# Finding the runs
# ----------------------------------------------------------------------------------------------
def read_seed_list(path):
    """Read the nominal run folders from the .txt file (ignore empty lines and comments)."""
    lines = [l.strip() for l in Path(path).read_text().splitlines()]
    return [Path(l) for l in lines if l and not l.startswith("#")]


def variant_dir(base, variant, suffix):
    """Original run = base folder, despiked run = base folder + suffix."""
    return base if variant == "original" else base.with_name(base.name + suffix)


def find_conditions(nominal_dir):
    """Find all alignment runs of one seed.

    Returns {(param, offset): base_folder}, including the nominal run under NOMINAL.
    Offsets are converted to mm (position) or deg (orientation).
    """
    runs = {NOMINAL: nominal_dir}
    time = nominal_dir.name
    # fullmatch on the whole folder name -> excludes the *_despiked_* folders
    full = re.compile(re.escape(time) + "_" + PATTERN.pattern)
    for d in sorted(nominal_dir.parent.iterdir()):
        m = full.fullmatch(d.name)
        if not m or not d.is_dir():
            continue
        vals = [float(x) for x in m.groups()]
        nonzero = [i for i, x in enumerate(vals) if x != 0]
        if len(nonzero) != 1:
            print(f"WARNING: skipped (not exactly one non-zero offset): {d.name}")
            continue
        k = nonzero[0]
        runs[(PARAMS[k], round(vals[k] * SCALE[k], 1))] = d
    return runs


def label(key):
    """Log label of an alignment condition, e.g. 'pos1_+5.0' or 'nominal'."""
    return "nominal" if key == NOMINAL else f"{key[0]}_{key[1]:+.1f}"


# ----------------------------------------------------------------------------------------------
# Sensitivity tables
# ----------------------------------------------------------------------------------------------
def read_metrics(run_dir, metrics_file):
    """Per-run summary from literature_comparison_metrics.csv (same logic as in analyze_run).

    The file has one row per signal (Signal, Pearson_r, CCC, RMSE_vs_literature, Unit).
    Signals ending in 'R' belong to the right (prosthetic) side, 'L' to the left side.
    RMSE is averaged separately per unit because the units are not comparable.
    """
    c = pd.read_csv(run_dir / metrics_file)
    out = {}
    for side, tag in (("right", "R"), ("left", "L")):
        mask = c["Signal"].str.endswith(tag)
        out[f"mean_pearson_r_{side}"] = c.loc[mask, "Pearson_r"].mean(skipna=True)
        out[f"mean_ccc_{side}"] = c.loc[mask, "CCC"].mean(skipna=True)
        for unit in ("angle_deg", "moment_Nm_kg", "power_W_kg"):
            sel = c[mask & (c["Unit"] == unit)]
            out[f"mean_rmse_{unit}_{side}"] = sel["RMSE_vs_literature"].mean(skipna=True)
    return pd.Series(out)


def build_tables(seeds, args):
    """Relative change vs. nominal (in %, positive = better) for every seed, side, condition and metric.

    The change is computed per seed against that seed's own nominal run and averaged afterwards,
    so differences in the nominal performance between seeds do not enter the sensitivity.
    Returns a long-format DataFrame: seed, side, param, offset, metric, value.
    """
    rows = []
    for s, runs in enumerate(seeds):
        try:
            nom = read_metrics(variant_dir(runs[NOMINAL], args.variant, args.suffix), args.metrics_file)
        except Exception as e:
            print(f"WARNING: seed {s}: nominal metrics missing ({e}) -> seed skipped")
            continue

        for key, base in runs.items():
            if key == NOMINAL:
                continue
            try:
                m = read_metrics(variant_dir(base, args.variant, args.suffix), args.metrics_file)
            except Exception as e:
                print(f"WARNING: seed {s}, {label(key)}: metrics missing ({e})")
                continue

            for side in ("right", "left"):
                # column in the summary -> (short name, True if higher values are better)
                metrics = {
                    f"mean_pearson_r_{side}":         ("r",      True),
                    f"mean_ccc_{side}":               ("ccc",    True),
                    f"mean_rmse_angle_deg_{side}":    ("angle",  False),
                    f"mean_rmse_moment_Nm_kg_{side}": ("moment", False),
                    f"mean_rmse_power_W_kg_{side}":   ("power",  False),
                }
                for col, (name, higher_is_better) in metrics.items():
                    b = float(nom[col])
                    # sign convention: positive = better than nominal
                    diff = (float(m[col]) - b) if higher_is_better else (b - float(m[col]))
                    rows.append(dict(seed=s, side=side, param=key[0], offset=key[1],
                                     metric=name, value=100 * diff / b))
    return pd.DataFrame(rows)


def write_tables(df, sens_dir):
    """Write mean and std over seeds as one CSV per side and parameter (nominal row = 0)."""
    sens_dir.mkdir(parents=True, exist_ok=True)
    for (side, param), g in df.groupby(["side", "param"]):
        piv = g.pivot_table(index="offset", columns="metric", values="value",
                            aggfunc=["mean", "std"])
        for stat, suffix in (("mean", ""), ("std", "_std")):
            t = piv[stat].reindex(columns=ORDER)
            # add the nominal point (no change by definition, also no spread)
            zero = pd.DataFrame([[0.0] * len(ORDER)], columns=ORDER, index=[0.0])
            # std is NaN if only one seed contributed -> write 0
            t = pd.concat([t.fillna(0.0), zero]).sort_index()
            t.index.name = "offset"
            path = sens_dir / f"align_{side}_{param}{suffix}.csv"
            t.reset_index().to_csv(path, index=False)
            print("written:", path)


# ----------------------------------------------------------------------------------------------
# Sensitivity plots
# ----------------------------------------------------------------------------------------------
def draw_sensitivity_panel(ax, g, title, unit, errorbars, show_ylabel):
    """One panel: change vs. nominal [%] over the offset for all metrics (positive = better)."""
    if g.empty:
        ax.set_title(f"{title}: no data", fontsize=9)
        return
    for metric, (lab, color, marker) in METRIC_STYLE.items():
        s = (g[g["metric"] == metric].groupby("offset")["value"]
             .agg(["mean", "std"]).fillna(0.0))
        s.loc[0.0] = [0.0, 0.0]                       # nominal point
        s = s.sort_index()
        ax.errorbar(s.index, s["mean"], yerr=s["std"] if errorbars else None,
                    color=color, marker=marker, ms=4, lw=1.2, capsize=2, label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(f"Offset [{'mm' if unit == 'mm' else chr(176)}]")
    if show_ylabel:
        ax.set_ylabel("Change vs. nominal [%]")
    ax.grid(True, alpha=0.3)


def plot_sensitivity(df, sens_dir, errorbars):
    """Sensitivity plots (change vs. nominal in %, positive = better), saved as PNG next to the CSVs.

    - sensitivity_<param>:          one figure per subfigure (left | right), e.g. sensitivity_ori3
    - alignment_sensitivity_<kind>: 2x2 overview (rows: sagittal / coronal) per angle / translation
    Error bars (optional) show the SD between the seeds.
    """
    sens_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(sens_dir / f"{name}.png", dpi=300)
        plt.close(fig)

    # one figure per subfigure of the thesis (left intact | right prosthesis)
    for param, (kind, plane, unit) in PARAM_INFO.items():
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
        for j, (side, side_label) in enumerate(SIDES):
            g = df[(df["param"] == param) & (df["side"] == side)]
            draw_sensitivity_panel(axes[j], g, side_label, unit, errorbars, show_ylabel=(j == 0))
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=5, fontsize=8)
        fig.suptitle(f"{plane} {kind} alignment changes", fontsize=10)
        fig.tight_layout(rect=(0, 0.1, 1, 0.95))
        save(fig, f"sensitivity_{param}")

    # 2x2 overview per kind
    for kind, params in (("angle", ("ori3", "ori1")), ("translation", ("pos1", "pos2"))):
        fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex="row", sharey=True)
        for i, param in enumerate(params):
            _, plane, unit = PARAM_INFO[param]
            for j, (side, side_label) in enumerate(SIDES):
                g = df[(df["param"] == param) & (df["side"] == side)]
                draw_sensitivity_panel(axes[i, j], g, f"{plane} - {side_label}", unit,
                                       errorbars, show_ylabel=(j == 0))
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=5, fontsize=8)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        save(fig, f"alignment_sensitivity_{kind}")
    print("saved sensitivity plots to:", sens_dir)


# ----------------------------------------------------------------------------------------------
# Socket reactions (existing scripts, run on the despiked data)
# ----------------------------------------------------------------------------------------------
def run_socket_reactions(seeds, seed_dirs, args, sock_dir):
    """Seed-averaged socket reaction plots from the DESPIKED runs.

    alignment_curves.py looks for '<base>/<time>_pos..._ori...' folders. To make it read the
    despiked data without touching alignment_core, a helper folder per seed is created whose
    entries (named like the original runs) are symlinks to the despiked run folders.
    Then alignment_curves runs on the helper folder (one per seed) and aggregate_alignment.py
    averages the per-seed data folders (mean +- SD between the seeds).
    All helper files live in a temporary folder that is deleted at the end.
    """
    mod = "esr_gait.scripts.alignment"
    work = Path(tempfile.mkdtemp(prefix="alignment_socket_"))
    try:
        data_dirs = []
        for s, (runs, nominal) in enumerate(zip(seeds, seed_dirs)):
            link_dir = work / f"seed{s}"
            link_dir.mkdir(parents=True)
            n_links = 0
            for key, base in runs.items():
                target = variant_dir(base, "despiked", args.suffix)
                if not (target / "raw_joint_data.csv").exists():
                    print(f"WARNING: seed {s}, {label(key)}: no despiked raw_joint_data.csv -> not used")
                    continue
                (link_dir / base.name).symlink_to(target.resolve(), target_is_directory=True)
                n_links += 1
            print(f"seed {s}: {n_links} despiked runs linked")

            data_dir = link_dir / f"{nominal.name}_alignment_plot_data"
            subprocess.run([sys.executable, "-m", f"{mod}.alignment_curves",
                            "--base", str(link_dir), "--time", nominal.name,
                            "--out_dir", str(data_dir),
                            "--lowpass", str(args.lowpass)], check=True)
            data_dirs.append(data_dir)

        runs_file = work / "runs.txt"
        runs_file.write_text("\n".join(str(d) for d in data_dirs) + "\n")
        sock_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", f"{mod}.aggregate_alignment", "--runs", str(runs_file),
               "--out_dir", str(sock_dir), "--lowpass", str(args.lowpass)]
        if args.band_all:
            cmd.append("--band_all")
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    # aggregate_alignment copies the run list into its output folder -> not wanted
    (sock_dir / "runs.txt").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", required=True,
                    help=".txt file with one nominal run folder per line")
    ap.add_argument("--out_dir", default="plots/alignment",
                    help="Output folder (sensitivity/ and socket_reactions/ are created inside)")
    ap.add_argument("--variant", choices=["despiked", "original"], default="despiked",
                    help="Run variant used for the metric tables (socket reactions are always despiked)")
    ap.add_argument("--suffix", default="_despiked_lp10",
                    help="Folder suffix written by despike_run (depends on --lowpass_hz)")
    ap.add_argument("--metrics_file", default="literature_comparison_metrics.csv",
                    help="Per-run metrics file written by analyze_run")
    ap.add_argument("--err", action="store_true",
                    help="Draw the SD between the seeds as error bars in the sensitivity plots")
    ap.add_argument("--no_socket", action="store_true",
                    help="Skip the seed-averaged socket reaction plots")
    ap.add_argument("--lowpass", type=float, default=5.0,
                    help="Low-pass cutoff [Hz] for the socket reaction plots (applied on top of the despiking)")
    ap.add_argument("--band_all", action="store_true",
                    help="SD band for every condition in the socket reaction plots")
    args = ap.parse_args()

    seed_dirs = read_seed_list(args.seeds)
    seeds = [find_conditions(p) for p in seed_dirs]
    for p, runs in zip(seed_dirs, seeds):
        print(f"{p}: {len(runs) - 1} alignment runs found")

    out_dir = Path(args.out_dir)
    sens_dir = out_dir / "sensitivity"
    sock_dir = out_dir / "socket_reactions"

    df = build_tables(seeds, args)
    if df.empty:
        # nothing could be read -> show what is actually in the folder instead of crashing later
        example = variant_dir(seeds[0][NOMINAL], args.variant, args.suffix)
        print(f"\nERROR: no metrics could be read. '{args.metrics_file}' not found in e.g. {example}")
        print("Files there:", sorted(p.name for p in example.iterdir()) if example.is_dir()
              else "folder does not exist")
        raise SystemExit(1)

    write_tables(df, sens_dir)
    plot_sensitivity(df, sens_dir, args.err)
    if not args.no_socket:
        run_socket_reactions(seeds, seed_dirs, args, sock_dir)


if __name__ == "__main__":
    main()