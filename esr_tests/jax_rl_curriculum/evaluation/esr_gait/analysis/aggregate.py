"""
Aggregate several independent training runs (one seed each) from their per-run output files.

Always written and saved (for LaTeX/pgfplots):
    plot_data/<curve>.csv, plot_data/rom_comparison.csv,
    metrics_mean_std.csv, summary_mean_std.csv, symmetry_mean_std.csv, PNG plots
Only with write_per_run=True:
    *_per_run.csv
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from esr_gait.analysis.io import save_curve_csv
from esr_gait.analysis.plotting import plot_aggregate_into_axis, RUN_COLORS

DDOF = 1  # sample SD across the runs
JOINTS = ("ankle", "knee", "hip")
QTYS = (("angle", "deg"), ("moment", "Nm/kg"), ("power", "W/kg"))


def _all_exist(runs, rel_path):
    """True, if rel_path exists in each run folder; else note with affected runs."""
    missing = [r["label"] for r in runs if not os.path.exists(os.path.join(r["dir"], rel_path))]
    if missing:
        print(f"NOTE: '{rel_path}' is missing in {missing} -> skipped")
    return not missing


# Load runs
def load_runs(run_dirs, labels):
    runs = []
    for d, lab in zip(run_dirs, labels):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Run folder not found: {d}")
        runs.append({"label": lab, "dir": d})
    return runs


# Curves
def aggregate_curves(runs, out_dir):
    """
    Reads plot_data/*.csv for each run, averages across the runs, and writes the data using save_curve_csv.
    """
    first_dir = os.path.join(runs[0]["dir"], "plot_data")
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(first_dir) if f.endswith(".csv"))
    agg_all = {}
    for name in names:
        if name == "rom_comparison":
            continue
        if not _all_exist(runs, os.path.join("plot_data", f"{name}.csv")):
            continue
        dfs = [pd.read_csv(os.path.join(r["dir"], "plot_data", f"{name}.csv")) for r in runs]
        xcol = dfs[0].columns[0]
        x = dfs[0][xcol].values
        sims = np.stack([d["sim_mean"].values for d in dfs])
        mean = np.nanmean(sims, axis=0)
        std = np.nanstd(sims, axis=0, ddof=DDOF) if len(dfs) > DDOF else np.zeros_like(mean)

        extra = {}
        for c in dfs[0].columns:                       # literature, rl_goal, esr_hinge, tau_esr, ...
            if c in (xcol, "sim_mean", "sim_lower", "sim_upper"):
                continue
            extra[c] = dfs[0][c].values if c == "literature" else np.nanmean([d[c].values for d in dfs], axis=0)
        for r, d in zip(runs, dfs):                    # individual runs (for thin lines in TikZ)
            extra[f"sim_{r['label']}"] = d["sim_mean"].values

        # Columns: xcol, sim_mean, sim_lower, sim_upper (= mean -/+ SD between runs), literature, ..., sim_<label>
        save_curve_csv(out_dir, name, x, mean, std, lit=None, extra=extra, xname=xcol)
        agg_all[name] = pd.read_csv(os.path.join(out_dir, "plot_data", f"{name}.csv"))
    return agg_all


def warn_if_runs_identical(agg_all, rel_tol=1e-3):
    """
    Issues a warning if the variance between runs is negligible (e.g., the same training seed).
    """
    ratios = []
    for a in agg_all.values():
        spread = np.nanmax(a["sim_mean"]) - np.nanmin(a["sim_mean"])
        if spread > 1e-9:
            ratios.append(np.nanmax(a["sim_upper"] - a["sim_mean"]) / spread)
    if ratios and np.median(ratios) < rel_tol:
        print("WARNING: The runs are practically identical (Std ~ 0). "
              "Same training seed? Then the variation between the seeds isn't meaningful.")


def _panel(ax, agg, labels, title, unit, xlabel="Gait cycle [%]"):
    x = agg.iloc[:, 0].values
    plot_aggregate_into_axis(
        ax, x, agg["sim_mean"].values, (agg["sim_upper"] - agg["sim_mean"]).values,
        run_curves=[agg[f"sim_{l}"].values for l in labels], run_labels=labels,
        lit_y=agg["literature"].values if "literature" in agg.columns else None,
        rl_goal=agg["rl_goal"].values if "rl_goal" in agg.columns else None,
        title=title, unit=unit, xlabel=xlabel, n_runs=len(labels))


def plot_aggregate_curves(agg_all, labels, out_dir):
    """
    Create aggregated curve plots (ankle, knee, hip, grf comparison) for all given runs.
    """
    for j in JOINTS:
        fig, axes = plt.subplots(3, 2, figsize=(14, 12))
        for r, (qty, unit) in enumerate(QTYS):
            for c, side in enumerate(("left", "right")):
                name = f"{j}_{qty}_{side}"
                if name in agg_all:
                    _panel(axes[r, c], agg_all[name], labels, f"{j.capitalize()} {qty} {side}", unit)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{j}_comparison_mean_std.png"), dpi=200)
        plt.close(fig)

    if "grf_left" in agg_all and "grf_right" in agg_all:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, side in zip(axes, ("left", "right")):
            _panel(ax, agg_all[f"grf_{side}"], labels, f"GRF {side}", "% BW", xlabel="% Stance phase")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "grf_comparison_mean_std.png"), dpi=200)
        plt.close(fig)


# ROM
def aggregate_rom(runs, out_dir, write_per_run=False):
    """
    Create aggregated ROM bar plot (+ plot_data/rom_comparison.csv) for all given runs.
    """
    if not _all_exist(runs, os.path.join("plot_data", "rom_comparison.csv")):
        return
    os.makedirs(os.path.join(out_dir, "plot_data"), exist_ok=True)
    per_run = pd.concat([pd.read_csv(os.path.join(r["dir"], "plot_data", "rom_comparison.csv")).assign(run=r["label"])
                         for r in runs], ignore_index=True)
    if write_per_run:
        per_run.to_csv(os.path.join(out_dir, "rom_per_run.csv"), index=False)

    agg = per_run.groupby("label", sort=False).agg(
        literature=("literature", "first"), sim_mean=("simulation", "mean"), sim_std=("simulation", "std")
    ).reset_index()
    # same format as per run (label, literature, simulation, simulation_std) -> for pgfplots
    pd.DataFrame({"label": agg["label"], "literature": agg["literature"], "simulation": agg["sim_mean"],
                  "simulation_std": agg["sim_std"]}).to_csv(
        os.path.join(out_dir, "plot_data", "rom_comparison.csv"), index=False)

    x, w = np.arange(len(agg)), 0.35
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - w / 2, agg["literature"], w, label="Literature")
    ax.bar(x + w / 2, agg["sim_mean"], w, yerr=agg["sim_std"], capsize=5,
           label=f"Simulation (mean ± SD between runs, n={len(runs)})")
    pos = {lab: i for i, lab in enumerate(agg["label"])}
    for i, r in enumerate(runs):                        # individual runs as colored points
        pts = per_run[per_run["run"] == r["label"]]
        ax.scatter([x[pos[l]] + w / 2 for l in pts["label"]], pts["simulation"],
                   color=RUN_COLORS[i % len(RUN_COLORS)], edgecolor="k", linewidth=0.5,
                   s=28, zorder=3, label=r["label"])
    ax.set_xticks(x)
    ax.set_xticklabels(agg["label"])
    ax.set_ylabel("ROM [deg]")
    ax.set_title("Range of Motion: Simulation vs Literature")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rom_comparison_mean_std.png"), dpi=200)
    plt.close(fig)


# Metrics
def _run_headlines(m):
    """
    Metrics per run with the same names as in run_comparison_summary.csv.
    """
    r, l = m["Signal"].str.endswith("R"), m["Signal"].str.endswith("L")
    out = {"mean_pearson_r": m["Pearson_r"].mean(), "mean_ccc": m["CCC"].mean(),
           "mean_pearson_r_right": m.loc[r, "Pearson_r"].mean(), "mean_ccc_right": m.loc[r, "CCC"].mean(),
           "mean_pearson_r_left": m.loc[l, "Pearson_r"].mean(), "mean_ccc_left": m.loc[l, "CCC"].mean()}
    for unit in ("angle_deg", "moment_Nm_kg", "power_W_kg"):
        u = m["Unit"] == unit
        out[f"mean_rmse_{unit}"] = m.loc[u, "RMSE_vs_literature"].mean()
        out[f"mean_rmse_{unit}_right"] = m.loc[r & u, "RMSE_vs_literature"].mean()
        out[f"mean_rmse_{unit}_left"] = m.loc[l & u, "RMSE_vs_literature"].mean()
    return out


def aggregate_metrics(runs, out_dir, write_per_run=False):
    if not _all_exist(runs, "literature_comparison_metrics.csv"):
        return
    per_run = pd.concat([pd.read_csv(os.path.join(r["dir"], "literature_comparison_metrics.csv")).assign(run=r["label"])
                         for r in runs], ignore_index=True)

    agg = per_run.groupby("Signal", sort=False).agg(
        Unit=("Unit", "first"),
        r_mean=("Pearson_r", "mean"), r_std=("Pearson_r", "std"),
        ccc_mean=("CCC", "mean"), ccc_std=("CCC", "std"),
        rmse_mean=("RMSE_vs_literature", "mean"), rmse_std=("RMSE_vs_literature", "std"),
        n=("Pearson_r", "count")).reset_index()
    agg.to_csv(os.path.join(out_dir, "metrics_mean_std.csv"), index=False)

    summary = pd.DataFrame([{"run": r["label"], **_run_headlines(per_run[per_run["run"] == r["label"]])}
                            for r in runs]).set_index("run")
    summary.agg(["mean", "std", "min", "max"]).T.to_csv(os.path.join(out_dir, "summary_mean_std.csv"))

    if write_per_run:
        per_run.to_csv(os.path.join(out_dir, "metrics_per_run.csv"), index=False)
        summary.to_csv(os.path.join(out_dir, "summary_per_run.csv"))


# Symmetry analysis
def aggregate_symmetry(runs, out_dir, write_per_run=False):
    if not _all_exist(runs, "symmetry_result.csv"):
        return
    per_run = pd.concat([pd.read_csv(os.path.join(r["dir"], "symmetry_result.csv")).assign(run=r["label"])
                         for r in runs], ignore_index=True)
    per_run["Value"] = pd.to_numeric(per_run["Value"], errors="coerce")
    per_run.groupby("Metric", sort=False)["Value"].agg(["mean", "std", "min", "max", "count"]).to_csv(
        os.path.join(out_dir, "symmetry_mean_std.csv"))
    if write_per_run:
        per_run.to_csv(os.path.join(out_dir, "symmetry_per_run.csv"), index=False)