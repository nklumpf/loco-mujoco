"""
Aggregate several independent training runs (one seed each).
    python -m esr_gait.scripts.pipeline.aggregate_run --runs_file groups/ESR_linear_P1.txt
Creation of aggregated plots (comparison, rom), *.csv files in plot_data for plotting in Latex as well as metrics and symmetry analysis in *.csv files
    ... --per_run     # additionally *_per_run.csv

Socket joint / contact times (needs plot_contact_pistoning to be run in every run folder first):
    plot_data/socket_joint_aggregated.csv   phase, <col>_mean, <col>_sd_cycles (SD over all cycles of all runs),
                                            <col>_sd_seeds (SD between the run means), <col>_<label> (mean of each run)
    plot_data/socket_joint_{limits,events,stats,stats_per_run}.csv
    plot_data/contact_times_per_step.csv / contact_gait_diagram.csv   all runs concatenated ('run' column)
    plot_data/contact_times_summary.csv     mean / SD / n over all pooled steps
    socket_joint_aggregated.png
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from esr_gait.analysis.gait import get_plot_dir
from esr_gait.analysis.aggregate import (load_runs, aggregate_curves, warn_if_runs_identical,
                                         plot_aggregate_curves, aggregate_rom, aggregate_metrics,
                                         aggregate_symmetry)
from esr_gait.analysis.symmetry import symmetry_index, STEPS_DIR

COLOR_PROSTHESIS = "#E69F00"
POOLED_FILES = ("contact_times_per_step.csv", "contact_gait_diagram.csv")

SOCKET_DIR = "contact_socket_data"      # written by plot_contact_pistoning (not plot_data/, see aggregate_curves)


def parse_runs_file(path):
    dirs, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split("#")[0].split()
            if parts:
                dirs.append(parts[0])
                labels.append(parts[1] if len(parts) > 1 else None)
    return dirs, labels


def _run_file(d, name):
    """plot_data file of a run folder (also accepts run ids without the 'plots/' prefix)."""
    for base in (d, os.path.join("plots", d)):
        p = os.path.join(base, SOCKET_DIR, name)
        # p = os.path.join(base, "plot_data", name)
        if os.path.isfile(p):
            return p
    return None


def aggregate_socket(dirs, labels, out_dir):
    """Aggregate socket joint curves and contact times over several runs (seeds).

    Needs plot_data/*.csv written by plot_contact_pistoning in every run folder; skipped otherwise.
    Socket joint: single cycles of all runs are pooled (mean / SD over all cycles), additionally the
    SD between the run means. Per-step contact files are concatenated (extra 'run' column).
    """
    # data_dir = os.path.join(out_dir, "plot_data")
    # os.makedirs(data_dir, exist_ok=True)
    data_dir = os.path.join(out_dir, SOCKET_DIR)
    os.makedirs(data_dir, exist_ok=True)

    # --- contact times / gait diagram: one row per step or stance phase -> concatenate, do not average
    for name in POOLED_FILES:
        parts = []
        for d, lab in zip(dirs, labels):
            p = _run_file(d, name)
            if p:
                part = pd.read_csv(p)
                part.insert(0, "run", lab)
                parts.append(part)
        if parts:
            pooled = pd.concat(parts, ignore_index=True)
            pooled.to_csv(os.path.join(data_dir, name), index=False, float_format="%.6g")
            if name == "contact_times_per_step.csv":
                (pooled.groupby("side")["contact_time"].agg(mean="mean", std="std", n="count")
                 .reset_index().to_csv(os.path.join(data_dir, "contact_times_summary.csv"),
                                       index=False, float_format="%.6g"))

    # --- socket joint cycles
    found = [(d, lab, _run_file(d, "socket_joint_cycles.csv")) for d, lab in zip(dirs, labels)]
    found = [(d, lab, p) for d, lab, p in found if p]
    if len(found) < 2:
        print("socket joint: fewer than 2 runs with socket_joint_cycles.csv -> skipped "
              "(run plot_contact_pistoning in the run folders first)")
        return
    if len(found) < len(dirs):
        print(f"WARNING socket joint: only {len(found)} of {len(dirs)} runs have socket_joint_cycles.csv")

    per_run, phase = {}, None            # label -> {column: array (n_points, n_cycles)}
    for d, lab, p in found:
        df = pd.read_csv(p)
        phase = df["phase"].to_numpy()
        sig = {}
        for c in df.columns:
            m = re.fullmatch(r"(.+)_c\d+", c)
            if m:
                sig.setdefault(m.group(1), []).append(df[c].to_numpy())
        per_run[lab] = {k: np.column_stack(v) for k, v in sig.items()}
    cols = [c for c in next(iter(per_run.values())) if all(c in r for r in per_run.values())]

    out = {"phase": phase}
    for c in cols:
        all_cycles = np.hstack([r[c] for r in per_run.values()])                    # all cycles of all runs
        run_means = np.column_stack([r[c].mean(axis=1) for r in per_run.values()])  # one mean per run
        out[f"{c}_mean"] = all_cycles.mean(axis=1)
        out[f"{c}_sd_cycles"] = all_cycles.std(axis=1)
        out[f"{c}_sd_seeds"] = run_means.std(axis=1, ddof=1)
        for lab, col in zip(per_run, run_means.T):
            out[f"{c}_{lab}"] = col
    agg = pd.DataFrame(out)
    agg.to_csv(os.path.join(data_dir, "socket_joint_aggregated.csv"), index=False, float_format="%.6g")

    # --- limits (red lines) from the first run, mean toe-off over the runs, statistics
    lim_path = _run_file(found[0][0], "socket_joint_limits.csv")
    limits = pd.read_csv(lim_path) if lim_path else None
    if limits is not None:
        limits.to_csv(os.path.join(data_dir, "socket_joint_limits.csv"), index=False, float_format="%.6g")

    toe = []
    for d, _, _ in found:
        p = _run_file(d, "socket_joint_events.csv")
        if p:
            toe.append(float(pd.read_csv(p)["mean_toe_off_pct"].iloc[0]))
    mean_to = float(np.nanmean(toe)) if toe else None
    if mean_to is not None:
        pd.DataFrame([{"mean_toe_off_pct": mean_to}]).to_csv(
            os.path.join(data_dir, "socket_joint_events.csv"), index=False, float_format="%.6g")

    stats = []
    for d, lab, _ in found:
        p = _run_file(d, "socket_joint_stats.csv")
        if p:
            s = pd.read_csv(p)
            s.insert(0, "run", lab)
            stats.append(s)
    if stats:
        allstats = pd.concat(stats, ignore_index=True)
        allstats.to_csv(os.path.join(data_dir, "socket_joint_stats_per_run.csv"),
                        index=False, float_format="%.6g")
        (allstats.drop(columns=["run", "Column", "Unit"], errors="ignore")
         .groupby("Signal", sort=False).mean().reset_index()
         .to_csv(os.path.join(data_dir, "socket_joint_stats.csv"), index=False, float_format="%.6g"))

    # --- plot
    nrows = int(np.ceil(len(cols) / 3))
    fig, axes = plt.subplots(nrows, 3, figsize=(15, 4 * nrows), sharex=True, squeeze=False)
    for ax, c in zip(axes.ravel(), cols):
        for lab in per_run:
            ax.plot(phase, agg[f"{c}_{lab}"], color="grey", alpha=0.5, linewidth=0.8)
        mean, sd = agg[f"{c}_mean"], agg[f"{c}_sd_cycles"]
        ax.plot(phase, mean, color=COLOR_PROSTHESIS, linewidth=2.2)
        ax.fill_between(phase, mean - sd, mean + sd, color=COLOR_PROSTHESIS, alpha=0.25)
        title, unit = c, ""
        if limits is not None and (limits["column"] == c).any():
            info = limits[limits["column"] == c].iloc[0]
            title, unit = info["signal"], f"[{info['unit']}]"
            for lim in (info["lower"], info["upper"]):
                ax.axhline(lim, color="red", linestyle="--", linewidth=1)
        if mean_to is not None:
            ax.axvline(mean_to, color="grey", linestyle=":", linewidth=1)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(True, alpha=0.3)
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Gait cycle [%]")
    fig.suptitle(f"Socket joint over the gait cycle (prosthetic side), {len(per_run)} runs", y=1.0)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "socket_joint_aggregated.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"socket joint: {len(per_run)} runs aggregated -> {out_dir}")



STEP_HIST_METRICS = ["step_length", "stance_time", "swing_time"]   # histograms + point plots
STEP_SI_METRICS = STEP_HIST_METRICS + ["stance_pct", "swing_pct"]  # SI table additionally
N_BINS = 15
METRIC_LABELS = {"step_length": ("Step length", "m"), "stance_time": ("Stance time", "s"),
                 "swing_time": ("Swing time", "s"), "stance_pct": ("Stance phase", r"\%"),
                 "swing_pct": ("Swing phase", r"\%")}


def aggregate_symmetry_steps(dirs, labels, out_dir):
    """Per-step symmetry data (symmetry_steps.csv of every run) aggregated over runs/seeds.

    Writes to <out_dir>/symmetry_data/:
        symmetry_si_seeds.csv        SI + left/right mean per seed and metric
        symmetry_si_summary.csv      mean +- SD over seeds (SI, left, right) + label, unit
        symmetry_points_<metric>.csv mean +- SD over all pooled steps, left (x=0) / right (x=1)
        symmetry_hist_<metric>.csv   edge, left, right = share of steps [%], every seed weighted equally
    """
    frames = []
    for d, lab in zip(dirs, labels):
        for base in (d, os.path.join("plots", d)):
            p = os.path.join(base, STEPS_DIR, "symmetry_steps.csv")
            if os.path.isfile(p):
                part = pd.read_csv(p)
                part["seed"] = lab
                frames.append(part)
                break
        else:
            print(f"WARNING symmetry steps: no symmetry_steps.csv for {lab} (run analyze_run first)")
    if len(frames) < 2:
        print("symmetry steps: fewer than 2 runs with data -> skipped")
        return
    steps = pd.concat(frames, ignore_index=True)

    data_dir = os.path.join(out_dir, STEPS_DIR)
    os.makedirs(data_dir, exist_ok=True)

    # --- SI per seed, then mean +- SD over seeds
    rows = []
    for metric in STEP_SI_METRICS:
        for seed, g in steps[steps["metric"] == metric].groupby("seed"):
            l = g.loc[g["side"] == "left", "value"].mean()
            r = g.loc[g["side"] == "right", "value"].mean()
            rows.append({"metric": metric, "seed": seed, "mean_left": l, "mean_right": r,
                         "SI_percent": symmetry_index(l, r),
                         "abs_diff": abs(l - r)})
    si = pd.DataFrame(rows)
    si.to_csv(os.path.join(data_dir, "symmetry_si_seeds.csv"), index=False, float_format="%.6g")

        # one file per metric with the SI / abs. difference of every seed
    for metric in STEP_SI_METRICS:
        s = si[si["metric"] == metric].reset_index(drop=True)
        s.insert(0, "idx", np.arange(1, len(s) + 1))
        s.to_csv(os.path.join(data_dir, f"symmetry_seeds_{metric}.csv"), index=False, float_format="%.6g")

    # wide table: SI per seed + mean (no SD, with n = 3 the single values are more honest)
    wide = si.pivot(index="metric", columns="seed", values="SI_percent").reindex(STEP_HIST_METRICS)
    wide.columns = [f"s{i + 1}" for i in range(wide.shape[1])]
    wide["mean"] = wide.mean(axis=1)
    wide.insert(0, "label", [METRIC_LABELS[k][0] for k in wide.index])
    wide.to_csv(os.path.join(data_dir, "symmetry_si_table.csv"), index=False, float_format="%.6g")
    # NEW END

    summary = (si.groupby("metric", sort=False)
               .agg(SI_mean=("SI_percent", "mean"), SI_std=("SI_percent", "std"),
                    diff_mean=("abs_diff", "mean"), diff_std=("abs_diff", "std"),
                    left_mean=("mean_left", "mean"), left_std=("mean_left", "std"),
                    right_mean=("mean_right", "mean"), right_std=("mean_right", "std"),
                    n_seeds=("seed", "nunique")).reset_index())
    summary["label"] = summary["metric"].map(lambda k: METRIC_LABELS[k][0])
    summary.to_csv(os.path.join(data_dir, "symmetry_si_summary.csv"), index=False, float_format="%.6g")
    print(summary.to_string(index=False))

    # --- mean +- SD over all pooled steps, one file per metric (point/errorbar plots)
    for metric in STEP_HIST_METRICS:
        m = steps[steps["metric"] == metric]
        pts = []
        for x, side in ((0, "left"), (1, "right")):
            v = m.loc[m["side"] == side, "value"]
            pts.append({"x": x, "side": side, "mean": v.mean(), "sd": v.std(), "n": len(v)})
        pd.DataFrame(pts).to_csv(os.path.join(data_dir, f"symmetry_points_{metric}.csv"),
                                 index=False, float_format="%.6g")


    for _, row in summary.iterrows():
            metric = row["metric"]
            pd.DataFrame([
                {"x": 0,
                "side": "left",
                "diff_mean": row["diff_mean"],
                "diff_sd": row["diff_std"],
                "n": row["n_seeds"]}]).to_csv(os.path.join(data_dir, f"symmetry_diff_{metric}.csv"), index=False, float_format="%.6g")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=None,
                   help="output folder name (default: name of the runs_file without .txt)")
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--runs_file", default=None)
    p.add_argument("--per_run", action="store_true", help="write additionally *_per_run.csv")
    args = p.parse_args()

    name = args.name
    if name is None:
        if not args.runs_file:
            raise SystemExit("Either --name or --runs_file is required.")
        name = os.path.splitext(os.path.basename(args.runs_file))[0]

    dirs, labels = list(args.runs), list(args.labels or [None] * len(args.runs))
    if len(labels) != len(dirs):
        raise SystemExit("--labels must have exactly as many entries as --runs")
    if args.runs_file:
        d, l = parse_runs_file(args.runs_file)
        dirs += d
        labels += l
    labels = [l or f"run{i + 1}" for i, l in enumerate(labels)]
    if len(dirs) < 2:
        raise SystemExit("At least 2 Runs necessary.")

    out_dir = get_plot_dir("aggregate", None, name)         # -> plots/aggregate/<name>
    runs = load_runs(dirs, labels)

    agg_all = aggregate_curves(runs, out_dir)
    warn_if_runs_identical(agg_all)
    plot_aggregate_curves(agg_all, labels, out_dir)
    aggregate_rom(runs, out_dir, write_per_run=args.per_run)
    aggregate_metrics(runs, out_dir, write_per_run=args.per_run)
    aggregate_symmetry(runs, out_dir, write_per_run=args.per_run)
    aggregate_socket(dirs, labels, out_dir)
    aggregate_symmetry_steps(dirs, labels, out_dir)

    pd.DataFrame({"label": labels, "run_dir": dirs}).to_csv(os.path.join(out_dir, "runs.csv"), index=False)
    print(f"\nFinished: {out_dir}")


if __name__ == "__main__":
    main()