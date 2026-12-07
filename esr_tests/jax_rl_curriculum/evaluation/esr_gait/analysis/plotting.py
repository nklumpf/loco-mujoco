"""Matplotlib helpers shared by evaluation and diagnostic scripts."""

import os
import numpy as np
import matplotlib.pyplot as plt

from esr_gait.analysis.gait import get_plot_dir

def plot_function(steps_, curves, title, ylabel, filename, prosthesis_subtype_,
                   esr_model_type_=None, run_timestamp_=None, hlines=None, fill=None):
    """
    Plots curves, optional hlines and fill, applies styling, saves PNG, and shows the figure.
    curves: list of (y_values, label)
    hlines: list of (y, linestyle, label), optional
    fill: (y_min, y_max), optional
    """
    plt.figure(figsize=(12, 6))
    for y, label in curves:
        plt.plot(steps_, y, linewidth=0.8, label=label)
    if hlines:
        for y, style, label in hlines:
            plt.axhline(y, linestyle=style, alpha=0.5, linewidth=1.5, label=label)
    if fill:
        y1, y2 = fill
        plt.fill_between(steps_, y1, y2, alpha=0.05)
    plt.xlabel("Evaluation step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plot_dir = get_plot_dir(prosthesis_subtype_, esr_model_type_, run_timestamp_)
    full_path = os.path.join(plot_dir, filename)
    plt.savefig(full_path, dpi=150)
    print(f"Saved {full_path}")

def plot_into_axis(ax, x_norm, mean, std, gait_lit=None, lit_vals=None, title="", unit=""):
    ax.plot(x_norm, mean, linewidth=2, label="Simulation mean")
    ax.fill_between(x_norm, mean - std, mean + std, alpha=0.2, label="Simulation +/-1 SD")
    if gait_lit is not None and lit_vals is not None:
        ax.plot(gait_lit, lit_vals, linestyle="--", linewidth=2, label="Literature")

    ax.set_title(title)
    ax.set_xlabel("Gait Cycle [%]")
    ax.set_ylabel(f"Value{f' [{unit}]' if unit else ''}")
    ax.grid(True)
    ax.legend(fontsize=8)

# Farben der Einzelruns (bewusst nicht blau/orange/grün, damit sie sich von Mittelwert, Literatur, RL goal abheben)
RUN_COLORS = ["#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#17becf"]   # rot, lila, braun, rosa, grau, cyan


def plot_aggregate_into_axis(ax, x, mean, std, run_curves=None, run_labels=None, lit_y=None, rl_goal=None,
                             title="", unit="", xlabel="Gait Cycle [%]", n_runs=None):
    """
    Like plot_into_axis, but for the mean +/- SD BETWEEN independent runs (seeds).
    x          : common x grid (gait cycle % or stance %)
    mean, std  : mean curve and between-run SD on that grid
    run_curves : optional list of the individual per-run mean curves
    run_labels : labels for run_curves (legend), e.g. ["s1", "s2", "s3"]
    lit_y      : optional literature curve already interpolated onto x (NaN outside its domain)
    rl_goal    : optional RL goal / reference trajectory curve on x
    """
    n_txt = f", n={n_runs} runs" if n_runs else ""
    ax.plot(x, mean, color="C0", linewidth=2, zorder=3, label=f"Simulation mean{n_txt}")
    ax.fill_between(x, mean - std, mean + std, color="C0", alpha=0.2, label="Simulation +/-1 SD (between runs)")

    for i, curve in enumerate(run_curves or []):
        label = run_labels[i] if run_labels else f"Run {i + 1}"
        ax.plot(x, curve, color=RUN_COLORS[i % len(RUN_COLORS)], linewidth=1.0, alpha=0.9, zorder=2, label=label)

    if lit_y is not None:
        ax.plot(x, lit_y, linestyle="--", linewidth=2, color="C1", label="Literature")
    if rl_goal is not None:
        ax.plot(x, rl_goal, linestyle=":", linewidth=2, color="green", label="RL goal (ref traj)")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"Value{f' [{unit}]' if unit else ''}")
    ax.grid(True)
    ax.legend(fontsize=7)