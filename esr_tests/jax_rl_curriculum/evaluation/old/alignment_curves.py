"""
Data for paper-style alignment plots (Kobayashi et al. 2014, Clin. Biomech. 29, 47-56):
normalised socket reaction moment [Nm/kg] over % stance of the prosthetic (right) foot, one curve per alignment
condition, four panels (one CSV pair per panel):

    panel       alignment change         offset in eval_esr.py   moment component of the pylon sensor
    sag_angle   sagittal angle            --socket_ori  Z        z  (esr_pylon_moment / esr_pylon_moment_z)
    sag_trans   sagittal translation      --socket_pos  X        z
    cor_angle   coronal angle             --socket_ori  X        x  (esr_pylon_moment_x, needs the new logging)
    cor_trans   coronal translation       --socket_pos  Z        x

Output per panel (in --out_dir):
    <panel>_curves.csv   stance_pct, one mean column per condition (aligned, m2, m4, m6, p2, ... / m5, m10, ...),
                         plus <condition>_sd columns (SD over the stance phases of that run)
    <panel>_points.csv   one row per condition with the values for the small inset plots of the paper
                         (min, max or the moment at a fixed % stance: mean and SD over the stance phases)
    alignment_overview.png   quick preview of the four panels

Condition names: 'm' / 'p' = negative / positive offset of the eval_esr.py argument, number = degrees or mm.
Which sign means flexion/extension, anterior/posterior, abduction/adduction, medial/lateral has to be decided
from the model convention (see the plausibility printout and compare the shapes with the paper).

Usage:
    python alignment_curves.py --base plots/ESR/linear/2026-10-27 --time 07-14-55
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from main_eval import extract_stance_normalized_cycles
from analysis_core import BODY_MASS_KG
from symmetry import smooth_grf, detect_contact, detect_events, GRF_THRESHOLD
from symmetry import trim_cycles as trim_grf_events

N_POINTS = 101
OFFSET_KEYS = ["px", "pz", "ox", "oy", "oz"]

# columns of raw_joint_data.csv for each sensor component (first existing one is used)
COMPONENT_COLUMNS = {
    "x": ["esr_pylon_moment_x"],
    "y": ["esr_pylon_moment_y"],
    "z": ["esr_pylon_moment_z"]}

PANELS = {
    "sag_angle": {"axis": "oz", "kind": "angle", "comp": "z", "points": ["min", "at45", "max"],
                  "title": "Sagittal angle (socket_ori Z)"},
    "sag_trans": {"axis": "px", "kind": "trans", "comp": "z", "points": ["min", "at45", "max"],
                  "title": "Sagittal translation (socket_pos X)"},
    "cor_angle": {"axis": "ox", "kind": "angle", "comp": "x", "points": ["at30", "at75"],
                  "title": "Coronal angle (socket_ori X)"},
    "cor_trans": {"axis": "pz", "kind": "trans", "comp": "x", "points": ["at50", "at75"],
                  "title": "Coronal translation (socket_pos Z)"}}

NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
FOLDER_PATTERN = re.compile(
    rf"_pos(?P<px>{NUM})_(?P<pz>{NUM})_ori(?P<ox>{NUM})_(?P<oy>{NUM})_(?P<oz>{NUM})$")


def find_runs(base, time):
    """
    All evaluation folders '<time>_pos<x>_<z>_ori<x>_<y>_<z>' plus the nominal run.
    The nominal run is the plain '<time>' folder (eval_esr.py adds no tag when all offsets are zero).
    Returns a list of (offsets dict, path to raw_joint_data.csv).
    """
    runs = []
    zero = {k: 0.0 for k in OFFSET_KEYS}

    for nominal in (os.path.join(base, time, "raw_joint_data.csv"),
                    os.path.join(base, f"{time}_pos0_0_ori0_0_0", "raw_joint_data.csv")):
        if os.path.isfile(nominal):
            runs.append((dict(zero), nominal))
            break
    else:
        print("WARNING: no nominal run found (no offsets).")

    for folder in sorted(glob.glob(os.path.join(base, f"{time}_pos*_ori*"))):
        match = FOLDER_PATTERN.search(os.path.basename(folder))
        raw = os.path.join(folder, "raw_joint_data.csv")
        if match is None or not os.path.isfile(raw):
            continue
        offsets = {k: float(v) for k, v in match.groupdict().items()}
        if all(abs(v) < 1e-12 for v in offsets.values()):
            continue          # nominal already added
        runs.append((offsets, raw))
    return runs


def condition_label(value, kind):
    """
    ('aligned', 0) for zero offset, otherwise ('p6', +6) / ('m6', -6): degrees for angles, mm for translations.
    """
    if abs(value) < 1e-12:
        return "aligned", 0
    amount = int(round(abs(np.degrees(value)))) if kind == "angle" else int(round(abs(value) * 1000))
    sign = 1 if value > 0 else -1
    return f"{'p' if sign > 0 else 'm'}{amount}", sign * amount


def metric_per_cycle(curves, name):
    """
    'min', 'max' or 'atNN' (value at NN % stance) for every stance phase.
    """
    if name == "min":
        return curves.min(axis=1)
    if name == "max":
        return curves.max(axis=1)
    return curves[:, int(re.fullmatch(r"at(\d+)", name).group(1))]


def sd(values):
    """
    Sample standard deviation, NaN for a single value.
    """
    return values.std(ddof=1) if len(values) > 1 else np.nan


def lowpass(signal, cutoff_hz, fs=101.0, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff_hz / nyq, btype="low")
    return filtfilt(b, a, signal)


def main():
    parser = argparse.ArgumentParser(description="Alignment curves (paper style) from many eval runs")
    parser.add_argument("--base", required=True, help="Folder with the runs, e.g. plots/ESR/linear/2026-10-27")
    parser.add_argument("--time", required=True, help="Time part of the run folders, e.g. 07-14-55")
    parser.add_argument("--out_dir", default=None, help="Output folder (default: <base>/<time>_alignment_plot_data)")
    parser.add_argument("--body_mass", type=float, default=BODY_MASS_KG)
    parser.add_argument("--trim", type=int, default=150, help="Samples dropped at the start (reset transient)")
    parser.add_argument("--sign_sag", type=float, default=-1.0, help="Sign of the sagittal moment (+1 or -1)")
    parser.add_argument("--sign_cor", type=float, default=1.0, help="Sign of the coronal moment (+1 or -1)")
    parser.add_argument("--lowpass", type=float, default=10.0, help="Low-pass cutoff frequency in Hz for filtered overview plot")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.base, f"{args.time}_alignment_plot_data")
    os.makedirs(out_dir, exist_ok=True)

    runs = find_runs(args.base, args.time)
    if not runs:
        raise SystemExit("No runs found; check --base and --time.")
    print(f"{len(runs)} runs found")

    data = []
    for offsets, raw in runs:
        df = pd.read_csv(raw)
        if len(df) > args.trim:
            df = df.iloc[args.trim:].reset_index(drop=True)
        grf = df["grf_right"].to_numpy(float)
        curves = {}
        for comp, candidates in COMPONENT_COLUMNS.items():
            col = next((c for c in candidates if c in df.columns), None)
            if col is None or df[col].isna().all():
                continue
            curves[comp] = extract_stance_normalized_cycles(df[col].to_numpy(float), grf) / args.body_mass    # Nm/kg
        data.append({"off": offsets, "curves": curves, "raw": raw})
        n_stance = {c: v.shape[0] for c, v in curves.items()}
        print(f"  {os.path.basename(os.path.dirname(raw)):45s} stance phases per component: {n_stance}")

    # plausibility check: which sensor component reacts to which alignment change?
    nominal = next((d for d in data if all(abs(v) < 1e-12 for v in d["off"].values())), None)
    if nominal is not None:
        print("\nPlausibility check: mean |change| of the stance-averaged moment vs. nominal [Nm/kg]")
        for key in OFFSET_KEYS:
            cands = [d for d in data if abs(d["off"][key]) > 1e-12
                     and all(abs(d["off"][k]) < 1e-12 for k in OFFSET_KEYS if k != key)]
            if not cands:
                continue
            big = max(cands, key=lambda d: abs(d["off"][key]))
            parts = []
            for comp in "xyz":
                a, b = big["curves"].get(comp), nominal["curves"].get(comp)
                if a is not None and b is not None and len(a) and len(b):
                    parts.append(f"{comp}: {np.mean(np.abs(a.mean(axis=0) - b.mean(axis=0))):.3f}")
            print(f"  offset {key} = {big['off'][key]:+.4f}:  " + "   ".join(parts))

    x = np.linspace(0, 100, N_POINTS)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (name, cfg) in zip(axes.ravel(), PANELS.items()):
        comp = cfg["comp"]
        sign = args.sign_sag if comp == "z" else args.sign_cor
        others = [k for k in OFFSET_KEYS if k != cfg["axis"]]

        conds = []
        for d in data:
            if any(abs(d["off"][k]) > 1e-12 for k in others):
                continue
            curves = d["curves"].get(comp)
            if curves is None or len(curves) == 0:
                continue
            label, value = condition_label(d["off"][cfg["axis"]], cfg["kind"])
            conds.append((value, label, curves * sign))
        if len(conds) < 2:
            print(f"\n[{name}] skipped: fewer than two conditions with component '{comp}' "
                  f"(for x the new logging in eval_esr.py is needed).")
            ax.set_title(f"{cfg['title']}: no data")
            continue
        conds.sort(key=lambda c: c[0])

        table = {"stance_pct": x}
        for _, label, curves in conds:
            table[label] = curves.mean(axis=0)
        for _, label, curves in conds:
            table[f"{label}_sd"] = curves.std(axis=0, ddof=1) if len(curves) > 1 else np.full(N_POINTS, np.nan)
        pd.DataFrame(table).to_csv(os.path.join(out_dir, f"{name}_curves.csv"),
                                   index=False, float_format="%.5g", na_rep="nan")

        rows = []
        for value, label, curves in conds:
            row = {"offset": value, "label": label, "n_stance_phases": len(curves)}
            for p in cfg["points"]:
                per_cycle = metric_per_cycle(curves, p)
                row[f"{p}_mean"] = per_cycle.mean()
                row[f"{p}_sd"] = sd(per_cycle)
            rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"{name}_points.csv"),
                                  index=False, float_format="%.5g", na_rep="nan")
        print(f"\n[{name}] {len(conds)} conditions: {[c[1] for c in conds]}")
        cmap = plt.get_cmap("coolwarm")
        for i, (_, label, curves) in enumerate(conds):
            ax.plot(x, curves.mean(axis=0), color=cmap(i / (len(conds) - 1)),
                    linewidth=2.2 if label == "aligned" else 1.2, label=label)
        ax.set_title(cfg["title"])
        ax.set_xlabel("Stance [%]")
        ax.set_ylabel("Socket reaction moment [Nm/kg]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "alignment_overview.png"), dpi=150)
    print(f"\nSaved CSVs and alignment_overview.png to: {out_dir}")


    # ---------------------------------------------------------
    # Filtered version (low-pass)

    fig_filt, axes_filt = plt.subplots(2, 2, figsize=(13, 9))

    for ax, (name, cfg) in zip(axes_filt.ravel(), PANELS.items()):
        comp = cfg["comp"]
        sign = args.sign_sag if comp == "z" else args.sign_cor
        others = [k for k in OFFSET_KEYS if k != cfg["axis"]]

        conds = []

        for d in data:
            if any(abs(d["off"][k]) > 1e-12 for k in others):
                continue

            curves = d["curves"].get(comp)
            if curves is None or len(curves) == 0:
                continue

            label, value = condition_label(d["off"][cfg["axis"]], cfg["kind"])
            curves_filtered = np.array([lowpass(c, args.lowpass) for c in curves])

            conds.append((value, label, curves_filtered * sign))

        if len(conds) < 2:
            ax.set_title(f"{cfg['title']}: no data")
            continue

        conds.sort(key=lambda c: c[0])

        cmap = plt.get_cmap("coolwarm")

        for i, (_, label, curves) in enumerate(conds):
            ax.plot(x, curves.mean(axis=0), color=cmap(i / (len(conds) - 1)), linewidth=2.2 if label == "aligned" else 1.2, label=label)
        ax.set_title(f"{cfg['title']} ({args.lowpass:g} Hz LP)")
        ax.set_xlabel("Stance [%]")
        ax.set_ylabel("Socket reaction moment [Nm/kg]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    fig_filt.savefig(os.path.join(out_dir, f"alignment_overview_lp{args.lowpass:g}Hz.png"), dpi=150)
    plt.close(fig_filt)

if __name__ == "__main__":
    main()