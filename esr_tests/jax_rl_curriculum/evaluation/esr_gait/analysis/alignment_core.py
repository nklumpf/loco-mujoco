"""
Alignment analysis (Kobayashi et al. 2014, Clin. Biomech. 29, 47-56): socket reaction moment over % stance of the
prosthetic (right) foot, one curve per alignment condition, four panels.

    panel       alignment change         offset in eval_esr.py   moment component of the pylon sensor
    sag_angle   sagittal angle            --socket_ori  Z        z
    sag_trans   sagittal translation      --socket_pos  X        z
    cor_angle   coronal angle             --socket_ori  X        x
    cor_trans   coronal translation       --socket_pos  Z        x

Contents
    - constants (panels, offset grid)                       -> single runs and sweep
    - find_runs / load_runs / plausibility_report           -> one evaluation series (one seed)
    - panel_conditions / curve_table / points_table         -> tables of one series
    - read_run_list / resolve_data_dir / aggregate_*        -> mean +- SD over several series (seeds)
    - draw_panel                                            -> plotting of one panel
"""

import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

# ADJUST if the names in the refactored package differ:
from esr_gait.analysis.config import BODY_MASS_KG
from esr_gait.analysis.gait import extract_stance_normalized_cycles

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

# Offset grid of the sweep: 1 nominal + 4 axes x 6 offsets = 25 conditions
ALIGNMENT_POS_MM = (5, 10, 15)
ALIGNMENT_ANGLE_DEG = (2, 4, 6)

NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
FOLDER_PATTERN = re.compile(
    rf"_pos(?P<px>{NUM})_(?P<pz>{NUM})_ori(?P<ox>{NUM})_(?P<oy>{NUM})_(?P<oz>{NUM})$")


#-------------------------------------------------------------------------------------------------------
# helpers

def alignment_grid():
    """
    The 25 offset sets (dicts with OFFSET_KEYS, metres / radians) of the paper sweep, nominal first.
    """
    zero = {k: 0.0 for k in OFFSET_KEYS}
    grid = [dict(zero)]
    for key, steps in (("px", ALIGNMENT_POS_MM), ("pz", ALIGNMENT_POS_MM),
                       ("ox", ALIGNMENT_ANGLE_DEG), ("oz", ALIGNMENT_ANGLE_DEG)):
        for step in steps:
            for sign in (-1, 1):
                g = dict(zero)
                g[key] = sign * (step / 1000.0 if key.startswith("p") else float(np.radians(step)))
                grid.append(g)
    return grid


def condition_label(value, kind):
    """
    ('aligned', 0) for zero offset, otherwise ('p6', +6) / ('m6', -6): degrees for angles, mm for translations.
    """
    if abs(value) < 1e-12:
        return "aligned", 0
    amount = int(round(abs(np.degrees(value)))) if kind == "angle" else int(round(abs(value) * 1000))
    sign = 1 if value > 0 else -1
    return f"{'p' if sign > 0 else 'm'}{amount}", sign * amount


def condition_value(label):
    """
    'aligned' -> 0, 'm6' -> -6, 'p10' -> +10 (sorting and colours).
    """
    if label == "aligned":
        return 0
    match = re.fullmatch(r"([mp])(\d+)", label)
    return (-1 if match.group(1) == "m" else 1) * int(match.group(2))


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
    """
    Zero-phase Butterworth low-pass; fs = 101 because every stance phase has 101 samples.
    """
    b, a = butter(order, cutoff_hz / (0.5 * fs), btype="low")
    return filtfilt(b, a, signal)


def is_zero(offsets):
    return all(abs(v) < 1e-12 for v in offsets.values())


# one evaluation series (one seed)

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
        if is_zero(offsets):
            continue          # nominal already added
        runs.append((offsets, raw))
    return runs


def load_runs(base, time, body_mass=BODY_MASS_KG, trim=150):
    """
    Stance-normalised moment curves [Nm/kg] of all runs: list of {"off", "curves": {comp: (n_stance, 101)}, "raw"}.
    trim = samples dropped at the start (reset transient).
    """
    runs = find_runs(base, time)
    if not runs:
        raise SystemExit("No runs found; check --base and --time.")
    print(f"{len(runs)} runs found")

    data = []
    for offsets, raw in runs:
        df = pd.read_csv(raw)
        if len(df) > trim:
            df = df.iloc[trim:].reset_index(drop=True)
        grf = df["grf_right"].to_numpy(float)
        curves = {}
        for comp, candidates in COMPONENT_COLUMNS.items():
            col = next((c for c in candidates if c in df.columns), None)
            if col is None or df[col].isna().all():
                continue
            curves[comp] = extract_stance_normalized_cycles(df[col].to_numpy(float), grf) / body_mass
        data.append({"off": offsets, "curves": curves, "raw": raw})
        n_stance = {c: v.shape[0] for c, v in curves.items()}
        print(f"  {os.path.basename(os.path.dirname(raw)):45s} stance phases per component: {n_stance}")
    return data


def plausibility_report(data):
    """
    Prints which sensor component reacts to which alignment change (check of the sign/axis convention).
    """
    nominal = next((d for d in data if is_zero(d["off"])), None)
    if nominal is None:
        return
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


def panel_conditions(data, cfg, sign, lp_hz=0.0):
    """
    Conditions of one panel, sorted by offset: list of (value, label, curves (n_stance, 101) * sign).
    Only runs that change the panel's axis alone are used; lp_hz > 0 filters every stance phase.
    """
    others = [k for k in OFFSET_KEYS if k != cfg["axis"]]
    conds = []
    for d in data:
        if any(abs(d["off"][k]) > 1e-12 for k in others):
            continue
        curves = d["curves"].get(cfg["comp"])
        if curves is None or len(curves) == 0:
            continue
        label, value = condition_label(d["off"][cfg["axis"]], cfg["kind"])
        if lp_hz > 0:
            curves = np.array([lowpass(c, lp_hz) for c in curves])
        conds.append((value, label, curves * sign))
    conds.sort(key=lambda c: c[0])
    return conds


def curve_table(conds):
    """
    stance_pct, one mean column per condition and <condition>_sd (SD over the stance phases).
    """
    table = {"stance_pct": np.linspace(0, 100, N_POINTS)}
    for _, label, curves in conds:
        table[label] = curves.mean(axis=0)
    for _, label, curves in conds:
        table[f"{label}_sd"] = curves.std(axis=0, ddof=1) if len(curves) > 1 else np.full(N_POINTS, np.nan)
    return pd.DataFrame(table)


def points_table(conds, cfg):
    """
    One row per condition with the inset values of the paper (mean and SD over the stance phases).
    """
    rows = []
    for value, label, curves in conds:
        row = {"offset": value, "label": label, "n_stance_phases": len(curves)}
        for p in cfg["points"]:
            per_cycle = metric_per_cycle(curves, p)
            row[f"{p}_mean"] = per_cycle.mean()
            row[f"{p}_sd"] = sd(per_cycle)
        rows.append(row)
    return pd.DataFrame(rows)



# aggregation over several series (seeds)

def read_run_list(path):
    """
    Entries of a .txt file (one per line, '#' = comment).
    """
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip().strip('"').strip("'")
            if line and not line.startswith("#"):
                entries.append(os.path.normpath(os.path.expanduser(line)))
    return entries


def resolve_data_dir(entry):
    """
    Folder with the <panel>_curves.csv files that belongs to a list entry: the entry itself, its sibling
    '<entry>_alignment_plot_data' or the single '*_alignment_plot_data' folder below it.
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


def condition_columns(df):
    return [c for c in df.columns if c != "stance_pct" and not c.endswith("_sd")]


def aggregate_curves(panel, dfs, lp_hz=0.0):
    """
    dfs: per-run curve tables (curve_table output / <panel>_curves.csv). Returns (table, sorted conditions).
    Columns: stance_pct, <cond> (mean over runs), <cond>_sd (SD between runs), <cond>_sd_within (mean within-run SD).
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
    between, within = {}, {}
    for c in conds:
        stack = np.array([d[c].to_numpy(float) for d in dfs])               # (n_runs, 101)
        if lp_hz > 0:
            stack = np.array([lowpass(s, lp_hz) for s in stack])
        table[c] = stack.mean(axis=0)
        between[c] = stack.std(axis=0, ddof=1)
        sds = [d[f"{c}_sd"].to_numpy(float) for d in dfs if f"{c}_sd" in d.columns]
        within[c] = np.nanmean(sds, axis=0) if sds else np.full(len(x), np.nan)
    for c in conds:
        table[f"{c}_sd"] = between[c]
    for c in conds:
        table[f"{c}_sd_within"] = within[c]
    return pd.DataFrame(table), conds


def aggregate_points(dfs, conds):
    """
    Mean/SD over the runs of the per-run inset values: <metric>_mean, <metric>_sd (between runs),
    <metric>_sd_within (mean within-run SD), n_runs.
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


# plotting
def draw_panel(ax, title, table, conds, band_labels=(), n_runs=None, lp_hz=0.0):
    """
    Mean curves of one panel (coolwarm by offset, 'aligned' thick). band_labels: conditions that get a
    +-<cond>_sd band (e.g. ['aligned'] for the aggregation over seeds). conds = sorted condition labels.
    """
    import matplotlib.pyplot as plt
    x = table["stance_pct"].to_numpy()
    cmap = plt.get_cmap("coolwarm")
    for i, c in enumerate(conds):
        color = cmap(i / (len(conds) - 1))
        mean = table[c].to_numpy()
        if c in band_labels:
            s = table[f"{c}_sd"].to_numpy()
            ax.fill_between(x, mean - s, mean + s, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2.2 if c == "aligned" else 1.2, label=c)
    extra = []
    if n_runs:
        extra.append(f"n = {n_runs}")
    if lp_hz > 0:
        extra.append(f"{lp_hz:g} Hz LP")
    ax.set_title(title + (f" ({', '.join(extra)})" if extra else ""))
    ax.set_xlabel("Stance [%]")
    ax.set_ylabel("Socket reaction moment [Nm/kg]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)