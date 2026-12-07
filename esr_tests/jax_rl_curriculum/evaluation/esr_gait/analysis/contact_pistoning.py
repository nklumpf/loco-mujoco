"""
Contact-time and pylon/socket pistoning/slack analysis.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from esr_gait.analysis.config import BODY_MASS_KG, SOCKET_SIGNALS, LIMIT_TOLERANCE, COLOR_INTACT, COLOR_PROSTHESIS
from esr_gait.analysis.ground_contact import (
    smooth_grf,
    compute_grf_threshold,
    detect_contact_hysteresis,
    detect_events,
    trim_cycles)
from esr_gait.analysis.symmetry import symmetry_index

def _time_vector(df, dt=None):
    """
    Time vector in seconds (sim_time if available, else dt), otherwise sample index.
    """
    if "sim_time" in df.columns:
        return df["sim_time"].to_numpy(float), "s"
    if dt is not None:
        return np.arange(len(df)) * dt, "s"
    return np.arange(len(df), dtype=float), "samples"


def _contact_events(df, side, body_mass_kg):
    """
    Contact mask and heel-strike / toe-off indices for one side (same processing as symmetry_analysis).
    """
    grf = smooth_grf(df[f"grf_{side}"].to_numpy(float))
    thr = compute_grf_threshold(body_mass_kg)
    contact = detect_contact_hysteresis(grf, thr, thr * 0.5)
    hs, to = detect_events(contact)
    return contact, hs, to


def _stance_intervals(t, hs, to):
    """
    List of (start_time, duration) for every heel strike that is followed by a toe-off.
    """
    intervals = []
    for h in hs:
        later = to[to > h]
        if len(later) == 0:
            continue
        intervals.append((t[h], t[later[0]] - t[h]))
    return intervals


def _find_col(df, name):
    """
    Exact column match, otherwise the first column that contains the name (case-insensitive).
    """
    if name in df.columns:
        return name
    matches = [c for c in df.columns if name.lower() in c.lower()]
    return matches[0] if matches else None


def _normalize_cycles(signal, hs, n_points=101):
    """
    Time-normalize each cycle between consecutive heel strikes to n_points (0-100 %).
    Returns array (n_cycles, n_points).
    """
    cycles = []
    x_new = np.linspace(0.0, 1.0, n_points)
    for a, b in zip(hs[:-1], hs[1:]):
        seg = signal[a:b + 1]
        x_old = np.linspace(0.0, 1.0, len(seg))
        cycles.append(np.interp(x_new, x_old, seg))
    return np.array(cycles)

# ============================================================
# 1) Contact times intact vs. prosthesis
def compute_contact_times(df, body_mass_kg=BODY_MASS_KG, dt=None, prosthesis_side="right"):
    """
    Stance (contact) time per step for the intact and the prosthetic side.
    Uses the same trimming as the symmetry analysis (first two and last heel strike removed).
    Returns (DataFrame with columns side / contact_time, time unit, intervals for the gait diagram).
    """
    t, unit = _time_vector(df, dt)
    intact_side = "left" if prosthesis_side == "right" else "right"

    rows = []
    diagram = {}
    for name, side in (("Intact", intact_side), ("Prosthesis", prosthesis_side)):
        _, hs, to = _contact_events(df, side, body_mass_kg)
        diagram[name] = _stance_intervals(t, hs, to)          # all contacts for the diagram
        hs_trim, _ = trim_cycles(hs, to)                       # trimmed for statistics
        for _, dur in _stance_intervals(t, hs_trim, to):
            rows.append({"side": name, "contact_time": dur})

    return pd.DataFrame(rows), unit, diagram


def plot_contact_times(df, body_mass_kg=BODY_MASS_KG, dt=None, prosthesis_side="right",
                       save_path=None):
    """
    Left: gait diagram (contact bars) of both sides. Right: box plot of the contact times per step.
    Prints mean / SD per side and the symmetry index of the mean contact times.
    """
    times_df, unit, diagram = compute_contact_times(df, body_mass_kg, dt, prosthesis_side)
    colors = {"Intact": COLOR_INTACT, "Prosthesis": COLOR_PROSTHESIS}

    d_int = times_df.loc[times_df["side"] == "Intact", "contact_time"].to_numpy()
    d_pro = times_df.loc[times_df["side"] == "Prosthesis", "contact_time"].to_numpy()

    fig, (ax_g, ax_b) = plt.subplots(
        1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})

    # gait diagram
    for row, name in enumerate(("Prosthesis", "Intact")):
        ax_g.broken_barh(diagram[name], (row - 0.35, 0.7), facecolors=colors[name], alpha=0.85)
    ax_g.set_yticks([0, 1])
    ax_g.set_yticklabels(["Prosthesis", "Intact"])
    ax_g.set_xlabel(f"Time [{unit}]")
    ax_g.set_title("Foot contact (gait diagram)")
    ax_g.grid(True, axis="x", alpha=0.3)

    # box plot with individual steps
    bp = ax_b.boxplot([d_int, d_pro], widths=0.5, patch_artist=True, showmeans=True,
                      medianprops=dict(color="black"))
    for patch, name in zip(bp["boxes"], ("Intact", "Prosthesis")):
        patch.set_facecolor(colors[name])
        patch.set_alpha(0.6)
    for i, d in enumerate((d_int, d_pro), start=1):
        ax_b.scatter(np.full(len(d), i) + np.linspace(-0.08, 0.08, len(d)), d,
                     color="black", s=14, zorder=3)
    ax_b.set_xticklabels(["Intact", "Prosthesis"])
    ax_b.set_ylabel(f"Contact time [{unit}]")
    ax_b.set_title("Contact time per step")
    ax_b.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    si = symmetry_index(np.mean(d_int), np.mean(d_pro))
    print("\nContact times (stance duration per step)")
    print(f"  Intact:     {np.mean(d_int):.3f} +- {np.std(d_int):.3f} {unit}  (n={len(d_int)})")
    print(f"  Prosthesis: {np.mean(d_pro):.3f} +- {np.std(d_pro):.3f} {unit}  (n={len(d_pro)})")
    print(f"  Symmetry index of mean contact time: {si:.2f} %")

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
    return times_df


# ============================================================
# # 2) Socket joint (pistoning / slack)
# def plot_socket_joint(df, body_mass_kg=BODY_MASS_KG, prosthesis_side="right",
#                       signals=None, show_limits=True, save_path=None):
#     """
#     Socket joint over the gait cycle (0-100 %, heel strike of the prosthetic side):
#     translation x/y/z (top row) and orientation (bottom row).
#     Thin grey lines = single cycles, line = mean, band = +-1 SD,
#     dashed red = joint range limits (slack), dotted grey = mean toe-off.

#     Returns DataFrame with mean/SD per gait-cycle point (e.g. for pgfplots CSV export).
#     """
#     signals = signals or SOCKET_SIGNALS

#     _, hs, to = _contact_events(df, prosthesis_side, body_mass_kg)
#     hs_trim, _ = trim_cycles(hs, to)

#     # mean toe-off position in the gait cycle
#     to_pct = []
#     for a, b in zip(hs_trim[:-1], hs_trim[1:]):
#         later = to[(to > a) & (to < b)]
#         if len(later):
#             to_pct.append(100.0 * (later[0] - a) / (b - a))
#     mean_to = float(np.mean(to_pct)) if to_pct else None

#     phase = np.linspace(0, 100, 101)
#     out = {"phase": phase}
#     summary = []

#     fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)

#     for ax, (label, col_name, scale, unit, (lo, hi)) in zip(axes.ravel(), signals):
#         col = _find_col(df, col_name)
#         if col is None:
#             ax.set_title(f"{label}: column '{col_name}' not found")
#             socket_cols = [c for c in df.columns if "socket" in c.lower()]
#             print(f"WARNING: '{col_name}' not found. Columns containing 'socket': {socket_cols}")
#             continue

#         sig = df[col].to_numpy(float) * scale
#         cycles = _normalize_cycles(sig, hs_trim)
#         mean, std = cycles.mean(axis=0), cycles.std(axis=0)

#         for c in cycles:
#             ax.plot(phase, c, color="grey", alpha=0.3, linewidth=0.8)
#         ax.plot(phase, mean, color=COLOR_PROSTHESIS, linewidth=2.2, label="mean")
#         ax.fill_between(phase, mean - std, mean + std, color=COLOR_PROSTHESIS, alpha=0.25)

#         if show_limits:
#             for lim in (lo * scale, hi * scale):
#                 ax.axhline(lim, color="red", linestyle="--", linewidth=1)
#         if mean_to is not None:
#             ax.axvline(mean_to, color="grey", linestyle=":", linewidth=1)

#         ax.set_title(label)
#         ax.set_ylabel(f"[{unit}]")
#         ax.grid(True, alpha=0.3)

#         # statistics over all analysed samples
#         seg = sig[hs_trim[0]:hs_trim[-1] + 1]
#         rng = (hi - lo) * scale
#         tol = LIMIT_TOLERANCE * rng
#         at_limit = np.mean((seg <= lo * scale + tol) | (seg >= hi * scale - tol)) * 100.0
#         summary.append({
#             "Signal": label, "Column": col, "Unit": unit,
#             "Min": seg.min(), "Max": seg.max(), "Peak-to-peak": seg.max() - seg.min(),
#             "Mean": seg.mean(), "Joint range": rng, "Time at limit [%]": at_limit})

#         out[f"{col}_mean"] = mean
#         out[f"{col}_std"] = std

#     for ax in axes[1]:
#         ax.set_xlabel("Gait cycle [%]")
#     fig.suptitle("Socket joint over the gait cycle (prosthetic side)", y=1.0)
#     plt.tight_layout()

#     if summary:
#         print("\nSocket joint statistics (all analysed samples)")
#         print(pd.DataFrame(summary).round(3).to_string(index=False))

#     if save_path:
#         fig.savefig(save_path, dpi=300, bbox_inches="tight")
#     else:
#         plt.show()
#     return pd.DataFrame(out)

"""
Contact-time and pylon/socket pistoning/slack analysis.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from esr_gait.analysis.config import BODY_MASS_KG, SOCKET_SIGNALS, LIMIT_TOLERANCE, COLOR_INTACT, COLOR_PROSTHESIS
from esr_gait.analysis.ground_contact import (
    smooth_grf,
    compute_grf_threshold,
    detect_contact_hysteresis,
    detect_events,
    trim_cycles)
from esr_gait.analysis.symmetry import symmetry_index

def _time_vector(df, dt=None):
    """
    Time vector in seconds (sim_time if available, else dt), otherwise sample index.
    """
    if "sim_time" in df.columns:
        return df["sim_time"].to_numpy(float), "s"
    if dt is not None:
        return np.arange(len(df)) * dt, "s"
    return np.arange(len(df), dtype=float), "samples"


def _contact_events(df, side, body_mass_kg):
    """
    Contact mask and heel-strike / toe-off indices for one side (same processing as symmetry_analysis).
    """
    grf = smooth_grf(df[f"grf_{side}"].to_numpy(float))
    thr = compute_grf_threshold(body_mass_kg)
    contact = detect_contact_hysteresis(grf, thr, thr * 0.5)
    hs, to = detect_events(contact)
    return contact, hs, to


def _stance_intervals(t, hs, to):
    """
    List of (start_time, duration) for every heel strike that is followed by a toe-off.
    """
    intervals = []
    for h in hs:
        later = to[to > h]
        if len(later) == 0:
            continue
        intervals.append((t[h], t[later[0]] - t[h]))
    return intervals


def _find_col(df, name):
    """
    Exact column match, otherwise the first column that contains the name (case-insensitive).
    """
    if name in df.columns:
        return name
    matches = [c for c in df.columns if name.lower() in c.lower()]
    return matches[0] if matches else None


def _normalize_cycles(signal, hs, n_points=101):
    """
    Time-normalize each cycle between consecutive heel strikes to n_points (0-100 %).
    Returns array (n_cycles, n_points).
    """
    cycles = []
    x_new = np.linspace(0.0, 1.0, n_points)
    for a, b in zip(hs[:-1], hs[1:]):
        seg = signal[a:b + 1]
        x_old = np.linspace(0.0, 1.0, len(seg))
        cycles.append(np.interp(x_new, x_old, seg))
    return np.array(cycles)

# ============================================================
# 1) Contact times intact vs. prosthesis
def compute_contact_times(df, body_mass_kg=BODY_MASS_KG, dt=None, prosthesis_side="right"):
    """
    Stance (contact) time per step for the intact and the prosthetic side.
    Uses the same trimming as the symmetry analysis (first two and last heel strike removed).
    Returns (DataFrame with columns side / contact_time, time unit, intervals for the gait diagram).
    """
    t, unit = _time_vector(df, dt)
    intact_side = "left" if prosthesis_side == "right" else "right"

    rows = []
    diagram = {}
    for name, side in (("Intact", intact_side), ("Prosthesis", prosthesis_side)):
        _, hs, to = _contact_events(df, side, body_mass_kg)
        diagram[name] = _stance_intervals(t, hs, to)          # all contacts for the diagram
        hs_trim, _ = trim_cycles(hs, to)                       # trimmed for statistics
        for _, dur in _stance_intervals(t, hs_trim, to):
            rows.append({"side": name, "contact_time": dur})

    return pd.DataFrame(rows), unit, diagram


def plot_contact_times(df, body_mass_kg=BODY_MASS_KG, dt=None, prosthesis_side="right",
                       save_path=None):
    """
    Left: gait diagram (contact bars) of both sides. Right: box plot of the contact times per step.
    Prints mean / SD per side and the symmetry index of the mean contact times.
    """
    times_df, unit, diagram = compute_contact_times(df, body_mass_kg, dt, prosthesis_side)
    colors = {"Intact": COLOR_INTACT, "Prosthesis": COLOR_PROSTHESIS}

    d_int = times_df.loc[times_df["side"] == "Intact", "contact_time"].to_numpy()
    d_pro = times_df.loc[times_df["side"] == "Prosthesis", "contact_time"].to_numpy()

    fig, (ax_g, ax_b) = plt.subplots(
        1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})

    # gait diagram
    for row, name in enumerate(("Prosthesis", "Intact")):
        ax_g.broken_barh(diagram[name], (row - 0.35, 0.7), facecolors=colors[name], alpha=0.85)
    ax_g.set_yticks([0, 1])
    ax_g.set_yticklabels(["Prosthesis", "Intact"])
    ax_g.set_xlabel(f"Time [{unit}]")
    ax_g.set_title("Foot contact (gait diagram)")
    ax_g.grid(True, axis="x", alpha=0.3)

    # box plot with individual steps
    bp = ax_b.boxplot([d_int, d_pro], widths=0.5, patch_artist=True, showmeans=True,
                      medianprops=dict(color="black"))
    for patch, name in zip(bp["boxes"], ("Intact", "Prosthesis")):
        patch.set_facecolor(colors[name])
        patch.set_alpha(0.6)
    for i, d in enumerate((d_int, d_pro), start=1):
        ax_b.scatter(np.full(len(d), i) + np.linspace(-0.08, 0.08, len(d)), d,
                     color="black", s=14, zorder=3)
    ax_b.set_xticklabels(["Intact", "Prosthesis"])
    ax_b.set_ylabel(f"Contact time [{unit}]")
    ax_b.set_title("Contact time per step")
    ax_b.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    si = symmetry_index(np.mean(d_int), np.mean(d_pro))
    print("\nContact times (stance duration per step)")
    print(f"  Intact:     {np.mean(d_int):.3f} +- {np.std(d_int):.3f} {unit}  (n={len(d_int)})")
    print(f"  Prosthesis: {np.mean(d_pro):.3f} +- {np.std(d_pro):.3f} {unit}  (n={len(d_pro)})")
    print(f"  Symmetry index of mean contact time: {si:.2f} %")

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
    return times_df


# ============================================================
# 2) Socket joint (pistoning / slack)
def plot_socket_joint(df, body_mass_kg=BODY_MASS_KG, prosthesis_side="right",
                      signals=None, show_limits=True, save_path=None, export_dir=None):
    """
    Socket joint over the gait cycle (0-100 %, heel strike of the prosthetic side):
    translation x/y/z (top row) and orientation (bottom row).
    Thin grey lines = single cycles, line = mean, band = +-1 SD,
    dashed red = joint range limits (slack), dotted grey = mean toe-off.

    Returns DataFrame with mean/SD per gait-cycle point (e.g. for pgfplots CSV export).
    If export_dir is given, additionally writes everything needed to redraw the plot in pgfplots:
        socket_joint_cycles.csv   single gait cycles (phase, <col>_c0, <col>_c1, ...)
        socket_joint_limits.csv   joint range limits in display units (red dashed lines)
        socket_joint_events.csv   mean toe-off in % of the gait cycle (dotted line)
        socket_joint_stats.csv    min / max / peak-to-peak / mean / time at limit per signal
    """
    signals = signals or SOCKET_SIGNALS

    def _csv_name(name):
        """Column name that is safe for pgfplots (letters, digits, underscore)."""
        return re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_")

    _, hs, to = _contact_events(df, prosthesis_side, body_mass_kg)
    hs_trim, _ = trim_cycles(hs, to)

    # mean toe-off position in the gait cycle
    to_pct = []
    for a, b in zip(hs_trim[:-1], hs_trim[1:]):
        later = to[(to > a) & (to < b)]
        if len(later):
            to_pct.append(100.0 * (later[0] - a) / (b - a))
    mean_to = float(np.mean(to_pct)) if to_pct else None

    phase = np.linspace(0, 100, 101)
    out = {"phase": phase}
    cycles_out = {"phase": phase}      # single gait cycles, one column per cycle and signal
    limits_rows = []                   # joint range limits in display units
    summary = []

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)

    for ax, (label, col_name, scale, unit, (lo, hi)) in zip(axes.ravel(), signals):
        col = _find_col(df, col_name)
        if col is None:
            ax.set_title(f"{label}: column '{col_name}' not found")
            socket_cols = [c for c in df.columns if "socket" in c.lower()]
            print(f"WARNING: '{col_name}' not found. Columns containing 'socket': {socket_cols}")
            continue

        sig = df[col].to_numpy(float) * scale
        cycles = _normalize_cycles(sig, hs_trim)
        mean, std = cycles.mean(axis=0), cycles.std(axis=0)

        for k, c in enumerate(cycles):
            cycles_out[f"{_csv_name(col)}_c{k}"] = c
        limits_rows.append({"signal": label, "column": _csv_name(col), "unit": unit,
                            "lower": lo * scale, "upper": hi * scale})

        for c in cycles:
            ax.plot(phase, c, color="grey", alpha=0.3, linewidth=0.8)
        ax.plot(phase, mean, color=COLOR_PROSTHESIS, linewidth=2.2, label="mean")
        ax.fill_between(phase, mean - std, mean + std, color=COLOR_PROSTHESIS, alpha=0.25)

        if show_limits:
            for lim in (lo * scale, hi * scale):
                ax.axhline(lim, color="red", linestyle="--", linewidth=1)
        if mean_to is not None:
            ax.axvline(mean_to, color="grey", linestyle=":", linewidth=1)

        ax.set_title(label)
        ax.set_ylabel(f"[{unit}]")
        ax.grid(True, alpha=0.3)

        # statistics over all analysed samples
        seg = sig[hs_trim[0]:hs_trim[-1] + 1]
        rng = (hi - lo) * scale
        tol = LIMIT_TOLERANCE * rng
        at_limit = np.mean((seg <= lo * scale + tol) | (seg >= hi * scale - tol)) * 100.0
        summary.append({
            "Signal": label, "Column": col, "Unit": unit,
            "Min": seg.min(), "Max": seg.max(), "Peak-to-peak": seg.max() - seg.min(),
            "Mean": seg.mean(), "Joint range": rng, "Time at limit [%]": at_limit})

        out[f"{col}_mean"] = mean
        out[f"{col}_std"] = std

    for ax in axes[1]:
        ax.set_xlabel("Gait cycle [%]")
    fig.suptitle("Socket joint over the gait cycle (prosthetic side)", y=1.0)
    plt.tight_layout()

    if summary:
        print("\nSocket joint statistics (all analysed samples)")
        print(pd.DataFrame(summary).round(3).to_string(index=False))

    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
        pd.DataFrame(cycles_out).to_csv(os.path.join(export_dir, "socket_joint_cycles.csv"),
                                        index=False, float_format="%.6g")
        pd.DataFrame(limits_rows).to_csv(os.path.join(export_dir, "socket_joint_limits.csv"),
                                         index=False, float_format="%.6g")
        pd.DataFrame([{"mean_toe_off_pct": mean_to}]).to_csv(
            os.path.join(export_dir, "socket_joint_events.csv"), index=False, float_format="%.6g")
        if summary:
            pd.DataFrame(summary).to_csv(os.path.join(export_dir, "socket_joint_stats.csv"),
                                         index=False, float_format="%.6g")

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
    return pd.DataFrame(out)