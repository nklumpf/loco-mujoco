"""
Do the right ankle-moment spikes also appear in knee/hip moments of the prosthesis side - and in the joint angles?
    python -m esr_gait.scripts.spikes.check_spike_propagation --path plots/ESR/linear/<date>/<time>/raw_joint_data.csv --trim_end 10
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from esr_gait.scripts.spikes.analyze_spikes import detect_spikes, widen

MOMENTS = [("ankle right (target)", "ankle_right_moment"), ("knee right", "knee_right_moment"),
           ("hip right", "hip_right_moment"), ("ankle left (control)", "ankle_left_moment"),
           ("knee left (control)", "knee_left_moment"), ("hip left (control)", "hip_left_moment")]
ANGLES = [("ankle right", "ankle_right_angle_deg"), ("knee right", "knee_right_angle_deg"),
          ("hip right", "hip_right_angle_deg"), ("ankle left (control)", "ankle_left_angle_deg"),
          ("knee left (control)", "knee_left_angle_deg"), ("hip left (control)", "hip_left_angle_deg")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True, help="raw_joint_data.csv")
    p.add_argument("--trim", type=int, default=150)
    p.add_argument("--trim_end", type=int, default=0)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--w", type=int, default=1, help="samples around an event that count as coincident")
    p.add_argument("--thr_mad", type=float, default=6.0)
    p.add_argument("--thr_nm", type=float, default=None, help="absolute threshold for the ankle spikes [Nm]")
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--stop", type=int, default=None)
    return p.parse_args()


def event_mask(idx, n, w):
    m = np.zeros(n, dtype=bool)
    m[idx] = True
    return widen(m, w)


def row(name, idx, thr, unit, n, w, sp, stance):
    m = event_mask(idx, n, w)
    coinc, base = m[sp].mean() * 100, m[stance].mean() * 100
    return {"signal": name, "events in stance": int(stance[idx].sum()), "threshold": f"{thr:.2g} {unit}",
            "coincide with ankle spikes [%]": coinc, "chance level in stance [%]": base,
            "lift": coinc / base if base > 0 else np.nan}


def main():
    a = parse_args()
    df = pd.read_csv(a.path)
    df = df.iloc[a.trim: len(df) - a.trim_end].reset_index(drop=True)
    n, t = len(df), df.step.values
    stance = df.grf_right.values > 50.0

    sp, _, thr = detect_spikes(df["ankle_right_moment"].values, a.k, a.thr_mad, a.thr_nm)
    sp = sp[stance[sp]]
    print(f"{len(sp)} spikes of ankle_right_moment in the right stance phase (threshold {thr:.1f} Nm)\n")

    rows = []
    for label, col in MOMENTS:
        idx, _, th = detect_spikes(df[col].values, a.k, a.thr_mad)
        rows.append(row(f"moment spikes: {label}", idx, th, "Nm", n, a.w, sp, stance))
    for label, col in ANGLES:
        idx, _, th = detect_spikes(np.gradient(df[col].values), a.k, a.thr_mad)       # kinks = outliers of the velocity
        rows.append(row(f"angle kinks:   {label}", idx, th, "deg/step", n, a.w, sp, stance))
    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))
    out = os.path.join(os.path.dirname(a.path), "spike_analysis")
    os.makedirs(out, exist_ok=True)
    table.to_csv(os.path.join(out, "spike_propagation.csv"), index=False)

    sel = np.where((t >= (a.start if a.start is not None else t[0])) & (t <= (a.stop if a.stop is not None else t[-1])))[0]
    sp_in = np.intersect1d(sp, sel)
    fig, ax = plt.subplots(6, 1, figsize=(14, 16), sharex=True)
    for i, (label, col) in enumerate(MOMENTS[:3]):
        ax[i].plot(t[sel], df[col].values[sel], lw=.8)
        ax[i].set_ylabel(f"{label}\nmoment [Nm]")
    for j, (label, col) in enumerate(ANGLES[:3]):
        ax[3 + j].plot(t[sel], df[col].values[sel], lw=.8)
        ax[3 + j].set_ylabel(f"{label}\nangle [deg]")
    ax[-1].set_xlabel("step")
    for axis in ax:
        axis.grid(True)
        for s in sp_in:
            axis.axvline(t[s], color="r", alpha=.15, lw=.8)       # spikes of the ankle moment
    plt.tight_layout()
    plt.savefig(os.path.join(out, "spike_propagation.png"), dpi=150)
    plt.close(fig)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()