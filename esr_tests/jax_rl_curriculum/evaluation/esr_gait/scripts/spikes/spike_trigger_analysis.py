"""
What happens systematically around the ankle-moment spikes (compared with control samples)?
    python -m esr_gait.scripts.spikes.spike_trigger_analysis --path plots/ESR/linear/<date>/<time>/esr_diagnostics.csv
Output: <run folder>/spike_analysis/trigger/
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from esr_gait.scripts.spikes.analyze_spikes import detect_spikes, residual, widen, contact_moments

LAGS = np.arange(-5, 6)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True)
    p.add_argument("--trim", type=int, default=150)
    p.add_argument("--trim_end", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--thr_mad", type=float, default=6.0)
    p.add_argument("--thr_nm", type=float, default=None)
    p.add_argument("--ph_lo", type=float, default=40.0, help="stance phase window start [%]")
    p.add_argument("--ph_hi", type=float, default=80.0, help="stance phase window end [%]")
    return p.parse_args()


def stance_phase(df, thr_n=50.0, min_len=5):
    g = df.grf_right.values > thr_n
    d = np.diff(np.r_[0, g.astype(int), 0])
    ph = np.full(len(g), np.nan)
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if b - a >= min_len:
            ph[a:b] = (np.arange(a, b) - a) / (b - a) * 100
    return ph


def forces(df):
    """Forefoot contact force in the world frame (z up): shear along the foot, lateral, vertical."""
    F = df[[f"cfrc_fore_{i}" for i in (3, 4, 5)]].values
    a = df[["hinge_axis_x", "hinge_axis_y", "hinge_axis_z"]].values.mean(axis=0)
    a = a / np.linalg.norm(a)
    f = np.cross([0.0, 0.0, 1.0], a)
    f = f / np.linalg.norm(f)                       # horizontal direction perpendicular to the hinge axis
    return F @ f, F @ a, F[:, 2]


def cluster_peaks(idx, res, gap=2):
    """One event per burst of neighbouring spike samples (the sample with the largest residual)."""
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= gap:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return np.array([g[int(np.argmax(np.abs(res[g])))] for g in groups])


def jump_stats(x, idx):
    """Mean |sample-to-sample jump| at lags -5..+5 around idx, with standard error."""
    j = np.abs(np.diff(x, prepend=x[0]))
    vals = np.array([j[idx + L] for L in LAGS])
    return vals.mean(axis=1), vals.std(axis=1, ddof=1) / np.sqrt(vals.shape[1])


def main():
    a = parse_args()
    df = pd.read_csv(a.path)
    df = df.iloc[a.trim: len(df) - a.trim_end].reset_index(drop=True)
    n, m = len(df), int(LAGS.max())
    ph = stance_phase(df)
    win = (ph >= a.ph_lo) & (ph <= a.ph_hi)

    M = contact_moments(df)["hinge"]
    F_f, F_lat, Fz = forces(df)
    sig = {"toe contact points": df.ncon_toe.values.astype(float),
           "Fz forefoot [N]": Fz,
           "shear force along the foot [N]": F_f,
           "lateral force [N]": F_lat,
           "contact moment about hinge [Nm]": M,
           "qacc hinge [rad/s^2]": df.qacc_hinge.values,
           "theta_dot [rad/s]": df.theta_dot.values}

    sp, res, thr = detect_spikes(df.hinge_moment_sensor.values, a.k, a.thr_mad, a.thr_nm)
    sp = sp[win[sp]]
    if len(sp) < 3:
        raise SystemExit("Too few spikes in the stance window.")
    ev = cluster_peaks(sp, res)
    ev = ev[(ev >= m) & (ev < n - m)]
    is_sp = np.zeros(n, dtype=bool)
    is_sp[sp] = True
    ctrl = np.where(win & ~widen(is_sp, 3))[0]
    ctrl = ctrl[(ctrl >= m) & (ctrl < n - m)]
    print(f"{len(sp)} spike samples in stance {a.ph_lo:.0f}-{a.ph_hi:.0f} % -> {len(ev)} events "
          f"(bursts); {len(ctrl)} control samples (threshold {thr:.1f} Nm)")

    # 1) spike-triggered |jump| vs control
    L0 = int(np.where(LAGS == 0)[0][0])
    rows, curves = [], {}
    for name, x in sig.items():
        me, se = jump_stats(x, ev)
        mc, _ = jump_stats(x, ctrl)
        curves[name] = (me, se, mc)
        ratio = np.where(mc > 0, me / np.where(mc > 0, mc, 1.0), np.nan)
        rows.append({"signal": name, "|jump| at spike": me[L0], "|jump| control": mc[L0],
                     "ratio lag -1": ratio[L0 - 1], "ratio lag 0": ratio[L0], "ratio lag +1": ratio[L0 + 1]})
    table = pd.DataFrame(rows)
    print("\n[A] Mean |sample-to-sample jump| at the spike vs control samples (ratio >> 1 = systematic)")
    print(table.round(2).to_string(index=False))
    chg = np.abs(np.diff(sig["toe contact points"], prepend=sig["toe contact points"][0])) > 0
    print(f"\n    toe contact count changes at the spike sample: {chg[ev].mean() * 100:.0f} % of the events "
          f"vs {chg[ctrl].mean() * 100:.0f} % of the control samples")

    # 2) do force jumps explain the moment jumps? dM = c_f*dF_shear + c_z*dFz + c_l*dF_lateral
    y = residual(M, a.k)[win]
    X = np.column_stack([residual(F_f, a.k)[win], residual(Fz, a.k)[win], residual(F_lat, a.k)[win]])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - np.sum((y - X @ c) ** 2) / np.sum((y - y.mean()) ** 2)
    h = float(df.hinge_anchor_z.median())
    print(f"\n[B] Regression of the contact-moment residual on the force residuals (stance window): R2 = {r2:.2f}")
    for nm, ci, xi in zip(("shear force", "Fz", "lateral force"), c, X.T):
        print(f"    {nm:13s} coefficient {ci:+.3f} m | mean |contribution| {np.mean(np.abs(ci * xi)):.2f} Nm")
    print(f"    mean |moment residual| = {np.mean(np.abs(y)):.2f} Nm | hinge height above z = 0: {h * 100:.1f} cm "
          f"(shear coefficient close to +-this height = friction effect)")

    # 3) largest events
    top = ev[np.argsort(-np.abs(res[ev]))][:8]
    fmt = lambda x, s: "/".join(f"{x[s + d]:.0f}" for d in (-1, 0, 1))
    ev_rows = [{"step": int(df.step[s]), "moment residual [Nm]": res[s],
                "toe contacts (-1/0/+1)": fmt(sig["toe contact points"], s),
                "shear force [N]": fmt(F_f, s), "Fz fore [N]": fmt(Fz, s), 
                "contact moment [Nm]": fmt(M, s),
                "qfrc_constraint [Nm]": fmt(df.qfrc_constraint.values, s)}
               for s in top]
    print("\n[C] Largest events (values at the sample before / at / after the spike)")
    print(pd.DataFrame(ev_rows).round(1).to_string(index=False))

    # [D] toe contact count transitions in the stance window
    ncon = df.ncon_toe.values.astype(int)
    prev = np.r_[ncon[0], ncon[:-1]]
    dM = np.abs(np.diff(M, prepend=M[0]))
    lever = np.where(Fz > 100, M / np.maximum(Fz, 100.0) * 100.0, np.nan)          # cm
    tr = pd.DataFrame({"from": prev[win], "to": ncon[win], "dM": dM[win], "spike": is_sp[win], "lever": lever[win]})
    print("\n[D] Toe contact count transitions in the stance window")
    print(tr.groupby(["from", "to"]).agg(n=("spike", "size"), spike_rate=("spike", "mean"),
                                         mean_dM_Nm=("dM", "mean"), median_lever_cm=("lever", "median")).round(2).to_string())
    print("\n    effective lever arm by number of toe contact points (cm)")
    print(tr.groupby("to")["lever"].describe(percentiles=[.1, .5, .9]).round(1)[["count", "10%", "50%", "90%"]].to_string())

    out = os.path.join(os.path.dirname(a.path), "spike_analysis", "trigger")
    os.makedirs(out, exist_ok=True)
    table.to_csv(os.path.join(out, "trigger_table.csv"), index=False)
    fig, ax = plt.subplots(len(sig), 1, figsize=(9, 2.2 * len(sig)), sharex=True)
    for axis, (name, (me, se, mc)) in zip(ax, curves.items()):
        axis.plot(LAGS, mc, "k--", label="control samples")
        axis.errorbar(LAGS, me, yerr=se, color="C3", marker="o", ms=3, label="spike events (mean +- SE)")
        axis.axvline(0, color="gray", lw=.6)
        axis.set_ylabel(f"|jump|\n{name}", fontsize=7)
        axis.grid(True)
    ax[0].legend(fontsize=7)
    ax[-1].set_xlabel("lag relative to the spike sample [control steps of 10 ms]")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "spike_triggered_jumps.png"), dpi=150)
    plt.close(fig)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()