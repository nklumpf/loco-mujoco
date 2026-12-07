"""
Where are the active toe-box contacts (along the foot, relative to the hinge) over time?
    python -m esr_gait.scripts.contact.plot_toe_contacts --path plots/ESR/linear/<date>/<time>/esr_diagnostics.csv --start 520 --stop 600
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from esr_gait.scripts.spikes.analyze_spikes import detect_spikes, contact_moments


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True)
    p.add_argument("--trim", type=int, default=150)
    p.add_argument("--trim_end", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--stop", type=int, default=None)
    a = p.parse_args()

    df = pd.read_csv(a.path)
    df = df.iloc[a.trim: len(df) - a.trim_end].reset_index(drop=True)
    if "toe_c0_x" not in df.columns:
        raise SystemExit("No toe contact columns: run eval_esr again with the new logging.")
    t = df.step.values

    # contact position along the foot = (contact - hinge) projected on the horizontal direction perpendicular to the hinge axis
    anchor = df[["hinge_anchor_x", "hinge_anchor_y", "hinge_anchor_z"]].values
    axis = df[["hinge_axis_x", "hinge_axis_y", "hinge_axis_z"]].values
    f = np.cross([0.0, 0.0, 1.0], axis)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    S = np.array([((df[[f"toe_c{j}_x", f"toe_c{j}_y", f"toe_c{j}_z"]].values - anchor) * f).sum(axis=1) * 100.0
                  for j in range(4)])                                     # cm
    D = np.array([-df[f"toe_c{j}_dist"].values * 1000.0 for j in range(4)])   # penetration depth [mm]
    if np.nanmedian(S) < 0:
        S = -S                                                            # sign of f is arbitrary: forward = positive

    M = contact_moments(df)["hinge"]
    Fz = df.fz_fore.values
    lever = np.where(Fz > 100, M / np.maximum(Fz, 100.0) * 100.0, np.nan)
    sp, _, thr = detect_spikes(df.hinge_moment_sensor.values, a.k, 6.0)

    sel = np.where((t >= (a.start if a.start is not None else t[0])) & (t <= (a.stop if a.stop is not None else t[-1])))[0]
    sp_in = np.intersect1d(sp, sel)

    fig, ax = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    ax[0].plot(t[sel], df.hinge_moment_sensor.values[sel], lw=.8)
    ax[0].plot(t[sp_in], df.hinge_moment_sensor.values[sp_in], "r.")
    ax[0].set_ylabel("hinge moment [Nm]")
    sc = None
    for j in range(4):
        sc = ax[1].scatter(t[sel], S[j][sel], c=D[j][sel], s=22, cmap="viridis", vmin=0, vmax=np.nanpercentile(D, 95))
    ax[1].plot(t[sel], lever[sel], "r-", lw=1.0, label="effective lever arm (contact moment / Fz)")
    ax[1].set_ylabel("contact position along the foot\nrelative to the hinge [cm]")
    ax[1].legend(loc="upper right")
    fig.colorbar(sc, ax=ax[1], label="penetration [mm]", pad=0.01)
    ax[2].step(t[sel], df.ncon_toe.values[sel], where="mid")
    ax[2].set_ylabel("toe contact points")
    ax[3].plot(t[sel], Fz[sel], lw=.8)
    ax[3].set_ylabel("Fz forefoot [N]")
    ax[3].set_xlabel("step")
    for axis_ in ax:
        axis_.grid(True)
        for s in sp_in:
            axis_.axvline(t[s], color="r", alpha=.15, lw=.8)
    plt.tight_layout()
    out = os.path.join(os.path.dirname(a.path), "spike_analysis", "toe_contacts")
    os.makedirs(out, exist_ok=True)
    plt.savefig(os.path.join(out, "toe_contact_positions.png"), dpi=150)
    plt.close(fig)


    lat = np.array([((df[[f"toe_c{j}_x", f"toe_c{j}_y", f"toe_c{j}_z"]].values - anchor) * axis).sum(axis=1) * 100.0
                    for j in range(4)])                                   # lateral offset along the hinge axis [cm]
    fig, axl = plt.subplots(figsize=(14, 3.5))
    for j in range(4):
        axl.scatter(t[sel], lat[j][sel], s=18, c=np.where(S[j][sel] > 10, "C1", "C0"))
    for s in sp_in:
        axl.axvline(t[s], color="r", alpha=.15, lw=.8)
    axl.set_ylabel("lateral contact position [cm]\n(blue = rear edge, orange = front edge)")
    axl.set_xlabel("step"); axl.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "toe_contact_lateral.png"), dpi=150)
    plt.close(fig)


    s_all = S.ravel()
    s_all = s_all[np.isfinite(s_all)]
    print("Contact position along the foot [cm]: 5/25/50/75/95 % =", np.round(np.percentile(s_all, [5, 25, 50, 75, 95]), 1))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s_all, bins=np.arange(np.floor(s_all.min()), np.ceil(s_all.max()) + 1, 0.5))
    ax.set_xlabel("contact position along the foot relative to the hinge [cm]")
    ax.set_ylabel("number of contact points")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "toe_contact_histogram.png"), dpi=150)
    plt.close(fig)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()