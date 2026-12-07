"""
Investigate whether ankle-moment spikes are caused by
changes in toe contact configuration.

Usage:

python -m esr_gait.scripts.contact.check_contact_switches \
    --path plots/ESR/.../esr_diagnostics.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import medfilt


#----------------------------------------------------------------
# spike detection
#----------------------------------------------------------------

def residual(x, k):
    x = np.asarray(x, dtype=float)

    r = x - medfilt(x, k)

    r[: k // 2] = 0.0
    r[-(k // 2):] = 0.0

    return r


def detect_spikes(x, k=5, thr_mad=6.0):

    r = residual(x, k)

    mad = 1.4826 * np.median(np.abs(r - np.median(r)))

    thr = max(
        thr_mad * mad,
        0.02 * np.ptp(x),
    )

    idx = np.where(np.abs(r) > thr)[0]

    return idx, r, thr


#---------------------------------------------------------------
# contact moment reconstruction
#---------------------------------------------------------------

def contact_moment_about_hinge(df):

    def col(prefix, names):
        return df[
            [f"{prefix}_{n}" for n in names]
        ].values

    cf = col("cfrc_fore", range(6))

    root_com = col("root_com", "xyz")
    hinge_pos = col("hinge_anchor", "xyz")
    hinge_axis = col("hinge_axis", "xyz")

    M = (
        cf[:, :3]
        + np.cross(
            root_com - hinge_pos,
            cf[:, 3:]
        )
    )

    return np.sum(M * hinge_axis, axis=1)


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------

def main():

    p = argparse.ArgumentParser()

    p.add_argument("--path", required=True)

    p.add_argument("--trim", type=int, default=150)
    p.add_argument("--trim_end", type=int, default=10)

    p.add_argument("--k", type=int, default=5)
    p.add_argument("--thr_mad", type=float, default=6.0)

    args = p.parse_args()

    df = pd.read_csv(args.path)

    df = df.iloc[
        args.trim:
        len(df) - args.trim_end
    ].reset_index(drop=True)

    outdir = os.path.join(
        os.path.dirname(args.path),
        "spike_analysis",
        "contact_switch_test",
    )

    os.makedirs(outdir, exist_ok=True)

    # --------------------------------------------------------------
    # spike detection
    # --------------------------------------------------------------

    spikes, spike_res, thr = detect_spikes(
        df["hinge_moment_sensor"].values,
        args.k,
        args.thr_mad,
    )

    print(
        f"\nDetected {len(spikes)} spikes "
        f"(threshold {thr:.2f} Nm)"
    )

    # --------------------------------------------------------------
    # lever arm
    # --------------------------------------------------------------

    M = contact_moment_about_hinge(df)

    Fz = df["fz_fore"].values

    lever = np.full(len(df), np.nan)

    valid = np.abs(Fz) > 100

    lever[valid] = (
        M[valid]
        / Fz[valid]
        * 100.0
    )  # cm

    # --------------------------------------------------------------
    # jump metrics
    # --------------------------------------------------------------

    ncon = df["ncon_toe"].values

    d_ncon = np.abs(
        np.diff(
            ncon,
            prepend=ncon[0]
        )
    )

    d_lever = np.abs(
        np.diff(
            lever,
            prepend=lever[0]
        )
    )

    d_fz = np.abs(
        np.diff(
            Fz,
            prepend=Fz[0]
        )
    )

    moment_jump = np.abs(spike_res)

    ok = np.isfinite(d_lever)

    # --------------------------------------------------------------
    # correlations
    # --------------------------------------------------------------

    print("\n===================================================")
    print("GLOBAL CORRELATIONS")
    print("===================================================")

    rho_dlever = pd.Series(moment_jump[ok]).corr(
        pd.Series(d_lever[ok]),
        method="spearman",
    )

    rho_dncon = pd.Series(moment_jump[ok]).corr(
        pd.Series(d_ncon[ok]),
        method="spearman",
    )

    rho_dfz = pd.Series(moment_jump[ok]).corr(
        pd.Series(d_fz[ok]),
        method="spearman",
    )

    rho_cfg = pd.Series(
        d_ncon[ok]
    ).corr(
        pd.Series(d_lever[ok]),
        method="spearman",
    )

    print(
        f"|spike| vs |Δlever|      rho = {rho_dlever:+.3f}"
    )

    print(
        f"|spike| vs |Δncon_toe|  rho = {rho_dncon:+.3f}"
    )

    print(
        f"|spike| vs |ΔFz|        rho = {rho_dfz:+.3f}"
    )

    print(
        f"|Δncon_toe| vs |Δlever| rho = {rho_cfg:+.3f}"
    )

    # --------------------------------------------------------------
    # spike table
    # --------------------------------------------------------------

    print("\n===================================================")
    print("TOP SPIKES")
    print("===================================================")

    strongest = spikes[
        np.argsort(
            -np.abs(spike_res[spikes])
        )
    ]

    strongest = strongest[:20]

    rows = []

    for s in strongest:

        rows.append({
            "step":
                int(df.step.iloc[s]),

            "spike_Nm":
                float(spike_res[s]),

            "ncon_before":
                int(ncon[max(0, s-1)]),

            "ncon_now":
                int(ncon[s]),

            "ncon_after":
                int(
                    ncon[
                        min(len(ncon)-1, s+1)
                    ]
                ),

            "lever_before_cm":
                float(
                    lever[max(0, s-1)]
                ),

            "lever_now_cm":
                float(
                    lever[s]
                ),

            "lever_after_cm":
                float(
                    lever[
                        min(len(lever)-1, s+1)
                    ]
                ),
        })

    table = pd.DataFrame(rows)

    print(
        table.round(2).to_string(
            index=False
        )
    )

    table.to_csv(
        os.path.join(
            outdir,
            "largest_spikes.csv"
        ),
        index=False,
    )

    # --------------------------------------------------------------
    # plot 1
    # --------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    ax.scatter(
        d_ncon[ok],
        d_lever[ok],
        s=10,
        alpha=0.4,
    )

    ax.set_xlabel("|Δ ncon_toe|")
    ax.set_ylabel("|Δ lever arm| [cm]")

    ax.set_title(
        f"rho={rho_cfg:.2f}"
    )

    ax.grid(True)

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            outdir,
            "ncon_vs_lever.png"
        ),
        dpi=200,
    )

    plt.close(fig)

    # --------------------------------------------------------------
    # plot 2
    # --------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    ax.scatter(
        d_lever[ok],
        moment_jump[ok],
        s=10,
        alpha=0.4,
    )

    ax.set_xlabel(
        "|Δ lever arm| [cm]"
    )

    ax.set_ylabel(
        "|moment residual| [Nm]"
    )

    ax.set_title(
        f"rho={rho_dlever:.2f}"
    )

    ax.grid(True)

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            outdir,
            "lever_vs_spikes.png"
        ),
        dpi=200,
    )

    plt.close(fig)

    # --------------------------------------------------------------
    # plot 3
    # --------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    ax.scatter(
        d_fz[ok],
        moment_jump[ok],
        s=10,
        alpha=0.4,
    )

    ax.set_xlabel("|ΔFz| [N]")

    ax.set_ylabel(
        "|moment residual| [Nm]"
    )

    ax.set_title(
        f"rho={rho_dfz:.2f}"
    )

    ax.grid(True)

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            outdir,
            "fz_vs_spikes.png"
        ),
        dpi=200,
    )

    plt.close(fig)

    print(
        f"\nResults saved to:\n{outdir}"
    )


if __name__ == "__main__":
    main()