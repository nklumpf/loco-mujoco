import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from esr_gait.scripts.spikes.analyze_spikes import detect_spikes


def contact_moment_about_hinge(df):

    def col(prefix, names):
        return df[[f"{prefix}_{n}" for n in names]].values

    cf = col("cfrc_fore", range(6))
    pc = col("root_com", "xyz")
    ph = col("hinge_anchor", "xyz")
    ax = col("hinge_axis", "xyz")

    M_h = cf[:, :3] + np.cross(pc - ph, cf[:, 3:])

    return (M_h * ax).sum(axis=1)


p = argparse.ArgumentParser()
p.add_argument("--path", required=True)

args = p.parse_args()

df = pd.read_csv(args.path)

sp, r, thr = detect_spikes(
    df["hinge_moment_sensor"].values,
    k=5,
    thr_mad=6.0,
)

largest = sp[np.argsort(-np.abs(r[sp]))[:5]]

M = contact_moment_about_hinge(df)
Fz = df.fz_fore.values

lever = np.full(len(df), np.nan)

valid = np.abs(Fz) > 100
lever[valid] = M[valid] / Fz[valid] * 100.0

for s in largest:

    sl = slice(
        max(0, s - 10),
        min(len(df), s + 11),
    )

    fig, ax = plt.subplots(
        4,
        1,
        figsize=(12, 8),
        sharex=True,
    )

    ax[0].plot(
        df.step.values[sl],
        df.hinge_moment_sensor.values[sl],
    )

    ax[0].axvline(
        df.step.iloc[s],
        color="r",
    )

    ax[0].set_ylabel("moment")

    ax[1].plot(
        df.step.values[sl],
        lever[sl],
    )

    ax[1].axvline(
        df.step.iloc[s],
        color="r",
    )

    ax[1].set_ylabel("lever [cm]")

    ax[2].step(
        df.step.values[sl],
        df.ncon_toe.values[sl],
        where="mid",
    )

    ax[2].axvline(
        df.step.iloc[s],
        color="r",
    )

    ax[2].set_ylabel("ncon_toe")

    ax[3].plot(
        df.step.values[sl],
        df.qacc_hinge.values[sl],
    )

    ax[3].axvline(
        df.step.iloc[s],
        color="r",
    )

    ax[3].set_ylabel("qacc")

    plt.tight_layout()
    plt.show()