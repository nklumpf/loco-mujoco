# plot_lever_arm_states.py

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def contact_moment_about_hinge(df):

    def col(prefix, names):
        return df[[f"{prefix}_{n}" for n in names]].values

    cf = col("cfrc_fore", range(6))
    pc = col("root_com", "xyz")
    ph = col("hinge_anchor", "xyz")
    ax = col("hinge_axis", "xyz")

    M_h = cf[:, :3] + np.cross(pc - ph, cf[:, 3:])

    return (M_h * ax).sum(axis=1)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--trim", type=int, default=150)
    parser.add_argument("--trim_end", type=int, default=10)

    args = parser.parse_args()

    df = pd.read_csv(args.path)

    df = df.iloc[
        args.trim : len(df) - args.trim_end
    ].reset_index(drop=True)

    M = contact_moment_about_hinge(df)

    Fz = df.fz_fore.values

    valid = np.abs(Fz) > 100

    lever = np.full(len(df), np.nan)

    lever[valid] = (
        M[valid]
        / Fz[valid]
        * 100.0
    )

    # ----------------------------
    # Histogram
    # ----------------------------

    plt.figure(figsize=(8,4))

    plt.hist(
        lever[np.isfinite(lever)],
        bins=100
    )

    plt.xlabel("lever arm [cm]")
    plt.ylabel("count")

    plt.title(
        "Distribution of lever-arm values"
    )

    plt.tight_layout()

    plt.show()

    # ----------------------------
    # Time series
    # ----------------------------

    plt.figure(figsize=(14,4))

    plt.plot(
        df.step.values,
        lever,
        lw=0.8
    )

    plt.xlabel("step")
    plt.ylabel("lever arm [cm]")

    plt.title("Lever arm over time")

    plt.grid(True)

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()