# # """
# # Locate the source of the spikes in the ESR hinge moment (stance phase, e.g. 30-50 % of the gait cycle).

# # Idea: the logged torque curves are built from different ingredients, so we split them up and see which
# # ingredient carries the high-frequency content.

# # From raw_joint_data.csv (ESR run) we use:
# #     ankle_right_angle_deg      hinge angle theta (deg)
# #     esr_tau_ESR                what eval_esr.py logs as "tau_ESR" = Lecomte law + MuJoCo damping (-c * theta_dot)
# #                                (compute_esr_diagnostic_torques returns tau_total at that position)
# #     esr_tau_mujoco_spring      native spring torque  -k * theta
# #     esr_tau_applied            tau_ESR_law - tau_mujoco_spring  (depends on theta only)
# #     esr_hinge_moment           torque sensed at the hinge (default --sensed)

# # Derived here:
# #     law torque (theta only)    = esr_tau_applied + esr_tau_mujoco_spring
# #     damping term               = esr_tau_ESR - law torque          (should be about -c * theta_dot)
# #     residual                   = sensed - esr_tau_ESR              (what the sensor sees beyond spring + damper)

# # Roughness = RMS of the high-pass part of a signal (signal minus a 5-sample moving average) inside the chosen
# # gait-cycle window, using the same heel strikes and trimming as plot_contact_pistoning.py.

# # Usage (next to plot_contact_pistoning.py):
# #     python check_esr_spikes.py --path <raw_joint_data.csv>
# #     python check_esr_spikes.py --path <raw_joint_data.csv> --sensed ankle_right_moment_corrected
# # """

# # import argparse
# # import os

# # import numpy as np
# # import pandas as pd
# # import matplotlib.pyplot as plt
# # from scipy.ndimage import uniform_filter1d

# # from plot_contact_pistoning import _contact_events, _normalise_cycles, trim_cycles

# # parser = argparse.ArgumentParser(description="Locate the source of ESR hinge torque spikes")
# # parser.add_argument("--path", required=True, help="Path to raw_joint_data.csv")
# # parser.add_argument("--sensed", default="esr_hinge_moment", help="Sensed torque column to compare with")
# # parser.add_argument("--body_mass", type=float, default=86.6)
# # parser.add_argument("--damping", type=float, default=7.0, help="ESR_hinge_base_damping from the config")
# # parser.add_argument("--p0", type=float, default=30.0, help="Window start [% gait cycle]")
# # parser.add_argument("--p1", type=float, default=50.0, help="Window end [% gait cycle]")
# # args = parser.parse_args()

# # df = pd.read_csv(args.path)
# # needed = ["sim_time", "grf_right", "ankle_right_angle_deg", "esr_tau_ESR",
# #           "esr_tau_mujoco_spring", "esr_tau_applied", args.sensed]
# # missing = [c for c in needed if c not in df.columns]
# # if missing:
# #     raise SystemExit(f"Missing columns in CSV: {missing}")

# # t = df["sim_time"].to_numpy(float)
# # theta = np.deg2rad(df["ankle_right_angle_deg"].to_numpy(float))
# # theta_dot = np.gradient(theta, t)

# # tau_total = df["esr_tau_ESR"].to_numpy(float)
# # tau_spring = df["esr_tau_mujoco_spring"].to_numpy(float)
# # tau_applied = df["esr_tau_applied"].to_numpy(float)
# # sensed = df[args.sensed].to_numpy(float)

# # # the sensed torque may have the opposite sign convention
# # sign = 1.0 if np.corrcoef(sensed, tau_total)[0, 1] >= 0 else -1.0
# # sensed = sign * sensed
# # print(f"sensed column '{args.sensed}': sign factor {sign:+.0f} (to match esr_tau_ESR)")

# # tau_law = tau_applied + tau_spring          # Lecomte law, depends on theta only
# # tau_damp = tau_total - tau_law              # damping term (about -c * theta_dot)
# # residual = sensed - tau_total

# # chk = np.corrcoef(tau_damp, -args.damping * theta_dot)[0, 1]
# # print(f"correlation of damping term with -{args.damping} * theta_dot (from the logged angle): {chk:.3f}")

# # # heel strikes of the prosthetic side, same trimming as the other scripts
# # _, hs, to = _contact_events(df, "right", args.body_mass)
# # hs, _ = trim_cycles(hs, to)

# # # samples inside the gait-cycle window
# # mask = np.zeros(len(df), dtype=bool)
# # for a, b in zip(hs[:-1], hs[1:]):
# #     idx = np.arange(a, b)
# #     phase = 100.0 * (idx - a) / (b - a)
# #     mask[idx[(phase >= args.p0) & (phase <= args.p1)]] = True


# # def hp_rms(x):
# #     """
# #     RMS of the high-pass part (signal minus 5-sample moving average) inside the window.
# #     """
# #     r = x - uniform_filter1d(x, size=5, mode="nearest")
# #     return float(np.sqrt(np.mean(r[mask] ** 2)))


# # signals = [
# #     ("hinge angle theta [deg]",         np.rad2deg(theta),  "deg"),
# #     ("hinge velocity [rad/s]",          theta_dot,          "rad/s"),
# #     ("law torque (theta only) [Nm]",    tau_law,            "Nm"),
# #     ("damping term [Nm]",               tau_damp,           "Nm"),
# #     ("esr_tau_ESR = law + damping [Nm]", tau_total,         "Nm"),
# #     (f"sensed ({args.sensed}) [Nm]",    sensed,             "Nm"),
# #     ("residual sensed - esr_tau_ESR [Nm]", residual,        "Nm"),
# # ]
# # print(f"\nHigh-frequency roughness in {args.p0:.0f}-{args.p1:.0f} % of the gait cycle ({int(mask.sum())} samples)")
# # print(f"{'signal':42s} {'hp-RMS':>10s}")
# # for name, x, _ in signals:
# #     print(f"{name:42s} {hp_rms(x):10.4f}")

# # # figure: gait-cycle overlays of the ingredients
# # panels = [
# #     ("hinge angle [deg]",       np.rad2deg(theta)),
# #     ("hinge velocity [rad/s]",  theta_dot),
# #     ("law torque (theta only) [Nm]", tau_law),
# #     ("damping term [Nm]",       tau_damp),
# #     ("sensed vs. law+damping [Nm]", None),
# #     ("residual [Nm]",           residual),
# # ]
# # phase = np.linspace(0, 100, 101)
# # fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
# # for ax, (title, x) in zip(axes.ravel(), panels):
# #     if x is None:
# #         for sig, color, label in ((sensed, "tab:blue", "sensed"), (tau_total, "tab:orange", "law + damping")):
# #             cyc = _normalise_cycles(sig, hs)
# #             ax.plot(phase, cyc.mean(axis=0), color=color, label=label)
# #         ax.legend()
# #     else:
# #         cyc = _normalise_cycles(x, hs)
# #         for c in cyc:
# #             ax.plot(phase, c, color="grey", alpha=0.4, linewidth=0.8)
# #         ax.plot(phase, cyc.mean(axis=0), color="tab:blue", linewidth=2)
# #     ax.axvspan(args.p0, args.p1, color="red", alpha=0.07)
# #     ax.set_title(title)
# #     ax.grid(True, alpha=0.3)
# # for ax in axes[1]:
# #     ax.set_xlabel("Gait cycle [%]")
# # plt.tight_layout()

# # out = os.path.join(os.path.dirname(os.path.abspath(args.path)), "esr_spike_decomposition.png")
# # fig.savefig(out, dpi=200, bbox_inches="tight")
# # print(f"\nSaved {out}")

# # # ground contact: do the residual spikes coincide with GRF changes?  (uses grf_right, no extra columns needed)
# # grf = df["grf_right"].to_numpy(float)
# # res_hp = residual - uniform_filter1d(residual, size=5, mode="nearest")
# # grf_hp = grf - uniform_filter1d(grf, size=5, mode="nearest")

# # socket_cols = [
# #     "socket_tx_r",
# #     "socket_ty_r",
# #     "socket_tz_r",
# #     "socket_flexion_r",
# #     "socket_adduction_r",
# #     "socket_rotation_r",
# # ]

# # print("\nResidual spikes vs socket DOFs")
# # print("-" * 70)

# # for col in socket_cols:

# #     if col not in df.columns:
# #         continue

# #     q = df[col].to_numpy(float)
# #     qdot = np.gradient(q, t)

# #     q_hp = q - uniform_filter1d(q, size=5, mode="nearest")
# #     qdot_hp = qdot - uniform_filter1d(qdot, size=5, mode="nearest")

# #     r_pos = np.corrcoef(res_hp[mask], q_hp[mask])[0, 1]
# #     r_vel = np.corrcoef(res_hp[mask], qdot_hp[mask])[0, 1]

# #     print(
# #         f"{col:20s} "
# #         f"HP-pos={r_pos:+.3f} "
# #         f"HP-vel={r_vel:+.3f}"
# #     )
    

# # mask_all = np.zeros(len(df), dtype=bool)
# # for a, b in zip(hs[:-1], hs[1:]):
# #     mask_all[a:b] = True
# # mask_out = mask_all & ~mask & (grf > 100.0)          # stance samples outside the window

# # c_signed = np.corrcoef(res_hp[mask], grf_hp[mask])[0, 1]
# # c_abs = np.corrcoef(np.abs(res_hp[mask]), np.abs(grf_hp[mask]))[0, 1]
# # print(f"\nGround contact vs. residual in the {args.p0:.0f}-{args.p1:.0f} % window (high-pass parts, 5-sample moving average removed)")
# # print(f"  residual vs. grf_right:        r = {c_signed:+.3f}")
# # print(f"  |residual| vs. |grf_right|:    r = {c_abs:+.3f}")
# # print(f"  hp-RMS residual: {np.sqrt(np.mean(res_hp[mask] ** 2)):.2f} Nm in window, "
# #       f"{np.sqrt(np.mean(res_hp[mask_out] ** 2)):.2f} Nm in the rest of stance")
# # print(f"  hp-RMS grf_right: {np.sqrt(np.mean(grf_hp[mask] ** 2)):.1f} N in window, "
# #       f"{np.sqrt(np.mean(grf_hp[mask_out] ** 2)):.1f} N in the rest of stance")

# # cyc_res = _normalise_cycles(residual, hs)
# # cyc_grf = _normalise_cycles(grf, hs)
# # n_cyc = min(4, len(cyc_res))
# # fig3, ax3 = plt.subplots(1, n_cyc, figsize=(4.2 * n_cyc, 4), sharex=True, squeeze=False)
# # for j in range(n_cyc):
# #     ax = ax3[0, j]
# #     ax.plot(phase, cyc_res[j], color="tab:red")
# #     ax.set_title(f"cycle {j + 1}")
# #     ax.set_xlabel("Gait cycle [%]")
# #     ax.axvspan(args.p0, args.p1, color="red", alpha=0.07)
# #     ax.grid(True, alpha=0.3)
# #     ax_g = ax.twinx()
# #     ax_g.plot(phase, cyc_grf[j], color="tab:blue", alpha=0.7)
# #     if j == n_cyc - 1:
# #         ax_g.set_ylabel("grf_right [N] (blue)")
# # ax3[0, 0].set_ylabel("residual [Nm] (red)")
# # plt.tight_layout()
# # out3 = os.path.join(os.path.dirname(os.path.abspath(args.path)), "esr_spike_vs_grf.png")
# # fig3.savefig(out3, dpi=200, bbox_inches="tight")
# # print(f"Saved {out3}")

# # # optional: heel / forefoot ground-reaction force (needs the extra columns grf_right_heel / grf_right_toe
# # # written by eval_esr.py) to see whether the residual spikes coincide with the heel -> forefoot transition
# # if "grf_right_heel" in df.columns and "grf_right_toe" in df.columns:
# #     fig2, ax2 = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
# #     for ax, col in zip(ax2[:2], ("grf_right_heel", "grf_right_toe")):
# #         cyc = _normalise_cycles(df[col].to_numpy(float), hs)
# #         for c in cyc:
# #             ax.plot(phase, c, color="grey", alpha=0.4, linewidth=0.8)
# #         ax.plot(phase, cyc.mean(axis=0), color="tab:blue", linewidth=2)
# #         ax.set_title(f"{col} [N]")
# #     cyc_res = _normalise_cycles(np.abs(residual), hs)
# #     cyc_toe = _normalise_cycles(df["grf_right_toe"].to_numpy(float), hs)
# #     ax2[2].plot(phase, cyc_res.mean(axis=0), color="tab:red")
# #     ax2[2].set_title("mean |residual| [Nm] (red) and forefoot GRF [N] (blue, right axis)")
# #     ax_r = ax2[2].twinx()
# #     ax_r.plot(phase, cyc_toe.mean(axis=0), color="tab:blue")
# #     for ax in ax2:
# #         ax.axvspan(args.p0, args.p1, color="red", alpha=0.07)
# #         ax.grid(True, alpha=0.3)
# #         ax.set_xlabel("Gait cycle [%]")
# #     plt.tight_layout()
# #     out2 = os.path.join(os.path.dirname(os.path.abspath(args.path)), "esr_spike_contacts.png")
# #     fig2.savefig(out2, dpi=200, bbox_inches="tight")
# #     print(f"Saved {out2}")
# # else:
# #     print("\n(no grf_right_heel / grf_right_toe columns in the CSV, skipping the contact figure)")

# """
# Are the spikes in the ESR hinge residual linked to spikes in the hinge angular velocity?

# The CSV has no velocity column, but the exact logged hinge velocity is hidden in the damping term:
#     esr_tau_ESR - (esr_tau_applied + esr_tau_mujoco_spring) = -c * theta_dot     (c = ESR_hinge_base_damping)
# so theta_dot = -damping_term / c  (instantaneous value at the logging instant, no differencing needed).

# For three windows of the right gait cycle (default: foot slap 10-20 %, mid stance 30-50 %, push-off 55-70 %) it prints
#   1) the correlation between the high-pass residual and the high-pass velocity at lags -3..+3 samples
#      (positive lag = the velocity change comes AFTER the torque change)
#   2) the implied inertia from a fit  residual ~ I * angular_acceleration  (no intercept) and its R^2.
#      If I is far larger than any plausible inertia of the forefoot, the spikes are not an inertial effect of the
#      hinge motion: velocity and torque jump together because both react to the same contact impulse.

# Usage (next to plot_contact_pistoning.py):
#     python check_velocity_link.py --path <raw_joint_data.csv>
# """

# import argparse

# import numpy as np
# import pandas as pd
# from scipy.ndimage import uniform_filter1d

# from plot_contact_pistoning import _contact_events, trim_cycles

# parser = argparse.ArgumentParser(description="Link between hinge residual spikes and hinge velocity")
# parser.add_argument("--path", required=True, help="Path to raw_joint_data.csv")
# parser.add_argument("--sensed", default="esr_hinge_moment", help="Sensed hinge torque column")
# parser.add_argument("--damping", type=float, default=7.0, help="ESR_hinge_base_damping from the config")
# parser.add_argument("--body_mass", type=float, default=86.6)
# parser.add_argument("--windows", type=float, nargs="+", default=[10, 20, 30, 50, 55, 70],
#                     help="Pairs of window start/end in % of the right gait cycle")
# args = parser.parse_args()

# df = pd.read_csv(args.path)
# t = df["sim_time"].to_numpy(float)
# n = len(df)


# def hp(x):
#     """
#     High-pass part: signal minus 5-sample moving average.
#     """
#     return x - uniform_filter1d(x, size=5, mode="nearest")


# tau_total = df["esr_tau_ESR"].to_numpy(float)
# tau_law = df["esr_tau_applied"].to_numpy(float) + df["esr_tau_mujoco_spring"].to_numpy(float)
# qvel = -(tau_total - tau_law) / args.damping                 # exact logged hinge velocity [rad/s]

# # sanity check against the velocity from differencing the logged angle
# qvel_diff = np.gradient(np.deg2rad(df["ankle_right_angle_deg"].to_numpy(float)), t)
# print(f"correlation of reconstructed velocity with d(angle)/dt: {np.corrcoef(qvel, qvel_diff)[0, 1]:.3f}")
# print(f"hp-RMS of reconstructed velocity {np.sqrt(np.mean(hp(qvel) ** 2)):.3f} rad/s, "
#       f"of d(angle)/dt {np.sqrt(np.mean(hp(qvel_diff) ** 2)):.3f} rad/s "
#       f"(differencing hides fast velocity jitter)")

# sensed = df[args.sensed].to_numpy(float)
# if np.corrcoef(sensed, tau_total)[0, 1] < 0:
#     sensed = -sensed
# res_hp = hp(sensed - tau_total)
# q_hp = hp(qvel)
# alpha_hp = hp(np.gradient(qvel, t))                            # angular acceleration, high-pass

# # windows in the right gait cycle
# _, hs, to = _contact_events(df, "right", args.body_mass)
# hs, _ = trim_cycles(hs, to)


# def window_idx(p0, p1):
#     """
#     Sample indices inside [p0, p1] % of the right gait cycle.
#     """
#     idx = []
#     for a, b in zip(hs[:-1], hs[1:]):
#         k = np.arange(a, b)
#         ph = 100.0 * (k - a) / (b - a)
#         idx.extend(k[(ph >= p0) & (ph <= p1)])
#     return np.array(idx, dtype=int)


# w = args.windows
# for p0, p1 in zip(w[0::2], w[1::2]):
#     idx = window_idx(p0, p1)
#     print(f"\n=== window {p0:.0f}-{p1:.0f} % of the right gait cycle ({len(idx)} samples) ===")
#     print("  lag [samples]: " + " ".join(f"{lag:+6d}" for lag in range(-3, 4)))
#     cors = []
#     for lag in range(-3, 4):
#         j = idx + lag
#         ok = (j >= 0) & (j < n)
#         cors.append(np.corrcoef(res_hp[idx[ok]], q_hp[j[ok]])[0, 1])
#     print("  corr(res, vel): " + " ".join(f"{c:+6.2f}" for c in cors))

#     x, y = alpha_hp[idx], res_hp[idx]
#     slope = float(np.dot(x, y) / np.dot(x, x))
#     r2 = 1.0 - float(np.sum((y - slope * x) ** 2) / np.sum(y ** 2))
#     print(f"  fit residual ~ I * angular acceleration:  I = {slope:.4f} kg m^2,  R^2 = {r2:.2f}")
#     print(f"  hp-RMS residual {np.sqrt(np.mean(y ** 2)):.2f} Nm, hp-RMS velocity {np.sqrt(np.mean(q_hp[idx] ** 2)):.3f} rad/s")

# print("\nCompare I with the effective hinge inertia from the model (check in eval_esr.py: I_eff of ankle_angle_r).")

"""
Is the residual (sensed hinge torque minus reconstructed law + damping torque) partly a TIMING artefact?

Hypothesis: the ESR torque acting in the physics (and the sensor reading) belongs to the state at the START of a
control step, while eval_esr.py reconstructs the law torque from theta / theta_dot logged at the END of the step.
Then   residual ~ -dt * d(tau)/dt   i.e. it is proportional to how fast the torque changes (large when the hinge
moves fast, e.g. at foot slap and toe-off, and it "trembles" with velocity jitter).

Test: reconstruct the torque from the PREVIOUS logged sample (lag of 1 control step) and see whether the residual
shrinks. The law part and the damping part can be lagged separately.

    law lag 0 / damping lag 0   = what check_esr_spikes.py and check_velocity_link.py use
    law lag 1                    = law torque from the previous sample (state at the start of the step)

If the residual in the 10-20 % and 55-70 % windows drops clearly with lag 1, the tremor / offset there is a timing
effect of the reconstruction, not a physical effect. The large spikes at 38-48 % should NOT be affected.

Usage (next to plot_contact_pistoning.py):
    python check_timing_shift.py --path <raw_joint_data.csv>
"""

import argparse

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from old.plot_contact_pistoning import _contact_events, trim_cycles

parser = argparse.ArgumentParser(description="Timing mismatch between sensed and reconstructed ESR torque")
parser.add_argument("--path", required=True, help="Path to raw_joint_data.csv")
parser.add_argument("--sensed", default="esr_hinge_moment", help="Sensed hinge torque column")
parser.add_argument("--body_mass", type=float, default=86.6)
parser.add_argument("--windows", type=float, nargs="+", default=[10, 20, 30, 50, 55, 70, 0, 100],
                    help="Pairs of window start/end in % of the right gait cycle")
args = parser.parse_args()

df = pd.read_csv(args.path)

tau_total = df["esr_tau_ESR"].to_numpy(float)
tau_law = df["esr_tau_applied"].to_numpy(float) + df["esr_tau_mujoco_spring"].to_numpy(float)
tau_damp = tau_total - tau_law

sensed = df[args.sensed].to_numpy(float)
if np.corrcoef(sensed, tau_total)[0, 1] < 0:
    sensed = -sensed


def lag(x, s):
    """
    Shift a signal by s samples into the future (value from s samples ago).
    """
    if s == 0:
        return x
    y = np.empty_like(x)
    y[s:] = x[:-s]
    y[:s] = x[0]
    return y


def hp(x):
    """
    High-pass part: signal minus 5-sample moving average.
    """
    return x - uniform_filter1d(x, size=5, mode="nearest")


_, hs, to = _contact_events(df, "right", args.body_mass)
hs, _ = trim_cycles(hs, to)


def window_idx(p0, p1):
    """
    Sample indices inside [p0, p1] % of the right gait cycle.
    """
    idx = []
    for a, b in zip(hs[:-1], hs[1:]):
        k = np.arange(a, b)
        ph = 100.0 * (k - a) / (b - a)
        idx.extend(k[(ph >= p0) & (ph <= p1)])
    return np.array(idx, dtype=int)


variants = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 2), (0, 1)]
w = args.windows
for p0, p1 in zip(w[0::2], w[1::2]):
    idx = window_idx(p0, p1)
    print(f"\n=== window {p0:.0f}-{p1:.0f} % of the right gait cycle ({len(idx)} samples) ===")
    print(f"{'law lag':>8s} {'damp lag':>9s} {'mean [Nm]':>10s} {'rms [Nm]':>9s} {'hp-rms [Nm]':>12s}")
    for a, b in variants:
        res = sensed - (lag(tau_law, a) + lag(tau_damp, b))
        print(f"{a:8d} {b:9d} {np.mean(res[idx]):10.2f} {np.sqrt(np.mean(res[idx] ** 2)):9.2f} "
              f"{np.sqrt(np.mean(hp(res)[idx] ** 2)):12.2f}")

print("\nlag = number of logged samples (control steps). rms includes systematic offsets, hp-rms only the tremor.")