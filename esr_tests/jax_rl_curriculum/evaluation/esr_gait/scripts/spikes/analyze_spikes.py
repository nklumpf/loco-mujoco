"""
Investigate spikes in the right ankle moment of an ESR run.
Needs esr_diagnostics.csv (written by eval_esr.py for ESR runs).

    python -m esr_gait.scripts.spikes.analyze_spikes --path plots/ESR/linear/<date>/<time>/esr_diagnostics.csv
    python -m esr_gait.scripts.spikes.analyze_spikes --path ... --target ankle_sensor_moment --trim_end 10
    python -m esr_gait.scripts.spikes.analyze_spikes --path ... --start 520 --stop 600     # step range for the plots

--target: hinge_moment_sensor (= "ankle_right_moment" in analyze_run for ESR), ankle_sensor_moment
          (prosthetic_ankle_r sensor at the pylon-rearfoot interface), pylon_moment_z
--socket: socket joint column for the stacked plot / section [6] (default: first socket_ty*)
Results go to <run folder>/spike_analysis/<target>/
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import medfilt, welch

COMPONENTS = ["qfrc_passive", "qfrc_applied", "qfrc_constraint", "qfrc_actuator"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True, help="esr_diagnostics.csv")
    p.add_argument("--target", default="hinge_moment_sensor",
                   choices=["hinge_moment_sensor", "ankle_sensor_moment", "pylon_moment_z"])
    p.add_argument("--socket", default=None, help="socket joint column (default: first socket_ty*)")
    p.add_argument("--trim", type=int, default=150, help="drop first N samples (reset transient)")
    p.add_argument("--trim_end", type=int, default=0, help="drop last N samples")
    p.add_argument("--k", type=int, default=5, help="median filter window (odd, >= 3)")
    p.add_argument("--w", type=int, default=1, help="samples around a spike that count as coincident")
    p.add_argument("--thr_mad", type=float, default=6.0, help="spike threshold in robust SDs (MAD)")
    p.add_argument("--thr_nm", type=float, default=None, help="absolute spike threshold [Nm] (overrides MAD)")
    p.add_argument("--start", type=int, default=None, help="first step of the plots")
    p.add_argument("--stop", type=int, default=None, help="last step of the plots")
    return p.parse_args()


# ------------------------------------------------------------------ spike detection
def residual(x, k):
    x = np.asarray(x, dtype=float)
    r = x - medfilt(x, k)
    r[: k // 2] = 0.0                      # medfilt pads with zeros -> edge artefacts
    r[-(k // 2):] = 0.0
    return r


def detect_spikes(x, k, thr_mad, thr_abs=None):
    r = residual(x, k)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    thr = thr_abs if thr_abs is not None else max(thr_mad * mad, 0.02 * np.ptp(x))
    return np.where(np.abs(r) > thr)[0], r, thr


def widen(mask, w):
    return np.convolve(mask.astype(int), np.ones(2 * w + 1), mode="same") > 0


def step_slice(df, start, stop):
    t = df.step.values
    idx = np.where((t >= (start if start is not None else t[0])) & (t <= (stop if stop is not None else t[-1])))[0]
    if len(idx) == 0:
        raise SystemExit("--start/--stop select no samples.")
    return slice(int(idx[0]), int(idx[-1]) + 1)


# ------------------------------------------------------------------ socket joint helpers
def find_socket(df, name=None):
    """-> (column, scale, unit). Translations are shown in um, rotations in deg."""
    cols = [c for c in df.columns if c.startswith("socket_") and not c.endswith(("_lo", "_hi"))]
    sock = name or next((c for c in cols if c.startswith("socket_ty")), cols[0] if cols else None)
    if sock is None or sock not in df.columns:
        return None
    return (sock, 1e6, "um") if sock.startswith("socket_t") else (sock, 180.0 / np.pi, "deg")


def socket_report(df, sock_info):
    if sock_info is None:
        print("  no socket column found")
        return
    sock, scale, unit = sock_info
    v = df[sock].values * scale
    if f"{sock}_lo" not in df.columns:
        print(f"  {sock}: not limited (range {v.min():.1f} .. {v.max():.1f} {unit})")
        return
    lo, hi = df[f"{sock}_lo"].iloc[0] * scale, df[f"{sock}_hi"].iloc[0] * scale
    tol = 0.01 * (hi - lo)
    viol = np.maximum(lo - v, 0) + np.maximum(v - hi, 0)
    print(f"  {sock}: range [{lo:.1f}, {hi:.1f}] {unit} | data {v.min():.1f} .. {v.max():.1f} {unit}")
    print(f"  at lower limit {np.mean(v - lo < tol) * 100:.0f} % | at upper limit {np.mean(hi - v < tol) * 100:.0f} % | "
          f"outside range {np.mean(viol > 0) * 100:.0f} % (max violation {viol.max():.2f} {unit})")


# ------------------------------------------------------------------ candidate causes
def candidate_masks(df, k, w, pct=95):
    toggle = lambda b: np.r_[False, b[1:] != b[:-1]]
    n, M = len(df), {}

    heel_on, toe_on = df.ncon_heel.values > 0, df.ncon_toe.values > 0
    M["contact on/off (heel or toe box)"] = widen(toggle(heel_on) | toggle(toe_on), w)
    ncon = df.ncon_heel.values + df.ncon_toe.values
    M["number of contact points changes"] = widen(np.r_[False, np.diff(ncon) != 0], w)
    for col, name in (("fz_rear", "Fz jump heel body"), ("fz_fore", "Fz jump forefoot body")):
        dfz = np.abs(np.r_[0.0, np.diff(df[col].values)])
        M[name] = widen(dfz > np.percentile(dfz, pct), w)

    th = df.theta_rad.values
    M["theta zero crossing (heel/keel stiffness switch)"] = widen(toggle(th > 0), w)
    tol = np.deg2rad(0.5)
    M["hinge angle at joint limit"] = widen((np.abs(th - df.hinge_lo_rad.iloc[0]) < tol) |
                                            (np.abs(th - df.hinge_hi_rad.iloc[0]) < tol), w)

    for c in df.columns:                   # limited socket joints: position jumps (a pure "at limit" mask is constant)
        if c.endswith("_lo") and c[:-3] in df.columns:
            dv = np.abs(np.r_[0.0, np.diff(df[c[:-3]].values)])
            M[f"{c[:-3]} position jump"] = widen(dv > np.percentile(dv, pct), w)

    for col, name in (("theta_dot", "theta_dot outlier (angle kink)"), ("qacc_hinge", "hinge qacc outlier"),
                      ("qfrc_constraint", "qfrc_constraint outlier (contact force)")):
        idx, _, _ = detect_spikes(df[col].values, k, 6.0)
        m = np.zeros(n, dtype=bool)
        m[idx] = True
        M[name] = widen(m, w)
    return M


# def cause_table(masks, sp):
#     rows = []
#     for name, m in masks.items():
#         in_sp, base = m[sp].mean() * 100, m.mean() * 100
#         rows.append({"cause": name, "in_spikes_%": in_sp, "baseline_%": base,
#                      "lift": in_sp / base if base > 0 else np.nan})
#     return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ components / checks
def component_table(df, sp, k, target):
    rows = []
    for c in [target] + COMPONENTS + ["tau_law", "tau_mj_damp"]:
        r = np.abs(residual(df[c].values, k))
        rows.append({"signal": c, "mean |spike residual| at spikes [Nm]": r[sp].mean(),
                     "mean |spike residual| elsewhere [Nm]": np.delete(r, sp).mean()})
    return pd.DataFrame(rows)


def fit_report(name, y, x):
    ok = np.isfinite(x) & np.isfinite(y)
    slope, icpt = np.polyfit(x[ok], y[ok], 1)
    r = np.corrcoef(x[ok], y[ok])[0, 1]
    print(f"  {name}: y = {slope:+.2f}*x {icpt:+.2f} (r = {r:.3f})")


def contact_moments(df):
    """cfrc_ext is com-based: torque about root_com + force. Moment about point P: T + (root_com - P) x F."""
    col = lambda prefix, names: df[[f"{prefix}_{n}" for n in names]].values
    cf, ct = col("cfrc_fore", range(6)), col("cfrc_talus", range(6))
    pc, ph, ax = col("root_com", "xyz"), col("hinge_anchor", "xyz"), col("hinge_axis", "xyz")
    M_h = cf[:, :3] + np.cross(pc - ph, cf[:, 3:])
    out = {"hinge": (M_h * ax).sum(axis=1)}                       # only the forefoot lies distal of the hinge
    if "site_pos_x" in df.columns:
        ps = col("site_pos", "xyz")
        R = df[[f"site_R_{i}{j}" for i in range(3) for j in range(3)]].values.reshape(-1, 3, 3)
        wrench = ct + cf                                           # whole rearfoot subtree (talus + forefoot)
        M_s = wrench[:, :3] + np.cross(pc - ps, wrench[:, 3:])
        out["site"] = np.einsum("nji,nj->ni", R, M_s)[:, 2]        # z of the site frame (sagittal, "+2" convention)
    return out


def spike_regression(df, rec, k, target, sp, w=1):
    """Which signals explain the spike residual of the target (only at/around spike samples)?"""
    I = float(df.hinge_dof_M0.iloc[0])
    cand = {"qfrc_constraint": df.qfrc_constraint.values, "qfrc_passive": df.qfrc_passive.values,
            "qfrc_applied": df.qfrc_applied.values, "I*qacc_hinge": I * df.qacc_hinge.values,
            "contact moment about hinge": rec["hinge"]}
    if "site" in rec:
        cand["contact moment about ankle site"] = rec["site"]
    y = residual(df[target].values, k)
    X = np.column_stack([residual(v, k) for v in cand.values()])
    idx = np.where(widen(np.isin(np.arange(len(df)), sp), w))[0]
    for j, name in enumerate(cand):
        r = np.corrcoef(X[idx, j], y[idx])[0, 1]
        print(f"  {name:34s} corr = {r:+.2f}  R2 = {r ** 2:.2f}  (mean |spike residual|: {np.abs(X[idx, j]).mean():.2f} Nm)")
    coef = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
    r2 = 1 - np.sum((y[idx] - X[idx] @ coef) ** 2) / np.sum((y[idx] - y[idx].mean()) ** 2)
    print(f"  all together: R2 = {r2:.2f}")


def lag_test(df, max_lag=2):
    """Which state does the logged qfrc_applied belong to? lag 0 = same sample, lag 1 = one control step earlier."""
    app, exp = df.qfrc_applied.values, df.tau_applied_expected.values
    out = {}
    for L in range(max_lag + 1):
        e = np.r_[np.full(L, np.nan), exp[: len(exp) - L]]
        out[L] = float(np.sqrt(np.nanmean((app - e) ** 2)))
    return out

def cause_table(masks, sp, stance):
    """Share of spikes vs share of STANCE samples (swing has no contact and cannot show spikes)."""
    sp_st = np.intersect1d(sp, np.where(stance)[0])
    print(f"  {len(sp_st)} of {len(sp)} spikes lie in the stance phase; stance = {stance.mean() * 100:.0f} % of the samples")
    rows = []
    for name, m in masks.items():
        in_sp = m[sp_st].mean() * 100 if len(sp_st) else np.nan
        base = m[stance].mean() * 100
        rows.append({"cause": name, "in_spikes_%": in_sp, "baseline_stance_%": base,
                     "lift": in_sp / base if base > 0 else np.nan})
    return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


def timing_report(df, k, target, sp, stance):
    """Correlation of |moment residual| and |theta_dot residual| over stance samples only."""
    a = np.abs(residual(df[target].values, k))
    b = np.abs(residual(df.theta_dot.values, k))
    n = len(a)
    for L in (-2, -1, 0, 1, 2):
        i, j = (np.arange(0, n - L), np.arange(L, n)) if L >= 0 else (np.arange(-L, n), np.arange(0, n + L))
        ok = stance[i] & stance[j]
        print(f"  lag {L:+d}: corr = {np.corrcoef(a[i][ok], b[j][ok])[0, 1]:+.2f}")
    r = residual(df[target].values, k)
    s = set(sp.tolist())
    pairs = [(i, i + 1) for i in s if i + 1 in s]
    if pairs:
        print(f"  {len(pairs)} adjacent spike pairs, {np.mean([r[i] * r[j] < 0 for i, j in pairs]) * 100:.0f} % with opposite sign")

# def timing_report(df, k, target, sp):
#     """Moment spike vs theta_dot kink: lead/lag correlation and sign alternation of adjacent spikes."""
#     a = np.abs(residual(df[target].values, k))
#     b = np.abs(residual(df.theta_dot.values, k))
#     n = len(a)
#     for L in (-2, -1, 0, 1, 2):
#         x, y = (a[: n - L], b[L:]) if L >= 0 else (a[-L:], b[: n + L])
#         print(f"  lag {L:+d}: corr(|moment residual|(t), |theta_dot residual|(t{L:+d})) = {np.corrcoef(x, y)[0, 1]:+.2f}")
#     print("  (peak at lag > 0: theta_dot kink comes AFTER the moment spike; peak at 0: not resolvable at this sampling)")
#     r = residual(df[target].values, k)
#     s = set(sp.tolist())
#     pairs = [(i, i + 1) for i in s if i + 1 in s]
#     if pairs:
#         opp = np.mean([r[i] * r[j] < 0 for i, j in pairs])
#         print(f"  {len(pairs)} adjacent spike pairs, {opp * 100:.0f} % with opposite sign "
#               f"(close to 100 % = zig-zag at the Nyquist frequency)")

def stiffness_report(df):
    th, tau = df.theta_rad.values, df.tau_law.values
    I = float(df.hinge_dof_M0.iloc[0])
    dt_sub = float(df.sim_dt.iloc[0])
    dt_ctrl = float(np.median(np.diff(df.sim_time.values)))
    print(f"  physics dt = {dt_sub * 1e3:.2f} ms | control dt = {dt_ctrl * 1e3:.2f} ms "
          f"(Nyquist {0.5 / dt_ctrl:.0f} Hz) | hinge inertia dof_M0 = {I:.5f} kg m^2")
    if not np.isfinite(I) or I <= 0:
        print("  (no valid hinge inertia -> skip)")
        return
    c = -np.polyfit(df.theta_dot.values, df.tau_mj_damp.values, 1)[0]
    for name, m in (("heel (theta<0)", th < 0), ("keel (theta>0)", th > 0)):
        if m.sum() < 10:
            continue
        k = -np.polyfit(th[m], tau[m], 1)[0]
        wn = np.sqrt(k / I)
        c_eff = c - k * dt_ctrl / 2            # stale torque (zero-order hold) acts like a delay of dt/2
        print(f"  {name}: k_eff = {k:7.1f} Nm/rad -> f_n = {wn / 2 / np.pi:5.1f} Hz | w*dt_physics = {wn * dt_sub:4.2f} | "
              f"w*dt_control = {wn * dt_ctrl:4.2f}")
        print(f"      MuJoCo damping c = {c:.2f} -> zeta = {c / (2 * np.sqrt(k * I)):.2f} | with stale torque: "
              f"c_eff = {c_eff:.2f} -> zeta_eff = {c_eff / (2 * np.sqrt(k * I)):.2f}")
    print("  Rule of thumb: w*dt > ~2 = explicit integration unstable, > ~0.5 = poorly resolved.")
# def stiffness_report(df):
#     th, tau = df.theta_rad.values, df.tau_law.values
#     I = float(df.hinge_dof_M0.iloc[0])
#     dt_sub = float(df.sim_dt.iloc[0])
#     dt_ctrl = float(np.median(np.diff(df.sim_time.values)))
#     print(f"  physics dt = {dt_sub * 1e3:.2f} ms | control dt = {dt_ctrl * 1e3:.2f} ms "
#           f"(Nyquist {0.5 / dt_ctrl:.0f} Hz) | hinge inertia dof_M0 = {I:.5f} kg m^2")
#     if not np.isfinite(I) or I <= 0:
#         print("  (no valid hinge inertia -> skip)")
#         return
#     k = np.nan
#     for name, m in (("heel (theta<0)", th < 0), ("keel (theta>0)", th > 0)):
#         if m.sum() < 10:
#             continue
#         k = -np.polyfit(th[m], tau[m], 1)[0]
#         wn = np.sqrt(k / I)
#         print(f"  {name}: k_eff = {k:8.1f} Nm/rad -> f_n = {wn / 2 / np.pi:6.1f} Hz | "
#               f"w*dt_physics = {wn * dt_sub:5.2f} | w*dt_control = {wn * dt_ctrl:5.2f}")
#     c = -np.polyfit(df.theta_dot.values, df.tau_mj_damp.values, 1)[0]
#     if np.isfinite(k):
#         print(f"  MuJoCo damping c = {c:.2f} Nm s/rad -> damping ratio zeta = {c / (2 * np.sqrt(k * I)):.3f}")
#     print("  Rule of thumb: w*dt > ~2 = explicit integration unstable, > ~0.5 = poorly resolved.")


# ------------------------------------------------------------------ plots
def plot_rows(df, sl, sp, target, rec, path, title):
    t = df.step.values
    s_in = sp[(sp >= sl.start) & (sp < sl.stop)]
    fig, ax = plt.subplots(5, 1, figsize=(14, 15), sharex=True)
    fig.suptitle(title)

    ax[0].plot(t[sl], df[target].values[sl], lw=.8, label=target)
    ax[0].plot(t[s_in], df[target].values[s_in], "r.", label="spikes")
    ax[0].set_ylabel("Moment [Nm]"); ax[0].legend(loc="upper right")

    for c in COMPONENTS:
        ax[1].plot(t[sl], df[c].values[sl], lw=.8, label=c)
    ax[1].plot(t[sl], df.hinge_moment_sensor.values[sl], "k--", lw=.8, label="hinge sensor")
    ax[1].set_ylabel("hinge DOF [Nm]"); ax[1].legend(loc="upper right", fontsize=7)

    ax[2].plot(t[sl], np.rad2deg(df.theta_rad.values[sl]), lw=.8)
    for lim in (df.hinge_lo_rad.iloc[0], df.hinge_hi_rad.iloc[0]):
        ax[2].axhline(np.rad2deg(lim), ls=":", c="k")
    ax[2].axhline(0, ls="--", c="gray", lw=.6)
    ax[2].set_ylabel("theta [deg]")

    ax[3].plot(t[sl], df.fz_rear.values[sl], lw=.8, label="Fz talus_r (heel)")
    ax[3].plot(t[sl], df.fz_fore.values[sl], lw=.8, label="Fz forefoot")
    ax[3].set_ylabel("Fz [N]"); ax[3].legend(loc="upper left", fontsize=7)
    twin = ax[3].twinx()
    twin.step(t[sl], df.ncon_heel.values[sl], where="mid", c="C2", lw=.8, label="contacts heel")
    twin.step(t[sl], df.ncon_toe.values[sl], where="mid", c="C3", lw=.8, label="contacts toe")
    twin.set_ylabel("active contacts"); twin.legend(loc="upper right", fontsize=7)

    ax[4].plot(t[sl], df.hinge_moment_sensor.values[sl], lw=.8, label="hinge sensor")
    ax[4].plot(t[sl], rec["hinge"][sl], lw=.8, label="contact moment about hinge (forefoot cfrc_ext)")
    if "site" in rec:
        ax[4].plot(t[sl], df.ankle_sensor_moment.values[sl], lw=.8, label="ankle sensor (prosthetic_ankle_r)")
        ax[4].plot(t[sl], rec["site"][sl], lw=.8, label="contact moment about ankle site")
    ax[4].set_ylabel("Moment [Nm]"); ax[4].set_xlabel("step"); ax[4].legend(loc="upper right", fontsize=7)

    for a in ax:
        a.grid(True)
        for s in s_in:
            a.axvline(t[s], color="r", alpha=.15, lw=.8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_context(df, sl, sp, kinks, target, sock_info, path):
    """Ankle angle, socket joint position and moment stacked on one x axis, with contact events."""
    t = df.step.values
    sel = np.arange(len(df))[sl]
    sp_w, kk = np.intersect1d(sp, sel), np.intersect1d(kinks, sel)
    theta_deg = np.rad2deg(df.theta_rad.values)

    fig, ax = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    ax[0].plot(t[sel], theta_deg[sel], lw=.8, label="ankle angle (ESR hinge)")
    ax[0].plot(t[kk], theta_deg[kk], "^", c="C1", ms=4, label="theta_dot outliers (kinks)")
    for lim in (df.hinge_lo_rad.iloc[0], df.hinge_hi_rad.iloc[0]):
        ax[0].axhline(np.rad2deg(lim), ls=":", c="k")
    ax[0].axhline(0, ls="--", c="gray", lw=.6)
    ax[0].set_ylabel("ankle angle [deg]")

    if sock_info is not None:
        sock, scale, unit = sock_info
        v = df[sock].values * scale
        ax[1].plot(t[sel], v[sel], lw=.8, label=sock)
        if f"{sock}_lo" in df.columns:
            lo, hi = df[f"{sock}_lo"].iloc[0] * scale, df[f"{sock}_hi"].iloc[0] * scale
            ax[1].axhspan(lo, hi, color="g", alpha=.08, label="allowed range")
            ax[1].axhline(lo, ls=":", c="k"); ax[1].axhline(hi, ls=":", c="k")
            viol = np.maximum(lo - v, 0) + np.maximum(v - hi, 0)
            out = np.intersect1d(np.where(viol > 0)[0], sel)
            ax[1].plot(t[out], v[out], ".", c="r", ms=3, label="outside range")
        ax[1].set_ylabel(f"{sock} [{unit}]"); ax[1].legend(loc="upper right")

    ax[2].plot(t[sel], df[target].values[sel], lw=.8, label=target)
    ax[2].plot(t[sp_w], df[target].values[sp_w], "r.", label="spikes")
    ax[2].set_ylabel("moment [Nm]"); ax[2].set_xlabel("step"); ax[2].legend(loc="upper right")
    twin = ax[2].twinx()                                   # contact points of the toe box (flicker)
    twin.step(t[sel], df.ncon_toe.values[sel], where="mid", c="m", lw=.7, alpha=.6)
    twin.set_ylabel("toe contact points", color="m")

    for a in ax:
        a.grid(True)
        for s in sp_w:
            a.axvline(t[s], color="r", alpha=.12, lw=.8)

    # heel/toe contact on/off events as vertical lines in all panels
    styles = {"heel on": ("g", "-"), "heel off": ("g", ":"), "toe on": ("m", "-"), "toe off": ("m", ":")}
    for name, idx in contact_events(df).items():
        idx = idx[(idx >= sl.start) & (idx < sl.stop)]
        c, ls = styles[name]
        for n_, i in enumerate(idx):
            for a in ax:
                a.axvline(t[i], color=c, ls=ls, lw=1.0, alpha=.7,
                          label=name if (n_ == 0 and a is ax[0]) else None)
    ax[0].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_spectrum(df, target, path):
    fs = 1.0 / np.median(np.diff(df.sim_time.values))
    fig, ax = plt.subplots(figsize=(9, 4))
    for col in (target, "theta_rad"):
        v = df[col].values - df[col].values.mean()
        f, P = welch(v, fs=fs, nperseg=min(256, len(df)))
        ax.semilogy(f, P / P.max(), label=col)
    ax.set_xlabel(f"frequency [Hz] (sampled at control rate, Nyquist = {fs / 2:.0f} Hz)")
    ax.set_ylabel("normalized PSD"); ax.legend(); ax.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)

def plot_causes(table, path):
    fig, ax = plt.subplots(figsize=(10, 5))
    y = np.arange(len(table))
    ax.barh(y - .2, table["in_spikes_%"], .4, label="share of spikes in stance [%]")
    ax.barh(y + .2, table["baseline_stance_%"], .4, label="share of all stance samples [%]")
    ax.set_yticks(y); ax.set_yticklabels(table["cause"], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("% of samples that coincide with the cause"); ax.legend(); ax.grid(axis="x", alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


def contact_events(df):
    """Rising/falling edges of heel- and toe-box contact (indices into df)."""
    out = {}
    for name, col in (("heel", "ncon_heel"), ("toe", "ncon_toe")):
        d = np.diff((df[col].values > 0).astype(int))
        out[f"{name} on"] = np.where(d == 1)[0] + 1
        out[f"{name} off"] = np.where(d == -1)[0] + 1
    return out

def stance_phase(df, thr_n=50.0, min_len=5):
    """Stance phase in % per sample (NaN outside stance)."""
    g = df.grf_right.values > thr_n
    d = np.diff(np.r_[0, g.astype(int), 0])
    phase = np.full(len(g), np.nan)
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if b - a >= min_len:
            phase[a:b] = (np.arange(a, b) - a) / (b - a) * 100
    return phase

def stance_phase_report(df, sp, out_path, thr_n=50.0, min_len=5, nbins=10):
    """Where in the stance phase do the spikes occur? (rate = spikes / samples in that bin)"""
    g = df.grf_right.values > thr_n
    d = np.diff(np.r_[0, g.astype(int), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    phase = np.full(len(g), np.nan)
    is_sp = np.zeros(len(g), dtype=bool)
    is_sp[sp] = True
    rows = []
    for a, b in zip(starts, ends):
        if b - a < min_len:
            continue
        phase[a:b] = (np.arange(a, b) - a) / (b - a) * 100
        rows.append({"first step": int(df.step[a]), "duration [samples]": int(b - a), "spikes": int(is_sp[a:b].sum())})
    ok = ~np.isnan(phase)
    bins = np.linspace(0, 100, nbins + 1)
    n_all, _ = np.histogram(phase[ok], bins)
    n_sp, _ = np.histogram(phase[ok & is_sp], bins)
    rate = np.where(n_all > 0, n_sp / np.maximum(n_all, 1) * 100, np.nan)
    mean_rate = (is_sp & ok).sum() / max(ok.sum(), 1) * 100
    print(f"  {int((is_sp & ok).sum())} of {len(sp)} spikes in a stance phase; mean spike rate in stance {mean_rate:.1f} %")
    for lo, hi, r_, n in zip(bins[:-1], bins[1:], rate, n_sp):
        print(f"    stance {lo:3.0f}-{hi:3.0f} %: {r_:5.1f} % of the samples  ({n} spikes)")
    print(pd.DataFrame(rows).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(0.5 * (bins[:-1] + bins[1:]), rate, width=100 / nbins * 0.9)
    ax.axhline(mean_rate, color="k", ls="--", label="mean over the stance phase")
    ax.set_xlabel("stance phase [%] (grf_right > threshold)")
    ax.set_ylabel("spike rate [%]")
    ax.legend(); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close(fig)


def window_correlations(df, k, target, window):
    """Spearman correlation of |spike residual| with candidate signals, only inside the window."""
    y = np.abs(residual(df[target].values, k))
    d = lambda c: np.abs(np.r_[0.0, np.diff(df[c].values)])
    cand = {"Fz forefoot (load level)": df.fz_fore.values,
            "|moment| level (smoothed)": np.abs(medfilt(df[target].values, 9)),
            "|dFz forefoot|": d("fz_fore"),
            "toe contact points": df.ncon_toe.values,
            "|d toe contact points|": d("ncon_toe"),
            "|theta_dot|": np.abs(df.theta_dot.values),
            "|qacc_hinge|": np.abs(df.qacc_hinge.values),
            "|qfrc_constraint|": np.abs(df.qfrc_constraint.values)}
    for c in df.columns:
        if c.startswith("socket_") and not c.endswith(("_lo", "_hi")):
            cand[f"|d {c}|"] = d(c)
    rows = [(n, pd.Series(y[window]).corr(pd.Series(np.asarray(v, float)[window]), method="spearman"))
            for n, v in cand.items()]
    for n, rho in sorted(rows, key=lambda r: -abs(r[1]) if np.isfinite(r[1]) else 0):
        print(f"  {n:34s} rho = {rho:+.2f}")


def lever_arm_report(df, k, rec, sp, window, fmin=100.0):
    """Effective lever arm x = M_contact / Fz (forefoot, about the hinge). Do spikes come from jumps of x?"""
    fz = df.fz_fore.values
    ok = window & (fz > fmin)
    lever = np.where(fz > fmin, rec["hinge"] / np.maximum(fz, fmin) * 100.0, 0.0)      # cm
    r_lever, r_fz = np.abs(residual(lever, k)), np.abs(residual(fz, k))
    r_m = np.abs(residual(rec["hinge"], k))
    is_sp = np.zeros(len(df), dtype=bool)
    is_sp[sp] = True
    a, b = ok & is_sp, ok & ~is_sp
    print(f"  samples with Fz_fore > {fmin:.0f} N inside the window: {int(ok.sum())} ({int(a.sum())} spikes)")
    print(f"  lever arm  : median |jump| {np.median(r_lever[a]):.2f} cm at spikes vs {np.median(r_lever[b]):.2f} cm elsewhere")
    print(f"  Fz forefoot: median |jump| {np.median(r_fz[a]):.1f} N at spikes vs {np.median(r_fz[b]):.1f} N elsewhere")
    print(f"  Spearman of |moment jump| with |lever jump| = {pd.Series(r_m[ok]).corr(pd.Series(r_lever[ok]), method='spearman'):+.2f}, "
          f"with |Fz jump| = {pd.Series(r_m[ok]).corr(pd.Series(r_fz[ok]), method='spearman'):+.2f}")
    print(f"  median lever arm {np.median(lever[ok]):.1f} cm, median Fz {np.median(fz[ok]):.0f} N")

# ------------------------------------------------------------------ main
def main():
    args = parse_args()
    assert args.k % 2 == 1 and args.k >= 3, "--k must be odd and >= 3"
    df = pd.read_csv(args.path)
    df = df.iloc[args.trim: len(df) - args.trim_end].reset_index(drop=True)
    out = os.path.join(os.path.dirname(args.path), "spike_analysis", args.target)
    os.makedirs(out, exist_ok=True)

    n_out = int(np.sum((df.theta_rad < df.hinge_lo_rad.iloc[0]) | (df.theta_rad > df.hinge_hi_rad.iloc[0])))
    if n_out:
        print(f"NOTE: {n_out} samples have theta outside the hinge range (reset at the end of the run?). "
              f"Consider --trim_end.")

    x = df[args.target].values
    sp, res, thr = detect_spikes(x, args.k, args.thr_mad, args.thr_nm)
    print(f"\n{args.target}: {len(sp)} spikes in {len(df)} samples (threshold {thr:.1f} Nm)")
    if len(sp) == 0:
        print("No spikes found -> lower --thr_mad or set --thr_nm.")
        return
    top = sp[np.argsort(-np.abs(res[sp]))][:10]
    print("Largest spikes (step: residual [Nm]):", ", ".join(f"{int(df.step[i])}: {res[i]:+.1f}" for i in top))
    stance = df.grf_right.values > 50.0

    # [1] coincident causes
    print("\n[1] Which events coincide with spikes? (lift > 2 and share > 30 % = suspicious)")
    causes = cause_table(candidate_masks(df, args.k, args.w), sp, stance) #causes = cause_table(candidate_masks(df, args.k, args.w), sp)
    print(causes.round(2).to_string(index=False))
    causes.to_csv(os.path.join(out, "spike_causes.csv"), index=False)
    plot_causes(causes, os.path.join(out, "spike_causes.png"))

    window = (stance_phase(df) >= 40) & (stance_phase(df) <= 80)
    print("\n[1b] Same table, but baseline = stance phase 40-80 % only (where the spikes are)")
    print(cause_table(candidate_masks(df, args.k, args.w), sp, window).round(2).to_string(index=False))

    # [2] which signal carries the spike
    print("\n[2] Which signal carries the spike? (mean absolute spike residual)")
    comps = component_table(df, sp, args.k, args.target)
    print(comps.round(2).to_string(index=False))
    comps.to_csv(os.path.join(out, "spike_components.csv"), index=False)

    # [3] checks
    print("\n[3] Checks")
    rec = contact_moments(df)
    sensor = df.hinge_moment_sensor.values
    fit_report("hinge sensor vs spring torque (passive+applied+actuator)", sensor,
               df[["qfrc_passive", "qfrc_applied", "qfrc_actuator"]].sum(axis=1).values)
    fit_report("passive+applied vs desired total torque (law + MuJoCo damping)",
               (df.qfrc_passive + df.qfrc_applied).values, (df.tau_law + df.tau_mj_damp).values)
    fit_report("qfrc_constraint vs contact moment about hinge (+1 expected)", df.qfrc_constraint.values, rec["hinge"])
    print("  (the contact moments come from cfrc_ext; sensor vs contact moment = -1 holds nearly by construction)")
    print("\n[3b] Which signal explains the spike residuals of the target?")
    spike_regression(df, rec, args.k, args.target, sp, args.w)

    # [4] stale torque?
    print("\n[4] qfrc_applied vs expected value from theta (RMSE [Nm] per lag, lag 1 = previous control step)")
    lags = lag_test(df)
    print("  " + " | ".join(f"lag {L}: {v:.2f}" for L, v in lags.items()))
    best = min(lags, key=lags.get)
    print(f"  best match at lag {best}" + (" -> torque seems to be computed from the previous control step "
                                          "(held constant over the substeps)" if best > 0 else ""))

    # [5] stiffness / numerics
    print("\n[5] Stiffness and time step")
    stiffness_report(df)

    # [6] socket joint
    sock_info = find_socket(df, args.socket)
    print("\n[6] Socket joint")
    socket_report(df, sock_info)

    print("\n[7] Timing: moment spike vs theta_dot kink (stance only)")
    timing_report(df, args.k, args.target, sp, stance)

    print("\n[8] Where in the stance phase do the spikes occur?")
    stance_phase_report(df, sp, os.path.join(out, "spike_stance_phase.png"))

    window = (stance_phase(df) >= 40) & (stance_phase(df) <= 80)
    print("\n[9] Spike amplitude vs candidate signals (Spearman, stance 40-80 % only)")
    window_correlations(df, args.k, args.target, window)
    print("\n[10] Center-of-pressure jumps? (lever arm = contact moment about hinge / Fz forefoot)")
    lever_arm_report(df, args.k, rec, sp, window)
    
    # plots
    sl_all, title = step_slice(df, args.start, args.stop), f"ESR spike analysis - {args.target}"
    plot_rows(df, sl_all, sp, args.target, rec, os.path.join(out, "spike_overview.png"), title)
    kinks, _, _ = detect_spikes(df.theta_dot.values, args.k, 6.0)
    plot_context(df, sl_all, sp, kinks, args.target, sock_info, os.path.join(out, "spike_context.png"))
    s0 = sp[np.argmax(np.abs(res[sp]))]
    sl = slice(max(0, s0 - 15), min(len(df), s0 + 16))
    plot_rows(df, sl, sp, args.target, rec, os.path.join(out, "spike_zoom.png"), title + " (largest spike)")
    plot_spectrum(df, args.target, os.path.join(out, "spectrum.png"))
    print(f"\nSaved plots and tables to {out}")


if __name__ == "__main__":
    main()