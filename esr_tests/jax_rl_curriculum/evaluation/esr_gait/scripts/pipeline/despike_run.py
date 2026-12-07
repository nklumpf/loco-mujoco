"""
Despiking (+ optional zero-phase low-pass) of all moment/power columns in raw_joint_data.csv, both legs, identical settings.
Writes a NEW run folder, so analyze_run / aggregate_run work unchanged.

    python -m esr_gait.scripts.pipeline.despike_run --path <run>/raw_joint_data.csv                    # median despiking only

    python -m esr_gait.scripts.pipeline.despike_run --path <run>/raw_joint_data.csv --scan             # effect of a low-pass on the peaks (writes nothing)
    
    python -m esr_gait.scripts.pipeline.despike_run --path <run>/raw_joint_data.csv --lowpass_hz 10    # despiking + low-pass
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, medfilt, sosfiltfilt

SCAN_COLS = ["ankle_right_moment", "ankle_left_moment", "ankle_right_power", "ankle_left_power",
             "knee_right_moment", "hip_right_moment"]
WARMUP = 150            # first samples (reset transient) are ignored in the peak statistics


def residual(x, k):
    r = x - medfilt(x, k)
    r[: k // 2] = 0.0                      # medfilt pads with zeros -> edge artefacts
    r[-(k // 2):] = 0.0
    return r


def despike(x, k, thr_mad, passes):
    """Replace samples whose deviation from the running median exceeds the threshold by that median."""
    x = np.asarray(x, dtype=float).copy()
    r = residual(x, k)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    thr = max(thr_mad * mad, 0.02 * np.ptp(x))             # threshold of pass 1 is kept for all passes
    max_res = np.abs(r).max()
    flagged = np.zeros(len(x), dtype=bool)
    for _ in range(passes):
        bad = np.abs(residual(x, k)) > thr
        if not bad.any():
            break
        flagged |= bad
        x[bad] = medfilt(x, k)[bad]
    remaining = int((np.abs(residual(x, k)) > thr).sum())
    return x, int(flagged.sum()), thr, max_res, remaining


def lowpass(x, fs, fc, order):
    """Zero-phase Butterworth low-pass (filtfilt doubles the order)."""
    return sosfiltfilt(butter(order, fc, btype="low", fs=fs, output="sos"), x)


def scan(df, fs, a, cutoffs=(4, 6, 8, 10, 12, 15, 20)):
    print(f"sampling rate {fs:.0f} Hz | peak-to-peak after / before the low-pass (applied after despiking, "
          f"without the first {WARMUP} samples)")
    rows = []
    for fc in cutoffs:
        row = {"cutoff [Hz]": fc}
        for c in SCAN_COLS:
            if c in df.columns:
                x = despike(df[c].values.astype(float), a.k, a.thr_mad, a.passes)[0]
                row[c] = np.ptp(lowpass(x, fs, fc, a.lp_order)[WARMUP:]) / np.ptp(x[WARMUP:])
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True, help="raw_joint_data.csv")
    p.add_argument("--k", type=int, default=5, help="median window (odd); 5 samples = 50 ms")
    p.add_argument("--thr_mad", type=float, default=6.0)
    p.add_argument("--passes", type=int, default=2, help="repeat to catch 3-sample bursts")
    p.add_argument("--lowpass_hz", type=float, default=None, help="optional zero-phase low-pass after despiking")
    p.add_argument("--lp_order", type=int, default=2, help="Butterworth order (effective order doubles)")
    p.add_argument("--scan", action="store_true", help="only print the effect of different cutoffs")
    p.add_argument("--grf_lowpass_hz", type=float, default=None,
                   help="separate low-pass cutoff for grf_left/grf_right (default: GRF not filtered)")
    a = p.parse_args()
    assert a.k % 2 == 1 and a.k >= 3

    run_dir = os.path.dirname(os.path.abspath(a.path))
    if "_despiked" in os.path.basename(run_dir):
        raise SystemExit("This folder is already a despiked run.")
    df = pd.read_csv(a.path)
    fs = 1.0 / np.median(np.diff(df.sim_time.values))
    if a.scan:
        scan(df, fs, a)
        return
    if a.lowpass_hz and a.lowpass_hz >= fs / 2:
        raise SystemExit(f"--lowpass_hz must be below the Nyquist frequency ({fs / 2:.0f} Hz).")

    out_dir = run_dir + "_despiked" + (f"_lp{a.lowpass_hz:g}" if a.lowpass_hz else "")
    os.makedirs(out_dir, exist_ok=True)

    cols = [c for c in df.columns if ("moment" in c or "power" in c) and not c.startswith(("ref_", "esr_tau"))]
    if a.grf_lowpass_hz:
        for c in ("grf_left", "grf_right"):
            if c in df.columns:
                x = df[c].values.astype(float)
                y = lowpass(x, fs, a.grf_lowpass_hz, a.lp_order)
                print(f"{c}: low-pass {a.grf_lowpass_hz:g} Hz, peak-to-peak ratio {np.ptp(y[WARMUP:]) / np.ptp(x[WARMUP:]):.3f}")
                df[c] = y

    rows = []
    for c in cols:
        x = df[c].values.astype(float)
        if not np.isfinite(x).all() or np.ptp(x) == 0:
            continue                                         # e.g. NaN columns of SACH runs
        y, n, thr, max_res, remaining = despike(x, a.k, a.thr_mad, a.passes)
        ratio = np.nan
        if a.lowpass_hz:
            z = lowpass(y, fs, a.lowpass_hz, a.lp_order)
            ratio = np.ptp(z[WARMUP:]) / np.ptp(y[WARMUP:])
            y = z
        df[c] = y
        rows.append({"column": c, "replaced samples": n, "replaced [%]": 100 * n / len(x),
                     "max |residual| [% of range]": 100 * max_res / np.ptp(x),
                     "threshold [% of range]": 100 * thr / np.ptp(x), "remaining above threshold": remaining,
                     "low-pass peak-to-peak ratio": ratio})
    report = pd.DataFrame(rows).sort_values("max |residual| [% of range]", ascending=False)
    print(report.round(2).to_string(index=False))

    df.to_csv(os.path.join(out_dir, "raw_joint_data.csv"), index=False)
    report.to_csv(os.path.join(out_dir, "despike_report.csv"), index=False)
    lp = f", zero-phase Butterworth low-pass {a.lowpass_hz:g} Hz (order {2 * a.lp_order})" if a.lowpass_hz else ""
    print(f"\nWrote {out_dir}\n(median window {a.k} samples, threshold {a.thr_mad} robust SD or 2 % of the range, "
          f"{a.passes} passes{lp})")


if __name__ == "__main__":
    main()