"""
Configuration for gait analysis.

Run metadata and analysis settings are intentionally separate: run metadata describes
what was simulated, while these constants describe how the saved run is analyzed.
"""

import numpy as np
import re

# CONFIG
BODY_MASS_KG = 86.6
NORMALIZE_MOMENT_POWER_BY_MASS = True
# Gait-cycle detection
MIN_PEAK_DISTANCE = 80
MIN_PEAK_PROMINENCE = 5
N_WARMUP_CYCLES = 2
DROP_LAST_CYCLE = True
N_POINTS = 200
# Hip phase shift
HIP_EXTRA_SHIFT = 0
# Diagnostics
RUN_DIAGNOSTICS = True
# GRF
GRF_THRESHOLD_N = 50.0
GRF_THRESHOLD = 120

# Sign conventions
FLIP_SIGN_OVERRIDE = {
    "hip_left_angle_deg": False,
    "hip_right_angle_deg": False,
    "hip_left_power": False,
    "hip_right_power": False,
    "knee_right_moment": False,
    "knee_right_power": False,
}
# Optional per-column phase-shift overrides
PHASE_SHIFT_PERCENT = {}
PHASE_SHIFT = {"knee_l": 0.0, "knee_r": 0.0, "hip_l": 0.0, "hip_r": 0.0}

#--------------------------------------------------------------------------------------
# For sockt moment analysis/pistoning
# Coloring for plots
COLOR_INTACT = "#0072B2"      # blue
COLOR_PROSTHESIS = "#E69F00"  # orange

# label, column name, scale factor to plotted unit, unit, joint range (SI units, from default_socket_joint_ranges)
SOCKET_SIGNALS = [
    ("Translation x",                 "socket_tx",       1e3,           "mm",  (-0.01, 0.01)),
    ("Translation y (pistoning)",     "socket_ty",       1e3,           "mm",  (-0.003, 0.003)),
    ("Translation z",                 "socket_tz",       1e3,           "mm",  (-0.01, 0.01)),
    ("Orientation: flexion/extension", "socket_flexion",   180 / np.pi,   "deg", (-0.174, 0.087)),
    ("Orientation: ab-/adduction",    "socket_adduction", 180 / np.pi,   "deg", (-0.1, 0.1)),
    ("Orientation: rotation",         "socket_rotation",  180 / np.pi,   "deg", (-0.35, 0.35))]

LIMIT_TOLERANCE = 0.02 # a sample counts as "at the limit" if within 2 % of the joint range

def resolve_socket_signals(ranges=None, signals=None):
    """SOCKET_SIGNALS with the joint ranges of the run instead of the defaults.

    ranges: {joint name: (lower, upper, limited)} in SI units (m / rad), from run_meta.json.
    Joint names are compared without case and separators ('socket_ty_r' matches 'socket_ty').
    Signals without a match (or joints without a limit) keep the default range.
    """
    signals = signals or SOCKET_SIGNALS
    if not ranges:
        return list(signals)
    norm = lambda s: re.sub(r"[^0-9a-z]", "", str(s).lower())
    out = []
    for label, col, scale, unit, (lo, hi) in signals:
        match = next((v for k, v in ranges.items()
                      if norm(k).startswith(norm(col)) or norm(col).startswith(norm(k))), None)
        if match is not None and (len(match) < 3 or match[2]):
            new = (float(match[0]), float(match[1]))
            if max(abs(new[0] - lo), abs(new[1] - hi)) > 1e-9:
                print(f"{label}: joint range of this run [{new[0] * scale:.2f}, {new[1] * scale:.2f}] {unit} "
                      f"(default [{lo * scale:.2f}, {hi * scale:.2f}])")
            lo, hi = new
        out.append((label, col, scale, unit, (lo, hi)))
    return out