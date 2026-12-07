"""
GRF contact and gait events.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, find_peaks

def compute_grf_threshold(body_mass_kg, bw_fraction=0.05):
    """
    Compute GRF threshold as body-weight fraction.
    """
    return bw_fraction * body_mass_kg * 9.81

def smooth_grf(grf_raw):
    """
    Strong GRF smoothing + noise clamp for ESR signals.
    """
    grf_smooth = savgol_filter(grf_raw, 27, 3)
    grf_smooth[grf_smooth < 100] = 0.0
    return grf_smooth

def detect_contact(grf_smooth, threshold):
    """
    Simple contact mask: GRF above threshold.
    """
    return grf_smooth > threshold

def detect_contact_hysteresis(grf_smooth, enter_threshold, exit_threshold):
    """
    Hysteresis contact mask to avoid threshold flicker.
    """
    contact = np.zeros(len(grf_smooth), dtype=bool)
    in_contact = False
    for i, v in enumerate(grf_smooth):
        if not in_contact and v > enter_threshold:
            in_contact = True
        elif in_contact and v < exit_threshold:
            in_contact = False
        contact[i] = in_contact
    return contact

def detect_events(contact):
    """
    Detect heel-strike (HS) and toe-off (TO) from contact transitions.
    """
    hs = np.where(contact[1:] & ~contact[:-1])[0] + 1
    to = np.where(~contact[1:] & contact[:-1])[0] + 1
    return hs, to

def detect_events_kinematic(foot_pos, pelvis_pos, axis=0):
    """
    Kinematic HS/TO detection via foot-pelvis relative motion.
    """
    rel = foot_pos[:, axis] - pelvis_pos[:, axis]
    hs, _ = find_peaks(rel, distance=20)
    to, _ = find_peaks(-rel, distance=20)
    return hs, to


def trim_cycles(hs, to):
    """
    Remove first two and last gait cycle for stability.
    """
    if len(hs) < 4:
        print("WARNING: Not enough cycles to trim.")
        return hs, to

    hs_trim = hs[2:-1]
    to_trim = to[2:-1]

    return hs_trim, to_trim
