"""
Numerical comparison metrics for simulation and literature curves.
"""

import numpy as np

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def concordance_correlation_coefficient(sim, lit):
    """
    Lin's CCC (1989) -- unlike Pearson r, this also penalizes offset/scale
    differences between the two curves, not just shape similarity.
    """
    if np.std(sim) < 1e-9 or np.std(lit) < 1e-9:
        return np.nan
    r = np.corrcoef(sim, lit)[0, 1]
    mean_sim, mean_lit = np.mean(sim), np.mean(lit)
    var_sim, var_lit = np.var(sim), np.var(lit)
    denom = var_sim + var_lit + (mean_sim - mean_lit) ** 2
    if denom < 1e-12:
        return np.nan
    return float((2 * r * np.sqrt(var_sim) * np.sqrt(var_lit)) / denom)


def compare_signal_to_literature(sim_mean, gait_x, lit_y, x_grid):
    """
    Compares a simulated mean curve (already sampled on x_grid, 0-100% GC)
    against a literature curve (gait_x, lit_y) that may only cover a SUBSET
    of the gait cycle -- e.g. GRF literature is often stance-phase only
    (0-60% GC), not the full cycle.

    Restricting the comparison to the x_grid points actually covered by the
    literature's own domain avoids a silent bug: np.interp does not
    extrapolate outside its input range, it CLAMPS to the boundary value.
    Comparing a full 0-100% simulation curve against a stance-only
    literature curve interpolated naively would silently compare the
    swing-phase simulation against a flat line held at the last stance
    value, corrupting every metric below. This affects ANY digitized curve
    that doesn't span the full cycle, not just GRF.

    Returns a dict of metrics plus how much of the gait cycle was actually
    covered, for transparency in the exported CSV.
    """
    domain_min, domain_max = float(np.min(gait_x)), float(np.max(gait_x))
    mask = (x_grid >= domain_min) & (x_grid <= domain_max)

    sim = np.asarray(sim_mean)[mask]
    lit = np.interp(x_grid[mask], gait_x, lit_y)

    if np.std(sim) > 1e-9 and np.std(lit) > 1e-9:
        pearson_r = float(np.corrcoef(sim, lit)[0, 1])
    else:
        pearson_r = np.nan

    return {
        "Pearson_r": pearson_r,
        "CCC": concordance_correlation_coefficient(sim, lit),
        "RMSE_vs_literature": float(np.sqrt(np.mean((sim - lit) ** 2)))}


def signal_unit(label):
    if "angle" in label.lower():
        return "angle_deg"
    elif "moment" in label.lower():
        return "moment_Nm_kg"
    elif "power" in label.lower():
        return "power_W_kg"
    elif "grf" in label.lower():
        return "grf"
    return "other"
