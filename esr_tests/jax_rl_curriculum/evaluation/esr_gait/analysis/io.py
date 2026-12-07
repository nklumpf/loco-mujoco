"""CSV and run-directory I/O."""

import os
import numpy as np
import pandas as pd

from esr_gait.analysis.gait import get_plot_dir

def save_curve_csv(plot_dir, name, x, sim_mean, sim_std=None, lit=None, extra=None, xname="gait_cycle"):
    """
    Saves a comparison curve as a CSV file for pgfplots. The literature curve is interpolated onto the simulation grid; values outside its domain are set to 'nan'.
    """
    out_dir = os.path.join(plot_dir, "plot_data")
    os.makedirs(out_dir, exist_ok=True)
    x = np.asarray(x, dtype=float)
    data = {xname: x, "sim_mean": np.asarray(sim_mean, dtype=float)}
    if sim_std is not None:
        data["sim_lower"] = data["sim_mean"] - np.asarray(sim_std, dtype=float)
        data["sim_upper"] = data["sim_mean"] + np.asarray(sim_std, dtype=float)
    if lit is not None:
        data["literature"] = np.interp(x, lit[0], lit[1], left=np.nan, right=np.nan)
    for key, values in (extra or {}).items():
        data[key] = np.asarray(values, dtype=float)
    pd.DataFrame(data).to_csv(os.path.join(out_dir, f"{name}.csv"),
                              index=False, float_format="%.5g", na_rep="nan")

# =============================================================================
# CSV export -- identical column set for both ESR and SACH runs
def export_raw_data_to_csv(angle_deg, moment, power, ref_angle_deg,
                            ankle_right_segment_angle_deg, 
                            ankle_right_angle_deg_lit,
                            ankle_right_moment_corrected, ankle_right_power_corrected,
                            grf_left, grf_right, pelvis_pos, foot_left_pos, foot_right_pos,
                            steps, sim_time,
                            prosthesis_subtype, esr_model_type, run_timestamp,
                            esr_hinge_moment=None, esr_hinge_power=None,
                            esr_pylon_moment_x=None, esr_pylon_moment_y=None, esr_pylon_moment_z=None, 
                            esr_pylon_power=None,
                            esr_tau_ESR=None, esr_tau_mujoco_spring=None, esr_tau_applied=None,
                            socket_data=None,
                            filename="raw_joint_data.csv"):
    """
    Save all raw data to a CSV file. Columns are generated generically from the joint dicts, so the same column names appear for ESR and SACH runs (ankle_right_* included in both cases).
    socket_data: optional dict {joint_name: qpos array} with the pylon-socket joints (ESR only); each entry is written as its own column (translation in m, rotation in rad).
    """
    data = {"step": steps, "sim_time": sim_time}

    for key in angle_deg:
        data[f"{key}_angle_deg"] = angle_deg[key]
        data[f"{key}_moment"] = moment[key]
        data[f"{key}_power"] = power[key]
        data[f"ref_{key}_angle_deg"] = ref_angle_deg[key]

    # # ESR-only diagnostic columns (NaN for SACH runs)
    # data["esr_hinge_moment"] = esr_hinge_moment_
    # data["esr_hinge_power"]  = esr_hinge_power_
    # # Segment-based (shank/pylon-to-forefoot) ankle angle: hinge + static socket alignment offset.
    # data["ankle_right_segment_angle_deg"] = ankle_right_segment_angle_deg_
    # # Total moment transmitted through the pylon into the socket/residual limb, plus an approximate power
    # data["esr_pylon_moment_x"] = esr_pylon_moment_x_
    # data["esr_pylon_moment_y"] = esr_pylon_moment_y_
    # data["esr_pylon_moment_z"] = esr_pylon_moment_z_
    # data["esr_pylon_power"] = esr_pylon_power_

    # # applied-torque reconstruction
    # data["esr_tau_ESR"] = esr_tau_ESR_
    # data["esr_tau_mujoco_spring"] = esr_tau_mujoco_spring_
    # data["esr_tau_applied"] = esr_tau_applied_
    # Segment-based ankle angle exists for both ESR and SACH
    data["ankle_right_segment_angle_deg"] = ankle_right_segment_angle_deg

    # ESR-only diagnostics
    optional_esr_cols = {
        "esr_hinge_moment": esr_hinge_moment,
        "esr_hinge_power": esr_hinge_power,

        "esr_pylon_moment_x": esr_pylon_moment_x,
        "esr_pylon_moment_y": esr_pylon_moment_y,
        "esr_pylon_moment_z": esr_pylon_moment_z,
        "esr_pylon_power": esr_pylon_power,

        "esr_tau_ESR": esr_tau_ESR,
        "esr_tau_mujoco_spring": esr_tau_mujoco_spring,
        "esr_tau_applied": esr_tau_applied,
    }

    for name, values in optional_esr_cols.items():
        if values is not None:
            data[name] = values

    # moment: prosthetic_ankle sensor if available, else right_foot_mimic fallback)
    data["ankle_right_angle_deg_lit_convention"] = ankle_right_angle_deg_lit
    data["ankle_right_moment_corrected"] = ankle_right_moment_corrected
    data["ankle_right_power_corrected"]  = ankle_right_power_corrected

    data["grf_left"] = grf_left
    data["grf_right"] = grf_right

    data["pelvis_x"], data["pelvis_y"], data["pelvis_z"] = (
        pelvis_pos[:, 0], pelvis_pos[:, 1], pelvis_pos[:, 2])
    data["foot_left_x"], data["foot_left_y"], data["foot_left_z"] = (
        foot_left_pos[:, 0], foot_left_pos[:, 1], foot_left_pos[:, 2])
    data["foot_right_x"], data["foot_right_y"], data["foot_right_z"] = (
        foot_right_pos[:, 0], foot_right_pos[:, 1], foot_right_pos[:, 2])

    # pylon-socket joints (slack / pistoning), e.g. socket_ty_r in m, socket_flexion_r in rad
    if socket_data:
        for name, values in socket_data.items():
            data[name] = np.asarray(values)

    df = pd.DataFrame(data)
    plot_dir = get_plot_dir(prosthesis_subtype, esr_model_type, run_timestamp)
    full_path = os.path.join(plot_dir, filename)
    df.to_csv(full_path, index=False)
    print(f"Saved raw data to {full_path}")

def export_esr_diagnostics_csv(raw, p, plot_dir, filename="esr_diagnostics.csv"):
    """ESR only: Hinge-Kräfte, Kontakte und Geometrie für die Spike-Analyse (scripts/analyze_spikes.py)."""
    m, d = raw.metadata, raw.data
    if not m["is_esr"] or d.get("esr_diag") is None:
        return None
    hl, fl, dg = d["esr_hinge_log"], d["esr_forces_log"], d["esr_diag"]

    data = {
        "step": p["steps"], "sim_time": p["sim_time"],
        "theta_rad": hl["angle"], "theta_dot": hl["vel"], "hinge_moment_sensor": hl["moment"],
        "qfrc_passive": fl["passive"], "qfrc_applied": fl["applied"],
        "qfrc_constraint": fl["constraint"], "qfrc_actuator": fl["actuator"],
        "qacc_hinge": dg["qacc"],
        # Gesetz aus theta rekonstruiert; esr_tau_ESR in postprocess ist tau_total (Gesetz + MuJoCo-Dämpfung)
        "tau_law": p["esr_tau"], "tau_mj_spring": p["esr_tau_mujoco_spring"],
        "tau_mj_damp": p["esr_tau_ESR"] - p["esr_tau"], "tau_applied_expected": p["esr_tau_applied"],
        "fz_rear": d["fz_rear_log"], "fz_fore": d["fz_fore_log"],
        "ncon_heel": d["ncon_heel_log"], "ncon_toe": d["ncon_toe_log"],
        "grf_right": p["grf_right"],
        "ankle_sensor_moment": p["ankle_right_moment_corrected"],
        "pylon_moment_x": p["esr_pylon_moment_x"], "pylon_moment_y": p["esr_pylon_moment_y"],
        "pylon_moment_z": p["esr_pylon_moment_z"],
        # Konstanten (als Spalten, damit die Datei selbstständig ist)
        "hinge_lo_rad": m["hinge_range_rad"][0], "hinge_hi_rad": m["hinge_range_rad"][1],
        "hinge_dof_M0": m["esr_hinge_dof_M0"], "sim_dt": m["sim_dt"],
    }

    def add(prefix, arr, names):
        arr = np.asarray(arr, dtype=float)
        for i, nm in enumerate(names):
            data[f"{prefix}_{nm}"] = arr[:, i]

    add("cfrc_talus", dg["cfrc_talus"], range(6))          # 0-2 Moment, 3-5 Kraft (com-basiert)
    add("cfrc_fore", dg["cfrc_fore"], range(6))
    add("root_com", dg["root_com"], "xyz")
    add("hinge_anchor", dg["hinge_anchor"], "xyz")
    add("hinge_axis", dg["hinge_axis"], "xyz")
    if len(dg["site_pos"]) > 0:
        add("site_pos", dg["site_pos"], "xyz")
        add("site_R", dg["site_xmat"], [f"{i}{j}" for i in range(3) for j in range(3)])

    for name, vals in (p["socket_logs"] or {}).items():                 # Pistoning-DOFs
        data[name] = np.asarray(vals)
    for name, (lo, hi, limited) in m["socket_ranges"].items():
        if limited and hi > lo:
            data[f"{name}_lo"], data[f"{name}_hi"] = lo, hi

    if len(dg.get("toe_contacts", [])) > 0:
        tc = np.asarray(dg["toe_contacts"], dtype=float)                 # (N, 4, 4)
        for j in range(4):
            for k_, nm in enumerate(("x", "y", "z", "dist")):
                data[f"toe_c{j}_{nm}"] = tc[:, j, k_]
                
    pd.DataFrame(data).to_csv(os.path.join(plot_dir, filename), index=False)
    print(f"Saved ESR diagnostics to {os.path.join(plot_dir, filename)}")
    return os.path.join(plot_dir, filename)
