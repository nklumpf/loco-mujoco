"""Convert raw rollout signals into physically meaningful joint signals."""

from __future__ import annotations
from typing import Any
import numpy as np

from esr_gait.sim.diagnostics import compute_esr_diagnostic_torques
from esr_gait.analysis.plotting import plot_function


def postprocess_rollout(raw) -> dict[str, Any]:
    d = raw.data
    meta = raw.metadata
    args = type("Args", (), meta["args"])()
    logs = d["logs"]
    ref_logs = d["ref_logs"]
    joint_info = meta["joint_info"]
    is_esr = meta["is_esr"]
    prosthesis_subtype = meta["prosthesis_subtype"]
    esr_model_type = meta["esr_model_type"]
    run_timestamp = meta["run_timestamp"]
    prosthesis_cfg_obj = meta["prosthesis_cfg_obj"]
    ESR_LEVER_ARM = meta["ESR_LEVER_ARM"]
    ESR_HINGE_BASE_STIFFNESS = meta["ESR_HINGE_BASE_STIFFNESS"]
    ESR_HINGE_BASE_DAMPING = meta["ESR_HINGE_BASE_DAMPING"]
    ESR_MODEL_TYPE_RESOLVED = meta["ESR_MODEL_TYPE_RESOLVED"]
    LINEAR_PARAMS = meta["LINEAR_PARAMS"]
    NONLINEAR_PARAMS = meta["NONLINEAR_PARAMS"]
    steps = d["steps"]
    sim_time = d["sim_time"]
    right_foot_mimic_moment = d["right_foot_mimic_moment_log"]
    esr_hinge_log = d["esr_hinge_log"]
    socket_flexion_log = d["socket_flexion_log"]
    socket_flexion_qvel_log = d["socket_flexion_qvel_log"]
    pylon_moment_x_log = d["pylon_moment_x_log"]
    pylon_moment_y_log = d["pylon_moment_y_log"]
    pylon_moment_z_log = d["pylon_moment_z_log"]
    prosthetic_ankle_moment_log = d["prosthetic_ankle_moment_log"]
    grf_left = d["grf_left_log"]
    grf_right = d["grf_right_log"]
    pelvis_pos = d["pelvis_pos_log"]
    foot_left_pos = d["foot_left_pos_log"]
    foot_right_pos = d["foot_right_pos_log"]
    socket_logs = d["socket_logs"]
    esr_forces_log = d["esr_forces_log"]
    lowest_corner_log = d["lowest_corner_log"]

    # =============================================================================
    # Convert recorded data to NumPy arrays
    steps = np.asarray(steps)
    sim_time = np.asarray(sim_time)

    angle_deg = {}
    velocity = {}
    moment = {}
    power = {}
    ref_angle_deg = {}

    for key in joint_info:
        angle_deg[key] = np.rad2deg(np.asarray(logs[key]["angle"]))
        velocity[key] = np.asarray(logs[key]["vel"])
        moment[key] = np.asarray(logs[key]["moment"])
        power[key] = moment[key] * velocity[key]
        ref_angle_deg[key] = np.rad2deg(np.asarray(ref_logs[key]))

    right_foot_mimic_moment = np.asarray(right_foot_mimic_moment)

    if is_esr:
        esr_angle_deg = np.rad2deg(np.asarray(esr_hinge_log["angle"]))
        esr_velocity  = np.asarray(esr_hinge_log["vel"])
        esr_hinge_moment = np.asarray(esr_hinge_log["moment"]) # internal hinge moment, diagnostic only
        esr_hinge_power = esr_hinge_moment * esr_velocity

        angle_deg["ankle_right"] = esr_angle_deg
        velocity["ankle_right"]  = esr_velocity
        moment["ankle_right"]    = esr_hinge_moment # consistent sensor source across subtypes
        power["ankle_right"] = -moment["ankle_right"] * velocity["ankle_right"]
        # No ESR degrees of freedom exist in the reference trajectory
        # ref_angle_deg["ankle_right"] = np.full_like(steps, np.nan, dtype=float)

        # Segment-based (shank/pylon-to-forefoot) ankle angle: hinge rotation PLUS the static socket alignment offset. This is the closer analogue to the clinical "ankle angle" definition (shank segment vs. foot segment) than esr_hinge_r qpos alone. 
        socket_flexion_deg = np.rad2deg(np.asarray(socket_flexion_log))
        ankle_right_segment_angle_deg = esr_angle_deg + socket_flexion_deg

        # Total moment transmitted through the pylon into the socket/residual limb. 
        # Power here is only an APPROXIMATION: it pairs the pylon moment with the hinge's angular velocity, since the hinge is the only rotational DOF available between talus_r and esr_forefoot_r in this model.
        esr_pylon_moment_x = np.asarray(pylon_moment_x_log)
        esr_pylon_moment_y = np.asarray(pylon_moment_y_log)
        esr_pylon_moment_z = np.asarray(pylon_moment_z_log)
        esr_pylon_power = esr_pylon_moment_z * esr_velocity

        # =========================================================================
        # applied-torque reconstruction (tau_ESR, tau_mujoco_spring, tau_applied)
        esr_theta_rad = np.asarray(esr_hinge_log["angle"])  # radians, as logged
        esr_theta_dot_rad = np.asarray(esr_hinge_log["vel"])  # rad/s, as logged
        esr_tau, esr_tau_mujoco_spring, esr_tau_ESR, esr_tau_applied = compute_esr_diagnostic_torques(
            esr_theta_rad, esr_theta_dot_rad, ESR_MODEL_TYPE_RESOLVED, ESR_LEVER_ARM, ESR_HINGE_BASE_STIFFNESS, ESR_HINGE_BASE_DAMPING,
            LINEAR_PARAMS, NONLINEAR_PARAMS)

        # =========================================================================
        # corrected ankle_right angle / moment / power for the prosthesis side
        socket_flexion_qvel_arr = np.asarray(socket_flexion_qvel_log)
        segment_angular_velocity = -(esr_velocity + socket_flexion_qvel_arr)  # rad/s 
        ankle_right_angle_deg_lit = -esr_angle_deg # ankle_right_segment_angle_deg

        prosthetic_ankle_moment = np.asarray(prosthetic_ankle_moment_log)
        used_prosthetic_ankle_sensor = not np.all(np.isnan(prosthetic_ankle_moment))
        if not used_prosthetic_ankle_sensor:
            print("\nWARNING: 'prosthetic_ankle_r_torque_sensor' was not found in this "
                  "model -- ankle_right_moment_corrected falls back to "
                  "right_foot_mimic_torque_sensor (calcn_r location, i.e. NOT the "
                  "pylon-rearfoot socket interface). This is a less accurate proxy "
                  "for the literature ankle moment. Add the new site+sensor to "
                  "MjxSkeletonMuscleProsthesis and re-run for the corrected value.\n")
            ankle_right_moment_corrected = right_foot_mimic_moment.copy()
        else:
            ankle_right_moment_corrected = prosthetic_ankle_moment
        ankle_right_power_corrected = ankle_right_moment_corrected * (-esr_velocity) 

    else:
        angle_deg["ankle_right"] = -angle_deg["ankle_right"]
        velocity["ankle_right"]  = -velocity["ankle_right"]
        moment["ankle_right"] = right_foot_mimic_moment
        power["ankle_right"]  = moment["ankle_right"] * velocity["ankle_right"]
        # direct ESR measured values
        esr_hinge_moment = np.full_like(steps, np.nan, dtype=float)
        esr_hinge_power  = np.full_like(steps, np.nan, dtype=float)
        ankle_right_segment_angle_deg = np.full_like(steps, np.nan, dtype=float)
        # Pylon measurements for ESR
        esr_pylon_moment_x = np.full_like(steps, np.nan, dtype=float)
        esr_pylon_moment_y = np.full_like(steps, np.nan, dtype=float)
        esr_pylon_moment_z = np.full_like(steps, np.nan, dtype=float)
        esr_pylon_power  = np.full_like(steps, np.nan, dtype=float)
        # tau applied
        esr_tau_ESR           = np.full_like(steps, np.nan, dtype=float)
        esr_tau_mujoco_spring = np.full_like(steps, np.nan, dtype=float)
        esr_tau_applied       = np.full_like(steps, np.nan, dtype=float)
        # For SACH, the "corrected" ankle quantities are just the real joint's values
        ankle_right_angle_deg_lit    = angle_deg["ankle_right"]
        ankle_right_moment_corrected = moment["ankle_right"]
        ankle_right_power_corrected  = power["ankle_right"]

    grf_left  = np.asarray(grf_left)
    grf_right = np.asarray(grf_right)

    if is_esr:
        low = np.asarray(lowest_corner_log)
        stance_r = grf_right > 50.0
        stance_l = grf_left > 50.0
        for k, name in enumerate(["heel_r", "toe_r", "heel_l", "toe_l"]):
            z_r = low[stance_r, k] * 1000
            print(f"{name}: lowest corner during right stance [mm]: min {z_r.min():.1f}, 5th percentile {np.percentile(z_r, 5):.1f}")
            z_l = low[stance_l, k] * 1000
            print(f"{name}: lowest corner during left stance [mm]: min {z_l.min():.1f}, 5th percentile {np.percentile(z_l, 5):.1f}")

    pelvis_pos     = np.asarray(pelvis_pos)
    foot_left_pos  = np.asarray(foot_left_pos)
    foot_right_pos = np.asarray(foot_right_pos)

    print("Pelvis position range per axis (x,y,z):", pelvis_pos.max(axis=0) - pelvis_pos.min(axis=0))

    constraint_force = np.asarray(esr_forces_log["constraint"]) if esr_forces_log is not None else np.full(len(steps), np.nan)

    esr_rom = None

    lecomte_min, lecomte_max = -6.0, 14.0

    if is_esr:
        esr_theta_min = angle_deg["ankle_right"].min()
        esr_theta_max = angle_deg["ankle_right"].max()
        esr_rom = esr_theta_max - esr_theta_min


        print("\n" + "=" * 60)
        print("ESR ROM ANALYSIS")
        print("=" * 60)
        print(f"Theta min: {esr_theta_min:.3f} deg")
        print(f"Theta max: {esr_theta_max:.3f} deg")
        print(f"ROM:       {esr_rom:.3f} deg")


        print("\n\nLecomte reference:")
        print(f"  Minimum: {lecomte_min:.1f} deg")
        print(f"  Maximum: {lecomte_max:.1f} deg")
        print(f"  ROM:     {lecomte_max - lecomte_min:.1f} deg")

    print("\n" + "=" * 60)

    print("GRF SANITY CHECK")

    print("=" * 60)

    if args.body_mass_kg is not None:
        expected_weight_n = args.body_mass_kg * 9.81
        mean_total_vertical = float(grf_left.mean() + grf_right.mean())
        ratio = mean_total_vertical / expected_weight_n
        print(f"Mean(left) + Mean(right) vertical GRF: {mean_total_vertical:.1f} N")
        print(f"Expected body weight:                  {expected_weight_n:.1f} N")
        print(f"Ratio:                                 {ratio:.2f}")
        print("A ratio far from ~1.0 suggests the signal is contaminated by "
              "mimic/tracking constraint forces rather than pure ground contact")
    else:
        print("Pass --body_mass_kg to enable this check "
              "(compares mean vertical GRF to expected body weight).")


    # ======= Basic Comparison Plots =======

    JOINT_PAIRS = [
        ("ankle", "Ankle"),
        ("knee", "Knee"),
        ("hip", "Hip"),
    ]

    PLOT_TYPES = [
        ("angle",  angle_deg, "deg"),
        ("moment", moment,    "Nm"),
        ("power",  power,     "W"),
    ]

    for prefix, label in JOINT_PAIRS:

        left_key  = f"{prefix}_left"
        right_key = f"{prefix}_right"

        for plot_type, source_dict, unit in PLOT_TYPES:

            extra_kwargs = {}

            # Nulllinie nur für Powerplots
            if plot_type == "power":
                extra_kwargs["hlines"] = [(0, "--", None)]

            plot_function(
                steps,
                curves=[
                    (source_dict[left_key], "Left / intact"),
                    (source_dict[right_key], "Right / prosthesis"),
                ],
                title=f"{label} Joint {plot_type.capitalize()}",
                ylabel=f"{label} {plot_type} [{unit}]",
                filename=f"{prefix}_{plot_type}.png",
                prosthesis_subtype_=prosthesis_subtype,
                esr_model_type_=esr_model_type,
                run_timestamp_=run_timestamp,
                **extra_kwargs,
            )

    return locals()
