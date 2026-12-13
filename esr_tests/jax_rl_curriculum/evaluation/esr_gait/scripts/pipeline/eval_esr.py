"""
Run the expensive MJX rollout and save raw data + run metadata.
Run like this: 
    python -m esr_gait.scripts.pipeline.eval_esr --path ../outputs/2026-11-16/22-29-13/PPOJax_saved.pkl
"""

import argparse
import json
import os
import copy

from esr_gait.sim.rollout import run_rollout
from esr_gait.sim.postprocess import postprocess_rollout
from esr_gait.analysis.gait import get_plot_dir
from esr_gait.analysis.io import export_raw_data_to_csv, export_esr_diagnostics_csv


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate PPOJax agent with MJX and export raw ESR/SACH gait data.")
    p.add_argument("--path", required=True)
    p.add_argument("--n_steps", type=int, default=1000)
    p.add_argument("--record", action="store_true")
    p.add_argument("--body_mass_kg", type=float, default=None)
    p.add_argument("--socket_pos", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Z"))
    p.add_argument("--socket_ori", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"))
    p.add_argument("--deterministic", action="store_true", help="use the policy mean instead of sampling actions")
    p.add_argument("--hinge_damping", type=float, default=None, help="override ESR_hinge_base_damping [Nm s/rad]")
    p.add_argument("--solver_iterations", type=int, default=None, help="override MuJoCo solver iterations (trained with 4)")
    return p.parse_args()

def main():
    args = parse_args()

    raw = run_rollout(args)
    p = postprocess_rollout(raw)
    m = raw.metadata

    # --- TEMP: symmetry check of foot reference points ---
    import mujoco, numpy as np
    mj_model = m["mj_model"]                      # assumption: a plain mujoco.MjModel
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)          # default qpos0; use your reset pose if that is not symmetric
    def body_xpos(name):
        return mj_data.xpos[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)]
    names = [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(mj_model.nbody)]
    print("foot bodies:", [n for n in names if n and any(k in n for k in ("talus", "calcn", "toes", "esr"))])
    for base in ("talus", "calcn", "toes"):
        try:
            d = body_xpos(f"{base}_r") - body_xpos(f"{base}_l")
            print(f"{base:6s} R-L (world xyz): {np.round(d, 3)}")
        except Exception as e:
            print(base, "failed:", e)
    def xp(n): return mj_data.xpos[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, n)]
    used_right = "talus_r"
    print("used pair  (right - left) x [m]:", round(xp(used_right)[0] - xp("talus_l")[0], 3))
    print("calcn pair (right - left) x [m]:", round(xp("calcn_r")[0] - xp("calcn_l")[0], 3))
    # --- END TEMP ---


    export_kwargs = dict(
        angle_deg=p["angle_deg"],
        moment=p["moment"],
        power=p["power"],
        ref_angle_deg=p["ref_angle_deg"],
        ankle_right_segment_angle_deg=p["ankle_right_segment_angle_deg"],
        ankle_right_angle_deg_lit=p["ankle_right_angle_deg_lit"],
        ankle_right_moment_corrected=p["ankle_right_moment_corrected"],
        ankle_right_power_corrected=p["ankle_right_power_corrected"],
        grf_left=p["grf_left"],
        grf_right=p["grf_right"],
        pelvis_pos=p["pelvis_pos"],
        foot_left_pos=p["foot_left_pos"],
        foot_right_pos=p["foot_right_pos"],
        steps=p["steps"],
        sim_time=p["sim_time"],
        prosthesis_subtype=m["prosthesis_subtype"],
        esr_model_type=m["esr_model_type"],
        run_timestamp=m["run_timestamp"],
        socket_data=p["socket_logs"],
        filename="raw_joint_data.csv")

    if m["is_esr"]:
        export_kwargs.update(
            esr_hinge_moment=p["esr_hinge_moment"],
            esr_hinge_power=p["esr_hinge_power"],
            esr_pylon_moment_x=p["esr_pylon_moment_x"],
            esr_pylon_moment_y=p["esr_pylon_moment_y"],
            esr_pylon_moment_z=p["esr_pylon_moment_z"],
            esr_pylon_power=p["esr_pylon_power"],
            esr_tau_ESR=p["esr_tau_ESR"],
            esr_tau_mujoco_spring=p["esr_tau_mujoco_spring"],
            esr_tau_applied=p["esr_tau_applied"])

    export_raw_data_to_csv(**export_kwargs)

    # same folder as raw_joint_data.csv (single place that builds the path)
    plot_dir = get_plot_dir(m["prosthesis_subtype"], m["esr_model_type"], m["run_timestamp"])
    export_esr_diagnostics_csv(raw, p, plot_dir)      # only for ESR runs, otherwise returns None

    meta = {k:v for k,v in m.items() if k not in {"mj_model", "prosthesis_cfg_obj"}}
    meta_path = os.path.join("plots", m["prosthesis_subtype"], *( [m["esr_model_type"]] if m["prosthesis_subtype"] == "ESR" and m["esr_model_type"] else []), m["run_timestamp"], "run_meta.json")
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"Saved run metadata to {meta_path}")

if __name__ == "__main__":
    main()
