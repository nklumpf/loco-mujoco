"""
MJX/JAX rollout only. No gait-cycle analysis or plotting is defined here.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
import os
import jax
import jax.numpy as jnp
import mujoco
from omegaconf import OmegaConf
from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import PPOJax

# Uncomment the following lines to force JAX to use the CPU instead of GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu" 

# Uncomment the following line to force JAX to use the CPU instead of GPU.
jax.config.update("jax_platform_name", "cpu")

from .diagnostics import (
    find_prosthesis_config, find_mujoco_model, get_joint_qpos_address,
    get_joint_qvel_address, get_sensor_id, get_sensor_adr, get_body_id,
    try_get_sensor_adr, collect_grf_vertical, extract_run_timestamp, box_extent, _id
)


@dataclass
class RawRollout:
    data: dict[str, Any]
    metadata: dict[str, Any]


def run_rollout(args) -> RawRollout:
    """Build the MJX environment, execute the PPO policy, and return raw arrays."""

    run_timestamp = extract_run_timestamp(args.path)
    # if alignment is changed by argument parser
    if any(args.socket_pos) or any(args.socket_ori):
        tag = "_pos" + "_".join(f"{v:g}" for v in args.socket_pos) \
            + "_ori" + "_".join(f"{v:g}" for v in args.socket_ori)
        run_timestamp = run_timestamp + tag
    print(f"Run timestamp for output folder: {run_timestamp}")

    # =============================================================================
    # Load trained agent
    print("\nLoading trained agent...")
    path = args.path
    agent_conf, agent_state = PPOJax.load_agent(path)
    config = agent_conf.config

    # get task factory
    factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
    domain_randomization_type = config.randomization_config["randomization_type"]
    domain_randomization_params = {
        "randomize_prosthesis_dof_damping": False,
        "prosthesis_dof_damping_range": {},
        "randomize_prosthesis_joint_stiffness": False,
        "prosthesis_joint_stiffness_range": {},
        "randomize_prosthesis_body_position": True,
        # fixed alignment offsets from the command line instead of zero ranges:
        "prosthesis_body_position_range": {
            "pylon_socket": {"x": [args.socket_pos[0]] * 2, "z": [args.socket_pos[1]] * 2},
            "talus": {"x": [0.0, 0.0], "z": [0.0, 0.0]},
        },
        # "prosthesis_body_position_range": {
        #     "pylon_socket": {"x": [-0.0, 0.0], "z": [-0.0, 0.0]},
        #     "talus": {"x": [-0.0, 0.0], "z": [-0.0, 0.0]},
        # },
        "randomize_prosthesis_body_orientation": True,
        "prosthesis_body_orientation_range": {
            "pylon_socket": {"x": [args.socket_ori[0]] * 2, "y": [args.socket_ori[1]] * 2, "z": [args.socket_ori[2]] * 2},
            "talus": {"x": [0.0, 0.0], "z": [0.0, 0.0]},
        },
        # "prosthesis_body_orientation_range": {
        #     "pylon_socket": {"x": [-0.0, 0.0], "y": [-0.0, 0.0], "z": [-0.0, 0.0]},
        #     "talus": {"x": [-0.0, 0.0], "z": [-0.0, 0.0]},
        # },
    }

    # create env
    OmegaConf.set_struct(config, False)  # Allow modifications
    config.experiment.env_params["headless"] = True
    config.experiment.env_params["goal_type"] = "GoalTrajMimicv2"  # nicer looking than GoalTrajMimic
    config.experiment.env_params["add_sensors"] = True

    if getattr(args, "solver_iterations", None) is not None:
        opts = dict(config.experiment.env_params.get("model_option_conf", None) or {})
        opts["iterations"] = args.solver_iterations
        config.experiment.env_params["model_option_conf"] = opts
        run_timestamp += f"_it{args.solver_iterations}"

    if getattr(args, "hinge_damping", None) is not None:
        config.experiment.env_params["ESR_hinge_base_damping"] = args.hinge_damping
        run_timestamp += f"_damp{args.hinge_damping:g}"
    deterministic = getattr(args, "deterministic", False)
    if deterministic:
        run_timestamp += "_det"

    print("\nCreating environment...")
    env = factory.make(
        **config.experiment.env_params,
        **config.experiment.task_factory.params,
        domain_randomization_type=domain_randomization_type,
        domain_randomization_params=domain_randomization_params)

    prosthesis_subtype = config.experiment.env_params["prosthesis_subtype"]
    esr_model_type     = config.experiment.env_params.get("ESR_model_type", None)
    is_esr  = (prosthesis_subtype == "ESR")
    is_sach = (prosthesis_subtype == "SACH")

    if is_esr:
        prosthesis_cfg_obj = find_prosthesis_config(env)
        if prosthesis_cfg_obj is None:
            print("WARNING: could not locate the prosthesis config object on the env "
                  "wrapper chain -- falling back to class defaults for ESR torque "
                  "reconstruction (lever arm, stiffness, linear/nonlinear params). "
                  "Double-check these match your actual training config!")

        def _cfg(name, default):
            """
            Read parameter from prosthesis config object or fall back to provided default if not found.
            """
            return getattr(prosthesis_cfg_obj, name, default) if prosthesis_cfg_obj is not None else default

        ESR_LEVER_ARM = _cfg("ESR_lever_arm", 0.128)
        ESR_HINGE_BASE_STIFFNESS = _cfg("ESR_hinge_base_stiffness", 100.0)
        ESR_HINGE_BASE_DAMPING = _cfg("ESR_hinge_base_damping", 7.0)
        ESR_MODEL_TYPE_RESOLVED = _cfg("ESR_model_type", "linear")
        LINEAR_PARAMS = _cfg("linear_params", {"k_heel": 57507.3, "k_keel": 24103.6})
        NONLINEAR_PARAMS = _cfg("nonlinear_params", {
            "heel": {"a": 1781838.2, "b": 32644.4},
            "keel": {"a": 172171.9, "b": 18212.8}})
        print(f"\nResolved ESR params for torque reconstruction: "
              f"lever_arm={ESR_LEVER_ARM}, base_stiffness={ESR_HINGE_BASE_STIFFNESS}, "
              f"model_type={ESR_MODEL_TYPE_RESOLVED}")

    mj_model = find_mujoco_model(env)
    if mj_model is None:
        raise RuntimeError("Could not find the underlying MuJoCo model.")
    print("\nMuJoCo model found.")

    o = mj_model.opt
    print(f"Solver {o.solver} (0=PGS, 1=CG, 2=Newton), iterations={o.iterations}, ls_iterations={o.ls_iterations}, "
          f"tolerance={o.tolerance}, integrator={o.integrator}, cone={o.cone}, impratio={o.impratio}")


    # =============================================================================
    # CHECKS
    #=== check mass of ESR-prosthesis ===
    if is_esr:
        print("\n" + "=" * 60)
        print("BODY MASS CHECK (ESR rearfoot subtree) — checking for double-counted mass")
        for name in ["pylon_socket_r", "talus_r", "calcn_r", "toes_r", "esr_forefoot_r"]:
            bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                print(f"  {name:20s}: not found in model")
                continue
            print(f"  {name:20s}: own mass = {mj_model.body_mass[bid]:.4f} kg, "
                  f"subtree mass = {mj_model.body_subtreemass[bid]:.4f} kg")
        # Expected masses
        expected_rearfoot_mass = getattr(prosthesis_cfg_obj, "ESR_rearfoot_mass", 0.356)
        expected_forefoot_mass = getattr(prosthesis_cfg_obj, "ESR_forefoot_mass", 0.238)
        print(f"\n  Expected from config: rearfoot = {expected_rearfoot_mass:.4f} kg, "
              f"forefoot = {expected_forefoot_mass:.4f} kg")

        leftover_mass = 0.0
        for name in ["calcn_r", "toes_r"]:
            bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                leftover_mass += mj_model.body_mass[bid]
        if leftover_mass > 1e-3:
            print(f"\n  WARNING: calcn_r + toes_r still carry {leftover_mass:.4f} kg of "
                  f"leftover BIOLOGICAL mass on top of the intended ESR masses. This "
                  f"inflates inertial contributions at the prosthetic_ankle_r sensor. "
                  f"Fix: zero their mass/inertia for ESR in add_prosthesis_properties(), "
                  f"e.g. body.mass = 0.0; body.fullinertia = [0]*6 for calcn_r/toes_r "
                  f"when self.prosthesis_subtype == 'ESR'.")
        else:
            print(f"\n  OK: calcn_r + toes_r carry ~0 kg — no leftover biological mass detected.")

    # === All Joints ===
    print("\nJoints in MuJoCo model:")
    for i in range(mj_model.njnt):
        joint_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, i)
        qpos_adr = int(mj_model.jnt_qposadr[i])
        qvel_adr = int(mj_model.jnt_dofadr[i])
        print(f"  ID {i:2d}: {joint_name:30s} qpos={qpos_adr:2d}, qvel={qvel_adr:2d}")

    # === All Sensors ===
    print("\nSensors in MuJoCo model:")
    for i in range(mj_model.nsensor):
        sensor_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, i)
        print(f"  ID {i:2d}: {sensor_name:40s} "
              f"adr={int(mj_model.sensor_adr[i])}, dim={int(mj_model.sensor_dim[i])}")

    #  === Ground Contact Boxes ===
    # Contact box comparison: intact left side vs. ESR right side (geometry only)
    m = mj_model                    
    d0 = mujoco.MjData(m)
    mujoco.mj_resetData(m, d0)
    mujoco.mj_forward(m, d0)

    if is_esr:                    
        for geom, body in [("foot_box_l", "talus_l"), ("toes_box_l", "talus_l"),
                           ("esr_heel_contact_r", "talus_r"), ("esr_toe_contact_r", "talus_r")]:
            ext = box_extent(m, d0, geom)
            if ext is None:
                print(f"{geom}: not found")
                continue
            ref = d0.xpos[_id(m, mujoco.mjtObj.mjOBJ_BODY, body)]
            print(f"{geom:20s} min rel. talus [mm]: {np.round((ext[0] - ref) * 1000)}  "
                  f"max: {np.round((ext[1] - ref) * 1000)}")

        for g in ["esr_heel_contact_r", "esr_toe_contact_r"]:
            gid = _id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            print(g, "half edge lengths [mm]:", np.round(m.geom_size[gid] * 1000, 1))
            print(np.round(d0.geom_xmat[gid].reshape(3, 3), 2))   # columns = local axes in world coordinates
        for b in ["talus_r", "esr_forefoot_r"]:
            print(b, "y [mm]:", round(d0.xpos[_id(m, mujoco.mjtObj.mjOBJ_BODY, b)][1] * 1000, 1))

    # =============================================================================
    # Joint + torque sensor config (sagittal moment = +2 offset in 3D torque sensor).
    # "ankle_right" is a real joint only for SACH; ESR fills this separately for
    # consistent CSV columns across prosthesis types.
    JOINTS_CONFIG = {
        "hip_left":   {"joint": "hip_flexion_l", "torque_sensor": "left_hip_mimic_torque_sensor"},
        "hip_right":  {"joint": "hip_flexion_r", "torque_sensor": "right_hip_mimic_torque_sensor"},
        "knee_left":  {"joint": "knee_angle_l",  "torque_sensor": "left_knee_mimic_torque_sensor"},
        "knee_right": {"joint": "knee_angle_r",  "torque_sensor": "right_knee_mimic_torque_sensor"},
        "ankle_left": {"joint": "ankle_angle_l", "torque_sensor": "left_foot_mimic_torque_sensor"}}
    JOINTS_CONFIG["ankle_right"] = {"joint": "ankle_angle_r", "torque_sensor": "right_foot_mimic_torque_sensor"}

    # Resolve qpos/qvel + torque sensor addresses
    joint_info = {}
    for key, cfg in JOINTS_CONFIG.items():
        joint_info[key] = {
            "qpos_adr": get_joint_qpos_address(mj_model, cfg["joint"]),
            "qvel_adr": get_joint_qvel_address(mj_model, cfg["joint"]),
            "torque_adr": get_sensor_adr(mj_model, get_sensor_id(mj_model, cfg["torque_sensor"]))}
    
    # Unified right-foot torque sensor (used for both ESR/SACH for compatibility)
    right_foot_mimic_torque_adr = get_sensor_adr(
        mj_model, get_sensor_id(mj_model, "right_foot_mimic_torque_sensor"))

    # ESR-specific sensors
    if is_esr:
        esr_hinge_qpos_adr = get_joint_qpos_address(mj_model, "ankle_angle_r")
        esr_hinge_qvel_adr = get_joint_qvel_address(mj_model, "ankle_angle_r")
        esr_hinge_torque_adr = get_sensor_adr(mj_model, get_sensor_id(mj_model, "esr_hinge_site_r_torque_sensor"))
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_angle_r")
        hinge_axis = np.asarray(mj_model.jnt_axis[jid])

    # Socket flexion DOF (offset; used for corrected ankle angle)
    socket_flexion_qpos_adr = get_joint_qpos_address(mj_model, "socket_flexion_r")
    socket_flexion_qvel_adr = get_joint_qvel_address(mj_model, "socket_flexion_r")

    if is_esr:
        # Total pylon-to-socket moment (different from hinge torque)
        pylon_torque_adr = try_get_sensor_adr(mj_model, "pylon_mimic_r_torque_sensor")
        if pylon_torque_adr is None:
            print("NOTE: 'pylon_mimic_r_torque_sensor' not found -- esr_pylon_moment "
                  "will be NaN in the output.")

        # Corrected ankle moment sensor at pylon–rearfoot attachment
        prosthetic_ankle_torque_adr = try_get_sensor_adr(mj_model, "prosthetic_ankle_r_torque_sensor")
        if prosthetic_ankle_torque_adr is None:
            print("NOTE: 'prosthetic_ankle_r_torque_sensor' not found in this model -- "
                  "falling back to right_foot_mimic_torque_sensor for the corrected "
                  "ankle_right moment, with a warning at export time. Add the new "
                  "site+sensor to MjxSkeletonMuscleProsthesis and re-train/re-export "
                  "the model to get the physically correct ankle moment location.")

    # All pylon-socket joints (slack / pistoning DOFs): translation x/y/z and the three rotations.
    # Joint names are tried with and without the "_r" suffix; joints that do not exist are skipped
    # with a note. The dict keys are the joint names as found in the model and become CSV columns.
    SOCKET_JOINT_BASE_NAMES = ["socket_tx", "socket_ty", "socket_tz",
                               "socket_flexion", "socket_adduction", "socket_rotation"]
    socket_qpos_adr = {}
    for base_name in SOCKET_JOINT_BASE_NAMES:
        for candidate in (f"{base_name}_r", base_name):
            try:
                socket_qpos_adr[candidate] = get_joint_qpos_address(mj_model, candidate)
                break
            except RuntimeError:
                continue
        else:
            print(f"NOTE: no joint found for '{base_name}' (tried '{base_name}_r' and '{base_name}') "
                    f"-- it will not be logged.")
    print(f"\nSocket joints logged for the pistoning analysis: {list(socket_qpos_adr)}")

    # -------------------------------------------------------------------------
    # Ground reaction force bodies (heel + forefoot per side; summed for total GRF)
    if is_esr:
        right_bodies = ["talus_r", "esr_forefoot_r"]
        esr_box_gids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, n)
                    for n in ("esr_heel_contact_r", "esr_toe_contact_r", "foot_box_l", "toes_box_l")]
        corner_signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        lowest_corner_log = []
    else:
        right_bodies = ["toes_r", "calcn_r"]

    GRF_BODY_NAMES = {"left": ["toes_l", "calcn_l"], "right": right_bodies}

    grf_body_ids = {
        side: [get_body_id(mj_model, name) for name in names]
        for side, names in GRF_BODY_NAMES.items()}
    
    # Position tracking for step length
    POSITION_BODY_NAMES = {"pelvis": "pelvis", "foot_left": "calcn_l", "foot_right": right_bodies[0]}
    position_body_ids = {key: get_body_id(mj_model, name) for key, name in POSITION_BODY_NAMES.items()}

    # =============================================================================
    # Wrap env, set up policy call
    env = PPOJax._wrap_env(env, config.experiment)
    train_state = agent_state.train_state

    if config.experiment.n_seeds > 1:
        # train_state = jax.tree.map(lambda x: x[0], train_state)
        assert 0 <= args.seed < config.experiment.n_seeds, (f"Seed {args.seed} out of range [0, {config.experiment.n_seeds - 1}]")
        train_state = jax.tree.map(lambda x: x[args.seed], train_state)
        run_timestamp = f"{run_timestamp}/seed{args.seed}"

    n_envs = 1
    rng = jax.random.key(0)
    keys = jax.random.split(rng, n_envs + 1)
    rng = keys[0]
    env_keys = keys[1:]

    def sample_actions(ts, obs, _rng):
        """
        Compute an action from the trained PPO policy. Running observation
        statistics are updated the same way as in PPOJax.play_policy().
        """
        y, updates = agent_conf.network.apply(
            {"params": ts.params, "run_stats": ts.run_stats},
            obs,
            mutable=["run_stats"])
        ts = ts.replace(run_stats=updates["run_stats"])
        pi, _ = y
        # action = pi.sample(seed=_rng)
        action = pi.mode() if deterministic else pi.sample(seed=_rng)   # falls mode() fehlt: pi.mean()
        return action, ts

    print("\nJIT compiling policy...")
    plcy_call = jax.jit(sample_actions)

    obs, env_state = env.reset(env_keys)

    # Time Step
    sim_dt = mj_model.opt.timestep
    print(f"MuJoCo physics timestep: {sim_dt} s")

    # =============================================================================
    # Initialize evaluation data (generic, per joint key)
    steps = []
    sim_time_log = [0.0]

    logs = {key: {"angle": [], "vel": [], "moment": []} for key in joint_info}
    ref_logs = {key: [] for key in joint_info}

    right_foot_mimic_moment_log = []
    esr_hinge_log = {"angle": [], "vel": [], "moment": []} if is_esr else None
    socket_flexion_log = [] if is_esr else None
    socket_flexion_qvel_log = [] if is_esr else None          
    pylon_moment_x_log = [] if is_esr else None
    pylon_moment_y_log = [] if is_esr else None
    pylon_moment_z_log = [] if is_esr else None
    prosthetic_ankle_moment_log = [] if is_esr else None   

    # qpos of every socket joint (translation [m] / rotation [rad]), one list per joint    
    socket_logs = {name: [] for name in socket_qpos_adr} 
    grf_left_log = []
    grf_right_log = []
    pelvis_pos_log = []
    foot_left_pos_log = []
    foot_right_pos_log = []

    esr_forces_log = {
        "constraint": [],
        "passive": [],
        "actuator": [],
        "applied": []
    } if is_esr else None

    if is_esr:
        talus_id    = get_body_id(mj_model, "talus_r")
        forefoot_id = get_body_id(mj_model, "esr_forefoot_r")
        heel_gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "esr_heel_contact_r")
        toe_gid  = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "esr_toe_contact_r")
        hid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_angle_r")
        hinge_lo, hinge_hi = mj_model.jnt_range[hid]
        fz_rear_log, fz_fore_log, ncon_heel_log, ncon_toe_log = [], [], [], []

        root_id = int(mj_model.body_rootid[forefoot_id])          # Referenzpunkt der "com-basierten" cfrc_ext
        ankle_sensor_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "prosthetic_ankle_r_torque_sensor")
        ankle_site_id = int(mj_model.sensor_objid[ankle_sensor_id]) if ankle_sensor_id >= 0 else -1
        esr_diag = {k: [] for k in ("qacc", "cfrc_talus", "cfrc_fore", "root_com",
                                    "hinge_anchor", "hinge_axis", "site_pos", "site_xmat", "toe_contacts")}

    # =============================================================================
    # Evaluation loop
    print("\n" + "=" * 60)
    print("\nStarting evaluation...")

    n_resets = 0
    for i in range(args.n_steps):
        rng, _rng = jax.random.split(rng)

        action, train_state = plcy_call(train_state, obs, _rng)
        action = jnp.atleast_2d(action)

        (obs, reward, absorbing, done, info, env_state) = env.step(env_state, action)
        # counter for falling
        n_resets += int(np.asarray(done).reshape(-1)[0])

        qpos = env_state.data.qpos[0]
        qvel = env_state.data.qvel[0]
        sensordata = env_state.data.sensordata[0]

        # Reference trajectory (GoalTrajMimicv2)
        traj_state = env_state.additional_carry.traj_state
        traj_sample = env.th.traj.data.get(traj_state.traj_no, traj_state.subtraj_step_no, np)
        ref_qpos = traj_sample.qpos

        steps.append(i)
        sim_time_log.append(float(env_state.data.time[0]))

        # Generic joint logging (hip/knee both sides, ankle_left always, ankle_right if SACH)
        REF_SIGN_FLIP_PREFIXES = ("hip", "knee")

        for key, info_ in joint_info.items():
            logs[key]["angle"].append(float(qpos[info_["qpos_adr"]]))
            logs[key]["vel"].append(float(qvel[info_["qvel_adr"]]))
            logs[key]["moment"].append(float(sensordata[info_["torque_adr"] + 2]))

            ref_val = float(ref_qpos[info_["qpos_adr"]])
            if key.startswith(REF_SIGN_FLIP_PREFIXES):
                ref_val = -ref_val
            ref_logs[key].append(ref_val)

        # right_foot_mimic torque -- always logged, used as unified ankle_right moment
        right_foot_mimic_moment_log.append(float(sensordata[right_foot_mimic_torque_adr + 2]))

        # ESR-specific hinge sensors (diagnostic, not used as ankle_right by default)
        if is_esr:
            esr_hinge_log["angle"].append(float(qpos[esr_hinge_qpos_adr]))
            esr_hinge_log["vel"].append(float(qvel[esr_hinge_qvel_adr]))
            esr_hinge_log["moment"].append(float(sensordata[esr_hinge_torque_adr:esr_hinge_torque_adr + 3] @ hinge_axis))
          #  esr_hinge_log["moment"].append(float(sensordata[esr_hinge_torque_adr]))  # dim=1, no +2

            socket_flexion_log.append(float(qpos[socket_flexion_qpos_adr]))
            socket_flexion_qvel_log.append(float(qvel[socket_flexion_qvel_adr]))   

            if pylon_torque_adr is not None:
                pylon_moment_x_log.append(float(sensordata[pylon_torque_adr + 0]))
                pylon_moment_y_log.append(float(sensordata[pylon_torque_adr + 1]))
                pylon_moment_z_log.append(float(sensordata[pylon_torque_adr + 2]))
            else:
                pylon_moment_x_log.append(np.nan)
                pylon_moment_y_log.append(np.nan)
                pylon_moment_z_log.append(np.nan)

            # corrected ankle moment sensor, if present in the model
            if prosthetic_ankle_torque_adr is not None:
                prosthetic_ankle_moment_log.append(float(sensordata[prosthetic_ankle_torque_adr + 2]))
            else:
                prosthetic_ankle_moment_log.append(np.nan)

        if is_esr:
            # DOF-Adresse for ESR-Hinge
            dof_adr = esr_hinge_qvel_adr
        
            # From MJX-Data-Tensor 
            qfrc_c = float(env_state.data.qfrc_constraint[0, dof_adr])
            qfrc_p = float(env_state.data.qfrc_passive[0, dof_adr])
            qfrc_a = float(env_state.data.qfrc_actuator[0, dof_adr])
        
            esr_forces_log["constraint"].append(qfrc_c)
            esr_forces_log["passive"].append(qfrc_p)
            esr_forces_log["actuator"].append(qfrc_a)

        if is_esr:
            esr_forces_log["applied"].append(float(env_state.data.qfrc_applied[0, dof_adr]))

            d = env_state.data
            fz_rear_log.append(float(d.cfrc_ext[0, talus_id, 5]))
            fz_fore_log.append(float(d.cfrc_ext[0, forefoot_id, 5]))

            cg   = np.asarray(d.contact.geom[0])   # (ncon, 2)
            cdst = np.asarray(d.contact.dist[0])
            act  = cdst < 0
            ncon_heel_log.append(int(np.sum(act & ((cg[:, 0] == heel_gid) | (cg[:, 1] == heel_gid)))))
            ncon_toe_log.append(int(np.sum(act & ((cg[:, 0] == toe_gid)  | (cg[:, 1] == toe_gid)))))
            cpos = np.asarray(d.contact.pos[0])                          # (ncon, 3), world coordinates
            rows = np.where(act & ((cg[:, 0] == toe_gid) | (cg[:, 1] == toe_gid)))[0][:4]
            tc = np.full((4, 4), np.nan)
            for j, r_ in enumerate(rows):
                tc[j] = (*cpos[r_], cdst[r_])                            # x, y, z, penetration depth
            esr_diag["toe_contacts"].append(tc)
            
            esr_diag["qacc"].append(float(d.qacc[0, dof_adr]))
            esr_diag["cfrc_talus"].append(np.asarray(d.cfrc_ext[0, talus_id]))
            esr_diag["cfrc_fore"].append(np.asarray(d.cfrc_ext[0, forefoot_id]))
            esr_diag["root_com"].append(np.asarray(d.subtree_com[0, root_id]))
            esr_diag["hinge_anchor"].append(np.asarray(d.xanchor[0, hid]))
            esr_diag["hinge_axis"].append(np.asarray(d.xaxis[0, hid]))
            if ankle_site_id >= 0:
                esr_diag["site_pos"].append(np.asarray(d.site_xpos[0, ankle_site_id]))
                esr_diag["site_xmat"].append(np.asarray(d.site_xmat[0, ankle_site_id]).reshape(-1))

        # all socket joints (slack / pistoning DOFs)
        for name, adr in socket_qpos_adr.items():
            socket_logs[name].append(float(qpos[adr]))

        # Ground reaction force
        grf_left = collect_grf_vertical(env_state.data, grf_body_ids["left"])
        grf_right = collect_grf_vertical(env_state.data, grf_body_ids["right"])
        grf_left_log.append(grf_left)
        grf_right_log.append(grf_right)


        def geom_lowest_z_np(m, gid, xpos, xmat):
            """Tiefster Punkt (Welt-z) eines Geoms; box und capsule."""
            R = xmat[gid].reshape(3, 3)
            c = xpos[gid]
            s = m.geom_size[gid]
            t = m.geom_type[gid]
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                pts = c + (corner_signs * s) @ R.T
                return pts[:, 2].min()
            if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                ends_z = np.array([c[2] + s[1] * R[2, 2], c[2] - s[1] * R[2, 2]])
                return ends_z.min() - s[0]
            return np.nan

        # TODO: TEST
        if is_esr:
            xpos_g = np.asarray(env_state.data.geom_xpos[0])
            xmat_g = np.asarray(env_state.data.geom_xmat[0])
            lowest_corner_log.append(
                [geom_lowest_z_np(mj_model, g, xpos_g, xmat_g) for g in esr_box_gids])
        # if is_esr:
        #     row = []
        #     for gid in esr_box_gids:
        #         R = np.asarray(env_state.data.geom_xmat[0, gid]).reshape(3, 3)
        #         c = np.asarray(env_state.data.geom_xpos[0, gid]) + (corner_signs * mj_model.geom_size[gid]) @ R.T
        #         row.append(c[:, 2].min())
        #     lowest_corner_log.append(row)

        # Pelvis / foot positions
        pelvis_pos_log.append(env_state.data.xpos[0][position_body_ids["pelvis"]].copy())
        foot_left_pos_log.append(env_state.data.xpos[0][position_body_ids["foot_left"]].copy())
        foot_right_pos_log.append(env_state.data.xpos[0][position_body_ids["foot_right"]].copy())

        if args.record:
            env.mjx_render(env_state, record=True)

        if i % 100 == 0:
            if is_esr:
                print(f"Step {i:5d}: ESR theta = {np.rad2deg(esr_hinge_log['angle'][-1]):8.3f} deg")
            else:
                print(f"Step {i:5d}: (no ESR hinge)")

    env.stop()
    print(f"Resets during evaluation (falls/terminations): {n_resets}")

    socket_ranges = {}
    for name in socket_qpos_adr:
        j = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        socket_ranges[name] = (float(mj_model.jnt_range[j][0]), float(mj_model.jnt_range[j][1]),
                               bool(mj_model.jnt_limited[j]))
        
    return RawRollout(
        data={
            "steps": np.asarray(steps),
            "sim_time": np.asarray(sim_time_log[:-1]),
            "logs": logs,
            "ref_logs": ref_logs,
            "right_foot_mimic_moment_log": np.asarray(right_foot_mimic_moment_log),
            "esr_hinge_log": esr_hinge_log,
            "socket_flexion_log": socket_flexion_log,
            "socket_flexion_qvel_log": socket_flexion_qvel_log,
            "pylon_moment_x_log": pylon_moment_x_log,
            "pylon_moment_y_log": pylon_moment_y_log,
            "pylon_moment_z_log": pylon_moment_z_log,
            "prosthetic_ankle_moment_log": prosthetic_ankle_moment_log,
            "socket_logs": socket_logs,
            "grf_left_log": np.asarray(grf_left_log),
            "grf_right_log": np.asarray(grf_right_log),
            "pelvis_pos_log": np.asarray(pelvis_pos_log),
            "foot_left_pos_log": np.asarray(foot_left_pos_log),
            "foot_right_pos_log": np.asarray(foot_right_pos_log),
            "esr_forces_log": esr_forces_log,
            "fz_rear_log": fz_rear_log if is_esr else None,
            "fz_fore_log": fz_fore_log if is_esr else None,
            "ncon_heel_log": ncon_heel_log if is_esr else None,
            "ncon_toe_log": ncon_toe_log if is_esr else None,
            "lowest_corner_log": lowest_corner_log if is_esr else None,
            "esr_diag": esr_diag if is_esr else None,
        },
        metadata={
            "args": vars(args),
            "prosthesis_subtype": prosthesis_subtype,
            "esr_model_type": esr_model_type,
            "is_esr": is_esr,
            "is_sach": is_sach,
            "run_timestamp": run_timestamp,
            "sim_dt": float(sim_dt),
            "mj_model": mj_model,
            "joint_info": joint_info,
            "prosthesis_cfg_obj": prosthesis_cfg_obj if is_esr else None,
            "ESR_LEVER_ARM": ESR_LEVER_ARM if is_esr else None,
            "ESR_HINGE_BASE_STIFFNESS": ESR_HINGE_BASE_STIFFNESS if is_esr else None,
            "ESR_HINGE_BASE_DAMPING": ESR_HINGE_BASE_DAMPING if is_esr else None,
            "ESR_MODEL_TYPE_RESOLVED": ESR_MODEL_TYPE_RESOLVED if is_esr else None,
            "LINEAR_PARAMS": LINEAR_PARAMS if is_esr else None,
            "NONLINEAR_PARAMS": NONLINEAR_PARAMS if is_esr else None,
            "used_prosthetic_ankle_sensor": (prosthetic_ankle_torque_adr is not None) if is_esr else False,
            "n_resets": n_resets,
            "hinge_range_rad": (float(hinge_lo), float(hinge_hi)) if is_esr else None,
            "esr_hinge_dof_M0": float(mj_model.dof_M0[esr_hinge_qvel_adr]) if is_esr else None,  # effektive inertia at Hinge
            "socket_ranges": socket_ranges,
        },
    )