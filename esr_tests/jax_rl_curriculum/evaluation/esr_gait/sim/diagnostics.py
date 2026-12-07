"""Model/debug diagnostics and low-level MuJoCo helpers."""

import re
import datetime
import numpy as np
import mujoco


def extract_run_timestamp(checkpoint_path):
    """
    Extract a date_time identifier from a checkpoint path shaped like
    'outputs/2026-09-12/07-15-31/PPOJax_saved.pkl' -> '2026-09-12/07-15-31'.
    Falls back to the current time if the expected pattern isn't found.
    """
    match = re.search(r"(\d{4}-\d{2}-\d{2})/(\d{2}-\d{2}-\d{2})", str(checkpoint_path))
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    fallback = datetime.datetime.now().strftime("%Y-%m-%d/%H-%M-%S")
    print(f"WARNING: could not parse date/time from checkpoint path "
          f"'{checkpoint_path}', falling back to current time '{fallback}'.")
    return fallback


def find_prosthesis_config(obj):
    """
    Recursively search env wrappers to locate the actual ESR prosthesis config object, identified by ESR-specific attributes.
    """
    visited = set()

    def search(x):
        """
        Helper: depth-first search through wrapper attributes to find an object containing ESR parameters.
        """
        if x is None or id(x) in visited:
            return None
        visited.add(id(x))
        if hasattr(x, "ESR_lever_arm") and hasattr(x, "ESR_hinge_base_stiffness"):
            return x
        for name in ["env", "_env", "wrapped_env"]:
            if hasattr(x, name):
                result = search(getattr(x, name))
                if result is not None:
                    return result
        return None

    return search(obj)


def compute_esr_diagnostic_torques(theta_rad, theta_dot_rad_s, esr_model_type, lever_arm, base_stiffness, base_damping,
                                    linear_params, nonlinear_params):
    """
    Post-hoc NumPy reconstruction of compute_ESR_hinge_qfrc(), applied to an already-logged theta array (radians). This is a pure function of theta and fixed parameters, so it can be computed after the simulation loop instead of instrumenting the JAX pre-step function.
    Returns:
        tau_ESR            -- desired total ESR joint torque (Lecomte force law)
        tau_mujoco_spring  -- torque already contributed by MuJoCo's native hinge spring 
        tau_total -- total applied torque with external and MuJoCo contributions
        tau_applied        -- the correction actually injected via qfrc_applied 
                              (tau_ESR - tau_mujoco_spring)
    """
    theta     = np.asarray(theta_rad, dtype=float)
    theta_dot = np.asarray(theta_dot_rad_s, dtype=float)
    z = lever_arm * np.sin(theta)

    if esr_model_type == "linear":
        k = np.where(theta < 0, linear_params["k_heel"], linear_params["k_keel"])
        F_z = k * z
    elif esr_model_type == "nonlinear":
        a = np.where(theta < 0, nonlinear_params["heel"]["a"], nonlinear_params["keel"]["a"])
        b = np.where(theta < 0, nonlinear_params["heel"]["b"], nonlinear_params["keel"]["b"])
        F_z = (a * np.abs(z) + b) * z
    else:
        raise ValueError(f"Unknown ESR_model_type: {esr_model_type}")

    tau_ESR = -F_z * lever_arm * np.cos(theta)
    tau_mujoco_spring  = -base_stiffness * theta
    tau_mujoco_damping = -base_damping * theta_dot
    tau_applied = tau_ESR - tau_mujoco_spring
    tau_total = tau_ESR + tau_mujoco_damping
    return tau_ESR, tau_mujoco_spring, tau_total, tau_applied


def detect_heel_strikes(grf, threshold_n=50.0, min_stride_samples=20):
    """
    Detect rising-edge crossings of 'grf' above 'threshold_n' as heel-strike events (start of stance). A minimum sample spacing filters out noise-triggered double detections around the threshold.
    """
    grf = np.asarray(grf)
    is_stance = grf > threshold_n
    crossings = np.where(np.diff(is_stance.astype(int)) == 1)[0] + 1
    filtered = []
    for idx in crossings:
        if not filtered or (idx - filtered[-1]) >= min_stride_samples:
            filtered.append(idx)
    return np.asarray(filtered, dtype=int)


def resample_strides_to_gait_cycle(signal, strike_indices, n_points=101):
    """
    Cut 'signal' into strides between consecutive heel-strike indices and resample each stride onto a common 0-100% gait-cycle grid via linear interpolation. Returns an array of shape (n_strides, n_points).
    """
    signal = np.asarray(signal)
    curves = []
    for i in range(len(strike_indices) - 1):
        start, end = int(strike_indices[i]), int(strike_indices[i + 1])
        if end - start < 5:
            continue
        stride = signal[start:end]
        x_orig = np.linspace(0, 100, num=len(stride))
        x_new = np.linspace(0, 100, num=n_points)
        curves.append(np.interp(x_new, x_orig, stride))
    return np.asarray(curves) if curves else np.empty((0, n_points))


def find_mujoco_model(obj):
    """
    Recursively search through the environment wrappers for the underlying MuJoCo model.
    """
    visited = set()

    def search(x):
        if x is None:
            return None
        if id(x) in visited:
            return None
        visited.add(id(x))

        for name in ["mj_model", "model", "_model"]:
            if hasattr(x, name):
                candidate = getattr(x, name)
                if candidate is None:
                    continue
                if hasattr(candidate, "jnt_qposadr") and hasattr(candidate, "joint"):
                    return candidate

        for name in ["env", "_env", "wrapped_env"]:
            if hasattr(x, name):
                child = getattr(x, name)
                result = search(child)
                if result is not None:
                    return result
        return None

    return search(obj)


def _id(model, obj, name):
    i = mujoco.mj_name2id(model, obj, name)
    if i < 0:
        raise RuntimeError(f"'{name}' not found in model")
    return i


def box_extent(model, d, name):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid < 0:
        return None
    half = model.geom_size[gid]
    R = d.geom_xmat[gid].reshape(3, 3)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    pts = d.geom_xpos[gid] + (signs * half) @ R.T
    return pts.min(0), pts.max(0)


def get_joint_qpos_address(model, joint_name):
    """
    Return qpos index of a joint; raise if joint name is not found.
    """
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise RuntimeError(f"Could not find joint '{joint_name}' in the MuJoCo model.")
    return int(model.jnt_qposadr[joint_id])


def get_joint_qvel_address(model, joint_name):
    """
    Return qvel index (DOF address) of a joint; raise if not found.
    """
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise RuntimeError(f"Could not find joint '{joint_name}' in the MuJoCo model.")
    return int(model.jnt_dofadr[joint_id])


def get_sensor_id(model, sensor_name):
    """
    Return sensor ID by name; raise if sensor does not exist.
    """
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
    if sensor_id < 0:
        raise RuntimeError(f"Could not find sensor '{sensor_name}' in the MuJoCo model.")
    return int(sensor_id)


def get_sensor_adr(model, sensor_id):
    """
    Return data address of a sensor given its ID.
    """
    return int(model.sensor_adr[sensor_id])


def get_body_id(model, body_name):
    """
    Return body ID by name; raise if body is not found.
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise RuntimeError(f"Could not find body '{body_name}' in the MuJoCo model.")
    return int(body_id)


def try_get_sensor_adr(model, sensor_name):
    """
    Safe sensor lookup: return address or None if sensor is missing.
    """
    try:
        return get_sensor_adr(model, get_sensor_id(model, sensor_name))
    except RuntimeError:
        return None


def collect_grf_vertical(data, body_ids, vertical_index=5, env_idx=0):
    """
    Sum the vertical component of cfrc_ext (external force on each body,
    world frame) across the given body ids, for a single env index.
    """
    total = 0.0
    for body_id in body_ids:
        total += float(data.cfrc_ext[env_idx, body_id, vertical_index])
    return total