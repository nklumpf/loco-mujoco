"""
Axis test for --socket_pos / --socket_ori: Table + one image per offset.

The environment is built as in eval_esr.py (offsets via domain_randomization_params with
fixed ranges [v, v]), reset with a fixed key, and then --settle_steps steps are run with
zero action (the offset may not take effect until the step). Baseline and offset
start with identical qpos, so the difference is the alignment offset.

Output:
  1) Table: Displacement [mm] and rotation [deg] of the prosthesis (talus_r) in anatomical
     directions (front, up, right) .
  2) For each offset, a PNG (side / front / top) with an overlay:
        RED   = baseline only,   CYAN = offset only,   GRAY = identical.

Command:
    python -m esr_gait.scripts.alignment.test_alignment_axes --path outputs/<date>/<time>/PPOJax_saved.pkl
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")   # headless like in eval_esr

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import mujoco
from mujoco import mjx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R

from loco_mujoco import TaskFactory
from loco_mujoco.algorithms import PPOJax

# Names like in eval_esr.py
POSE_BODY = "talus_r"               # Body, whose displacement/rotation is reported
HEEL_GEOM = "esr_heel_contact_r"    # only for the direction "front"
TOE_GEOM = "esr_toe_contact_r"

parser = argparse.ArgumentParser()
parser.add_argument("--path", type=str, required=True, help="Path to PPOJax_saved.pkl")
parser.add_argument("--pos_step", type=float, default=0.05, help="Positional Offset [m]")
parser.add_argument("--ori_step", type=float, default=0.30, help="Orientational Offset [rad?]")
parser.add_argument("--settle_steps", type=int, default=1, help="env.step with Zero-Action after Reset")
parser.add_argument("--plus_only", action="store_true", help="only positive sign (faster)")
parser.add_argument("--out", type=str, default="plots/alignment_views", help="Output folder for the images")
parser.add_argument("--dist", type=float, default=1.0, help="Camera distance [m]")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

agent_conf, _ = PPOJax.load_agent(args.path)
config = agent_conf.config
OmegaConf.set_struct(config, False)
config.experiment.env_params["headless"] = True
config.experiment.env_params["goal_type"] = "GoalTrajMimicv2"
config.experiment.env_params["add_sensors"] = True
factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
rand_type = config.randomization_config["randomization_type"]


def reset_pose(socket_pos, socket_ori):
    """Env build (like in eval_esr.py), reset, settle steps, pose + MjData return."""
    dr_params = {
        "randomize_prosthesis_dof_damping": False,
        "prosthesis_dof_damping_range": {},
        "randomize_prosthesis_joint_stiffness": False,
        "prosthesis_joint_stiffness_range": {},
        "randomize_prosthesis_body_position": True,
        "prosthesis_body_position_range": {
            "pylon_socket": {"x": [socket_pos[0]] * 2, "z": [socket_pos[1]] * 2},
            "talus": {"x": [0.0, 0.0], "z": [0.0, 0.0]},
        },
        "randomize_prosthesis_body_orientation": True,
        "prosthesis_body_orientation_range": {
            "pylon_socket": {"x": [socket_ori[0]] * 2, "y": [socket_ori[1]] * 2, "z": [socket_ori[2]] * 2},
            "talus": {"x": [0.0, 0.0], "z": [0.0, 0.0]},
        },
    }
    env = factory.make(
        **config.experiment.env_params,
        **config.experiment.task_factory.params,
        domain_randomization_type=rand_type,
        domain_randomization_params=dr_params)
    mj_model = env._model
    env = PPOJax._wrap_env(env, config.experiment)

    keys = jax.random.split(jax.random.key(0), 2)[1:]   # same Key as in eval_esr.py
    _, state = env.reset(keys)

    try:
        n_act = int(env.info.action_space.shape[0])
    except Exception:
        n_act = int(mj_model.nu)
    for _ in range(args.settle_steps):
        *_, state = env.step(state, jnp.zeros((1, n_act)))

    # remove Batch-Dimension (1) and copy into a normal MjData (for reading + rendering)
    data0 = jax.tree.map(lambda x: x[0] if hasattr(x, "ndim") and x.ndim > 0 else x, state.data)
    d = mujoco.MjData(mj_model)
    mjx.get_data_into(d, mj_model, data0)

    bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, POSE_BODY)
    hid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, HEEL_GEOM)
    tid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, TOE_GEOM)
    return {
        "model": mj_model,
        "data": d,
        "pos": np.array(d.xpos[bid]),
        "mat": np.array(d.xmat[bid]).reshape(3, 3),
        "heel": np.array(d.geom_xpos[hid]),
        "toe": np.array(d.geom_xpos[tid]),
        "up": -np.asarray(mj_model.opt.gravity) / np.linalg.norm(mj_model.opt.gravity),
    }


def anatomical_frame(base):
    """Lines: front, top, right (world vectors), from gravity and heel->toe of the baseline."""
    up = base["up"]
    fwd = base["toe"] - base["heel"]
    fwd = fwd - up * np.dot(fwd, up)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)          # front x top = right
    return np.stack([fwd, up, right])


def az_of(v):
    return float(np.degrees(np.arctan2(v[1], v[0])))


class Viewer:
    """Renders side / front / top view around the prosthesis (sets world-z as top)."""

    def __init__(self, base, F):
        if abs(base["up"][2]) < 0.99:
            raise RuntimeError("World-'top' is not the z-axis -> adjust camera angle in Viewer.")
        fwd, _, right = F
        self.lookat = base["pos"] + base["up"] * 0.15
        # (Name, Azimut, Elevation) -- view direction of the camera
        self.views = [("Side (from the right)", az_of(-right), 0.0),
                      ("Front (from the front)", az_of(-fwd), 0.0),
                      ("Top (Toe = top in the image)", az_of(fwd), -89.0)]
        self.renderer = mujoco.Renderer(base["model"], height=480, width=640)
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False   # Muscle clutter hide

    def render(self, d):
        imgs = []
        for _, az, el in self.views:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = self.lookat
            cam.distance = args.dist
            cam.azimuth, cam.elevation = az, el
            self.renderer.update_scene(d, camera=cam, scene_option=self.opt)
            imgs.append(self.renderer.render().copy())
        return imgs


def overlay(img_base, img_off):
    gb, go = img_base.mean(axis=2), img_off.mean(axis=2)
    out = np.stack([gb, go, go], axis=2)           # Baseline -> rot, Offset -> cyan
    return np.clip(out, 0, 255).astype(np.uint8)


def measure(base, out, F):
    d = F @ (out["pos"] - base["pos"]) * 1000.0
    rot = F @ R.from_matrix(out["mat"] @ base["mat"].T).as_rotvec() * 180 / np.pi
    return d, rot


if __name__ == "__main__":
    zero2, zero3 = [0.0, 0.0], [0.0, 0.0, 0.0]
    base = reset_pose(zero2, zero3)
    F = anatomical_frame(base)
    viewer = Viewer(base, F)
    base_imgs = viewer.render(base["data"])
    signs = (+1,) if args.plus_only else (+1, -1)

    cases = []
    for idx, ax in ((0, "x"), (1, "z")):            # socket_pos only x and z
        for s in signs:
            pos = list(zero2)
            pos[idx] = s * args.pos_step
            cases.append((f"pos {ax} {s * args.pos_step:+.2f}", pos, zero3))
    for idx, ax in ((0, "x"), (1, "y"), (2, "z")):
        for s in signs:
            ori = list(zero3)
            ori[idx] = s * args.ori_step
            cases.append((f"ori {ax} {s * args.ori_step:+.2f}", zero2, ori))

    print(f"{POSE_BODY}: Displacement [mm] and Rotation [deg], respectively (front, top, right)")
    print(f"{'Offset':<16}{'Displacement [mm]':<34}{'Rotation [deg]'}")
    for label, pos, ori in cases:
        out = reset_pose(pos, ori)
        d, rot = measure(base, out, F)
        print(f"{label:<16}{np.array2string(d, precision=1, suppress_small=True):<34}"
              f"{np.array2string(rot, precision=1, suppress_small=True)}")

        imgs = viewer.render(out["data"])
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for a, (name, _, _), ib, io in zip(axes, viewer.views, base_imgs, imgs):
            a.imshow(overlay(ib, io))
            a.set_title(name)
            a.axis("off")
        fig.suptitle(f"{label}   |   rot = Baseline, cyan = Offset   |   "
                     f"Displacement [mm] (v,o,r): {np.round(d, 1)}   Rotation [deg] (v,o,r): {np.round(rot, 1)}",
                     fontsize=9)
        fig.tight_layout()
        fname = label.replace(" ", "_").replace("+", "p").replace("-", "m") + ".png"
        fig.savefig(os.path.join(args.out, fname), dpi=120)
        plt.close(fig)
    print(f"\nImages saved in: {os.path.abspath(args.out)}")