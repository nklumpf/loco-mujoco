"""
ESR Prosthesis Sanity Check Script
===================================
Checks masses, positions, contact boxes, and pairs for the ESR prosthesis model.
"""

import os
import mujoco
import mujoco.viewer
import numpy as np
from loco_mujoco import ImitationFactory

os.environ['XLA_FLAGS'] = '--xla_gpu_triton_gemm_any=True'

# ── Environment Setup ─────────────────────────────────────────────────────────
env_params = {
    "prosthesis_side": "right",
    "prosthesis_type": "transtibial",
    "amputated_tibia_length": 0.2,
    "reattach_muscles": {"med_gas": [0, 0, 0]},
    "prosthesis_subtype": "ESR",
    "tibia_socket_overlap": 0.2,
    "remove_joint_names": ["subtalar_angle"],
    "ESR_k_lin": 30000.0,
    "ESR_c_theta": 10.0,
    "socket_joint_dofs": [
        'socket_tx', 'socket_ty', 'socket_tz',
        'socket_flexion', 'socket_adduction', 'socket_rotation'
    ],
    "multi_contact_geom_type": "2boxes",
    "contact_geom_solref": [-900, -300],
    "add_sensors": False,
}

env = ImitationFactory.make(
    "MjxSkeletonMuscleProsthesis",
    **env_params,
    default_dataset_conf=dict(task="walk")
)
print("Environment created successfully.\n")

# ── MuJoCo Data ───────────────────────────────────────────────────────────────
data = mujoco.MjData(env._model)
mujoco.mj_resetData(env._model, data)
mujoco.mj_forward(env._model, data)

# ── IDs ───────────────────────────────────────────────────────────────────────
def get_body(name):   return mujoco.mj_name2id(env._model, mujoco.mjtObj.mjOBJ_BODY,  name)
def get_geom(name):   return mujoco.mj_name2id(env._model, mujoco.mjtObj.mjOBJ_GEOM,  name)
def get_joint(name):  return mujoco.mj_name2id(env._model, mujoco.mjtObj.mjOBJ_JOINT, name)
def get_site(name):   return mujoco.mj_name2id(env._model, mujoco.mjtObj.mjOBJ_SITE,  name)

rearfoot_id  = get_body("talus_r")
forefoot_id  = get_body("esr_forefoot_r")
pylon_id     = get_body("pylon_socket_r")
calcn_r_id   = get_body("calcn_r")
toes_r_id    = get_body("toes_r")
calcn_l_id   = get_body("calcn_l")
toes_l_id    = get_body("toes_l")

hinge_id         = get_joint("esr_hinge_r")
rearfoot_geom_id = get_geom("esr_rearfoot_geom_r")
forefoot_geom_id = get_geom("esr_forefoot_geom_r")
pylon_geom_id    = get_geom("pylon_geom")
heel_contact_id  = get_geom("esr_heel_contact_r")
toe_contact_id   = get_geom("esr_toe_contact_r")
rearfoot_com_id  = get_site("esr_rearfoot_COM_r")
forefoot_com_id  = get_site("esr_forefoot_COM_r")


# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("1. MASS CHECK")
print("=" * 60)
print(f"  Hinge joint ID : {hinge_id}  (expected: >= 0)")
print(f"  Rearfoot mass  : {env._model.body_mass[rearfoot_id]:.3f} kg  (expected: 0.356)")
print(f"  Forefoot mass  : {env._model.body_mass[forefoot_id]:.3f} kg  (expected: 0.238)")


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("2. BODY WORLD POSITIONS")
print("=" * 60)
print(f"  Pylon socket   : z = {data.xpos[pylon_id][2]*1000:.1f} mm")
print(f"  Rearfoot (talus): z = {data.xpos[rearfoot_id][2]*1000:.1f} mm")
print(f"  Forefoot (FJC) : z = {data.xpos[forefoot_id][2]*1000:.1f} mm  (expected: 27.5 mm)")
print(f"  Floor          : z = 0.0 mm")
print(f"\n  Rearfoot rotation matrix:")
print(f"  {np.round(data.xmat[rearfoot_id].reshape(3,3), 3)}")


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("3. GEOM Z-POSITIONS (center, top, bottom)")
print("=" * 60)

def print_geom_z(label, geom_id, size_axis=1):
    center_z = data.geom_xpos[geom_id][2]
    half     = env._model.geom_size[geom_id][size_axis]
    print(f"  {label}:")
    print(f"    center={center_z*1000:.1f}mm  top={( center_z+half)*1000:.1f}mm  bottom={(center_z-half)*1000:.1f}mm")

# Pylon (largest dimension is length)
pylon_size   = env._model.geom_size[pylon_geom_id]
half_pylon   = max(pylon_size)
pylon_center = data.geom_xpos[pylon_geom_id][2]
print(f"  Pylon:")
print(f"    center={pylon_center*1000:.1f}mm  top={(pylon_center+half_pylon)*1000:.1f}mm  bottom={(pylon_center-half_pylon)*1000:.1f}mm")
print(f"    (pylon_socket origin={data.xpos[pylon_id][2]*1000:.1f}mm, gap to socket={( data.xpos[pylon_id][2]-(pylon_center+half_pylon))*1000:.1f}mm)")

print_geom_z("Rearfoot box", rearfoot_geom_id, size_axis=1)
print_geom_z("Forefoot box", forefoot_geom_id, size_axis=1)


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("4. CENTER OF MASS POSITIONS")
print("=" * 60)
print(f"  Rearfoot COM site : z = {data.site_xpos[rearfoot_com_id][2]*1000:.1f} mm")
print(f"  Forefoot COM site : z = {data.site_xpos[forefoot_com_id][2]*1000:.1f} mm")


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("5. CONTACT BOX CHECK")
print("=" * 60)

# Biological boxes
print("\n  -- Biological boxes (should be deleted or inactive for prosthesis side) --")
for name in ["foot_box_r", "toes_box_r", "foot_box_l", "toes_box_l"]:
    gid = get_geom(name)
    if gid == -1:
        print(f"  {name}: DELETED ✓")
    else:
        ct = env._model.geom_contype[gid]
        ca = env._model.geom_conaffinity[gid]
        print(f"  {name}: EXISTS  contype={ct}  conaffinity={ca}")

# ESR contact boxes
print("\n  -- ESR contact boxes --")
for name, gid in [("esr_heel_contact_r", heel_contact_id),
                  ("esr_toe_contact_r",  toe_contact_id)]:
    if gid == -1:
        print(f"  {name}: NOT FOUND ✗")
    else:
        ct  = env._model.geom_contype[gid]
        ca  = env._model.geom_conaffinity[gid]
        pos = data.geom_xpos[gid]
        rot = data.geom_xmat[gid].reshape(3,3)
        half_y = env._model.geom_size[gid][1]
        bottom = pos + rot @ np.array([0, -half_y, 0])
        print(f"  {name}: FOUND ✓  contype={ct}  conaffinity={ca}")
        print(f"    world center: x={pos[0]*1000:.1f}mm  y={pos[1]*1000:.1f}mm  z={pos[2]*1000:.1f}mm")
        print(f"    bottom edge:  z={bottom[2]*1000:.1f}mm  (expected: 0.0mm)")


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("5b. TOE CONTACT GEOM ORIENTATION")
print("=" * 60)

m = env._model
gid = toe_contact_id
bid = m.geom_bodyid[gid]

capsule_axis = data.geom_xmat[gid].reshape(3, 3)[:, 2]   # lokale z-Achse der Geom in Weltkoordinaten
body_axes = data.xmat[bid].reshape(3, 3).T               # Zeilen = lokale x, y, z des Bodys in Welt

print("Geom-Typ:", mujoco.mjtGeom(m.geom_type[gid]).name, " size:", m.geom_size[gid])
print("Kapselachse (Welt):", np.round(capsule_axis, 2))
print("Body-Achsen (Welt), Zeilen = lokal x, y, z:\n", np.round(body_axes, 2))

# Zur Orientierung: Gehrichtung am Fuß (Rückfuß -> Vorfuß)
walk_dir = data.xpos[forefoot_id] - data.xpos[rearfoot_id]
print("Fuß-Längsrichtung (Welt, normiert):", np.round(walk_dir / np.linalg.norm(walk_dir), 2))

def lowest_z_capsule(m, d, gid):
    R = d.geom_xmat[gid].reshape(3, 3)
    c = d.geom_xpos[gid]
    # Endpunkte der Kapsellinie in Weltkoordinaten
    ends = np.stack([c + m.geom_size[gid][1] * R[:, 2], c - m.geom_size[gid][1] * R[:, 2]])
    return ends[:, 2].min() - m.geom_size[gid][0]

print("Zehe tiefster Punkt [mm]:", lowest_z_capsule(m, data, toe_contact_id) * 1000)

corner_signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])

for g in range(m.ngeom):
    if m.geom_bodyid[g] in (rearfoot_id, forefoot_id):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        print(f"{name:25s} type={mujoco.mjtGeom(m.geom_type[g]).name:15s} "
              f"contype={m.geom_contype[g]} conaff={m.geom_conaffinity[g]} "
              f"lowest z = {lowest_z_capsule(m, data, g)*1000:.1f} mm")
# Ferse (Box): Ecken wie in lowest_corner_log, oder geom_lowest_z aus meiner früheren Antwort
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("6. CONTACT PAIRS")
print("=" * 60)
for i in range(env._model.npair):
    g1 = mujoco.mj_id2name(env._model, mujoco.mjtObj.mjOBJ_GEOM, env._model.pair_geom1[i])
    g2 = mujoco.mj_id2name(env._model, mujoco.mjtObj.mjOBJ_GEOM, env._model.pair_geom2[i])
    print(f"  Pair {i}: {g1} <-> {g2}")


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("7. CONTACT BOX POSITION CALCULATION (for tuning)")
print("=" * 60)
R_rearfoot = data.xmat[rearfoot_id].reshape(3,3)
R_forefoot  = data.xmat[forefoot_id].reshape(3,3)
box_half_height = env._model.geom_size[heel_contact_id][1] if heel_contact_id != -1 else 0.008

rearfoot_geom_world = data.geom_xpos[rearfoot_geom_id]
forefoot_geom_world = data.geom_xpos[forefoot_geom_id]

# Heel: 40mm posterior of rearfoot geom center, z = box_half_height
heel_target = np.array([rearfoot_geom_world[0] - 0.04,
                         data.xpos[rearfoot_id][1],
                         box_half_height])
heel_local = R_rearfoot.T @ (heel_target - data.xpos[rearfoot_id])

# Toe: 40mm anterior of forefoot geom center, z = box_half_height
toe_target = np.array([forefoot_geom_world[0] + 0.04,
                        data.xpos[forefoot_id][1],
                        box_half_height])
toe_local = R_forefoot.T @ (toe_target - data.xpos[forefoot_id])

print(f"\n  Heel target (world): x={heel_target[0]*1000:.1f}mm  z={heel_target[2]*1000:.1f}mm")
print(f"  Heel pos (local):    [{heel_local[0]:.4f}, {heel_local[1]:.4f}, {heel_local[2]:.4f}]")

print(f"\n  Toe  target (world): x={toe_target[0]*1000:.1f}mm  z={toe_target[2]*1000:.1f}mm")
print(f"  Toe  pos (local):    [{toe_local[0]:.4f}, {toe_local[1]:.4f}, {toe_local[2]:.4f}]")

# Verification
heel_check = data.xpos[rearfoot_id] + R_rearfoot @ heel_local
toe_check  = data.xpos[forefoot_id] + R_forefoot  @ toe_local
print(f"\n  Verification:")
print(f"  Heel world-Z after transform: {heel_check[2]*1000:.1f}mm  (expected: {box_half_height*1000:.1f}mm)")
print(f"  Toe  world-Z after transform: {toe_check[2]*1000:.1f}mm   (expected: {box_half_height*1000:.1f}mm)")

# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("8. HINGE DIRECTION CHECK")
print("=" * 60)

_m = env._model
_d = mujoco.MjData(_m)
mujoco.mj_resetData(_m, _d)
mujoco.mj_forward(_m, _d)

hinge_qpos_adr = env._model.jnt_qposadr[hinge_id]

# Forefoot GEOM-Mittelpunkt prüfen, nicht Body-Ursprung!
z_neutral_geom = _d.geom_xpos[forefoot_geom_id][2]
z_neutral_body = _d.xpos[forefoot_id][2]
print(f"  Neutral: forefoot geom z={z_neutral_geom*1000:.1f}mm  body z={z_neutral_body*1000:.1f}mm")

_d.qpos[hinge_qpos_adr] = +0.3
mujoco.mj_forward(_m, _d)
z_pos_geom = _d.geom_xpos[forefoot_geom_id][2]
print(f"  theta=+0.3: geom Δz={(z_pos_geom-z_neutral_geom)*1000:+.1f}mm")

_d.qpos[hinge_qpos_adr] = -0.3
mujoco.mj_forward(_m, _d)
z_neg_geom = _d.geom_xpos[forefoot_geom_id][2]
print(f"  theta=-0.3: geom Δz={(z_neg_geom-z_neutral_geom)*1000:+.1f}mm")

if z_pos_geom > z_neutral_geom:
    print(f"  → theta > 0 = forefoot geom UP   = KEEL loading ✓")
    print(f"  → theta < 0 = forefoot geom DOWN = HEEL loading ✓")
else:
    print(f"  → theta > 0 = forefoot geom DOWN = HEEL loading ⚠")
    print(f"  → theta < 0 = forefoot geom UP   = KEEL loading ⚠")



# =============================================================================
# 9. RENDER FULL SKELETON AND ESR PROSTHESIS VIEWS
# =============================================================================

import mujoco
import numpy as np
from PIL import Image

print("\n" + "=" * 60)
print("9. RENDER ESR VISUALIZATION")
print("=" * 60)

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

renderer = mujoco.Renderer(
    env._model,
    width=IMAGE_WIDTH,
    height=IMAGE_HEIGHT
)


# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("10. LINKS vs. RECHTS: KONTAKTGEOMETRIE")
print("=" * 60)

m = env._model
corner_signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])

def geom_extent(m, d, gid):
    """Min/Max eines Geoms in Weltkoordinaten (3,) je Achse; box, capsule, sphere, mesh."""
    R = d.geom_xmat[gid].reshape(3, 3)
    c = d.geom_xpos[gid]
    s = m.geom_size[gid]
    t = m.geom_type[gid]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        pts = c + (corner_signs * s) @ R.T
        return pts.min(0), pts.max(0)
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        pts = np.stack([c + s[1] * R[:, 2], c - s[1] * R[:, 2]])
        return pts.min(0) - s[0], pts.max(0) + s[0]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return c - s[0], c + s[0]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = m.geom_dataid[gid]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        pts = m.mesh_vert[a:a + n] @ R.T + c
        return pts.min(0), pts.max(0)
    return np.full(3, np.nan), np.full(3, np.nan)

def gname(g): return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)

# a) Kontaktpaare inkl. Parameter (klärt auch, was wirklich kollidiert)
print("\n-- Kontaktpaare --")
for i in range(m.npair):
    print(f"Pair {i}: {gname(m.pair_geom1[i]):22s} <-> {gname(m.pair_geom2[i]):22s} "
          f"solref={np.round(m.pair_solref[i], 3)} solimp={np.round(m.pair_solimp[i], 3)} "
          f"friction={np.round(m.pair_friction[i], 3)} margin={m.pair_margin[i]:.4f}")

# b) Geometrie je Seite, relativ zum Talus-Ursprung (x = Gehrichtung, z = oben)
sides = {
    "links":  dict(ref="talus_l", geoms=["foot_box_l", "toes_box_l"]),
    "rechts": dict(ref="talus_r", geoms=["esr_heel_contact_r", "esr_toe_contact_r"]),
}
print("\n-- Kontaktgeoms relativ zum Talus-Ursprung [mm] (Welt x/y/z) --")
summary = {}
for side, cfg in sides.items():
    ref = data.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cfg["ref"])]
    lo_all, hi_all = np.full(3, np.inf), np.full(3, -np.inf)
    print(f"{side}: Talus-Ursprung z = {ref[2]*1000:.1f} mm über Boden")
    for gn in cfg["geoms"]:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn)
        if gid < 0:
            print(f"  {gn}: nicht gefunden"); continue
        lo, hi = geom_extent(m, data, gid)
        print(f"  {gn:22s} {mujoco.mjtGeom(m.geom_type[gid]).name:15s} "
              f"x: [{(lo[0]-ref[0])*1000:7.1f}, {(hi[0]-ref[0])*1000:7.1f}]  "
              f"y: [{(lo[1]-ref[1])*1000:7.1f}, {(hi[1]-ref[1])*1000:7.1f}]  "
              f"z: [{(lo[2]-ref[2])*1000:7.1f}, {(hi[2]-ref[2])*1000:7.1f}]")
        lo_all, hi_all = np.minimum(lo_all, lo), np.maximum(hi_all, hi)
    summary[side] = (lo_all, hi_all, ref)

print("\n-- Zusammenfassung (alle Kontaktgeoms einer Seite) --")
for side, (lo, hi, ref) in summary.items():
    print(f"{side:7s} Sohle unter Talus: {(ref[2]-lo[2])*1000:6.1f} mm | "
          f"Länge (x): {(hi[0]-lo[0])*1000:6.1f} mm | Breite (y): {(hi[1]-lo[1])*1000:6.1f} mm | "
          f"Ferse hinter Talus: {(ref[0]-lo[0])*1000:6.1f} mm | Spitze vor Talus: {(hi[0]-ref[0])*1000:6.1f} mm")
# ---------------------------------------------------------------------------
# Visualization options
# ---------------------------------------------------------------------------
opt_full = mujoco.MjvOption()
opt_detail = mujoco.MjvOption()

# Keep the full skeleton uncluttered.
opt_full.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = False
opt_full.flags[mujoco.mjtVisFlag.mjVIS_COM] = False

# Show joint axes in the detail views to help identify the hinge.
opt_detail.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
opt_detail.flags[mujoco.mjtVisFlag.mjVIS_COM] = False

# ---------------------------------------------------------------------------
# Camera helper
# ---------------------------------------------------------------------------
def make_camera(lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def render_view(filename, camera, options):
    renderer.update_scene(
        data,
        camera=camera,
        scene_option=options
    )
    image = renderer.render().copy()
    Image.fromarray(image).save(filename)
    print(f"Saved: {filename}")


# ---------------------------------------------------------------------------
# View A: Full musculoskeletal skeleton
# ---------------------------------------------------------------------------
body_positions = data.xpos[1:]
z_min = np.min(body_positions[:, 2])
z_max = np.max(body_positions[:, 2])
z_center = 0.5 * (z_min + z_max)

cam_full = make_camera(
    lookat=[0.0, -0.05, z_center],
    distance=2.8,
    azimuth=135,
    elevation=-3
)

render_view(
    "full_skeleton.png",
    cam_full,
    opt_full
)

# ---------------------------------------------------------------------------
# Determine the ESR prosthesis position
# ---------------------------------------------------------------------------
rearfoot_id = mujoco.mj_name2id(
    env._model, mujoco.mjtObj.mjOBJ_BODY, "talus_r"
)
forefoot_id = mujoco.mj_name2id(
    env._model, mujoco.mjtObj.mjOBJ_BODY, "esr_forefoot_r"
)

rearfoot_pos = data.xpos[rearfoot_id].copy()
forefoot_pos = data.xpos[forefoot_id].copy()

# Center the view around the foot, slightly above the hinge/foot region.
zoom_center = 0.5 * (rearfoot_pos + forefoot_pos)
zoom_center[2] += 0.10

# ---------------------------------------------------------------------------
# View B: Side view
# ---------------------------------------------------------------------------
# Increase distance if the pylon or foot is still cropped.
cam_side = make_camera(
    lookat=zoom_center,
    distance=1.1,
    azimuth=90,
    elevation=-3
)

render_view(
    "prosthesis_side.png",
    cam_side,
    opt_detail
)

# ---------------------------------------------------------------------------
# View C: Oblique view
# ---------------------------------------------------------------------------
cam_oblique = make_camera(
    lookat=zoom_center,
    distance=1.1,
    azimuth=135,
    elevation=-5
)

render_view(
    "prosthesis_oblique.png",
    cam_oblique,
    opt_detail
)

renderer.close()

print("Rendering completed.")
