import argparse
import math
import os
import time
import mujoco
import mujoco.viewer
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCENE_PATH = os.path.join(BASE_DIR, "supermarket_xarm7.xml")
DRINKS_DIR = os.path.join(BASE_DIR, "user_drinks")

# 6 drinks in order -> Elevated single-tier shelf at X = 0.36, Z = 0.121 (12cm above table!)
DRINK_SPECS = [
    ("drink_cola",    "可口可乐", "cola_gz.obj",       (0.36, -0.32, 0.121)),
    ("drink_sprite",  "雪碧",     "sprite_gz.obj",     (0.36, -0.19, 0.121)),
    ("drink_mizone",  "脉动",     "md_mgptkw.obj",     (0.36, -0.06, 0.121)),
    ("drink_redbull", "红牛",     "redbull.obj",       (0.36,  0.07, 0.121)),
    ("drink_yykx",    "营养快线", "yykx.obj",          (0.36,  0.20, 0.121)),
    ("drink_costa",   "Costa咖啡","costa_btwlqrc.obj", (0.36,  0.33, 0.121)),
]

FOLDED_HOME = np.array([0.0, -0.55, 0.0, 1.35, 0.0, 0.80, 0.0])

# Top-down vertical orientation: TCP +Z straight down (-Z world)
TOP_DOWN_MAT = np.array([
    [-1.0, 0.0,  0.0],
    [ 0.0, 1.0,  0.0],
    [ 0.0, 0.0, -1.0],
])


def get_obj_cap_height(obj_filename):
    """Read actual max Z (bottle cap top) from the OBJ mesh."""
    z_max = 0.0
    with open(os.path.join(DRINKS_DIR, obj_filename)) as f:
        for line in f:
            if line.startswith("v "):
                z = float(line.split()[3])
                if z > z_max:
                    z_max = z
    return z_max


def randomize_drinks_on_table(model, data, seed=None, min_dist=0.175):
    rng = np.random.default_rng(seed)
    placed = []
    for body_name, _, _, _ in DRINK_SPECS:
        found = False
        for _ in range(1000):
            # Random across the ENTIRE tabletop (left, middle, right), avoiding arm base (r >= 0.22m)
            # Sample strictly inside verified graspable safe zone:
            # R in [0.28, 0.66] around arm base (-0.24, 0.0), x in [0.05, 0.22], y in [-0.55, 0.55]
            x = float(rng.uniform(0.05, 0.22))
            y = float(rng.uniform(-0.55, 0.55))
            r_base = math.hypot(x - (-0.24), y)
            if 0.28 <= r_base <= 0.66 and all(math.hypot(x - px, y - py) >= min_dist for px, py in placed):
                placed.append((x, y))
                found = True
                break
        if not found:
            idx = len(placed)
            x = 0.05 + (idx // 3) * 0.25
            y = -0.45 + (idx % 3) * 0.45
            placed.append((x, y))
        x, y = placed[-1]
        yaw = float(rng.uniform(-math.pi, math.pi))
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        qadr = model.jnt_qposadr[model.body_jntadr[bid]]
        data.qpos[qadr : qadr + 3] = [x, y, 0.001]
        data.qpos[qadr + 3 : qadr + 7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]

    data.qpos[:7] = FOLDED_HOME
    data.qpos[7:13] = 0.0
    data.ctrl[:7] = FOLDED_HOME
    data.ctrl[7] = 0.0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def get_gripper_center(data, lf_id, rf_id, tcp_id):
    tcp_mat = data.site_xmat[tcp_id].reshape(3, 3)
    mid = 0.5 * (data.xpos[lf_id] + data.xpos[rf_id]) + tcp_mat @ np.array([0.0, 0.0, 0.045])
    return mid, tcp_mat


def solve_ik_kinematic(model, q_init, ids, target_pos, target_mat, iters=120):
    tcp_id, base_id, lf_id, rf_id = ids
    ik_data = mujoco.MjData(model)
    ik_data.qpos[:7] = q_init.copy()
    ik_data.qpos[7:13] = 0.0
    mujoco.mj_forward(model, ik_data)

    for _ in range(iters):
        mid, cur_mat = get_gripper_center(ik_data, lf_id, rf_id, tcp_id)
        pos_err = target_pos - mid
        rot_err = 0.5 * (
            np.cross(cur_mat[:, 0], target_mat[:, 0])
            + np.cross(cur_mat[:, 1], target_mat[:, 1])
            + np.cross(cur_mat[:, 2], target_mat[:, 2])
        )
        if np.linalg.norm(pos_err) < 1e-4 and np.linalg.norm(rot_err) < 1e-3:
            break
        err = np.concatenate([pos_err, 0.5 * rot_err])
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jac(model, ik_data, jacp, jacr, mid, base_id)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])
        dq = J.T @ np.linalg.inv(J @ J.T + 1e-3 * np.eye(6)) @ err
        ik_data.qpos[:7] = np.clip(ik_data.qpos[:7] + 0.5 * dq, model.jnt_range[:7, 0], model.jnt_range[:7, 1])
        mujoco.mj_forward(model, ik_data)

    mid, _ = get_gripper_center(ik_data, lf_id, rf_id, tcp_id)
    return ik_data.qpos[:7].copy(), np.linalg.norm(target_pos - mid)


def move_smooth(model, data, q_target, grip_ctrl, steps=140, viewer=None, stop_body_id=None, stop_z=None):
    q_start = data.qpos[:7].copy()
    for i in range(1, steps + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * (i / steps))
        data.ctrl[:7] = (1.0 - s) * q_start + s * q_target
        data.ctrl[7] = grip_ctrl
        for _ in range(4):
            mujoco.mj_step(model, data)
        if viewer is not None:
            if not viewer.is_running():
                return False
            viewer.sync()
            time.sleep(0.004)
        # Real-time bottom height check: stop descending immediately when < 5mm above shelf!
        if stop_body_id is not None and stop_z is not None:
            if data.xpos[stop_body_id][2] <= stop_z:
                data.ctrl[:7] = data.qpos[:7].copy()
                break
    return True


def hold_gripper(model, data, grip_ctrl, steps=60, viewer=None):
    data.ctrl[7] = grip_ctrl
    for _ in range(steps):
        for _ in range(4):
            mujoco.mj_step(model, data)
        if viewer is not None:
            if not viewer.is_running():
                return False
            viewer.sync()
            time.sleep(0.004)
    return True


def run(seed=7, headless=False):
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    # Increase gripper finger & drink friction (tangential + torsional + rolling) to stop wobbling
    for gid in range(model.ngeom):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or ""
        if "finger" in bname or bname.startswith("drink_"):
            model.geom_friction[gid] = [3.0, 0.08, 0.01]
    data = mujoco.MjData(model)

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "xarm_gripper_base_link")
    lf_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
    rf_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
    ids = (tcp_id, base_id, lf_id, rf_id)

    randomize_drinks_on_table(model, data, seed=seed)
    print(f"[Init] Single-tier shelf + 6 drinks randomly spaced on right side (seed={seed})")

    viewer = None if headless else mujoco.viewer.launch_passive(model, data)
    try:
        for _ in range(60):
            mujoco.mj_step(model, data)
        if viewer is not None:
            viewer.sync()

        q_cur = FOLDED_HOME.copy()
        for idx, (body_name, cn_name, obj_file, (tx, ty, tz)) in enumerate(DRINK_SPECS, 1):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            bpos = data.xpos[bid].copy()
            cap_h = get_obj_cap_height(obj_file)
            # Grasp point: drink center XY, cap Z (3.0cm below cap top for firm, non-wobbly grip)
            grasp_z = bpos[2] + cap_h - 0.030
            grasp_pt = np.array([bpos[0], bpos[1], grasp_z])
            place_pt = np.array([tx, ty, tz + cap_h - 0.028])
            safe_z = max(grasp_z, place_pt[2], 0.22) + 0.22

            print(f"[{idx}/6] {cn_name} | cap_h={cap_h*100:.1f}cm | grasp={grasp_pt.round(3)} -> shelf={(tx, ty, tz)}")

            # Solve exact kinematic IK waypoints
            q1, _ = solve_ik_kinematic(model, q_cur, ids, np.array([grasp_pt[0], grasp_pt[1], safe_z]), TOP_DOWN_MAT)
            q2, _ = solve_ik_kinematic(model, q1,    ids, grasp_pt, TOP_DOWN_MAT)
            q3, _ = solve_ik_kinematic(model, q2,    ids, np.array([grasp_pt[0], grasp_pt[1], safe_z]), TOP_DOWN_MAT)
            q4, _ = solve_ik_kinematic(model, q3,    ids, np.array([place_pt[0], place_pt[1], safe_z]), TOP_DOWN_MAT)
            q5, _ = solve_ik_kinematic(model, q4,    ids, place_pt, TOP_DOWN_MAT)
            q6, _ = solve_ik_kinematic(model, q5,    ids, np.array([place_pt[0], place_pt[1], safe_z]), TOP_DOWN_MAT)

            # Execute slow, smooth top-down pick & place (zero wobbling)
            if not move_smooth(model, data, q1, 0.0,   steps=220, viewer=viewer): break
            if not move_smooth(model, data, q2, 0.0,   steps=200, viewer=viewer): break
            if not hold_gripper(model, data, 255.0,    steps=80,  viewer=viewer): break
            if not move_smooth(model, data, q3, 255.0, steps=220, viewer=viewer): break
            if not move_smooth(model, data, q4, 255.0, steps=260, viewer=viewer): break
            # Descend gently and STOP the instant bottle bottom is within 5mm of shelf (tz + 0.005)
            if not move_smooth(model, data, q5, 255.0, steps=200, viewer=viewer, stop_body_id=bid, stop_z=tz + 0.005): break
            if not hold_gripper(model, data, 0.0,      steps=60,  viewer=viewer): break
            if not move_smooth(model, data, q6, 0.0,   steps=180, viewer=viewer): break
            q_cur = q6

            final_pos = data.xpos[bid]
            err_cm = np.linalg.norm(final_pos[:2] - np.array([tx, ty])) * 100.0
            print(f"    -> Placed {cn_name} at {final_pos.round(3)} (XY err = {err_cm:.1f} cm)")

        move_smooth(model, data, FOLDED_HOME, 0.0, steps=120, viewer=viewer)

        if viewer is not None:
            print("All 6 drinks placed! Close window to exit.")
            while viewer.is_running():
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(0.01)
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()
    run(seed=args.seed, headless=args.headless)
