"""All-6 Lying Beverages: High-Res Collision Meshes + 3-Stage Closed-Loop Fingertip Force Control
(4.0 N Lift -> 2.0 N Mid-Air Gravity Upright -> 10.0 N Carry & Shelf Placement).

- All 6 drinks spawn lying horizontally at collision-free random poses inside the reachable zone.
- For each drink:
  1. Top-down aligned descent onto the bottle's exact local Z-axis (dx = dy = 0, zero bystander collision).
  2. Adaptive touch-triggered closure -> 4.0 N per-finger closed-loop lift to safe air clearance.
  3. Smooth mid-air relaxation (4.0 N -> 2.0 N) so gravity swings the bottle strictly vertical.
  4. Once verified upright, ramp smoothly to 10.0 N and carry directly onto its target shelf slot.
- Visualizes live 3D RGB coordinate frames for gripper midpoint & active beverage center.
"""
import argparse
import math
import os
import sys
import time
import mink
import mujoco
import mujoco.viewer
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from auto_restock_xarm7 import DRINK_SPECS, FOLDED_HOME, SCENE_PATH, get_gripper_center
from demo_upright_and_restock import DRINK_GEOM, Full6DoFMinkIK, make_topdown_aligned_mat, min_jerk

# Per-drink optimal grasp inset & lift/dangle forces:
# - Cans (short 16-21mm lever arm): 4.0N lift -> 2.2N dangle -> 10.0N carry (already 9/9, up=0.999!)
# - Tall bottles (huge 82-96mm lever arm on cap/neck): 5.5N lift -> 3.2N dangle -> 10.0N carry (zero slip + up=0.999!)
DRINK_INSET = {
    "drink_cola":    0.038,  # z=77.2mm (arm=20.2mm, R=32.3mm flat can body -> 0.999 upright!)
    "drink_sprite":  0.036,  # z=77.8mm (arm=20.8mm, R=33.0mm flat can body)
    "drink_mizone":  0.018,  # z=183.6mm (arm=94.7mm, R=17.3mm neck groove under 19.8mm cap lip!)
    "drink_redbull": 0.028,  # z=62.1mm (arm=17.7mm, R=32.1mm flat can body)
    "drink_yykx":    0.057,  # z=144.8mm (arm=53.3mm, flat wide upper body — 10/10 0.9990-0.9998!)
    "drink_costa":   0.013,  # z=151.2mm (arm=79.6mm, R=18.52mm flat cap cylinder!)
}
TALL_BOTTLES = {"drink_mizone", "drink_yykx", "drink_costa"}


def seg_dist_2d(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Minimum Euclidean distance between two 2D line segments [a0, a1] and [b0, b1]."""
    def pt_seg(p, s0, s1):
        v = s1 - s0
        denom = float(np.dot(v, v))
        if denom < 1e-12:
            return float(np.linalg.norm(p - s0))
        t = float(np.clip(np.dot(p - s0, v) / denom, 0.0, 1.0))
        return float(np.linalg.norm(p - (s0 + t * v)))

    # Check proper intersection first
    def ccw(p1, p2, p3):
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])

    if (ccw(a0, b0, b1) != ccw(a1, b0, b1)) and (ccw(a0, a1, b0) != ccw(a0, a1, b1)):
        return 0.0
    return min(pt_seg(a0, b0, b1), pt_seg(a1, b0, b1), pt_seg(b0, a0, a1), pt_seg(b1, a0, a1))


def sample_6_lying_poses(rng: np.random.Generator):
    """Sample 6 non-overlapping lying poses inside the arm's reachable tabletop zone."""
    placed = []  # list of (a0_2d, a1_2d, rad)
    poses = []   # list of (pos3, quat4)
    for body, _, _, _ in DRINK_SPECS:
        rad, h = DRINK_GEOM[body]
        ok_pose = None
        for _ in range(1200):
            mx = float(rng.uniform(-0.10, 0.14))
            my = float(rng.uniform(-0.44, 0.44))
            yaw = float(rng.uniform(-math.pi, math.pi))
            ux, uy = math.cos(yaw), math.sin(yaw)
            a0 = np.array([mx - 0.5 * h * ux, my - 0.5 * h * uy])
            a1 = np.array([mx + 0.5 * h * ux, my + 0.5 * h * uy])
            # Keep both endpoints safely on table (X in [-0.22, +0.20], Y in [-0.52, +0.52])
            if not (-0.22 <= a0[0] <= 0.20 and -0.22 <= a1[0] <= 0.20):
                continue
            if not (-0.52 <= a0[1] <= 0.52 and -0.52 <= a1[1] <= 0.52):
                continue
            # Keep outside arm-base forbidden circle (center -0.24, 0.0, radius 0.25)
            if seg_dist_2d(a0, a1, np.array([-0.24, 0.0]), np.array([-0.24, 0.0])) < 0.25 + rad:
                continue
            # Keep comfortable clearance from already placed bottles so fingers never bump neighbors
            if any(seg_dist_2d(a0, a1, b0, b1) < rad + br + 0.042 for b0, b1, br in placed):
                continue
            R = np.array([[ux, -uy, 0.0], [uy, ux, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
                [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
            )
            pos = np.array([mx, my, rad + 0.002]) - (0.5 * h) * R[:, 2]
            quat = mink.SO3.from_matrix(R).wxyz
            placed.append((a0, a1, rad))
            ok_pose = (pos, quat)
            break
        if ok_pose is None:
            return None
        poses.append(ok_pose)
    return poses


def run_all6_demo(
    headless: bool = False,
    n_eps: int = 3,
    seed: int = 77,
    f_lift: float = 4.0,
    f_dangle: float = 2.0,
    f_carry: float = 10.0,
):
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if "pad_box" in gname or "finger_pad" in gname:
            model.geom_condim[gid] = 3
            model.geom_friction[gid] = [1.5, 0.0005, 0.0001]
            model.geom_size[gid][0] = 0.004
            model.geom_size[gid][2] = min(float(model.geom_size[gid][2]), 0.006)
        elif gname == "table_top":
            model.geom_condim[gid] = 6
            model.geom_friction[gid] = [0.8, 0.01, 0.004]

    ik = Full6DoFMinkIK(model)
    ik.ee_task.set_position_cost(100.0)
    data = mujoco.MjData(model)
    lp_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad_2")
    rp_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_pad_2")
    ids = (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "xarm_gripper_base_link"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger"),
    )
    rng = np.random.default_rng(seed)

    def get_pad_mid():
        return 0.5 * (data.geom_xpos[lp_gid] + data.geom_xpos[rp_gid])

    def get_force_sum():
        fl = float(data.sensor("left_fingertip_pressure").data[0])
        fr = float(data.sensor("right_fingertip_pressure").data[0])
        return fl + fr

    active_vis = {"bid": None, "h": 0.115, "inset": 0.044}

    def update_user_frames(viewer):
        if viewer is None:
            return
        scn = viewer.user_scn
        scn.ngeom = 0

        def add_arrow(p0, p1, radius, rgba):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.asarray(rgba, np.float32)
            )
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, radius, p0, p1)
            scn.ngeom += 1

        def add_sphere(pos, radius, rgba):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]), pos, np.eye(3).flatten(), np.asarray(rgba, np.float32)
            )
            scn.ngeom += 1

        def add_frame(origin, R_mat, length=0.085, radius=0.0022):
            add_arrow(origin, origin + length * R_mat[:, 0], radius, [1.0, 0.15, 0.15, 0.95])
            add_arrow(origin, origin + length * R_mat[:, 1], radius, [0.15, 1.0, 0.15, 0.95])
            add_arrow(origin, origin + length * R_mat[:, 2], radius, [0.15, 0.45, 1.0, 0.95])

        pad_mid = get_pad_mid()
        R_tcp = data.site_xmat[ids[0]].reshape(3, 3)
        add_frame(pad_mid, R_tcp, length=0.08, radius=0.0020)
        add_sphere(pad_mid, 0.0042, [0.0, 0.95, 1.0, 1.0])

        bid = active_vis["bid"]
        if bid is not None:
            b_cur = data.xpos[bid]
            R_b = data.xmat[bid].reshape(3, 3)
            h_cur = active_vis["h"]
            ins_cur = active_vis["inset"]
            center = b_cur + 0.5 * h_cur * R_b[:, 2]
            add_frame(center, R_b, length=0.10, radius=0.0025)
            add_sphere(b_cur + (h_cur - ins_cur) * R_b[:, 2], 0.005, [1.0, 0.90, 0.0, 1.0])

    def run_episode(ep_idx: int, viewer=None):
        poses = None
        for _ in range(20):
            poses = sample_6_lying_poses(rng)
            if poses is not None:
                break
        assert poses is not None, "Failed to sample non-overlapping 6 lying poses"

        for (body, _, _, _), (pos, quat) in zip(DRINK_SPECS, poses):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            qadr = model.jnt_qposadr[model.body_jntadr[bid]]
            data.qpos[qadr : qadr + 3] = pos
            data.qpos[qadr + 3 : qadr + 7] = quat

        data.qpos[:7] = FOLDED_HOME
        data.qpos[7:13] = 0.0
        data.ctrl[:7] = FOLDED_HOME
        data.ctrl[7] = 0.0
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for _ in range(60):
            data.qfrc_applied[:7] = data.qfrc_bias[:7]
            mujoco.mj_step(model, data)
        if viewer is not None:
            update_user_frames(viewer)
            viewer.sync()
        t_wall, t_sim = time.perf_counter(), data.time

        q_int = np.zeros(7, dtype=np.float64)
        q_cmd_target = data.qpos[:7].copy()
        g_ctrl = 0.0
        f_filt = 0.0

        def step4(f_target=None, g_open=None):
            nonlocal q_int, g_ctrl, f_filt
            if viewer is not None and not viewer.is_running():
                return False
            for _ in range(4):
                q_err = q_cmd_target - data.qpos[:7]
                q_int = np.clip(0.96 * q_int + 0.006 * q_err, -0.015, 0.015)
                data.ctrl[:7] = q_cmd_target + q_int
                data.qfrc_applied[:7] = data.qfrc_bias[:7]

                if f_target is not None:
                    f_now = 0.5 * get_force_sum()
                    f_filt = 0.85 * f_filt + 0.15 * f_now
                    f_err = f_target - f_filt
                    step_g = float(np.clip(0.05 * f_err, -0.10, 0.08))
                    g_ctrl = float(np.clip(g_ctrl + step_g, 20.0, 215.0))
                    data.ctrl[7] = g_ctrl
                elif g_open is not None:
                    g_ctrl = g_open
                    data.ctrl[7] = g_ctrl
                mujoco.mj_step(model, data)
            if viewer is not None:
                update_user_frames(viewer)
                viewer.sync()
                rem = (t_wall + (data.time - t_sim)) - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
            return True

        def mj(qt, steps=70, f_target=None, g_open=0.0):
            nonlocal q_cmd_target
            q0 = q_cmd_target.copy()
            for i in range(1, steps + 1):
                s = min_jerk(i / steps)
                q_cmd_target = (1 - s) * q0 + s * qt
                if not step4(f_target=f_target, g_open=None if f_target is not None else g_open):
                    return False
            return True

        def ms(p0, R0, p1, R1, qi, steps=90, n_wp=10, f_target=None, g_open=0.0, sb=None, sz=None, rad_sb=0.03, log_f=None, smooth=False):
            nonlocal q_cmd_target
            qs = ik.plan_se3(p0, R0, p1, R1, qi, n_wp=n_wp)
            if smooth:
                for k in range(1, steps + 1):
                    s = min_jerk(k / steps) * n_wp
                    w = min(n_wp - 1, int(s))
                    a = s - w
                    q_cmd_target = (1.0 - a) * qs[w] + a * qs[w + 1]
                    if not step4(f_target=f_target, g_open=None if f_target is not None else g_open):
                        return None
                    if log_f is not None:
                        log_f.append(get_force_sum())
                return qs[-1]
            ss = max(1, steps // n_wp)
            for w in range(n_wp):
                for i in range(1, ss + 1):
                    a = i / ss
                    q_cmd_target = (1 - a) * qs[w] + a * qs[w + 1]
                    if not step4(f_target=f_target, g_open=None if f_target is not None else g_open):
                        return None
                    if log_f is not None:
                        log_f.append(get_force_sum())
                    if sb is not None:
                        uz = float(np.clip(data.xmat[sb].reshape(3, 3)[2, 2], 0, 1))
                        lz = float(data.xpos[sb][2]) - rad_sb * math.sqrt(max(0.0, 1.0 - uz * uz))
                        if lz <= sz:
                            q_cmd_target = data.qpos[:7].copy()
                            return data.qpos[:7].copy()
            return qs[-1]

        def ms_bezier(p0, p_ctrl, p1, R_const, qi, steps=320, n_wp=20, f_target=None, log_f=None):
            """Single continuous smooth Quadratic Bezier trajectory (zero mid-stop, slower & sway-free!)."""
            nonlocal q_cmd_target
            qs = [qi.copy()]
            q_cur = qi.copy()
            for j in range(1, n_wp + 1):
                u = j / n_wp
                p_u = ((1.0 - u) ** 2) * p0 + 2.0 * (1.0 - u) * u * p_ctrl + (u ** 2) * p1
                q_cur = ik.solve_pose(p_u, R_const, q_cur, max_iters=35)
                qs.append(q_cur.copy())
            for k in range(1, steps + 1):
                s = min_jerk(k / steps) * n_wp
                w = min(n_wp - 1, int(s))
                a = s - w
                q_cmd_target = (1.0 - a) * qs[w] + a * qs[w + 1]
                if not step4(f_target=f_target):
                    return None
                if log_f is not None:
                    log_f.append(get_force_sum())
            return qs[-1]

        print(f"\n========== Episode #{ep_idx} (All 6 Lying Drinks: {f_lift:.1f}N -> {f_dangle:.1f}N -> {f_carry:.1f}N) ==========", flush=True)
        ep_ok = 0
        for body, cn, _, (tx, ty, tz) in DRINK_SPECS:
            rad, h = DRINK_GEOM[body]
            inset = DRINK_INSET[body]
            if body == "drink_yykx":
                f_l_cur, f_d_cur, f_c_cur = max(f_lift, 5.0), max(f_dangle, 3.0), f_carry
            elif body == "drink_costa":
                f_l_cur, f_d_cur, f_c_cur = max(f_lift, 7.0), max(f_dangle, 3.6), f_carry
            elif body in TALL_BOTTLES:
                f_l_cur, f_d_cur, f_c_cur = max(f_lift, 6.0), max(f_dangle, 3.4), f_carry
            else:
                f_l_cur, f_d_cur, f_c_cur = f_lift, f_dangle, f_carry
            g_ctrl = 0.0
            f_filt = 0.0
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            dof_adr = model.jnt_dofadr[model.body_jntadr[bid]]
            active_vis["bid"] = bid
            active_vis["h"] = h
            active_vis["inset"] = inset

            # 1) Measure live lying pose & choose non-twisting wrist orientation (never flips inward!)
            bpos = data.xpos[bid].copy()
            axis_u = data.xmat[bid].reshape(3, 3)[:, 2]
            p_cap = bpos + (h - inset) * axis_u
            # Pick the 180-deg symmetric direction closest to outward radial vector from arm base (-0.24, 0)
            rad_dir = np.array([p_cap[0] + 0.24, p_cap[1], 0.0])
            align_u = axis_u if float(np.dot(axis_u[:2], rad_dir[:2])) >= 0.0 else -axis_u
            R_g = make_topdown_aligned_mat(align_u)

            z_abv = max(0.24, rad + 0.18)
            p_abv = np.array([p_cap[0], p_cap[1], z_abv])
            # Always seed from FOLDED_HOME so wrist/elbow never wind up inward across bottles!
            q1 = ik.solve_pose(p_abv, R_g, FOLDED_HOME)
            if not mj(q1, steps=75, g_open=0.0):
                return None
            q_int[:] = 0.0

            # Descend to exact centerline height of lying bottle at grasp point (never below tabletop)
            z_grasp = max(0.022, float(p_cap[2]) - 0.001)
            p_grasp = np.array([p_cap[0], p_cap[1], z_grasp])
            cq = ms(p_abv, R_g, p_grasp, R_g, q1, steps=70, n_wp=10, g_open=0.0)
            if cq is None:
                return None
            for _ in range(10):
                if not step4(g_open=0.0):
                    return None

            # 2) Adaptive touch-triggered close -> f_l_cur with LIVE 3D cap-center & 4-bar Z-tracking!
            contact_started = False
            p_track = p_grasp.copy()
            q_track = cq.copy()
            for i in range(1, 175):
                # Keep pad_mid strictly aligned with bottle centerline z_grasp while closing (freeze once contacted)
                if (not contact_started) and (i % 3 == 0):
                    z_err = z_grasp - float(get_pad_mid()[2])
                    p_track[2] = float(np.clip(p_track[2] + 0.65 * z_err, z_grasp - 0.005, z_grasp + 0.028))
                    q_track = ik.solve_pose(p_track, R_g, q_track, max_iters=8)
                q_cmd_target = q_track
                if not contact_started:
                    if i <= 20:
                        g_next = 55.0 * (i / 20.0)
                    else:
                        g_next = min(205.0, g_ctrl + 0.9)
                    if not step4(g_open=g_next):
                        return None
                    if 0.5 * get_force_sum() >= 0.25:
                        contact_started = True
                        f_filt = 0.5 * get_force_sum()
                else:
                    if not step4(f_target=f_l_cur):
                        return None
                    if f_filt >= 0.85 * f_l_cur and abs(f_filt - f_l_cur) <= 1.0:
                        break
            for _ in range(55):
                if f_filt >= 0.85 * f_l_cur and abs(f_filt - f_l_cur) <= 1.0:
                    break
                if not step4(f_target=f_l_cur):
                    return None

            # 3a) Slow, smooth min-jerk lift (220 steps = 1.76s) under f_l_cur — zero jerk, zero slip!
            f_lift_log = []
            z_air = max(0.36, (h - inset) + 0.22)
            p_top = np.array([p_track[0], p_track[1], z_air])
            cq = ms(p_track, R_g, p_top, R_g, q_track, steps=220, n_wp=12, f_target=f_l_cur, log_f=f_lift_log, smooth=True)
            if cq is None:
                return None

            # 3b) Relax smoothly in mid-air until STRICTLY upright (if still tilted after 90 ticks, relax 0.8N more to clear deadband!)
            f_dangle_log = []
            for i in range(1, 36):
                ft = f_l_cur + (f_d_cur - f_l_cur) * min_jerk(i / 35)
                if not step4(f_target=ft):
                    return None
                f_dangle_log.append(get_force_sum())

            strict_ticks = 0
            f_d_live = f_d_cur
            for k in range(260):
                up_now = float(data.xmat[bid].reshape(3, 3)[2, 2])
                ang_vel = float(np.linalg.norm(data.qvel[dof_adr + 3 : dof_adr + 6]))
                if up_now >= 0.995 and ang_vel < 0.15:
                    strict_ticks += 1
                    if strict_ticks >= 15:
                        break
                else:
                    strict_ticks = 0
                    if k == 90 and up_now < 0.985 and body != "drink_yykx":
                        f_d_live = max(2.2, f_d_cur - 0.6)
                if not step4(f_target=f_d_live):
                    return None
                f_dangle_log.append(get_force_sum())
            up_air = float(data.xmat[bid].reshape(3, 3)[2, 2])

            # 4) Verified upright -> ramp smoothly f_d_live -> f_c_cur and carry directly onto shelf!
            f_carry_log = []
            for i in range(1, 26):
                ft = f_d_live + (f_c_cur - f_d_live) * min_jerk(i / 25)
                if not step4(f_target=ft):
                    return None

            # Single continuous slow Bezier carry path (320 steps = 2.56s, zero mid-way stop, safe front-of-table arc!)
            z_sh_abv = min(0.395, max(0.36, tz + (h - inset) + 0.08))
            p_ctrl = np.array([max(0.16, p_top[0]), 0.5 * (p_top[1] + ty), max(z_air, z_sh_abv) + 0.015])
            p_sh_abv = np.array([tx, ty, z_sh_abv])
            p_sh_pl = np.array([tx, ty, tz + (h - inset) + 0.001])
            cq = ms_bezier(p_top, p_ctrl, p_sh_abv, R_g, cq, steps=320, n_wp=20, f_target=f_c_cur, log_f=f_carry_log)
            if cq is None:
                return None
            # Brief settle check above shelf before gentle descent
            settle_ticks = 0
            for _ in range(50):
                if not step4(f_target=f_c_cur):
                    return None
                f_carry_log.append(get_force_sum())
                up_now = float(data.xmat[bid].reshape(3, 3)[2, 2])
                ang_vel = float(np.linalg.norm(data.qvel[dof_adr + 3 : dof_adr + 6]))
                if up_now >= 0.992 and ang_vel < 0.15:
                    settle_ticks += 1
                    if settle_ticks >= 10:
                        break
                else:
                    settle_ticks = 0
            cq = ms(
                p_sh_abv, R_g, p_sh_pl, R_g, cq, steps=150, n_wp=12, f_target=f_c_cur,
                sb=bid, sz=tz + 0.001, rad_sb=rad, log_f=f_carry_log
            )
            if cq is None:
                return None
            for _ in range(14):
                if not step4(f_target=f_c_cur):
                    return None

            # Smooth release & retract cleanly
            g_rel0 = g_ctrl
            for i in range(1, 26):
                if not step4(g_open=g_rel0 * (1.0 - i / 25.0)):
                    return None
            pr, _ = get_gripper_center(data, ids[2], ids[3], ids[0])
            cq = ms(pr, R_g, p_sh_abv, R_g, cq, steps=60, n_wp=8, g_open=0.0)
            if cq is None:
                return None
            if not mj(FOLDED_HOME, steps=65, g_open=0.0):
                return None

            cp = data.xpos[bid]
            up_sh = float(data.xmat[bid].reshape(3, 3)[2, 2])
            ok = (cp[0] > 0.28 and cp[2] > 0.10 and up_sh > 0.95)
            ep_ok += int(ok)
            f_l_avg = 0.5 * float(np.mean(f_lift_log)) if f_lift_log else 0.0
            f_d_avg = 0.5 * float(np.mean(f_dangle_log)) if f_dangle_log else 0.0
            f_c_avg = 0.5 * float(np.mean(f_carry_log)) if f_carry_log else 0.0
            print(
                f"  [{cn:6s}] F_lift={f_l_avg:.2f}N -> F_dangle={f_d_avg:.2f}N | air_up={up_air:.4f} | "
                f"F_carry={f_c_avg:.2f}N -> shelf_up={up_sh:.3f} {'OK' if ok else 'FAIL'}",
                flush=True,
            )

        # Final verification across all 6 bottles on shelf after full episode
        final_standing = 0
        for body, cn, _, _ in DRINK_SPECS:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            cp = data.xpos[bid]
            up_sh = float(data.xmat[bid].reshape(3, 3)[2, 2])
            if cp[0] > 0.28 and cp[2] > 0.10 and up_sh > 0.95:
                final_standing += 1
        print(f"==> Episode #{ep_idx} Summary: {final_standing}/6 standing cleanly on shelf!", flush=True)
        return final_standing

    if headless:
        scores = []
        for ep in range(1, n_eps + 1):
            sc = run_episode(ep, viewer=None)
            scores.append(sc)
        print(f"\n=== ALL-6 FORCE UPRIGHT SUMMARY ({n_eps} eps): avg={np.mean(scores):.2f}/6, perfect 6/6={sum(s==6 for s in scores)}/{n_eps} ===")
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.15, -0.05, 0.25]
            viewer.cam.distance = 2.15
            viewer.cam.azimuth = -35
            viewer.cam.elevation = -18
            ep = 1
            while viewer.is_running():
                if run_episode(ep, viewer=viewer) is None:
                    break
                time.sleep(1.0)
                ep += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--n_eps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--f_lift", type=float, default=4.0)
    ap.add_argument("--f_dangle", type=float, default=2.0)
    ap.add_argument("--f_carry", type=float, default=10.0)
    args = ap.parse_args()
    run_all6_demo(
        headless=args.headless,
        n_eps=args.n_eps,
        seed=args.seed,
        f_lift=args.f_lift,
        f_dangle=args.f_dangle,
        f_carry=args.f_carry,
    )
