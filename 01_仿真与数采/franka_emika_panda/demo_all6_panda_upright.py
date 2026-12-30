"""Franka Emika Panda (7-DoF + Linear Parallel Gripper + Wrist RealSense + Fingertip Tactile Sensors):
All-6 Lying Beverages -> 3-Stage Closed-Loop Force-Controlled Gravity Uprighting & Single-Bezier Shelf Placement.

Advantages of Franka Panda over xArm7:
- Pure linear prismatic parallel gripper (0..80mm): ZERO 4-bar Z-drop, ZERO Coulomb hysteresis, crisp linear force control!
- Longer 855mm reach: all 6 shelf slots sit comfortably inside the workspace (zero wrist twist or singularity!).
- Native V-JEPA 2-AC / DROID embodiment with dual cameras (global_cam + wrist_cam) and fingertip <touch> sensors.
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

PANDA_DIR = os.path.dirname(os.path.abspath(__file__))
XARM_DIR = os.path.abspath(os.path.join(PANDA_DIR, "..", "ufactory_xarm7"))
sys.path.insert(0, XARM_DIR)

from auto_restock_xarm7 import DRINK_SPECS
from demo_upright_and_restock import DRINK_GEOM, make_topdown_aligned_mat, min_jerk
from demo_all6_force_upright import sample_6_lying_poses, seg_dist_2d

# Keep historical episodes and checkpoints reproducible. Set before importing
# this module to use the new contacts for collection, evaluation or a demo.
DRINK_MODEL_VERSION = os.environ.get("PANDA_DRINK_MODEL", "v1")
SCENE_FILES = {"v1": "supermarket_panda.xml", "v2": "supermarket_panda_v2.xml"}
if DRINK_MODEL_VERSION not in SCENE_FILES:
    raise ValueError("PANDA_DRINK_MODEL 必须是 v1 或 v2")
PANDA_SCENE_PATH = os.path.join(PANDA_DIR, SCENE_FILES[DRINK_MODEL_VERSION])
PANDA_HOME = np.array([0.0, -0.55, 0.0, -2.25, 0.0, 1.70, 0.7854], dtype=np.float64)

# 15cm shelf spacing (expanded from 13cm): wide enough for Panda gripper, compact & centered!
PANDA_SHELF_SLOTS = {
    "drink_cola":    (0.36, -0.375, 0.12),
    "drink_sprite":  (0.36, -0.225, 0.12),
    "drink_mizone":  (0.36, -0.075, 0.12),
    "drink_redbull": (0.36, +0.075, 0.12),
    "drink_yykx":    (0.36, +0.225, 0.12),
    "drink_costa":   (0.36, +0.375, 0.12),
}

# Per-drink optimal grasp inset from top cap (m), matching exact high-res convex collision meshes
DRINK_INSET = {
    "drink_cola":    0.038,
    "drink_sprite":  0.036,
    "drink_mizone":  0.018,
    "drink_redbull": 0.028,
    "drink_yykx":    0.015,
    "drink_costa":   0.013,
}
TALL_BOTTLES = {"drink_mizone", "drink_yykx", "drink_costa"}


# Upright grasp height from bottle bottom (m) for standing bottles (below palm clearance, above COM)
UPRIGHT_INSET = {
    "drink_cola":    0.042,
    "drink_sprite":  0.042,
    "drink_mizone":  0.052,
    "drink_redbull": 0.032,
    "drink_yykx":    0.056,
    "drink_costa":   0.048,
}


def sample_6_mixed_poses(rng: np.random.Generator, n_lying: int = None):
    """Sample 6 collision-free poses inside the physically verified Panda safe workspace:
    - Grasp point p_cap strictly inside:
        x_cap in [-0.22, +0.12]  (>=15mm clear of shelf_tier1 collision boundary at x=+0.14)
        y_cap in [-0.50, +0.50]  (fully visible in global_cam & centered)
        r_cap in [0.42, 0.65]    (from Panda base (-0.28, 0): <0.5mm IK error from z=0.022..0.40m across all 360° yaws)
    - Entire bottle footprint stays on tabletop & clear of shelf/base, with >=5mm non-overlapping margin.
    - Random subset (0..6) lying flat, the rest standing upright.
    """
    if n_lying is None:
        n_lying = int(rng.integers(0, 7))  # uniform in {0, 1, 2, 3, 4, 5, 6}
    lying_indices = set(rng.choice(6, size=n_lying, replace=False).tolist()) if n_lying > 0 else set()

    # Place longer lying bottles first for high packing success inside safe zone
    order = sorted(range(6), key=lambda i: (0 if i in lying_indices else 1, -DRINK_GEOM[DRINK_SPECS[i][0]][1]))
    placed = []  # list of (a0_2d, a1_2d, rad)
    poses_by_idx = [None] * 6
    base_2d = np.array([-0.28, 0.0])
    for idx in order:
        body = DRINK_SPECS[idx][0]
        rad, h = DRINK_GEOM[body]
        inset = DRINK_INSET[body]
        is_lying = idx in lying_indices
        ok_pose = None
        for _ in range(3000):
            # Sample directly inside safe annular sector around Panda base (-0.28, 0)
            r_sample = float(rng.uniform(0.42, 0.64))
            ang_sample = float(rng.uniform(-1.35, 1.35))
            gx = -0.28 + r_sample * math.cos(ang_sample)
            gy = r_sample * math.sin(ang_sample)
            if not (-0.22 <= gx <= 0.12 and -0.50 <= gy <= 0.50):
                continue

            if is_lying:
                yaw = float(rng.uniform(-math.pi, math.pi))
                ux, uy = math.cos(yaw), math.sin(yaw)
                # (gx, gy) is the exact grasp point p_cap = bpos + (h - inset) * u
                # Bottle spans from bottom a0 = p_cap - (h - inset)*u to top a1 = p_cap + inset*u
                a0 = np.array([gx - (h - inset) * ux, gy - (h - inset) * uy])
                a1 = np.array([gx + inset * ux, gy + inset * uy])
                mx, my = 0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1])
            else:
                mx, my = gx, gy
                a0 = np.array([mx, my])
                a1 = np.array([mx, my])

            # Keep entire bottle body safely inside tabletop & clear of shelf (x <= +0.18) and table edges
            if not (-0.24 <= a0[0] <= 0.18 and -0.24 <= a1[0] <= 0.18):
                continue
            if not (-0.56 <= a0[1] <= 0.56 and -0.56 <= a1[1] <= 0.56):
                continue
            # Keep bottle body outside Panda base forbidden circle centered at (-0.28, 0.0)
            if seg_dist_2d(a0, a1, base_2d, base_2d) < 0.27 + rad:
                continue
            # Only prevent initial collision/overlap (5mm margin); drinks may sit right next to each other naturally!
            if any(seg_dist_2d(a0, a1, b0, b1) < rad + br + 0.005 for b0, b1, br in placed):
                continue

            if is_lying:
                R = np.array([[ux, -uy, 0.0], [uy, ux, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
                    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
                )
                pos = np.array([mx, my, rad + 0.002]) - (0.5 * h) * R[:, 2]
                quat = mink.SO3.from_matrix(R).wxyz
            else:
                yaw_st = float(rng.uniform(-math.pi, math.pi))
                pos = np.array([mx, my, 0.002])
                quat = np.array([math.cos(0.5 * yaw_st), 0.0, 0.0, math.sin(0.5 * yaw_st)])

            placed.append((a0, a1, rad))
            ok_pose = (pos, quat, is_lying)
            break
        if ok_pose is None:
            return None, n_lying
        poses_by_idx[idx] = ok_pose
    return poses_by_idx, n_lying


class PandaMinkIK:
    """Singularity-free Mink QP Differential IK for 7-DoF Franka Emika Panda."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.cfg = mink.Configuration(model)
        self.ee_task = mink.FrameTask(
            frame_name="link_tcp",
            frame_type="site",
            position_cost=100.0,
            orientation_cost=15.0,
            lm_damping=1e-4,
        )
        self.posture_task = mink.PostureTask(model, cost=1e-2)
        self.freeze_task = mink.DofFreezingTask(model, dof_indices=list(range(7, model.nv)))
        self.limits = [
            mink.ConfigurationLimit(model),
            mink.VelocityLimit(model, {f"joint{i}": 1.8 for i in range(1, 8)}),
        ]
        self.tasks = [self.ee_task, self.posture_task, self.freeze_task]

        q0 = np.zeros(model.nq)
        q0[:7] = PANDA_HOME
        q0[7:9] = 0.04
        for j in range(model.njnt):
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                q0[model.jnt_qposadr[j] + 3] = 1.0
        self.cfg.update(q0)
        self.posture_task.set_target(q0)
        self._q_buf = q0.copy()

    def solve_pose(self, target_pos: np.ndarray, target_rot: np.ndarray, q_init: np.ndarray, max_iters: int = 50, free_yaw: bool = False) -> np.ndarray:
        self._q_buf[:7] = q_init[:7]
        self.cfg.update(self._q_buf)
        self.ee_task.set_orientation_cost([15.0, 15.0, 0.0] if free_yaw else 15.0)
        T = np.eye(4)
        T[:3, :3] = target_rot
        T[:3, 3] = target_pos
        self.ee_task.set_target(mink.SE3.from_matrix(T))
        for _ in range(max_iters):
            vel = mink.solve_ik(self.cfg, self.tasks, 0.05, "daqp", 1e-3, limits=self.limits)
            self.cfg.integrate_inplace(vel, 0.05)
            err = self.ee_task.compute_error(self.cfg)
            ori_err = np.linalg.norm(err[3:5]) if free_yaw else np.linalg.norm(err[3:])
            if np.linalg.norm(err[:3]) < 5e-4 and ori_err < 2e-3:
                break
        return self.cfg.q[:7].copy()

    def plan_se3(self, p0, R0, p1, R1, q_init, n_wp=12):
        so0 = mink.SO3.from_matrix(R0)
        so1 = mink.SO3.from_matrix(R1)
        qs = [q_init.copy()]
        q_cur = q_init.copy()
        for k in range(1, n_wp + 1):
            a = k / n_wp
            p = (1.0 - a) * p0 + a * p1
            R = (so0 @ mink.SO3.exp(a * (so0.inverse() @ so1).log())).as_matrix()
            q_cur = self.solve_pose(p, R, q_cur, max_iters=35)
            qs.append(q_cur.copy())
        return qs


def run_all6_panda(
    headless: bool = False,
    n_eps: int = 5,
    seed: int = 77,
    f_lift: float = 4.0,
    f_dangle: float = 2.0,
    f_carry: float = 10.0,
    mass_scale: float = 1.0,
    fric_scale: float = 1.0,
    fixed_n_lying: int = None,
):
    model = mujoco.MjModel.from_xml_path(PANDA_SCENE_PATH)
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname == "table_top":
            model.geom_condim[gid] = 6
            model.geom_friction[gid] = [0.8, 0.01, 0.004]
    if mass_scale != 1.0 or fric_scale != 1.0:
        drink_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b, _, _, _ in DRINK_SPECS}
        for bid in drink_bids:
            model.body_mass[bid] *= mass_scale
            model.body_inertia[bid] *= mass_scale
        for gid in range(model.ngeom):
            gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gn in ("left_finger_pad", "right_finger_pad") or (model.geom_bodyid[gid] in drink_bids and model.geom_contype[gid] > 0):
                model.geom_friction[gid, 0] *= fric_scale
        mujoco.mj_setConst(model, mujoco.MjData(model))

    ik = PandaMinkIK(model)
    data = mujoco.MjData(model)
    tcp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
    lp_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad")
    rp_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_pad")
    rng = np.random.default_rng(None if seed < 0 else seed)

    def get_pad_mid():
        return 0.5 * (data.geom_xpos[lp_gid] + data.geom_xpos[rp_gid])

    def get_force_sum():
        fl = float(data.sensor("left_fingertip_pressure").data[0])
        fr = float(data.sensor("right_fingertip_pressure").data[0])
        return fl + fr

    active_vis = {"bid": None, "h": 0.115, "inset": 0.038}

    def update_user_frames(viewer):
        if viewer is None:
            return
        scn = viewer.user_scn
        scn.ngeom = 0

        def add_arrow(p0, p1, radius, rgba):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, radius, p0, p1)
            scn.ngeom += 1

        def add_sphere(pos, radius, rgba):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]), pos, np.eye(3).flatten(), np.asarray(rgba, np.float32))
            scn.ngeom += 1

        def add_frame(origin, R_mat, length=0.085, radius=0.0022):
            add_arrow(origin, origin + length * R_mat[:, 0], radius, [1.0, 0.15, 0.15, 0.95])
            add_arrow(origin, origin + length * R_mat[:, 1], radius, [0.15, 1.0, 0.15, 0.95])
            add_arrow(origin, origin + length * R_mat[:, 2], radius, [0.15, 0.45, 1.0, 0.95])

        pad_mid = get_pad_mid()
        R_tcp = data.site_xmat[tcp_sid].reshape(3, 3)
        add_frame(pad_mid, R_tcp, length=0.08, radius=0.0020)
        add_sphere(pad_mid, 0.0042, [0.0, 0.95, 1.0, 1.0])

        bid = active_vis["bid"]
        if bid is not None:
            b_cur = data.xpos[bid]
            R_b = data.xmat[bid].reshape(3, 3)
            h_cur = active_vis["h"]
            ins_cur = active_vis["inset"]
            add_frame(b_cur + 0.5 * h_cur * R_b[:, 2], R_b, length=0.10, radius=0.0025)
            add_sphere(b_cur + (h_cur - ins_cur) * R_b[:, 2], 0.005, [1.0, 0.90, 0.0, 1.0])

    def run_episode(ep_idx: int, viewer=None):
        poses = None
        n_lying = 0
        for _ in range(30):
            poses, n_lying = sample_6_mixed_poses(rng, n_lying=fixed_n_lying)
            if poses is not None:
                break
        assert poses is not None

        for (body, _, _, _), (pos, quat, _) in zip(DRINK_SPECS, poses):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            qadr = model.jnt_qposadr[model.body_jntadr[bid]]
            data.qpos[qadr : qadr + 3] = pos
            data.qpos[qadr + 3 : qadr + 7] = quat

        data.qpos[:7] = PANDA_HOME
        data.qpos[7:9] = [0.04, 0.04]
        data.ctrl[:7] = PANDA_HOME
        data.ctrl[7] = 255.0  # Panda: 255 = fully open (80mm), 0 = fully closed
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
        g_ctrl = 255.0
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
                    # Panda linear prismatic gripper: SMALLER ctrl = TIGHTER grip!
                    f_now = 0.5 * get_force_sum()
                    f_filt = 0.85 * f_filt + 0.15 * f_now
                    f_err = f_target - f_filt
                    step_g = float(np.clip(0.16 * f_err, -0.35, 0.35))
                    g_ctrl = float(np.clip(g_ctrl - step_g, 0.0, 255.0))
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

        def mj(qt, steps=75, f_target=None, g_open=255.0):
            nonlocal q_cmd_target
            q0 = q_cmd_target.copy()
            for i in range(1, steps + 1):
                s = min_jerk(i / steps)
                q_cmd_target = (1.0 - s) * q0 + s * qt
                if not step4(f_target=f_target, g_open=None if f_target is not None else g_open):
                    return False
            return True

        def ms(p0, R0, p1, R1, qi, steps=90, n_wp=10, f_target=None, g_open=255.0, sb=None, sz=None, rad_sb=0.03, log_f=None, smooth=False):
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
                    q_cmd_target = (1.0 - a) * qs[w] + a * qs[w + 1]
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
            """Single continuous smooth Bezier carry with free Z-yaw (zero joint7 flip/fling!)."""
            nonlocal q_cmd_target
            qs = [qi.copy()]
            q_cur = qi.copy()
            for j in range(1, n_wp + 1):
                u = j / n_wp
                p_u = ((1.0 - u) ** 2) * p0 + 2.0 * (1.0 - u) * u * p_ctrl + (u ** 2) * p1
                q_cur = ik.solve_pose(p_u, R_const, q_cur, max_iters=35, free_yaw=True)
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

        print(f"\n========== Panda Episode #{ep_idx} (Mixed: {6 - n_lying} Standing FIRST -> {n_lying} Lying, natural close layout) ==========", flush=True)
        # Process ALL standing bottles FIRST, then ALL lying bottles!
        exec_order = sorted(
            range(len(DRINK_SPECS)),
            key=lambda idx: (
                0 if float(data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, DRINK_SPECS[idx][0])].reshape(3, 3)[2, 2]) >= 0.85 else 1,
                idx,
            ),
        )
        for spec_idx in exec_order:
            body, cn, _, _ = DRINK_SPECS[spec_idx]
            tx, ty, tz = PANDA_SHELF_SLOTS[body]
            rad, h = DRINK_GEOM[body]
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            dof_adr = model.jnt_dofadr[model.body_jntadr[bid]]
            g_ctrl = 255.0
            f_filt = 0.0

            # Auto-detect live posture: standing (up >= 0.85) vs lying (up < 0.85)
            bpos = data.xpos[bid].copy()
            axis_u = data.xmat[bid].reshape(3, 3)[:, 2]
            is_standing = float(axis_u[2]) >= 0.85

            if is_standing:
                # Share the EXACT same grasp position (DRINK_INSET) & carry force as lying bottles!
                inset = DRINK_INSET[body]
                if body == "drink_yykx":
                    f_c_cur = max(f_carry, 12.0)
                elif body in TALL_BOTTLES:
                    f_c_cur = min(f_carry, 7.5)
                else:
                    f_c_cur = f_carry
                active_vis["bid"] = bid
                active_vis["h"] = h
                active_vis["inset"] = inset

                p_cap = bpos + (h - inset) * axis_u
                # Choose outward top-down yaw (zero twist)
                rad_dir = np.array([p_cap[0] + 0.28, p_cap[1], 0.0])
                R_g = make_topdown_aligned_mat(rad_dir)

                z_abv = max(0.32, float(bpos[2]) + h + 0.09)
                p_abv = np.array([p_cap[0], p_cap[1], z_abv])
                q1 = ik.solve_pose(p_abv, R_g, PANDA_HOME, max_iters=120)
                if not mj(q1, steps=75, g_open=255.0):
                    return None
                q_int[:] = 0.0

                p_grasp = np.array([p_cap[0], p_cap[1], float(p_cap[2])])
                cq = ms(p_abv, R_g, p_grasp, R_g, q1, steps=80, n_wp=10, g_open=255.0)
                if cq is None:
                    return None

                # Linear close directly to firm carry pressure f_c_cur
                contact_started = False
                for i in range(1, 160):
                    if not contact_started:
                        g_next = max(0.0, g_ctrl - 2.0)
                        if not step4(g_open=g_next):
                            return None
                        if 0.5 * get_force_sum() >= 0.25:
                            contact_started = True
                            f_filt = 0.5 * get_force_sum()
                    else:
                        if not step4(f_target=f_c_cur):
                            return None
                        if f_filt >= 0.90 * f_c_cur:
                            break
                for _ in range(45):
                    if f_filt >= 0.90 * f_c_cur:
                        break
                    if not step4(f_target=f_c_cur):
                        return None

                # Smooth slow lift straight up to safe clearance
                f_lift_log = []
                z_air = max(0.38, (h - inset) + 0.22)
                p_top = np.array([p_grasp[0], p_grasp[1], z_air])
                cq = ms(p_grasp, R_g, p_top, R_g, cq, steps=160, n_wp=10, f_target=f_c_cur, log_f=f_lift_log, smooth=True)
                if cq is None:
                    return None
                f_dangle_log = f_lift_log
                up_air = float(data.xmat[bid].reshape(3, 3)[2, 2])
                f_carry_log = []
            else:
                inset = DRINK_INSET[body]
                if body == "drink_yykx":
                    f_l_cur, f_d_cur, f_c_cur = max(f_lift, 8.0), max(f_dangle, 5.0), max(f_carry, 12.0)
                elif body == "drink_costa":
                    f_l_cur, f_d_cur, f_c_cur = max(f_lift, 5.5), max(f_dangle, 3.2), min(f_carry, 7.5)
                elif body in TALL_BOTTLES:
                    f_l_cur, f_d_cur, f_c_cur = max(f_lift, 5.0), max(f_dangle, 3.2), min(f_carry, 7.5)
                else:
                    f_l_cur, f_d_cur, f_c_cur = f_lift, max(f_dangle, 2.6), f_carry
                active_vis["bid"] = bid
                active_vis["h"] = h
                active_vis["inset"] = inset

                # 1) Non-twisting top-down approach onto lying bottle centerline
                p_cap = bpos + (h - inset) * axis_u
                rad_dir = np.array([p_cap[0] + 0.28, p_cap[1], 0.0])
                align_u = axis_u if float(np.dot(axis_u[:2], rad_dir[:2])) >= 0.0 else -axis_u
                R_g = make_topdown_aligned_mat(align_u)

                z_abv = max(0.30, rad + 0.24)
                p_abv = np.array([p_cap[0], p_cap[1], z_abv])
                q1 = ik.solve_pose(p_abv, R_g, PANDA_HOME, max_iters=120)
                if not mj(q1, steps=75, g_open=255.0):
                    return None
                q_int[:] = 0.0

                z_grasp = max(0.022, float(p_cap[2]) - 0.001)
                p_grasp = np.array([p_cap[0], p_cap[1], z_grasp])
                cq = ms(p_abv, R_g, p_grasp, R_g, q1, steps=80, n_wp=10, g_open=255.0)
                if cq is None:
                    return None
                for _ in range(10):
                    if not step4(g_open=255.0):
                        return None

                # 2) Pure linear prismatic close -> touch-triggered f_l_cur
                contact_started = False
                for i in range(1, 160):
                    if not contact_started:
                        g_next = max(0.0, g_ctrl - 2.0)
                        if not step4(g_open=g_next):
                            return None
                        if 0.5 * get_force_sum() >= 0.25:
                            contact_started = True
                            f_filt = 0.5 * get_force_sum()
                    else:
                        if not step4(f_target=f_l_cur):
                            return None
                        if f_filt >= 0.85 * f_l_cur and abs(f_filt - f_l_cur) <= 0.8:
                            break
                for _ in range(45):
                    if f_filt >= 0.85 * f_l_cur and abs(f_filt - f_l_cur) <= 0.8:
                        break
                    if not step4(f_target=f_l_cur):
                        return None

                # 3a) Slow smooth min-jerk lift (220 steps = 1.76s)
                f_lift_log = []
                z_air = max(0.38, (h - inset) + 0.22)
                p_top = np.array([p_grasp[0], p_grasp[1], z_air])
                cq = ms(p_grasp, R_g, p_top, R_g, cq, steps=220, n_wp=12, f_target=f_l_cur, log_f=f_lift_log, smooth=True)
                if cq is None:
                    return None

                # 3b) Mid-air gravity uprighting under f_d_cur
                f_dangle_log = []
                for i in range(1, 36):
                    ft = f_l_cur + (f_d_cur - f_l_cur) * min_jerk(i / 35)
                    if not step4(f_target=ft):
                        return None
                    f_dangle_log.append(get_force_sum())

                strict_ticks = 0
                f_d_live = f_d_cur
                for k in range(240):
                    up_now = float(data.xmat[bid].reshape(3, 3)[2, 2])
                    ang_vel = float(np.linalg.norm(data.qvel[dof_adr + 3 : dof_adr + 6]))
                    if up_now >= 0.995 and ang_vel < 0.15:
                        strict_ticks += 1
                        if strict_ticks >= 15:
                            break
                    else:
                        strict_ticks = 0
                        if k == 90 and up_now < 0.985 and body != "drink_yykx":
                            f_d_live = max(1.8, f_d_cur - 0.6)
                    if not step4(f_target=f_d_live):
                        return None
                    f_dangle_log.append(get_force_sum())
                up_air = float(data.xmat[bid].reshape(3, 3)[2, 2])

                # 4) Verified upright -> ramp to f_c_cur & confirm clamped tight before carrying!
                f_carry_log = []
                for i in range(1, 36):
                    ft = f_d_live + (f_c_cur - f_d_live) * min_jerk(i / 35)
                    if not step4(f_target=ft):
                        return None
                for _ in range(65):
                    if f_filt >= 0.92 * f_c_cur:
                        break
                    if not step4(f_target=f_c_cur):
                        return None

            z_sh_abv = max(0.36, tz + (h - inset) + 0.10)
            p_ctrl = np.array([max(0.16, p_top[0]), 0.5 * (p_top[1] + ty), max(z_air, z_sh_abv) + 0.02])
            p_sh_abv = np.array([tx, ty, z_sh_abv])
            p_sh_pl = np.array([tx, ty, tz + (h - inset) + 0.001])
            cq = ms_bezier(p_top, p_ctrl, p_sh_abv, R_g, cq, steps=320, n_wp=20, f_target=f_c_cur, log_f=f_carry_log)
            if cq is None:
                return None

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

            # Use current actual top-down wrist orientation after Bezier carry so descent has zero twist!
            R_place = data.site_xmat[tcp_sid].reshape(3, 3).copy()
            cq = ms(
                p_sh_abv, R_place, p_sh_pl, R_place, cq, steps=150, n_wp=12, f_target=f_c_cur,
                sb=bid, sz=tz + 0.001, rad_sb=rad, log_f=f_carry_log
            )
            if cq is None:
                return None
            for _ in range(14):
                if not step4(f_target=f_c_cur):
                    return None

            # Smooth release (g_ctrl -> 255.0) & retract cleanly
            g_rel0 = g_ctrl
            for i in range(1, 26):
                if not step4(g_open=g_rel0 + (255.0 - g_rel0) * (i / 25.0)):
                    return None
            pr = data.site_xpos[tcp_sid].copy()
            cq = ms(pr, R_place, p_sh_abv, R_place, cq, steps=65, n_wp=8, g_open=255.0)
            if cq is None:
                return None
            if not mj(PANDA_HOME, steps=70, g_open=255.0):
                return None

            cp = data.xpos[bid]
            up_sh = float(data.xmat[bid].reshape(3, 3)[2, 2])
            ok = (cp[0] > 0.28 and cp[2] > 0.10 and up_sh > 0.95)
            f_l_avg = 0.5 * float(np.mean(f_lift_log)) if f_lift_log else 0.0
            f_d_avg = 0.5 * float(np.mean(f_dangle_log)) if f_dangle_log else 0.0
            f_c_avg = 0.5 * float(np.mean(f_carry_log)) if f_carry_log else 0.0
            tag = "站立" if is_standing else "倒地"
            print(
                f"  [{cn:6s}({tag})] F_lift={f_l_avg:.2f}N -> F_dangle={f_d_avg:.2f}N | air_up={up_air:.4f} | "
                f"F_carry={f_c_avg:.2f}N -> shelf_up={up_sh:.3f} {'OK' if ok else 'FAIL'}",
                flush=True,
            )

        final_standing = 0
        for body, _, _, _ in DRINK_SPECS:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            cp = data.xpos[bid]
            up_sh = float(data.xmat[bid].reshape(3, 3)[2, 2])
            if cp[0] > 0.28 and cp[2] > 0.10 and up_sh > 0.95:
                final_standing += 1
        print(f"==> Panda Episode #{ep_idx} Summary: {final_standing}/6 standing cleanly on shelf!", flush=True)
        return final_standing

    if headless:
        scores = []
        for ep in range(1, n_eps + 1):
            scores.append(run_episode(ep, viewer=None))
        print(f"\n=== PANDA ALL-6 FORCE UPRIGHT SUMMARY ({n_eps} eps): avg={np.mean(scores):.2f}/6, perfect 6/6={sum(s==6 for s in scores)}/{n_eps} ===")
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
    ap.add_argument("--n_eps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--f_lift", type=float, default=4.0)
    ap.add_argument("--f_dangle", type=float, default=2.0)
    ap.add_argument("--f_carry", type=float, default=10.0)
    ap.add_argument("--mass_scale", type=float, default=1.0)
    ap.add_argument("--fric_scale", type=float, default=1.0)
    ap.add_argument("--fixed_n_lying", type=int, default=None)
    args = ap.parse_args()
    run_all6_panda(
        headless=args.headless,
        n_eps=args.n_eps,
        seed=args.seed,
        f_lift=args.f_lift,
        f_dangle=args.f_dangle,
        f_carry=args.f_carry,
        mass_scale=args.mass_scale,
        fric_scale=args.fric_scale,
        fixed_n_lying=args.fixed_n_lying,
    )
