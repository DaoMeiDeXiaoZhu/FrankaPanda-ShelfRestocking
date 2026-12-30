"""Mink QP-IK Demo: Stand horizontally-lying drinks upright on the table, then restock onto the shelf!

Pipeline for each lying drink:
1. Top-down aligned grasp: align gripper local X with bottle axis_u (fingers pinch across diameter), zero table press.
2. Lift + smooth 3D in-hand reorientation (SLERP): pitch bottle axis_u -> +Z (upright) while yawing gripper forward (+X).
3. Place upright on the table (stop on contact, smooth open, retract cleanly in -X so bottle stands on its own!).
4. Re-grasp the upright bottle top-down and place it cleanly onto the supermarket shelf (Z = +0.12m).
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
from auto_restock_xarm7 import (
    DRINK_SPECS, FOLDED_HOME, SCENE_PATH, TOP_DOWN_MAT,
    get_gripper_center, get_obj_cap_height,
)

TCP_Z_OFFSET = 0.02586  # link_tcp -> fingertip center along -Z_tcp (world +Z when top-down)

# Exact beverage outer radius & height (matching high-res visual & convex-decomposed collision meshes)
DRINK_GEOM = {
    "drink_cola":    (0.0324, 0.1152),
    "drink_sprite":  (0.0331, 0.1138),
    "drink_mizone":  (0.0358, 0.2016),
    "drink_redbull": (0.0321, 0.0901),
    "drink_yykx":    (0.0340, 0.2018),
    "drink_costa":   (0.0278, 0.1642),
}


def min_jerk(u: float) -> float:
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def slerp_rot(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    """Smooth SO(3) geodesic interpolation between two 3x3 rotation matrices."""
    so0 = mink.SO3.from_matrix(R0)
    so1 = mink.SO3.from_matrix(R1)
    delta = (so0.inverse() @ so1).log()
    return (so0 @ mink.SO3.exp(delta * s)).as_matrix()


def make_topdown_aligned_mat(axis_u: np.ndarray) -> np.ndarray:
    """Return 3x3 TCP rotation with Z_tcp = [0, 0, -1] and X_tcp aligned with horizontal bottle axis_u."""
    ux = np.array([axis_u[0], axis_u[1], 0.0], dtype=np.float64)
    n = np.linalg.norm(ux)
    ux = ux / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
    uz = np.array([0.0, 0.0, -1.0])
    uy = np.cross(uz, ux)
    uy /= np.linalg.norm(uy)
    return np.column_stack([ux, uy, uz])


# Side-grasp upright pose (proper right-handed SO(3), det=+1):
# X_tcp = [0, 0, +1] (bottle cap straight UP!), Y_tcp = [0, -1, 0], Z_tcp = [+1, 0, 0] (gripper forward!)
SIDE_UPRIGHT_MAT = np.array([
    [0.0,  0.0, 1.0],
    [0.0, -1.0, 0.0],
    [1.0,  0.0, 0.0],
], dtype=np.float64)


class Full6DoFMinkIK:
    """Singularity-robust 6-DoF QP Differential IK (mink + daqp) for arbitrary TCP orientations."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
        self.config = mink.Configuration(model)
        self.ee_task = mink.FrameTask(
            frame_name="link_tcp",
            frame_type="site",
            position_cost=30.0,
            orientation_cost=6.0,
            lm_damping=1e-2,
        )
        self.posture_task = mink.PostureTask(model, cost=0.10)
        self.damping_task = mink.DampingTask(model, cost=0.04)

        q_ref = np.zeros(model.nq)
        q_ref[:7] = FOLDED_HOME
        self.posture_task.set_target(q_ref)

        arm_jnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(7)]
        self.limits = [
            mink.ConfigurationLimit(model),
            mink.VelocityLimit(model, {name: 2.5 for name in arm_jnames}),
        ]
        self.constraints = [mink.DofFreezingTask(model, dof_indices=list(range(7, model.nv)))]
        self.tasks = [self.ee_task, self.posture_task, self.damping_task]

    def sync_q(self, q7: np.ndarray):
        q = np.zeros(self.model.nq)
        q[:7] = q7
        self.config.update(q)

    @staticmethod
    def grip_to_tcp(grip_pos: np.ndarray, tcp_mat: np.ndarray) -> np.ndarray:
        # Fingertip center = tcp_pos + tcp_mat @ [0, 0, -TCP_Z_OFFSET]
        return grip_pos - tcp_mat @ np.array([0.0, 0.0, -TCP_Z_OFFSET])

    def solve_pose(self, grip_pos: np.ndarray, tcp_mat: np.ndarray, q_init: np.ndarray, max_iters: int = 80, dt: float = 0.05):
        self.sync_q(q_init)
        target_tcp = self.grip_to_tcp(grip_pos, tcp_mat)
        self.ee_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(tcp_mat), target_tcp))
        for _ in range(max_iters):
            vel = mink.solve_ik(
                self.config, self.tasks, dt=dt, solver="daqp",
                damping=1e-3, limits=self.limits, constraints=self.constraints,
            )
            self.config.integrate_inplace(vel, dt)
            if np.linalg.norm(self.config.data.site_xpos[self.tcp_id] - target_tcp) < 4e-4:
                break
        return self.config.q[:7].copy()

    def plan_se3(self, p0: np.ndarray, R0: np.ndarray, p1: np.ndarray, R1: np.ndarray, q_init: np.ndarray, n_wp: int = 16):
        self.sync_q(q_init)
        qs = [q_init.copy()]
        for w in range(1, n_wp + 1):
            s = min_jerk(w / n_wp)
            p = (1.0 - s) * p0 + s * p1
            R = slerp_rot(R0, R1, s)
            target_tcp = self.grip_to_tcp(p, R)
            self.ee_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), target_tcp))
            for _ in range(25):
                vel = mink.solve_ik(
                    self.config, self.tasks, dt=0.05, solver="daqp",
                    damping=1e-3, limits=self.limits, constraints=self.constraints,
                )
                self.config.integrate_inplace(vel, 0.05)
                if np.linalg.norm(self.config.data.site_xpos[self.tcp_id] - target_tcp) < 4e-4:
                    break
            qs.append(self.config.q[:7].copy())
        return qs


def init_lying_drinks(model: mujoco.MjModel, data: mujoco.MjData, seed: int = 42):
    """Place 3 drinks lying flat on the table (random yaw) and 3 upright, all well-spaced."""
    rng = np.random.default_rng(seed)
    # Put 3 lying drinks in easy reach (cola, mizone, redbull) and park the other 3 neatly on left side
    spots = [
        (0.10, -0.32, True,  0.35),   # cola: lying horizontally
        (0.08,  0.00, True, -0.55),   # sprite: lying horizontally
        (0.10,  0.32, True,  0.80),   # mizone (tall!): lying horizontally
        (-0.08, -0.46, False, 0.0),   # redbull
        (-0.08,  0.46, False, 0.0),   # yykx
        (0.16,  -0.52, False, 0.0),   # costa
    ]
    for (body, _, _, _), (x, y, lying, base_yaw) in zip(DRINK_SPECS, spots):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        qadr = model.jnt_qposadr[model.body_jntadr[bid]]
        rad, h = DRINK_GEOM[body]
        if lying:
            yaw = base_yaw + float(rng.uniform(-0.25, 0.25))
            # Rotate +90 deg around Y (so body +Z lies along +X), then rotate by yaw around world Z
            R_lay = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
            c, s = math.cos(yaw), math.sin(yaw)
            R_yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
            R = R_yaw @ R_lay
            quat = mink.SO3.from_matrix(R).wxyz
            # Place body origin so cylinder midpoint is at (x, y, rad + 0.002)
            axis_u = R[:, 2]
            p_origin = np.array([x, y, rad + 0.002]) - (0.5 * h) * axis_u
            data.qpos[qadr : qadr + 3] = p_origin
            data.qpos[qadr + 3 : qadr + 7] = quat
        else:
            data.qpos[qadr : qadr + 3] = [x, y, 0.001]
            data.qpos[qadr + 3 : qadr + 7] = [1, 0, 0, 0]

    data.qpos[:7] = FOLDED_HOME
    data.qpos[7:13] = 0.0
    data.ctrl[:7] = FOLDED_HOME
    data.ctrl[7] = 0.0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def run_demo(headless: bool = False, seed: int = 42):
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    ik = Full6DoFMinkIK(model)
    data = mujoco.MjData(model)
    ids = (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "xarm_gripper_base_link"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger"),
    )

    def execute_episode(viewer=None):
        init_lying_drinks(model, data, seed=seed)
        for _ in range(80):
            mujoco.mj_step(model, data)
        data.ctrl[:7] = data.qpos[:7].copy()
        if viewer is not None:
            viewer.sync()
        t_wall = time.perf_counter()
        t_sim = data.time

        def step4():
            if viewer is not None and not viewer.is_running():
                return False
            for _ in range(4):
                mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()
                rem = (t_wall + (data.time - t_sim)) - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
            return True

        def move_joint(qt, g, steps=100):
            q0 = data.qpos[:7].copy()
            for i in range(1, steps + 1):
                s = min_jerk(i / steps)
                data.ctrl[:7] = (1.0 - s) * q0 + s * qt
                data.ctrl[7] = g
                if not step4():
                    return False
            return True

        def move_se3(p0, R0, p1, R1, q_init, g, steps=140, n_wp=16, stop_bid=None, stop_z=None):
            qs = ik.plan_se3(p0, R0, p1, R1, q_init, n_wp=n_wp)
            ss = max(1, steps // n_wp)
            for w in range(n_wp):
                qa, qb = qs[w], qs[w + 1]
                for i in range(1, ss + 1):
                    a = i / ss
                    data.ctrl[:7] = (1.0 - a) * qa + a * qb
                    data.ctrl[7] = g
                    if not step4():
                        return None
                    if stop_bid is not None and data.xpos[stop_bid][2] <= stop_z:
                        data.ctrl[:7] = data.qpos[:7].copy()
                        return data.qpos[:7].copy()
            return qs[-1]

        def close_smooth(p_grasp, R_grasp, q_from, z_comp=0.022, steps=60):
            q_comp = ik.solve_pose(p_grasp + np.array([0.0, 0.0, z_comp]), R_grasp, q_from, max_iters=30)
            for i in range(1, steps + 1):
                s = min_jerk(i / steps)
                data.ctrl[:7] = (1.0 - s) * q_from + s * q_comp
                data.ctrl[7] = 255.0 * s
                if not step4():
                    return None
            return q_comp

        def open_smooth(steps=30):
            for i in range(1, steps + 1):
                data.ctrl[7] = 255.0 * (1.0 - i / steps)
                if not step4():
                    return False
            for _ in range(20):
                if not step4():
                    return False
            return True

        # Process the 3 lying drinks (cola, sprite, mizone)
        for idx in range(3):
            body, cn, obj, (tx, ty, tz) = DRINK_SPECS[idx]
            rad, h = DRINK_GEOM[body]
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
            bpos = data.xpos[bid].copy()
            R_b = data.xmat[bid].reshape(3, 3)
            axis_u = R_b[:, 2].copy()
            p_mid = bpos + 0.50 * h * axis_u

            print(f"[{cn}] Lying at mid={np.round(p_mid, 3)}, up={axis_u[2]:.3f} -> Standing upright...", flush=True)

            # 1) Top-down aligned grasp on lying bottle (pinch right across cylinder equator!)
            R_grasp = make_topdown_aligned_mat(axis_u)
            p_grasp = np.array([p_mid[0], p_mid[1], rad + 0.005])
            p_above = np.array([p_mid[0], p_mid[1], 0.28])
            q1 = ik.solve_pose(p_above, R_grasp, FOLDED_HOME)
            if not move_joint(q1, 0.0, 110): return False
            cq = move_se3(p_above, R_grasp, p_grasp, R_grasp, q1, 0.0, steps=100, n_wp=10)
            if cq is None: return False
            cq = close_smooth(p_grasp, R_grasp, cq, z_comp=0.015, steps=60)
            if cq is None: return False

            # 2) Lift & smoothly rotate 90 deg in mid-air -> bottle stands 100% upright!
            p_lift = np.array([p_mid[0], p_mid[1], 0.30])
            cq = move_se3(p_grasp + [0, 0, 0.015], R_grasp, p_lift, R_grasp, cq, 255.0, steps=100, n_wp=10)
            if cq is None: return False

            # Move to comfortable standing spot on table while rotating to SIDE_UPRIGHT_MAT
            stand_xy = np.array([0.08, p_mid[1]])
            p_rot = np.array([stand_xy[0], stand_xy[1], 0.30])
            cq = move_se3(p_lift, R_grasp, p_rot, SIDE_UPRIGHT_MAT, cq, 255.0, steps=140, n_wp=16)
            if cq is None: return False

            # 3) Lower straight down until bottle bottom touches tabletop (z = 0.003), then release & retract in -X!
            p_set = np.array([stand_xy[0], stand_xy[1], 0.50 * h + 0.002])
            cq = move_se3(p_rot, SIDE_UPRIGHT_MAT, p_set, SIDE_UPRIGHT_MAT, cq, 255.0, steps=120, n_wp=12, stop_bid=bid, stop_z=0.004)
            if cq is None: return False
            for _ in range(25):
                if not step4(): return False
            if not open_smooth(35): return False

            # Back away horizontally in -X so fingers clear the upright bottle cleanly!
            p_cur, _ = get_gripper_center(data, ids[2], ids[3], ids[0])
            p_back = p_cur + np.array([-0.10, 0.0, 0.02])
            cq = move_se3(p_cur, SIDE_UPRIGHT_MAT, p_back, SIDE_UPRIGHT_MAT, cq, 0.0, steps=80, n_wp=8)
            if cq is None: return False
            if not move_joint(FOLDED_HOME, 0.0, 90): return False

            # Let it stand upright on table briefly so the user clearly sees it standing!
            for _ in range(50):
                if not step4(): return False
            up_table = data.xmat[bid].reshape(3, 3)[2, 2]
            print(f"  -> [{cn}] Standing on table! upright={up_table:.3f} (z={data.xpos[bid][2]:.3f})", flush=True)

            # 4) Now re-grasp the upright bottle top-down and place onto the supermarket shelf (Z=+0.12m)!
            bpos2 = data.xpos[bid].copy()
            cap = get_obj_cap_height(obj)
            dep = 0.028 if cap > 0.14 else 0.020
            z_comp = 0.025
            gp = np.array([bpos2[0], bpos2[1], bpos2[2] + cap - dep])
            gpc = gp + np.array([0.0, 0.0, z_comp])
            pp = np.array([tx, ty, tz + cap - dep + z_comp])
            sz = max(gp[2], pp[2], 0.22) + 0.23
            pag = np.array([gp[0], gp[1], sz])
            pap = np.array([pp[0], pp[1], sz])

            q2 = ik.solve_pose(pag, TOP_DOWN_MAT, FOLDED_HOME)
            if not move_joint(q2, 0.0, 100): return False
            cq = move_se3(pag, TOP_DOWN_MAT, gp, TOP_DOWN_MAT, q2, 0.0, steps=90, n_wp=10)
            if cq is None: return False
            cq = close_smooth(gp, TOP_DOWN_MAT, cq, z_comp=z_comp, steps=55)
            if cq is None: return False
            cq = move_se3(gpc, TOP_DOWN_MAT, pag, TOP_DOWN_MAT, cq, 255.0, steps=90, n_wp=10)
            if cq is None: return False
            cq = move_se3(pag, TOP_DOWN_MAT, pap, TOP_DOWN_MAT, cq, 255.0, steps=120, n_wp=12)
            if cq is None: return False
            cq = move_se3(pap, TOP_DOWN_MAT, pp, TOP_DOWN_MAT, cq, 255.0, steps=110, n_wp=12, stop_bid=bid, stop_z=tz + 0.005)
            if cq is None: return False
            for _ in range(15):
                if not step4(): return False
            if not open_smooth(25): return False
            p_rel, _ = get_gripper_center(data, ids[2], ids[3], ids[0])
            cq = move_se3(p_rel, TOP_DOWN_MAT, pap, TOP_DOWN_MAT, cq, 0.0, steps=80, n_wp=8)
            if cq is None: return False
            if not move_joint(FOLDED_HOME, 0.0, 90): return False

            cp = data.xpos[bid]
            up_shelf = data.xmat[bid].reshape(3, 3)[2, 2]
            print(f"  -> [{cn}] Restocked on shelf! pos=({cp[0]:.3f},{cp[1]:.3f},{cp[2]:.3f}) upright={up_shelf:.3f}", flush=True)

        return True

    if headless:
        execute_episode(viewer=None)
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.15, -0.05, 0.25]
            viewer.cam.distance = 2.4
            viewer.cam.azimuth = -35
            viewer.cam.elevation = -18
            while viewer.is_running():
                if not execute_episode(viewer=viewer):
                    break
                time.sleep(1.5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_demo(headless=args.headless, seed=args.seed)
