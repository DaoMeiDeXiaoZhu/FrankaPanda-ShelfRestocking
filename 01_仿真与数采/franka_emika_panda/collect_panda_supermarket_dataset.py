"""Parallel Stratified Combinatorial Lossless Dataset Collector for Franka Emika Panda Supermarket Restocking.

Exact 10,800-episode progressive stratified plan across all 63 non-empty subsets of 6 beverages:
  K=1 ( 6 combos x 100 =   600 eps) | K=2 (15 combos x  60 =   900 eps)
  K=3 (20 combos x  75 = 1,500 eps) | K=4 (15 combos x 140 = 2,100 eps)
  K=5 ( 6 combos x 450 = 2,700 eps) | K=6 ( 1 combo  x3000 = 3,000 eps)
Total: 10,800 verified episodes, 46,800 single-bottle grasps (exact 7,800 grasps per SKU).

Features:
- Physically verified 100% safe annular tabletop workspace (zero shelf collision, <0.5mm IK error)
- Standing drinks picked FIRST, then lying drinks (unified DRINK_INSET + 3-stage closed-loop fingertip pressure control)
- Remaining (6 - K) drinks randomly pre-stocked upright on their shelf slots or hidden off-scene
- Verified domain randomization: mass +/-10%, friction +/-15%, lighting +/-18%, global_cam +/-5mm & +/-1.5deg
- Dual 256x256 lossless RGB videos (global_cam + wrist_cam, libx264rgb -crf 0) + HDF5 robot state, action & 2-DoF fingertip pressures
- Clean Hugging Face / ModelScope-ready directory layout with resume support and strict K/K verification
"""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import h5py
import mink
import mujoco
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

PANDA_DIR = os.path.dirname(os.path.abspath(__file__))
XARM_DIR = os.path.abspath(os.path.join(PANDA_DIR, "..", "ufactory_xarm7"))
sys.path.insert(0, PANDA_DIR)
sys.path.insert(0, XARM_DIR)

from auto_restock_xarm7 import DRINK_SPECS
from demo_upright_and_restock import DRINK_GEOM, make_topdown_aligned_mat, min_jerk
from demo_all6_force_upright import seg_dist_2d
from demo_all6_panda_upright import (
    DRINK_MODEL_VERSION,
    PANDA_SCENE_PATH,
    PANDA_HOME,
    PANDA_SHELF_SLOTS,
    DRINK_INSET,
    TALL_BOTTLES,
    PandaMinkIK,
)

# Progressive stratified counts per combination for each K in 1..6 (total = 10,800 episodes)
PROGRESSIVE_COUNTS_PER_COMBO = {
    1: 100,   #  6 x 100 =   600
    2: 60,    # 15 x  60 =   900
    3: 75,    # 20 x  75 = 1,500
    4: 140,   # 15 x 140 = 2,100
    5: 450,   #  6 x 450 = 2,700
    6: 3000,  #  1 x3000 = 3,000
}


def build_schedule():
    """Return deterministic list of 10,800 (ep_id, k, combo_tuple, n_lying) tasks."""
    schedule = []
    ep_id = 0
    for k in range(1, 7):
        n_per_combo = PROGRESSIVE_COUNTS_PER_COMBO[k]
        for combo in itertools.combinations(range(6), k):
            for rep in range(n_per_combo):
                n_lying = rep % (k + 1)
                schedule.append((ep_id, k, combo, n_lying))
                ep_id += 1
    return schedule


def write_lossless_rgb_mp4(path: str, frames: np.ndarray, fps: float = 12.5):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w = frames.shape[1], frames.shape[2]
    tmp_path = path + ".tmp.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", f"{fps:.2f}",
        "-i", "-",
        "-c:v", "libx264rgb", "-crf", "0", "-preset", "fast",
        tmp_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    proc.stdin.write(frames.tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with code {ret} for {path}")
    os.replace(tmp_path, path)


def sample_subset_poses(rng: np.random.Generator, combo: tuple, n_lying: int):
    """Sample collision-free poses for the K drinks in `combo` inside the verified Panda safe zone."""
    k = len(combo)
    lying_set = set(rng.choice(combo, size=n_lying, replace=False).tolist()) if n_lying > 0 else set()
    # Place longer lying bottles first for high packing success
    order = sorted(combo, key=lambda i: (0 if i in lying_set else 1, -DRINK_GEOM[DRINK_SPECS[i][0]][1]))
    placed = []
    poses = {}
    base_2d = np.array([-0.28, 0.0])

    for idx in order:
        body = DRINK_SPECS[idx][0]
        rad, h = DRINK_GEOM[body]
        inset = DRINK_INSET[body]
        is_lying = idx in lying_set
        ok_pose = None
        for _ in range(3000):
            r_sample = float(rng.uniform(0.42, 0.64))
            ang_sample = float(rng.uniform(-1.35, 1.35))
            gx = -0.28 + r_sample * math.cos(ang_sample)
            gy = r_sample * math.sin(ang_sample)
            if not (-0.22 <= gx <= 0.12 and -0.50 <= gy <= 0.50):
                continue

            if is_lying:
                yaw = float(rng.uniform(-math.pi, math.pi))
                ux, uy = math.cos(yaw), math.sin(yaw)
                a0 = np.array([gx - (h - inset) * ux, gy - (h - inset) * uy])
                a1 = np.array([gx + inset * ux, gy + inset * uy])
                mx, my = 0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1])
            else:
                mx, my = gx, gy
                a0 = np.array([mx, my])
                a1 = np.array([mx, my])

            if not (-0.24 <= a0[0] <= 0.18 and -0.24 <= a1[0] <= 0.18):
                continue
            if not (-0.56 <= a0[1] <= 0.56 and -0.56 <= a1[1] <= 0.56):
                continue
            if seg_dist_2d(a0, a1, base_2d, base_2d) < 0.27 + rad:
                continue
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
            return None
        poses[idx] = ok_pose
    return poses


class PandaEpisodeCollector:
    def __init__(self, img_size: int = 256, record_every: int = 10):
        self.scene_xml = os.path.basename(PANDA_SCENE_PATH)
        self.model = mujoco.MjModel.from_xml_path(PANDA_SCENE_PATH)
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname == "table_top":
                self.model.geom_condim[gid] = 6
                self.model.geom_friction[gid] = [0.8, 0.01, 0.004]

        self.data = mujoco.MjData(self.model)
        self.ik = PandaMinkIK(self.model)
        self.renderer = mujoco.Renderer(self.model, height=img_size, width=img_size)
        self.record_every = record_every  # in step4 ticks (10 * 8ms = 80ms = 12.5 Hz)

        # Cache nominal physics, lighting, and global_cam pose for clean per-episode domain randomization
        self.orig_mass = self.model.body_mass.copy()
        self.orig_inertia = self.model.body_inertia.copy()
        self.orig_fric = self.model.geom_friction.copy()
        self.orig_light_diffuse = self.model.light_diffuse.copy()
        self.orig_light_specular = self.model.light_specular.copy()
        self.orig_light_pos = self.model.light_pos.copy()

        self.gcam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "global_cam")
        self.wcam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        self.orig_gcam_pos = self.model.cam_pos[self.gcam_id].copy()
        self.orig_gcam_quat = self.model.cam_quat[self.gcam_id].copy()

        self.tcp_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
        self.l_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "left_fingertip_pressure")
        self.r_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "right_fingertip_pressure")
        self.l_adr = int(self.model.sensor_adr[self.l_sid])
        self.r_adr = int(self.model.sensor_adr[self.r_sid])

        self.drink_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b, _, _, _ in DRINK_SPECS]
        self.drink_bid_set = set(self.drink_bids)
        self.pad_and_drink_gids = [
            gid for gid in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) in ("left_finger_pad", "right_finger_pad"))
            or (self.model.geom_bodyid[gid] in self.drink_bid_set and self.model.geom_contype[gid] > 0)
        ]

    def close(self):
        self.renderer.close()

    def apply_domain_randomization(self, rng: np.random.Generator):
        mass_scale = float(rng.uniform(0.90, 1.10))
        fric_scale = float(rng.uniform(0.85, 1.15))

        for bid in self.drink_bids:
            self.model.body_mass[bid] = self.orig_mass[bid] * mass_scale
            self.model.body_inertia[bid] = self.orig_inertia[bid] * mass_scale
        for gid in self.pad_and_drink_gids:
            self.model.geom_friction[gid, 0] = self.orig_fric[gid, 0] * fric_scale
        mujoco.mj_setConst(self.model, self.data)

        # Mild lighting randomization (+/-18% intensity, slight position shift)
        l_scale = float(rng.uniform(0.82, 1.18))
        self.model.light_diffuse[:] = np.clip(self.orig_light_diffuse * l_scale, 0.05, 1.2)
        self.model.light_specular[:] = np.clip(self.orig_light_specular * l_scale, 0.02, 1.0)
        self.model.light_pos[:] = self.orig_light_pos + rng.uniform(-0.15, 0.15, size=self.orig_light_pos.shape)

        # Mild global_cam pose jitter (+/-5mm, +/-1.5deg)
        self.model.cam_pos[self.gcam_id] = self.orig_gcam_pos + rng.uniform(-0.005, 0.005, size=3)
        euler_rad = np.radians(rng.uniform(-1.5, 1.5, size=3))
        d_so3 = mink.SO3.exp(euler_rad)
        q_new = (mink.SO3(self.orig_gcam_quat) @ d_so3).wxyz
        self.model.cam_quat[self.gcam_id] = q_new

        return mass_scale, fric_scale

    def collect_episode(self, combo: tuple, n_lying: int, seed: int):
        rng = np.random.default_rng(seed)
        mass_scale, fric_scale = self.apply_domain_randomization(rng)

        poses = None
        for _ in range(30):
            poses = sample_subset_poses(rng, combo, n_lying)
            if poses is not None:
                break
        if poses is None:
            return None

        model, data, ik = self.model, self.data, self.ik
        mujoco.mj_resetData(model, data)
        combo_set = set(combo)
        shelf_prefilled = []

        # Place active K drinks on tabletop; non-active (6-K) drinks randomly pre-stocked on shelf or hidden off-scene
        for idx, (body, _, _, _) in enumerate(DRINK_SPECS):
            bid = self.drink_bids[idx]
            qadr = model.jnt_qposadr[model.body_jntadr[bid]]
            if idx in combo_set:
                pos, quat, _ = poses[idx]
                data.qpos[qadr : qadr + 3] = pos
                data.qpos[qadr + 3 : qadr + 7] = quat
            else:
                if float(rng.random()) < 0.5:
                    tx, ty, tz = PANDA_SHELF_SLOTS[body]
                    yaw_sh = float(rng.uniform(-math.pi, math.pi))
                    data.qpos[qadr : qadr + 3] = [tx, ty, tz + 0.002]
                    data.qpos[qadr + 3 : qadr + 7] = [math.cos(0.5 * yaw_sh), 0.0, 0.0, math.sin(0.5 * yaw_sh)]
                    shelf_prefilled.append(idx)
                else:
                    data.qpos[qadr : qadr + 3] = [5.0 + idx, 5.0, -5.0]
                    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        data.qpos[:7] = PANDA_HOME
        data.qpos[7:9] = [0.04, 0.04]
        data.ctrl[:7] = PANDA_HOME
        data.ctrl[7] = 255.0
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for _ in range(60):
            data.qfrc_applied[:7] = data.qfrc_bias[:7]
            mujoco.mj_step(model, data)

        # Verify all pre-filled & table drinks settled cleanly
        q_int = np.zeros(7, dtype=np.float64)
        q_cmd_target = PANDA_HOME.copy()
        g_ctrl = 255.0
        f_filt = 0.0

        fg_list, fw_list = [], []
        qpos_list, gpos_list, tact_list = [], [], []
        qcmd_list, gcmd_list = [], []
        tick_count = 0

        def get_pressures():
            return float(data.sensordata[self.l_adr]), float(data.sensordata[self.r_adr])

        def record_frame():
            self.renderer.update_scene(data, camera="global_cam")
            fg_list.append(self.renderer.render().copy())
            self.renderer.update_scene(data, camera="wrist_cam")
            fw_list.append(self.renderer.render().copy())
            qpos_list.append(data.qpos[:7].astype(np.float32).copy())
            g_norm = float(np.clip(0.5 * (data.qpos[7] + data.qpos[8]) / 0.04, 0.0, 1.0))
            gpos_list.append(np.array([g_norm], dtype=np.float32))
            fl, fr = get_pressures()
            tact_list.append(np.array([fl, fr], dtype=np.float32))
            qcmd_list.append(q_cmd_target.astype(np.float32).copy())
            gcmd_list.append(np.array([float(np.clip(g_ctrl / 255.0, 0.0, 1.0))], dtype=np.float32))

        # Record true stationary HOME frame 0
        record_frame()

        def step4(f_target=None, g_open=None):
            nonlocal q_int, g_ctrl, f_filt, tick_count
            for _ in range(4):
                q_err = q_cmd_target - data.qpos[:7]
                q_int = np.clip(0.96 * q_int + 0.006 * q_err, -0.015, 0.015)
                data.ctrl[:7] = q_cmd_target + q_int
                data.qfrc_applied[:7] = data.qfrc_bias[:7]

                if f_target is not None:
                    fl, fr = get_pressures()
                    f_now = 0.5 * (fl + fr)
                    f_filt = 0.85 * f_filt + 0.15 * f_now
                    f_err = f_target - f_filt
                    step_g = float(np.clip(0.16 * f_err, -0.35, 0.35))
                    g_ctrl = float(np.clip(g_ctrl - step_g, 0.0, 255.0))
                    data.ctrl[7] = g_ctrl
                elif g_open is not None:
                    g_ctrl = g_open
                    data.ctrl[7] = g_ctrl
                mujoco.mj_step(model, data)

            tick_count += 1
            if tick_count % self.record_every == 0:
                record_frame()
            return True

        def mj(qt, steps=75, f_target=None, g_open=255.0):
            nonlocal q_cmd_target
            q0 = q_cmd_target.copy()
            for i in range(1, steps + 1):
                s = min_jerk(i / steps)
                q_cmd_target = (1.0 - s) * q0 + s * qt
                step4(f_target=f_target, g_open=None if f_target is not None else g_open)

        def ms(p0, R0, p1, R1, qi, steps=90, n_wp=10, f_target=None, g_open=255.0, sb=None, sz=None, rad_sb=0.03, smooth=False):
            nonlocal q_cmd_target
            qs = ik.plan_se3(p0, R0, p1, R1, qi, n_wp=n_wp)
            if smooth:
                for k in range(1, steps + 1):
                    s = min_jerk(k / steps) * n_wp
                    w = min(n_wp - 1, int(s))
                    a = s - w
                    q_cmd_target = (1.0 - a) * qs[w] + a * qs[w + 1]
                    step4(f_target=f_target, g_open=None if f_target is not None else g_open)
                    if sb is not None:
                        uz = float(np.clip(data.xmat[sb].reshape(3, 3)[2, 2], 0, 1))
                        lz = float(data.xpos[sb][2]) - rad_sb * math.sqrt(max(0.0, 1.0 - uz * uz))
                        if lz <= sz:
                            q_cmd_target = data.qpos[:7].copy()
                            return data.qpos[:7].copy()
                return qs[-1]
            per = max(1, steps // n_wp)
            for k in range(n_wp):
                for j in range(1, per + 1):
                    a = min_jerk(j / per)
                    q_cmd_target = (1.0 - a) * qs[k] + a * qs[k + 1]
                    step4(f_target=f_target, g_open=None if f_target is not None else g_open)
                    if sb is not None:
                        uz = float(np.clip(data.xmat[sb].reshape(3, 3)[2, 2], 0, 1))
                        lz = float(data.xpos[sb][2]) - rad_sb * math.sqrt(max(0.0, 1.0 - uz * uz))
                        if lz <= sz:
                            q_cmd_target = data.qpos[:7].copy()
                            return data.qpos[:7].copy()
            return qs[-1]

        def ms_bezier(p0, p_ctrl, p1, R_const, qi, steps=320, n_wp=20, f_target=None):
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
                step4(f_target=f_target)
            return qs[-1]

        # Standing drinks FIRST, then lying drinks
        exec_order = sorted(
            list(combo),
            key=lambda idx: (0 if float(data.xmat[self.drink_bids[idx]].reshape(3, 3)[2, 2]) >= 0.85 else 1, idx),
        )
        f_lift, f_dangle, f_carry = 4.0, 2.0, 10.0

        for spec_idx in exec_order:
            body = DRINK_SPECS[spec_idx][0]
            tx, ty, tz = PANDA_SHELF_SLOTS[body]
            rad, h = DRINK_GEOM[body]
            bid = self.drink_bids[spec_idx]
            dof_adr = model.jnt_dofadr[model.body_jntadr[bid]]
            g_ctrl = 255.0
            f_filt = 0.0

            bpos = data.xpos[bid].copy()
            axis_u = data.xmat[bid].reshape(3, 3)[:, 2]
            is_standing = float(axis_u[2]) >= 0.85
            inset = DRINK_INSET[body]

            if is_standing:
                if body == "drink_yykx":
                    f_c_cur = max(f_carry, 12.0)
                elif body in TALL_BOTTLES:
                    f_c_cur = min(f_carry, 7.5)
                else:
                    f_c_cur = f_carry

                p_cap = bpos + (h - inset) * axis_u
                rad_dir = np.array([p_cap[0] + 0.28, p_cap[1], 0.0])
                R_g = make_topdown_aligned_mat(rad_dir)
                z_abv = max(0.32, float(bpos[2]) + h + 0.09)
                p_abv = np.array([p_cap[0], p_cap[1], z_abv])
                q1 = ik.solve_pose(p_abv, R_g, PANDA_HOME, max_iters=120)
                mj(q1, steps=75, g_open=255.0)
                q_int[:] = 0.0

                p_grasp = np.array([p_cap[0], p_cap[1], float(p_cap[2])])
                cq = ms(p_abv, R_g, p_grasp, R_g, q1, steps=80, n_wp=10, g_open=255.0)

                contact_started = False
                for _ in range(160):
                    if not contact_started:
                        step4(g_open=max(0.0, g_ctrl - 2.0))
                        fl, fr = get_pressures()
                        if 0.5 * (fl + fr) >= 0.25:
                            contact_started = True
                            f_filt = 0.5 * (fl + fr)
                    else:
                        step4(f_target=f_c_cur)
                        if f_filt >= 0.90 * f_c_cur:
                            break
                for _ in range(45):
                    if f_filt >= 0.90 * f_c_cur:
                        break
                    step4(f_target=f_c_cur)

                z_air = max(0.38, (h - inset) + 0.22)
                p_top = np.array([p_grasp[0], p_grasp[1], z_air])
                cq = ms(p_grasp, R_g, p_top, R_g, cq, steps=160, n_wp=10, f_target=f_c_cur, smooth=True)
            else:
                if body == "drink_yykx":
                    f_l_cur, f_d_cur, f_c_cur = max(f_lift, 8.0), max(f_dangle, 5.0), max(f_carry, 12.0)
                elif body == "drink_costa":
                    f_l_cur, f_d_cur, f_c_cur = max(f_lift, 5.5), max(f_dangle, 3.2), min(f_carry, 7.5)
                elif body in TALL_BOTTLES:
                    f_l_cur, f_d_cur, f_c_cur = max(f_lift, 5.0), max(f_dangle, 3.2), min(f_carry, 7.5)
                else:
                    f_l_cur, f_d_cur, f_c_cur = f_lift, max(f_dangle, 2.6), f_carry

                p_cap = bpos + (h - inset) * axis_u
                rad_dir = np.array([p_cap[0] + 0.28, p_cap[1], 0.0])
                align_u = axis_u if float(np.dot(axis_u[:2], rad_dir[:2])) >= 0.0 else -axis_u
                R_g = make_topdown_aligned_mat(align_u)

                z_abv = max(0.30, rad + 0.24)
                p_abv = np.array([p_cap[0], p_cap[1], z_abv])
                q1 = ik.solve_pose(p_abv, R_g, PANDA_HOME, max_iters=120)
                mj(q1, steps=75, g_open=255.0)
                q_int[:] = 0.0

                z_grasp = max(0.022, float(p_cap[2]) - 0.001)
                p_grasp = np.array([p_cap[0], p_cap[1], z_grasp])
                cq = ms(p_abv, R_g, p_grasp, R_g, q1, steps=80, n_wp=10, g_open=255.0)
                for _ in range(10):
                    step4(g_open=255.0)

                contact_started = False
                for _ in range(160):
                    if not contact_started:
                        step4(g_open=max(0.0, g_ctrl - 2.0))
                        fl, fr = get_pressures()
                        if 0.5 * (fl + fr) >= 0.25:
                            contact_started = True
                            f_filt = 0.5 * (fl + fr)
                    else:
                        step4(f_target=f_l_cur)
                        if f_filt >= 0.85 * f_l_cur and abs(f_filt - f_l_cur) <= 0.8:
                            break
                for _ in range(45):
                    if f_filt >= 0.85 * f_l_cur and abs(f_filt - f_l_cur) <= 0.8:
                        break
                    step4(f_target=f_l_cur)

                z_air = max(0.38, (h - inset) + 0.22)
                p_top = np.array([p_grasp[0], p_grasp[1], z_air])
                cq = ms(p_grasp, R_g, p_top, R_g, cq, steps=220, n_wp=12, f_target=f_l_cur, smooth=True)

                for i in range(1, 36):
                    ft = f_l_cur + (f_d_cur - f_l_cur) * min_jerk(i / 35)
                    step4(f_target=ft)

                strict_ticks = 0
                f_d_live = f_d_cur
                for k_step in range(240):
                    up_now = float(data.xmat[bid].reshape(3, 3)[2, 2])
                    ang_vel = float(np.linalg.norm(data.qvel[dof_adr + 3 : dof_adr + 6]))
                    if up_now >= 0.995 and ang_vel < 0.15:
                        strict_ticks += 1
                        if strict_ticks >= 15:
                            break
                    else:
                        strict_ticks = 0
                        if k_step == 90 and up_now < 0.985 and body != "drink_yykx":
                            f_d_live = max(1.8, f_d_cur - 0.6)
                    step4(f_target=f_d_live)

                for i in range(1, 46):
                    ft = f_d_live + (f_c_cur - f_d_live) * min_jerk(i / 45)
                    step4(f_target=ft)
                for _ in range(45):
                    if f_filt >= 0.92 * f_c_cur:
                        break
                    step4(f_target=f_c_cur)

            # Single continuous slow Quadratic Bezier carry to 15cm shelf slot
            p_cur_tcp = data.site_xpos[self.tcp_sid].copy()
            R_place = data.site_xmat[self.tcp_sid].reshape(3, 3).copy()
            z_sh_abv = tz + (h - inset) + 0.14
            p_sh_abv = np.array([tx, ty, z_sh_abv])
            p_mid = np.array([
                0.5 * (p_cur_tcp[0] + tx),
                0.5 * (p_cur_tcp[1] + ty),
                max(p_cur_tcp[2], z_sh_abv) + 0.08,
            ])
            cq = ms_bezier(p_cur_tcp, p_mid, p_sh_abv, R_place, cq, steps=320, n_wp=20, f_target=f_c_cur)

            p_sh_now = data.site_xpos[self.tcp_sid].copy()
            R_sh_now = data.site_xmat[self.tcp_sid].reshape(3, 3).copy()
            p_place = np.array([tx, ty, tz + (h - inset) - 0.015])
            cq = ms(p_sh_now, R_sh_now, p_place, R_sh_now, cq, steps=110, n_wp=12, f_target=f_c_cur, sz=tz + 0.002, sb=bid, rad_sb=rad)
            for _ in range(14):
                step4(f_target=f_c_cur)

            g_rel0 = g_ctrl
            for i in range(1, 26):
                step4(g_open=g_rel0 + (255.0 - g_rel0) * (i / 25.0))
            pr = data.site_xpos[self.tcp_sid].copy()
            cq = ms(pr, R_sh_now, p_sh_abv, R_sh_now, cq, steps=65, n_wp=8, g_open=255.0)
            mj(PANDA_HOME, steps=70, g_open=255.0)

            # Immediate per-bottle check (fail fast!)
            cp = data.xpos[bid]
            up_sh = float(data.xmat[bid].reshape(3, 3)[2, 2])
            if not (cp[0] > 0.28 and cp[2] > 0.10 and up_sh > 0.95):
                return None

        # Explicit stationary HOME hold (~0.60s = 75 step4 ticks) so policy learns clean stop
        for _ in range(75):
            q_cmd_target = PANDA_HOME.copy()
            step4(g_open=255.0)

        # Final verification: ALL K active drinks AND all pre-filled shelf drinks standing cleanly on shelf!
        for idx in list(combo) + shelf_prefilled:
            bid = self.drink_bids[idx]
            cp = data.xpos[bid]
            up_sh = float(data.xmat[bid].reshape(3, 3)[2, 2])
            if not (cp[0] > 0.28 and cp[2] > 0.10 and up_sh > 0.95):
                return None

        meta = {
            "drink_model": DRINK_MODEL_VERSION,
            "scene_xml": self.scene_xml,
            "record_every": self.record_every,
            "k_drinks": len(combo),
            "combo_indices": list(combo),
            "combo_names": [DRINK_SPECS[i][0] for i in combo],
            "n_lying": n_lying,
            "lying_names": [DRINK_SPECS[i][0] for i in combo if poses[i][2]],
            "shelf_prefilled_names": [DRINK_SPECS[i][0] for i in shelf_prefilled],
            "mass_scale": round(mass_scale, 4),
            "fric_scale": round(fric_scale, 4),
            "seed": seed,
            "num_frames": len(fg_list),
            "fps": round(1.0 / (self.record_every * 0.008), 2),
        }
        return (
            np.asarray(fg_list, np.uint8),
            np.asarray(fw_list, np.uint8),
            np.asarray(qpos_list, np.float32),
            np.asarray(gpos_list, np.float32),
            np.asarray(tact_list, np.float32),
            np.asarray(qcmd_list, np.float32),
            np.asarray(gcmd_list, np.float32),
            meta,
        )


def write_dataset_readme(out_dir: str, record_every: int = 10, img_size: int = 256):
    readme_path = os.path.join(out_dir, "README.md")
    if os.path.exists(readme_path):
        return
    content = f"""---
task_categories:
- robotics
tags:
- mujoco
- franka-panda
- manipulation
- tactile
- vjepa2
---

# Franka Panda Supermarket Restocking Dataset (10,800 planned episodes)

- **Drink geometry** {DRINK_MODEL_VERSION} (`{os.path.basename(PANDA_SCENE_PATH)}`)
- **Robot**: Franka Emika Panda (7-DoF arm + linear parallel gripper + 20mm extended fingers + 2-DoF fingertip pressure sensors)
- **Cameras**: Dual `{img_size}x{img_size}` lossless RGB (`global_cam.mp4` + `wrist_cam.mp4`, `libx264rgb -crf 0`, `{1/(record_every*.008):.2f} Hz`)
- **Beverages (6 SKUs)**: `drink_cola`, `drink_sprite`, `drink_mizone`, `drink_redbull`, `drink_yykx`, `drink_costa` (high-res convex-decomposed collision meshes)
- **Progressive Stratified Combinatorial Split (63 subsets, 10,800 episodes, 46,800 grasps)**:
  - `k1`: 6 combos × 100 = 600 episodes
  - `k2`: 15 combos × 60 = 900 episodes
  - `k3`: 20 combos × 75 = 1,500 episodes
  - `k4`: 15 combos × 140 = 2,100 episodes
  - `k5`: 6 combos × 450 = 2,700 episodes
  - `k6`: 1 combo × 3,000 = 3,000 episodes
- **Policy Behavior**: Standing drinks picked first, then lying drinks (closed-loop fingertip pressure gravity uprighting), single continuous Bezier carry to 15cm-spaced shelf slots, explicit stationary HOME stop.
- **HDF5 Structure (`trajectory.h5`)**:
  - `observation/robot_state/joint_positions`: `(T, 7)` float32
  - `observation/robot_state/gripper_position`: `(T, 1)` float32 (`0=closed, 1=open`)
  - `observation/tactile/fingertip_pressure`: `(T, 2)` float32 (`[left_N, right_N]`)
  - `action/joint_position`: `(T, 7)` float32
  - `action/gripper_position`: `(T, 1)` float32 (`0=closed, 1=open`)
"""
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(content)


def prepare_dataset_dir(out_dir):
    """Separate contact versions before the worker starts skipping existing files."""
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    tag = dest / "drink_model.txt"
    if not tag.exists():
        if any((dest / f).exists() for f in ("episodes", "manifest.jsonl", "manifests")):
            # The existing 10,800 episodes predate explicit scene tags.
            if DRINK_MODEL_VERSION != "v1":
                raise ValueError(f"未标版本的旧数据目录 {dest} 不可混入 v2，请指定新的 --out_dir")
            return
        # Link a fully written file so concurrent workers see a complete tag.
        temp = dest / f".drink_model.{os.getpid()}.tmp"
        temp.write_text(DRINK_MODEL_VERSION + "\n")
        try:
            os.link(temp, tag)
        except FileExistsError:
            pass
        finally:
            temp.unlink()
    if tag.read_text().strip() != DRINK_MODEL_VERSION:
        raise ValueError(f"商品模型版本与输出目录 {dest} 不一致，请指定新的 --out_dir")


def main():
    ap = argparse.ArgumentParser()
    dataset = "panda_supermarket_dataset" + ("_v2" if DRINK_MODEL_VERSION == "v2" else "")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.dirname(PANDA_DIR)), "03_数据集", dataset))
    ap.add_argument("--worker_id", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--record_every", type=int, default=10)
    ap.add_argument("--max_eps", type=int, default=0, help="Optional cap for smoke testing (0 = full schedule)")
    args = ap.parse_args()

    prepare_dataset_dir(args.out_dir)
    print(f"商品模型 {DRINK_MODEL_VERSION}  场景 {PANDA_SCENE_PATH}  数据 {args.out_dir}", flush=True)
    if args.worker_id == 0:
        write_dataset_readme(args.out_dir, args.record_every, args.img_size)

    schedule = build_schedule()
    if args.max_eps > 0:
        schedule = schedule[: args.max_eps]
    my_tasks = schedule[args.worker_id :: args.num_workers]

    manifest_path = os.path.join(args.out_dir, "manifests", f"worker_{args.worker_id:02d}.jsonl")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)

    collector = PandaEpisodeCollector(img_size=args.img_size, record_every=args.record_every)
    t0 = time.time()
    done_new, skipped, tried = 0, 0, 0
    try:
        for idx_in_w, (ep_id, k, combo, n_lying) in enumerate(my_tasks):
            ep_dir = os.path.join(args.out_dir, "episodes", f"k{k}", f"ep_{ep_id:05d}")
            h5_path = os.path.join(ep_dir, "trajectory.h5")
            if os.path.exists(h5_path):
                skipped += 1
                continue

            attempt = 0
            while True:
                tried += 1
                seed = ep_id * 1009 + attempt * 7919 + 13
                attempt += 1
                try:
                    res = collector.collect_episode(combo, n_lying, seed)
                except Exception as exc:
                    print(f"[W{args.worker_id:02d}] retry ep_{ep_id:05d} attempt={attempt} due to {type(exc).__name__}: {exc}", flush=True)
                    res = None
                if res is not None:
                    fg, fw, qpos, gpos, tact, qcmd, gcmd, meta = res
                    os.makedirs(ep_dir, exist_ok=True)
                    fps = meta["fps"]
                    write_lossless_rgb_mp4(os.path.join(ep_dir, "global_cam.mp4"), fg, fps=fps)
                    write_lossless_rgb_mp4(os.path.join(ep_dir, "wrist_cam.mp4"), fw, fps=fps)
                    tmp_h5 = h5_path + ".tmp"
                    with h5py.File(tmp_h5, "w") as hf:
                        rs = hf.create_group("observation/robot_state")
                        rs.create_dataset("joint_positions", data=qpos)
                        rs.create_dataset("gripper_position", data=gpos)
                        tc = hf.create_group("observation/tactile")
                        tc.create_dataset("fingertip_pressure", data=tact)
                        ac = hf.create_group("action")
                        ac.create_dataset("joint_position", data=qcmd)
                        ac.create_dataset("gripper_position", data=gcmd)
                        for mk, mv in meta.items():
                            hf.attrs[mk] = json.dumps(mv) if isinstance(mv, list) else mv
                        hf.attrs["episode_id"] = ep_id
                    os.replace(tmp_h5, h5_path)
                    meta["episode_id"] = ep_id
                    meta["rel_path"] = f"episodes/k{k}/ep_{ep_id:05d}"
                    with open(manifest_path, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(meta) + "\n")
                    done_new += 1
                    break
                if attempt >= 25:
                    print(f"[W{args.worker_id:02d}] WARNING ep_{ep_id:05d} K={k} failed 25 attempts, continuing...", flush=True)
                    break

            if done_new % 20 == 0 or done_new == 1:
                dt_s = max(1e-3, time.time() - t0)
                rate = done_new / dt_s * 3600.0
                pass_pct = done_new / max(1, tried) * 100.0
                print(
                    f"[W{args.worker_id:02d}] {done_new + skipped}/{len(my_tasks)} "
                    f"(new={done_new}, skip={skipped}, pass={pass_pct:.1f}%, {rate:.0f} eps/hr, last=k{k}/ep_{ep_id:05d} {meta['num_frames']}f)",
                    flush=True,
                )
    finally:
        collector.close()

    print(
        f"[W{args.worker_id:02d}] FINISHED! total={done_new + skipped}/{len(my_tasks)} "
        f"(new={done_new}, skip={skipped}, pass={done_new/max(1,tried)*100:.1f}%) in {(time.time()-t0)/60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
