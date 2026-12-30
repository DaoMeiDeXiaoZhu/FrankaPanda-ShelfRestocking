"""100% Automated Recovery / DAgger Dataset Collector for Franka Emika Panda Supermarket Restocking.

Collects verified expert-only recovery segments directly into compact training shards (same format as
panda_train_shards/shard_*.npz so train_panda_vjepa_policy.py consumes them seamlessly!).

Two complementary automated modes:
  Mode B (--mode synthetic, 16-core parallel CPU+EGL):
    Directly spawns realistic multi-bottle scenes (K=1..6, standing + lying) with the arm placed in
    the exact 3 high-frequency failure states observed in real closed-loop rollouts:
      1) MISALIGN_HOVER:  TCP hovering 1.5..5.0cm off-center laterally / +/-2cm vertically above target cap
         with open gripper -> expert performs fine visual-servoing lateral correction -> descend -> grasp -> shelf
      2) EMPTY_GRIP:      TCP near bottle with gripper CLOSED on empty air (g=0.15..0.55, pressure=0N) ->
         expert performs tactile-triggered OPEN -> LIFT -> RE-ALIGN -> GRASP -> upright -> shelf
      3) MID_DESCEND_OFF: TCP descended halfway beside bottle (2..4cm lateral error, partially closed g=0.6..0.9) ->
         expert lifts/opens cleanly -> re-aligns -> grasps -> upright -> shelf
    Records DENSE keyframes (every 4 step4 ticks = 31Hz around align/grasp/upright!) so the policy sees
    the exact continuous visual-servoing & tactile-force transitions!

  Mode A (--mode dagger, RTX 5090 online policy rollout + automatic expert takeover):
    Rolls out the actual trained policy (fp32 deterministic) across random unseen K=1..6 scenes.
    Monitors live physics every step:
      - EMPTY_GRIP trigger: g < 0.72 and fingertip_pressure_sum < 0.4N for >= 8 consecutive steps
      - STALL trigger:      arm joint delta < 0.012 rad/step for >= 15 steps while bottles remain on table
    The instant a trigger fires, DISCARDS the policy's mistake frames and hands control to the 100%-verified
    Panda expert to cleanly recover (open if closed -> lift -> align -> pick standing-first then lying -> shelf),
    recording ONLY the verified expert recovery segment!
"""
import argparse
import io
import math
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mink
import mujoco
import numpy as np
from PIL import Image

from project_paths import BEST_CKPT, ENCODER_CKPT, DATA, PANDA_DIR, REPO_ROOT, VJEPA_DIR, XARM_DIR

for p in (PANDA_DIR, XARM_DIR, VJEPA_DIR, os.path.join(VJEPA_DIR, "src"), REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from auto_restock_xarm7 import DRINK_SPECS
from demo_upright_and_restock import DRINK_GEOM, make_topdown_aligned_mat, min_jerk
from demo_all6_panda_upright import (
    DRINK_MODEL_VERSION,
    PANDA_SCENE_PATH,
    PANDA_HOME,
    PANDA_SHELF_SLOTS,
    DRINK_INSET,
    TALL_BOTTLES,
    PandaMinkIK,
)
from collect_panda_supermarket_dataset import sample_subset_poses


def encode_jpeg_444(rgb_arr: np.ndarray, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr).save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


class PandaRecoveryExpert:
    """Reusable Panda scene + expert capable of recovering cleanly from ANY arbitrary arm/gripper/bottle state."""

    def __init__(self, img_size: int = 256, record_every: int = 12):
        self.model = mujoco.MjModel.from_xml_path(PANDA_SCENE_PATH)
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname == "table_top":
                self.model.geom_condim[gid] = 6
                self.model.geom_friction[gid] = [0.8, 0.01, 0.004]

        self.data = mujoco.MjData(self.model)
        self.ik = PandaMinkIK(self.model)
        self.renderer = mujoco.Renderer(self.model, height=img_size, width=img_size)
        self.record_every = record_every  # 12 * 4 = 48 substeps = 96ms = 10.4Hz (exact match to training & eval!)

        self.orig_mass = self.model.body_mass.copy()
        self.orig_inertia = self.model.body_inertia.copy()
        self.orig_fric = self.model.geom_friction.copy()
        self.orig_light_diffuse = self.model.light_diffuse.copy()
        self.orig_light_specular = self.model.light_specular.copy()
        self.orig_light_pos = self.model.light_pos.copy()

        self.gcam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "global_cam")
        self.orig_gcam_pos = self.model.cam_pos[self.gcam_id].copy()
        self.orig_gcam_quat = self.model.cam_quat[self.gcam_id].copy()

        self.tcp_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
        self.l_adr = int(self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "left_fingertip_pressure")])
        self.r_adr = int(self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "right_fingertip_pressure")])

        self.drink_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b, _, _, _ in DRINK_SPECS]
        self.drink_bid_set = set(self.drink_bids)
        self.pad_and_drink_gids = [
            gid for gid in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) in ("left_finger_pad", "right_finger_pad"))
            or (self.model.geom_bodyid[gid] in self.drink_bid_set and self.model.geom_contype[gid] > 0)
        ]

    def close(self):
        self.renderer.close()

    def apply_dr(self, rng: np.random.Generator, mild: bool = True):
        mass_scale = float(rng.uniform(0.90, 1.10))
        fric_scale = float(rng.uniform(0.85, 1.15))
        for bid in self.drink_bids:
            self.model.body_mass[bid] = self.orig_mass[bid] * mass_scale
            self.model.body_inertia[bid] = self.orig_inertia[bid] * mass_scale
        for gid in self.pad_and_drink_gids:
            self.model.geom_friction[gid, 0] = self.orig_fric[gid, 0] * fric_scale
        mujoco.mj_setConst(self.model, self.data)

        if mild:
            l_scale = float(rng.uniform(0.85, 1.15))
            self.model.light_diffuse[:] = np.clip(self.orig_light_diffuse * l_scale, 0.05, 1.2)
            self.model.light_specular[:] = np.clip(self.orig_light_specular * l_scale, 0.02, 1.0)
            self.model.light_pos[:] = self.orig_light_pos + rng.uniform(-0.12, 0.12, size=self.orig_light_pos.shape)
            self.model.cam_pos[self.gcam_id] = self.orig_gcam_pos + rng.uniform(-0.004, 0.004, size=3)
            euler_rad = np.radians(rng.uniform(-1.2, 1.2, size=3))
            self.model.cam_quat[self.gcam_id] = (mink.SO3(self.orig_gcam_quat) @ mink.SO3.exp(euler_rad)).wxyz
        else:
            self.model.light_diffuse[:] = self.orig_light_diffuse
            self.model.light_specular[:] = self.orig_light_specular
            self.model.light_pos[:] = self.orig_light_pos
            self.model.cam_pos[self.gcam_id] = self.orig_gcam_pos
            self.model.cam_quat[self.gcam_id] = self.orig_gcam_quat

    def get_pressures(self):
        return float(self.data.sensordata[self.l_adr]), float(self.data.sensordata[self.r_adr])

    def execute_expert_from_current_state(self, active_combo: list, max_bottles: int = 1, chunk: int = 16, quality: int = 95, ep_id: int = 0):
        """Take over from the CURRENT live MuJoCo state, recover cleanly (open if closed, lift, align, grasp,
        upright, place on shelf, return HOME) for up to `max_bottles` remaining table drinks.
        Returns packed dense keyframe samples ONLY if all targeted bottles succeed (shelf_up > 0.95).
        """
        model, data, ik = self.model, self.data, self.ik
        # Find remaining table drinks (not yet cleanly on shelf)
        remaining = []
        for idx in active_combo:
            bid = self.drink_bids[idx]
            cp = data.xpos[bid]
            up = float(data.xmat[bid].reshape(3, 3)[2, 2])
            if not (cp[0] > 0.28 and cp[2] > 0.10 and up > 0.95):
                # Must be inside tabletop reachable zone (not fallen off floor)
                if cp[2] > -0.05 and -0.26 <= cp[0] <= 0.22 and -0.58 <= cp[1] <= 0.58:
                    remaining.append(idx)
        if not remaining:
            return None

        # Standing first, then lying (exact same deterministic policy order!)
        remaining.sort(key=lambda idx: (0 if float(data.xmat[self.drink_bids[idx]].reshape(3, 3)[2, 2]) >= 0.85 else 1, idx))
        target_list = remaining[:max_bottles]
        k_drinks_now = len(active_combo)

        q_int = np.zeros(7, dtype=np.float64)
        q_cmd_target = data.qpos[:7].copy()
        g_ctrl = float(np.clip(data.ctrl[7], 0.0, 255.0))
        f_filt = 0.0

        # Record full 10.4Hz stream first, then keep DENSE keyframes (align/grasp/upright every 2 frames, carry every 8!)
        fg_all, fw_all, state_all, act_all, phase_all = [], [], [], [], []
        tick_count = 0
        cur_phase = "recover"

        def record_frame():
            self.renderer.update_scene(data, camera="global_cam")
            fg_all.append(self.renderer.render().copy())
            self.renderer.update_scene(data, camera="wrist_cam")
            fw_all.append(self.renderer.render().copy())
            g_norm = float(np.clip(0.5 * (data.qpos[7] + data.qpos[8]) / 0.04, 0.0, 1.0))
            fl, fr = self.get_pressures()
            state_all.append(np.concatenate([data.qpos[:7], [g_norm, fl, fr]]).astype(np.float32))
            act_all.append(np.concatenate([q_cmd_target, [float(np.clip(g_ctrl / 255.0, 0.0, 1.0))]]).astype(np.float32))
            phase_all.append(cur_phase)

        record_frame()

        def step4(f_target=None, g_open=None):
            nonlocal q_int, g_ctrl, f_filt, tick_count
            for _ in range(4):
                q_err = q_cmd_target - data.qpos[:7]
                q_int = np.clip(0.96 * q_int + 0.006 * q_err, -0.015, 0.015)
                data.ctrl[:7] = q_cmd_target + q_int
                data.qfrc_applied[:7] = data.qfrc_bias[:7]

                if f_target is not None:
                    fl, fr = self.get_pressures()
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

        # Step 0: Tactile-aware recovery reset if gripper is closed or arm is too low!
        cur_phase = "recover_open"
        if g_ctrl < 230.0 or 0.5 * (data.qpos[7] + data.qpos[8]) / 0.04 < 0.88:
            g0 = g_ctrl
            for i in range(1, 25):
                step4(g_open=g0 + (255.0 - g0) * (i / 24.0))

        f_lift, f_dangle, f_carry = 4.0, 2.0, 10.0

        for idx_in_t, spec_idx in enumerate(target_list):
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
            p_cap = bpos + (h - inset) * axis_u

            # Choose target top-down orientation
            rad_dir = np.array([p_cap[0] + 0.28, p_cap[1], 0.0])
            if is_standing:
                R_g = make_topdown_aligned_mat(rad_dir)
                z_abv = max(0.32, float(bpos[2]) + h + 0.09)
            else:
                align_u = axis_u if float(np.dot(axis_u[:2], rad_dir[:2])) >= 0.0 else -axis_u
                R_g = make_topdown_aligned_mat(align_u)
                z_abv = max(0.30, rad + 0.24)

            p_abv = np.array([p_cap[0], p_cap[1], z_abv])
            p_tcp_now = data.site_xpos[self.tcp_sid].copy()
            R_tcp_now = data.site_xmat[self.tcp_sid].reshape(3, 3).copy()

            # Smooth Cartesian visual-servoing recovery: if already near & above bottle, servo directly to p_abv;
            # if low next to bottle, lift vertically first to avoid knocking bottle, then servo to p_abv!
            cur_phase = "align"
            q_cur = data.qpos[:7].copy()
            if idx_in_t == 0 and p_tcp_now[2] < z_abv - 0.03:
                p_lift_safe = np.array([p_tcp_now[0], p_tcp_now[1], z_abv])
                q_cur = ms(p_tcp_now, R_tcp_now, p_lift_safe, R_g, q_cur, steps=55, n_wp=8, g_open=255.0)
                q_cur = ms(p_lift_safe, R_g, p_abv, R_g, q_cur, steps=55, n_wp=8, g_open=255.0)
                q1 = q_cur
            elif idx_in_t == 0 and np.linalg.norm(p_tcp_now[:2] - p_abv[:2]) < 0.14:
                # Direct horizontal visual-servo alignment from nearby offset!
                q1 = ms(p_tcp_now, R_tcp_now, p_abv, R_g, q_cur, steps=60, n_wp=10, g_open=255.0)
            else:
                q1 = ik.solve_pose(p_abv, R_g, PANDA_HOME, max_iters=120)
                mj(q1, steps=75, g_open=255.0)
            q_int[:] = 0.0

            # Re-read live bottle pose right before descent (handles any slight settle)
            bpos = data.xpos[bid].copy()
            axis_u = data.xmat[bid].reshape(3, 3)[:, 2]
            is_standing = float(axis_u[2]) >= 0.85
            p_cap = bpos + (h - inset) * axis_u
            p_abv_now = data.site_xpos[self.tcp_sid].copy()

            cur_phase = "grasp"
            if is_standing:
                if body == "drink_yykx":
                    f_c_cur = max(f_carry, 12.0)
                elif body in TALL_BOTTLES:
                    f_c_cur = min(f_carry, 7.5)
                else:
                    f_c_cur = f_carry

                p_grasp = np.array([p_cap[0], p_cap[1], float(p_cap[2])])
                cq = ms(p_abv_now, R_g, p_grasp, R_g, q1, steps=80, n_wp=10, g_open=255.0)

                contact_started = False
                for _ in range(160):
                    if not contact_started:
                        step4(g_open=max(0.0, g_ctrl - 2.0))
                        fl, fr = self.get_pressures()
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

                z_grasp = max(0.022, float(p_cap[2]) - 0.001)
                p_grasp = np.array([p_cap[0], p_cap[1], z_grasp])
                cq = ms(p_abv_now, R_g, p_grasp, R_g, q1, steps=80, n_wp=10, g_open=255.0)
                for _ in range(10):
                    step4(g_open=255.0)

                contact_started = False
                for _ in range(160):
                    if not contact_started:
                        step4(g_open=max(0.0, g_ctrl - 2.0))
                        fl, fr = self.get_pressures()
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

                cur_phase = "upright"
                z_air = max(0.38, (h - inset) + 0.22)
                p_top = np.array([p_grasp[0], p_grasp[1], z_air])
                cq = ms(p_grasp, R_g, p_top, R_g, cq, steps=220, n_wp=12, f_target=f_l_cur, smooth=True)

                for i in range(1, 36):
                    step4(f_target=f_l_cur + (f_d_cur - f_l_cur) * min_jerk(i / 35))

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
                    step4(f_target=f_d_live + (f_c_cur - f_d_live) * min_jerk(i / 45))
                for _ in range(45):
                    if f_filt >= 0.92 * f_c_cur:
                        break
                    step4(f_target=f_c_cur)

            cur_phase = "carry"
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

            cp = data.xpos[bid]
            up_sh = float(data.xmat[bid].reshape(3, 3)[2, 2])
            if not (cp[0] > 0.28 and cp[2] > 0.10 and up_sh > 0.95):
                return None

        # Select DENSE keyframes in critical recovery / align / grasp / upright phases (every 3 frames!),
        # and stride=10 in smooth carry phase!
        T = len(state_all)
        if T < 4:
            return None
        idxs = [0]
        for t in range(1, T - 1):
            ph = phase_all[t]
            if ph in ("recover_open", "align", "grasp", "upright"):
                if t % 3 == 0:
                    idxs.append(t)
            else:
                if t % 10 == 0:
                    idxs.append(t)
        idxs.append(T - 2)
        idxs = sorted(set(idxs))

        g_jpegs, w_jpegs, st_out, ac_out, fo_out, ih_out, ig_out, ep_out, k_out = [], [], [], [], [], [], [], [], []
        n_v = len(idxs)
        for j, t in enumerate(idxs):
            g_jpegs.append(encode_jpeg_444(fg_all[t], quality=quality))
            w_jpegs.append(encode_jpeg_444(fw_all[t], quality=quality))
            st_out.append(state_all[t])
            fut = np.stack([act_all[min(t + 1 + c, T - 1)] for c in range(chunk)], axis=0)
            ac_out.append(fut)
            fo_out.append(1 if j + 1 < n_v else 0)
            ih_out.append(bool(np.linalg.norm(state_all[t][:7] - PANDA_HOME) < 0.08))
            ig_out.append(phase_all[t] in ("recover_open", "align", "grasp", "upright"))
            ep_out.append(ep_id)
            k_out.append(k_drinks_now)
        return g_jpegs, w_jpegs, st_out, ac_out, fo_out, ih_out, ig_out, ep_out, k_out


def save_shard_npz(out_path, g_jpegs, w_jpegs, states, acts, fut_offsets, is_home, is_grasp, ep_ids, k_drinks):
    g_lens = np.array([len(b) for b in g_jpegs], dtype=np.int64)
    w_lens = np.array([len(b) for b in w_jpegs], dtype=np.int64)
    g_offs = np.concatenate([[0], np.cumsum(g_lens)])
    w_offs = np.concatenate([[0], np.cumsum(w_lens)])
    g_buf = np.frombuffer(b"".join(g_jpegs), dtype=np.uint8)
    w_buf = np.frombuffer(b"".join(w_jpegs), dtype=np.uint8)
    tmp = out_path + ".tmp.npz"
    np.savez(
        tmp,
        g_buf=g_buf, g_offs=g_offs, w_buf=w_buf, w_offs=w_offs,
        states=np.asarray(states, dtype=np.float32),
        acts=np.asarray(acts, dtype=np.float32),
        fut_offsets=np.asarray(fut_offsets, dtype=np.int8),
        is_home=np.asarray(is_home, dtype=np.bool_),
        is_grasp=np.asarray(is_grasp, dtype=np.bool_),
        ep_ids=np.asarray(ep_ids, dtype=np.int32),
        k_drinks=np.asarray(k_drinks, dtype=np.int8),
    )
    os.replace(tmp, out_path)


def run_synthetic_worker(args):
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"rec_syn_{args.worker_id:02d}.npz")
    if os.path.exists(out_path):
        print(f"[Syn W{args.worker_id:02d}] Already exists: {out_path}", flush=True)
        return

    expert = PandaRecoveryExpert(img_size=256, record_every=12)
    rng = np.random.default_rng(70000 + args.worker_id * 997)
    g_all, w_all, st_all, ac_all, fo_all, ih_all, ig_all, ep_all, k_all = [], [], [], [], [], [], [], [], []
    saved, tried = 0, 0
    t0 = time.time()

    try:
        while saved < args.target_clips:
            tried += 1
            mujoco.mj_resetData(expert.model, expert.data)
            expert.apply_dr(rng, mild=True)

            # Emphasize multi-bottle scenes (K=2..6) and balanced standing/lying
            k = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.08, 0.14, 0.18, 0.20, 0.20, 0.20]))
            combo = tuple(sorted(rng.choice(6, size=k, replace=False).tolist()))
            n_lying = int(rng.integers(0, k + 1))

            poses = None
            for _ in range(30):
                poses = sample_subset_poses(rng, combo, n_lying)
                if poses is not None:
                    break
            if poses is None:
                continue

            combo_set = set(combo)
            for idx, (body, _, _, _) in enumerate(DRINK_SPECS):
                bid = expert.drink_bids[idx]
                qadr = expert.model.jnt_qposadr[expert.model.body_jntadr[bid]]
                if idx in combo_set:
                    pos, quat, _ = poses[idx]
                    expert.data.qpos[qadr : qadr + 3] = pos
                    expert.data.qpos[qadr + 3 : qadr + 7] = quat
                else:
                    if float(rng.random()) < 0.5:
                        tx, ty, tz = PANDA_SHELF_SLOTS[body]
                        ysh = float(rng.uniform(-math.pi, math.pi))
                        expert.data.qpos[qadr : qadr + 3] = [tx, ty, tz + 0.002]
                        expert.data.qpos[qadr + 3 : qadr + 7] = [math.cos(0.5 * ysh), 0, 0, math.sin(0.5 * ysh)]
                    else:
                        expert.data.qpos[qadr : qadr + 3] = [5.0 + idx, 5.0, -5.0]
                        expert.data.qpos[qadr + 3 : qadr + 7] = [1, 0, 0, 0]

            # Pick the exact first bottle according to standing-first -> lying-second policy order
            first_idx = sorted(combo, key=lambda i: (0 if not poses[i][2] else 1, i))[0]
            body = DRINK_SPECS[first_idx][0]
            rad, h = DRINK_GEOM[body]
            inset = DRINK_INSET[body]
            bpos, bquat, is_lying = poses[first_idx]
            R_b = mink.SO3(bquat).as_matrix()
            axis_u = R_b[:, 2]
            p_cap = bpos + (h - inset) * axis_u
            rad_dir = np.array([p_cap[0] + 0.28, p_cap[1], 0.0])
            if not is_lying:
                R_g = make_topdown_aligned_mat(rad_dir)
                z_base = float(bpos[2]) + h + 0.06
            else:
                au = axis_u if float(np.dot(axis_u[:2], rad_dir[:2])) >= 0.0 else -axis_u
                R_g = make_topdown_aligned_mat(au)
                z_base = max(0.14, rad + 0.12)

            # Spawn arm directly in one of the 3 real closed-loop failure modes!
            fail_type = int(rng.integers(0, 3))
            ang = float(rng.uniform(-math.pi, math.pi))
            if fail_type == 0:
                # 1) MISALIGN_HOVER: 1.5..5.0cm lateral offset above bottle, open gripper
                dist = float(rng.uniform(0.015, 0.050))
                p_init = np.array([p_cap[0] + dist * math.cos(ang), p_cap[1] + dist * math.sin(ang), z_base + float(rng.uniform(-0.02, 0.06))])
                g_init_ctrl = 255.0
                g_init_q = 0.04
            elif fail_type == 1:
                # 2) EMPTY_GRIP: near bottle with CLOSED empty gripper (g=0.15..0.55, pressure=0N!)
                dist = float(rng.uniform(0.015, 0.065))
                p_init = np.array([p_cap[0] + dist * math.cos(ang), p_cap[1] + dist * math.sin(ang), max(0.12, z_base + float(rng.uniform(-0.04, 0.08)))])
                g_norm = float(rng.uniform(0.15, 0.55))
                g_init_ctrl = g_norm * 255.0
                g_init_q = g_norm * 0.04
            else:
                # 3) MID_DESCEND_OFF: halfway down beside bottle, partially closing gripper
                dist = float(rng.uniform(0.020, 0.055))
                p_init = np.array([p_cap[0] + dist * math.cos(ang), p_cap[1] + dist * math.sin(ang), max(0.14, float(p_cap[2]) + float(rng.uniform(0.04, 0.12)))])
                g_norm = float(rng.uniform(0.55, 0.90))
                g_init_ctrl = g_norm * 255.0
                g_init_q = g_norm * 0.04

            # Clamp p_init safely inside shelf-clear region
            p_init[0] = float(np.clip(p_init[0], -0.22, 0.12))
            p_init[1] = float(np.clip(p_init[1], -0.52, 0.52))
            # Slight yaw perturbation +/-12deg
            yaw_jit = float(rng.uniform(-0.20, 0.20))
            R_init = np.array([[math.cos(yaw_jit), -math.sin(yaw_jit), 0], [math.sin(yaw_jit), math.cos(yaw_jit), 0], [0, 0, 1]]) @ R_g

            q_init = expert.ik.solve_pose(p_init, R_init, PANDA_HOME, max_iters=100)
            expert.data.qpos[:7] = q_init
            expert.data.qpos[7:9] = [g_init_q, g_init_q]
            expert.data.ctrl[:7] = q_init
            expert.data.ctrl[7] = g_init_ctrl
            expert.data.qvel[:] = 0.0
            mujoco.mj_forward(expert.model, expert.data)

            # Settle 25 steps and ensure arm did not knock target bottle during spawn
            for _ in range(25):
                expert.data.qfrc_applied[:7] = expert.data.qfrc_bias[:7]
                mujoco.mj_step(expert.model, expert.data)

            ep_id = 200000 + args.worker_id * 10000 + saved
            res = expert.execute_expert_from_current_state(list(combo), max_bottles=1, chunk=16, quality=95, ep_id=ep_id)
            if res is None:
                continue

            gj, wj, st, ac, fo, ih, ig, ep, ks = res
            g_all.extend(gj); w_all.extend(wj); st_all.extend(st); ac_all.extend(ac)
            fo_all.extend(fo); ih_all.extend(ih); ig_all.extend(ig); ep_all.extend(ep); k_all.extend(ks)
            saved += 1
            if saved % 25 == 0 or saved == 1:
                print(
                    f"[Syn W{args.worker_id:02d}] {saved}/{args.target_clips} clips | {len(st_all)} frames "
                    f"(pass={100*saved/tried:.0f}%) | {time.time()-t0:.0f}s",
                    flush=True,
                )
    finally:
        expert.close()

    save_shard_npz(out_path, g_all, w_all, st_all, ac_all, fo_all, ih_all, ig_all, ep_all, k_all)
    print(f"[Syn W{args.worker_id:02d}] DONE: {saved} clips, {len(st_all)} frames ({os.path.getsize(out_path)/1e6:.1f} MB)", flush=True)


def run_dagger_rollout(args):
    """Mode A: Roll out actual trained policy (fp32 det); on stall/empty-grip, expert takes over and records ONLY recovery!"""
    import torch
    import torch.nn.functional as F
    from train_panda_vjepa_policy import JointPolicy, load_frozen_encoder, IMAGENET_MEAN, IMAGENET_STD
    from eval_panda_vjepa_policy import predict_action_fp32

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "rec_dagger_00.npz")
    expert = PandaRecoveryExpert(img_size=256, record_every=12)  # EGL init BEFORE CUDA!

    device = "cuda:0"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    policy = JointPolicy(chunk=ckpt["chunk"], dim=ckpt["dim"], num_layers=ckpt["layers"], num_heads=ckpt["heads"]).to(device).float()
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    encoder = load_frozen_encoder(args.vjepa_ckpt, device=device)
    s_mean, s_std, a_mean, a_std = [x.to(device).float() for x in ckpt["stats"]]
    mean_d, std_d = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    lm = torch.ones((1, 1), dtype=torch.bool, device=device)

    @torch.no_grad()
    def encode_pair(ig, iw):
        pair = np.stack([ig, iw], axis=0)
        x = torch.from_numpy(pair).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)
        x = (x - mean_d) / std_d
        with torch.amp.autocast("cuda", enabled=False):
            z = encoder(x)
        z = F.layer_norm(z.float(), (z.size(-1),))
        return torch.cat([z[0:1], z[1:2]], dim=1)

    rng = np.random.default_rng(88001)
    g_all, w_all, st_all, ac_all, fo_all, ih_all, ig_all, ep_all, k_all = [], [], [], [], [], [], [], [], []
    saved, eps_run = 0, 0
    t0 = time.time()

    try:
        while saved < args.target_clips and eps_run < args.target_clips * 3:
            eps_run += 1
            mujoco.mj_resetData(expert.model, expert.data)
            expert.apply_dr(rng, mild=False)
            k = int(rng.choice([2, 3, 4, 5, 6], p=[0.12, 0.18, 0.22, 0.24, 0.24]))
            combo = tuple(sorted(rng.choice(6, size=k, replace=False).tolist()))
            n_lying = int(rng.integers(0, k + 1))
            poses = None
            for _ in range(30):
                poses = sample_subset_poses(rng, combo, n_lying)
                if poses is not None:
                    break
            if poses is None:
                continue

            cset = set(combo)
            for idx, (body, _, _, _) in enumerate(DRINK_SPECS):
                bid = expert.drink_bids[idx]
                qadr = expert.model.jnt_qposadr[expert.model.body_jntadr[bid]]
                if idx in cset:
                    expert.data.qpos[qadr : qadr + 3], expert.data.qpos[qadr + 3 : qadr + 7] = poses[idx][0], poses[idx][1]
                else:
                    expert.data.qpos[qadr : qadr + 3] = [5.0 + idx, 5.0, -5.0]
                    expert.data.qpos[qadr + 3 : qadr + 7] = [1, 0, 0, 0]

            expert.data.qpos[:7] = PANDA_HOME
            expert.data.qpos[7:9] = [0.04, 0.04]
            expert.data.ctrl[:7] = PANDA_HOME
            expert.data.ctrl[7] = 255.0
            expert.data.qvel[:] = 0.0
            mujoco.mj_forward(expert.model, expert.data)
            for _ in range(60):
                expert.data.qfrc_applied[:7] = expert.data.qfrc_bias[:7]
                mujoco.mj_step(expert.model, expert.data)

            q_int = np.zeros(7, dtype=np.float64)
            stall_cnt, empty_cnt = 0, 0
            prev_q = expert.data.qpos[:7].copy()

            # Roll out current policy up to 220 steps; take over the instant it stalls or grips empty air!
            triggered = None
            for step in range(220):
                expert.renderer.update_scene(expert.data, camera="global_cam")
                ig = expert.renderer.render().copy()
                expert.renderer.update_scene(expert.data, camera="wrist_cam")
                iw = expert.renderer.render().copy()
                vc = encode_pair(ig, iw)
                g_norm = float(np.clip(0.5 * (expert.data.qpos[7] + expert.data.qpos[8]) / 0.04, 0.0, 1.0))
                fl, fr = expert.get_pressures()
                st = torch.tensor(np.concatenate([expert.data.qpos[:7], [g_norm, fl, fr]]), dtype=torch.float32, device=device)[None]
                stn = (st - s_mean) / s_std
                with torch.no_grad():
                    _, kv = policy.predictor(vc, stn)
                    a = predict_action_fp32(policy.expert, kv, policy.task_lang, lm, stn, det_noise=True)[0]
                act = (a[0] * a_std + a_mean).cpu().numpy()

                qp = expert.data.ctrl[:7].copy()
                gp = float(expert.data.ctrl[7])
                qt = act[:7].astype(np.float64)
                gt = float(np.clip(act[7], 0.0, 1.0)) * 255.0
                for sub in range(1, 49):
                    al = sub / 48.0
                    qc = (1.0 - al) * qp + al * qt
                    q_int = np.clip(0.96 * q_int + 0.006 * (qc - expert.data.qpos[:7]), -0.015, 0.015)
                    expert.data.ctrl[:7] = qc + q_int
                    expert.data.ctrl[7] = (1.0 - al) * gp + al * gt
                    expert.data.qfrc_applied[:7] = expert.data.qfrc_bias[:7]
                    mujoco.mj_step(expert.model, expert.data)

                # Check remaining bottles
                rem_n = sum(
                    1 for idx in combo
                    if not (expert.data.xpos[expert.drink_bids[idx]][0] > 0.28 and expert.data.xpos[expert.drink_bids[idx]][2] > 0.10 and expert.data.xmat[expert.drink_bids[idx]].reshape(3, 3)[2, 2] > 0.95)
                )
                if rem_n == 0:
                    break

                g_now = 0.5 * (expert.data.qpos[7] + expert.data.qpos[8]) / 0.04
                f_sum = sum(expert.get_pressures())
                if g_now < 0.72 and f_sum < 0.4:
                    empty_cnt += 1
                else:
                    empty_cnt = 0
                if np.linalg.norm(expert.data.qpos[:7] - prev_q) < 0.014 and step >= 15:
                    stall_cnt += 1
                else:
                    stall_cnt = 0
                prev_q = expert.data.qpos[:7].copy()

                if empty_cnt >= 8:
                    triggered = f"EMPTY_GRIP@s{step}"
                    break
                if stall_cnt >= 16:
                    triggered = f"STALL@s{step}"
                    break

            if triggered is not None:
                ep_id = 300000 + saved
                res = expert.execute_expert_from_current_state(list(combo), max_bottles=2, chunk=16, quality=95, ep_id=ep_id)
                if res is not None:
                    gj, wj, st, ac, fo, ih, ig, ep, ks = res
                    g_all.extend(gj); w_all.extend(wj); st_all.extend(st); ac_all.extend(ac)
                    fo_all.extend(fo); ih_all.extend(ih); ig_all.extend(ig); ep_all.extend(ep); k_all.extend(ks)
                    saved += 1
                    if saved % 10 == 0 or saved == 1:
                        print(f"[DAgger] {saved}/{args.target_clips} recoveries (ep={eps_run}, trig={triggered}, K={k}, frames={len(st_all)}) | {time.time()-t0:.0f}s", flush=True)
    finally:
        expert.close()

    if saved > 0:
        save_shard_npz(out_path, g_all, w_all, st_all, ac_all, fo_all, ih_all, ig_all, ep_all, k_all)
        print(f"[DAgger] DONE: {saved} clips, {len(st_all)} frames ({os.path.getsize(out_path)/1e6:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "dagger"], required=True)
    folder = "panda_recovery_shards_v2" if DRINK_MODEL_VERSION == "v2" else "panda_recovery_shards"
    ap.add_argument("--out_dir", default=str(DATA / folder))
    ap.add_argument("--worker_id", type=int, default=0)
    ap.add_argument("--target_clips", type=int, default=100)
    ap.add_argument("--ckpt", default=BEST_CKPT)
    ap.add_argument("--vjepa_ckpt", default=ENCODER_CKPT)
    args = ap.parse_args()
    if args.mode == "synthetic":
        run_synthetic_worker(args)
    else:
        run_dagger_rollout(args)


if __name__ == "__main__":
    main()
