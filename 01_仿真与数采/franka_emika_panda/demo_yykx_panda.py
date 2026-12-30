"""Dedicated Franka Emika Panda Cap-Grasp Force-Controlled Uprighting & Shelf Placement for YYKX (营养快线).
- Grasps YYKX cleanly on its cap / cap-neck lip (like Mizone) with stronger holding pressure for rock-solid mid-air stability.
- Single continuous slow Bezier carry onto the wider-spaced shelf slot (ty = +0.26m).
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
sys.path.insert(0, PANDA_DIR)
sys.path.insert(0, XARM_DIR)

from auto_restock_xarm7 import DRINK_SPECS
from demo_upright_and_restock import DRINK_GEOM, make_topdown_aligned_mat, min_jerk
from demo_all6_panda_upright import PANDA_HOME, PANDA_SCENE_PATH, PANDA_SHELF_SLOTS, PandaMinkIK


def run_yykx_panda(
    headless: bool = False,
    n_eps: int = 10,
    seed: int = 77,
    inset: float = 0.015,
    f_lift: float = 8.0,
    f_dangle: float = 5.0,
    f_carry: float = 12.0,
):
    model = mujoco.MjModel.from_xml_path(PANDA_SCENE_PATH)
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname == "table_top":
            model.geom_condim[gid] = 6
            model.geom_friction[gid] = [0.8, 0.01, 0.004]

    ik = PandaMinkIK(model)
    data = mujoco.MjData(model)
    tcp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
    lp_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_finger_pad")
    rp_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_finger_pad")
    body = "drink_yykx"
    tx, ty, tz = PANDA_SHELF_SLOTS[body]
    rad, h = DRINK_GEOM[body]
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    qadr = model.jnt_qposadr[model.body_jntadr[bid]]
    dof_adr = model.jnt_dofadr[model.body_jntadr[bid]]
    rng = np.random.default_rng(seed)

    def get_pad_mid():
        return 0.5 * (data.geom_xpos[lp_gid] + data.geom_xpos[rp_gid])

    def get_force_sum():
        return float(data.sensor("left_fingertip_pressure").data[0]) + float(data.sensor("right_fingertip_pressure").data[0])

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

        b_cur = data.xpos[bid]
        R_b = data.xmat[bid].reshape(3, 3)
        add_frame(b_cur + 0.5 * h * R_b[:, 2], R_b, length=0.10, radius=0.0025)
        add_sphere(b_cur + (h - inset) * R_b[:, 2], 0.005, [1.0, 0.90, 0.0, 1.0])

    def run_one(ep_idx: int, viewer=None):
        # Hide other 5 drinks below floor so we focus purely on YYKX (with adjacent shelf bottles placed upright for visual spacing check!)
        for idx, (ob, _, _, _) in enumerate(DRINK_SPECS):
            if ob == body:
                continue
            obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ob)
            oq = model.jnt_qposadr[model.body_jntadr[obid]]
            stx, sty, stz = PANDA_SHELF_SLOTS[ob]
            # Place other 5 drinks standing on their new wider-spaced shelf slots so we verify zero neighbor bump!
            data.qpos[oq : oq + 3] = [stx, sty, stz + 0.002]
            data.qpos[oq + 3 : oq + 7] = [1, 0, 0, 0]

        for _ in range(500):
            mx = float(rng.uniform(-0.04, 0.12))
            my = float(rng.uniform(-0.32, 0.32))
            yaw = float(rng.uniform(-math.pi, math.pi))
            ux, uy = math.cos(yaw), math.sin(yaw)
            a0 = np.array([mx - 0.5 * h * ux, my - 0.5 * h * uy])
            a1 = np.array([mx + 0.5 * h * ux, my + 0.5 * h * uy])
            if not (-0.18 <= a0[0] <= 0.19 and -0.18 <= a1[0] <= 0.19):
                continue
            if not (-0.44 <= a0[1] <= 0.44 and -0.44 <= a1[1] <= 0.44):
                continue
            if min(np.linalg.norm(a0 - [-0.28, 0.0]), np.linalg.norm(a1 - [-0.28, 0.0])) < 0.28:
                continue
            break

        R = np.array([[ux, -uy, 0.0], [uy, ux, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
        )
        data.qpos[qadr : qadr + 3] = np.array([mx, my, rad + 0.002]) - (0.5 * h) * R[:, 2]
        data.qpos[qadr + 3 : qadr + 7] = mink.SO3.from_matrix(R).wxyz
        data.qpos[:7] = PANDA_HOME
        data.qpos[7:9] = [0.04, 0.04]
        data.ctrl[:7] = PANDA_HOME
        data.ctrl[7] = 255.0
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
                    f_now = 0.5 * get_force_sum()
                    f_filt = 0.85 * f_filt + 0.15 * f_now
                    f_err = f_target - f_filt
                    step_g = float(np.clip(0.22 * f_err, -0.45, 0.45))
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

        def ms(p0, R0, p1, R1, qi, steps=90, n_wp=10, f_target=None, g_open=255.0, sb=None, sz=None, log_f=None, smooth=False):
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
                        lz = float(data.xpos[sb][2]) - rad * math.sqrt(max(0.0, 1.0 - uz * uz))
                        if lz <= sz:
                            q_cmd_target = data.qpos[:7].copy()
                            return data.qpos[:7].copy()
            return qs[-1]

        def ms_bezier(p0, p_ctrl, p1, R_const, qi, steps=320, n_wp=20, f_target=None, log_f=None):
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

        # 1) Non-twisting top-down approach onto YYKX cap centerline
        bpos = data.xpos[bid].copy()
        axis_u = data.xmat[bid].reshape(3, 3)[:, 2]
        p_cap = bpos + (h - inset) * axis_u
        rad_dir = np.array([p_cap[0] + 0.28, p_cap[1], 0.0])
        align_u = axis_u if float(np.dot(axis_u[:2], rad_dir[:2])) >= 0.0 else -axis_u
        R_g = make_topdown_aligned_mat(align_u)

        p_abv = np.array([p_cap[0], p_cap[1], 0.24])
        q1 = ik.solve_pose(p_abv, R_g, PANDA_HOME, max_iters=120)
        if not mj(q1, steps=75, g_open=255.0):
            return None
        q_int[:] = 0.0

        z_grasp = max(0.022, float(p_cap[2]) - 0.001)
        p_grasp = np.array([p_cap[0], p_cap[1], z_grasp])
        cq = ms(p_abv, R_g, p_grasp, R_g, q1, steps=75, n_wp=10, g_open=255.0)
        if cq is None:
            return None
        for _ in range(10):
            if not step4(g_open=255.0):
                return None

        # 2) Pure linear close -> touch-triggered f_lift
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
                if not step4(f_target=f_lift):
                    return None
                if f_filt >= 0.85 * f_lift and abs(f_filt - f_lift) <= 0.8:
                    break
        for _ in range(50):
            if f_filt >= 0.85 * f_lift and abs(f_filt - f_lift) <= 0.8:
                break
            if not step4(f_target=f_lift):
                return None

        # 3a) Slow smooth lift (220 steps)
        f_lift_log = []
        z_air = max(0.38, (h - inset) + 0.22)
        p_top = np.array([p_grasp[0], p_grasp[1], z_air])
        cq = ms(p_grasp, R_g, p_top, R_g, cq, steps=220, n_wp=12, f_target=f_lift, log_f=f_lift_log, smooth=True)
        if cq is None:
            return None

        # 3b) Mid-air uprighting under f_dangle
        f_dangle_log = []
        for i in range(1, 36):
            ft = f_lift + (f_dangle - f_lift) * min_jerk(i / 35)
            if not step4(f_target=ft):
                return None
            f_dangle_log.append(get_force_sum())

        strict_ticks = 0
        for _ in range(200):
            up_now = float(data.xmat[bid].reshape(3, 3)[2, 2])
            ang_vel = float(np.linalg.norm(data.qvel[dof_adr + 3 : dof_adr + 6]))
            if up_now >= 0.996 and ang_vel < 0.12:
                strict_ticks += 1
                if strict_ticks >= 15:
                    break
            else:
                strict_ticks = 0
            if not step4(f_target=f_dangle):
                return None
            f_dangle_log.append(get_force_sum())
        up_air = float(data.xmat[bid].reshape(3, 3)[2, 2])

        # 4) Ramp to f_carry & single continuous slow Bezier carry onto wider-spaced shelf slot!
        f_carry_log = []
        for i in range(1, 36):
            ft = f_dangle + (f_carry - f_dangle) * min_jerk(i / 35)
            if not step4(f_target=ft):
                return None
        for _ in range(55):
            if f_filt >= 0.92 * f_carry:
                break
            if not step4(f_target=f_carry):
                return None

        z_sh_abv = max(0.38, tz + (h - inset) + 0.10)
        p_ctrl = np.array([max(0.16, p_top[0]), 0.5 * (p_top[1] + ty), max(z_air, z_sh_abv) + 0.02])
        p_sh_abv = np.array([tx, ty, z_sh_abv])
        p_sh_pl = np.array([tx, ty, tz + (h - inset) + 0.001])
        cq = ms_bezier(p_top, p_ctrl, p_sh_abv, R_g, cq, steps=320, n_wp=20, f_target=f_carry, log_f=f_carry_log)
        if cq is None:
            return None

        settle_ticks = 0
        for _ in range(50):
            if not step4(f_target=f_carry):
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

        R_place = data.site_xmat[tcp_sid].reshape(3, 3).copy()
        cq = ms(p_sh_abv, R_place, p_sh_pl, R_place, cq, steps=150, n_wp=12, f_target=f_carry, sb=bid, sz=tz + 0.001, log_f=f_carry_log)
        if cq is None:
            return None
        for _ in range(14):
            if not step4(f_target=f_carry):
                return None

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
        # Also verify all 5 neighboring shelf bottles remain standing cleanly!
        neighbors_ok = True
        for ob, _, _, _ in DRINK_SPECS:
            if ob == body:
                continue
            obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ob)
            if float(data.xmat[obid].reshape(3, 3)[2, 2]) < 0.95:
                neighbors_ok = False
        ok = (cp[0] > 0.28 and cp[2] > 0.10 and up_sh > 0.95 and neighbors_ok)
        f_l_avg = 0.5 * float(np.mean(f_lift_log)) if f_lift_log else 0.0
        f_d_avg = 0.5 * float(np.mean(f_dangle_log)) if f_dangle_log else 0.0
        f_c_avg = 0.5 * float(np.mean(f_carry_log)) if f_carry_log else 0.0
        print(
            f"[Panda YYKX #{ep_idx:2d}] ins={inset*1000:.0f}mm | F_lift={f_l_avg:.2f}N -> F_dangle={f_d_avg:.2f}N | "
            f"air_up={up_air:.4f} | F_carry={f_c_avg:.2f}N -> shelf_up={up_sh:.3f} (neighbors={'OK' if neighbors_ok else 'BUMP'}) {'OK' if ok else 'FAIL'}",
            flush=True,
        )
        return ok

    if headless:
        ok_cnt = 0
        for i in range(1, n_eps + 1):
            ok_cnt += int(bool(run_one(i, viewer=None)))
        print(f"==> Panda YYKX Cap-Grasp (ins={inset*1000:.0f}mm, {f_lift:.1f}->{f_dangle:.1f}->{f_carry:.1f}N): {ok_cnt}/{n_eps} OK!")
    else:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = [0.15, 0.05, 0.22]
            viewer.cam.distance = 2.0
            viewer.cam.azimuth = -35
            viewer.cam.elevation = -18
            ep = 1
            while viewer.is_running():
                if run_one(ep, viewer=viewer) is None:
                    break
                time.sleep(0.8)
                ep += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--n_eps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--inset", type=float, default=0.015)
    ap.add_argument("--f_lift", type=float, default=8.0)
    ap.add_argument("--f_dangle", type=float, default=5.0)
    ap.add_argument("--f_carry", type=float, default=12.0)
    args = ap.parse_args()
    run_yykx_panda(
        headless=args.headless,
        n_eps=args.n_eps,
        seed=args.seed,
        inset=args.inset,
        f_lift=args.f_lift,
        f_dangle=args.f_dangle,
        f_carry=args.f_carry,
    )
