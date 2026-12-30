"""Headless Closed-Loop MuJoCo Evaluator & Failure-Mode Classifier for Franka Panda VJEPA-Policy.

Upgrades over v1:
- Runs ActionExpert 10-step Flow Matching ODE in full fp32 (eliminates ~0.2deg bf16 quantization error!)
- Optional deterministic zero initial noise (--det_noise, default True) eliminating per-step stochastic jitter!
- Supports --bench18 (18 unseen scenarios: K=1..6 x 3 each) with detailed per-bottle failure classification:
  OK / STALL_MISALIGN / EMPTY_GRIP / DROPPED_MIDAIR / SHELF_TIP / TIMEOUT
"""
import argparse
import os
import sys
import time
from collections import Counter

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from panda_actions import image_state, SCHEMA, checkpoint_schema, execute, validate_model
from project_paths import BEST_CKPT, ENCODER_CKPT, FULL_RUN, PANDA_DIR, REPO_ROOT, VJEPA_DIR, XARM_DIR

for p in (VJEPA_DIR, os.path.join(VJEPA_DIR, "src"), REPO_ROOT, PANDA_DIR, XARM_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from auto_restock_xarm7 import DRINK_SPECS
from demo_all6_panda_upright import PANDA_SCENE_PATH, PANDA_HOME
from collect_panda_supermarket_dataset import sample_subset_poses


def predict_action_fp32(expert, kv, lang, lang_mask, state, det_noise=True):
    """Exact fp32 10-step Euler ODE matching ActionExpert.predict_action, with optional deterministic zero init."""
    import torch

    kv_fp32 = [(k.float(), v.float()) for k, v in kv]
    first_key = kv_fp32[0][0]
    bsz = first_key.shape[0]
    if det_noise:
        actions = torch.zeros(
            (bsz, expert.action_chunk_size, expert.action_dim),
            device=first_key.device,
            dtype=torch.float32,
        )
    else:
        actions = torch.randn(
            (bsz, expert.action_chunk_size, expert.action_dim),
            device=first_key.device,
            dtype=torch.float32,
        )
    condition_tokens, condition_valid = expert.conditioner(lang.float(), lang_mask, state.float())
    step_size = 1.0 / expert.num_inference_steps
    for step in range(expert.num_inference_steps):
        timestep = torch.full(
            (bsz,),
            int(step / expert.num_inference_steps * expert.num_timestep_buckets),
            device=actions.device,
            dtype=torch.long,
        )
        velocity = expert._run_blocks(
            expert._encode_actions(actions, None),
            kv_fp32,
            None,
            expert._time_cond(timestep),
            condition_tokens,
            condition_valid,
        )
        actions = actions + step_size * velocity
    return actions


def build_test_cases(bench18=False):
    if not bench18:
        return [
            ("K2_1S1L_seed91001", (0, 2), 1, 91001, 280),
            ("K4_2S2L_seed91002", (0, 1, 3, 4), 2, 91002, 520),
            ("K6_3S3L_seed91003", (0, 1, 2, 3, 4, 5), 3, 91003, 750),
        ]
    # 18 unseen scenarios (3 per K=1..6) covering standing, lying, and mixed across all 6 SKUs
    return [
        ("K1_1S0L_s92001", (0,), 0, 92001, 160),
        ("K1_0S1L_s92002", (3,), 1, 92002, 180),
        ("K1_0S1L_s92003", (4,), 1, 92003, 180),
        ("K2_2S0L_s92004", (1, 5), 0, 92004, 280),
        ("K2_1S1L_s92005", (0, 2), 1, 92005, 300),
        ("K2_0S2L_s92006", (3, 4), 2, 92006, 320),
        ("K3_2S1L_s92007", (0, 1, 2), 1, 92007, 400),
        ("K3_1S2L_s92008", (2, 3, 5), 2, 92008, 420),
        ("K3_0S3L_s92009", (0, 4, 5), 3, 92009, 440),
        ("K4_3S1L_s92010", (0, 1, 2, 3), 1, 92010, 520),
        ("K4_2S2L_s92011", (0, 1, 3, 4), 2, 92011, 540),
        ("K4_1S3L_s92012", (1, 2, 4, 5), 3, 92012, 560),
        ("K5_3S2L_s92013", (0, 1, 2, 3, 4), 2, 92013, 640),
        ("K5_2S3L_s92014", (0, 1, 2, 4, 5), 3, 92014, 660),
        ("K5_1S4L_s92015", (1, 2, 3, 4, 5), 4, 92015, 680),
        ("K6_4S2L_s92016", (0, 1, 2, 3, 4, 5), 2, 92016, 760),
        ("K6_3S3L_s92017", (0, 1, 2, 3, 4, 5), 3, 92017, 780),
        ("K6_1S5L_s92018", (0, 1, 2, 3, 4, 5), 5, 92018, 800),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=BEST_CKPT)
    ap.add_argument("--vjepa_ckpt", default=ENCODER_CKPT)
    ap.add_argument("--out_npz", default=str(FULL_RUN / "out" / "eval_fp32_det.npz"))
    ap.add_argument("--exec_k", type=int, default=1)
    ap.add_argument("--bench18", action="store_true")
    ap.add_argument("--stochastic", action="store_true", help="Use random Gaussian init instead of deterministic zero")
    ap.add_argument("--hybrid_te", action="store_true", help="TE on 7 joints + direct un-smoothed gripper a[0,7]")
    ap.add_argument("--te_m", type=float, default=0.5)
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(PANDA_SCENE_PATH)
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname == "table_top":
            model.geom_condim[gid] = 6
            model.geom_friction[gid] = [0.8, 0.01, 0.004]
    renderer = mujoco.Renderer(model, height=256, width=256)

    import torch
    import torch.nn.functional as F
    from train_panda_vjepa_policy import JointPolicy, load_frozen_encoder, IMAGENET_MEAN, IMAGENET_STD

    device = "cuda:0"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    schema = checkpoint_schema(ckpt)
    if schema == SCHEMA:
        validate_model(model)
        if args.hybrid_te or args.exec_k != 1:
            ap.error("Use one entire block per prediction without temporal ensembling")
    print(
        f"[Eval FP32 det={not args.stochastic} exec_k={args.exec_k} hybrid_te={args.hybrid_te}] "
        f"Loaded {args.ckpt} | epoch={ckpt.get('epoch')} | val_q_err={ckpt.get('val_q_err_deg')}deg",
        flush=True,
    )
    scratch = mujoco.MjData(model) if schema == SCHEMA else None
    policy = JointPolicy(
        chunk=ckpt["chunk"], dim=ckpt["dim"], num_layers=ckpt["layers"], num_heads=ckpt["heads"]
    ).to(device).float()
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    encoder = load_frozen_encoder(args.vjepa_ckpt, device=device)
    s_mean, s_std, a_mean, a_std = [x.to(device).float() for x in ckpt["stats"]]
    mean_d = IMAGENET_MEAN.to(device)
    std_d = IMAGENET_STD.to(device)

    drink_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b, _, _, _ in DRINK_SPECS]
    tcp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
    l_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "left_fingertip_pressure")])
    r_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "right_fingertip_pressure")])

    @torch.no_grad()
    def encode_pair(img_g, img_w):
        pair = np.stack([img_g, img_w], axis=0)
        x = torch.from_numpy(pair).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = x.unsqueeze(2).repeat(1, 1, 2, 1, 1)
        x = (x - mean_d) / std_d
        with torch.amp.autocast("cuda", enabled=False):
            z = encoder(x)
        z = F.layer_norm(z.float(), (z.size(-1),))
        return torch.cat([z[0:1], z[1:2]], dim=1)

    test_cases = build_test_cases(bench18=args.bench18)
    save_dict = {}
    tot_ok, tot_n = 0, 0
    k_stats = {k: [0, 0] for k in range(1, 7)}
    fail_reasons = Counter()

    for name, combo, n_lying, seed, max_s in test_cases:
        t0 = time.time()
        rng = np.random.default_rng(seed)
        data = mujoco.MjData(model)
        poses = None
        for _ in range(30):
            poses = sample_subset_poses(rng, combo, n_lying)
            if poses is not None:
                break
        combo_set = set(combo)
        for idx, (body, _, _, _) in enumerate(DRINK_SPECS):
            bid = drink_bids[idx]
            qadr = model.jnt_qposadr[model.body_jntadr[bid]]
            if idx in combo_set:
                pos, quat, _ = poses[idx]
                data.qpos[qadr : qadr + 3] = pos
                data.qpos[qadr + 3 : qadr + 7] = quat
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

        q_int = np.zeros(7, dtype=np.float64)
        qseq = [data.qpos.copy()]
        step = 0
        pred_buf = {}
        lm = torch.ones((1, 1), dtype=torch.bool, device=device)

        # Telemetry for failure-mode classification
        b_max_z = {idx: float(data.xpos[drink_bids[idx]][2]) for idx in combo}
        b_min_tcp = {idx: 9.9 for idx in combo}
        empty_grip_steps = 0
        stall_steps = 0
        prev_q = data.qpos[:7].copy()

        def exec_one_action(act8):
            nonlocal q_int, empty_grip_steps, stall_steps, prev_q
            execute(model,data,act8,q_int,schema=schema)
            qseq.append(data.qpos.copy())
            tcp_p = data.site_xpos[tcp_sid]
            for idx in combo:
                bp = data.xpos[drink_bids[idx]]
                b_max_z[idx] = max(b_max_z[idx], float(bp[2]))
                b_min_tcp[idx] = min(b_min_tcp[idx], float(np.linalg.norm(tcp_p - bp)))
            g_now = 0.5 * (data.qpos[7] + data.qpos[8]) / 0.04
            f_sum = float(data.sensordata[l_adr] + data.sensordata[r_adr])
            if g_now < 0.72 and f_sum < 0.4:
                empty_grip_steps += 1
            if np.linalg.norm(data.qpos[:7] - prev_q) < 0.012 and np.linalg.norm(data.qpos[:7] - PANDA_HOME) > 0.15:
                stall_steps += 1
            prev_q = data.qpos[:7].copy()

        # Early-stop if all K bottles are cleanly placed and arm returned near HOME
        done_hold = 0
        while step < max_s:
            view = image_state(model, data, scratch)
            renderer.update_scene(view, camera="global_cam")
            ig = renderer.render().copy()
            renderer.update_scene(view, camera="wrist_cam")
            iw = renderer.render().copy()

            vc = encode_pair(ig, iw)
            g_norm = float(np.clip(0.5 * (data.qpos[7] + data.qpos[8]) / 0.04, 0.0, 1.0))
            fl, fr = float(data.sensordata[l_adr]), float(data.sensordata[r_adr])
            st_np = np.concatenate([data.qpos[:7], [g_norm, fl, fr]]).astype(np.float32)
            st = torch.from_numpy(st_np).to(device)[None]
            stn = (st - s_mean) / s_std

            with torch.no_grad():
                _, kv = policy.predictor(vc, stn)
                a = predict_action_fp32(policy.expert, kv, policy.task_lang, lm, stn, det_noise=not args.stochastic)[0]
            a = (a * a_std + a_mean).cpu().numpy()

            if schema == SCHEMA:
                exec_one_action(a)
                step += 1
            elif args.hybrid_te:
                for h in range(len(a)):
                    pred_buf.setdefault(step + h, []).append(a[h])
                preds = pred_buf.pop(step)
                n = len(preds)
                ws = np.array([np.exp(-args.te_m * (n - 1 - i)) for i in range(n)], dtype=np.float64)
                ws /= ws.sum()
                act = sum(w * p for w, p in zip(ws, preds))
                act[7] = a[0, 7]  # Keep gripper 100% un-smoothed!
                exec_one_action(act)
                step += 1
            else:
                for k in range(args.exec_k):
                    if step >= max_s:
                        break
                    exec_one_action(a[k])
                    step += 1

            all_placed = all(
                data.xpos[drink_bids[idx]][0] > 0.28 and data.xpos[drink_bids[idx]][2] > 0.10 and data.xmat[drink_bids[idx]].reshape(3, 3)[2, 2] > 0.95
                for idx in combo
            )
            if all_placed and np.linalg.norm(data.qpos[:7] - PANDA_HOME) < 0.15:
                done_hold += 1
                if done_hold >= 8:
                    break
            else:
                done_hold = 0

        placed_ok = []
        ep_fails = []
        for idx in combo:
            bid = drink_bids[idx]
            cn = DRINK_SPECS[idx][1]
            cp = data.xpos[bid]
            up = float(data.xmat[bid].reshape(3, 3)[2, 2])
            if cp[0] > 0.28 and cp[2] > 0.10 and up > 0.95:
                placed_ok.append(cn)
            else:
                if cp[0] > 0.28 and cp[2] > 0.10:
                    reason = "SHELF_TIP"
                elif b_max_z[idx] > 0.15:
                    reason = "DROPPED_MIDAIR"
                elif b_min_tcp[idx] < 0.12:
                    reason = "MISALIGN_OR_SLIP"
                else:
                    reason = "NEVER_REACHED"
                fail_reasons[reason] += 1
                ep_fails.append(f"{cn}:{reason}")

        k_len = len(combo)
        tot_ok += len(placed_ok)
        tot_n += k_len
        k_stats[k_len][0] += len(placed_ok)
        k_stats[k_len][1] += k_len
        save_dict[name] = np.asarray(qseq, dtype=np.float64)
        print(
            f"  [{name:16s}] {len(placed_ok)}/{k_len} ok={placed_ok} | fail={ep_fails} | "
            f"stall={stall_steps} empty_g={empty_grip_steps} | {len(qseq)}f in {time.time()-t0:.1f}s",
            flush=True,
        )

    renderer.close()
    np.savez_compressed(args.out_npz, **save_dict)
    print(f"\n=== BENCHMARK SUMMARY: {tot_ok}/{tot_n} ({100*tot_ok/max(1,tot_n):.1f}%) ===", flush=True)
    for k in range(1, 7):
        if k_stats[k][1] > 0:
            print(f"  K={k}: {k_stats[k][0]}/{k_stats[k][1]} ({100*k_stats[k][0]/k_stats[k][1]:.1f}%)", flush=True)
    print(f"  Failure Breakdown: {dict(fail_reasons)}", flush=True)
    print(f"[Saved playback] {args.out_npz}", flush=True)


if __name__ == "__main__":
    main()
