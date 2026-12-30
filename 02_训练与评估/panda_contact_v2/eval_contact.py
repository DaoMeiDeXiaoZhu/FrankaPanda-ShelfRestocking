"""Paired headless Panda tests. Object state goes only to the offline scorer."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
from eval_panda_vjepa_policy import (
    BEST_CKPT, ENCODER_CKPT, DRINK_SPECS, PANDA_HOME, PANDA_SCENE_PATH,
    build_test_cases, predict_action_fp32, sample_subset_poses,
)
from demo_all6_panda_upright import DRINK_GEOM, DRINK_INSET, PANDA_SHELF_SLOTS
from contact_control import ContactGuard
from panda_actions import image_state, LEGACY, SCHEMA, checkpoint_schema, execute, select_action, validate_model


def cases(suite):
    original = build_test_cases() + build_test_cases(True)
    if suite == "all":
        return original
    if suite == "default":
        return original[:3]
    if suite == "bench18":
        return original[3:]
    if suite != "fresh":
        raise ValueError(suite)
    # Six new poses with at least one entirely fallen group.
    return [(f"K{k}_new_{seed}", combo, lying, seed, 120*k+100)
            for k, (combo, lying, seed) in enumerate([
                ((5,), 1, 93001), ((1, 3), 0, 93002), ((0, 4, 5), 3, 93003),
                ((0, 2, 3, 5), 2, 93004), ((1, 2, 3, 4, 5), 4, 93005),
                ((0, 1, 2, 3, 4, 5), 3, 93006)], 1)]


def load_predictor(args):
    import torch
    from train_panda_vjepa_policy import (
        JointPolicy, IMAGENET_MEAN, IMAGENET_STD, load_frozen_encoder,
    )
    torch.set_num_threads(3)
    torch.manual_seed(717)
    device = "cuda:0"
    cp = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
    schema = checkpoint_schema(cp)
    if schema == SCHEMA and Path(PANDA_SCENE_PATH).name != 'supermarket_panda_v2.xml':
        raise ValueError('Use PANDA_DRINK_MODEL=v2 for control block checkpoints')
    print("GPU", torch.cuda.get_device_name(0), "checkpoint", args.ckpt,
          "epoch", cp["epoch"], flush=True)
    net = JointPolicy(chunk=cp["chunk"], dim=cp["dim"], num_layers=cp["layers"],
                      num_heads=cp["heads"])
    net.load_state_dict(cp["policy"])
    net.to(device).float().eval()
    encoder = load_frozen_encoder(args.vjepa_ckpt, device)
    s_mu, s_sd, a_mu, a_sd = [v.to(device).float() for v in cp["stats"]]
    mean, std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)
    mask = torch.ones((1, 1), dtype=torch.bool, device=device)

    @torch.no_grad()
    def forward(frames, state):
        x = frames.permute(0, 3, 1, 2).float() / 255.
        x = (x.unsqueeze(2).repeat(1, 1, 2, 1, 1) - mean) / std
        z = encoder(x)
        tokens = torch.nn.functional.layer_norm(z.float(), (z.size(-1),)).flatten(0, 1)[None]
        st = (state[None] - s_mu) / s_sd
        _, kv = net.predictor(tokens, st)
        a = predict_action_fp32(net.expert, kv, net.task_lang, mask, st)[0]
        return a * a_sd + a_mu

    def predict(frames, state):
        return forward(torch.from_numpy(frames).to(device),
                       torch.from_numpy(state).to(device)).cpu().numpy()
    if getattr(args, "cuda_graph", False):
        # Keep the same single-scene FP32 operations as the interactive viewer.
        pixels = torch.zeros((2, 256, 256, 3), device=device, dtype=torch.uint8)
        proprio = torch.zeros(10, device=device, dtype=torch.float32)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                forward(pixels, proprio)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = forward(pixels, proprio)
        checked = 0
        def replay(frames, state):
            nonlocal checked
            pixels.copy_(torch.from_numpy(frames))
            proprio.copy_(torch.from_numpy(state))
            graph.replay()
            result = output.cpu().numpy()
            if checked < 3:
                eager = predict(frames, state)
                print('Graph check, maximum absolute error', np.max(np.abs(eager-result)), flush=True)
                np.testing.assert_allclose(result, eager, atol=1e-6, rtol=0)
                checked += 1
            return result
        replay.action_schema = schema
        return replay
    predict.action_schema = schema
    return predict


def make_model():
    model = mujoco.MjModel.from_xml_path(PANDA_SCENE_PATH)
    table = model.geom("table_top").id
    model.geom_condim[table] = 6
    model.geom_friction[table] = [.8, .01, .004]
    return model


def initialize(model, combo, n_lying, seed):
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    for _ in range(30):
        poses = sample_subset_poses(rng, combo, n_lying)
        if poses is not None:
            break
    else:
        raise RuntimeError(f"No valid object placement for {seed}")
    for i, (body, *_) in enumerate(DRINK_SPECS):
        bid = model.body(body).id
        start = model.jnt_qposadr[model.body_jntadr[bid]]
        if i in combo:
            pos, quat, _ = poses[i]
            data.qpos[start:start+7] = np.r_[pos, quat]
        else:
            data.qpos[start:start+7] = [5.+i, 5., -5., 1., 0., 0., 0.]
    data.qpos[:7] = data.ctrl[:7] = PANDA_HOME
    data.qpos[7:9] = [.04, .04]
    data.ctrl[7] = 255.
    mujoco.mj_forward(model, data)
    for _ in range(60):
        data.qfrc_applied[:7] = data.qfrc_bias[:7]
        mujoco.mj_step(model, data)
    return data


def rollout(model, renderer, predict, case, mode, steps):
    name, combo, n_lying, seed, limit = case
    data = initialize(model, combo, n_lying, seed)
    schema = getattr(predict, "action_schema", LEGACY)
    if schema == SCHEMA:
        validate_model(model)
        if mode != 'raw':
            raise ValueError('Block policies use --mode raw only')
    scratch = mujoco.MjData(model) if schema == SCHEMA else None
    guard = ContactGuard(model) if mode == "guard" else None
    bids = [model.body(item).id for item, *_ in DRINK_SPECS]
    sid = model.site("link_tcp").id
    pressure = [int(model.sensor(f"{hand}_fingertip_pressure").adr[0])
                for hand in ("left", "right")]
    frames, targets, actions, events = [], [], [], []
    integral = np.zeros(7)

    def capture():
        frames.append((data.qpos.copy(), data.ctrl.copy(), data.sensordata[pressure].copy(),
                       data.site_xpos[sid].copy(), data.xipos[bids].copy(),
                       data.xpos[bids].copy(), data.xmat[bids].copy()))
    capture()
    for _ in range(steps or limit):
        images = []
        view = image_state(model, data, scratch)
        for cam in ("global_cam", "wrist_cam"):
            renderer.update_scene(view, camera=cam)
            images.append(renderer.render().copy())
        aperture = float(np.clip(.5*data.qpos[7:9].sum()/.04, 0., 1.))
        force = data.sensordata[pressure]
        state = np.r_[data.qpos[:7], aperture, force].astype(np.float32)
        chunk = predict(np.stack(images), state)
        action, event = select_action(chunk, schema), "raw"
        if guard:
            action, event = guard.act(action, data.ctrl[:7], data.qpos[:7], aperture, force)
        if not np.isfinite(action).all():
            raise FloatingPointError(f"Non-finite action for {name}, step {len(events)+1}")
        targets.append(chunk)
        actions.append(action)
        events.append(event)
        execute(model, data, action, integral, schema=schema)
        capture()
    trace = dict(zip(("q", "ctrl", "force", "tcp", "com", "pos", "rot"),
                     map(np.asarray, zip(*frames))))
    trace.update(pred=np.asarray(targets), act=np.asarray(actions), event=np.asarray(events),
                 combo=np.asarray(combo), seed=seed)
    return trace


def first_true(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def score(trace, case):
    name, combo, n_lying, seed, _ = case
    pos, com, rot, tcp = (trace[k] for k in ("pos", "com", "rot", "tcp"))
    order = sorted(combo, key=lambda i: (int(rot[0, i, 8] < .85), i))
    force = trace["force"]
    dual = np.min(force, axis=1) > 1.
    single = (np.max(force, axis=1) > 5.) & (np.min(force, axis=1) < .1)
    items = {}
    for i in order:
        body, cn, *_ = DRINK_SPECS[i]
        surface = np.array(PANDA_SHELF_SLOTS[body])
        offset = DRINK_GEOM[body][1] - DRINK_INSET[body]
        grasp = pos[:, i] + offset * rot[:, i, [2, 5, 8]]
        rise = com[:, i, 2] - com[0, i, 2]
        xy = np.linalg.norm((tcp-grasp)[:, :2], axis=1)
        low = first_true(tcp[:, 2] <= grasp[0, 2] + .020)
        # A slot counts only after the wrist withdraws and the bottle stays
        # upright near the shelf surface for four successive observations.
        distance = np.linalg.norm(pos[:, i, :2] - surface[:2], axis=1)
        placed = ((distance < .050) & (np.abs(pos[:, i, 2]-surface[2]) < .012)
                  & (rot[:, i, 8] > .95) & (np.linalg.norm(tcp-grasp, axis=1) > .065))
        stable = np.zeros(len(pos), dtype=bool)
        for t in np.flatnonzero(placed):
            if t >= 3 and placed[t-3:t+1].all():
                stable[t] = np.max(np.linalg.norm(pos[t-3:t+1, i]-pos[t, i], axis=1)) < .005
        lift = first_true(rise >= .100)
        dropped = lift is not None and bool((rise[lift:] < .055).any())
        both_near = first_true(dual & (xy < .05) & (np.abs(tcp[:, 2]-grasp[:, 2]) < .05))
        items[i] = dict(name=cn, standing=bool(rot[0, i, 8] >= .85),
                        both_near=both_near, first_lift=lift, first_slot=first_true(stable),
                        stable_slot=bool(stable[-1]), dropped=dropped,
                        final_slot_xy_mm=round(float(distance[-1])*1e3, 2))
        if i == order[0]:
            held = bool(rise[48] >= .100) if len(rise) > 48 else None
            approach = round(float(xy[low])*1e3, 2) if low is not None else None
            first_peak = round(float(rise.max())*1e3, 2)
    def sequence(key):
        return [i for t, i in sorted((items[i][key], i) for i in order
                                      if items[i][key] is not None)]
    lifts, slots = sequence("first_lift"), sequence("first_slot")
    ordered = lifts == order and slots == order
    if ordered:
        ordered = all(items[i]["first_lift"] < items[i]["first_slot"] for i in order)
        ordered &= all(items[a]["first_slot"] < items[b]["first_lift"]
                       for a, b in zip(order, order[1:]))
    n_ok = sum(it["stable_slot"] for it in items.values())
    home = np.linalg.norm(trace["q"][-1, :7]-PANDA_HOME) < .15
    return dict(name=name, seed=seed, steps=len(pos)-1, expected=order,
                first_upright=items[order[0]]["standing"], first_xy20_mm=approach,
                first_peak_mm=first_peak, held48=held, lifted_order=lifts, placed_order=slots,
                ordered=ordered, stable_slots=n_ok, returned_home=bool(home),
                success=ordered and n_ok == len(order), both_frames=int(dual.sum()),
                one_sided_frames=int(single.sum()), events=dict(Counter(trace["event"])),
                items=items)


def aggregate(rows):
    result = dict(cases=len(rows), held48=sum(r["held48"] is True for r in rows),
                  tested48=sum(r["held48"] is not None for r in rows),
                  stable_slots=sum(r["stable_slots"] for r in rows),
                  bottles=sum(len(r["expected"]) for r in rows),
                  ordered_success=sum(r["success"] for r in rows),
                  ordered_and_home=sum(r["success"] and r["returned_home"] for r in rows))
    for standing, key in ((True, "upright"), (False, "fallen")):
        subset = [r for r in rows if r["first_upright"] == standing and r["held48"] is not None]
        result[key] = dict(held48=sum(r["held48"] for r in subset), cases=len(subset))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["raw", "guard"], help="Default: raw for action blocks, guard for legacy")
    parser.add_argument("--suite", choices=["all", "default", "bench18", "fresh"], default="all")
    parser.add_argument("--steps", type=int, default=0, help="0 uses each case's full horizon")
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--ckpt", default=BEST_CKPT)
    parser.add_argument("--vjepa_ckpt", default=ENCODER_CKPT)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    tests = cases(args.suite)
    if args.seeds:
        tests = [case for case in tests if case[3] in args.seeds]
        if {case[3] for case in tests} != set(args.seeds):
            parser.error("Seed outside chosen suite")
    if args.steps < 0:
        parser.error("--steps must be non-negative")
    predict = load_predictor(args)
    if args.mode is None:
        args.mode = 'raw' if predict.action_schema == SCHEMA else 'guard'
    if predict.action_schema == SCHEMA and args.mode != 'raw':
        parser.error('Block policies use --mode raw only')
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config.json").open("x") as f:
        json.dump(dict(vars(args), scene_xml=Path(PANDA_SCENE_PATH).name, action_schema=predict.action_schema), f,
                  default=str, ensure_ascii=False, indent=2)
    model = make_model()
    rows, playback = [], {}
    with mujoco.Renderer(model, height=256, width=256) as renderer:
        for case in tests:
            t0 = time.monotonic()
            trace = rollout(model, renderer, predict, case, args.mode, args.steps)
            row = score(trace, case)
            rows.append(row)
            playback[row["name"]] = trace["q"]
            np.savez_compressed(out / f'trace_{row["seed"]}.npz', **trace)
            with (out / "cases.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f'{row["name"]} held48={row["held48"]} XY={row["first_xy20_mm"]} mm '
                  f'slots={row["stable_slots"]}/{len(case[1])} success={row["success"]} '
                  f'{row["events"]} {time.monotonic()-t0:.1f}s', flush=True)
    np.savez_compressed(out / "rollouts.npz", **playback)
    summary = aggregate(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
