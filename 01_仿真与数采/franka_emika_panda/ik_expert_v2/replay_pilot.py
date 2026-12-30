"""Headless, open-loop physical replay of the IK pilot. Reads existing episodes only.

The 96 ms branch uses the deployed action interpolator. The 2 ms reference
branch replays raw actuator controls with live gravity compensation. Both
start at the planned randomized layout. Recorded poses are for comparison
only and are never assigned to MuJoCo. Neither branch runs the expert.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.update(MUJOCO_GL="disable", CUDA_VISIBLE_DEVICES="", PANDA_DRINK_MODEL="v2")
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "02_训练与评估/panda_contact_v2"))

import h5py
import numpy as np
import mujoco as mj
from eval_contact import DRINK_SPECS, PANDA_HOME, PANDA_SHELF_SLOTS, execute, score, first_true
from expert_reference import BASE, TraceRecorder
from collect_panda_supermarket_dataset import PandaEpisodeCollector
from show_layout import prepare


def init_worker():
    global scene
    with patch.object(mj, "Renderer", return_value=None):
        scene = PandaEpisodeCollector(img_size=256, record_every=12)
    if scene.scene_xml != "supermarket_panda_v2.xml" or scene.model.opt.timestep != .002:
        raise ValueError("Expected Panda v2 at 2 ms")
    camera = scene.model.camera("wrist_cam")
    if camera.fovy[0] != 75. or not np.array_equal(camera.pos, [.054, 0., .052]):
        raise ValueError("Expected wrist camera A")


def evaluate(trace, row, phase, target, carry_ranges, cosine_2ms):
    order, stock = row["order"], row["prefilled_indices"]
    case = ("pilot", row["combo_indices"], row["n_lying"], row["seed"], len(trace["q"])-1)
    r = score(trace, case)
    if r["expected"] != order:
        raise ValueError("Wrong initial order")
    if stock:
        pre = score(trace, ("stock", stock, 0, row["seed"], len(trace["q"])-1))
        stock_ok = pre["stable_slots"]
    else:
        stock_ok = 0
    # Also report the expert's tighter pose criteria and high-grip evidence.
    strict = {}
    for i in order + stock:
        surface = PANDA_SHELF_SLOTS[DRINK_SPECS[i][0]]
        off = trace["pos"][-1, i] - surface
        strict[i] = bool(np.linalg.norm(off[:2]) <= .020 and abs(off[2]) <= .005
                         and trace["rot"][-1, i, 8] >= .985)
    for i, item in r["items"].items():
        dual = (trace["contact"][:, :, i] & (trace["force"] > 1.)).all(axis=1)
        high = trace["com"][:, i, 2] - trace["com"][0, i, 2] >= .1
        upright = trace["rot"][:, i, 8] > .95
        mask = dual & high & upright
        held = first_true(np.lib.stride_tricks.sliding_window_view(mask, 3).all(axis=1))
        # At expert phase boundaries, compare the pose actually reached by
        # each independent replay. Phase metadata never enters the actuator.
        # qpos is post-integration. xmat at mj_step return describes the
        # preceding time step, so measure phase angles from quaternions.
        first, stop = carry_ranges[i]
        sample_cos = np.r_[trace["rot"][0, i, 8], cosine_2ms[47::48, i]]
        angle = np.degrees(np.arccos(sample_cos.clip(-1., 1.)))
        tilt, forces, touches = {}, {}, {}
        for label in ("lift", "pivot", "lock", "carry", "lower", "release", "withdraw"):
            frames = np.flatnonzero((target == i) & (phase == label.encode()))
            if len(frames):
                tilt[label] = round(float(angle[frames[-1]]), 3)
                forces[label] = trace["force"][frames[-1]].round(4).tolist()
                touches[label] = bool(dual[frames[-1]])
        lock = np.flatnonzero((target == i) & (phase == b"lock"))
        carry = np.flatnonzero((target == i) & (phase == b"carry"))
        if not np.array_equal(carry, np.arange(first // 48 + 1, stop // 48 + 1)):
            raise ValueError("Carry event markers do not agree with sampled labels")
        if not item["standing"] and not len(lock):
            raise ValueError("Missing lock frame")
        min_cos = float(cosine_2ms[first:stop, i].min())
        item.update(strict_slot=strict[i], upright_grip_high=held,
                    tilt_deg_last_sample=tilt, final_tilt_deg=round(float(angle[-1]), 3),
                    pad_N_last_sample=forces, bilateral_last_sample=touches,
                    lock_upright=bool(sample_cos[lock[-1]] >= .99) if len(lock) else None,
                    carry_min_cosine=min_cos, carry_upright=min_cos > .95,
                    carry_upright_sampled=bool(np.all(sample_cos[carry] > .95)),
                    first_bilateral=first_true(dual))
    home_error = float(np.linalg.norm(trace["q"][-1, :7] - PANDA_HOME))
    complete = bool(r["success"] and r["returned_home"] and stock_ok == len(stock))
    r.update(prefilled_stable=stock_ok, complete=complete, home_error_rad=home_error,
             sequence_and_pose_complete=complete and all(
                 it["carry_upright"] and (it["standing"] or it["lock_upright"])
                 for it in r["items"].values()),
             strict_pose_complete=complete and all(strict.values()) and home_error <= .03)
    return r


def run_branch(row, qref, actions, phase, target, carry_ranges, raw=None, pad_ref=None):
    info = prepare(scene, row)
    m, d = scene.model, scene.data
    if not np.allclose(qref[0], d.qpos, atol=1.e-7, rtol=0.):
        raise ValueError("Seed/layout reconstruction does not match the first frame")
    if info["mass"] != row["mass_scale"] or info["friction"] != row["fric_scale"]:
        raise ValueError("Mass/friction randomization mismatch")
    rec = TraceRecorder(m, 256, 256)
    rec.update_scene(d, "global_cam")
    integral = np.zeros(7)
    peak = 0.
    step = mj.mj_step
    count = len(raw) if raw is not None else (len(actions)-1)*48
    qpos = np.empty((count, m.nq))
    cursor = 0

    def measure(model, data):
        nonlocal peak, cursor
        step(model, data)
        qpos[cursor] = data.qpos
        cursor += 1
        peak = max(peak, data.sensordata[scene.l_adr], data.sensordata[scene.r_adr])

    if raw is None:
        # HOME is frame 0. From frame t apply target t+1, with the exact same
        # interpolation and arm integral as eval_contact and live_inference.
        with patch.object(mj, "mj_step", measure):
            for action in actions[1:]:
                execute(m, d, action, integral)
                rec.update_scene(d, "global_cam")
    else:
        pads = np.empty((len(raw), 2))
        for j, ctrl in enumerate(raw, 1):
            d.ctrl[:] = ctrl
            d.qfrc_applied[:7] = d.qfrc_bias[:7]
            measure(m, d)
            pads[j-1] = d.sensordata[scene.l_adr], d.sensordata[scene.r_adr]
            if j % 48 == 0:
                rec.update_scene(d, "global_cam")
    trace = dict(zip(BASE, map(np.asarray, zip(*rec.frames))))
    if trace["q"].shape != qref.shape or not all(np.isfinite(a).all() for a in trace.values()):
        raise ValueError("Invalid physics trajectory")
    trace["event"] = []
    if cursor != count or not np.array_equal(qpos[47::48], trace["q"][1:]):
        raise ValueError("Mismatch between physics and recording clocks")
    qi = m.jnt_qposadr[m.body_jntadr[scene.drink_bids]]
    cosine = 1. - 2.*(qpos[:, qi + 4]**2 + qpos[:, qi + 5]**2)
    result = evaluate(trace, row, phase, target, carry_ranges, cosine)
    if raw is not None:
        result["pad_max_abs_delta_N"] = float(np.max(np.abs(pads - pad_ref)))
    result.update(mass_scale=info["mass"], friction_scale=info["friction"],
                  peak_pad_N=round(float(peak), 4),
                  qpos_max_abs_delta=float(np.max(np.abs(trace["q"] - qref))),
                  arm_max_abs_delta_rad=float(np.max(np.abs(trace["q"][:, :7] - qref[:, :7]))))
    return result


def replay(task):
    root, row = task
    out = {k: row[k] for k in ("plan_id", "seed", "k_drinks", "n_lying", "order", "prefilled_indices")}
    try:
        with h5py.File(root / row["rel_path"] / "trajectory.h5", "r") as f:
            act = np.column_stack([f["action/joint_position"][:], f["action/gripper_position"][:]])
            qref = f["audit/qpos"][:]
            raw = f["audit/ctrl_2ms"][:]
            pads = f["audit/pad_N_2ms"][:]
            phase, target = f["audit/phase"][:], f["audit/target"][:]
            ticks, labels, which = (f["audit/" + key][:] for key in
                                    ("phase_tick_8ms", "phase_label", "phase_item_index"))
            carry_ranges = {row["order"][which[j]-1]: (4*ticks[j], 4*ticks[j+1])
                            for j in np.flatnonzero(labels == b"carry")}
        n = row["num_frames"]
        if (n < 4 or qref.shape != (n, scene.model.nq) or act.shape != (n, 8)
                or raw.shape != (len(raw), 8) or len(raw)//48 != n-1
                or pads.shape != (len(raw), 2) or not all(np.isfinite(a).all() for a in (qref, act, raw, pads))
                or not np.allclose(act[0, :7], PANDA_HOME, atol=1.e-6)
                or not np.isclose(act[0, 7], 1.) or act[:, 7].min() < 0. or act[:, 7].max() > 1.):
            raise ValueError(f"Unexpected action data: {n=}, {qref.shape=}, {act.shape=}, {raw.shape=}")
        out["trailing_2ms_steps"] = len(raw) % 48
        out["replay_96ms"] = run_branch(row, qref, act, phase, target, carry_ranges)
        out["replay_2ms"] = run_branch(row, qref, act, phase, target, carry_ranges, raw, pads)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def overview(rows, branch):
    valid = [r[branch] for r in rows if branch in r]
    items = [it for s in valid for it in s["items"].values()]
    fallen = [it for it in items if not it["standing"]]
    return dict(
        cases=len(rows), evaluated=len(valid),
        complete=sum(s["complete"] for s in valid), ordered=sum(s["ordered"] for s in valid),
        strict_pose_complete=sum(s["strict_pose_complete"] for s in valid),
        sequence_and_pose_complete=sum(s["sequence_and_pose_complete"] for s in valid),
        fallen_total=len(fallen), fallen_lock_upright=sum(it["lock_upright"] for it in fallen),
        fallen_carry_upright=sum(it["carry_upright"] for it in fallen),
        fallen_carry_upright_sampled=sum(it["carry_upright_sampled"] for it in fallen),
        fallen_lock_and_carry=sum(it["lock_upright"] and it["carry_upright"] for it in fallen),
        returned_home=sum(s["returned_home"] for s in valid),
        prefilled=sum(len(r["prefilled_indices"]) for r in rows),
        prefilled_stable=sum(s["prefilled_stable"] for s in valid),
        targets=sum(r["k_drinks"] for r in rows), stable_slots=sum(s["stable_slots"] for s in valid),
        upright_held_high=sum(it["upright_grip_high"] is not None for it in items),
        by_initial_pose={
            label: dict(targets=len(sub), stable_slots=sum(it["stable_slot"] for it in sub),
                        upright_held_high=sum(it["upright_grip_high"] is not None for it in sub))
            for label, standing in (("upright", True), ("fallen", False))
            for sub in [[it for it in items if it["standing"] == standing]]},
        peak_pad_N=max((s["peak_pad_N"] for s in valid), default=None),
        cases_above_100N=sum(s["peak_pad_N"] > 100. for s in valid),
        qpos_max_abs_delta=max((s["qpos_max_abs_delta"] for s in valid), default=None),
        qpos_matching_1e_9=sum(s["qpos_max_abs_delta"] <= 1e-9 for s in valid),
        pad_max_abs_delta_N=max((s["pad_max_abs_delta_N"] for s in valid if "pad_max_abs_delta_N" in s),
                                default=None),
        failed_plan_ids=[r["plan_id"] for r in rows if not r.get(branch, {}).get("complete")])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="Default: ROOT/replay")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--from-simulation", action="store_true",
                    help="Read successful simulation.jsonl rows during video rendering.")
    args = ap.parse_args()
    filename = "simulation.jsonl" if args.from_simulation else "manifest.jsonl"
    rows = list(map(json.loads, (args.root / filename).read_text().splitlines()))
    source = [r for r in rows if r["success"]] if args.from_simulation else rows
    if not 1 <= len(source) <= 120 or args.workers < 1:
        ap.error("Requires 1–120 pilot episodes and positive worker count")
    if any(len({row[k] for row in source}) != len(source) for k in ("plan_id", "seed", "rel_path")):
        ap.error("Repeated episode")
    tasks = [(args.root, row) for row in sorted(source, key=lambda r: -r["k_drinks"])]
    records = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), initializer=init_worker) as pool:
        for n, result in enumerate(pool.map(replay, tasks), 1):
            records.append(result)
            if n % 10 == 0 or n == len(tasks) or "error" in result:
                print(f"{n}/{len(tasks)} plan={result['plan_id']}", result.get("error", ""), flush=True)
    records.sort(key=lambda r: r["plan_id"])
    summary = dict(source=filename, source_rows=len(rows), episodes=len(records), mujoco=mj.__version__,
                   errors=sum("error" in r for r in records),
                   definitions={
                       "replay_96ms": "Deploy action[1:] with 48-step interpolation and no expert or guard.",
                       "replay_2ms": "Reapply every actuator control with live bias compensation only.",
                       "complete": "eval_contact.score requires ordered stable slots, plus stable stock and HOME.",
                       "strict_pose_complete": "Also require 20 mm XY, 5 mm Z, up cosine >= .985, HOME within .03 rad.",
                       "sequence_and_pose_complete": "Complete plus fallen lock up cosine >= .99 at last lock frame and all carries up cosine > .95 throughout.",
                       "carry_upright": "Use every post-step 2 ms orientation from the expert's carry intervals, including in the 96 ms replay.",
                       "pad_N_last_sample": "Left and right pad readings at the last 96 ms frame of each recorded phase.",
                       "upright_held_high": "Three consecutive sampled frames with bilateral contact >1 N on target, rise >=100 mm and up cosine >.95.",
                       "sample_grid": "Evaluate both branches on common 96 ms frames. Raw tail contributes to peak only."})
    for branch in ("replay_96ms", "replay_2ms"):
        summary[branch] = overview(records, branch)
        summary[branch]["by_k"] = {k: overview([r for r in records if r["k_drinks"] == k], branch)
                                   for k in sorted({r["k_drinks"] for r in records})}
    out = args.out or args.root / "replay"
    out.mkdir(exist_ok=True, parents=True)
    for path, data in ((out/"cases.jsonl", "".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in records)),
                       (out/"summary.json", json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n")):
        tmp = path.with_suffix(path.suffix+".tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(path)
    print(json.dumps({b: {k:v for k,v in summary[b].items() if k != "by_k"}
                      for b in ("replay_96ms", "replay_2ms")}, ensure_ascii=False))
    if summary["errors"]:
        raise SystemExit("At least one replay errored. See cases.jsonl")


if __name__ == "__main__":
    main()
