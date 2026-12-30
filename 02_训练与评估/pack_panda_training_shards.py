"""Pack Panda image pairs with the action contract selected by the dataset.

IK v2 uses complete 48 x 2 ms control blocks following observation t. The
default stride is one. Partial terminal HOME blocks do not enter training.

Legacy keyframes:
  - Stationary HOME frame 0 (zero proprioception leak)
  - Regular stride=16 frames across the full episode
  - Grasp-dense alignment frames (tc - 4, tc - 2, tc) around every gripper-close onset
  - Final stationary HOME stop frame (T - 3)
Encodes dual 256x256 RGB views (global_cam + wrist_cam) as JPEG q=95 subsampling=0 (4:4:4, near-lossless),
together with 10-DoF state (7 joints + 1 gripper + 2 fingertip pressures), 16-step 8-DoF action chunks,
and next-keyframe pointers for FutureLatentPredictor world-model loss.
"""
import argparse
import hashlib
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from project_paths import DATA
from panda_actions import LEGACY, SCHEMA, STEPS, read_blocks

PANDA_HOME = np.array([0.0, -0.55, 0.0, -2.25, 0.0, 1.70, 0.7854], dtype=np.float32)


def manifest_schema(rows):
    schemas = {SCHEMA if r.get("expert") == "ik_expert_v2" else LEGACY for r in rows}
    if len(schemas) != 1:
        raise ValueError("Empty dataset or mixed action contracts")
    schema = schemas.pop()
    if any(r.get("action_schema", schema) != schema for r in rows):
        raise ValueError("Manifest action schema disagrees with the expert")
    return schema


def encode_jpeg_444(rgb_arr: np.ndarray, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_arr).save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def read_mp4_indices(path: str, idxs: list) -> dict:
    """Decode selected RGB frames using PyAV or the pilot auditor's OpenCV backend."""
    wanted = set(idxs)
    max_idx = max(idxs)
    out = {}
    try:
        import av
    except ModuleNotFoundError:
        import cv2
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            if not cap.isOpened():
                raise OSError(f"Cannot open {path}")
            for i in range(max_idx + 1):
                ok, frame = cap.read()
                if not ok:
                    break
                if i in wanted:
                    out[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
        return out
    with av.open(path) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in wanted:
                out[i] = frame.to_ndarray(format="rgb24")
                if len(out) == len(wanted):
                    break
            if i >= max_idx:
                break
    return out


def process_shard(args_tuple):
    shard_id, rows, data_dir, out_dir, stride, chunk, quality = args_tuple
    schema = manifest_schema(rows)
    dense = schema == SCHEMA
    if dense and chunk != STEPS:
        raise ValueError(f"{SCHEMA} requires --chunk {STEPS}")
    out_path = os.path.join(out_dir, f"shard_{shard_id:02d}.npz")
    if os.path.exists(out_path):
        with np.load(out_path) as z:
            if str(z.get("action_schema", LEGACY)) != schema:
                raise ValueError(f"Incompatible existing shard {out_path}")
        return shard_id, 0, os.path.getsize(out_path)

    g_jpegs = []
    w_jpegs = []
    states = []
    acts = []
    fut_offsets = []
    is_home = []
    is_grasp = []
    ep_ids = []
    k_drinks = []
    frame_indices = []

    t0 = time.time()
    for idx_in_s, r in enumerate(rows):
        ep_dir = os.path.join(data_dir, r["rel_path"])
        h5p = os.path.join(ep_dir, "trajectory.h5")
        gp = os.path.join(ep_dir, "global_cam.mp4")
        wp = os.path.join(ep_dir, "wrist_cam.mp4")
        if not (os.path.exists(h5p) and os.path.exists(gp) and os.path.exists(wp)):
            if dense:
                raise FileNotFoundError(f"Incomplete episode {ep_dir}")
            continue

        with h5py.File(h5p, "r") as hf:
            qpos = np.asarray(hf["observation/robot_state/joint_positions"], dtype=np.float32)
            gpos = np.asarray(hf["observation/robot_state/gripper_position"], dtype=np.float32).reshape(-1, 1)
            tact = np.asarray(hf["observation/tactile/fingertip_pressure"], dtype=np.float32).reshape(-1, 2)
            if dense:
                if hf.attrs.get("expert") != "ik_expert_v2" or hf.attrs.get("wrist_profile") != "A":
                    raise ValueError(f"Expected IK v2 with camera A in {h5p}")
                blocks, valid = read_blocks(hf)
                # Frame t already precedes block t. Never apply the old +1 shift.
                if (len(qpos) < 4 or blocks.shape != (len(valid), STEPS, 8)
                        or not np.array_equal(np.flatnonzero(valid == STEPS), np.arange(len(qpos)-1))):
                    raise ValueError(f"Invalid observation/action timing in {h5p}")
                act_all = blocks[:len(qpos)-1]
                gcmd_1d = np.r_[gpos[0, 0], act_all[:, -1, 7]]
            else:
                if hf.attrs.get("expert") == "ik_expert_v2":
                    raise ValueError(f"IK v2 episode in legacy manifest: {h5p}")
                qcmd = np.asarray(hf["action/joint_position"], dtype=np.float32)
                gcmd = np.asarray(hf["action/gripper_position"], dtype=np.float32).reshape(-1, 1)
                act_all = np.concatenate([qcmd, gcmd], axis=1)
                gcmd_1d = gcmd[:, 0]

        T = len(qpos)
        if T < 4:
            continue

        # Panda gripper: 1.0 = open, < 0.90 = closing/closed
        close_starts = [t for t in range(1, T - 1) if gcmd_1d[t - 1] >= 0.92 and gcmd_1d[t] < 0.92]

        offset = r["episode_id"] % stride
        base_idxs = [0, T - 3] + list(range(offset, T - 1, stride))
        for tc in close_starts:
            for dt in (-4, -2, 0):
                tt = tc + dt
                if 0 <= tt < T - 1:
                    base_idxs.append(tt)
        idxs = sorted(set(t for t in base_idxs if 0 <= t < T))
        if len(idxs) < 2:
            continue

        fg_map = read_mp4_indices(gp, idxs)
        fw_map = read_mp4_indices(wp, idxs)
        valid_idxs = [t for t in idxs if t in fg_map and t in fw_map]
        if dense and valid_idxs != idxs:
            raise ValueError(f"Missing video frame in {ep_dir}")
        if len(valid_idxs) < 2:
            continue

        state_all = np.concatenate([qpos, gpos, tact], axis=1)  # (T, 10)

        n_v = len(valid_idxs)
        for j, t in enumerate(valid_idxs):
            g_jpegs.append(encode_jpeg_444(fg_map[t], quality=quality))
            w_jpegs.append(encode_jpeg_444(fw_map[t], quality=quality))
            states.append(state_all[t])
            fut = act_all[t] if dense else np.stack([act_all[min(t + 1 + c, T - 1)] for c in range(chunk)])
            acts.append(fut)
            frame_indices.append(t)
            fut_offsets.append(1 if j + 1 < n_v else 0)
            is_home.append(bool(np.linalg.norm(qpos[t] - PANDA_HOME) < 0.08))
            is_grasp.append(any((tc - 5) <= t <= (tc + 1) for tc in close_starts))
            ep_ids.append(r["episode_id"])
            k_drinks.append(r["k_drinks"])

        if (idx_in_s + 1) % 200 == 0:
            print(f"[Shard {shard_id:02d}] {idx_in_s+1}/{len(rows)} eps | {len(states)} samples | {time.time()-t0:.0f}s", flush=True)

    # Store variable-length JPEGs as flat uint8 buffer + int64 offsets (fast, zero pickle needed!)
    g_lens = np.array([len(b) for b in g_jpegs], dtype=np.int64)
    w_lens = np.array([len(b) for b in w_jpegs], dtype=np.int64)
    g_offs = np.concatenate([[0], np.cumsum(g_lens)])
    w_offs = np.concatenate([[0], np.cumsum(w_lens)])
    g_buf = np.frombuffer(b"".join(g_jpegs), dtype=np.uint8)
    w_buf = np.frombuffer(b"".join(w_jpegs), dtype=np.uint8)

    tmp_path = out_path + ".tmp.npz"
    np.savez(
        tmp_path,
        action_schema=schema, chunk=chunk, frame_index=np.asarray(frame_indices, dtype=np.int32),
        g_buf=g_buf,
        g_offs=g_offs,
        w_buf=w_buf,
        w_offs=w_offs,
        states=np.asarray(states, dtype=np.float32),
        acts=np.asarray(acts, dtype=np.float32),
        fut_offsets=np.asarray(fut_offsets, dtype=np.int8),
        is_home=np.asarray(is_home, dtype=np.bool_),
        is_grasp=np.asarray(is_grasp, dtype=np.bool_),
        ep_ids=np.asarray(ep_ids, dtype=np.int32),
        k_drinks=np.asarray(k_drinks, dtype=np.int8),
    )
    os.replace(tmp_path, out_path)
    sz = os.path.getsize(out_path)
    print(f"[Shard {shard_id:02d}] DONE: {len(states)} samples, {sz/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
    return shard_id, len(states), sz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(DATA / "panda_supermarket_dataset"))
    ap.add_argument("--out_dir", help="Fresh output directory for each dataset and action contract")
    ap.add_argument("--num_shards", type=int, default=12)
    ap.add_argument("--stride", type=int, help="Observation stride (IK v2: 1, legacy: 16)")
    ap.add_argument("--chunk", type=int, help=f"Action steps (IK v2: {STEPS}, legacy: 16)")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    mpath = os.path.join(args.data_dir, "manifest.jsonl")
    rows = [json.loads(line) for line in open(mpath, encoding="utf-8") if line.strip()]
    schema = manifest_schema(rows)
    dense = schema == SCHEMA
    if args.stride is None:
        args.stride = 1 if dense else 16
    if args.chunk is None:
        args.chunk = STEPS if dense else 16
    if dense and args.chunk != STEPS:
        ap.error(f"{SCHEMA} requires --chunk {STEPS}")
    if not 1 <= args.num_shards <= len(rows) or min(args.stride, args.chunk, args.workers) < 1:
        ap.error("Invalid shard count, worker count, stride or chunk")
    if args.out_dir is None:
        args.out_dir = str(Path(args.data_dir).resolve()) + "_ctrl_shards" if dense else str(DATA / "panda_train_shards")
    dest = Path(args.out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "action_contract.json"
    if dense:
        spec = dict(action_schema=schema, chunk=args.chunk, stride=args.stride,
                    num_shards=args.num_shards, quality=args.quality,
                    manifest_sha256=hashlib.sha256(Path(mpath).read_bytes()).hexdigest())
        if marker.exists():
            if json.loads(marker.read_text()) != spec:
                ap.error("Existing pack settings or manifest differ. Use a new --out_dir.")
        elif any(dest.iterdir()):
            ap.error("IK v2 requires a separate --out_dir.")
        else:
            marker.write_text(json.dumps(spec, indent=2) + "\n")
    elif marker.exists():
        ap.error("Cannot mix legacy and IK v2 shards.")
    rows.sort(key=lambda r: (r["k_drinks"], r["episode_id"]) if dense else r["episode_id"])
    print(f"Packing {len(rows)} episodes into {args.num_shards} stratified shards -> {args.out_dir}", flush=True)

    tasks = []
    for s in range(args.num_shards):
        # Assign whole episodes. Per-K counts differ by at most one among shards.
        shard_rows = rows[s :: args.num_shards]
        tasks.append((s, shard_rows, args.data_dir, args.out_dir, args.stride, args.chunk, args.quality))

    t0 = time.time()
    tot_samples, tot_bytes = 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for sid, ns, sz in ex.map(process_shard, tasks):
            tot_samples += ns
            tot_bytes += sz
    print(f"ALL {args.num_shards} SHARDS DONE! total_samples={tot_samples:,} | total_size={tot_bytes/1e9:.2f} GB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
