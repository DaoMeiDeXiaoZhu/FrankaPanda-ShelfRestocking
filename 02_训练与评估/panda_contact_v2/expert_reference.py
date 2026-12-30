"""Run the original data-collection expert once per full-test seed, without image rendering.

Run from the project root with the directory containing config.json as the argument.
Use --verify-only after all policy trajectories have been written to recheck matching starts.
"""
import argparse
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from eval_contact import DRINK_SPECS, aggregate, mujoco, score
from collect_panda_supermarket_dataset import PandaEpisodeCollector

BASE = ("q", "ctrl", "force", "tcp", "com", "pos", "rot", "tcp_rot", "contact")


class TraceRecorder:
    """Substitute for Renderer during collector construction. No OpenGL context."""
    def __init__(self, model, height, width):
        self.m = model
        self.drinks = [model.body(d[0]).id for d in DRINK_SPECS]
        self.item_ids = {v:i for i,v in enumerate(self.drinks)}
        self.sid = model.site("link_tcp").id
        self.pressure = [int(model.sensor(s+"_fingertip_pressure").adr[0]) for s in ("left","right")]
        self.pads = [model.geom(s+"_finger_pad").id for s in ("left","right")]
        self.frames = []
        self.blank = np.empty((0,), dtype=np.uint8)

    def update_scene(self, data, camera):
        if camera != "global_cam":
            return
        d = data
        contact = np.zeros((2,7), dtype=bool)
        for g1,g2 in d.contact.geom:
            for pad, obj in ((g1,g2),(g2,g1)):
                if pad in self.pads:
                    idx = self.item_ids.get(self.m.geom_bodyid[obj],6)
                    contact[self.pads.index(pad),idx] = True
        self.frames.append((d.qpos.copy(), d.ctrl.copy(), d.sensordata[self.pressure].copy(),
                            d.site_xpos[self.sid].copy(), d.xipos[self.drinks].copy(),
                            d.xpos[self.drinks].copy(), d.xmat[self.drinks].copy(),
                            d.site_xmat[self.sid].copy(), contact))

    def render(self):
        return self.blank

    def close(self):
        pass


def evaluate_one(env, n, group, combo, lying, seed, out):
    start = time.monotonic()
    frames = env.renderer.frames
    frames.clear()
    result = env.collect_episode(tuple(combo), lying, seed)
    # A failed pickup returns None with a partial trajectory; preserve it for scoring.
    if not frames:
        raise ValueError(f"Seed {seed} could not be initialized")
    trace = dict(zip(BASE, map(np.asarray, zip(*frames))))
    trace.update(event=np.full(len(frames)-1, "expert"), seed=seed, combo=np.asarray(combo))
    k = len(combo)
    case = (f"{group}_{n:02d}_K{k}_L{lying}", combo, lying, seed, 120*k+100)
    row = score(trace, case)
    prefilled = [j for j in range(6) if j not in combo and trace["pos"][0,j,0] < 1.0]
    # Evaluate prefilled items against the same final stability test, without counting them as picks.
    stable = {}
    if prefilled:
        prem = score(trace, (case[0], prefilled, 0, seed, case[4]))
        stable = {i: prem["items"][i]["stable_slot"] for i in prefilled}
    if result is not None:
        meta = result[-1]
        assert meta["num_frames"] == len(frames)
        assert [DRINK_SPECS[i][0] for i in prefilled] == meta["shelf_prefilled_names"]
    row.update(group=group, collector_accepted=result is not None, prefilled_stable=stable,
               scene=dict(combo=combo, lying=lying, seed=seed, prefilled=prefilled, order=row["expected"]),
               complete=bool(row["success"] and row["returned_home"] and all(stable.values())))
    np.savez_compressed(out/f"trace_{seed}.npz", **trace)
    with (out/"cases.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(n, seed, "steps", row["steps"], "accepted", row["collector_accepted"],
          "stable", row["stable_slots"], "/", k, "complete", row["complete"],
          f"{time.monotonic()-start:.1f}s", flush=True)
    return row


def verify(root, out):
    policy = {r["seed"]:r for r in map(json.loads, (root/"cases.jsonl").read_text().splitlines())}
    matched, pending = [], []
    for line in (out/"cases.jsonl").read_text().splitlines():
        row = json.loads(line)
        seed = row["seed"]
        if seed not in policy:
            pending.append(seed)
            continue
        p = policy[seed]
        assert all(p["scene"][k] == v for k,v in row["scene"].items())
        with np.load(root/f"trace_{seed}.npz") as a, np.load(out/f"trace_{seed}.npz") as b:
            for key in BASE:
                np.testing.assert_array_equal(a[key][0], b[key][0], err_msg=f"{seed} {key}")
        matched.append(seed)
    data = dict(matched=matched, pending=pending, compared_initial_fields=BASE)
    (out/"starts.json").write_text(json.dumps(data,indent=2)+"\n")
    print(f"Exact initial matches {len(matched)}, pending {len(pending)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("--verify-only",action="store_true")
    args = ap.parse_args()
    out = args.run/"expert"
    plan = json.loads((args.run/"config.json").read_text())["plan"]
    if not args.verify_only:
        out.mkdir(exist_ok=False)
        with patch.object(mujoco,"Renderer",TraceRecorder):
            env = PandaEpisodeCollector(img_size=256,record_every=12)
        try:
            rows = [evaluate_one(env,n,*task,out) for n,task in enumerate(plan,1)]
        finally:
            env.close()
        summary = {}
        for group in sorted({r["group"] for r in rows}):
            subset = [r for r in rows if r["group"] == group]
            summary[group] = aggregate(subset)
            summary[group].update(complete=sum(r["complete"] for r in subset),
                                  collector_accepted=sum(r["collector_accepted"] for r in subset),
                                  prefilled=sum(len(r["prefilled_stable"]) for r in subset),
                                  prefilled_stable=sum(sum(r["prefilled_stable"].values()) for r in subset))
        (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(summary,flush=True)
    verify(args.run,out)


if __name__ == "__main__":
    main()
