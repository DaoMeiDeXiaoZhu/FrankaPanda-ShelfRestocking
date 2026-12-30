"""Exercise the evaluator on recorded controls only. No CUDA model or policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import h5py
import evaluate as ev
from evaluate import DATA,RUN,PilotScene,Fleet,schedule,aggregate,write
from panda_actions import read_blocks,STEPS


def labels(row):
    with h5py.File(DATA/row["rel_path"]/"trajectory.h5") as f:
        a,v=read_blocks(f)
        return (a[v==STEPS],f["audit/qpos"][:],
                f["audit/pad_N_2ms"][:(row["num_frames"]-1)*STEPS])


def init():
    global scene
    scene=PilotScene(render=False)


def replay(row):
    acts,q,pads=labels(row)
    scene.reset(row,len(acts))
    for b in acts:
        scene.advance(b)
    np.testing.assert_array_equal(scene.t["q"],q)
    np.testing.assert_array_equal(scene.t["pad_2ms"],pads.astype("f4"))
    return scene.finish("expert",None)


def check_render(steps):
    import cv2
    cv2.setNumThreads(1)
    cases=[]
    with Fleet(8) as fleet:
        for subset,rows in schedule(["train32","val","test"],8):
            for idx,r in enumerate(rows):
                fleet.pipes[idx].send(dict(row=r,limit=steps))
            all_states=[fleet.receive(i) for i in range(len(rows))]
            aa=[]
            differences=[]
            for idx,row in enumerate(rows):
                errors=[]
                for j,cam in enumerate(("global_cam","wrist_cam")):
                    cap=cv2.VideoCapture(str(DATA/row["rel_path"]/(cam+".mp4")),
                        cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
                    ok,bgr=cap.read()
                    cap.release()
                    if not ok:
                        raise RuntimeError("Could not decode first frame")
                    # Same independent-rerender tolerance as the collection audit.
                    diff=cv2.absdiff(fleet.rgb[idx,j],bgr[:,:,::-1])
                    errors.append(dict(max_abs=int(diff.max()),mean_abs=float(diff.mean()),
                                       differing_channels=int(np.count_nonzero(diff))))
                    if diff.max()>1 or diff.mean()>=.001:
                        raise ValueError((row['plan_id'],cam,errors))
                differences.append(errors)
                aa.append(oracle(row))
            for tick in range(steps):
                for idx,(st,a) in enumerate(aa):
                    obs,prev=all_states[idx]
                    np.testing.assert_array_equal(obs,st[tick])
                    np.testing.assert_array_equal(prev,a[tick-1,-1] if tick else np.r_[st[0,:7],np.float32(1.)])
                    fleet.pipes[idx].send(a[tick])
                all_states=[fleet.receive(i) for i in range(len(rows))]
            for idx in range(len(rows)):
                fleet.pipes[idx].send(("expert",None))
            for idx,row in enumerate(rows):
                stats=fleet.receive(idx)
                cases.append(dict(plan_id=row['plan_id'],first_rgb_sha256=stats['initial_rgb_sha256'],
                                  first_rgb_error=differences[idx],
                                  first_q_sha256=stats['initial_q_sha256'],steps_checked=stats["steps"]))
    write(RUN/"expert_render_check.json",cases)
    print("Verified",len(cases),"dual-camera first frames, state/command blocks",steps,flush=True)


def oracle(row):
    with h5py.File(DATA/row["rel_path"]/"trajectory.h5") as f:
        s=np.column_stack([f[k][:] for k in ("observation/robot_state/joint_positions",
                                               "observation/robot_state/gripper_position",
                                               "observation/tactile/fingertip_pressure")])
        labels,valid=read_blocks(f)
        return s,labels[valid==STEPS]


class SlotCheck:
    """Known command test double. Requires every live history to match independently."""
    def __init__(self,wave):
        self.lanes=wave
        self.cursors=np.zeros(8,dtype=int)
        self.resets=0
        self.pending=[None]*8
        self.checked=0

    def predict(self,rgb,state,prev,reset):
        y=np.zeros((8,48,8),'f4')
        for i,lane in enumerate(self.lanes):
            if self.pending[i] is None and self.cursors[i]==len(lane):
                continue
            if reset[i]:
                if self.pending[i] is not None:
                    raise ValueError("Reset in middle of case")
                _,row=lane[self.cursors[i]]
                s,a=oracle(row)
                self.pending[i]=(s,a,0,ev.endpoint(row))
                self.cursors[i]+=1
                self.resets+=1
            s,a,t,n=self.pending[i]
            np.testing.assert_array_equal(state[i],s[t])
            np.testing.assert_array_equal(prev[i],a[t-1,-1] if t else np.r_[s[0,:7],np.float32(1)])
            y[i]=a[t]
            self.checked+=1
            self.pending[i]=None if t+1==n else (s,a,t+1,n)
        return y


def check_slots():
    from unittest.mock import patch
    import tempfile
    plans=[]
    for group in ["train8","train32"]:
        jobs=list(schedule([group,'val','test'],8))
        wave=ev.assign(jobs,8,True)[0]
        plans.append(dict(group=group,lanes=[[r['plan_id'] for _,r in lane] for lane in wave],
                          batch_steps=max(sum(ev.endpoint(r) for _,r in lane) for lane in wave)))
    # Exercise the exact scheduler with real RGB, real 2 ms simulation and recorded
    # commands. Different shortened lengths force staggered resets in all slots.
    def short(row):
        return 8+row["plan_id"]%12
    results=[]
    checker=SlotCheck(wave)
    with Fleet(8) as fleet,patch.object(ev,"endpoint",short),tempfile.TemporaryDirectory() as name:
        path=Path(name)
        for key,_ in jobs:
            (path/key).mkdir(exist_ok=True)
        ev.rollout(fleet,checker,wave,path,[],results.append,lambda *args:None)
        for stats in results:
            with np.load(path/stats['set']/f"ep_{stats['plan_id']:05d}.npz") as z:
                if len(z['q'])!=stats["steps"]+1 or len(z["pad_2ms"])!=stats["steps"]*48:
                    raise RuntimeError("Incomplete trace")
    if checker.resets!=48 or len(set(s['plan_id'] for s in results))!=48:
        raise RuntimeError("Reset or episode mismatch")
    result=dict(full_plans=plans,shortened_cases=checker.resets,blocks_verified=checker.checked,
                test_seen=sum(s.get('combination_seen',False) for s in results))
    write(RUN/"slot_check.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--render",action="store_true")
    parser.add_argument("--slots",action="store_true")
    args=parser.parse_args()
    if args.render:
        check_render(12)
    elif args.slots:
        check_slots()
    else:
        rows=[r for _,batch in schedule(['train32','val','test'],8) for r in batch]
        with ProcessPoolExecutor(max_workers=8,initializer=init) as pool:
            results=list(pool.map(replay,rows))
        stats=aggregate(results)
        write(RUN/"expert_eval_check.json",dict(summary=stats,cases=results))
        print(stats,flush=True)
        if stats['complete']!=48:
            raise RuntimeError('Reference path failed')
