"""Closed-loop evaluation of the paired-frame Panda FM pilot in MuJoCo.

Run from the project root, e.g. python3 -B 02_训练与评估/panda_fm_pilot/evaluate.py
  --ckpt 05_检查点/FM小样本_20261230/train8/best.pt --sets train8 val
  --out 04_训练结果/FM小样本_20261230/eval8

A worker owns each simulator, rendering context and trace. During the entire
rollout the model sees only current RGB, measured q/gap/pressure, the previous
command and a reset bit. The model never sees layout, goals, timing or scores.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.update(PANDA_DRINK_MODEL="v2",MUJOCO_GL="egl")
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SIM=ROOT/"01_仿真与数采/franka_emika_panda"
sys.path[:0]=[str(HERE),str(HERE.parent),str(SIM),str(SIM/"ik_expert_v2")]
import numpy as np
from pilot_scene import PilotScene
from pilot_scoring import aggregate
from panda_actions import SCHEMA,STEPS

RUN=ROOT/"04_训练结果/FM小样本_20261230"
DATA=ROOT/"03_数据集/panda_ik_v2_A_1440"
SHAPE=(2,256,256,3)


def serialize(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False)


def write(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(serialize(value)+"\n")
    tmp.replace(path)


def endpoint(row):
    return math.ceil(1.3*(row["num_frames"]-1))+30


def worker(pipe,raw,index):
    env=None
    try:
        env=PilotScene()
        img=np.frombuffer(raw,dtype="u1").reshape(-1,*SHAPE)[index]
        pipe.send("ready")
        while True:
            job=pipe.recv()
            if job is None:
                break
            if isinstance(job,dict):
                env.reset(job["row"],job["limit"])
                state,prev=env.observe(img)
                hashes=[hashlib.sha256(c).hexdigest() for c in img]
                start_q=hashlib.sha256(env.d.qpos).hexdigest()
                pipe.send((state,prev))
            elif isinstance(job,tuple):
                subset,path=job
                stats=env.finish(subset,path)
                stats.update(initial_rgb_sha256=hashes,initial_q_sha256=start_q)
                pipe.send(stats)
            else:
                env.advance(job)
                pipe.send(env.observe(img) if env.frame<env.limit else None)
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        if env is not None:
            env.close()
        pipe.close()


class Fleet:
    def __init__(self,batch):
        ctx=mp.get_context("spawn")
        raw=ctx.RawArray("B",int(np.prod(SHAPE))*batch)
        self.rgb=np.frombuffer(raw,dtype="u1").reshape(batch,*SHAPE)
        self.state=np.zeros((batch,10),"f4")
        self.prev=np.zeros((batch,8),"f4")
        self.pipes=[]
        self.procs=[]
        for i in range(batch):
            parent,child=ctx.Pipe()
            proc=ctx.Process(target=worker,args=(child,raw,i),daemon=True)
            proc.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(proc)

    def receive(self,i):
        result=self.pipes[i].recv()
        if isinstance(result,str) and result!="ready":
            raise RuntimeError(f"Scene worker {i} failed:\n"+result)
        return result

    def __enter__(self):
        try:
            for i in range(len(self.procs)):
                if self.receive(i)!="ready":
                    raise RuntimeError(f"Scene worker {i} initialization failed")
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self,*exc):
        for p in self.pipes:
            try:
                p.send(None)
            except (OSError,EOFError):
                pass
            p.close()
        for proc in self.procs:
            proc.join(timeout=3)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2)


def schedule(sets,batch):
    split=json.loads((RUN/"split.json").read_text())
    manifest={r["plan_id"]:r for r in map(json.loads,(DATA/"manifest.jsonl").read_text().splitlines())}
    if (len(split["train8"])!=8 or len(split["train32"])!=32 or len(split["val"])!=8
            or split["train32"][:8]!=split["train8"] or len(set(split["train32"]+split["val"]))!=40):
        raise ValueError("Invalid pilot split")
    if len(set(sets))!=len(sets) or {"train8","train32"}<=set(sets):
        raise ValueError("Use one training set and/or val per run")
    if 'test' in sets:
        from make_test_split import combination
        test=json.loads((RUN/'test.json').read_text())
        used=split['train32']+split['val']
        combos8={combination(manifest[k]) for k in split['train8']}
        occupied={combination(manifest[k]) for k in used}
        if (len(test['test'])!=8 or len(set(test['test']+used))!=48 or
                len({manifest[i]['seed'] for i in test['test']+used})!=48 or
                [manifest[i]['seed'] for i in test['test']]!=test['seeds'] or
                [i for i in test['test'] if combination(manifest[i]) in combos8]!=test['seen'] or
                [i for i in test['test'] if combination(manifest[i]) not in occupied]!=test['unseen'] or
                len(test['seen'])!=4 or len(test['unseen'])!=4):
            raise ValueError("Test layout leakage or changed split")
        split["test"]=test['test']
        for i in test['test']:
            manifest[i]['combination_seen']=i in test['seen']
    for subset in sets:
        rows=sorted([manifest[i] for i in split[subset]],key=endpoint,reverse=True)
        for i in range(0,len(rows),batch):
            yield subset,rows[i:i+batch]


def assign(batches,batch,dynamic):
    """Greedy descending scheduling. Wave size stays fixed throughout inference."""
    if not dynamic:
        return [[[(s,r)] for r in rows] for s,rows in batches]
    slots=[[] for _ in range(batch)]
    loads=[0]*batch
    cases=[(s,r) for s,rows in batches for r in rows]
    for s,r in sorted(cases,key=lambda a:endpoint(a[1]),reverse=True):
        j=min(range(batch),key=loads.__getitem__)
        slots[j].append((s,r))
        loads[j]+=endpoint(r)
    return [slots]


def rollout(fleet,model,wave,out,times,done_callback,progress_callback):
    """History resets independently on first observation in each slot."""
    batch=len(fleet.state)
    limit=max(sum(endpoint(r) for _,r in lane) for lane in wave)
    offset=[0]*batch
    next_case=[0]*batch
    live={}
    for step in range(limit):
        clear=np.full(batch,step==0,bool)
        new=[]
        for i,lane in enumerate(wave):
            if i not in live and next_case[i]<len(lane):
                subset,row=lane[next_case[i]]
                next_case[i]+=1
                clear[i]=True
                new.append(i)
                offset[i]=step
                live[i]=(subset,row)
                fleet.pipes[i].send(dict(row=row,limit=endpoint(row)))
        for i in new:
            fleet.state[i],fleet.prev[i]=fleet.receive(i)
        # Never dispatch commands to inactive slots. Use finite inputs even for
        # initially empty slots; their outputs have no effect on any simulator.
        if step==0:
            first=min(live)
            for i in range(batch):
                if i not in live:
                    fleet.rgb[i],fleet.state[i],fleet.prev[i]=fleet.rgb[first],fleet.state[first],fleet.prev[first]
        tick=time.monotonic()
        actions=model.predict(fleet.rgb,fleet.state,fleet.prev,clear)
        times.append(1000*(time.monotonic()-tick))
        if actions.shape!=(batch,STEPS,8) or actions.dtype!=np.float32:
            raise ValueError("Mismatched prediction protocol")
        for i in live:
            fleet.pipes[i].send(actions[i])
        finished=[]
        active=len(live)
        current=sorted({s for s,_ in live.values()})
        for i,(subset,row) in live.items():
            obs=fleet.receive(i)
            if obs is None:
                if step+1-offset[i]!=endpoint(row):
                    raise RuntimeError("Wrong rollout length")
                path=out/subset/f"ep_{row['plan_id']:05d}.npz" if out is not None else None
                fleet.pipes[i].send((subset,path))
                finished.append(i)
            else:
                fleet.state[i],fleet.prev[i]=obs
        for i in finished:
            stats=fleet.receive(i)
            subset,row=live.pop(i)
            if (stats['plan_id']!=row['plan_id'] or stats['steps']!=endpoint(row)
                    or stats['set']!=subset):
                raise ValueError("Inconsistent case identity")
            stats.update(slot=i,slot_reset_at=offset[i])
            if subset=='test':
                stats['combination_seen']=row['combination_seen']
            done_callback(stats)
        progress_callback(active,current,step+1,limit,bool(finished))
    if live or any(next_case[i]!=len(lane) for i,lane in enumerate(wave)):
        raise RuntimeError("Unexpected slot termination")


def evaluate(args):
    if not args.ckpt.is_file():
        raise FileNotFoundError(args.ckpt)
    batches=list(schedule(args.sets,args.batch))
    waves=assign(batches,args.batch,args.dynamic_slots)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if any(p.exists() for p in (out/'cases.jsonl',out/'config.json')):
        raise FileExistsError(f"Choose a fresh evaluation directory, {out} already used")
    for s in args.sets:
        (out/s).mkdir(exist_ok=True)
    config=dict(checkpoint=str(args.ckpt.resolve()),ckpt_sha256=sha256(args.ckpt),
                schema=SCHEMA,sets=args.sets,batch=args.batch,dynamic_slots=args.dynamic_slots,
                manifest_sha256=sha256(DATA/"manifest.jsonl"),split_sha256=sha256(RUN/"split.json"),
                cases=[dict(set=s,plan_id=r['plan_id'],limit=endpoint(r)) for s,rows in batches for r in rows],
                waves=[[[r["plan_id"] for _,r in lane] for lane in wave] for wave in waves])
    if 'test' in args.sets:
        config["test_sha256"]=sha256(RUN/"test.json")
    write(out/"config.json",config)
    start=time.monotonic()
    cases=[]
    times=[]
    total=len(config['cases'])
    blocks_total=sum(i['limit'] for i in config['cases'])
    done=0

    def report(status="running",**extra):
        write(out/"progress.json",dict(status=status,done=len(cases),total=total,
              blocks_done=done,blocks_total=blocks_total,elapsed_s=round(time.monotonic()-start,3),**extra))

    def summary():
        d={}
        for s in args.sets:
            rows=[r for r in cases if r["set"]==s]
            if rows:
                d[s]=aggregate(rows)
                if s=="test":
                    for seen,key in [(True,"test_seen"),(False,"test_unseen")]:
                        subset=[r for r in rows if r["combination_seen"]==seen]
                        if subset:
                            d[key]=aggregate(subset)
        write(out/"summary.json",d)
        return d

    def finish(stats):
        with (out/"cases.jsonl").open("a",encoding="utf-8") as f:
            f.write(serialize(stats)+"\n")
        cases.append(stats)
        print(f"{len(cases)}/{total} {stats['set']} #{stats['plan_id']} "
              f"steps={stats['steps']} first_xy={stats['first_xy_mm']} "
              f"placed={stats['stable_slots']}/{stats['k_drinks']} {stats['reason']}",flush=True)

    def progress(n,current,step,limit,changed):
        nonlocal done
        done+=n
        if changed:
            summary()
        if changed or step%10==0 or step==1:
            report(current_set="+".join(current),batch_index=b+1,batch_step=step,batch_steps=limit)
        if step%100==0:
            print(f"step {step}/{limit}    {done}/{blocks_total} blocks   {time.monotonic()-start:.1f} s",flush=True)

    report()
    try:
        from policy import PilotInference
        with Fleet(args.batch) as fleet:
            model=PilotInference(args.ckpt)
            group=model.config['group']
            if any(s.startswith('train') and s!=group for s in args.sets):
                raise ValueError("Wrong checkpoint for training layouts")
            config.update(group=group,checkpoint_step=model.step)
            write(out/"config.json",config)
            for b,wave in enumerate(waves):
                print(f"wave {b+1}/{len(waves)}",config['waves'][b],flush=True)
                rollout(fleet,model,wave,out,times,finish,progress)
        if done!=blocks_total or len(cases)!=total:
            raise ValueError("Incomplete pilot evaluation")
        report("done",batches=len(times),batch_predict_ms_p50=float(np.median(times)),
               batch_predict_ms_p95=float(np.percentile(times,95)))
        print(serialize(summary()),flush=True)
    except BaseException as e:
        report("failed",error=str(e))
        raise


def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt",type=Path,required=True)
    ap.add_argument("--sets",nargs="+",choices=("train8","train32","val","test"),required=True)
    ap.add_argument("--dynamic-slots",action="store_true",
                    help="Pack complete scenes into reusable slots with an independent history reset")
    ap.add_argument("--batch",type=int,choices=range(1,9),default=8)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    evaluate(args)


if __name__=="__main__":
    main()
