"""Independent first-item handoff diagnostic. Never part of autonomous evaluation.

The first close event with bilateral sensor values >=1 N is in a 48 x 2 ms
block b. "pre" injects no actions after reaching observation b - 1. "post"
stops expert control at observation b + 1. Each arm runs 36 policy decisions.
The CLI --self-test replays expert labels only, with no policy, GL or CUDA.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import h5py
import numpy as np

from evaluate import DATA, RUN, ROOT, Fleet, PilotScene, schedule, sha256, write, serialize
from panda_actions import read_blocks, STEPS, SCHEMA
from pilot_scoring import first, consecutive
from show_layout import DRINK_SPECS, DRINK_INSET, DRINK_GEOM

HORIZON=36
WARMUP=3
CUTS={"pre":-1,"post":1}
SETS=("train8","test")


def timing(row,branch):
    """Get intervention time and pre-intervention reference actions and states only."""
    with h5py.File(DATA/row['rel_path']/'trajectory.h5') as f:
        if f.attrs['episode_id']!=row["plan_id"] or f.attrs['seed']!=row['seed']:
            raise ValueError("Wrong layout")
        a=f["audit"]
        j=first(a["phase_label"][:]==b"close")
        if j is None or a["phase_item_index"][j]!=1:
            raise ValueError("Missing first close window")
        lo,hi=a["phase_tick_8ms"][j:j+2]*4
        k=first(np.min(a["pad_N_2ms"][lo:hi],axis=1)>=1.)
        if k is None:
            raise ValueError("Missing first bilateral pressure")
        event=int(lo)+k
        cut=event//STEPS+CUTS[branch]
        actions,valid=read_blocks(f)
        if cut<WARMUP or cut+HORIZON>len(actions) or np.any(valid[:cut+HORIZON]!=STEPS):
            raise ValueError("Insufficient recorded blocks")
        states=np.column_stack([f[p][:cut+1] for p in ("observation/robot_state/joint_positions",
                               "observation/robot_state/gripper_position",
                               "observation/tactile/fingertip_pressure")])
        return dict(event=event,cut=cut,pre=actions[:cut].copy(),states=states)


def phase_metrics(t,row,subset,branch,ref,oracle=False):
    """Score only the 36 blocks after switch. Read additional reference labels offline."""
    pid=row["plan_id"]
    i=row["order"][0]
    name,cn,*_=DRINK_SPECS[i]
    switch=ref["cut"]
    end=switch+HORIZON
    start=STEPS*switch
    stop=STEPS*end
    if len(t["act"])!=end:
        raise ValueError("Off-by-one in takeover clock")
    with h5py.File(DATA/row['rel_path']/'trajectory.h5') as h:
        if not np.array_equal(t["q"][:switch+1],h["audit/qpos"][:switch+1]):
            raise ValueError(f"Expert prefix disagrees with physical state for {pid}")
        if not np.array_equal(t["pad_2ms"][:start],h["audit/pad_N_2ms"][:start].astype("f4")):
            raise ValueError(f"Expert prefix disagrees with tactile for {pid}")
        expected=read_blocks(h)[0][switch:switch+HORIZON]
        if oracle:
            np.testing.assert_array_equal(t["q"],h["audit/qpos"][:end+1])
            np.testing.assert_array_equal(t["pad_2ms"],h["audit/pad_N_2ms"][:stop].astype('f4'))
    np.testing.assert_array_equal(t["act"][:switch],ref["pre"])
    cmd=t["act"][switch:end]
    err=np.abs(cmd.astype("f8")-expected.astype("f8"))
    touch=(t["touch_bits_2ms"] & (1<<i))!=0
    dual2=np.all(touch & (t["pad_2ms"]>=1.),axis=1)
    first_event=first(dual2[start:stop])
    # Relative observation zero is at the switch. Its pressure is the previous
    # block's final sensor sample. Do not count it as a policy-induced contact.
    dual=dual2[start-1:stop:STEPS]
    if len(dual)!=HORIZON+1:
        raise ValueError("Incorrect contact sample count")
    if branch=="post":
        onset=0
    else:
        onset=1+first_event//STEPS if first_event is not None else None
    eligible=onset is not None and bool(dual[onset]) and onset<HORIZON
    held_next=bool(dual[onset+1]) if eligible else None
    # Additional unconditional proxy does not discard contacts missed at observation.
    observed=first(dual)
    next_from_observed=bool(dual[observed+1]) if observed is not None and observed<HORIZON else None
    com=t['com']
    z=com[switch:end+1,i,2]-com[0,i,2]
    rise=dual & (z>=.100)
    rise[0]=False
    lifted=first(rise)
    held3=first(consecutive(rise,3))
    fall=bool(np.any(z[lifted:]<.055)) if lifted is not None else False
    xyz=t["tcp"][switch:end+1]
    positions=t["pos"][:,i]
    axis=t["rot"][:,i][:,[2,5,8]]
    shift=next(obj.get('cap_shift_mm',0) for obj in row['items'] if obj['name']==name)
    grasp=positions+(DRINK_GEOM[name][1]-DRINK_INSET[name]+shift*.001)*axis
    xy_move=np.linalg.norm(xyz[:,:2]-xyz[0,:2],axis=1)*1000
    xy_rel=xyz[:,:2]-grasp[switch:end+1,:2]
    rel_motion=np.linalg.norm(xy_rel[1]-xy_rel[0])*1000
    axis_z=axis[switch:end+1,2]
    return dict(set=subset,branch=branch,plan_id=pid,seed=row['seed'],sku=i,name=cn,
                initial_lying=i in row["lying_indices"],oracle_check=oracle,steps=HORIZON,
                first_contact_ref_2ms=ref["event"],anchor_block=ref["event"]//STEPS,
                switch=switch,pre_steps=switch,dual_at_switch=bool(dual[0]),
                dual_any=first_event is not None,dual_after1=bool(dual[1]),
                first_model_dual_ms=None if first_event is None else (first_event+1)*2,
                dual_ms=int(dual2[start:stop].sum()*2),eligible_held_next=eligible,
                held_next=held_next,next_from_observed=next_from_observed,
                lift=lifted is not None,lift_block=lifted,held3=held3 is not None,
                held3_block=held3,held_end=bool(rise[-3:].all()),dropped=fall,
                held_upright_end=bool(np.all(rise[-3:] & (axis_z[-3:]>.95))),
                rise_peak_mm=round(float(z[1:].max()*1000),4),
                rise_end_mm=round(float(z[-1]*1000),4),
                tcp_xy_switch_mm=round(float(np.linalg.norm(xy_rel[0])*1000),4),
                tcp_xy_after1_mm=round(float(np.linalg.norm(xy_rel[1])*1000),4),
                tcp_dxy1_mm=round(float(xy_move[1]),4),tcp_dxy3_mm=round(float(xy_move[3]),4),
                tcp_rel_dxy1_mm=round(float(rel_motion),4),
                command_mae_deg_1=round(float(np.rad2deg(err[0,:,:7].mean())),7),
                command_mae_g_1=round(float(err[0,:,7].mean()),7),
                force_switch=t["force"][switch].tolist(),force_after1=t["force"][switch+1].tolist(),
                pressure_peak_N=float(t["pad_2ms"][start:stop].max()))


def summary(rows):
    table={}
    for subset in SETS:
        table[subset]={}
        for branch in CUTS:
            group=[r for r in rows if r["set"]==subset and r["branch"]==branch]
            if not group:
                continue
            vals=dict(cases=len(group))
            for key in ('initial_lying','dual_at_switch','dual_any','dual_after1','lift','held3',
                        'held_end','held_upright_end','dropped'):
                vals[key]=sum(r[key] for r in group)
            for key in ('held_next','next_from_observed'):
                vals[key]=sum(r[key] is True for r in group)
                vals[key+"_total"]=sum(r[key] is not None for r in group)
            for key in ('rise_peak_mm','rise_end_mm','tcp_xy_switch_mm','tcp_xy_after1_mm',
                        'tcp_dxy1_mm','tcp_dxy3_mm','tcp_rel_dxy1_mm',
                        'command_mae_deg_1','command_mae_g_1'):
                x=np.asarray([r[key] for r in group])
                vals[key+'_p50']=float(np.median(x))
                vals[key+'_p95']=float(np.percentile(x,95))
            table[subset][branch]=vals
    return table


def oracle(job):
    subset,row,branch=job
    e=PilotScene(render=False)
    ref=timing(row,branch)
    n=ref["cut"]+HORIZON
    e.reset(row,n)
    with h5py.File(DATA/row["rel_path"]/"trajectory.h5") as f:
        labels=read_blocks(f)[0]
    for idx,act in enumerate(labels[:n]):
        if ref["cut"]-WARMUP<=idx<=ref["cut"]:
            np.testing.assert_array_equal(e.prev,labels[idx-1,-1])
            q=e.d.qpos
            state=np.r_[q[:7],np.clip(q[7:9].sum()/.08,0,1),e.d.sensordata[e.pressure]].astype('f4')
            np.testing.assert_array_equal(state,ref["states"][idx])
        e.advance(act)
    stats=phase_metrics(e.t,row,subset,branch,ref,oracle=True)
    e.close()
    return stats


def self_test():
    jobs=[(s,r,branch) for s,rows in schedule(SETS,8) for r in rows for branch in CUTS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(oracle,jobs))
    if len(rows)!=32 or not all(r['lift'] and r['held3'] and r['held_end'] for r in rows):
        raise ValueError("Expert takeover test failed")
    data=dict(mode="expert_only",summary=summary(rows),cases=rows)
    write(RUN/'handover_selftest.json',data)
    for subset,groups in data["summary"].items():
        for branch,r in groups.items():
            print(subset,branch,"cases",r['cases'],"held_next",r['held_next'],r['held_next_total'],
                  "lift",r['lift'],"held_end",r['held_end'],"tcp_dxy1_mm_p50",r['tcp_dxy1_mm_p50'])


def handoff(fleet,policy,rows,subset,branch,out):
    refs=[timing(row,branch) for row in rows]
    if len(refs)!=8:
        raise ValueError("Expected eight scenes per handoff batch")
    paths=[out/subset/branch/f"ep_{r['plan_id']:05d}.npz" for r in rows]
    paths[0].parent.mkdir(parents=True,exist_ok=True)
    idx=np.zeros(8,dtype=int)
    for i,row in enumerate(rows):
        fleet.pipes[i].send(dict(row=row,limit=refs[i]["cut"]+HORIZON))
    for i in range(8):
        fleet.state[i],fleet.prev[i]=fleet.receive(i)

    def play(selected,actions=None,final=False):
        for i in selected:
            act=refs[i]['pre'][idx[i]] if actions is None else actions[i]
            fleet.pipes[i].send(act)
        for i in selected:
            obs=fleet.receive(i)
            idx[i]+=1
            if final:
                if obs is not None:
                    raise ValueError("Wrong handoff endpoint")
                continue
            fleet.state[i],fleet.prev[i]=obs
            if actions is None:
                np.testing.assert_array_equal(fleet.state[i],refs[i]["states"][idx[i]])
                np.testing.assert_array_equal(fleet.prev[i],refs[i]["pre"][idx[i]-1,-1])

    # Independent lengths before the switch. Synchronize only the final three
    # historical observations and the pure-policy period for batched inference.
    remaining=np.asarray([r["cut"]-WARMUP for r in refs])
    while np.any(idx<remaining):
        play(np.flatnonzero(idx<remaining))
    for tick in range(-WARMUP,HORIZON):
        expected=np.array([ref["cut"]+tick for ref in refs])
        np.testing.assert_array_equal(idx,expected)
        model_action=policy.predict(fleet.rgb,fleet.state,fleet.prev,np.full(8,tick==-WARMUP,bool))
        # Warmup outputs are discarded, even the last block immediately before takeover.
        play(range(8),model_action if tick>=0 else None,final=tick==HORIZON-1)
    for i,path in enumerate(paths):
        fleet.pipes[i].send((subset,path))
    results=[]
    for i,path in enumerate(paths):
        raw=fleet.receive(i)
        if raw["plan_id"]!=rows[i]["plan_id"]:
            raise ValueError("Unexpected handoff identity")
        with np.load(path) as trace:
            stats=phase_metrics(trace,rows[i],subset,branch,refs[i])
        stats["trace"]=str(path.relative_to(out))
        results.append(stats)
    return results


def run(args):
    from policy import PilotInference, HISTORY
    if HISTORY!=WARMUP+1:
        raise ValueError("Policy history changed")
    group=f"train{args.episodes}"
    ckpt=args.ckpt or ROOT/"05_检查点"/RUN.name/group/"best.pt"
    out=args.out or RUN/f"handover{args.episodes}"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    if (out/"cases.jsonl").exists() or (out/"config.json").exists():
        raise FileExistsError(f"Expected unused output path, received {out}")
    out.mkdir(parents=True,exist_ok=True)
    batches=list(schedule(SETS,8))
    config=dict(mode="expert_prefix_then_policy",group=group,history=HISTORY,ckpt=str(ckpt),
                sha256=sha256(ckpt),schema=SCHEMA,steps=HORIZON,branches=CUTS,batch_size=8,
                cases={s:[row['plan_id'] for row in rows] for s,rows in batches})
    write(out/"config.json",config)
    records=[]
    start=time.monotonic()
    with Fleet(8) as fleet:
        policy=PilotInference(ckpt)
        if policy.config["group"]!=group:
            raise ValueError("Wrong checkpoint")
        for subset,rows in batches:
            for branch in CUTS:
                batch=handoff(fleet,policy,rows,subset,branch,out)
                records.extend(batch)
                with (out/"cases.jsonl").open("a") as f:
                    f.writelines(serialize(r)+"\n" for r in batch)
                write(out/"summary.json",summary(records))
                print(f"{len(records)}/32 cases  {subset} {branch}  {time.monotonic()-start:.1f}s",
                      serialize(summary(batch)[subset][branch]),flush=True)
    if len(records)!=32:
        raise ValueError("Incomplete handoff results")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    choice=ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--self-test",action="store_true")
    choice.add_argument("--episodes",type=int,choices=[8,32])
    ap.add_argument("--ckpt",type=Path)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__=="__main__":
    main()
