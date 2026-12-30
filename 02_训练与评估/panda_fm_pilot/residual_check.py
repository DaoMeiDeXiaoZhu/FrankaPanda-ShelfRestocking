"""CPU-only MuJoCo replay of the exact normalized expert residuals. No training.

direct: absolute FP32 labels unchanged.
recorded: encode and decode with recorded previous command (isolated rounding).
feedback: record-relative encoded target, restored using live sent command.
rebased: encode and decode with live previous command (fresh reference).
"""
import argparse, os, sys, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES="",MUJOCO_GL="disable",PANDA_DRINK_MODEL="v2")
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
HERE=Path(__file__).resolve().parent
SIM=HERE.parents[1]/'01_仿真与数采/franka_emika_panda'
sys.path[:0]=[str(HERE),str(HERE.parent),str(SIM),str(SIM/'ik_expert_v2')]
import h5py
import numpy as np
import torch
from pilot_scene import PilotScene
from pilot_scoring import aggregate
from project_paths import DATA,RUNS
from panda_actions import STEPS,SCHEMA
from policy import normalized_actions,absolute_actions
torch.set_num_threads(1)
OUT=RUNS/'FM小样本_20261230'
ROOT=DATA/'panda_ik_v2_A_1440'
def labels(pid):
    with np.load(OUT/'cache'/f'{pid:05d}.npz') as m:
        assert int(m['plan_id'])==pid and str(m['action_schema'])==SCHEMA
        a=m['acts']
        prev=np.concatenate((np.r_[m['states'][0,:7],np.float32(1.)][None],a[:-1,-1]),axis=0)
        assert a.dtype==prev.dtype==np.float32
        return torch.from_numpy(a),torch.from_numpy(prev)
def training_scale(group,split,source):
    a,p=map(torch.cat,zip(*(labels(pid) for pid in split[group])))
    scale=(a-p[:,None]).square().mean((0,1)).sqrt().clamp_min(.006)
    scale[7].clamp_min_(.035)
    cfg_path=OUT/group/'config.json'
    cpu=scale.tolist()
    src='cpu'
    if cfg_path.exists() and source!='cpu':
        cfg=json.loads(cfg_path.read_text())
        assert cfg["ids"]==split[group] and cfg["val"]==split["val"]
        exact=torch.tensor(cfg["scale"],dtype=torch.float32)
        torch.testing.assert_close(exact,scale,rtol=2e-5,atol=1.e-8)
        scale=exact
        src='config'
    elif source=='config':
        raise FileNotFoundError(cfg_path)
    return dict(source=src,scale=scale.tolist(),cpu_scale=cpu)
def init():
    global scene
    scene=PilotScene(render=False)
def play(row,actions,prev,scale,mode,q,pad):
    scene.reset(row,len(actions))
    np.testing.assert_array_equal(scene.prev,prev[0].numpy())
    if mode!='direct':
        target=normalized_actions(actions,prev,scale)
        ideal=absolute_actions(target,prev,scale)
    a=actions.numpy()
    for i,block in enumerate(a):
        if mode=='direct':
            sent=block
        elif mode=='recorded':
            sent=ideal[i].numpy()
        else:
            base=torch.from_numpy(scene.prev)[None]
            delta=target[i:i+1] if mode=='feedback' else normalized_actions(actions[i:i+1],base,scale)
            sent=absolute_actions(delta,base,scale)[0].numpy()
        scene.advance(sent)
    assert scene.step==len(actions)*STEPS
    cmd=scene.t['act']
    actual=cmd.copy()
    actual[:,:,7]=np.clip(actual[:,:,7],0.,1.)
    d=np.abs(actual.astype('f8')-a)
    qdiff=np.abs(scene.t['q']-q)
    pdiff=np.abs(scene.t['pad_2ms']-pad)
    metrics=dict(control_steps=scene.step,changes=int(np.count_nonzero(d.any(axis=2))),
                 q_max_rad=float(d[:,:,:7].max()),g_max_norm=float(d[:,:,7].max()),
                 g_out_of_bounds=int(np.count_nonzero(cmd[:,:,7]!=actual[:,:,7])),
                 qpos_max=float(qdiff.max()),arm_q_max_rad=float(qdiff[:,:7].max()),
                 pad_max_N=float(pdiff.max()))
    if mode=='direct':
        assert not np.any(qdiff) and not np.any(pdiff) and not np.any(d)
    v=scene.finish(mode,None)
    v.update(diff=metrics)
    return v
@torch.no_grad()
def case(job):
    r,settings,reference=job
    pid=r['plan_id']
    acts,prev=labels(pid)
    with h5py.File(ROOT/r['rel_path']/'trajectory.h5','r') as f:
        q=f['audit/qpos'][:]
        pad=f['audit/pad_N_2ms'][:len(acts)*STEPS].astype('f4')
    out={}
    if reference:
        out["direct"]=play(r,acts,prev,None,'direct',q,pad)
    for group,obj in settings.items():
        scale=torch.tensor(obj['scale'],dtype=torch.float32)
        out[group]={mode:play(r,acts,prev,scale,mode,q,pad)
                    for mode in ("recorded","feedback","rebased")}
    return pid,out
def summary(res):
    s=aggregate(res)
    s['failed_ids']=[r['plan_id'] for r in res if not r['complete']]
    s['maxima']={name:max(r['diff'][name] for r in res)
                 for name in ('q_max_rad','g_max_norm','qpos_max','arm_q_max_rad','pad_max_N')}
    s['totals']={name:sum(r['diff'][name] for r in res) for name in ('control_steps','changes','g_out_of_bounds')}
    return s
def main(args):
    split=json.loads((OUT/'split.json').read_text())
    rows={r['plan_id']:r for r in map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines())}
    assert split['train32'][:8]==split['train8'] and len(split['train8'])==len(split['val'])==8
    assert len(set(split['train32']+split['val']))==40
    settings={k:training_scale(k,split,args.source) for k in args.groups}
    jobs=[]
    for i in split["train32"]+split["val"]:
        sel={k:v for k,v in settings.items() if i in split[k] or i in split['val']}
        if sel:jobs.append((rows[i],sel,True))
    jobs.sort(key=lambda x:-x[0]['num_frames']*(1+3*len(x[1])))
    print('settings',settings,flush=True)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        cases=dict(pool.map(case,jobs))
    summaries={'direct':summary([case['direct'] for case in cases.values()])}
    for group in args.groups:
        summaries[group]={}
        for part in (group,'val'):
            subsets=summaries[group][part]={}
            for mode in ('recorded','feedback','rebased'):
                vals=[cases[i][group][mode] for i in split[part]]
                s=summary(vals)
                subsets[mode]=s
                print(group,part,mode,s['complete'],'/',s['cases'],'failed',s['failed_ids'],s['maxima'],s['totals'],flush=True)
    dest=OUT/('residual_check'+args.suffix+'.json')
    results=dict(scales=settings,summary=summaries,cases=cases,elapsed_s=round(time.monotonic()-start,2))
    tmp=dest.with_suffix('.part')
    tmp.write_text(json.dumps(results,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(dest)
    print(dest,results['elapsed_s'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--groups',nargs='+',choices=['train8','train32'],default=['train8','train32'])
    p.add_argument('--source',choices=['prefer_config','config','cpu'],default='prefer_config')
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--suffix',default='')
    main(p.parse_args())
