"""Summarize closed-loop Panda pilot trajectories relative to the same layout's expert."""
from pathlib import Path
import sys,json,csv,math,hashlib
import numpy as np
import h5py
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from panda_contact_v2.kinematics import tcp_xyz
from project_paths import DATA,RUNS,WEIGHTS
from panda_actions import read_blocks,STEPS

ROOT=RUNS/'FM小样本_20261230'
SOURCE=DATA/'panda_ik_v2_A_1440'
def read(path):return json.loads(path.read_text())
def lines(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def first(mask):
    idx=np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None
def p50(a):
    ok=[v for v in a if v is not None]
    return round(float(np.median(ok)),4) if ok else None
def path_gap_mm(point,reference_path):
    """Distance to a piecewise-linear TCP approach, allowing arbitrary retiming."""
    start=reference_path[:-1]
    delta=np.diff(reference_path,axis=0)
    w=np.sum((point-start)*delta,axis=1)/np.maximum(np.sum(delta*delta,axis=1),1e-24)
    closest=start+np.clip(w,0.,1.)[:,None]*delta
    return float(np.linalg.norm(closest-point,axis=1).min()*1000)
def reference(pid,manifest):
    with h5py.File(SOURCE/manifest[pid]['rel_path']/'trajectory.h5','r') as f:
        phase=f['audit/phase_label'][:].astype('U')
        ticks=f['audit/phase_tick_8ms'][:]*4
        j=first(phase=='close')
        begin=int(ticks[j])
        finish=int(ticks[j+1])
        pad=f['audit/pad_N_2ms'][begin:finish]
        dual=begin+first(np.min(pad,1)>=1.)
        # Sample the expert's measured arm poses on identical observation boundaries.
        q=f['audit/qpos'][:,:7]
        cmd,v=read_blocks(f)
        tcp=tcp_xyz(torch.from_numpy(q)).numpy()
        return dict(q=q,tcp=tcp,cmd=cmd[v==STEPS],dual=dual//48+1,close=(begin+47)//48,
                    lift=(finish+47)//48)

def diagnose(num,rec,ref):
    base=ROOT/f'eval{num}'
    subset,pid=rec['set'],rec['plan_id']
    with np.load(base/subset/f'ep_{pid:05d}.npz') as f:
        tcp,q,ctrl,act=f['tcp'],f['q'],f['ctrl'],f['act']
        assert int(f['plan_id'])==pid and len(q)==len(act)+1==rec['steps']+1
        assert act.shape==(rec['steps'],48,8) and np.isfinite(act).all()
        assert np.array_equal(ctrl[1:,:7],act[:,-1,:7])
        assert np.allclose(ctrl[1:,7],np.clip(act[:,-1,7].astype('f8'),0,1)*255,rtol=0,atol=1e-6)
        assert np.array_equal(q[0,:7],ref['q'][0])
        assert np.max(np.abs(tcp_xyz(torch.from_numpy(q[:,:7])).numpy()-tcp))<.00001
        assert np.array_equal(f['qpos_2ms'][47::48],q[1:].astype('f4'))
    t=ref['dual']
    # Divergence from the reference is time-aligned. A speed difference also contributes.
    d=1000*(tcp[:t+1]-ref['tcp'][:t+1])
    xy=np.linalg.norm(d[:,:2],axis=1)
    xyz=np.linalg.norm(d,axis=1)
    arm=(act[:t,:,:7]-ref['cmd'][:t,:,:7])
    gap={f'path{k}':path_gap_mm(tcp[k],ref['tcp'][:t+1]) for k in (1,5,10)}
    assert all(gap[f'path{k}']<=xyz[k]+1e-6 for k in (1,5,10))
    rise=rec['items'][0]['peak_rise_mm']
    full=rec['complete']
    result=dict(n=num,subset=subset,id=pid,k=rec['k_drinks'],first=rec['first_name'],fallen=int(rec['first_lying']),
                steps=rec['steps'],at_low_xy=rec['first_xy_mm'],closest_3d=rec['first_nearest_mm'],
                touched=rec['items'][0]['first_touch_2ms'] is not None,
                dual=rec['first_dual'],held=rec['first_held_next'],lift=rec['first_lift'],placed=rec['first_placed'],
                slots=rec['stable_slots'],ordered=rec['ordered'],home=rec['returned_home'],strict=full,reason=rec['reason'],
                first_wrong=rec['wrong_first_dual'],peak_rise_mm=rise,ref_contact_step=t,
                t1=float(xyz[1]),t5=float(xyz[5]),t10=float(xyz[10]),tcontact=float(xyz[t]),
                tcontact_xy=float(xy[t]),tcontact_z=float(d[t,2]),first10mm=first(xyz>10.),
                start_mae_deg=float(np.mean(np.abs(arm[0]))*180/np.pi),
                first5_mae_deg=float(np.mean(np.abs(arm[:5]))*180/np.pi),
                max_reach_mm=float(1000*np.linalg.norm(tcp-tcp[0],axis=1).max()),
                min_open=float(ctrl[:,7].min()/255.),ref_grip=float(ref['cmd'][t-1,-1,7]),grip=float(ctrl[t,7]/255),
                start_closed=bool((ctrl[:,7]/255.<.9).any()),start_moving=bool(xyz[t]<np.linalg.norm(ref['tcp'][t]-ref['tcp'][0])*1000*.95))
    result.update(gap)
    return result

def group(rows):
    n=len(rows)
    s=dict(cases=n)
    for k in ['k','touched','dual','held','lift','placed','slots','ordered','home','strict','first_wrong','start_closed','start_moving']:
        s[k]=sum(int(row[k]) for row in rows if row[k] is not None)
    s["held_total"]=sum(row['held'] is not None for row in rows)
    s["at_low_n"]=sum(row['at_low_xy'] is not None for row in rows)
    for k in ['at_low_xy','closest_3d','t1','t5','t10','tcontact','tcontact_xy','tcontact_z','start_mae_deg',
              'first5_mae_deg','max_reach_mm','first10mm','min_open','ref_grip','grip','path1','path5','path10']:
        s[k+'_p50']=p50([row[k] for row in rows])
    s['first10mm_n']=sum(row['first10mm'] is not None for row in rows)
    return s
def main():
    split=read(ROOT/'split.json')
    test=read(ROOT/'test.json')
    manifest={r['plan_id']:r for r in lines(SOURCE/'manifest.jsonl')}
    totals={}
    records=[]
    reference_set={}
    for n in [8,32]:
        base=ROOT/f'eval{n}'
        if not (base/'cases.jsonl').exists():continue
        config=read(base/'config.json')
        progress=read(base/'progress.json')
        checkpoint=WEIGHTS/ROOT.name/f'train{n}'/'best.pt'
        assert config['ckpt_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        cases=lines(base/'cases.jsonl')
        if progress['status']=='done':
            assert progress['blocks_done']==progress['blocks_total']
            assert len(cases)==len(set(c['plan_id'] for c in cases))==n+16
            assert all(c['steps']==math.ceil(1.3*(manifest[c['plan_id']]['num_frames']-1))+30 for c in cases)
        details=[]
        for r in cases:
            pid=r['plan_id']
            if pid not in reference_set:
                reference_set[pid]=reference(pid,manifest)
            assert pid in (split|test)[r['set']]
            details.append(diagnose(n,r,reference_set[pid]))
        records.extend(details)
        totals[str(n)]={}
        for s,ids in [('train',split[f'train{n}']),('train_common',split['train8']),('val',split['val']),
                    ('test',test['test']),('seen',test['seen']),('unseen',test['unseen'])]:
            part=[r for r in details if r['id'] in ids]
            if part:
                totals[str(n)][s]=group(part)
                d=totals[str(n)][s]
                print(n,s,*[d[k] for k in ['cases','strict','dual','lift','placed','at_low_n','at_low_xy_p50','closest_3d_p50','t5_p50','tcontact_p50','max_reach_mm_p50']])
    if not records: return
    (ROOT/'closed_loop_analysis.json').write_text(json.dumps(totals,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    with (ROOT/'逐场自主评测.csv').open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(records[0])
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(records)
if __name__=='__main__':main()
