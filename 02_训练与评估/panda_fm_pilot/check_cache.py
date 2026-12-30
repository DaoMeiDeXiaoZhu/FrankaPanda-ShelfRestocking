"""Check cached pilot labels against the source controls and RGB feature contract.

No training. Use --check-pairs on the GPU only for paired frame parity checks.
"""
from pathlib import Path
import os,sys,json,argparse,hashlib
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import h5py
from project_paths import DATA,RUNS,ENCODER_CKPT
from panda_actions import read_blocks,STEPS,SCHEMA
ROOT=DATA/'panda_ik_v2_A_1440'
DEST=RUNS/'FM小样本_20261230'
CACHE=DEST/'cache'

def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def code(r):
    return (tuple(sorted(r["combo_indices"])),tuple(sorted(r["lying_indices"])))

def check(rows,pid):
    r=rows[pid]
    f=ROOT/r["rel_path"]/"trajectory.h5"
    p=CACHE/f'{pid:05d}.npy'
    meta=CACHE/f'{pid:05d}.npz'
    n=r["num_frames"]
    assert r['success'] and r['plan_id']==pid and r['wrist_profile']=='A'
    z=np.load(p,mmap_mode='r')
    assert z.shape==(n,512,1408) and z.dtype==np.float16
    # Sample normalized mean / variance for the first, last and three intermediate frames.
    sel=np.linspace(0,n-1,num=5,dtype=int)
    sample=z[sel].astype(np.float32)
    means=sample.mean(-1)
    sd=sample.std(-1)
    assert np.isfinite(means).all() and np.max(np.abs(means))<.001 and np.max(np.abs(sd-1.))<.002
    with np.load(meta,allow_pickle=False) as m,h5py.File(f,'r') as h:
        assert m['plan_id']==pid and m['seed']==r['seed']
        a,v=read_blocks(h)
        assert str(m['action_schema'])==SCHEMA
        assert m['acts'].dtype==np.float32 and m['acts'].shape==(n-1,STEPS,8)
        assert np.array_equal(m['acts'],a[v==STEPS])
        raw=h['audit/ctrl_2ms'][:(n-1)*STEPS].reshape(-1,STEPS,8)
        sent=m['acts'].astype('f8')
        sent[:,:,7]*=255.
        assert np.array_equal(sent,raw)
        assert np.array_equal(m['states'][:,:7],h['observation/robot_state/joint_positions'][:])
        assert np.array_equal(m['states'][:,7],h['observation/robot_state/gripper_position'][:,0])
        assert np.array_equal(m['states'][:,8:],h['observation/tactile/fingertip_pressure'][:])
        assert np.array_equal(m['states'][1:,8:],h['audit/pad_N_2ms'][STEPS-1::STEPS].astype('f4'))
        assert np.array_equal(m['phase'],h['audit/phase'][1:].astype('U'))
        assert np.array_equal(m['target'],h['audit/target'][1:])
        focus=m["contact"]
        dual=m["dual_blocks"]
        assert len(dual)==r['k_drinks'] and np.all(focus[dual]) and np.all(focus[dual+1])
        assert m['target'][dual].tolist()==r['order'] and focus[m['phase']=='lock'].all()
        return dict(plan_id=pid,seed=r['seed'],k=r["k_drinks"],frames=n,blocks=n-1,
                    focus=int(focus.sum()),dual_count=len(dual),dual_seen=int((m['states'][dual+1,8:].min(1)>=1.).sum()),
                    meta_sha256=fingerprint(meta),bytes=p.stat().st_size,vis_norm_max_abs_mean=float(np.abs(means).max()),
                    vis_norm_max_std_change=float(np.abs(sd-1).max()))

def parity(rows,split):
    import torch
    from data import read
    from vision import load_encoder,encode_pair
    net=load_encoder(ENCODER_CKPT)
    scores=[]
    for pid in [split['train8'][0],split['train8'][-1],split['val'][1]]:
        meta,rgb=read(rows[pid])
        z=np.load(CACHE/f'{pid:05d}.npy',mmap_mode='r')
        for t in (0,1,15,16,int(meta['dual_blocks'][0]+1),len(rgb)-1):
            now=torch.from_numpy(rgb[t:t+1]).cuda()
            prev=torch.from_numpy(rgb[t-1:t]).cuda() if t else now
            with torch.inference_mode():
                cached=z[t].astype(np.float32)
                online=encode_pair(net,now,prev).float().cpu().numpy()[0]
            diff=np.abs(cached-online)
            cos=float(np.sum(cached*online,dtype='f8') / np.sqrt(np.sum(cached**2,dtype='f8')*np.sum(online**2,dtype='f8')))
            print('cache vs batch=1',pid,t,cos,float(diff.mean()),float(diff.max()),flush=True)
            scores.append(dict(plan_id=pid,frame=t,cos=cos,mae=float(diff.mean()),max_error=float(diff.max())))
    return scores

def main(args):
    split=json.loads((DEST/'split.json').read_text())
    rows={r['plan_id']:r for r in map(json.loads,(ROOT/'manifest.jsonl').read_text().splitlines())}
    assert split['train32'][:8]==split['train8']
    assert list(map(len,[split['train8'],split['train32'],split['val']]))==[8,32,8]
    small=split['train8']+split['val']
    allids=split['train32']+split['val']
    assert len(set(allids))==len(set(rows[i]['seed'] for i in allids))==40
    overlap=lambda train:[i for i in split['val'] if code(rows[i]) in {code(rows[j]) for j in split[train]}]
    assert overlap('train8')==overlap('train32') and len(overlap('train8'))==4
    seen=overlap('train8')
    records={i:check(rows,i) for i in (small if args.small else allids)}
    summary={}
    for k,v in split.items():
        if args.small and k=='train32':
            continue
        types=Counter((sku,int(sku in rows[i]['lying_indices'])) for i in v for sku in rows[i]['combo_indices'])
        summary[k]=dict(count=len(v),k_counts=dict(Counter(rows[i]['k_drinks'] for i in v)),
                        upright=[types[s,0] for s in range(6)],fallen=[types[s,1] for s in range(6)],
                        **{nm:sum(records[i][nm] for i in v) for nm in ('frames','blocks','focus','dual_count','dual_seen','bytes')})
    out=dict(summary=summary,val_seen_combo=seen,val_unseen_combo=[i for i in split['val'] if i not in seen],
             source_manifest_sha256=fingerprint(ROOT/'manifest.jsonl'),split_sha256=fingerprint(DEST/'split.json'),
             visual=dict(temporal_input='previous,current; first repeats current',view_order=['global_cam','wrist_cam'],
                         format='fp16 [frames,512,1408]',encoder=Path(ENCODER_CKPT).name,autocast="bfloat16",tf32=False),
             episodes=records)
    if args.check_pairs:
        out["online_parity"]=parity(rows,split)
        print('minimum cosine',min(s['cos'] for s in out["online_parity"]))
    print(summary)
    name='cache_check8' if args.small else 'cache_check'
    if args.check_pairs:
        name+='_parity'
    (DEST/(name+'.json')).write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    if args.check_pairs:
        assert min(s['cos'] for s in out["online_parity"])>.995, 'Check BF16 batch dependence before deployment'
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--small',action='store_true')
    p.add_argument('--check-pairs',action='store_true')
    main(p.parse_args())
