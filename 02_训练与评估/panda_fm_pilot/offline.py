"""Post-training diagnostics on the logged observations, separate from MuJoCo rollouts."""
import os,sys,json,math,hashlib,argparse
import numpy as np
import torch
from policy import Policy,OUT,SAVE,FORMAT,HISTORY,make_graph,checkpoint_schema,SCHEMA,tcp_xyz

def save(name,payload):
    (OUT/name).write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def inputs(idx):
    name=OUT/'cache'/f'{idx:05d}'
    with np.load(name.with_suffix('.npz')) as m:
        act=m['acts']
        s=m['states']
        prev=np.concatenate([np.r_[s[0,:7],np.float32(1)][None],act[:-1,-1]],axis=0).astype('f4')
        obs=np.column_stack([s[:-1],prev])
        h=obs[np.maximum(np.arange(len(act))[:,None]+np.arange(1-HISTORY,1),0)]
        return dict(history=h,truth=act,phase=m['phase'],focus=m['contact'],
                    events=m['dual_blocks'],vis=np.load(name.with_suffix('.npy'),mmap_mode='r')[:-1])

def summarize(values):
    group={}
    for field in ['q','g','xy','xy_end','g_end','ref_xy','ref_g','speed','speed_gt']:
        x=values[field]
        group[field+'_mean']=float(np.mean(x))
        group[field+'_p50']=float(np.median(x))
        group[field+'_p95']=float(np.percentile(x,95))
    group['n']=len(x)
    return group

def calc(predicted,truth,previous):
    b=previous[:,None,:]
    goal=tcp_xyz(truth[:,11::12,:7])
    hand=tcp_xyz(predicted[:,11::12,:7])
    base=tcp_xyz(b[:,:,:7])
    xy=1000*(goal-hand)[:,:,:2].norm(dim=-1)
    g=(truth[:,:,7]-predicted[:,:,7]).abs()
    return torch.stack([(truth[:,:,:7]-predicted[:,:,:7]).abs().mean((1,2)).rad2deg(),g.mean(1),
                        xy.mean(1),xy[:,-1],g[:,-1],1000*(goal-base)[:,:,:2].norm(dim=-1).mean(1),
                        (truth[:,:,7]-b[:,:,7]).abs().mean(1),
                        1000*(hand[:,-1]-base[:,0]).norm(dim=1),
                        1000*(goal[:,-1]-base[:,0]).norm(dim=1)],1)

def batch_query(data,replay,swap=None,starts=False):
    n=len(data['truth'])
    if starts:n=min(6,n)
    rows=[]
    for lo in range(0,n,32):
        idx=np.minimum(np.arange(lo,lo+32),n-1)
        if swap is None:
            v=torch.from_numpy(data['vis'][idx]).cuda()
        else:
            v=torch.from_numpy(swap['vis'][idx]).cuda()
        h=torch.from_numpy(data['history'][idx]).cuda()
        y=replay(v,h)
        rows.append(y[:n-lo].clone())
    pred=torch.cat(rows)
    truth=torch.from_numpy(data['truth'][:n]).cuda()
    prev=torch.from_numpy(data['history'][:n,-1,10:]).cuda()
    err=calc(pred,truth,prev).cpu().numpy()
    return dict(zip(('q','g','xy','xy_end','g_end','ref_xy','ref_g','speed','speed_gt'),err.T)),pred.cpu().numpy()

def collect(ids,replay,sub,dest):
    data=[inputs(idx) for idx in ids]
    accum={}
    records=[]
    for r,(pid,d) in enumerate(zip(ids,data)):
        err,pa=batch_query(d,replay)
        sw,alt=batch_query(d,replay,data[(r+1)%len(data)],True)
        phase=d["phase"]
        k=d["events"]
        masks={'all':slice(None),'grasp':d['focus'],'dual_block':k,'post_touch':k+1,
               'begin':np.arange(6),'first':np.arange(1)}
        masks.update({p:phase==p for p in np.unique(phase)})
        for name,indices in masks.items():
            accum.setdefault(name,[]).append({key:v[indices] for key,v in err.items()})
        accum.setdefault('camera_swap_6',[]).append(sw)
        np.savez_compressed(dest/f'{pid:05d}.npz',pred=pa,**err)
        records.append(dict(plan_id=pid,initial_target_mm=err['speed_gt'][:6].tolist(),
                            initial_prediction_mm=err['speed'][:6].tolist(),
                            initial_delta_q_mae_deg=float(np.rad2deg(abs(alt[:6,:,:7]-pa[:6,:,:7]).mean())),
                            initial_xy_mm=float(err['xy'][:6].mean()),swapped_xy_mm=float(sw['xy'].mean())))
    out={'episodes':records}
    for name,parts in accum.items():
        out[name]=summarize({k:np.concatenate([p[k] for p in parts]) for k in parts[0]})
    print(sub,[(k,round(out[k]['xy_mean'],3),round(out[k]['ref_xy_mean'],3)) for k in ['all','begin','camera_swap_6','grasp','post_touch']],flush=True)
    return out

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--episodes',type=int,choices=[8,32],required=True)
    args=parser.parse_args()
    name='train'+str(args.episodes)
    split=json.loads((OUT/'split.json').read_text())
    checkpoint=SAVE/name/'best.pt'
    obj=torch.load(checkpoint,weights_only=True,map_location='cpu',mmap=True)
    assert obj['format']==FORMAT and checkpoint_schema(obj)==SCHEMA
    assert obj['config']['ids']==split[name] and obj['config']['val']==split['val']
    torch.backends.cuda.matmul.allow_tf32=False
    model=Policy(obj['width'])
    model.load_state_dict(obj['policy'])
    model.eval().requires_grad_(False).cuda()
    def run(v,h):
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            return model.decode(v,h)
    replay=make_graph(run,[torch.zeros((32,512,1408),device='cuda',dtype=torch.float16),
                           torch.zeros((32,HISTORY,18),device='cuda')])
    dest=OUT/name/'open_loop'
    dest.mkdir(exist_ok=True)
    payload={'step':obj['step'],'sets':{}}
    for subset in [name,'val']:
        payload['sets'][subset]=collect(split[subset],replay,subset,dest)
    save(f'{name}/open_loop.json',payload)
if __name__=='__main__':
    main()
