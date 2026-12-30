"""Test camera vs proprioceptive history sensitivity offline. No control interventions.
Recreate first six logged observations of the two policies on shared layouts only.
Compare predicted joint *increments*, after removing the reference command, with
the increments in expert labels at the same ticks. Crossed inputs are synthetic.
"""
import evaluate as ev
from evaluate import RUN,DATA,PilotScene,SHAPE
from offline import inputs
from policy import Policy,SAVE,HISTORY,ENCODER_CKPT
from vision import load_encoder,encode_pair
import json,argparse
import numpy as np
import torch

def scene_inputs(scene,pid,row,subset,n):
    data=inputs(pid)
    rgb=np.empty((6,*SHAPE),dtype='u1')
    scene.reset(row,len(rgb))
    observations=[]
    with np.load(RUN/f'eval{n}'/subset/f'ep_{pid:05d}.npz') as trace:
        acts=trace['act'][:6]
        for i in range(len(rgb)):
            state,prev=scene.observe(rgb[i])
            observations.append(np.concatenate([state,prev]))
            scene.advance(acts[i])
        np.testing.assert_array_equal(scene.t['q'],trace['q'][:7])
    history=np.stack(observations)[np.maximum(np.arange(6)[:,None]+np.arange(1-HISTORY,1),0)]
    np.testing.assert_array_equal(history[0],data['history'][0])
    return dict(images=rgb,actual_history=history,actual_acts=acts,
                expert_history=data['history'][:6],expert_tokens=data['vis'][:6],expert_acts=data['truth'][:6])

@torch.no_grad()
def probe(scene,model,encoder,ids,rows,subset,n):
    trials=[scene_inputs(scene,pid,rows[pid],subset,n) for pid in ids]
    t={k:torch.from_numpy(np.stack([d[k] for d in trials])).cuda() for k in trials[0]}
    frames=t['images']
    def decode(vis,h):
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            return model.decode(vis,h)
    def error(x,y):
        return (x[...,:7]-y[...,:7]).abs().rad2deg().mean((1,2))
    result=[]
    for j in range(6):
        va=encode_pair(encoder,frames[:,j].contiguous(),frames[:,max(j-1,0)].contiguous())
        ve=t['expert_tokens'][:,j].contiguous()
        ha=t['actual_history'][:,j].contiguous()
        he=t['expert_history'][:,j].contiguous()
        actual=t['actual_acts'][:,j]
        target=t['expert_acts'][:,j]-he[:,-1,None,10:]
        raw=decode(va,ha)
        aa=raw-ha[:,-1,None,10:]
        ae=decode(va,he)-he[:,-1,None,10:]
        ea=decode(ve,ha)-ha[:,-1,None,10:]
        ee=decode(ve,he)-he[:,-1,None,10:]
        values={'AA':error(aa,target),'AE':error(ae,target),'EA':error(ea,target),'EE':error(ee,target),
                'changed_visual':error(aa,ea),'changed_history':error(aa,ae),
                'rerender_abs':error(raw,actual),'rerender_abs_max':(raw-actual).abs().amax((1,2)),
                'ref_magnitude':error(target,torch.zeros_like(target))}
        row={k:v.cpu().numpy().astype(float).tolist() for k,v in values.items()}
        result.append(row)
    stats={k:[round(float(np.mean(r[k])),7) for r in result] for k in result[0]}
    peak=max(max(r['rerender_abs_max']) for r in result)
    return dict(plan_ids=ids,mean_by_tick=stats,per_scene=result,replay_max_abs=peak)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--episodes',choices=[8,32],type=int,required=True)
    n=parser.parse_args().episodes
    name=f'train{n}'
    split=json.loads((RUN/'split.json').read_text())
    rows={r['plan_id']:r for r in map(json.loads,(DATA/'manifest.jsonl').read_text().splitlines())}
    model=Policy()
    ckpt=torch.load(SAVE/name/'best.pt',map_location='cpu',weights_only=True,mmap=True)
    model.load_state_dict(ckpt['policy'])
    model.cuda().requires_grad_(False).eval()
    encoder=load_encoder(ENCODER_CKPT)
    out=dict(episodes=n,step=ckpt['step'],units='mean absolute joint increment error in degrees, except replay max abs raw rad/g',
             notation='Camera first, history second. A = autonomous, E = expert. Same ticks 1-6.')
    scene=PilotScene()
    try:
        for group,subset in [('train8',name),('val','val')]:
            out[group]=probe(scene,model,encoder,split[group],rows,subset,n)
            print(group,out[group]['mean_by_tick'],out[group]['replay_max_abs'],flush=True)
    finally:
        scene.close()
    (RUN/name/'history_probe.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    main()
