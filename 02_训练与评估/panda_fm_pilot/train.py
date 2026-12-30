"""CUDA pilot only. Train 8 or 32 demos independently, never enumerate the full dataset."""
import argparse,copy,hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
from policy import (Policy,OUT,SAVE,FORMAT,STEPS,SCHEMA,HISTORY,history_features,
                    normalized_actions,absolute_actions,tcp_xyz,make_graph)
from panda_actions import checkpoint_schema

def write_json(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)

def build_set(ids,train,bs):
    assert len(ids) in (8,32) and len(set(ids))==len(ids)
    if not train: assert len(ids)==8
    parts=[]
    count=0
    seq=[]
    for i in ids:
        path=OUT/'cache'/f'{i:05d}'
        vis=np.load(path.with_suffix('.npy'),mmap_mode='r')
        with np.load(path.with_suffix('.npz')) as m:
            s=m['states']
            a=m['acts']
            assert int(m['plan_id'])==i and str(m['action_schema'])==SCHEMA
            assert len(s)==len(a)+1 and a.shape[1:]==(48,8) and vis.shape==(len(s),512,1408)
            assert vis.dtype=='float16' and a.dtype=='float32'
            prev=np.concatenate([np.r_[s[0,:7],np.float32(1.)][None],a[:-1,-1]],0).astype('f4')
            obs=np.concatenate((s[:-1],prev),1)
            back=np.maximum(np.arange(len(a))[:,None]+np.arange(1-HISTORY,1),0)
            h=obs[back].copy()
            focus=m['contact'].copy()
            phase=m['phase']
            assert np.array_equal(h[1:,-1,10:],a[:-1,-1])
            assert np.isfinite(h).all() and np.isfinite(a).all()
        parts.append((h,a,focus,phase,count+np.arange(len(a)),np.full(len(a),i)))
        count+=len(s)
        seq.append(vis)
    h,a,focus,phase,idx,episode=map(np.concatenate,zip(*parts))
    out={'h':torch.from_numpy(h).cuda(),'a':torch.from_numpy(a).cuda(),
         'focus':torch.from_numpy(focus.astype('f4')).cuda(),'idx':torch.from_numpy(idx).cuda(),
         'phase':phase,'episode':episode,'n':len(a)}
    # Fixed random windows plus separate contact windows. Full-trajectory metrics run later.
    rng=np.random.default_rng(87)
    general=rng.choice(len(a),256,replace=False)
    contact=rng.choice(np.flatnonzero(focus),128,replace=False)
    ev=np.r_[general,contact]
    out['ev']=torch.from_numpy(ev).cuda()
    if train:
        visual=torch.empty((count,512,1408),device='cuda',dtype=torch.float16)
        start=0
        for v in seq:
            for k in range(0,len(v),64):
                fragment=torch.from_numpy(v[k:k+64].copy())
                visual[start:start+len(fragment)].copy_(fragment)
                start+=len(fragment)
        assert start==len(visual)
        out['visual']=visual
        # Emphasize first approach, first contact and lock, not the entire carry phase.
        weight=1.0+focus.astype(float)*1.5+.6*np.isin(phase,['approach','descend','pivot','release'])
        weight[np.flatnonzero(np.r_[True,episode[1:]!=episode[:-1]])]+=4.
        out['weight']=torch.from_numpy((weight/weight.sum()).astype('f4')).cuda()
        out['eval_vis']=visual.index_select(0,out['idx'][out['ev']])
    else:
        vv=torch.empty((len(ev),512,1408),device='cuda',dtype=torch.float16)
        start=0
        for v in seq:
            sel=np.where((idx[ev]>=start)&(idx[ev]<start+len(v)))[0]
            vv[torch.from_numpy(sel).cuda()]=torch.from_numpy(v[idx[ev[sel]]-start]).cuda()
            start+=len(v)
        out['eval_vis']=vv
    print('TRAIN' if train else 'VAL','episodes',ids,'blocks',len(a),'contact',focus.sum(),flush=True)
    return out

@torch.no_grad()
def initialize(model,data):
    h=data['h']
    state=history_features(h)
    model.mu.copy_(state.mean(0))
    model.sigma.copy_(state.std(0).clamp(min=.001))
    base=h[:,-1,10:]
    delta=data['a']-base[:,None]
    scale=delta.square().mean((0,1)).sqrt().clamp_min(.006)
    scale[7].clamp_min_(.035)
    model.scale.copy_(scale)
    # Accumulate only the training split, without the terminal frame of each episode.
    idx=data['idx']
    for sl in idx.split(64):
        model.center.add_(data['visual'].index_select(0,sl).float().sum(0))
    model.center.mul_(.85/len(h))
    y=normalized_actions(data['a'],base,scale)
    full=absolute_actions(y,base,scale)
    err=(full-data['a']).abs().amax((0,1)).cpu()
    print('Scale',scale.tolist(),'FP32 residual round-trip maximums',err.tolist(),flush=True)
    if err.max().item()>3e-7 or not torch.isfinite(model.center).all():
        raise ValueError('Invalid residual transform or encoder tokens')
    return err.tolist()

@torch.no_grad()
def evaluate(data,decode,bs=32):
    indices=data['ev']
    pred=[]
    for i in range(0,len(indices),bs):
        sel=indices[i:i+bs]
        vis=data['eval_vis'][i:i+bs]
        pred.append(decode(vis,data['h'].index_select(0,sel)).clone())
    p=torch.cat(pred)
    a=data['a'].index_select(0,indices)
    arm=(p[:,:,:7]-a[:,:,:7]).abs().mean((1,2)).rad2deg()
    g=(p[:,:,7]-a[:,:,7]).abs().mean(1)
    xy=(tcp_xyz(p[:,11::12,:7])-tcp_xyz(a[:,11::12,:7]))[:,:,:2].norm(dim=-1).mean(1)*1000
    res={}
    for label,sl in [('',slice(0,256)),('contact_',slice(256,None))]:
        res[label+'q_deg' if not label else 'contact_deg']=float(arm[sl].mean())
        res[label+'g']=float(g[sl].mean())
        res[label+'xy_mm']=float(xy[sl].mean())
        res[label+'p95_mm']=float(torch.quantile(xy[sl],.95))
    return res

def save_ckpt(path,model,step,stats,args,config,latest=None):
    payload=dict(format=FORMAT,action_schema=SCHEMA,chunk=STEPS,action_dim=8,history=HISTORY,
                 stats=[model.mu,model.sigma,torch.zeros(8),torch.ones(8)],config=config,
                 width=args.width,step=step,policy=model.state_dict(),metrics=stats)
    if latest is not None:
        raw,opt=latest
        payload.update(raw=raw.state_dict(),optimizer=opt.state_dict(),gpu_rng=torch.cuda.get_rng_state(),
                       cpu_rng=torch.random.get_rng_state())
    assert checkpoint_schema(payload)==SCHEMA
    tmp=path.with_suffix('.partial')
    torch.save(payload,tmp)
    tmp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--episodes',type=int,choices=[8,32],required=True)
    parser.add_argument('--width',type=int,choices=[512,640],default=512)
    parser.add_argument('--steps',type=int,required=True)
    parser.add_argument('--bs',type=int,choices=[16,32,48,64],default=32)
    parser.add_argument('--eval-interval',type=int,default=250)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--tag',default='')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    assert args.tag.replace('_','').isalnum() or not args.tag
    assert args.steps>=1 and args.eval_interval>=1
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(0)
    assert '5090' in torch.cuda.get_device_name()
    seed=20261230
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    split=json.loads((OUT/'split.json').read_text())
    group='train'+str(args.episodes)
    ids=split[group]
    assert len(ids)==args.episodes and len(split['val'])==8
    assert split['train32'][:8]==split['train8'] and len(set(split['train32']+split['val']))==40
    name=group+args.tag
    dest=OUT/name
    save=SAVE/name
    if not args.smoke:
        for path in (dest,save):
            if path.exists() and any(path.iterdir()):
                raise FileExistsError(f'Existing experiment {path}, set --tag to use a new directory')
            path.mkdir(exist_ok=True,parents=True)
        write_json(dest/'status.json',dict(phase='loading',step=0,total=args.steps))
    model=Policy(args.width).cuda().train()
    train=build_set(ids,True,args.bs)
    val=build_set(split['val'],False,args.bs)
    err=initialize(model,train)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4,fused=True)
    params=list(model.parameters())
    smooth=list(ema.parameters())
    config=dict(vars(args),format=FORMAT,group=group,ids=ids,val=split['val'],seed=seed,
                trainable=sum(p.numel() for p in model.parameters()),fm_parameters=sum(p.numel() for p in model.expert.parameters()),
                train_blocks=train['n'],val_blocks=val['n'],action_schema=SCHEMA,
                output='relative_to_previous_sent_absolute_fp32',error_max=err,scale=model.scale.tolist(),
                encoder='vjepa2-ac-vitg.pt',vision='previous_then_current_bf16_fp16storage',
                history=HISTORY,device=torch.cuda.get_device_name(),world_weight=.1,geo_weight=.05,ema_max=.995,
                optimizer='AdamW fused, wd=1e-4, clip=1, warmup=5%, cosine to 5%',
                selection='val_contact_xy_mm + 0.4*val_xy_mm + 30*val_contact_g + 10*val_g',
                split_sha256=hashlib.sha256((OUT/'split.json').read_bytes()).hexdigest())
    print('CONFIG',json.dumps(config,ensure_ascii=False),flush=True)
    if not args.smoke:
        write_json(dest/'config.json',config)
    def train_pass(ii):
        model.zero_grad(set_to_none=True)
        idx=train['idx'].index_select(0,ii)
        vis=train['visual'].index_select(0,idx)
        nxt=train['visual'].index_select(0,idx+1)
        h=train['h'].index_select(0,ii)
        a=train['a'].index_select(0,ii)
        w=train['focus'].index_select(0,ii)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            loss,logs=model.loss(vis,h,a,nxt,w)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.0,foreach=True)
        return torch.cat((logs,norm[None]))
    @torch.no_grad()
    def validate(vis,h):
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            return ema.decode(vis,h)
    print("Capturing CUDA graphs",flush=True)
    train_replay=make_graph(train_pass,[torch.arange(args.bs,device='cuda')])
    eval_replay=make_graph(validate,[val['eval_vis'][:32].clone(),val['h'][:32].clone()])
    all_batches=torch.multinomial(train['weight'],args.steps*args.bs,replacement=True).reshape(args.steps,args.bs)
    total=args.steps
    start=time.monotonic()
    running=torch.zeros(5,device='cuda')
    n=0
    best=float('inf')
    best_step=0
    warm=max(1,round(.05*args.steps))
    for step in range(1,total+1):
        prog=max(0,step-warm)/max(1,total-warm)
        lr=args.lr*(min(1.,step/warm) if step<=warm else (.05+.95*.5*(1+math.cos(math.pi*prog))))
        opt.param_groups[0]['lr']=lr
        logs=train_replay(all_batches[step-1])
        opt.step()
        with torch.no_grad():
            decay=min(.995,(step+1)/(step+10))
            torch._foreach_lerp_(smooth,params,1.-decay)
            running.add_(logs)
        n+=1
        check=step in (1,total,100) or step%args.eval_interval==0
        if check or step%50==0 or (args.smoke and step%10==0):
            loss,fm,world,geo,gn=(running/n).tolist()
            running.zero_()
            n=0
            rec=dict(step=step,total=total,loss=loss,fm=fm,world=world,geo=geo,grad_norm=gn,lr=lr,
                     elapsed_s=round(time.monotonic()-start,2),vram_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
            if not math.isfinite(loss+gn):
                raise RuntimeError(f'Nonfinite update {step}')
            if check:
                for key,data in [('train',train),('val',val)]:
                    stats=evaluate(data,eval_replay)
                    rec.update({key+'_'+k:v for k,v in stats.items()})
                score=rec['val_contact_xy_mm']+.4*rec['val_xy_mm']+30*rec['val_contact_g']+10*rec['val_g']
                rec['score']=score
                if not math.isfinite(score): raise RuntimeError('Nonfinite validation')
                if score<best:
                    best=score
                    best_step=step
                    if not args.smoke:
                        save_ckpt(save/'best.pt',ema,step,rec,args,config)
                if not args.smoke and (step==total or step%1000==0):
                    save_ckpt(save/'latest.pt',ema,step,rec,args,config,(model,opt))
            rec.update(best_step=best_step,best_score=best)
            print(f"[{step:5d}/{total}] {rec['elapsed_s']:7.1f}s fm={fm:.5f} world={world:.4f} gnorm={gn:.2f} peak={rec['vram_gib']} GiB"+
                  (f" train/val q={rec['train_q_deg']:.4f}/{rec['val_q_deg']:.4f}deg g={rec['train_g']:.4f}/{rec['val_g']:.4f} contactXY={rec['train_contact_xy_mm']:.3f}/{rec['val_contact_xy_mm']:.3f}mm best={best_step}" if check else ''),flush=True)
            if not args.smoke:
                with (dest/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(rec,allow_nan=False)+'\n')
                write_json(dest/'status.json',dict(rec,phase='complete' if step==total else 'training'))
    print('FINISHED',name,'duration',round(time.monotonic()-start,2),'best step',best_step,flush=True)

if __name__=='__main__':
    main()
