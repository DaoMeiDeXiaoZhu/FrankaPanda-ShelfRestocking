"""Pure camera/proprioception V-JEPA FM pilot. Same causal features and decode at evaluation."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from project_paths import RUNS, WEIGHTS, ENCODER_CKPT
from panda_actions import STEPS, SCHEMA, checkpoint_schema
from train_panda_vjepa_policy import FutureLatentPredictor, ActionExpert
from panda_contact_v2.kinematics import tcp_xyz

EXP = 'FM小样本_20261230'
OUT = RUNS / EXP
SAVE = WEIGHTS / EXP
FORMAT = 'panda_fm_history_v1'
HISTORY = 4
STATE = 18 * HISTORY + 8 * (HISTORY-1) + 8
def history_features(h):
    """h: (...,4,18) oldest first. Each sample is q,g,pressure,previously SENT action."""
    qg=h[...,:8]
    pressure=torch.log1p(h[...,8:10].clamp_min(0))
    command=h[...,10:]
    primary=torch.cat((qg,pressure,command),dim=-1).flatten(-2)
    delta=(qg[...,1:,:]-qg[...,:-1,:]).flatten(-2)
    lag=command[...,-1,:]-qg[...,-1,:]
    return torch.cat((primary,delta,lag),dim=-1)

def normalized_actions(action,prev,scale):
    return (action.float()-prev[:,None,:])/scale

def absolute_actions(z,prev,scale):
    return prev[:,None,:].float()+z.float()*scale

class Policy(nn.Module):
    """Eight predictor layers feed K/V to eight FM blocks. No text or simulator labels."""
    def __init__(self, width=512):
        super().__init__()
        self.predictor=FutureLatentPredictor(state_dim=STATE,dim=512,num_layers=8,num_heads=8)
        # Four spatial regions per camera and a fused state token. The upstream
        # condition slot called 'lang' carries visual features only.
        self.pool=nn.Linear(512,64)
        self.expert=ActionExpert(action_dim=8,action_chunk_size=STEPS,num_layers=8,
                predictor_num_heads=8,predictor_head_dim=64,state_dim=STATE,hidden_size=width,
                ffn_mult=4,lang_dim=64,condition_num_heads=8,num_inference_steps=10)
        self.register_buffer("mu",torch.zeros(STATE))
        self.register_buffer("sigma",torch.ones(STATE))
        self.register_buffer("scale",torch.ones(8))
        self.register_buffer("center",torch.zeros(512,1408))
        self.register_buffer("rows",torch.tensor([11,23,35,47]))
        self.register_buffer("w",torch.tensor([1.]*7+[2.0]))

    def context(self,vis,h):
        p=self.predictor
        state=(history_features(h)-self.mu)/self.sigma
        x=p.in_proj(vis.float()-self.center)+p.pos_emb
        x=torch.cat((x,p.state_proj(state).unsqueeze(1)),1)
        kv=[]
        for block in p.layers:
            x,k=block(x)
            kv.append(k)
        x=p.out_norm(x)
        pooled=x[:,:512].reshape(len(x),2,2,8,2,8,512).mean((3,5)).reshape(len(x),8,512)
        visual=self.pool(torch.cat([pooled,x[:,512:]],1))
        mask=torch.ones(visual.shape[:2],device=h.device,dtype=torch.bool)
        cond,valid=self.expert.conditioner(visual,mask,state)
        return x,kv,cond,valid

    def velocity(self,noisy,t,kv,cond,valid):
        e=self.expert
        time=e._time_cond((t*e.num_timestep_buckets).long())
        vel=e._run_blocks(e._encode_actions(noisy,None),kv,None,time,cond,valid)
        return vel.float()

    def loss(self,vis,history,actions,future,important):
        prev=history[:,-1,10:]
        target=normalized_actions(actions,prev,self.scale)
        n=len(actions)
        device=actions.device
        # Original mirrored Beta(1.5,1) sampling using inverse CDF, graph-safe.
        t=(.999-torch.rand(n,device=device).pow(2/3).clamp(max=.999))/.999
        # Include deterministic paths used by the deployment ODE, alongside Gaussian paths.
        eps=torch.randn_like(target)*(torch.rand(n,1,1,device=device)>=.2)
        mix=t[:,None,None]
        noisy=(1-mix)*eps+mix*target
        x,kv,cond,valid=self.context(vis,history)
        velocity=self.velocity(noisy,t,kv,cond,valid)
        error=velocity-(target-eps)
        fm=(error.square()*self.w).mean((1,2))
        # The full 48x8 trajectory is supervised. Four evenly spaced positions compare
        # TCP error and travel over the complete physical interval in full precision.
        with torch.amp.autocast("cuda",enabled=False):
            truth=actions.index_select(1,self.rows)[:,:,:7]
            pred=truth+(1-mix)*error.index_select(1,self.rows)[:,:,:7]*self.scale[:7]
            d=(tcp_xyz(pred)-tcp_xyz(truth))*200.
            geo=F.smooth_l1_loss(d,torch.zeros_like(d),reduction='none').mean((1,2))
            drift=(d[:,1:,:2]-d[:,:-1,:2]).abs().mean((1,2))
        # Unbiased spatial subsample for the auxiliary future latent prediction only.
        idx=torch.randint(512,(64,),device=device)
        projected=self.predictor.future_head(x.index_select(1,idx))
        world=F.smooth_l1_loss(projected.float(),future.index_select(1,idx).float())
        geo=(geo+.25*drift)*(1+important)
        loss=fm.mean()+.1*world+.05*geo.mean()
        return loss,torch.stack((loss.detach(),fm.detach().mean(),world.detach(),geo.detach().mean()))

    def decode(self,vis,history):
        _,kv,cond,valid=self.context(vis,history)
        y=torch.zeros((len(history),STEPS,8),device=vis.device)
        n=self.expert.num_inference_steps
        for k in range(n):
            t=torch.full((len(y),),k/n,dtype=torch.float32,device=vis.device)
            y=y+self.velocity(y,t,kv,cond,valid)/n
        return absolute_actions(y,history[:,-1,10:],self.scale)

def make_graph(fn,inputs):
    """Capture after dry warmups, on a side stream. Leave optimizer and step logic outside."""
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            result=fn(*inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        result=fn(*inputs)
    def replay(*args):
        for dst,src in zip(inputs,args,strict=True):
            if dst.shape!=src.shape or src.dtype!=dst.dtype:
                raise ValueError('Graph input shape or precision changed')
            dst.copy_(src)
        graph.replay()
        return result
    return replay

class PilotInference:
    """Fixed batch slots. reset=True clears both observation and image history."""
    def __init__(self,checkpoint_path):
        from vision import load_encoder
        obj=torch.load(checkpoint_path,map_location='cpu',weights_only=True,mmap=True)
        if obj.get('format')!=FORMAT or checkpoint_schema(obj)!=SCHEMA or obj['history']!=HISTORY:
            raise ValueError('Expected the causal 48 command pilot')
        self.config=obj['config']
        self.step=obj['step']
        self.model=Policy(obj['width'])
        self.model.load_state_dict(obj['policy'],strict=True)
        self.model.eval().requires_grad_(False).cuda()
        self.encoder=load_encoder(ENCODER_CKPT)
        self.history=None
        self.rgb=None
        self.infer=None
        print('V-JEPA FM',self.config['group'],'checkpoint step',self.step,flush=True)

    @torch.no_grad()
    def pipeline(self,rgb,prior,h):
        from vision import encode_pair
        tokens=encode_pair(self.encoder,rgb,prior)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            return self.model.decode(tokens,h)

    @torch.no_grad()
    def predict(self,rgb,state,prev,reset):
        b=len(rgb)
        if not (rgb.shape==(b,2,256,256,3) and rgb.dtype==np.uint8 and
                state.shape==(b,10) and prev.shape==(b,8) and reset.shape==(b,)):
            raise ValueError('Batch must provide both RGB cameras, 10 measured states, 8 previous commands and reset flags')
        inputs=torch.from_numpy(np.ascontiguousarray(rgb)).cuda()
        obs=torch.from_numpy(np.concatenate([state,prev],1).astype('f4')).cuda()
        clear=torch.as_tensor(reset,device='cuda',dtype=torch.bool)
        if self.rgb is None or len(self.rgb)!=b:
            if not np.all(reset):
                raise ValueError('New batch must initialize its histories')
            self.rgb=inputs.clone()
            self.history=obs[:,None,:].expand(-1,HISTORY,-1).clone()
            self.infer=None
        prior=torch.where(clear[:,None,None,None,None],inputs,self.rgb)
        shifted=torch.cat([self.history[:,1:],obs[:,None,:]],1)
        h=torch.where(clear[:,None,None],obs[:,None,:],shifted)
        if self.infer is None:
            self.infer=make_graph(self.pipeline,[inputs.clone(),prior.clone(),h.clone()])
            eager=self.pipeline(inputs,prior,h)
            replay=self.infer(inputs,prior,h)
            torch.testing.assert_close(eager,replay,rtol=1.e-5,atol=1.e-6)
        y=self.infer(inputs,prior,h)
        self.history=h
        self.rgb=inputs
        result=y.cpu().numpy()
        if not np.isfinite(result).all() or result.dtype!=np.float32:
            raise ValueError('Invalid pilot command')
        return result
