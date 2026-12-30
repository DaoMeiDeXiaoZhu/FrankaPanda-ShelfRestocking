"""One physically isolated v2 scene. Only 2 x RGB and proprioception leave it for inference."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
import collect_panda_supermarket_dataset as collector
from panda_actions import SCHEMA, STEPS, execute, image_state, validate_model
from show_layout import prepare
from pilot_scoring import score


class PilotScene:
    def __init__(self,render=True):
        # The collector is used for its model and randomization routines only.
        with patch.object(collector,"PandaMinkIK",return_value=None):
            if render:
                self.env=collector.PandaEpisodeCollector(256,12)
            else:
                with patch.object(mj,"Renderer",return_value=None):
                    self.env=collector.PandaEpisodeCollector(256,12)
        env=self.env
        if env.scene_xml!='supermarket_panda_v2.xml':
            raise RuntimeError('Expected the v2 scene')
        validate_model(env.model)
        self.m,self.d=env.model,env.data
        self.scratch=mj.MjData(env.model)
        self.pads={env.model.geom(side+"_finger_pad").id:j
                   for j,side in enumerate(("left","right"))}
        self.bits={bid:1<<i for i,bid in enumerate(env.drink_bids)}
        self.pressure=[env.l_adr,env.r_adr]

    def reset(self,row,limit):
        self.row=row
        info=prepare(self.env,row)
        if (info["mass"]!=row["mass_scale"] or info["friction"]!=row["fric_scale"]
                or info["order"]!=row["order"]):
            raise ValueError("Scene randomization disagrees with frozen layout")
        self.frame=0
        self.step=0
        self.limit=limit
        n=limit*STEPS
        self.t={name:np.empty((limit+1,*dims),dtype=np.float64) for name,dims in (
            ('q',(self.m.nq,)),('qvel',(self.m.nv,)),('tcp',(3,)),('tcp_rot',(9,)),
            ('pos',(6,3)),('com',(6,3)),('rot',(6,9)),('ctrl',(8,)),('force',(2,)))}
        self.t.update(act=np.empty((limit,STEPS,8),'f4'),pad_2ms=np.empty((n,2),'f4'),
                      touch_bits_2ms=np.zeros((n,2),'u1'),qpos_2ms=np.empty((n,self.m.nq),'f4'))
        self.prev=np.r_[self.d.qpos[:7],1.].astype('f4')
        self.start_t=self.d.time
        self.warning_start=self.d.warning.number.copy()
        self.snapshot()

    def snapshot(self):
        # Match collection. Positions are post-integrator, contacts and pressure
        # are readings from the live step. Never call mj_forward on live data.
        view=image_state(self.m,self.d,self.scratch)
        t,f,d=self.t,self.frame,self.d
        t["q"][f]=d.qpos
        t["qvel"][f]=d.qvel
        t["tcp"][f]=view.site_xpos[self.env.tcp_sid]
        t["tcp_rot"][f]=view.site_xmat[self.env.tcp_sid]
        ids=self.env.drink_bids
        t["pos"][f]=view.xpos[ids]
        t["rot"][f]=view.xmat[ids]
        t["com"][f]=view.xipos[ids]
        t["ctrl"][f]=d.ctrl
        t["force"][f]=d.sensordata[self.pressure]

    def observe(self,rgb):
        renderer=self.env.renderer
        for i,cam in enumerate(("global_cam","wrist_cam")):
            renderer.update_scene(self.scratch,camera=cam)
            renderer.render(out=rgb[i])
        d=self.d
        gap=np.clip(d.qpos[7:9].sum()/.08,0.,1.)
        return np.r_[d.qpos[:7],gap,d.sensordata[self.pressure]].astype('f4'),self.prev

    def after_step(self):
        d,t,j=self.d,self.t,self.step
        left,right=self.env.l_adr,self.env.r_adr
        t["qpos_2ms"][j]=d.qpos
        fl,fr=d.sensordata[left],d.sensordata[right]
        t["pad_2ms"][j]=fl,fr
        if fl>0 or fr>0:
            bits=t["touch_bits_2ms"][j]
            for a,b in d.contact.geom:
                if a in self.pads:
                    bits[self.pads[a]] |= self.bits.get(self.m.geom_bodyid[b],0)
                if b in self.pads:
                    bits[self.pads[b]] |= self.bits.get(self.m.geom_bodyid[a],0)
        self.step+=1

    def advance(self,command):
        if command.shape!=(STEPS,8) or command.dtype!=np.float32:
            raise ValueError("Policy must output 48x8 FP32")
        self.t["act"][self.frame]=command
        execute(self.m,self.d,command,None,schema=SCHEMA,on_step=self.after_step)
        self.frame+=1
        self.prev=self.d.ctrl.astype('f4')
        self.prev[7]=np.float32(self.d.ctrl[7]/255.)
        self.snapshot()

    def finish(self,subset,path):
        if (self.step!=STEPS*self.limit or self.frame!=self.limit or
            abs(self.d.time-self.start_t-self.step*.002)>1e-7 or
            not all(np.isfinite(x).all() for x in self.t.values()) or
            not np.array_equal(self.d.warning.number,self.warning_start)):
            raise RuntimeError(f"Physics clock or state invalid for case {self.row['plan_id']}")
        stats=score(self.t,self.row,subset)
        if path is not None:
            dest=Path(path)
            tmp=dest.with_suffix(".tmp.npz")
            np.savez(tmp,**self.t,plan_id=self.row["plan_id"],seed=self.row["seed"],
                     order=self.row["order"],action_schema=SCHEMA,frame_s=.096)
            tmp.replace(dest)
        self.t={}
        return stats

    def close(self):
        if self.env.renderer is not None:
            self.env.close()
