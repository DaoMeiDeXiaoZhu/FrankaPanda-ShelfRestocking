"""Record the five Panda v2 demonstrations with synchronized MuJoCo views.

Only the 2 ms IK collector supplies actions. The additional display cameras
and high-resolution drawing buffer are separate from the recording sensors.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile

import collect_pilot as pilot
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from panda_actions import read_blocks, execute, SCHEMA, STEPS

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
OUTPUT = PROJECT / '07_数采演示'
CONFIG = [
    (28, '单件直立上架', -32),
    (56, '双件横倒扶正', -27),
    (29, '三件先立后倒', 31),
    (16, '四件横倒连续扶正', -24),
    (14, '六商品混合补货', -25),
]
NAMES = ['可口可乐', '雪碧', '脉动', '红牛', '营养快线', 'Costa 咖啡']
W, H, FPS = 1920, 1080, 25
DT = 0.002
STRIDE = 20
MAIN, SEP = 1192, 8
SPLIT = MAIN+SEP
RH = (H-SEP)//2
INK = '#101d27'
LIGHT = '#f3f8fc'
TEAL = '#64e4c4'
FONTS = Path('/usr/share/fonts/opentype/noto')

def capture(row, env):
    """Record one fresh rollout on the ordinary collector and verify its entire command stream."""
    info = pilot.prepare(env,row)
    if not info['clearance_met']:
        raise ValueError('Layout did not meet its clearance goal')
    expert = pilot.Record(env,info)
    qpos = [env.data.qpos.copy()]
    pads = [expert.forces()]
    hook = expert.on_substep
    def record():
        hook()
        qpos.append(env.data.qpos.copy())
        pads.append(expert.forces())
    expert.on_substep = record
    result = expert.run()
    if not result['success'] or result['order'] != row['order']:
        raise ValueError(result)
    qpos = np.asarray(qpos)
    pads = np.asarray(pads)
    count = len(qpos)-1
    np.testing.assert_array_equal(qpos[::STEPS], np.stack([s[0] for s in expert.frames]))
    if count != expert.ticks*4 or len(expert.commands) != count:
        raise ValueError('Incomplete physical recording')
    # Exercise the unchanged collector HDF5 writer and command reader.
    with tempfile.TemporaryDirectory(prefix='panda_views_') as tmp:
        path = Path(tmp)/'trajectory.h5'
        expert.save(path,dict(episode_id=row['plan_id'], seed=row['seed'], num_frames=len(expert.frames),
                              record_every=pilot.PERIOD,action_schema=SCHEMA,drink_model='v2',wrist_profile='A'))
        with pilot.h5py.File(path) as f:
            acts,valid = read_blocks(f)
            np.testing.assert_array_equal(f['audit/qpos'][:], qpos[::STEPS])
    pilot.prepare(env,row)
    np.testing.assert_array_equal(env.data.qpos,qpos[0])
    j = 0
    def check():
        nonlocal j
        j += 1
        if (not np.array_equal(env.data.qpos, qpos[j]) or
                not np.array_equal(env.data.ctrl, expert.commands[j-1]) or
                not np.array_equal(expert.forces(), pads[j])):
            raise ValueError(f'Replay mismatch at physical step {j}')
    for block,n in zip(acts,valid,strict=True):
        execute(env.model,env.data,block,None,schema=SCHEMA,valid_steps=int(n),on_step=check)
    if j!=count:
        raise ValueError('Incomplete replay')
    events=[(4*int(t),str(phase),int(rank)) for t,phase,rank in expert.events]
    for rank,who in enumerate(row['order'],1):
        phases=[phase for _,phase,item in events if item==rank and phase!='home']
        expected=['approach','descend','close','lift']
        if who in row['lying_indices']:
            expected+=['pivot','lock']
        expected+=['carry','lower','support','release','withdraw']
        if phases!=expected: raise ValueError((rank,phases))
    return qpos,events,result

def free_camera(m,az,el,dist,center):
    cam=mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,cam)
    cam.azimuth,cam.elevation,cam.distance=az,el,dist
    cam.lookat[:]=center
    return cam

class CameraRig:
    def __init__(self,m,az):
        self.m=m
        self.d=mj.MjData(m)
        self.gl=mj.GLContext(W,H)
        self.gl.make_current()
        m.vis.global_.offwidth=W
        m.vis.global_.offheight=H
        self.ctx=mj.MjrContext(m,mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN,self.ctx)
        self.scene=mj.MjvScene(m,maxgeom=3000)
        self.opt=mj.MjvOption()
        self.image=np.empty((H,W,3),np.uint8)
        wrist=mj.MjvCamera()
        wrist.type=mj.mjtCamera.mjCAMERA_FIXED
        wrist.fixedcamid=m.camera('wrist_cam').id
        main=free_camera(m,az,-29,1.98,[.035,0,.25])
        table=free_camera(m,0,-75,1.53,[.05,0,.04])
        self.views=[(main,mj.MjrRect(0,0,MAIN,H)),
                    (wrist,mj.MjrRect(SPLIT,RH+SEP,W-SPLIT,RH)),
                    (table,mj.MjrRect(SPLIT,0,W-SPLIT,RH))]
        self.rect=mj.MjrRect(0,0,W,H)
    def draw(self,q):
        self.d.qpos[:]=q
        mj.mj_forward(self.m,self.d)
        for cam,rect in self.views:
            mj.mjv_updateScene(self.m,self.d,self.opt,None,cam,mj.mjtCatBit.mjCAT_ALL,self.scene)
            mj.mjr_render(rect,self.scene,self.ctx)
        mj.mjr_readPixels(self.image,None,self.rect,self.ctx)
        return self.image[::-1]
    def close(self):
        self.ctx.free()
        self.gl.free()

def label(text,face):
    width=round(face.getlength(text))+44
    im=Image.new('RGB',(width,40),INK)
    d=ImageDraw.Draw(im)
    d.rectangle((13,13,17,27),fill=TEAL)
    d.text((29,18),text,fill=LIGHT,font=face,anchor='lm')
    return np.asarray(im)

class Screen:
    """Use the whole frame for the three cameras. Only their names are overlaid."""
    def __init__(self):
        face=ImageFont.truetype(str(FONTS/'NotoSansCJK-Medium.ttc'),22,index=2)
        self.tags=[(18,16,label('第三视角',face)),
                   (SPLIT+16,16,label('机械臂视角',face)),
                   (SPLIT+16,RH+SEP+16,label('桌面视角',face))]
    def draw(self,views):
        a=np.ascontiguousarray(views)
        a[:,MAIN:SPLIT]=[16,29,39]
        a[RH:RH+SEP,SPLIT:]=[16,29,39]
        for x,y,tag in self.tags:
            a[y:y+tag.shape[0],x:x+tag.shape[1]]=tag
        return a

def record(index,out):
    pid,title,az=CONFIG[index-1]
    row=pilot.sampling_plan.read_plan()[pid]
    if row['plan_id']!=pid:raise ValueError('Plan mismatch')
    base=f'{index:02d}_{title}'
    video=out/(base+'.mp4')
    log=out/(base+'.json')
    if video.exists() or log.exists():raise FileExistsError('Choose a fresh --out folder.')
    env=pilot.SCENE
    qpos,events,result=capture(row,env)
    end=len(qpos)-1
    indices=list(range(0,end,STRIDE))+[end]
    print(f'{base}  计划 {pid}  物理步 {end}  回放逐值一致  {len(indices)} 帧',flush=True)
    screen=Screen()
    rig=CameraRig(env.model,az)
    with tempfile.TemporaryDirectory(dir=out,prefix='.render_') as tmp:
        part=Path(tmp)/'movie.mp4'
        cmd=['ffmpeg','-hide_banner','-nostdin','-v','error','-y','-f','rawvideo',
             '-vcodec','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24','-framerate',str(FPS),
             '-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-threads','4',
             '-preset','medium','-crf','19','-movflags','+faststart',str(part)]
        try:
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
                for j,k in enumerate(indices):
                    frame=screen.draw(rig.draw(qpos[k]))
                    process.stdin.write(frame)
                    if j%125==0:print(f'{base}  {j+1}/{len(indices)}',flush=True)
                process.stdin.close()
                if process.wait()!=0:raise RuntimeError('ffmpeg failed')
        finally:
            rig.close()
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=width,height,nb_frames,r_frame_rate,pix_fmt,codec_name','-of','json',str(part)]))['streams'][0]
        if (meta['width'],meta['height'],int(meta['nb_frames']),meta['r_frame_rate'],meta['pix_fmt'],meta['codec_name']) != (
                W,H,len(indices),f'{FPS}/1','yuv420p','h264'):
            raise RuntimeError(meta)
        trace={'file':video.name,'sha256':hashlib.sha256(part.read_bytes()).hexdigest(),
               'plan_id':pid,'seed':row['seed'],'upright':[NAMES[i] for i in row['order'] if i not in row['lying_indices']],
               'lying':[NAMES[i] for i in row['lying_indices']],
               'prefilled':[NAMES[i] for i in row['prefilled_indices']],
               'order':[NAMES[i] for i in row['order']],'duration_s':result['duration_s'],
               'frames':len(indices),'fps':FPS,'physics_steps':end,'verified_replay':True,
               'views':dict(left='free',upper_right='wrist_cam A',lower_right='table overhead'),
               'events':[dict(time_s=round(t*DT,3),sku=NAMES[row['order'][n-1]],phase=ph) for t,ph,n in events],
               'result':result}
        pending=Path(tmp)/'details.json'
        pending.write_text(json.dumps(trace,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        part.replace(video)
        pending.replace(log)
    print('完成',video,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene',type=int,choices=range(1,len(CONFIG)+1),nargs='+',default=list(range(1,len(CONFIG)+1)))
    ap.add_argument('--out',type=Path,default=OUTPUT)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        ap.error('Install ffmpeg and ffprobe.')
    pilot.setup(False)
    for index in args.scene:record(index,args.out)

if __name__=='__main__':
    main()
