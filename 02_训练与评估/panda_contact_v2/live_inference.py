"""Live dual-camera Panda policy in an interactive MuJoCo window. No expert actions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "glfw")
import glfw
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eval_contact import (ContactGuard, DRINK_SPECS, PANDA_HOME, PANDA_SHELF_SLOTS,
                          sample_subset_poses, load_predictor, ENCODER_CKPT, score)
from collect_panda_supermarket_dataset import PandaEpisodeCollector, build_schedule
from project_paths import WEIGHTS, RUNS
from panda_actions import image_state, LEGACY, SCHEMA, STEPS, execute, select_action, validate_model

LATEST = WEIGHTS / "panda_contact_v2/finetune/latest.pt"
SCHEDULE = build_schedule()
NAMES = [row[1] for row in DRINK_SPECS]
FONTS = {}
EVENTS = dict(raw="策略控制",hold="双指接触",center="重新对中",limit_xy="限制横移",
              retreat="退回重试",reopen="重新开爪")


class Scene(PandaEpisodeCollector):
    # Match the collector's RNG consumption through the end of its 60 settling steps.
    def prepare(self, combo, n_lying, seed):
        rng = np.random.default_rng(seed)
        mass_scale, fric_scale = self.apply_domain_randomization(rng)

        poses = None
        for _ in range(30):
            poses = sample_subset_poses(rng, combo, n_lying)
            if poses is not None:
                break
        if poses is None:
            return None

        model, data = self.model, self.data
        mj.mj_resetData(model, data)
        combo_set = set(combo)
        shelf_prefilled = []

        # Place active K drinks on tabletop; non-active (6-K) drinks randomly pre-stocked on shelf or hidden off-scene
        for idx, (body, _, _, _) in enumerate(DRINK_SPECS):
            bid = self.drink_bids[idx]
            qadr = model.jnt_qposadr[model.body_jntadr[bid]]
            if idx in combo_set:
                pos, quat, _ = poses[idx]
                data.qpos[qadr : qadr + 3] = pos
                data.qpos[qadr + 3 : qadr + 7] = quat
            else:
                if float(rng.random()) < 0.5:
                    tx, ty, tz = PANDA_SHELF_SLOTS[body]
                    yaw_sh = float(rng.uniform(-math.pi, math.pi))
                    data.qpos[qadr : qadr + 3] = [tx, ty, tz + 0.002]
                    data.qpos[qadr + 3 : qadr + 7] = [math.cos(0.5 * yaw_sh), 0.0, 0.0, math.sin(0.5 * yaw_sh)]
                    shelf_prefilled.append(idx)
                else:
                    data.qpos[qadr : qadr + 3] = [5.0 + idx, 5.0, -5.0]
                    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        data.qpos[:7] = PANDA_HOME
        data.qpos[7:9] = [0.04, 0.04]
        data.ctrl[:7] = PANDA_HOME
        data.ctrl[7] = 255.0
        data.qvel[:] = 0.0
        mj.mj_forward(model, data)
        for _ in range(60):
            data.qfrc_applied[:7] = data.qfrc_bias[:7]
            mj.mj_step(model, data)

        order = sorted(combo, key=lambda j:(data.xmat[self.drink_bids[j],8] < .85,j))
        return dict(seed=seed, combo=combo, lying=n_lying, prefilled=shelf_prefilled,
                    mass=mass_scale, friction=fric_scale, order=order,
                    upright=[i for i in order if data.xmat[self.drink_bids[i],8] >= .85])

    def observe(self, schema=LEGACY):
        d = self.data
        if schema == SCHEMA and not hasattr(self,'_image_data'):
            self._image_data = mj.MjData(self.model)
        view = image_state(self.model,d,self._image_data if schema == SCHEMA else None)
        views = []
        for cam in ("global_cam","wrist_cam"):
            self.renderer.update_scene(view,camera=cam)
            views.append(self.renderer.render().copy())
        gap = float(np.clip(d.qpos[7:9].sum()/.08,0.,1.))
        force = d.sensordata[[self.l_adr,self.r_adr]]
        return np.stack(views),np.r_[d.qpos[:7],gap,force].astype(np.float32),gap,force

    def advance(self, action, integral, *, schema=LEGACY, valid_steps=STEPS, on_step=None):
        """Use the deployment executor and retain 16 ms display samples."""
        frames = []
        sub = 0
        def capture():
            nonlocal sub
            sub += 1
            if sub % 8 == 0:
                frames.append(self.data.qpos.copy())
            if on_step is not None:
                on_step()
        execute(self.model, self.data, action, integral, schema=schema,
                valid_steps=valid_steps, on_step=capture)
        return frames


def label(width,height,lines):
    img = Image.new('RGB',(width,height),'#151f2b')
    draw = ImageDraw.Draw(img)
    draw.rectangle((0,0,4,height),fill='#ff7341')
    for x,y,size,color,s in lines:
        if size not in FONTS:
            FONTS[size] = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size,index=2)
        draw.text((x,y),s,fill=color,font=FONTS[size],anchor='lt')
    return np.ascontiguousarray(np.asarray(img)[::-1])


class Window:
    def __init__(self,model):
        self.m=model
        self.d=mj.MjData(model)
        glfw.window_hint(glfw.VISIBLE,glfw.TRUE)
        glfw.window_hint(glfw.DOUBLEBUFFER,glfw.TRUE)
        glfw.window_hint(glfw.SAMPLES,4)
        screen=glfw.get_video_mode(glfw.get_primary_monitor()).size
        w,h=min(1792,int(screen.width*.85)),min(1100,int(screen.height*.86))
        self.win=glfw.create_window(w,h,"MuJoCo | Panda Lab - V-JEPA 2 - LIVE",None,None)
        if not self.win:
            raise RuntimeError("Cannot create GLFW window")
        glfw.set_window_pos(self.win,(screen.width-w)//2,(screen.height-h)//2)
        glfw.make_context_current(self.win)
        glfw.swap_interval(0)
        self.ctx=mj.MjrContext(model,mj.mjtFontScale.mjFONTSCALE_150)
        self.cam=mj.MjvCamera()
        self.camera()
        self.opt=mj.MjvOption()
        self.scn=mj.MjvScene(model,maxgeom=3000)
        self.paused=False
        self.request=None
        self.wrist=True
        self.pos=glfw.get_cursor_pos(self.win)
        glfw.set_key_callback(self.win,self.key)
        glfw.set_cursor_pos_callback(self.win,self.mouse)
        glfw.set_scroll_callback(self.win,lambda win,x,y:self.move(mj.mjtMouse.mjMOUSE_ZOOM,0,-.05*y))
        glfw.show_window(self.win)
        glfw.focus_window(self.win)

    def camera(self):
        self.cam.lookat[:]=[.04,0,.20]
        self.cam.distance=1.97
        self.cam.azimuth=-32
        self.cam.elevation=-36

    def key(self,win,key,scan,action,mods):
        if action!=glfw.PRESS:
            return
        if key==glfw.KEY_SPACE: self.paused=not self.paused
        if key==glfw.KEY_C: self.camera()
        if key==glfw.KEY_W: self.wrist=not self.wrist
        if key in (glfw.KEY_ESCAPE,glfw.KEY_Q): glfw.set_window_should_close(win,True)
        if key in (glfw.KEY_R,glfw.KEY_N,glfw.KEY_RIGHT):
            self.request='retry' if key==glfw.KEY_R else 'next'
            self.paused=False

    def move(self,op,dx,dy):
        mj.mjv_moveCamera(self.m,op,dx,dy,self.cam)

    def mouse(self,win,x,y):
        px,py=self.pos
        self.pos=(x,y)
        scale=max(1,glfw.get_window_size(win)[1])
        if glfw.get_mouse_button(win,glfw.MOUSE_BUTTON_LEFT):
            self.move(mj.mjtMouse.mjMOUSE_ROTATE_V,(x-px)/scale,(y-py)/scale)
        if glfw.get_mouse_button(win,glfw.MOUSE_BUTTON_RIGHT):
            self.move(mj.mjtMouse.mjMOUSE_MOVE_V,(x-px)/scale,(y-py)/scale)

    def live(self):
        glfw.poll_events()
        return not glfw.window_should_close(self.win)

    def draw(self,q,top,bottom,wrist):
        glfw.make_context_current(self.win)
        width,height=glfw.get_framebuffer_size(self.win)
        if width<1 or height<1:
            return
        self.d.qpos[:]=q
        mj.mj_fwdPosition(self.m,self.d)
        mj.mjv_updateScene(self.m,self.d,self.opt,None,self.cam,mj.mjtCatBit.mjCAT_ALL,self.scn)
        mj.mjr_render(mj.MjrRect(0,0,width,height),self.scn,self.ctx)
        def put(img,x,y):
            h,w=img.shape[:2]
            mj.mjr_drawPixels(img.reshape(-1),None,mj.MjrRect(x,y,w,h),self.ctx)
        put(top,16,height-top.shape[0]-16)
        put(bottom,16,16)
        if self.wrist and width>=1120 and wrist is not None:
            put(wrist,width-272,height-272)
            put(self.wrist_title,width-272,height-308)
        if self.paused:
            put(self.paused_text,(width-242)//2,height//2)
        glfw.swap_buffers(self.win)

    def display(self,frames,hud,seconds):
        start = time.monotonic()
        i=0
        while self.live() and self.request is None:
            if self.paused:
                self.draw(frames[i],*hud)
                time.sleep(.05)
                start=time.monotonic()-seconds*i/len(frames)
                continue
            self.draw(frames[i],*hud)
            i+=1
            delay = start + seconds*i/len(frames)-time.monotonic()
            if delay>0:
                time.sleep(delay)
            if i==len(frames):
                return True
        return False

    def close(self):
        glfw.make_context_current(self.win)
        self.ctx.free()
        glfw.destroy_window(self.win)


def simulate(env,window,predict,pool,info,episode,epoch,out,guarded):
    m,d=env.model,env.data
    schema = getattr(predict, 'action_schema', LEGACY)
    if schema == SCHEMA:
        validate_model(m)
        guarded = False
    guard=ContactGuard(m) if guarded else None
    integral=np.zeros(7)
    combo=info['combo']
    n=len(combo)
    limit=120*n+100
    ids=env.drink_bids
    trace={k:[] for k in ('q','ctrl','force','tcp','com','pos','rot','event','act','pred')}
    def capture():
        for key,val in [('q',d.qpos),('ctrl',d.ctrl),('force',d.sensordata[[env.l_adr,env.r_adr]]),
                        ('tcp',d.site_xpos[env.tcp_sid]),('com',d.xipos[ids]),
                        ('pos',d.xpos[ids]),('rot',d.xmat[ids])]:
            trace[key].append(val.copy())
    capture()
    order=info['order']
    def names(indices):
        return '  ›  '.join(NAMES[i] for i in indices) or '无'
    tall=info['upright']
    flat=[i for i in order if i not in tall]
    top=label(554,113,[(18,13,19,'#ff955c',f'PANDA    /    V-JEPA 2     ·     第 {epoch} 轮     ·     场景 {episode:02d}     ·     {n} 瓶'),
          (18,49,17,'white','先取直立   '+names(tall)),
          (18,81,17,'#a5d9ff','再扶横倒   '+names(flat))])
    print('SCENE',episode,json.dumps(info,ensure_ascii=False),'顺序',names(order),flush=True)
    start=time.monotonic()
    frames=[d.qpos.copy()]
    wrist=None
    event='raw'
    seen=set()
    last_change=0
    reason='达到步数上限'
    home_steps=0
    count=0
    for step in range(limit):
        if not window.live() or window.request:
            reason=window.request or 'quit'
            break
        views,state,gap,force=env.observe(schema)
        pred=pool.submit(predict,views,state)
        wrist=np.ascontiguousarray(views[1,::-1])
        current=EVENTS[event] if guarded else '纯模型'
        if step==0: current='准备抓取'
        bottom=label(610,79,[(18,12,17,'#fffffd',f'{current}    |    开度 {gap*80:.1f} mm    |    左 {force[0]:.1f} N    右 {force[1]:.1f} N    |    步 {step}'),
           (18,47,15,'#bccadb','空格  暂停 / 继续      N  下一场      R  重试      W  腕部视角      C  复位视角      Esc  退出')])
        hud=(top,bottom,wrist)
        if not window.display(frames,hud,.096 if step else .04):
            reason=window.request or 'quit'
            pred.result()
            break
        if step==0 and not window.display([d.qpos.copy()]*25,hud,1.25):
            reason=window.request or 'quit'
            pred.result()
            break
        chunk=pred.result()
        action=select_action(chunk,schema)
        if guard:
            action,event=guard.act(action,d.ctrl[:7],d.qpos[:7],gap,force)
        if not np.isfinite(action).all():
            raise FloatingPointError('Invalid policy output')
        frames=env.advance(action,integral,schema=schema)
        trace['act'].append(action.copy())
        trace['pred'].append(chunk.copy())
        trace['event'].append(event)
        capture()
        count=step+1
        # Ground truth is used only to detect the end of the demonstration.
        before=len(seen)
        at_slot=0
        for i in combo:
            bid=ids[i]
            if d.xipos[bid,2]-trace['com'][0][i,2]>.10:
                seen.add(('lift',i))
            if (np.linalg.norm(d.xpos[bid]-PANDA_SHELF_SLOTS[DRINK_SPECS[i][0]])<.05
                and d.xmat[bid,8]>.95):
                at_slot+=1
                seen.add(('slot',i))
        if len(seen)>before:
            last_change=count
        if count==1 or count%30==0:
            print(f'LIVE scene={episode} step={count} sim={count*.096:.2f}s wall={time.monotonic()-start:.2f}s event={event} near_slot={at_slot}/{n}',flush=True)
        home_steps=home_steps+1 if at_slot==n and np.linalg.norm(d.qpos[:7]-PANDA_HOME)<.15 else 0
        if home_steps>=8:
            reason='已返回起点'
            break
        if count-last_change>=130:
            reason='连续 12 秒没有新进展'
            break
    raw={k:np.asarray(v) for k,v in trace.items()}
    case=(f'live_{episode}',combo,info['lying'],info['seed'],limit)
    result=score(raw,case)
    result.update(stop=reason,scene=info,epoch=epoch,guarded=guarded,scene_xml=env.scene_xml,action_schema=schema)
    with (out/'cases.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(result,ensure_ascii=False)+'\n')
    print('END',episode,reason,'stable',result['stable_slots'],'/',n,'ordered',result['success'],flush=True)
    if window.live() and not window.request:
        title='按序完成' if result['success'] else reason
        footer=label(550,58,[(17,16,18,'white',f"{title}   ·   稳定上架 {result['stable_slots']} / {n}   ·   即将随机换场")])
        window.display([d.qpos.copy()]*36,(top,footer,wrist),1.8)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ckpt',default=str(LATEST))
    ap.add_argument('--vjepa_ckpt',default=ENCODER_CKPT)
    ap.add_argument('--seed',type=int)
    ap.add_argument('--raw',action='store_true')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    import torch
    epoch=torch.load(args.ckpt,weights_only=True,mmap=True,map_location='cpu')['epoch']
    predict=load_predictor(args)
    out=args.out or RUNS/'panda_contact_v2'/('live_'+time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(args.seed)
    env=Scene(img_size=256,record_every=12)
    window=Window(env.model)
    window.wrist_title=label(256,36,[(14,9,15,'#c6e0ff','腕部相机   /   模型实时输入')])
    window.paused_text=label(242,50,[(16,15,17,'white','已暂停    ·    按空格继续')])
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            previous=None
            episode=0
            while window.live():
                if window.request=='retry' and previous:
                    combo,lying,seed=previous
                else:
                    _,_,combo,lying=SCHEDULE[int(rng.integers(len(SCHEDULE)))]
                    seed=int(rng.integers(1,2**32))
                window.request=None
                info=env.prepare(combo,lying,seed)
                if info is None:
                    continue
                previous=(combo,lying,seed)
                episode+=1
                simulate(env,window,predict,pool,info,episode,epoch,out,not args.raw)
    finally:
        window.close()
        env.close()


if __name__=='__main__':
    main()
