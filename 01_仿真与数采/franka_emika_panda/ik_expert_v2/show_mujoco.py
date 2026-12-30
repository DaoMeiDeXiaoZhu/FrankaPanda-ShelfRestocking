"""Interactive MuJoCo preview of the v2 demonstration expert. No dataset output."""
import argparse
import os
from pathlib import Path
import sys
import time
from functools import lru_cache
from unittest.mock import patch

os.environ.update(PANDA_DRINK_MODEL="v2", MUJOCO_GL="glfw")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"02_训练与评估/panda_contact_v2"))
import glfw
import mujoco as mj
from OpenGL import GL
from live_inference import Scene, Window, label
from expert import DryExpert
from show_order import show_order
from show_layout import prepare

TITLE = "MuJoCo | Panda IK v2 - Supermarket Preview"
NAMES = ("可口可乐", "雪碧", "脉动", "红牛", "营养快线", "Costa")
PHASE = dict(home="回到起点", approach="接近目标", descend="下探对准", close="闭合夹爪",
             lift="提起商品", pivot="悬空扶正", lock="重新握紧", carry="携瓶移向货位",
             lower="垂直下放", support="确认货架承托", release="松开夹爪",
             withdraw="撤回手臂", verify="核对货位")
REASONS = dict(approach_blocked="邻近商品阻挡", reverse_approach_blocked="夹爪空间不足",
               ik_residual="未找到可达姿态", ik_branch_change="关节变化过大",
               lock_unstable="复握不稳定", pivot_timeout="扶正超时",
               no_stable_dual_contact="未形成稳定双指接触", aim_error="对准误差过大",
               carry_unstable="搬运不稳定", slot_unstable="货位不稳定",
               no_clear_corridor="搬运路径受阻", no_shelf_support="未确认货架承托",
               not_upright_in_hand="未握稳直立商品", unintended_contact="发生意外接触",
               initial_pose_mismatch="起始姿态不符", pose_changed_before_pick="目标姿态已变化",
               touch_peak="触觉峰值过高", home_missed="未准确归位")
SPEEDS = (.5, 1., 1.5, 2., 3., 5.)


class Switch(Exception):
    pass


def names(seq):
    return '  ›  '.join(NAMES[i] for i in seq) or '无'


@lru_cache(40)
def heading(i, total, config, order, fallen, pre):
    up = len(order)-fallen
    return label(530, 147, [
        (19,13,17,'#ff9e63',f'PANDA    /    IK V2      ·      采集预览     仅演示'),
        (19,43,21,'white',f'场景 {i+1} / {total}       配置 {config} / 255       {len(order)} 件'),
        (19,79,16,'#9ddefd',f'先取直立     {names(order[:up])}'),
        (19,102,16,'#ffcc89',f'再扶横倒     {names(order[up:])}'),
        (19,125,13,'#9cb4c9',f'货架预摆      {names(pre)}')])


@lru_cache(20)
def shortcuts(speed):
    return label(809, 40, [(15,11,16,'#d9e7f8',
        f'{speed:g} ×     空格  暂停     ← / →  切换     R  重试     1–6  选件数     − / +  变速     W  双相机     C  复位     Esc  退出')])


@lru_cache(18)
def cam_title(size, name):
    return label(size,32,[(12,7,15,'#c1d6e7',name)])


class Preview(Window):
    def __init__(self, model):
        super().__init__(model)
        glfw.set_window_title(self.win,TITLE)
        self.speed = 2
        self.views = []
        for code, title in [('wrist_cam','腕部相机   /   夹爪视角'),('global_cam','全局相机   /   采集视角')]:
            camera = mj.MjvCamera()
            camera.type = mj.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = self.m.camera(code).id
            self.views.append((camera,title))
        self.paused_text = label(262,50,[(18,14,18,'white','已暂停    ·    按空格继续')])
        self.last_hud = 0.
        self.hud_key = None
        self.feedback = None

    def key(self,win,key,scan,action,mods):
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_EQUAL,glfw.KEY_KP_ADD,glfw.KEY_UP):
            self.speed = min(len(SPEEDS)-1,self.speed+1)
        elif key in (glfw.KEY_MINUS,glfw.KEY_KP_SUBTRACT,glfw.KEY_DOWN):
            self.speed = max(0,self.speed-1)
        elif key in (glfw.KEY_LEFT,glfw.KEY_P):
            self.request = 'prev'
        elif glfw.KEY_1 <= key <= glfw.KEY_6:
            self.request = key-glfw.KEY_0
        elif key == glfw.KEY_HOME:
            self.request = 'start'
        else:
            super().key(win,key,scan,action,mods)
        if self.request:
            self.paused = False

    def put(self,image,x,y):
        # The last camera has its own viewport. Address the full window
        # explicitly, including on drivers where mjr_drawPixels clips overlays.
        h,w = image.shape[:2]
        GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
        try:
            for flag in (GL.GL_SCISSOR_TEST,GL.GL_DEPTH_TEST,GL.GL_LIGHTING,
                         GL.GL_BLEND,GL.GL_TEXTURE_2D):
                GL.glDisable(flag)
            GL.glViewport(0,0,*glfw.get_framebuffer_size(self.win))
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT,1)
            GL.glWindowPos2i(x,y)
            GL.glDrawPixels(w,h,GL.GL_RGB,GL.GL_UNSIGNED_BYTE,image)
        finally:
            GL.glPopAttrib()

    def viewport(self,cam,x,y,w,h):
        mj.mjv_updateScene(self.m,self.d,self.opt,None,cam,mj.mjtCatBit.mjCAT_ALL,self.scn)
        mj.mjr_render(mj.MjrRect(x,y,w,h),self.scn,self.ctx)

    def display_now(self, expert, note=None, color='white'):
        if not self.live() or self.request:
            raise Switch
        width,height=glfw.get_framebuffer_size(self.win)
        if width<1 or height<1:
            time.sleep(.06)
            return
        self.d.qpos[:] = expert.d.qpos
        mj.mj_fwdPosition(self.m,self.d)
        side = min(342, int(.215*width), (height-116)//2) if self.wrist and width>=1050 else 0
        self.viewport(self.cam,0,0,width,height)
        if side >= 166:
            x = width-side-16
            y = height-16
            for cam,title in self.views:
                self.viewport(cam,x,y-side,side,side)
                self.put(cam_title(side,title),x,y-side-32)
                y -= side+48
        self.put(self.header,16,height-self.header.shape[0]-16)
        step = len(expert.items)
        target = NAMES[expert.info['order'][step-1]] if step else ''
        phase = PHASE.get(expert.phase, expert.phase)
        desc = note or f"{step} / {len(expert.info['order'])}     {target}     ·     {phase}"
        key = (desc,color)
        if self.hud_key!=key or time.monotonic()-self.last_hud>.09:
            left,right = expert.forces()
            gap = 1000*expert.d.qpos[7:9].sum()
            self.feedback = label(505,81,[(16,12,21,color,desc),
                      (16,49,16,'#bdd4e5',f'左指 {left:5.1f} N      右指 {right:5.1f} N      开度 {gap:4.1f} mm      {expert.ticks*.008:.1f} s')])
            self.hud_key,self.last_hud=key,time.monotonic()
        self.put(self.feedback,16,64)
        self.put(shortcuts(SPEEDS[self.speed]),16,16)
        if self.paused:
            self.put(self.paused_text,(width-262)//2,height//2)
        glfw.swap_buffers(self.win)

    def hold(self,expert,seconds,message,color='#a5d9ff'):
        until=time.monotonic()+seconds
        while time.monotonic()<until or self.paused:
            then=time.monotonic()
            self.display_now(expert,message,color)
            time.sleep(.035)
            if self.paused:
                until+=time.monotonic()-then


class VisibleExpert(DryExpert):
    def __init__(self,scene,info,window):
        super().__init__(scene,info)
        self.window=window
        self.next_frame=0.
        self.due=None

    def tick(self,*args,**kwargs):
        win=self.window
        super().tick(*args,**kwargs)
        now=time.monotonic()
        if self.due is None or now-self.due>.12:
            self.due=now
        self.due+=.008/SPEEDS[win.speed]
        if self.due >= self.next_frame:
            self.next_frame=max(now,self.due)+1/60
            win.display_now(self)
            while win.paused:
                time.sleep(.03)
                win.display_now(self)
                self.due=time.monotonic()
                self.next_frame=self.due
        delay=self.due-time.monotonic()
        if delay>0:
            time.sleep(delay)


def advance(index,request,plan):
    if request=='retry':
        return index
    if request=='start':
        return 0
    if request=='prev':
        return (index-1)%len(plan)
    if isinstance(request,int):
        return next((index+j)%len(plan) for j in range(1,len(plan)+1)
                    if plan[(index+j)%len(plan)]['k_drinks']==request)
    return (index+1)%len(plan)


def main():
    plan=show_order()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1, help=f"First preview number (1..{len(plan)})")
    args = parser.parse_args()
    if not 1 <= args.start <= len(plan):
        parser.error(f"Scene number must be in 1..{len(plan)}")
    # The window renders from a separate MjData. No video renderer, recorder,
    # trajectory buffer, dataset writer or policy is started.
    with patch.object(mj,'Renderer',return_value=None):
        scene=Scene(img_size=256,record_every=12)
    if not glfw.init():
        raise RuntimeError('Cannot open the desktop display')
    win=Preview(scene.model)
    index=args.start-1
    try:
        while win.live():
            row=plan[index]
            win.request=None
            win.header=heading(index,len(plan),row['config_id'],tuple(row['order']),
                               row['n_lying'],tuple(row['prefilled_indices']))
            try:
                info=prepare(scene,row)
            except RuntimeError as e:
                print('layout rejected',index+1, row['plan_id'],e,flush=True)
                index=(index+1)%len(plan)
                continue
            print('START',index+1,'config',row['config_id'],'plan',row['plan_id'],
                  'order',info['order'],'fallen',row['n_lying'],flush=True)
            expert=VisibleExpert(scene,info,win)
            try:
                win.hold(expert,1.7,'准备开始    ·    '+str(row['k_drinks']-row['n_lying'])+
                         ' 件直立     '+str(row['n_lying'])+' 件横倒')
                result=expert.run()
                print('END',index+1,result['success'],result['failure'],flush=True)
                if result['success']:
                    win.hold(expert,2.2,'本场完成    ·    已按顺序上架并归位','#8fe0b8')
                else:
                    code=result['failure'].split()[0]
                    reason=REASONS.get(code,code)
                    win.hold(expert,2.6,'本场未完成    ·    '+reason,'#ff9978')
            except Switch:
                if glfw.window_should_close(win.win):
                    break
            index=advance(index,win.request,plan)
    finally:
        win.close()
        glfw.terminate()


if __name__=='__main__':
    main()
