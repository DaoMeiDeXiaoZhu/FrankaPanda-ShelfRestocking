"""Render the first item of plan 19 from saved states and an independent 96 ms rollout."""
import os
import argparse
os.environ.update(MUJOCO_GL='egl',PANDA_DRINK_MODEL='v2',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import sys
import json
import subprocess
from functools import lru_cache
import h5py
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'02_训练与评估/panda_contact_v2'))
from eval_contact import execute
from collect_panda_supermarket_dataset import PandaEpisodeCollector
from show_layout import prepare

DATA = ROOT/'03_数据集/panda_ik_v2_A_pilot120'
LEGACY_OUT = ROOT/'04_训练结果/IK试采120_20261230'
PHASE=dict(home='起点',approach='接近',descend='下探',close='闭爪',lift='提起',pivot='扶正',lock='复握',carry='搬运',lower='下放',support='承托',release='松爪',withdraw='收臂')
@lru_cache(None)
def font(size):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size,index=2)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--blocks',action='store_true',help='Compare legacy and new deployment replay, from replay_blocks.py')
    paired = ap.parse_args().blocks
    OUT = ROOT/'04_训练结果/动作一致性_120场_20261230' if paired else LEGACY_OUT
    OUT.mkdir(parents=True,exist_ok=True)
    row=next(r for r in map(json.loads,(DATA/'manifest.jsonl').read_text().splitlines()) if r['plan_id']==19)
    scene=PandaEpisodeCollector(img_size=384,record_every=12)
    prepare(scene,row)
    m,d=scene.model,scene.data
    bid=scene.drink_bids[3]
    with h5py.File(DATA/row['rel_path']/'trajectory.h5') as f:
        raw=f['audit/qpos'][:]
        phases=f['audit/phase'][:].astype('U')
        ids=f['audit/target'][:]
        cmds=np.column_stack([f['action/joint_position'][:],f['action/gripper_position'][:]])
    last=int(np.flatnonzero(ids==3)[-1])
    lock=int(np.flatnonzero((ids==3)&(phases=='lock'))[-1])
    np.testing.assert_array_equal(d.qpos,raw[0])
    if paired:
        with np.load(OUT/'case19.npz') as z:
            left,right=z['before'],z['after']
        np.testing.assert_array_equal(left[0],right[0])
        np.testing.assert_array_equal(left[0],raw[0])
        labels=('旧版   ·   96 ms 端点插值','新版   ·   48 步动作块')
        colors=('#ffc16a','#68e0c7')
        fname='19号红牛_修复前后.mp4'
    else:
        left,right=raw,[d.qpos.copy()]
        integ=np.zeros(7)
        for cmd in cmds[1:last+1]:
            execute(m,d,cmd,integ)
            right.append(d.qpos.copy())
        labels=('2 ms    原始专家轨迹','96 ms    部署动作插值回放')
        colors=('#68e0c7','#ffc16a')
        fname='19号红牛_原始与部署回放.mp4'
    cam=mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,cam)
    # Keep the same inspection angle on both sides, orthogonal to the tilted can.
    view=mj.MjData(m)
    view.qpos[:]=(left if paired else right)[lock]
    mj.mj_forward(m,view)
    axis=view.xmat[bid].reshape(3,3)[:,2]
    angle=(np.degrees(np.arctan2(axis[1],axis[0]))+90)%180
    cam.azimuth=angle if angle<90 else angle-180
    cam.distance=.39
    cam.elevation=-14
    print('azimuth',cam.azimuth,'lock',lock,'last',last,flush=True)
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','832x594','-framerate','125/12',
         '-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(OUT/fname)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for j in range(last+1):
            sheet=Image.new('RGB',(832,594),'#101d2c')
            pen=ImageDraw.Draw(sheet)
            def label(x,y,text,size,c='#EEF5FA'):
                pen.text((x,y),text,font=font(size),fill=c,anchor='lt')
            label(22,15,'19 号布局     /     横倒红牛',23)
            label(540,18,'专家阶段   '+PHASE[phases[j]],17,'#d5e2ea')
            label(736,18,f'{j*.096:4.2f} s',17,'#d5e2ea')
            for side,q in enumerate((left[j],right[j])):
                view.qpos[:]=q
                mj.mj_forward(m,view)
                cam.lookat[:]=view.xipos[bid]+np.array([0.,0.,.038])
                scene.renderer.update_scene(view,camera=cam)
                direct=scene.renderer.render()
                x=22+side*404
                tint=colors[side]
                label(x,65,labels[side],20,tint)
                sheet.paste(Image.fromarray(direct),(x,100))
                tilt=np.rad2deg(np.arccos(np.clip(view.xmat[bid,8],-1,1)))
                label(x,502,f'罐身偏离竖直方向    {tilt:.1f}°',19,tint)
            label(22,552,'两侧使用同一初始布局，观察镜头跟随罐身。画面展示动作回放，未运行模型推理。',16,'#bccfdd')
            if j in (lock,last,30,83):
                sheet.save(OUT/f'对照第{j}帧.png')
            proc.stdin.write(sheet.tobytes())
        proc.stdin.close()
        if proc.wait()!=0: raise RuntimeError('ffmpeg failed')
    scene.close()
if __name__=='__main__':
    main()
