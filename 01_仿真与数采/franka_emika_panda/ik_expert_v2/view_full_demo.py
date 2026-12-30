"""Make a 25 fps review video from a fresh deployment rollout of saved labels."""
import argparse
from view_replay_case import ROOT, Image, ImageDraw, font, PHASE, prepare, mj, np, h5py, subprocess, json
from live_inference import Scene, NAMES
from panda_actions import read_blocks, SCHEMA, validate_model
from sampling_plan import read_plan

DATA=ROOT/'03_数据集/panda_ik_v2_A_1440'
OUT=ROOT/'04_训练结果/IK全量1440_20261230'


def render(pid):
    row=read_plan()[pid]
    path=DATA/f"episodes/k{row['k_drinks']}/ep_{pid:05d}/trajectory.h5"
    scene=Scene(img_size=384,record_every=12)
    validate_model(scene.model)
    prepare(scene,row)
    with h5py.File(path) as f:
        cmds,valid=read_blocks(f)
    m,d=scene.model,scene.data
    labels=[]
    def observe():
        labels.append((d.qpos.copy(),d.sensordata[[scene.l_adr,scene.r_adr]].copy()))
    observe()
    integral=np.zeros(7)
    for block,count in zip(cmds,valid,strict=True):
        scene.advance(block,integral,schema=SCHEMA,valid_steps=int(count),on_step=observe)
    # Saved poses are only used as a cross-check after the entire rollout.
    with h5py.File(path) as f:
        a=f['audit']
        if 'action_blocks' in f:
            np.testing.assert_array_equal([v[0] for v in labels[::48]],a['qpos'][:])
            np.testing.assert_array_equal([v[1] for v in labels[1:]],a['pad_N_2ms'][:])
        phases=a['phase_label'][:].astype('U')
        targets=a['phase_item_index'][:]
        ticks=a['phase_tick_8ms'][:]*4
    cam=mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m,cam)
    cam.azimuth,cam.distance,cam.elevation=66,.51,-18
    view=mj.MjData(m)
    filename=f'{pid}号_全过程物理回放'
    cmd=['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1248x590','-framerate','25',
         '-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','veryfast','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',str(OUT/(filename+'.mp4'))]
    chosen=False
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for j in range(0,len(labels),20):
            pose,pads=labels[j]
            view.qpos[:]=pose
            mj.mj_forward(m,view)
            t=max(0,int(np.searchsorted(ticks,j,side='left')-1))
            rank=targets[t]
            who=row['order'][rank-1]
            bid=scene.drink_bids[who]
            stage=phases[t]
            cam.lookat[:]=view.xipos[bid]+np.array([0.,0.,.044])
            degrees=np.rad2deg(np.arccos(np.clip(view.xmat[bid,8],-1.,1.)))
            sheet=Image.new('RGB',(1248,590),'#10242f')
            p=ImageDraw.Draw(sheet)
            def show(x,y,txt,size,color='#eaf4f6'):
                p.text((x,y),txt,font=font(size),anchor='lt',fill=color)
            show(24,18,f'{pid} 号   /   全过程物理回放',26)
            show(420,21,'   →   '.join(NAMES[i] for i in row['order']),20,'#b6d4dd')
            show(1040,21,f'{j*.002:05.2f}  /  {(len(labels)-1)*.002:.2f} s',19)
            for side,(name,source) in enumerate([('全局相机','global_cam'),('观察镜头   ·   跟随当前商品',cam),('腕部相机   ·   方案 A','wrist_cam')]):
                x=24+408*side
                show(x,67,name,18,'#7de2cb')
                scene.renderer.update_scene(view,camera=source)
                sheet.paste(Image.fromarray(scene.renderer.render()),(x,98))
            p.rectangle((24,495,1224,498),fill='#314856')
            p.rectangle((24,495,24+int(1200*j/(len(labels)-1)),498),fill='#7de2cb')
            text='回到起点' if stage=='home' else PHASE.get(stage,stage)
            show(24,514,f'{rank} / {len(row["order"])}    {NAMES[who]}   ·   {text}',21,'#86eed4')
            show(432,514,f'偏离竖直方向   {degrees:05.1f}°',20)
            show(840,514,f'左指   {pads[0]:.2f} N       右指   {pads[1]:.2f} N',20)
            show(24,558,'按已采动作逐步执行   ·   物理步长 2 ms   ·   原速播放   ·   中间视角和阶段标注仅供观察   ·   未调用策略模型',16,'#adc6d2')
            if stage=='lock' and not chosen:
                sheet.save(OUT/(filename+'.png'))
                chosen=True
            proc.stdin.write(sheet.tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('Video encoding failed')
    scene.close()
    print(filename,len(labels)-1,'steps',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--id',type=int,choices=range(1440),default=463,metavar='PLAN_ID')
    render(ap.parse_args().id)
