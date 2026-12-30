"""Record only the fixed 120-row pilot. No policy, bulk schedule or automatic retries."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(PANDA_DRINK_MODEL="v2", MUJOCO_GL="egl")
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
import h5py
import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0,str(HERE.parents[2]/'02_训练与评估'))
from panda_actions import SCHEMA, write_blocks
from collect_panda_supermarket_dataset import PandaEpisodeCollector, DRINK_SPECS
from expert import DryExpert
from show_layout import prepare
import sampling_plan

ROOT = HERE.parents[2] / "03_数据集" / "panda_ik_v2_A_pilot120"
PERIOD = 12
FPS = 125/12
SCENE = None
NAMES = [s[0] for s in DRINK_SPECS]


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False,
                      default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist())


def write(path, txt):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(txt, encoding='utf-8')
    tmp.replace(path)


def directory(row):
    return ROOT / f"episodes/k{row['k_drinks']}/ep_{row['plan_id']:05d}"


def setup(render):
    global SCENE
    if render:
        SCENE = PandaEpisodeCollector(img_size=256, record_every=PERIOD)
    else:
        with patch.object(mj, 'Renderer', return_value=None):
            SCENE = PandaEpisodeCollector(img_size=256, record_every=PERIOD)
    m = SCENE.model
    if SCENE.scene_xml != 'supermarket_panda_v2.xml' or m.opt.timestep != .002:
        raise ValueError("Unexpected simulation model")
    cam = m.camera("wrist_cam")
    R = np.empty(9)
    mj.mju_quat2Mat(R, cam.quat)
    angle = np.deg2rad(37.)
    np.testing.assert_allclose(-R.reshape(3,3)[:,2], [-np.sin(angle),0,np.cos(angle)], atol=1.e-10)
    np.testing.assert_array_equal(cam.pos, [.054,0,.052])
    if cam.fovy[0] != 75.:
        raise ValueError('Wrist profile A required')


class Record(DryExpert):
    def __init__(self, scene, info):
        super().__init__(scene, info)
        self.commands, self.pressures, self.frames, self.events = [], [], [], []
        self.sample()

    def on_substep(self):
        self.commands.append(self.d.ctrl.copy())
        self.pressures.append(self.forces())

    def sample(self):
        target = self.info['order'][len(self.items)-1] if self.items and self.phase != 'home' else -1
        self.frames.append((self.d.qpos.copy(), self.q.copy(), self.g, self.forces(),
                            self.phase, target, self.d.qvel.copy()))

    def tick(self, *args, **kw):
        if not self.events or self.events[-1][1] != self.phase:
            self.events.append((self.ticks, self.phase, len(self.items)))
        super().tick(*args, **kw)
        if self.ticks % PERIOD == 0:
            self.sample()

    def save(self, path, meta):
        qpos, qcmd, gcmd, forces, phase, target, vel = map(np.asarray, zip(*self.frames))
        if len(self.commands) != self.ticks*4 or len(qpos) != self.ticks//PERIOD+1:
            raise RuntimeError("Inconsistent controller clock")
        np.testing.assert_array_equal(forces[1:], np.asarray(self.pressures)[47::48])
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path.with_suffix('.tmp'), 'w') as f:
            for k, v in meta.items():
                f.attrs[k] = dump(v) if isinstance(v,(dict,list,tuple)) or v is None else v
            f['timestamp_s'] = np.arange(len(qpos),dtype=np.float64)*.096
            f['observation/robot_state/joint_positions'] = qpos[:,:7].astype('f4')
            f['observation/robot_state/gripper_position'] = (qpos[:,7:9].sum(1,keepdims=True)/.08).clip(0,1).astype('f4')
            f['observation/tactile/fingertip_pressure'] = forces.astype('f4')
            f['action/joint_position'] = qcmd.astype('f4')
            f['action/gripper_position'] = (gcmd[:,None]/255.).clip(0,1).astype('f4')
            write_blocks(f, self.commands)
            a = f.create_group('audit')
            a['qpos'], a['qvel'], a['target'], a['phase'] = qpos, vel, target.astype('i1'), phase.astype('S16')
            a['phase_tick_8ms'] = np.array([t[0] for t in self.events])
            a['phase_label'] = np.array([t[1] for t in self.events], dtype='S16')
            a['phase_item_index'] = np.array([t[2] for t in self.events], dtype='i2')
            for k,v in [('ctrl_2ms',self.commands), ('pad_N_2ms',self.pressures)]:
                a.create_dataset(k,data=np.asarray(v),compression='lzf',shuffle=True)
            for k in ('cam_pos','cam_quat','cam_fovy','light_diffuse','light_specular','light_pos'):
                a[k] = getattr(self.m,k)
        path.with_suffix('.tmp').replace(path)


def simulate(row, replan=False):
    dest = directory(row)
    meta_path = dest/'meta.json'
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if any(old[k]!=v for k,v in row.items()) or not (dest/'trajectory.h5').exists():
            raise ValueError("Plan mismatch or incomplete episode")
        return old
    shifts, attempts = {}, []
    failure_path = ROOT/'failures'/f"{row['plan_id']:05d}.json"
    while True:
        info = prepare(SCENE, row)
        if not info['clearance_met']:
            raise RuntimeError("Spacing mismatch")
        rec = Record(SCENE, info)
        rec.cap_shift_mm = shifts.copy()
        res = rec.run()
        if not (replan and failure_path.exists() and res['items'] and res['failure']
                and res['failure'].split()[0] in ('pivot_timeout','no_stable_dual_contact','unintended_contact')):
            break
        last = res['items'][-1]
        name = last['name']
        if last['upright'] or shifts.get(name,0) >= 4:
            break
        attempts.append(dict(failure=res['failure'], phase=res['phase'], target=name,
                             shifts_mm=shifts.copy(), peak_pad_N=res['peak_pad_N']))
        shifts[name] = shifts.get(name,0) + 2
    return persist(row, info, rec, res, attempts, shifts)


def persist(row, info, rec, res, attempts, shifts, **details):
    # Shared writer for the pilot, full schedule and same-layout retries.
    dest = directory(row)
    meta_path = dest/'meta.json'
    meta = dict(row, **res, **details)
    if attempts:
        meta.update(replan_history=attempts, cap_shift_mm=shifts)
    meta.update(action_schema=SCHEMA, drink_model='v2', scene_xml=SCENE.scene_xml, wrist_profile='A', wrist_tilt_deg=37,
                wrist_fovy_deg=75, expert='ik_expert_v2', episode_id=row['plan_id'], record_every=PERIOD,
                rel_path=str(dest.relative_to(ROOT)), num_frames=len(rec.frames), fps=FPS,
                combo_names=[NAMES[i] for i in row['combo_indices']],
                lying_names=[NAMES[i] for i in row['lying_indices']],
                shelf_prefilled_names=[NAMES[i] for i in row['prefilled_indices']],
                mass_scale=info['mass'], fric_scale=info['friction'],
                clearance_actual=info['clearance_actual'], clearance_mm=info['clearance_mm'],
                clearance_met=info['clearance_met'])
    if res['success']:
        rec.save(dest/'trajectory.h5', meta)
        write(meta_path, dump(meta)+'\n')
    else:
        # No replacement scene or silent reseeding. Keep first failure even after a fix.
        path = ROOT/'failures'/f"{row['plan_id']:05d}.json"
        if not path.exists():
            write(path, dump(meta)+'\n')
    return meta


def encode(path):
    return subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y',
                             '-f','rawvideo','-pix_fmt','rgb24','-s','256x256','-framerate','125/12',
                             '-i','pipe:0','-an','-c:v','libx264rgb','-crf','0','-preset','veryfast',
                             '-threads','1','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)


def render(meta):
    dest = directory(meta)
    if (dest/'video.json').exists():
        return meta
    m = SCENE.model
    d = mj.MjData(m)
    with h5py.File(dest/'trajectory.h5','r') as f:
        if f.attrs['seed'] != meta['seed']:
            raise ValueError('Wrong seed')
        qpos = f['audit/qpos'][:]
        for name in ('cam_pos','cam_quat','cam_fovy','light_diffuse','light_specular','light_pos'):
            getattr(m,name)[:] = f['audit/'+name][:]
    cams = ('global_cam','wrist_cam')
    digests = [hashlib.sha256() for _ in cams]
    paths = [dest/(c+'.part.mp4') for c in cams]
    with ExitStack() as ctx:
        procs = [ctx.enter_context(encode(p)) for p in paths]
        for q in qpos:
            d.qpos[:] = q
            mj.mj_forward(m,d)
            for cam,proc,h in zip(cams,procs,digests):
                SCENE.renderer.update_scene(d,camera=cam)
                frame = np.ascontiguousarray(SCENE.renderer.render())
                h.update(frame)
                proc.stdin.write(frame)
        for proc in procs:
            proc.stdin.close()
        for proc in procs:
            if proc.wait()!=0:
                raise RuntimeError("Video encoding failed")
    for cam,p in zip(cams,paths):
        p.replace(dest/(cam+'.mp4'))
    write(dest/'video.json', dump(dict(num_frames=len(qpos),rgb_sha256=dict(zip(cams,[h.hexdigest() for h in digests]))))+'\n')
    return meta


def process(rows, workers, video, replan=False):
    func = render if video else simulate
    result = []
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(video,)) as pool:
        jobs = [pool.submit(func,r,**({} if video else {'replan':replan}))
                for r in sorted(rows,key=lambda r:-r['k_drinks'])]
        from concurrent.futures import as_completed
        for i,job in enumerate(as_completed(jobs),1):
            r = job.result()
            result.append(r)
            print(f"{func.__name__} {i}/{len(jobs)} id={r['plan_id']} k={r['k_drinks']} "
                  f"{r['num_frames']} frames {r['failure'] or 'ok'} {time.time()-t0:.1f}s",flush=True)
    return sorted(result,key=lambda r:r['plan_id'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['simulate','render','both'],default='both')
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--video-workers',type=int,default=7)
    p.add_argument('--replan',action='store_true',help='Retry recorded failures in their identical layouts with small axial grasp offsets')
    args = p.parse_args()
    rows = sampling_plan.pilot_rows()
    if len(rows)!=120 or len({r['plan_id'] for r in rows})!=120 or Counter(r['k_drinks'] for r in rows)!={k:20 for k in range(1,7)}:
        raise ValueError("Only the 120 fixed pilot rows are permitted")
    plan = ROOT/'pilot.jsonl'
    text = ''.join(dump(r)+'\n' for r in rows)
    if plan.exists() and plan.read_text()!=text:
        raise ValueError("Frozen pilot differs from existing output")
    if not plan.exists():
        write(plan,text)
    if args.stage!='render':
        result = process(rows,args.workers,False,args.replan)
        good = [r for r in result if r['success']]
        write(ROOT/'simulation.jsonl',''.join(dump(r)+'\n' for r in result))
        print('Verified demonstrations:',len(good),'of 120')
    else:
        good = [json.loads((directory(r)/'meta.json').read_text()) for r in rows if (directory(r)/'meta.json').exists()]
    if args.stage!='simulate':
        done = process(good,args.video_workers,True)
        write(ROOT/'manifest.jsonl',''.join(dump(r)+'\n' for r in done))
    if len(good)!=120:
        raise SystemExit('Unresolved pilot cases. See failures/ and simulation.jsonl.')


if __name__ == '__main__':
    main()
