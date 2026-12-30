"""Paired pilot acceptance on the same Scene.advance used for live inference.

The block branch consumes only the exported FP32 labels after initialization.
Open audit state, phase labels and raw controls for scoring *after* rollout.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from replay_pilot import (mj, np, h5py, TraceRecorder, BASE, evaluate, overview,
                          PANDA_HOME, PANDA_SHELF_SLOTS, DRINK_SPECS)
from live_inference import Scene
from show_layout import prepare
from sampling_plan import pilot_rows
from panda_actions import (LEGACY, SCHEMA, STEPS, BLOCK_FILE, load_block_group, validate_model,
                           select_action)
from convert_actions import PILOT, ROOT

OUT = ROOT/'04_训练结果/动作一致性_120场_20261230'
env = None


def init():
    global env
    with patch.object(mj,'Renderer',return_value=None):
        env = Scene(img_size=256, record_every=12)
    if env.scene_xml!='supermarket_panda_v2.xml':
        raise ValueError('Need the v2 simulation')
    validate_model(env.model)


def predict_labels(path, row, schema):
    if schema == SCHEMA:
        with h5py.File(path/BLOCK_FILE,'r') as f:
            if f.attrs['episode_id']!=row['plan_id'] or f.attrs['seed']!=row['seed']:
                raise ValueError('Mismatched action sidecar')
            return load_block_group(f['action_blocks'])
    with h5py.File(path/'trajectory.h5','r') as f:
        a = np.column_stack([f['action/joint_position'][1:], f['action/gripper_position'][1:]])
    return a[:,None,:], np.full(len(a),STEPS)


def rollout(row, labels, lengths, schema):
    prepare(env,row)
    m,d=env.model,env.data
    integral=np.zeros(7)
    recorder=TraceRecorder(m,256,256)
    recorder.update_scene(d,'global_cam')
    n=int(lengths.sum())
    qpos=np.empty((n,m.nq))
    inputs=np.empty((n,8))
    pads=np.empty((n,2))
    cursor=0
    def record():
        nonlocal cursor
        qpos[cursor]=d.qpos
        inputs[cursor]=d.ctrl
        pads[cursor]=d.sensordata[env.l_adr],d.sensordata[env.r_adr]
        cursor+=1
    for chunk,valid in zip(labels,lengths,strict=True):
        act=select_action(chunk,schema)
        env.advance(act,integral,schema=schema,valid_steps=int(valid),on_step=record)
        if valid==STEPS:
            recorder.update_scene(d,'global_cam')
    if cursor!=n or not np.isfinite(qpos).all():
        raise ValueError('Bad deployment state or physics clock')
    if schema==SCHEMA:
        expected=labels.reshape(-1,8)[:n].astype(np.float64)
        expected[:,7]*=255.
        if not np.array_equal(inputs,expected) or np.any(integral):
            raise ValueError('Deployment altered the actuator commands')
    tr=dict(zip(BASE,map(np.asarray,zip(*recorder.frames))))
    tr['event']=[]
    return tr,qpos,inputs,pads


def score(row,path,result):
    tr,qpos,u,pads=result
    m=env.model
    with h5py.File(path/'trajectory.h5','r') as f:
        a=f['audit']
        qi=m.jnt_qposadr[m.body_jntadr[env.drink_bids]]
        cosine=1.-2.*(qpos[:,qi+4]**2+qpos[:,qi+5]**2)
        timeline=a['phase_tick_8ms'][:]*4
        which=a['phase_item_index'][:]
        times={row['order'][which[j]-1]:(timeline[j],timeline[j+1])
               for j in np.flatnonzero(a['phase_label'][:]==b'carry')}
        ref=a['qpos'][:]
        if not np.array_equal(ref[0],tr['q'][0]) or len(ref)!=len(tr['q']):
            raise ValueError('Initial pose or frame count mismatch')
        s=evaluate(tr,row,a['phase'][:],a['target'][:],times,cosine)
        delta=abs(u-a['ctrl_2ms'][:len(u)])
        s.update(physics_steps=len(u),frames=len(ref),peak_pad_N=float(pads.max()),
                 qpos_max_abs_delta=float(abs(tr['q']-ref).max()),
                 arm_max_abs_delta_rad=float(abs(tr['q'][:,:7]-ref[:,:7]).max()),
                 max_q_command_delta=float(delta[:,:7].max()),max_g_command_delta=float(delta[:,7].max()),
                 max_pad_delta=float(abs(pads-a['pad_N_2ms'][:len(u)]).max()))
        end = qpos[-1]
        end_ok = np.linalg.norm(end[:7] - PANDA_HOME) <= .03 and end[7:9].sum() > .0784
        for i in row['order'] + row['prefilled_indices']:
            offset = end[qi[i]:qi[i]+3] - PANDA_SHELF_SLOTS[DRINK_SPECS[i][0]]
            end_ok &= (np.linalg.norm(offset[:2]) <= .020 and
                       abs(offset[2]) <= .005 and cosine[-1,i] >= .985)
        s['tail_ok'] = bool(end_ok)
        s['full_check']=bool(end_ok and s['sequence_and_pose_complete'] and s['strict_pose_complete']
                          and s['peak_pad_N']<=100 and all(
                            it['upright_grip_high'] is not None and
                            (it['standing'] or it['bilateral_last_sample']['lock'])
                            for it in s['items'].values()))
    return s


def one(job):
    row,entry,out=job
    pid=row['plan_id']
    path=PILOT/entry['file']
    if (entry['seed']!=row['seed'] or path.name!=BLOCK_FILE or
            hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']):
        raise ValueError(f'Wrong action file for {pid}')
    labels,valid=predict_labels(path.parent,row,SCHEMA)
    if int(valid.sum())!=entry['steps']:
        raise ValueError('Invalid length')
    new=rollout(row,labels,valid,SCHEMA)
    a=score(row,path.parent,new)
    legacy=rollout(row,*predict_labels(path.parent,row,LEGACY),LEGACY)
    b=score(row,path.parent,legacy)
    if pid==19:
        np.savez(out/'case19.npz',before=legacy[0]['q'],after=new[0]['q'])
    return dict(row,legacy=b,blocks=a)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=10)
    ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    index=json.loads((PILOT/'action_index.json').read_text())
    entries={r['plan_id']:r for r in index['entries']}
    plan=pilot_rows()
    if (index['action_schema']!=SCHEMA or len(plan)!=120 or len(entries)!=120 or
            set(entries)!={r['plan_id'] for r in plan}):
        raise ValueError('Need the complete, fixed 120-case pilot')
    data=[]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
        jobs=[pool.submit(one,(r,entries[r['plan_id']],args.out))
              for r in sorted(plan,key=lambda x:-x['k_drinks'])]
        for job in as_completed(jobs):
            r=job.result()
            data.append(r)
            if len(data)%10==0 or not r['blocks']['full_check']:
                print(f"{len(data)}/120  plan={r['plan_id']}  checked={r['blocks']['full_check']}",flush=True)
    data.sort(key=lambda r:r['plan_id'])
    summary={'action_schema':SCHEMA,'mujoco':mj.__version__,'policy_inference':False,
             'full_blocks':index['full_blocks'],'tail_steps':index['tail_steps']}
    for key in ('legacy','blocks'):
        s=overview(data,key)
        s['physics_steps']=sum(r[key]['physics_steps'] for r in data)
        s['by_k']={k:overview([r for r in data if r['k_drinks']==k],key) for k in range(1,7)}
        s['failed_process']=[r['plan_id'] for r in data if not r[key]['sequence_and_pose_complete']]
        s['failed_full_check']=[r['plan_id'] for r in data if not r[key]['full_check']]
        s['full_check']=len(data)-len(s['failed_full_check'])
        for col in ('max_q_command_delta','max_g_command_delta','arm_max_abs_delta_rad','max_pad_delta'):
            s[col]=max(r[key][col] for r in data)
        summary[key]=s
        print(key, {k:s[k] for k in ('cases','complete','sequence_and_pose_complete','full_check','failed_full_check','stable_slots','peak_pad_N')})
    (args.out/'cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in data))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    if summary['blocks']['physics_steps']!=index['steps'] or summary['blocks']['full_check']<119:
        raise SystemExit("Full acceptance target not met")


if __name__=='__main__':
    main()
