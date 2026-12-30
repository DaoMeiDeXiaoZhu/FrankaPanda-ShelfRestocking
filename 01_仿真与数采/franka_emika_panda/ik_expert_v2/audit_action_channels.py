"""Physical replay: keep one recorded 2 ms control channel and interpolate the other at 96 ms."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from unittest.mock import patch
import replay_pilot as rp
import numpy as np
import h5py


def test(job):
    root,row=job
    with h5py.File(root/row['rel_path']/'trajectory.h5') as h:
        act=np.column_stack((h['action/joint_position'][:],h['action/gripper_position'][:]))
        a=h['audit']
        q,raw,phase,target,ticks,labels,idx = (
            a[k][:] for k in ('qpos','ctrl_2ms','phase','target',
                              'phase_tick_8ms','phase_label','phase_item_index'))
    ranges={row['order'][idx[j]-1]:(4*ticks[j],4*ticks[j+1]) for j in np.flatnonzero(labels==b'carry')}
    out=dict(plan_id=row['plan_id'])
    original=rp.execute
    # Keep the live physics, interpolator and scoring from replay_pilot.
    # Overwrite only the selected actuator inputs before each physics step.
    for key,channel in [('arm2_grip96',slice(0,7)), ('arm96_grip2',slice(7,8))]:
        cursor=0
        def execute(m,d,action,integral):
            next_step=rp.mj.mj_step
            def override(model,data):
                nonlocal cursor
                data.ctrl[channel]=raw[cursor,channel]
                cursor+=1
                next_step(model,data)
            with patch.object(rp.mj,'mj_step',override):
                original(m,d,action,integral)
        with patch.object(rp,'execute',execute):
            s=rp.run_branch(row,q,act,phase,target,ranges)
        assert cursor==48*(len(q)-1)
        out[key]=dict(complete=s['complete'],process=s['sequence_and_pose_complete'],
                      slots=s['stable_slots'],peak_N=s['peak_pad_N'],
                      lock_misses=[i for i,it in s['items'].items() if it['lock_upright'] is False])
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    rows=list(map(json.loads,(args.root/'manifest.jsonl').read_text().splitlines()))
    if len(rows)!=120 or len(set(r['plan_id'] for r in rows))!=120:
        raise ValueError('Expected 120 different pilot rows')
    with ProcessPoolExecutor(args.workers,initializer=rp.init_worker) as pool:
        cases=list(pool.map(test,[(args.root,r) for r in rows]))
    summary={}
    for k in ('arm2_grip96','arm96_grip2'):
        s={key:sum(r[k][key] for r in cases) for key in ('complete','process','slots')}
        s['lock_misses']=sum(len(r[k]['lock_misses']) for r in cases)
        s['peak_N']=max(r[k]['peak_N'] for r in cases)
        s['process_failed_ids']=[r['plan_id'] for r in cases if not r[k]['process']]
        summary[k]=s
    out=args.root/'replay'/'channels.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, cases=cases),ensure_ascii=False,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    main()
